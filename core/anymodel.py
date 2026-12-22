"""What an AI model file wants, found out by looking at it and trying it - so any picture model can be dropped in.

spec(path) -> dict. First the file is read (inputs, outputs, sizes, types), then a small picture goes through it once (ONNX Runtime on the
CPU, or PyTorch) and the answers are measured instead of guessed: how much bigger the picture gets, which output is the picture,
whether it wants values 0..1 / 0..255 / -1..1, which picture sizes it accepts. The result is kept in engines\\check\\<sha>.json, so a
file is checked once. Keys:
  kind       onnx / pytorch / torchscript / dual      arch, precision, input_name
  problem    why it cannot be used here (None = usable), hint = what to do about it
  checked    the test picture went through (False: only read, e.g. a big fixed-size model)
  scale      output size / input size                 fixed   (W, H) of a model with one size
  colour     rgb / gray / rgba                        noise   it takes a noise level (level = how the number is given)
  ref        it takes a second picture                frames, vsr, layout ("image" / "4d" / "5d")   video models
  range      "1" / "255" / "-1"                       multiple, square, minimum    the picture sizes it accepts
  channels   channels of the one input the runners feed: picture + noise map + reference (video: per frame)
  wrap       the ONNX has to be rewritten to one plain input and output first (run_file does it)

run_file(path, spec) -> the ONNX the runners get. A model that already is [1,C,H,W] float 0..1 with one input and one output is
used as it is (its engines and results stay what they were); anything else is rewritten once: channels-last, 8-bit, other value ranges,
a fixed batch, separate number / picture inputs and extra outputs are turned into that one form. The user's file is never changed."""
import functools
import hashlib
import json
import os
import re
import threading

import numpy as np

import mixes
import paths

VERSION = 2                                              # of the check: a new one checks every file again
CHECK_DIR = os.path.join(paths.ENGINES, "check")
RUN_DIR = os.path.join(paths.ENGINES, "plain")
TORCH_EXT = (".pth", ".pt", ".ckpt", ".safetensors")
SIZES = ((8, 200, 136), (16, 208, 144), (32, 224, 160), (64, 320, 192), (128, 384, 256))      # size rule, a test picture that has only that factor
MAX_CHECK = 1.5e12                                       # weights x pixels: more than that is read, not run (it would take minutes on the CPU)
_MEM = {}
_LOCK = threading.RLock()

FRAMES_BETWEEN = ("It makes new frames between two frames; it doesn't clean or upscale a picture.", "Nothing is wrong with the file: it belongs in a frame-rate tool.")
NEEDS_STATE = ("It needs its own previous result with every frame, so it only works from the first frame on, in order.", "Look for a version of the model that takes single pictures or a fixed number of frames.")
NEEDS_MASK = ("It fills in marked areas and needs a mask picture.", "Nothing is wrong with the file: it belongs in an inpainting tool.")
FACES = ("It repairs single cut-out faces, not whole pictures.", "Nothing is wrong with the file: it belongs in a face restoration tool.")


_SHA = {}                                                # path -> [time, size, sha]: a library of many big files is not read again for every look


def _sha_file():
    return os.path.join(CHECK_DIR, "files.json")


def _read_json(f):
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_json(f, d):
    try:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tmp = f"{f}.{os.getpid()}.{threading.get_ident()}.part"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(d, fh)
        os.replace(tmp, f)
    except OSError:
        pass


def sha_kept(path):
    """the file's sha when it was read before and has not changed since, else None"""
    path = os.path.normcase(os.path.abspath(path))
    try:
        st = os.stat(path)
    except OSError:
        return None
    with _LOCK:
        if not _SHA:
            _SHA.update(_read_json(_sha_file()) or {})
        k = _SHA.get(path)
    return k[2] if k and k[0] == st.st_mtime_ns and k[1] == st.st_size else None


def sha(path):
    s = sha_kept(path)
    if s:
        return s
    st = os.stat(path)
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    s = h.hexdigest()[:10]
    with _LOCK:
        have = _read_json(_sha_file()) or {}             # another program of this app may have added files
        have = {p: v for p, v in {**have, **_SHA}.items() if os.path.isfile(p)}
        have[os.path.normcase(os.path.abspath(path))] = [st.st_mtime_ns, st.st_size, s]
        _SHA.clear()
        _SHA.update(have)
        _write_json(_sha_file(), have)
    return s


def kept(path):
    """the answer of an earlier check, without reading the model (None = not checked yet)"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".safetensors":
        import dualmodel
    if ext == ".engine" or (ext == ".safetensors" and dualmodel.is_dual(path)):      # (said by the name or the file's header)
        return spec(path)
    s = sha_kept(path)
    d = _read_json(os.path.join(CHECK_DIR, s + ".json")) if s else None
    return d if d and d.get("version") == VERSION else None


# ---------------------------------------------------------------- the ONNX graph
ELEM = {1: "fp32", 10: "fp16", 16: "bf16", 2: "uint8", 11: "fp64", 3: "int8", 6: "int32", 7: "int64"}
NUM = {"level": re.compile(r"noise|sigma|level|denois|strength|qf|quality|jpeg|alpha|weight|ratio", re.I),
       "percent": re.compile(r"strength|alpha|weight|ratio", re.I), "time": re.compile(r"time|^t$|step", re.I),
       "state": re.compile(r"state|hidden|prev|memory|recurr|feedback|^h\d*$|^c\d*$|fea", re.I), "mask": re.compile(r"mask|hole|trimap", re.I),
       "between": re.compile(r"(img|image|frame|i|im|input)_?[01]$", re.I)}


def load_onnx(path):
    import onnx
    return onnx.load(path)


def _dims(v):
    return [d.dim_value if d.dim_value > 0 else 0 for d in v.type.tensor_type.shape.dim]      # 0 = free (a name, nothing, or -1)


def _inputs(m):
    init = {i.name for i in m.graph.initializer}
    return [i for i in m.graph.input if i.name not in init]


def _first_conv(m, name):
    """input channels of the first convolution behind an input whose channel count the file does not say"""
    init = {i.name: i for i in m.graph.initializer}
    reach = {name}
    for n in m.graph.node:
        if any(x in reach for x in n.input):
            if n.op_type == "Conv" and n.input[0] in reach and n.input[1] in init:
                g = next((a.i for a in n.attribute if a.name == "group"), 1)
                return init[n.input[1]].dims[1] * g
            if n.op_type in ("Cast", "Mul", "Sub", "Add", "Div", "Pad", "Identity", "Transpose"):
                reach.update(n.output)
    return 0


def _picture(v, m):
    """an input / output that holds a picture -> {rank, nhwc, c, h, w, t, batch} or None"""
    d = _dims(v)
    if len(d) == 5:                                      # [1,T,3,H,W] (T free or not); [1,3,T,H,W] is the other way round
        if d[2] in (1, 3) or d[1] not in (1, 3):
            return {"rank": 5, "nhwc": False, "t": d[1], "c": d[2] or 3, "h": d[3], "w": d[4], "batch": d[0], "tc": False}
        return {"rank": 5, "nhwc": False, "t": d[2], "c": d[1], "h": d[3], "w": d[4], "batch": d[0], "tc": True}
    if len(d) not in (3, 4):
        return None
    b, r = (d[0], d[1:]) if len(d) == 4 else (1, d)
    if r[2] in (1, 3, 4) and r[0] not in (1, 2, 3, 4, 6, 9, 12, 15):
        return {"rank": len(d), "nhwc": True, "c": r[2], "h": r[0], "w": r[1], "t": None, "batch": b, "tc": False}
    return {"rank": len(d), "nhwc": False, "c": r[0] or (_first_conv(m, v.name) if m is not None else 0), "h": r[1], "w": r[2], "t": None, "batch": b, "tc": False}


def _bad(sp, why):
    sp["problem"], sp["hint"] = why
    return sp


def name_scale(path):
    m = re.search(r"(?:^|[_\-. ])(\d)x(?=[_\-. A-Z]|$)|^(\d)x|(?:^|[_\-. ])x(\d)(?=[_\-. ]|$)", os.path.splitext(os.path.basename(path))[0], re.I)
    s = int(next(g for g in m.groups() if g)) if m else None
    return s if s in (1, 2, 3, 4, 8) else None


def read_onnx(path, m=None):
    """what the file itself says (no run)"""
    import onnx
    sp = {"kind": "onnx", "arch": None, "problem": None, "hint": "", "checked": False, "scale": name_scale(path), "fixed": None, "precision": "fp32", "input_name": "input",
          "colour": "rgb", "channels": 3, "noise": False, "level": None, "ref": False, "frames": None, "vsr": False, "layout": "image", "range": "1", "multiple": 8,
          "square": False, "wrap": False, "nhwc": False, "rank": 4, "u8": False, "batch": 1, "tile_batch": False, "numbers": [], "second": None, "output": None, "note": ""}
    try:
        m = m or onnx.load(path, load_external_data=False)
    except Exception:                                    # noqa: BLE001
        return _bad(sp, ("The file is damaged or isn't an ONNX model.", "Download or export it again."))
    if any(n.domain == "trt" or "Dual" in n.op_type for n in m.graph.node):
        return _bad(sp, ("It was written by dual-convert for its own engine builder.", "Add the original DUAL .safetensors file instead; EVA builds the engine from it."))
    ins = _inputs(m)
    pics = [(v, p) for v in ins if (p := _picture(v, m)) and (p["h"] != 1 or p["w"] != 1) and p["c"] < 128]
    if not pics:
        return _bad(sp, ("It doesn't take a picture.", "This isn't an upscale or restore model."))
    v, p = pics[0]
    others = [x for x in ins if x is not v]
    sp["input_name"] = v.name
    sp["weights"] = mixes.saved_in(m)
    sp["params"] = int(sum(int(np.prod(i.dims)) if i.dims else 1 for i in m.graph.initializer))
    el = v.type.tensor_type.elem_type
    sp["precision"] = ELEM[el] if el in (10, 16) else "fp32"
    sp["io"] = ELEM.get(el, "?")
    sp["u8"], sp["nhwc"], sp["rank"] = el in (2, 3), p["nhwc"], p["rank"]
    if p["w"] and p["h"]:
        sp["fixed"] = [p["w"], p["h"]]
    sp["batch"] = p["batch"] or 1
    states = [x for x in others if NUM["state"].search(x.name) and len(_dims(x)) >= 3]
    outs = list(m.graph.output)
    if states or (len(others) == 1 and _picture(others[0], m) and len(outs) == 2 and not NUM["mask"].search(others[0].name)
                  and NUM["state"].search(others[0].name + " " + outs[1].name)):
        return _bad(sp, NEEDS_STATE)
    c = p["c"] or 3
    if p["rank"] == 5:
        sp.update(layout="5d", frames=p["t"] or None, vsr=True, channels=p["c"], tc=p["tc"], colour="gray" if p["c"] == 1 else "rgb")
    else:
        o_pic = [q for o in outs if (q := _picture(o, None))]
        oc = next((q["c"] for q in o_pic if q["c"]), 0)
        if c == 1:
            sp["colour"] = "gray"
        elif c == 2:
            sp.update(colour="gray", noise=True)
        elif c == 4:
            sp.update(colour="rgba") if oc == 4 else sp.update(noise=True)      # 3 channels out: the 4th is the noise map (DPIR / FFDNet)
        elif c == 6:
            sp["ref"] = True                             # picture + a second picture (colour guides); two frames is not a middle frame
        elif c in (7, 8, 11):
            return _bad(sp, FRAMES_BETWEEN)
        elif c > 3 and c % 3 == 0:
            sp.update(layout="4d", frames=c // 3, vsr=True)
        elif c != 3:
            return _bad(sp, (f"It takes {c} channels, and the file doesn't say what they are.", "Ask for a version that takes RGB pictures."))
    for x in others:
        q = _picture(x, m)
        if q and q["rank"] == p["rank"] and (q["c"] or 3) in (1, 3) and len(_dims(x)) >= 3 and not (len(_dims(x)) == 4 and _dims(x)[2:] == [1, 1]):
            if NUM["mask"].search(x.name) or (q["c"] == 1 and c == 3 and not NUM["level"].search(x.name)):
                return _bad(sp, NEEDS_MASK)
            if NUM["between"].search(x.name) and NUM["between"].search(v.name) or any(NUM["time"].search(y.name) for y in others):
                return _bad(sp, FRAMES_BETWEEN)
            if NUM["level"].search(x.name) and q["c"] == 1:              # a noise map as an input of its own
                sp["numbers"].append({"name": x.name, "map": True, "type": x.type.tensor_type.elem_type, "shape": [], "level": True})
                sp["noise"] = True
                continue
            if sp["second"] or sp["vsr"]:
                return _bad(sp, ("It takes several different pictures at once.", "EVA can give a model one picture, one second picture, or neighbouring frames."))
            sp["second"], sp["ref"] = x.name, True
        else:
            lv = bool(NUM["level"].search(x.name)) and not any(n.get("level") for n in sp["numbers"])
            sp["numbers"].append({"name": x.name, "map": False, "type": x.type.tensor_type.elem_type, "shape": [k or 1 for k in _dims(x)], "level": lv})
            sp["noise"] = sp["noise"] or lv
    if sp["noise"]:
        nm = next((n["name"] for n in sp["numbers"] if n.get("level")), "")
        sp["level"] = {"label": "Strength (model)", "unit": 100, "default": 100} if NUM["percent"].search(nm) else {"label": "Noise level", "unit": 255, "default": 15}
    if not sp["vsr"]:
        base = {"gray": 1, "rgba": 4}.get(sp["colour"], 3)
        sp["channels"] = base * (2 if sp["ref"] else 1) + (1 if sp["noise"] else 0)
    # which output is the picture: the rank and channels of one, else decided by the run
    cand = [o for o in outs if (q := _picture(o, None)) and q["rank"] in (p["rank"], 4) and q["c"] in (0, 1, 3, 4, 3 * (sp["frames"] or 1))]
    sp["output"] = (cand or outs)[0].name
    sp["outputs"] = [o.name for o in (cand or outs)]
    if sp["fixed"]:
        for o in cand[:1]:
            q = _picture(o, None)
            if q["w"] and q["w"] / sp["fixed"][0] == q["h"] / sp["fixed"][1]:
                s = q["w"] / sp["fixed"][0]
                sp["scale"] = int(s) if s == int(s) else s
    _set_wrap(sp, len(outs))
    return sp


def _set_wrap(sp, n_out=None):
    if n_out is not None:
        sp["n_out"] = n_out
    sp["wrap"] = bool(sp["nhwc"] or sp["u8"] or sp["rank"] == 3 or sp["batch"] > 1 or sp["range"] != "1" or sp["numbers"] or sp["second"] or sp.get("tc")
                      or sp.get("n_out", 1) > 1 or sp.get("io") in ("fp64", "int32", "int64"))


def plain_onnx(m, sp):
    """the model rewritten to ONE float input [1,C,H,W] (picture 0..1, then the noise map, then the second picture; video: as the model's own layout)
    and ONE output: the picture 0..1. m is changed."""
    from onnx import TensorProto, helper, numpy_helper
    g = m.graph
    v = next(i for i in g.input if i.name == sp["input_name"])
    el = v.type.tensor_type.elem_type
    ft = el if el in (TensorProto.FLOAT, TensorProto.FLOAT16) else TensorProto.FLOAT
    npf = np.float16 if ft == TensorProto.FLOAT16 else np.float32
    pre, post = [], []
    k = [0]

    def const(a):
        k[0] += 1
        n = f"eva_c{k[0]}"
        g.initializer.append(numpy_helper.from_array(np.asarray(a), n))
        return n

    def node(dest, op, ins, **kw):
        k[0] += 1
        o = f"eva_t{k[0]}"
        dest.append(helper.make_node(op, ins, [o], name=f"eva_n{k[0]}", **kw))
        return o
    vid, c = sp["vsr"], sp["channels"]
    base = c if vid else {"gray": 1, "rgba": 4}.get(sp["colour"], 3)
    x = "eva_in"
    cut = lambda src, a, b: node(pre, "Slice", [src, const(np.array([a], np.int64)), const(np.array([b], np.int64)), const(np.array([1], np.int64))])
    native = not sp["numbers"] and not sp["second"]      # the extra channels are the model's own (DRUNet: RGB + noise in one tensor)
    pic = x if vid or native else cut(x, 0, base)

    def shape_in(t, second=False):                        # one picture tensor NCHW 0..1 -> what the model takes
        if sp["range"] == "255" or sp["u8"]:
            t = node(pre, "Mul", [t, const(np.array(255, npf))])
        elif sp["range"] == "-1":
            t = node(pre, "Sub", [node(pre, "Mul", [t, const(np.array(2, npf))]), const(np.array(1, npf))])
        if sp["u8"]:
            t = node(pre, "Round", [t])
        if sp.get("tc"):
            t = node(pre, "Transpose", [t], perm=[0, 2, 1, 3, 4])
        if sp["batch"] > 1 and sp["tile_batch"]:
            t = node(pre, "Tile", [t, const(np.array([sp["batch"]] + [1] * (4 if sp["rank"] == 5 else 3), np.int64))])
        if sp["nhwc"]:
            t = node(pre, "Transpose", [t], perm=[0, 2, 3, 1])
        if sp["rank"] == 3:
            t = node(pre, "Squeeze", [t, const(np.array([0], np.int64))])
        if sp.get("io") in ("fp64", "int32", "int64"):
            t = node(pre, "Cast", [t], to=el)
        return t
    swap = {sp["input_name"]: shape_in(pic)}
    if sp["second"]:
        off = base + (1 if sp["noise"] else 0)
        swap[sp["second"]] = shape_in(cut(x, off, off + base))
    for n in sp["numbers"]:
        if n.get("level"):
            lv = cut(x, base, base + 1)
            if not n["map"]:                             # one number: read from the map's corner
                z = [const(np.array(q, np.int64)) for q in ([0, 0], [1, 1], [2, 3])]
                lv = node(pre, "Reshape", [node(pre, "Slice", [lv] + z), const(np.array(n["shape"] or [1], np.int64))])
                if not n["shape"]:
                    lv = node(pre, "Squeeze", [lv, const(np.array([0], np.int64))])
            whole = n["type"] in (TensorProto.INT32, TensorProto.INT64)
            if (sp["range"] == "255" or whole) and sp["level"]["unit"] == 255:
                lv = node(pre, "Mul", [lv, const(np.array(255, npf))])
            if n["type"] != ft:
                lv = node(pre, "Cast", [lv], to=n["type"])
            swap[n["name"]] = lv
        else:                                            # a number nobody can name: 1
            dt = helper.tensor_dtype_to_np_dtype(n["type"])
            swap[n["name"]] = const(np.ones(n["shape"], dt))
    for nd in g.node:
        for i, a in enumerate(nd.input):
            if a in swap:
                nd.input[i] = swap[a]
        if sp["u8"]:                                     # TensorRT has no 8-bit tensors: the same steps in float (a cast to 8 bit cuts the fraction off)
            for a in nd.attribute:
                if nd.op_type == "Cast" and a.name == "to" and a.i in (TensorProto.UINT8, TensorProto.INT8):
                    nd.op_type = "Floor"
                    del nd.attribute[:]
                    break
    out = sp["output"]
    o = swap.get(out, out)
    if sp["rank"] == 3:
        o = node(post, "Unsqueeze", [o, const(np.array([0], np.int64))])
    if sp["nhwc"]:
        o = node(post, "Transpose", [o], perm=[0, 3, 1, 2])
    if sp["batch"] > 1 and sp["tile_batch"]:
        o = node(post, "Slice", [o, const(np.array([0], np.int64)), const(np.array([1], np.int64)), const(np.array([0], np.int64))])
    if sp.get("io") in ("fp64", "int32", "int64"):
        o = node(post, "Cast", [o], to=ft)
    if sp["range"] == "255" or sp["u8"]:
        o = node(post, "Mul", [o, const(np.array(1 / 255, npf))])
    elif sp["range"] == "-1":
        o = node(post, "Mul", [node(post, "Add", [o, const(np.array(1, npf))]), const(np.array(0.5, npf))])
    post.append(helper.make_node("Identity", [o], ["eva_out"], name="eva_last"))
    nodes = pre + list(g.node) + post
    # only what leads to the picture stays (other outputs' layers would still be built)
    need, keep = {"eva_out"}, []
    for nd in reversed(nodes):
        if any(q in need for q in nd.output):
            keep.append(nd)
            need.update(q for q in nd.input if q)
            for a in nd.attribute:                       # loops / ifs use names from outside
                for sub in ([a.g] if a.HasField("g") else []) + list(a.graphs):
                    need.update(q for z in sub.node for q in z.input)
    keep = keep[::-1]
    keep = [helper.make_node(n.op_type, list(n.input), list(n.output), name=n.name) if n.op_type == "Floor" and not n.attribute else n for n in keep]
    del g.node[:]
    g.node.extend(keep)
    left = [i for i in g.initializer if i.name in need]
    del g.initializer[:]
    g.initializer.extend(left)
    del g.input[:], g.output[:], g.value_info[:]
    w, h = sp["fixed"] or (None, None)
    if vid and sp["layout"] == "5d":
        shp = [1, sp["frames"] or "t", c, h or "h", w or "w"]
        osh = None
    else:
        shp, osh = [1, 3 * sp["frames"] if vid else c, h or "h", w or "w"], [None, None, None, None]
    g.input.append(helper.make_tensor_value_info("eva_in", ft, shp))
    g.output.append(helper.make_tensor_value_info("eva_out", ft, osh))
    if sp["batch"] > 1 and not sp["tile_batch"]:
        pass                                             # the input simply says 1 now (checked by running it; tile_batch is the way out)
    return m


def bf16_to_fp32(m):
    """bf16 weights and casts as fp32 (ONNX Runtime has no bf16 on the CPU, TensorRT not for every layer)"""
    from onnx import TensorProto, numpy_helper
    for t in m.graph.initializer:
        if t.data_type == TensorProto.BFLOAT16:
            t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name))
    for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        if v.type.tensor_type.elem_type == TensorProto.BFLOAT16:
            v.type.tensor_type.elem_type = TensorProto.FLOAT
    for n in m.graph.node:
        for a in n.attribute:
            if a.name == "to" and a.i == TensorProto.BFLOAT16:
                a.i = TensorProto.FLOAT
            if a.name == "value" and a.t.data_type == TensorProto.BFLOAT16:
                a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32), a.t.name))
    return m


# ---------------------------------------------------------------- trying it
def test_picture(w, h, c=3):
    """a picture with slow and fast parts and a different tone in every channel, 0.1 .. 0.9"""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    p = np.stack([0.5 + 0.35 * np.sin(x / 31 + y / 47), 0.45 + 0.3 * np.cos(y / 23) + 0.05 * np.sin(x / 2.1), 0.2 + 0.6 * x / w])
    p[:, h // 3:h // 2, w // 4:w // 3] = 0.12
    p = np.clip(p, 0.1, 0.9)
    return p if c == 3 else p.mean(0, keepdims=True) if c == 1 else np.concatenate([p, np.ones((1, h, w), np.float32)])


@functools.lru_cache(maxsize=4)
def drawing(w, h):
    """a picture like a cel (flat colours, dark outlines, cel shadows, light grain), the same every time: the fp16 check compares on it.
    Measured 2026-12-22 against fp32 on frames of a DVD: it gives the verdict the real frames give (Cellhell 0.7 / real 0.35..0.6, DGA 2.0 / 1.0,
    GTv6 1.8 / 1..3 levels); the stripes of test_picture put Cellhell at 1.6 and would have run it at half its speed for nothing."""
    r = np.random.default_rng(7)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    s = max(w, h)
    p = np.stack([0.62 + 0.16 * y / h, 0.70 + 0.10 * y / h, 0.80 - 0.08 * x / w]).astype(np.float32)
    for k in range(14):
        cx, cy = r.uniform(0, w), r.uniform(0, h)
        a, b = r.uniform(.05, .2, 2) * s
        t, col = r.uniform(0, 3.1), r.uniform(.12, .9, 3).astype(np.float32)
        m = max(a, b) * 1.1 + 4                          # only the part of the picture this shape touches
        q = np.s_[max(0, int(cy - m)):int(cy + m) + 1, max(0, int(cx - m)):int(cx + m) + 1]
        X, Y = x[q] - cx, y[q] - cy
        u, v = X * np.cos(t) + Y * np.sin(t), -X * np.sin(t) + Y * np.cos(t)
        e = (np.sqrt((u / a) ** 2 + (v / b) ** 2) + 0.06 * np.sin(4 * np.arctan2(v, u) + k) - 1) * min(a, b)
        shade = 1 - 0.18 * np.clip((u / a + 0.2) * 6, 0, 1)
        inside, line = np.clip(0.5 - e, 0, 1), np.clip(1.4 - np.abs(e), 0, 1) * 0.85
        c = p[(slice(None),) + q]
        c = c * (1 - inside) + (col[:, None, None] * shade) * inside
        p[(slice(None),) + q] = c * (1 - line) + 0.09 * line
    p += r.normal(0, .008, (1, h, w)).astype(np.float32)
    return np.clip(p, 0.02, 0.98).astype(np.float32)


def _tone(a, n=6):
    """the picture as n x n mean tones"""
    c, h, w = a.shape
    return np.stack([[[a[q, i * h // n:(i + 1) * h // n, j * w // n:(j + 1) * w // n].mean() for j in range(n)] for i in range(n)] for q in range(c)])


def feed(sp, w, h):
    """(the test picture as the plain input, the picture itself)"""
    c = {"gray": 1, "rgba": 4}.get(sp["colour"], 3)
    p = test_picture(w, h, c)
    if sp["vsr"]:
        t = sp["frames"] or 5
        return (np.stack([p] * t)[None] if sp["layout"] == "5d" else np.concatenate([p] * t)[None]).astype(np.float32), p
    parts = [p] + ([np.full((1, h, w), 15 / 255, np.float32)] if sp["noise"] else []) + ([p] if sp["ref"] else [])
    return np.concatenate(parts)[None].astype(np.float32), p


def judge(sp, p, o):
    """an output of the test run -> (scale, tone error) or None when it is not that picture"""
    o = np.asarray(o, np.float32)
    if o.ndim == 5:
        o = o[:, o.shape[1] // 2]
    if o.ndim != 4:
        return None
    if sp["vsr"] and o.shape[1] == 3 * (sp["frames"] or 5):
        t = sp["frames"] or 5
        o = o[:, 3 * (t // 2):3 * (t // 2) + 3]
    c, h, w = p.shape
    s = o.shape[-1] / w
    if o.shape[-2] / h != s or s <= 0 or o.shape[1] not in (1, 3, 4) or not np.isfinite(o).all():
        return None
    a, b = _tone(p[:min(c, 3)]), _tone(o[0][:3])
    if a.shape[0] != b.shape[0]:
        a, b = a.mean(0), b.mean(0)
    return s, float(np.abs(a - b).mean())


def _ort(m):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(2, min(6, (os.cpu_count() or 4) // 3))
    so.log_severity_level = 4
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])


def _try_onnx(path, sp):
    """run the test picture; fills scale, size rule, value range, output. Returns the last error (None = it ran)"""
    import copy
    src = bf16_to_fp32(load_onnx(path))
    err = None

    def run(cfg, w, h):
        q = dict(cfg)
        _set_wrap(q)
        q["batch_first"] = True
        mm = plain_onnx(copy.deepcopy(src), dict(q, input_name=sp["input_name"]))
        s = _ort(mm)
        x, p = feed(q, w, h)
        i = s.get_inputs()[0]
        o = s.run(None, {i.name: x.astype(np.float16) if "float16" in i.type else x})[0]
        return judge(q, p, o)
    sizes = [(8, *sp["fixed"])] if sp["fixed"] else list(SIZES) + [(8, 256, 256)]
    batches = (False, True) if sp["batch"] > 1 else (False,)
    for mult, w, h in sizes:
        for tb in batches:
            for out in sp["outputs"]:
                try:
                    r = run(dict(sp, tile_batch=tb, output=out), w, h)
                except Exception as e:                   # noqa: BLE001 - this size / output does not work: the next one
                    err = str(e)
                    continue
                if not r:
                    err = err or "no output has the shape of the picture"
                    continue
                sp.update(tile_batch=tb, output=out, multiple=mult if not sp["fixed"] else 8, square=not sp["fixed"] and w == h, checked=True,
                          scale=int(r[0]) if r[0] == int(r[0]) else round(r[0], 4), tone=round(r[1], 3))
                if not sp["u8"] and r[1] > 0.06:         # the tones moved: other value ranges
                    best = r[1]
                    for rg in ("255", "-1"):
                        try:
                            q = run(dict(sp, range=rg), w, h)
                        except Exception:                # noqa: BLE001
                            continue
                        if q and q[1] < 0.5 * best and q[1] < 0.15:
                            best, sp["range"], sp["tone"] = q[1], rg, round(q[1], 3)
                return None
    return err or "it did not run"


def _short(e):
    e = re.sub(r"\s+", " ", re.sub(r"\[ONNXRuntimeError\]|: \d+ : [A-Z_]+ :", "", str(e))).strip()
    return e[:180]


# ---------------------------------------------------------------- PyTorch files
def load_torch(path):
    """(kind, network, spandrel's description or None). Raises ValueError with a plain reason."""
    import warnings
    ext = os.path.splitext(path)[1].lower()
    import spandrel
    import torch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            d = spandrel.ModelLoader().load_from_file(path)
            return "pytorch", d.model, d
        except spandrel.UnsupportedModelError:
            why = "EVA doesn't know this kind of network, and the file only holds its weights."
        except Exception as e:                           # noqa: BLE001
            why = f"The file is damaged or isn't a model. ({_short(e)})"
        if ext == ".pt":
            try:
                net = torch.jit.load(path, map_location="cpu").eval()
                return "torchscript", net, None
            except Exception:                            # noqa: BLE001
                pass
    raise ValueError(why)


def read_torch(path):
    import spandrel
    import torch
    sp = {"kind": "pytorch", "arch": None, "problem": None, "hint": "", "checked": False, "scale": name_scale(path), "fixed": None, "precision": "fp32", "input_name": "in0",
          "colour": "rgb", "channels": 3, "noise": False, "level": None, "ref": False, "frames": None, "vsr": False, "layout": "image", "range": "1", "multiple": 8,
          "square": False, "wrap": False, "minimum": 0, "note": ""}
    try:
        kind, net, d = load_torch(path)
    except ValueError as e:
        if "damaged" in str(e):
            sp["detail"] = str(e)
            return _bad(sp, ("The file is damaged or isn't a model.", "Download it again."))
        return _bad(sp, (str(e), "Use the model's .onnx version, or export it to ONNX with the program it was trained in (traiNNer-redux, neosr) or chaiNNer."))
    sp["kind"] = kind
    if d is not None:
        sp["arch"] = d.architecture.name
        if not isinstance(d, spandrel.ImageModelDescriptor):
            return _bad(sp, NEEDS_MASK)
        if d.purpose == "FaceSR":
            return _bad(sp, FACES)
        r = d.size_requirements
        sp.update(scale=d.scale, precision="fp16" if d.supports_half else "fp32", multiple=max(8, _lcm8(r.multiple_of)), square=bool(r.square), minimum=int(r.minimum or 0), checked=True)
        c, drunet = d.input_channels, d.architecture.id == "DRUNet"
        if drunet and c:                                 # RGB (or grey) + a noise map; spandrel would fix the noise level
            sp.update(noise=True, level={"label": "Noise level", "unit": 255, "default": 15})
        if c in (0, 1):
            sp["colour"] = "gray"
        elif c == 4:
            sp["colour"] = "rgba"
        elif c != 3:
            return _bad(sp, (f"It takes {c} channels, and the file doesn't say what they are.", "Ask for a version that takes RGB pictures."))
        sp["channels"] = {"gray": 1, "rgba": 4}.get(sp["colour"], 3) + (1 if sp["noise"] else 0)
        return sp
    c = next((q.shape[1] for q in net.parameters() if q.dim() == 4), 3)
    if c not in (1, 3, 4):
        return _bad(sp, (f"It takes {c} channels, and the file doesn't say what they are.", "Use the model's .onnx version."))
    sp.update(colour={1: "gray", 4: "rgba"}.get(c, "rgb"), channels=c)
    err = None
    for mult, w, h in list(SIZES) + [(8, 256, 256)]:
        x, p = feed(sp, w, h)
        try:
            with torch.no_grad():
                o = net(torch.from_numpy(x))
            o = o[0] if isinstance(o, (tuple, list)) else o
            r = judge(sp, p, o.float().numpy())
        except Exception as e:                           # noqa: BLE001
            err = str(e)
            continue
        if r:
            sp.update(scale=int(r[0]) if r[0] == int(r[0]) else round(r[0], 4), multiple=mult, square=w == h, tone=round(r[1], 3), checked=True)
            return sp
    return _bad(sp, (f"The test picture didn't go through it ({_short(err or 'no picture came out')}).", "Use the model's .onnx version."))


def _lcm8(n):
    import math
    return math.lcm(8, max(1, int(n or 1)))


# ---------------------------------------------------------------- the answer, kept
def spec(path, check=True):
    """see the top of the file. check=False: the kept answer, or what the file says without running it"""
    path = os.path.abspath(path)
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    with _LOCK:
        s = _MEM.get(key)
    if s and (s.get("done") or not check):
        return s
    import dualmodel
    if dualmodel.is_dual(path):
        d = dualmodel.spec(path)
        s = {"kind": "dual", "arch": "DUAL " + str(d.get("preset") or "?").capitalize(), "scale": d.get("scale"), "fixed": d.get("fixed"), "precision": "fp32", "channels": 3,
             "input_name": "input_aligned_4", "layout": "image", "frames": None, "vsr": False, "engine_file": d.get("engine"), "routing": d.get("routing"), "problem": None,
             "hint": "", "checked": True, "colour": "rgb", "noise": False, "level": None, "ref": False, "range": "1", "multiple": 8, "square": False, "wrap": False, "note": "", "done": True}
        _MEM[key] = s
        return s
    ext = os.path.splitext(path)[1].lower()
    if ext == ".engine":
        return {"kind": "engine", "problem": "It's a finished TensorRT engine, which only runs with the TensorRT version it was built with.",
                "hint": "Add the .onnx file it was built from; EVA builds its own engine.", "scale": None, "fixed": None, "precision": "?", "channels": 3, "vsr": False, "layout": "image",
                "frames": None, "input_name": "input", "colour": "rgb", "noise": False, "level": None, "ref": False, "range": "1", "multiple": 8, "square": False, "wrap": False,
                "checked": True, "arch": None, "note": "", "done": True}
    tag = sha(path)
    f = os.path.join(CHECK_DIR, tag + ".json")
    s = _read_json(f)
    if s and s.get("version") != VERSION:
        s = None
    if s is None:
        if ext == ".onnx":
            s = read_onnx(path)
            if check and not s["problem"] and (not s["fixed"] or s["fixed"][0] * s["fixed"][1] * s.get("params", 0) <= MAX_CHECK):
                try:
                    err = _try_onnx(path, s)
                except ImportError:                      # no ONNX Runtime here: only read
                    err = None
                except Exception as e:                   # noqa: BLE001
                    err = str(e)
                if err:
                    s["note"] = f"The quick test didn't work ({_short(err)}). It is tried again on the graphics card when you use it."
                _set_wrap(s)
        elif not check:                                  # reading a .pth means loading it: only when it is asked for
            return {"kind": "pytorch", "arch": None, "problem": None, "hint": "", "checked": False, "scale": name_scale(path), "fixed": None, "precision": "fp32", "channels": 3,
                    "input_name": "in0", "layout": "image", "frames": None, "vsr": False, "colour": "rgb", "noise": False, "level": None, "ref": False, "range": "1", "multiple": 8,
                    "square": False, "wrap": False, "note": ""}
        else:
            s = read_torch(path)
        s["version"] = VERSION
        if not check:
            _MEM[key] = s
            return s
        s["done"] = True
        _write_json(f, s)
    s["done"] = True
    with _LOCK:
        _MEM[key] = s
    return s


def with_choices(sp, eng):
    """the spec with what the user corrected (engine settings range / bgr)"""
    r = (eng or {}).get("range") or "auto"
    if r in ("1", "255", "-1") and r != sp["range"] and sp["kind"] != "dual" and not sp.get("u8"):
        sp = dict(sp, range=r)
        if sp["kind"] == "onnx":
            _set_wrap(sp)
    return sp


def _run_path(path, sp):
    keys = ("range", "output", "tile_batch", "input_name", "second", "batch", "rank", "nhwc", "u8")
    tag = hashlib.sha1(json.dumps([VERSION, sha(path)] + [sp.get(k) for k in keys]).encode()).hexdigest()[:10]
    return os.path.join(RUN_DIR, tag, os.path.basename(path))


def kept_files(path):
    """what the checks and runs of this file left in engines\\ (its answer, its run notes, the rewritten copies)"""
    s, sp = sha_kept(path), kept(path)
    if not s:
        return []
    out = [os.path.join(CHECK_DIR, s + e) for e in (".json", ".run.json", ".options.json", ".mix.json")]
    if sp and sp.get("kind") == "onnx" and not sp.get("problem"):
        out += [_run_path(path, dict(sp, range=r)) for r in ("1", "255", "-1")]
    return [f for f in out if os.path.isfile(f)]


def forget(files):
    for f in files:
        try:
            os.remove(f)
            if f.startswith(RUN_DIR):
                os.rmdir(os.path.dirname(f))
        except OSError:
            pass


def run_file(path, sp):
    """the ONNX the runners get (the file itself when nothing has to change)"""
    if sp["kind"] != "onnx" or not sp["wrap"]:
        return path
    out = _run_path(path, sp)
    if not os.path.isfile(out):
        import onnx
        os.makedirs(os.path.dirname(out), exist_ok=True)
        m = plain_onnx(load_onnx(path), sp)
        tmp = f"{out}.{os.getpid()}.part"
        onnx.save(m, tmp)
        os.replace(tmp, out)
    return out


def words(sp):
    """one line for people: what it does"""
    s = sp.get("scale")
    what = "AI model" if not s else "1x restorer" if s == 1 else f"{s:g}x upscaler" if s > 1 else f"makes the picture smaller ({s:g}x)"
    more = []
    if sp.get("vsr"):
        more.append(f"looks at {sp.get('frames') or 5} frames")
    if sp.get("colour") == "gray":
        more.append("works on brightness, keeps your colours")
    if sp.get("noise"):
        more.append("has a noise level")
    if sp.get("ref"):
        more.append("takes a second picture")
    if sp.get("fixed"):
        more.append(f"one size, {sp['fixed'][0]}×{sp['fixed'][1]}")
    return " · ".join([what] + more)
