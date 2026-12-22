"""AI upscaling step: run your own models inside EVA toolkit.

What a model wants is found out by anymodel.py (channels, value range, frames, noise level, second picture, sizes, scale); here it is run:
  run_model   the picture in the model's form (colour, noise map, second picture), padded to a size it accepts, and back
  _Model      which program runs it, in this order: TensorRT, then ONNX Runtime (DirectML, then the CPU) for .onnx files, PyTorch for .pth files.
              What did not work is said and remembered (engines\\check\\<sha>.run.json), so the next run goes straight to what works. A
              picture too big for the graphics memory, or for a fixed-size model, is done in overlapping tiles.
Fixed-size models at least as big as the picture get the picture resized to exactly their size first (720x480 NTSC 4:3 -> 720x540 square
pixels, as VapourKit does); size-free models run at the picture's size.
Models are applied one after another (a 1x clean-up model, then a 2x upscaler, ...). Strength < 1 blends
the model's result with a plain Spline36 resize of its input.
"""
import hashlib
import json
import os
import sys
import threading
import time

import numpy as np
import vapoursynth as vs

import anymodel
import mixes
import nnbackend
import trtbuild

core = vs.core
ENGINE_DIR = nnbackend.ENGINE_DIR
_LOCK = threading.Lock()
_CACHE = {}

# Engine build settings, chosen in the dialog that opens when a model is loaded (GUI: AI upscale step).
ENGINE = {
    "precision": "fp16",      # fp16 (fast, like VapourKit's default engines) / bf16 (as fast, fp32's range: no
                              # overflow, a little less fine) / fp32 (exact, slower)
    "opt_level": 3,           # TensorRT builder optimisation level 0-5: higher = longer build, sometimes faster engine
    "workspace": 0,           # MB of GPU memory TensorRT may use while choosing kernels (0 = TensorRT's default: up to all the GPU has;
                              # a fixed 4 GB was too little for big models: DUAL at 1080 lines needs more)
    "sparse": False,          # allow sparse-weight kernels (only models pruned 2:4 profit)
    "tiling": "none",         # TensorRT tiling optimisation: none / fast / moderate / full (a longer build, sometimes less memory traffic)
    "tf32": True,             # fp32 only: allow TF32 tensor cores (faster, ~fp16-like rounding inside convolutions)
    "type": "image",          # image (one frame in) / vsr (video model: several frames in, the middle one out)
    "shape": "dynamic",       # dynamic (one engine for a range of sizes) / static (one engine per picture size)
    "frames": 0,              # vsr: frames the model takes (0 = from the model / the command)
    "fixed_input": None,      # (W, H) typed in the command as --shapes=input:1x3xHxW with numbers: the engine's exact input size,
                              # the picture is resized to it first (like a fixed-size ONNX model); None = follows the picture
    "range": "auto",          # values the model takes: auto (measured, anymodel.py) / 1 (0..1) / 255 (0..255) / -1 (-1..1)
    "bgr": False,             # the model wants blue first
    "mix": "",                # fp16 / bf16: which layers stay in fp32 (mixes.py): "" none / balanced / fine / xfine
    "fast": False,            # picked in the library's list: also when it changes the picture a little (FP16_MAX_FAST)
    "big": "auto",            # a fixed-size model smaller than the picture: auto = overlapping tiles / tile = always tiles / resize = shrink the picture
    "dual_routing": "standard",   # DUAL models (dualmodel.py): standard, or routing-na for a model trained with routing_na: true
    "args": "",               # TensorRT build parameters in trtexec syntax (the dialog writes them; they win)
}
PRESETS = {
    "balanced": {"precision": "fp16", "opt_level": 3, "workspace": 0, "tf32": True},
    "max_speed": {"precision": "fp16", "opt_level": 5, "workspace": 0, "tf32": True},
    "quick_build": {"precision": "fp16", "opt_level": 1, "workspace": 0, "tf32": True},
    "safe_speed": {"precision": "bf16", "opt_level": 3, "workspace": 0, "tf32": True},
    "exact": {"precision": "fp32", "opt_level": 3, "workspace": 0, "tf32": False},
}


def parse_args(args):
    """trtexec-style build parameters -> settings. Understood: --minShapes / --optShapes / --maxShapes /
    --shapes=<input>:1x3xHxW (H / W may be letters = the picture size: static), --builderOptimizationLevel=N,
    --fp16 / --bf16 (none = fp32), --memPoolSize=workspace:NNNNM, --noTF32. --saveEngine is ignored (engines
    are kept in engines/). Unknown flags are reported, not fatal."""
    out, unknown = {}, []
    dims = lambda v: tuple(int(x) if x.isdigit() else None for x in v.split(":", 1)[-1].split("x"))
    prec = "fp32"
    for tok in str(args or "").split():
        k, _, v = tok.partition("=")
        if k in ("--minShapes", "--optShapes", "--maxShapes", "--shapes"):
            out[k[2:5].lower() if k != "--shapes" else "shapes"] = dims(v)
            d = dims(v)
            if k == "--shapes" and len(d) == 4 and d[2] and d[3]:          # numbers, not the letters H and W: an exact size (multiples of 8)
                out["fixed_input"] = ((d[3] + 7) // 8 * 8, (d[2] + 7) // 8 * 8)
        elif k == "--builderOptimizationLevel":
            out["opt_level"] = int(v)
        elif k == "--fp16":
            prec = "fp16"
        elif k == "--bf16":
            prec = "bf16"
        elif k == "--memPoolSize" and v.startswith("workspace:"):
            n = v.split(":", 1)[1].upper().rstrip("B")
            out["workspace"] = int(float(n[:-1]) * (1024 if n.endswith("G") else 1)) if n[-1] in "MG" else int(n) >> 20
        elif k == "--noTF32":
            out["tf32"] = False
        elif k == "--sparsity":
            out["sparse"] = v.lower() == "enable"
        elif k == "--tilingOptimizationLevel":
            out["tiling"] = {"0": "none", "1": "fast", "2": "moderate", "3": "full"}.get(v, v.lower() if v.lower() in ("none", "fast", "moderate", "full") else "none")
        elif k in ("--saveEngine", "--onnx"):
            pass
        elif tok:
            unknown.append(tok)
    out["precision"] = prec
    if "shapes" in out:
        out["shape"] = "static"
    elif all(x in out for x in ("min", "opt", "max")):
        out["shape"] = "dynamic"
        if None in out["min"] + out["opt"] + out["max"]:
            out["shape"] = "static"
    out["unknown"] = unknown
    return out


def engine_settings(m):
    e = dict(ENGINE)
    e.update({k: v for k, v in (m.get("engine") or {}).items() if k in ENGINE and v is not None})
    e["profile"] = None
    if e.get("args"):
        p = parse_args(e["args"])
        for k in ("precision", "opt_level", "workspace", "tf32", "shape", "sparse", "tiling"):
            if k in p:
                e[k] = p[k]
        e["fixed_input"] = p.get("fixed_input")
        if p.get("shape") == "dynamic":
            e["profile"] = (p["min"], p["opt"], p["max"])
            if len(p["opt"]) == 5:
                e["frames"] = p["opt"][1]
            elif len(p["opt"]) == 4 and p["opt"][1] > 3 and p["opt"][1] % 3 == 0:
                e["frames"] = p["opt"][1] // 3
        elif "shapes" in p:
            s = p["shapes"]
            if len(s) == 5 and s[1]:
                e["frames"] = s[1]
    e["opt_level"] = int(max(0, min(5, int(e["opt_level"]))))
    e["workspace"] = 0 if int(e["workspace"]) <= 0 else int(max(512, min(65536, int(e["workspace"]))))
    e["tiling"] = e["tiling"] if e.get("tiling") in ("none", "fast", "moderate", "full") else "none"
    e["sparse"] = bool(e.get("sparse"))
    e["mix"] = e["mix"] if e.get("mix") in mixes.MIXES and e["precision"] != "fp32" else ""
    if e["mix"]:
        e["tf32"] = True                                 # (the fp32 layers of a mix: measured with it)
    return e


_sha = anymodel.sha


def info(path):
    """What the model is and wants (anymodel.spec), for the runners and the window."""
    d = dict(anymodel.spec(path))
    d["fixed"] = tuple(d["fixed"]) if d.get("fixed") else None
    return d


# ---------------------------------------------------------------- runners: [1,3,H,W] torch cuda float -> [1,3,h,w] float
FP32_OPS = ["Softmax", "ReduceMean", "ReduceSum", "Pow", "Sqrt", "Reciprocal", "Exp", "Erf",
            "ReduceL2", "ReduceSumSquare"]     # plain fp16: kept in fp32 where the file lists the type of every value. Most exports
#             don't, and then the converter leaves them in fp16 without a word (found 2026-12-22) - mixes.py keeps its layers for real.
#             Not changed here: the fp16 engines people have were built this way, and "Fastest" is measured as it is
CONV_VERSION = {"fp16": 3, "bf16": 4, "fp32": ""}     # 3 = Clip limits follow the data (2026-11-22); bf16 4 = mixes.py (2026-12-22)
FP16_MAX_DIFF = 0.75        # mean 8-bit levels: above this the fp16 engine is not used (see _fp16_check)
FP16_MAX_FAST = 5.0         # the same for an option picked in the library: only a broken picture is refused


def engine_tag(file, eng, weights="fp32"):
    """what an engine is built from and how, for its file name (engines.py reads it back). file: the .onnx it is built from; weights: what
    that file is saved in"""
    p = eng["precision"] if eng["precision"] in ("fp16", "bf16", "fp32") else "fp16"
    conv = 1 if p == "fp32" and weights == "fp16" else CONV_VERSION[p]      # (fp32 from an fp16 file: until 2026-12-22 it stayed fp16)
    return (_sha(file) + {"fp16": "hc", "bf16": "bc", "fp32": "f"}[p] + f"{conv}{mixes.tag(eng.get('mix'))}o{eng['opt_level']}"
            + ("n" if p == "fp32" and not eng["tf32"] else "") + ("s" if eng.get("sparse") else "")
            + {"fast": "t1", "moderate": "t2", "full": "t3"}.get(eng.get("tiling"), ""))


def _to_bf16(m):
    """fp16 graph (from the fp16 conversion) -> bf16: same layers in reduced precision, fp32's range."""
    from onnx import TensorProto, numpy_helper

    def bf16_tensor(arr, name):
        a = np.ascontiguousarray(arr.astype(np.float32))
        u = a.view(np.uint32)
        r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)          # round to nearest even
        t = TensorProto()
        t.name, t.data_type = name, TensorProto.BFLOAT16
        t.dims.extend(a.shape)
        t.raw_data = r.tobytes()
        return t
    for t in m.graph.initializer:
        if t.data_type == TensorProto.FLOAT16:
            t.CopyFrom(bf16_tensor(numpy_helper.to_array(t), t.name))
    for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        if v.type.tensor_type.elem_type == TensorProto.FLOAT16:
            v.type.tensor_type.elem_type = TensorProto.BFLOAT16
    for n in m.graph.node:
        for a in n.attribute:
            if a.name == "to" and a.i == TensorProto.FLOAT16:
                a.i = TensorProto.BFLOAT16
            if a.name == "value" and a.t.data_type == TensorProto.FLOAT16:
                a.t.CopyFrom(bf16_tensor(numpy_helper.to_array(a.t), a.t.name))
    return m


def _fix_mixed_types(m):
    """After the fp16 conversion: an element-wise op or MatMul with one float and one half input ("must have same input
    types", the DUAL models' attention: the model's own Cast(to=float32) next to a converted weight) made TensorRT refuse
    the whole file. The float input gets a cast to half (fp16 here, bf16 after _to_bf16); repeated until none is left,
    because a cast changes what the next node sees."""
    import onnx
    from onnx import TensorProto, helper
    ops = {"Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Where", "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual",
           "MatMul", "Gemm", "Concat", "Sum", "Conv", "ConvTranspose"}
    for _ in range(12):
        try:
            inf = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False, data_prop=False)
        except Exception:                                # noqa: BLE001
            return m
        ty = {}
        for v in list(inf.graph.input) + list(inf.graph.output) + list(inf.graph.value_info):
            ty[v.name] = v.type.tensor_type.elem_type
        for i in inf.graph.initializer:
            ty[i.name] = i.data_type
        for n in inf.graph.node:                          # outputs the inference left out: Constants, Casts
            if n.op_type == "Cast" and n.output[0] not in ty:
                for a in n.attribute:
                    if a.name == "to":
                        ty[n.output[0]] = a.i
        new_nodes, fixed = [], 0
        for n in m.graph.node:
            if n.op_type in ("LayerNormalization", "InstanceNormalization", "GroupNormalization", "BatchNormalization") and n.input                     and ty.get(n.input[0]) == TensorProto.FLOAT:        # a norm kept in fp32: its scale / bias follow the data
                for k, x in enumerate(n.input[1:], 1):
                    if x and ty.get(x) == TensorProto.FLOAT16:
                        c = f"{x}__f{fixed}"
                        new_nodes.append(helper.make_node("Cast", [x], [c], name=f"fixf_{n.name}_{k}", to=TensorProto.FLOAT))
                        n.input[k] = c
                        fixed += 1
            if n.op_type in ops:
                ins = [x for x in (n.input[1:] if n.op_type == "Where" else n.input) if x]
                kinds = {ty.get(x) for x in ins}
                if TensorProto.FLOAT in kinds and TensorProto.FLOAT16 in kinds:
                    for k, x in enumerate(n.input):
                        if x and ty.get(x) == TensorProto.FLOAT and not (n.op_type == "Where" and k == 0):
                            c = f"{x}__h{fixed}"
                            new_nodes.append(helper.make_node("Cast", [x], [c], name=f"fixh_{n.name}_{k}", to=TensorProto.FLOAT16))
                            n.input[k] = c
                            fixed += 1
            new_nodes.append(n)
        if not fixed:
            break
        del m.graph.node[:]
        m.graph.node.extend(new_nodes)
    return m


def _fix_clip_types(m):
    """After the fp16 conversion: a Clip whose min / max come from the model's own Cast(to=float32) (FDAT's attention
    clamps its L2 norm that way) got half data with a float limit - TensorRT refused the whole file ("MAX must have
    same input types: Half and Float", 1xGTv4.5s-FDAT: no bf16 / fp16 engine, fp32 only). Those casts now follow
    the data (fp16 here, bf16 after _to_bf16); float32 initializers / constants as limits are converted too."""
    from onnx import TensorProto, numpy_helper
    prod = {o: n for n in m.graph.node for o in n.output}
    init = {i.name: i for i in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type != "Clip":
            continue
        for name in list(n.input[1:]):
            if not name:
                continue
            if name in init and init[name].data_type == TensorProto.FLOAT:
                init[name].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init[name]).astype(np.float16), name))
                continue
            p_ = prod.get(name)
            if p_ is None:
                continue
            for a in p_.attribute:
                if p_.op_type == "Cast" and a.name == "to" and a.i == TensorProto.FLOAT:
                    a.i = TensorProto.FLOAT16
                if p_.op_type == "Constant" and a.name == "value" and a.t.data_type == TensorProto.FLOAT:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float16), a.t.name))
    return m


def _prepared_onnx(path, prec="fp16", mix="", size=None):
    """TensorRT 11 builds strongly typed networks: the precision is written in the file, so the model is converted first (inputs and outputs
    stay as they were). -> (file, None) or, for a mix and bf16, (None, the converted model). Plain copies are kept in ./engines.
    size: (w, h) when the engine is for one picture size."""
    import onnx
    m = onnx.load(path)
    saved = mixes.saved_in(m)
    if prec == "bf16" or mix:
        m, plan = mixes.convert(m, prec, mix, size)
        mixes.keep_has(_sha(path), plan)
        return None, m.SerializeToString()
    if saved == prec and prec != "bf16":
        return path, None                                # an fp32 model in fp32; an fp16 one (VapourKit's _fp16 exports) in fp16: as it is
    out = os.path.join(ENGINE_DIR, f"user_{os.path.splitext(os.path.basename(path))[0][:40]}_{_sha(path)}_{ {'fp16': 'fp16c4', 'fp32': 'fp32'}[prec]}.onnx")
    if os.path.isfile(out):
        return out, None
    os.makedirs(ENGINE_DIR, exist_ok=True)
    if saved != "fp32":
        m = mixes.to_fp32(m)
    if prec == "fp16":
        from onnxconverter_common import float16
        m = float16.convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True, op_block_list=FP32_OPS)
        m = _fix_mixed_types(_fix_clip_types(m))
    onnx.save(m, out + ".part.onnx")
    os.replace(out + ".part.onnx", out)
    return out, None


class _TRTOnnx:
    """TensorRT engine from the ONNX file (strongly typed; converted to fp16 inside first, see above)."""

    def __init__(self, path, eng=None, fixed=None, weights="fp32"):
        self.eng = eng or dict(ENGINE)
        self.fixed, self.weights = fixed, weights
        self.orig = path
        # CONV_VERSION in the tag: engines and fp16 verdicts are cached by it, so a changed conversion is used (and
        # re-checked) instead of an engine built from the old one
        self.tag = engine_tag(path, self.eng, weights)
        self.profile = self.eng.get("profile") if self.eng.get("shape") == "dynamic" else None
        if fixed:                                        # fixed-size model: one size only, no range
            self.profile = None
        self.ctx = {}

    def mark(self, shape, end=".nobuild"):
        """the note next to the engines about this model, option and size"""
        return os.path.join(ENGINE_DIR, f"user_{self.tag}_{'x'.join(map(str, shape))}{end}")

    def _fits(self, shape):
        p = self.profile
        return p is not None and len(p[0]) == len(shape) and all(a <= s <= b for a, s, b in zip(p[0], shape, p[2]))

    def _engine(self, shape, dtype):
        import tensorrt as trt
        import torch
        key = tuple(shape)
        dyn = self._fits(key)
        if dyn and "dyn" in self.ctx:
            c = self.ctx["dyn"]
            if c[6] != key:                                # same engine, another size: set it, read the output size
                c[0].set_input_shape(c[1], key)
                self.ctx["dyn"] = c = c[:5] + (tuple(c[0].get_tensor_shape(c[2])), key)
            return c[:6]
        if key in self.ctx:
            return self.ctx[key]
        gpu = torch.cuda.get_device_name(0).replace(" ", "_")
        p = self.profile
        shp = ("dyn_" + "-".join("x".join(map(str, s)) for s in p)) if dyn else "x".join(map(str, shape))
        ep = os.path.join(ENGINE_DIR, f"user_{os.path.splitext(os.path.basename(self.orig))[0][:40]}_{self.tag}_"
                                      f"{shp}_trt{trt.__version__}_{gpu}.engine")
        if self.profile is not None and not dyn:
            print(f"{os.path.basename(self.orig)}: {'x'.join(map(str, shape))} is outside the engine's size range "
                  f"({'x'.join(map(str, p[0]))} - {'x'.join(map(str, p[2]))}) - building a static engine for it",
                  file=sys.stderr, flush=True)
        for attempt in (1, 2):
            if not (os.path.isfile(ep) and os.path.getsize(ep) > 512):
                what = (f"sizes {p[0][-1]}x{p[0][-2]} to {p[2][-1]}x{p[2][-2]}" if dyn else f"{shape[-1]}x{shape[-2]}")
                name = mixes.NAMES.get(mixes.option_of(self.eng), "")
                print(f"TensorRT: building an engine for {os.path.basename(self.orig)}, {what}{', ' + name if name else ''} "
                      f"(once, up to a few minutes)...", file=sys.stderr, flush=True)
                os.makedirs(ENGINE_DIR, exist_ok=True)
                try:
                    src, data = _prepared_onnx(self.orig, self.eng["precision"], self.eng.get("mix") or "", None if dyn else (key[-1], key[-2]))
                    blob = trtbuild.build(src, onnx_bytes=data, label=os.path.basename(self.orig), workspace_mb=int(self.eng["workspace"]),
                                          opt_level=int(self.eng["opt_level"]), tf32=bool(self.eng["tf32"]),
                                          sparse=bool(self.eng.get("sparse")), tiling=self.eng.get("tiling") or "none",
                                          profile=(p[0], p[1], p[2]) if dyn else None, fixed_shape=None if dyn else key,
                                          cache_key=_sha(self.orig))
                except trtbuild.BuildFailed as e:
                    if dyn and not e.structural:
                        # a size range the model cannot be built for (memory of attention layers at the largest size,
                        # layers without a kernel for some sizes): one engine per picture size instead
                        print(f"{os.path.basename(self.orig)}: TensorRT cannot build one engine for sizes "
                              f"{p[0][-1]}x{p[0][-2]} to {p[2][-1]}x{p[2][-2]} - using a static engine per picture size "
                              f"({str(e)[:200]})", file=sys.stderr, flush=True)
                        self.profile = None
                        return self._engine(shape, dtype)
                    raise
                nnbackend.save_engine(ep, blob)
                try:                                          # how long it took and with what (the model library lists it)
                    import engines
                    engines.write_meta(ep, trtbuild.build.last_seconds, self.eng, p if dyn else None)
                except Exception:                            # noqa: BLE001
                    pass
            rt = nnbackend.runtime()                          # process-wide, outlives the engines (see nnbackend)
            with open(ep, "rb") as f:
                eng = rt.deserialize_cuda_engine(f.read())
            if eng is not None:
                break
            # a damaged file, or one from another TensorRT / driver: removed and built again (once)
            print(f"{os.path.basename(ep)}: the engine file cannot be loaded - building it again", file=sys.stderr, flush=True)
            try:
                os.remove(ep)
            except OSError:
                pass
        if eng is None:
            raise trtbuild.BuildFailed("TensorRT cannot load the engine it just built (driver or TensorRT problem)")
        self._engines = getattr(self, "_engines", []) + [eng]
        ctx = eng.create_execution_context()
        if ctx is None:
            raise MemoryError("not enough graphics memory to run the engine")
        names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
        iname = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        oname = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        ctx.set_input_shape(iname, key)
        dt = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32, trt.DataType.BF16: torch.bfloat16}
        idt, odt = dt[eng.get_tensor_dtype(iname)], dt[eng.get_tensor_dtype(oname)]
        oshape = tuple(ctx.get_tensor_shape(oname))
        if dyn:
            self.ctx["dyn"] = (ctx, iname, oname, idt, odt, oshape, key)
            return self.ctx["dyn"][:6]
        self.ctx[key] = (ctx, iname, oname, idt, odt, oshape)
        return self.ctx[key]

    def __call__(self, x):
        with nnbackend.TRT_LOCK:                          # see nnbackend.TRT_LOCK
            return self._call(x)

    def _after(self, broken=False):
        """the settings to go on with when this engine can't be built or, broken, changes the picture too much"""
        e = self.eng
        if broken:
            try:
                long = e["precision"] == "fp16" and not e.get("mix") and mixes.has(self.orig, _sha(self.orig))["long"]
            except Exception:                            # noqa: BLE001 - its layers can't be read: full precision, as before
                long = 0
            return dict(e, mix="balanced", tf32=True) if long else dict(e, precision="fp32", mix="", tf32=False)
        return dict(e, precision="fp16") if e["precision"] == "bf16" else dict(e, precision="fp32", mix="")

    def _go_on(self, e, ref=None):
        self.fallback = ref or _TRTOnnx(self.orig, e, self.fixed, self.weights)

    def _call(self, x):
        import torch
        if getattr(self, "fallback", None) is not None:
            return self.fallback(x)
        if self.eng["precision"] in ("fp16", "bf16") and not getattr(self, "checked", False):
            nxt = self._after()
            words = [mixes.NAMES.get(mixes.option_of(dict(e, args="")), e["precision"].upper()) for e in (self.eng, nxt)]
            # a precision that could not be built for this model and size is remembered next to the engines: the
            # next run goes straight on (1xGTv4.5s-FDAT: bf16 failed - and printed TensorRT's dump - on every run)
            mark = self.mark(x.shape)
            if os.path.isfile(mark):
                print(f"{os.path.basename(self.orig)}: no {words[0]} engine for this model (found before) - using {words[1]}", file=sys.stderr, flush=True)
                self.checked = True
                self._go_on(nxt)
                return self.fallback(x)
            try:
                self._check(x)
            except RuntimeError as e:                    # e.g. a layer TensorRT has no bf16 version of
                if getattr(e, "structural", False):      # the file itself cannot be built: another precision will not help
                    raise
                print(f"{os.path.basename(self.orig)}: the {words[0]} engine cannot be built ({str(e)[:120]}) - using {words[1]}", file=sys.stderr, flush=True)
                try:
                    with open(mark, "w", encoding="utf-8") as f:
                        f.write(str(e)[:500])
                except OSError:
                    pass
                self._go_on(nxt)
            if getattr(self, "fallback", None) is not None:
                return self.fallback(x)
        ctx, iname, oname, idt, odt, oshape = self._engine(tuple(x.shape), x.dtype)
        xi = x.to(idt).contiguous()
        out = torch.empty(oshape, dtype=odt, device=x.device)
        ctx.set_tensor_address(iname, xi.data_ptr())
        ctx.set_tensor_address(oname, out.data_ptr())
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT could not run the engine (graphics memory?)")
        torch.cuda.current_stream().synchronize()
        return out.float()


def _fp16_check(self, x):
    """First frame of an fp16 engine (the drawing of _probe - until 2026-12-22 a black picture, which showed little): compare with the fp32 engine on that frame. Some models (attention,
    large activations) go wrong in fp16 - one of the user's models by up to 144 levels; then fp32 is used.
    The verdict is kept next to the engines, so the check (and the extra fp32 build) happens once."""
    import torch
    self.checked = True
    key = self.mark(x.shape, ".drawn1.json" if self.weights == "fp16" else ".drawn.json")      # (1: against real fp32, see engine_tag)
    ref = None
    try:
        v = json.load(open(key))
    except Exception:                                    # noqa: BLE001
        ref = _TRTOnnx(self.orig, dict(self.eng, precision="fp32", mix="", tf32=False), self.fixed, self.weights)
        try:
            with torch.no_grad():
                a = ref(x).clamp(0, 1)
        except trtbuild.BuildFailed as e:
            if e.structural:
                raise
            # no fp32 engine to compare with (this size needs more GPU memory in fp32 than there is: the DUAL models at
            # 1080 lines need 16 GB): fp32 is no way out for this model either, so fp16 stays - said, not hidden
            print(f"{os.path.basename(self.orig)}: the fp32 reference engine cannot be built ({str(e)[:160]}) - the fp16 engine is used "
                  f"without the accuracy check", file=sys.stderr, flush=True)
            ref = None
            v = {"mean_diff": None, "ok": True, "unchecked": True}
        else:
            # this precision's own engine, outside the handler above: when IT cannot be built (bf16 on a layer TensorRT has
            # no bf16 kernel for), the failure reaches _call, which goes on with the next precision - it is not the
            # reference failing, and no verdict is written for an engine that does not exist (2xGTv6, 2026-12-15)
            with torch.no_grad():
                b = self(x).clamp(0, 1)
            d = float((a - b).abs().mean()) * 255
            v = {"mean_diff": round(d, 3), "ok": d <= FP16_MAX_DIFF}
        json.dump(v, open(key, "w"))
    d = v.get("mean_diff")
    v = dict(v, ok=v["ok"] if d is None else d <= (FP16_MAX_FAST if self.eng.get("fast") else FP16_MAX_DIFF))
    self.fp16_check = v
    if not v["ok"] and d is not None:
        e = self._after(broken=True)
        print(f"{os.path.basename(self.orig)}: {mixes.NAMES.get(mixes.option_of(dict(self.eng, args='')), self.eng['precision'])} changes the picture by "
              f"{v['mean_diff']:.1f} levels on average - using {'Balanced (sensitive maths in FP32)' if e['mix'] else 'full precision (FP32)'} for this model",
              file=sys.stderr, flush=True)
        self._go_on(e, None if e["mix"] else ref)


_TRTOnnx._check = _fp16_check


class _ORT:
    """ONNX Runtime: on the graphics card through DirectML (any maker), else on the CPU"""

    def __init__(self, path, where="dml"):
        import onnxruntime as ort
        self.dml = where == "dml"
        self.lock = nnbackend.DML_LOCK if self.dml else threading.RLock()
        src = path
        import onnx
        m = onnx.load(path, load_external_data=False)
        if any(t.data_type == onnx.TensorProto.BFLOAT16 for t in m.graph.initializer):      # ONNX Runtime has no bf16 layers
            src = anymodel.bf16_to_fp32(onnx.load(path)).SerializeToString()
        del m
        if self.dml:
            self.s = nnbackend.dml_session(src)
        else:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            have = ort.get_available_providers()
            self.s = ort.InferenceSession(src, so, providers=[p for p in ("CUDAExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider") if p in have])
        self.i = self.s.get_inputs()[0]
        self.fp16 = "float16" in self.i.type

    def __call__(self, x):
        import torch
        a = x.float().cpu().numpy().astype(np.float16 if self.fp16 else np.float32)
        with self.lock:
            o = self.s.run(None, {self.i.name: a})[0]
        return torch.from_numpy(o.astype(np.float32)).to(x.device)


def _plain_net(net, call):
    """the network with the one result that is the picture (some return several, or need a last step: spandrel's call function)"""
    import torch

    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            o = call(self.net, x) if call else self.net(x)
            return o[0] if isinstance(o, (tuple, list)) else o
    return Plain()


def torch_engine(path, eng):
    """(the name, the input's type) of a PyTorch model's TensorRT engine: nnbackend.TRTNet's file name starts with it. bf16 and the mixes are
    exported in fp32 and converted (mixes.py)"""
    p, mix = eng["precision"], eng.get("mix") or ""
    made = p == "bf16" or bool(mix)
    how = (mixes.tag(mix) or f"m{mixes.VERSION}") if made else "n" if p == "fp32" and not eng["tf32"] else ""
    return (f"user_{os.path.splitext(os.path.basename(path))[0][:40]}_{p}{how}_o{eng['opt_level']}",
            "float32" if made or p == "fp32" else "float16")


class _Torch:
    def __init__(self, path, eng=None, rg="1"):
        """rg: the values the model works with (_Form.rg)"""
        import torch
        self.rg, (self.lo, self.hi) = rg, {"255": (0, 255), "-1": (-1, 1)}.get(rg, (0, 1))
        self.eng = eng = dict(eng or ENGINE)
        kind, net, d = anymodel.load_torch(path)
        trt = kind != "torchscript" and nnbackend.backend() == "tensorrt" and nnbackend.tensorrt_available() and nnbackend.device().type == "cuda"
        if not trt:                                      # a mix is a TensorRT engine; PyTorch itself is exact enough in fp16 (0.04 levels)
            eng["mix"] = ""
        self.made = trt and (eng["precision"] == "bf16" or bool(eng.get("mix")))
        p = eng["precision"]
        if kind == "torchscript":                        # nobody says which precision it stands: the one it was saved in
            p = "fp32"
        elif not self.made:
            if p == "bf16" and not d.supports_bfloat16:
                p = "fp16"
            if p == "fp16" and not d.supports_half:
                p = "fp32"
        dev = nnbackend.device()
        if dev.type == "cpu":                            # no GPU PyTorch (DirectML / CPU): the network is kept in float32
            p = "fp32"
        self.dtype = torch.float32 if self.made else {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[p]
        eng["precision"] = p
        call = getattr(d, "_call_fn", None) if d is not None else None
        if d is None or (d.architecture.id in ("FBCNN", "MMRealSR", "IPT", "MixDehazeNet", "RestoreFormer", "RetinexFormer", "DnCNN")):
            net = _plain_net(net, call)                  # (DRUNet's call function only adds the noise map EVA gives itself)
        self.net = net.eval().to(dev).to(self.dtype)
        self.path = path
        self.no_trt = kind == "torchscript"
        self.on_trt = False

    def _convert(self, onnx_path):
        """the exported file -> the option's network (None: as it is); what its layers are is kept for the library's list"""
        import onnx
        m = onnx.load(onnx_path)
        if not self.made:
            mixes.keep_has(_sha(self.path), mixes.plan(mixes.to_fp32(m))[1])
            return None
        m, plan = mixes.convert(m, self.eng["precision"], self.eng["mix"])
        mixes.keep_has(_sha(self.path), plan)
        return m.SerializeToString()

    def engine(self):
        """the network as a TensorRT engine (or as DirectML runs it), the network itself with PyTorch"""
        e = self.eng
        return nnbackend.wrap(torch_engine(self.path, e)[0], self.net, self.path, level=e["opt_level"], workspace=e["workspace"],
                              tf32=e["precision"] != "fp32" or bool(e["tf32"]), convert=self._convert)

    def __call__(self, x):
        if getattr(self, "fallback", None) is not None:
            return self.fallback(x)
        net = self.net if self.no_trt else self.engine()
        if net is not self.net and not getattr(self, "checked", False):
            # TensorRT engine vs the same model in PyTorch, first frame: one of the user's models (2x CelPrime V3)
            # came out 4 levels off in a TensorRT fp16 engine while PyTorch fp16 was exact to 0.04
            self.checked = True
            import torch
            with torch.no_grad():
                a = self.net(x.to(self.dtype)).float().clamp(self.lo, self.hi)
                b = net(x.to(self.dtype)).float().clamp(self.lo, self.hi)
            d = float((a - b).abs().mean()) * 255 / (self.hi - self.lo)
            if not d <= (FP16_MAX_FAST if self.eng.get("fast") else FP16_MAX_DIFF):
                self.fp16_check = {"ok": False, "mean_diff": d}
                if self.eng["precision"] == "fp16" and not self.eng["mix"] and nnbackend.backend() == "tensorrt":
                    print(f"{os.path.basename(self.path)}: the FP16 engine differs from PyTorch by {d:.1f} levels on average - trying Balanced "
                          f"(sensitive maths in FP32)", file=sys.stderr, flush=True)
                    f = _Torch(self.path, dict(self.eng, mix="balanced", tf32=True), self.rg)
                    o = f(x)
                    if f.on_trt:
                        self.fallback, self.on_trt = f, True
                        return o
                print(f"{os.path.basename(self.path)}: the {nnbackend.backend()} engine differs from PyTorch by {d:.1f} levels on "
                      f"average - running this model on PyTorch", file=sys.stderr, flush=True)
                self.no_trt = True
                net = self.net
        self.on_trt = net is not self.net and not getattr(net, "failed", False)
        return net(x.to(self.dtype)).float()


# ---------------------------------------------------------------- which program runs a model, and tiles
OVERLAP, CUT = 32, 8                                     # tiles: shared pixels, and the outermost ones that are not used at all
LABEL = {"trt": "TensorRT", "dml": "ONNX Runtime on the graphics card", "cpu": "ONNX Runtime on the processor (slow)", "torch": "PyTorch", "torch32": "PyTorch in full precision", "dual": "TensorRT (DUAL)"}


def _is_memory(e):
    t = f"{type(e).__name__} {e}".lower()
    return isinstance(e, MemoryError) or any(k in t for k in ("out of memory", "outofmemory", "scratch memory", "insufficient memory", "not enough memory",
                                                              "graphics memory", "8007000e", "bad_alloc", "failed to allocate"))


def _plain_error(e):
    t = " ".join(str(e).split())
    return t[:200] if t else type(e).__name__


def run_note(path, change=None):
    """what is remembered about running a model on this PC: {"trt": why TensorRT is left out (per version and GPU), "tiles", "used"}"""
    f = os.path.join(anymodel.CHECK_DIR, _sha(path) + ".run.json")
    try:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        d = {}
    if change:
        change(d)
        try:
            os.makedirs(anymodel.CHECK_DIR, exist_ok=True)
            tmp = f"{f}.{os.getpid()}.part"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(d, fh)
            os.replace(tmp, f)
        except OSError:
            pass
    return d


def forget_notes(path):
    """try everything again (Build engine in the library): after a driver update, with more memory free"""
    run_note(path, lambda d: d.clear())
    for k in [k for k in _CACHE if k[0] == path]:
        del _CACHE[k]


def _here():
    import tensorrt as trt
    import torch
    return f"{trt.__version__}|{torch.cuda.get_device_name(0)}"


def _free_mb():
    import torch
    return torch.cuda.mem_get_info()[0] >> 20 if torch.cuda.is_available() else 0


def tile_starts(n, t, ov=OVERLAP):
    """where tiles of size t start on n pixels: evenly spread, at least ov shared"""
    if n <= t:
        return [0]
    k = -(-(n - ov) // (t - ov))
    return [round(i * (n - t) / (k - 1)) for i in range(k)]


def _tiled(fn, x, tw, th):
    """fn on overlapping tw x th tiles of x, put back together without seams (a picture smaller than a tile is mirrored up to it)"""
    import torch
    F = torch.nn.functional
    H, W = x.shape[-2:]
    x0 = x
    if H < th or W < tw:
        x0 = _mirror(x, 0, max(0, tw - W), 0, max(0, th - H))
    h, w = x0.shape[-2:]
    xs, ys = tile_starts(w, tw), tile_starts(h, th)
    out = wsum = None

    def ramp(n, first, last, ov):                        # 0 at the cut, 1 past the overlap; full to the picture's own edge
        d = torch.arange(n, dtype=torch.float32, device=x.device) + 0.5
        cut, ov = CUT * n_scale, ov * n_scale
        up = torch.ones_like(d) if first else ((d - cut) / max(1.0, ov - 2 * cut)).clamp(0, 1)
        dn = torch.ones_like(d) if last else ((n - d - cut) / max(1.0, ov - 2 * cut)).clamp(0, 1)
        return torch.minimum(up, dn)
    for j, y in enumerate(ys):
        for i, a in enumerate(xs):
            o = fn(x0[..., y:y + th, a:a + tw].contiguous())
            n_scale = o.shape[-1] / tw
            if out is None:
                out = torch.zeros(*o.shape[:-2], int(round(h * n_scale)), int(round(w * n_scale)), device=x.device)
                wsum = torch.zeros(out.shape[-2:], device=x.device)
            wy, wx = ramp(o.shape[-2], j == 0, j == len(ys) - 1, OVERLAP), ramp(o.shape[-1], i == 0, i == len(xs) - 1, OVERLAP)
            m = (wy[:, None] * wx[None]).clamp_min(1e-6)
            oy, ox = int(round(y * n_scale)), int(round(a * n_scale))
            out[..., oy:oy + o.shape[-2], ox:ox + o.shape[-1]] += o * m
            wsum[oy:oy + o.shape[-2], ox:ox + o.shape[-1]] += m
    out /= wsum
    return out[..., :int(round(H * n_scale)), :int(round(W * n_scale))]


def _mirror(x, l, r, t, b):
    """reflect padding of any amount (torch's stops at the picture's size) and any number of dimensions"""
    import torch
    F = torch.nn.functional
    if not (l or r or t or b):
        return x
    shp = x.shape
    x = x.reshape(-1, 1, *shp[-2:]) if x.dim() != 4 else x
    while l or r or t or b:
        h, w = x.shape[-2:]
        p = [min(l, w - 1), min(r, w - 1), min(t, h - 1), min(b, h - 1)]
        if not any(p):                                   # one pixel wide
            x = F.pad(x, (l, r, t, b), mode="replicate")
            break
        x = F.pad(x, p, mode="reflect")
        l, r, t, b = l - p[0], r - p[1], t - p[2], b - p[3]
    return x if len(shp) == 4 else x.reshape(*shp[:-2], *x.shape[-2:])


class _Model:
    """one model with the program that runs it. Called with the padded input; gives the output for all of it."""

    def __init__(self, path, eng, sp):
        self.path, self.eng, self.sp = path, eng, sp
        self.name = os.path.basename(path)
        k, b = sp["kind"], nnbackend.backend()
        if k == "dual":
            if not nnbackend.tensorrt_available():
                raise RuntimeError("DUAL models run only on an NVIDIA GPU with TensorRT (their layers are CUDA kernels): this PC's backend cannot run them.")
            self.ways = ["dual"]
        elif k == "onnx":
            # TensorRT whenever it is there, also with the PyTorch backend: ONNX Runtime's CUDA part needs CUDA 12 libraries a CUDA 13
            # PyTorch setup does not have
            self.ways = (["trt"] if nnbackend.tensorrt_available() and b != "directml" else []) + (["dml"] if nnbackend.directml_available() else []) + ["cpu"]
        else:
            self.ways = ["torch"] + (["torch32"] if eng["precision"] != "fp32" else [])
        self.run, self.why, self.told = None, "", None
        self.tiles, self.at, self.shrunk, self.alone = {}, None, 0, False      # picture size -> tile size; the size being run

    def _open(self, way):
        f = anymodel.run_file(self.path, self.sp)
        if way == "trt":
            return _TRTOnnx(f, self.eng, self.sp.get("fixed"), self.sp.get("weights") or "fp32")
        if way == "dual":
            import dualmodel
            return dualmodel.DualRunner(self.path, self.eng)
        if way in ("torch", "torch32"):
            return _Torch(self.path, self.eng if way == "torch" else dict(self.eng, precision="fp32", mix=""), self.sp.get("range") or "1")
        return _ORT(f, way)

    def _note_key(self, shape=None):
        return _here() + (f"|{self.sp['range']}|{self.eng['precision']}|{'x'.join(map(str, shape))}" if shape else "")

    def _skip(self, shape):
        """TensorRT did not work with this model before (this version, this graphics card): straight to the next way"""
        if self.ways[0] != "trt" or len(self.ways) < 2:
            return
        n = run_note(self.path).get("trt") or {}
        why = n.get(self._note_key()) or n.get(self._note_key(shape))
        if why:
            self.why = why
            self.ways.pop(0)
            print(f"{self.name}: TensorRT can't build this model (found before) - using {LABEL[self.ways[0]]}", file=sys.stderr, flush=True)

    def _one(self, x):
        """one input through the first way that works"""
        import torch
        while True:
            way = self.ways[0]
            try:
                if self.run is None:
                    self._skip(tuple(x.shape))
                    way = self.ways[0]
                    self.run = self._open(way)
                o = self.run(x)
                if isinstance(o, (tuple, list)):
                    o = o[0]
                if self.told != way:
                    if not bool(torch.isfinite(o).all()):
                        raise RuntimeError("the result is not a picture (invalid values)")
                    self._used(way)
                return o
            except nnbackend.BuildCancelled:
                raise
            except Exception as e:                       # noqa: BLE001 - said below, and the next way is tried
                self.run = None
                mem = _is_memory(e) and not (isinstance(e, trtbuild.BuildFailed) and self.shrunk >= 2)      # (a build that fails at any size is not about memory)
                if mem and not self.alone:               # models of other nodes / earlier settings still hold memory: they load again when they are needed
                    self.alone = True
                    gone = [m for m in _CACHE.values() if m is not self and m.run is not None]
                    for m in gone:
                        m.run = None
                    del e
                    _clear()
                    if gone:
                        continue
                    e = MemoryError("not enough graphics memory")
                _clear()
                if mem and way != "cpu" and self._smaller(x):
                    raise _Smaller() from None
                if len(self.ways) < 2:
                    raise RuntimeError(f"{self.name} can't run here: {_plain_error(e)}") from e
                self.why = _plain_error(e)
                print(f"{self.name}: {LABEL[way]} can't run this model ({self.why}) - using {LABEL[self.ways[1]]}", file=sys.stderr, flush=True)
                if way == "trt" and not mem:
                    key = self._note_key(None if getattr(e, "structural", False) else tuple(x.shape))
                    run_note(self.path, lambda d: d.setdefault("trt", {}).update({key: self.why}))
                self.ways.pop(0)

    def _used(self, way):
        self.told = way
        on = "TensorRT" if way.startswith("torch") and self.run.on_trt and nnbackend.backend() == "tensorrt" else LABEL[way]
        t = self.tiles.get(self.at)
        new = {"on": on, "why": self.why, "tiles": list(t) if t else None, "backend": nnbackend.backend()}
        last = self.last()
        if on == "TensorRT" and getattr(last, "eng", None):       # which option it is in the end, and by how much the one before changed the picture
            new["option"] = mixes.option_of(dict(last.eng, args="", sparse=False, tiling="none", opt_level=3))
            c = getattr(self.run, "fp16_check", None)
            if last is not self.run and c and not c["ok"] and c.get("mean_diff") is not None:
                new["off"] = round(c["mean_diff"], 1)
        if (run_note(self.path).get("used") or {}) != new:
            run_note(self.path, lambda d: d.update(used=new))

    def last(self):
        """the runner that does the work (one that could not be built, or was not exact enough, hands over to the next)"""
        r = self.run
        while getattr(r, "fallback", None) is not None:
            r = r.fallback
        return r

    def _smaller(self, x):
        """the next smaller tile after the graphics memory ran out; False = no smaller one"""
        if self.sp.get("fixed") or (self.eng or {}).get("fixed_input"):
            return False
        m = max(8, int(self.sp.get("multiple") or 8))
        h, w = x.shape[-2:]
        least = max(128, 2 * OVERLAP + m, int(self.sp.get("minimum") or 0))
        if max(h, w) <= least:
            return False
        up = lambda v: max(least, -(-int(v) // m) * m)
        a, b = (up(w / 2 + OVERLAP / 2), h) if w >= h else (w, up(h / 2 + OVERLAP / 2))
        if (a, b) == (w, h):
            return False
        if self.sp.get("square"):
            a = b = min(a, b)
        self.tiles[self.at] = (a, b)
        self.shrunk += 1
        return True

    def __call__(self, x):
        H, W = x.shape[-2:]
        self.at = at = (W, H)
        if at not in self.tiles:
            t = None
            if self.sp.get("fixed"):
                t = tuple(self.sp["fixed"]) if tuple(self.sp["fixed"]) != at else None
            else:                                        # tiles needed before, when no more memory was free than now
                n = (run_note(self.path).get("tiles") or {}).get(f"{W}x{H}|{self.eng['precision']}")
                t = tuple(n["tile"]) if n and _free_mb() < 1.15 * n["free"] else None
            self.tiles[at] = t
        while True:
            t = self.tiles[at]
            try:
                return self._one(x) if t is None or t == at else _tiled(self._one, x, *t)
            except _Smaller:
                tw, th = self.tiles[at]
                print(f"{self.name}: not enough graphics memory for the whole picture - using overlapping {tw}x{th} tiles", file=sys.stderr, flush=True)
                note = {"tile": [tw, th], "free": _free_mb()}
                run_note(self.path, lambda d: d.setdefault("tiles", {}).update({f"{W}x{H}|{self.eng['precision']}": note}))


def _clear():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _Smaller(Exception):
    pass


def _runner(path, eng=None):
    eng = eng or dict(ENGINE)
    key = (path, nnbackend.backend(), tuple(sorted((k, str(v)) for k, v in eng.items())))
    if key not in _CACHE:
        _CACHE[key] = _Model(path, eng, anymodel.with_choices(anymodel.spec(path), eng))
    return _CACHE[key]


def geometry(sp, w, h, eng=None):
    """how a w x h picture is given to the model: {"resize": (w, h) or None, "pad", "pw", "ph": the padded picture, "tile": (w, h) or None (fixed-size
    models), "shape": the input of one run}"""
    eng = eng or {}
    fixed = tuple(sp["fixed"]) if sp.get("fixed") else None
    vsr = sp.get("vsr") or (eng.get("type") == "vsr" and not sp.get("checked"))
    typed = eng.get("fixed_input") if not vsr and not fixed else None         # an exact size typed in the engine command
    size, tile, pad = fixed or typed, None, 16
    resize = None
    if size:
        small = size[0] < w or size[1] < h
        if fixed and (eng.get("big") == "tile" or (small and eng.get("big") != "resize")) and (w, h) != fixed:
            tile = fixed
        else:
            resize, pad = (tuple(size) if (w, h) != tuple(size) else None), 0
            w, h = size
    m = max(8, int(sp.get("multiple") or 8)) if not size else 1
    if pad:
        pw, ph = -(-(w + 2 * pad) // m) * m, -(-(h + 2 * pad) // m) * m
        if sp.get("minimum") and not size:
            pw, ph = max(pw, sp["minimum"]), max(ph, sp["minimum"])
        if sp.get("square") and not size:
            pw = ph = max(pw, ph)
    else:
        pw, ph = w, h
    T = int(sp.get("frames") or eng.get("frames") or 5) if vsr else 1
    lay = (sp.get("layout") if sp.get("layout") in ("5d", "4d") else "5d") if vsr else "image"
    a, b = tile or (pw, ph)
    c = int(sp.get("channels") or 3)
    shape = (1, c, b, a) if not vsr else (1, T, c, b, a) if lay == "5d" else (1, c * T, b, a)
    return {"resize": resize, "pad": pad, "pw": pw, "ph": ph, "tile": tile, "shape": shape, "vsr": (T, lay) if vsr else None}


def _vsr_input(frames, layout):
    """frames: list of [1,3,H,W] tensors (oldest first) -> the model's input."""
    import torch
    return torch.stack(frames, 1) if layout == "5d" else torch.cat(frames, 1)


def _vsr_output(o, T):
    """The middle frame of a video model's output ([1,T,3,h,w] or [1,3T,h,w]); [1,3,h,w] as it is."""
    if o.dim() == 5:
        return o[:, o.shape[1] // 2]
    if o.dim() == 4 and o.shape[1] == 3 * T and T > 1:
        return o[:, 3 * (T // 2):3 * (T // 2) + 3]
    return o


def _luma(t):
    return 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]


class _Form:
    """a padded RGB picture (0..1) -> the model's input, and the model's output -> RGB"""

    def __init__(self, sp, eng, level=None):
        self.sp, self.eng = sp, eng or {}
        self.rg = sp["range"] if sp["kind"] in ("pytorch", "torchscript") else "1"       # (an .onnx has its range in the file, anymodel.run_file)
        lv = sp.get("level") or {}
        v = lv.get("default", 0) if level is None else level
        self.level = max(0.0, min(1.0, float(v) / lv.get("unit", 255))) if sp.get("noise") else 0.0

    def into(self, t, ref=None):
        import torch
        c = self.sp["colour"]
        p = t.flip(1) if self.eng.get("bgr") else t
        parts = [_luma(t)] if c == "gray" else [p, torch.ones_like(t[:, :1])] if c == "rgba" else [p]
        if self.sp.get("noise"):
            parts.append(torch.full_like(t[:, :1], self.level))
        if self.sp.get("ref"):
            q = t if ref is None else ref
            parts.append(_luma(q) if c == "gray" else q.flip(1) if self.eng.get("bgr") else q)
        x = torch.cat(parts, 1) if len(parts) > 1 else parts[0]
        return x * 255 if self.rg == "255" else x * 2 - 1 if self.rg == "-1" else x

    def back(self, o, t):
        """t: the picture that went in (its colours, for a brightness model)"""
        import torch
        o = o / 255 if self.rg == "255" else (o + 1) / 2 if self.rg == "-1" else o
        if o.shape[1] == 1:
            if tuple(t.shape[-2:]) != tuple(o.shape[-2:]):
                t = torch.nn.functional.interpolate(t, size=tuple(o.shape[-2:]), mode="bicubic", align_corners=False)
            return t + (o.clamp(0, 1) - _luma(t))
        o = o[:, :3]
        return o.flip(1) if self.eng.get("bgr") else o


def _probe(path, eng, g, form):
    """The model's output size for the padded picture, from one run with a test picture (this builds the TensorRT engine if needed, and the
    fp16 check compares on it - so it has to be a picture, not black)."""
    import torch
    x = torch.from_numpy(anymodel.drawing(g["pw"], g["ph"]))[None].to(nnbackend.device())
    x = form.into(x)
    if g["vsr"]:
        x = _vsr_input([x] * g["vsr"][0], g["vsr"][1])
    with _LOCK, torch.no_grad():
        o = _runner(path, eng)(x)
        if g["vsr"]:
            o = _vsr_output(o, g["vsr"][0])
    if o.dim() != 4 or o.shape[1] not in (1, 3, 4):
        raise RuntimeError(f"{os.path.basename(path)} doesn't give a picture (its result is {'x'.join(map(str, o.shape))})")
    return o.shape[-1], o.shape[-2]


def run_model(rgb, path, strength=1.0, eng=None, level=None, ref=None):
    """rgb: RGBS clip. Returns RGBS at the model's output size. level: the noise level / strength of a model that takes one (None = its default);
    ref: the second picture of a model that takes two (a clip of any size; None = the picture itself)."""
    import torch
    eng = eng or dict(ENGINE)
    sp = anymodel.with_choices(anymodel.spec(path), eng)
    if sp.get("problem"):
        raise ValueError(f"{os.path.basename(path)} can't be used here. {sp['problem']} {sp.get('hint') or ''}".strip())
    g = geometry(sp, rgb.width, rgb.height, eng)
    if g["resize"]:
        rgb = core.resize.Spline36(rgb, *g["resize"])
    w, h = rgb.width, rgb.height
    h_, pad, pw, ph, vsr = h, g["pad"], g["pw"], g["ph"], g["vsr"]
    ref = ref if sp.get("ref") and not vsr else None
    if ref is not None and (ref.width, ref.height) != (w, h):
        ref = core.resize.Spline36(ref, w, h)
    form = _Form(sp, eng, level)
    ow, oh = _probe(path, eng, g, form)
    sx, sy = ow / pw, oh / ph
    out_w, out_h = int(round(w * sx)), int(round(h * sy))
    base = core.std.BlankClip(rgb, width=out_w, height=out_h, format=vs.RGBS)
    plain = core.resize.Spline36(rgb, out_w, out_h) if strength < 1 else None

    T = vsr[0] if vsr else 1
    r = T // 2
    n_fr = rgb.num_frames
    def shifted(k):                                     # clip whose frame n is rgb's frame n+k (ends repeated)
        if k < 0:
            return rgb[0] * (-k) + rgb[:n_fr + k]
        if k > 0:
            return rgb[k:] + rgb[-1] * k
        return rgb
    offs = list(range(-r, -r + T))                      # (an even number of frames: one more before than after; the output's frame T // 2 is the current one)
    srcs = [shifted(k) for k in offs] if vsr else [rgb] + ([ref] if ref is not None else [])

    # Only the GPU work holds the lock: the frames are put together and the result copied into the output frame by
    # the calling thread (VapourSynth runs several at once), so the GPU is not idle while the CPU copies. Video models
    # keep the frames already on the GPU (each source frame is needed by T output frames). 2026-11-26: same
    # pictures, 2x AnimeJaNai UltraCompact 8.5 -> 7.5 ms/frame.
    import collections
    gpu_cache = collections.OrderedDict()
    dev = nnbackend.device()
    local = threading.local()

    def host(fr):
        return np.stack([np.asarray(fr[p]) for p in range(3)])

    def to_gpu(h, key):
        if key is not None and key in gpu_cache:
            gpu_cache.move_to_end(key)
            return gpu_cache[key]
        t = torch.from_numpy(h)[None].to(dev).clamp_(0, 1)
        t = _mirror(t, pad, pw - w - pad, pad, ph - h_ - pad) if pad else t
        if key is not None:
            gpu_cache[key] = t
            while len(gpu_cache) > 2 * T + 2:
                gpu_cache.popitem(last=False)
        return t

    def pinned(shape):
        b = getattr(local, "buf", None)
        if b is None or tuple(b.shape) != tuple(shape):
            b = local.buf = torch.empty(shape, dtype=torch.float32, pin_memory=dev.type == "cuda")
        return b

    def proc(n, f):
        hs = [host(x) for x in f[:len(srcs)]]
        keys = [min(max(n + k, 0), n_fr - 1) for k in offs] if vsr else [None] * len(hs)
        with _LOCK, torch.no_grad():
            ts = [to_gpu(hh, k) for hh, k in zip(hs, keys)]
            if vsr:
                mid = ts[r]
                o = _vsr_output(_runner(path, eng)(_vsr_input([form.into(t) for t in ts], vsr[1])), T)
            else:
                mid = ts[0]
                o = _runner(path, eng)(form.into(mid, ts[1] if len(ts) > 1 else None))
            o = form.back(o, mid)
            if pad:
                o = o[..., int(pad * sy):int(pad * sy) + out_h, int(pad * sx):int(pad * sx) + out_w]
            o = o.clamp(0, 1)[0]
            buf = pinned(o.shape)
            buf.copy_(o)
        a = buf.numpy()
        dst = f[-1].copy()
        for p in range(3):
            np.copyto(np.asarray(dst[p]), a[p])
        return dst

    out = core.std.ModifyFrame(base, clips=srcs + [base], selector=proc)
    if plain is not None:
        out = core.std.Merge(plain, out, weight=float(strength))
    return out


def detect_borders(clip, threshold=24, samples=40):
    """Black borders of a YUV clip (like VapourKit's auto crop): a row / column is border when its brightest
    typical value stays at or below `threshold` (8-bit) over the sampled frames; dark fades are skipped.
    Returns l, r, t, b (even)."""
    import numpy as np
    y = core.std.ShufflePlanes(clip, 0, vs.GRAY)
    sc = 255.0 / ((1 << y.format.bits_per_sample) - 1) if y.format.sample_type == vs.INTEGER else 255.0
    n = y.num_frames
    acc = []
    for t in np.linspace(n * 0.05, n * 0.95, samples).astype(int):
        a = np.asarray(y.get_frame(int(t))[0], dtype=np.float32) * sc
        if a.mean() >= 30:
            acc.append(a)
    if not acc:
        return 0, 0, 0, 0
    A = np.stack(acc)
    col, row = np.percentile(A, 98, axis=(0, 1)), np.percentile(A, 98, axis=(0, 2))

    def run(v):
        k = 0
        while k < len(v) // 3 and v[k] <= threshold:
            k += 1
        return k
    up = lambda x: (x + 1) // 2 * 2
    return up(run(col)), up(run(col[::-1])), up(run(row)), up(run(row[::-1]))


def modulus(rgb, mod, mode="pad"):
    """Width and height to a multiple of `mod` (many models need 2 / 4 / 8 / 16): pad with black or crop,
    centred."""
    mod = max(2, int(mod))
    w, h = rgb.width, rgb.height
    if mode == "crop":
        nw, nh = w // mod * mod, h // mod * mod
        if (nw, nh) == (w, h):
            return rgb
        l, t = (w - nw) // 2, (h - nh) // 2
        return core.std.CropAbs(rgb, nw, nh, l, t)
    nw, nh = -(-w // mod) * mod, -(-h // mod) * mod
    if (nw, nh) == (w, h):
        return rgb
    l, t = (nw - w) // 2, (nh - h) // 2
    return core.std.AddBorders(rgb, l, nw - w - l, t, nh - h - t, color=[0, 0, 0])


def _wavelet_low(c, levels):
    """Low frequencies of a wavelet decomposition (a trous: [1 2 1]/4 blur, dilation 1, 2, 4, ... per level)."""
    for i in range(levels):
        d = 1 << i
        c = core.akarin.Expr(c, f"x[-{d},0] x 2 * + x[{d},0] + 4 /")
        c = core.akarin.Expr(c, f"x[0,-{d}] x 2 * + x[0,{d}] + 4 /")
    return c


def wavelet_colour_fix(rgb, ref, levels=5, strength=1.0):
    """Wavelet colour fix (as in StableSR / chaiNNer): the upscaled picture keeps its detail (high
    frequencies) and takes its colour and brightness at large scale (low frequencies) from the picture
    before the model, so a model that shifts colour, brightness or contrast is put back. ref is resized to
    the model's output size first. strength 0..1 blends the corrected result with the model's."""
    levels = max(1, min(8, levels))
    if (ref.width, ref.height) != (rgb.width, rgb.height):
        ref = core.resize.Bicubic(ref, rgb.width, rgb.height)
    lo_out, lo_ref = _wavelet_low(rgb, levels), _wavelet_low(ref, levels)
    s = max(0.0, min(1.0, strength))
    return core.akarin.Expr([rgb, lo_out, lo_ref], f"x z y - {s} * +")


def apply(clip, job, models, matrix):
    """clip: YUV (any). models: the AI upscale chain in order, each {"type": "model" (path, strength, engine) |
    "modulus" (mod, mode) | "autocrop" (threshold)}. Returns YUV444P16."""
    nnbackend.set_backend(job.get("backend", "pytorch"))
    props = clip
    rgb = core.resize.Bicubic(clip, format=vs.RGBS, matrix_in=matrix, range_in=0)
    ref = rgb                                       # picture before the latest model (wavelet colour fix)
    pads = []                                       # padding Modulus added: (right, bottom, padded w, padded h)
    for m in models:
        kind = m.get("type", "model")
        if kind == "wavelet":
            rgb = wavelet_colour_fix(rgb, ref, int(m.get("levels", 5)), float(m.get("strength", 1.0)))
            continue
        if kind == "modulus":
            # as vs_tiletools.mod (VapourKit's Modulus): pad right / bottom to the next multiple - mirrored by default,
            # so the model sees picture, not a black edge it smears - or crop to the lower multiple ("discard").
            # The reference picture of the wavelet colour fix gets the same geometry (scaled), so the two stay aligned.
            import vs_tiletools
            mod = max(1, int(m.get("mod", 8)))
            mode = {"pad": "mirror", "crop": "discard"}.get(m.get("mode", "mirror"), m.get("mode", "mirror"))
            w, h = rgb.width, rgb.height
            sx, sy = ref.width / w, ref.height / h
            if mode == "discard":
                cr, cb = w % mod, h % mod
                if cr or cb:
                    same = ref is rgb
                    rgb = core.std.Crop(rgb, right=cr, bottom=cb)
                    ref = rgb if same else core.std.Crop(ref, right=int(round(cr * sx)), bottom=int(round(cb * sy)))
                continue
            pw, ph = (-w) % mod, (-h) % mod
            if pw or ph:
                same = ref is rgb
                rgb = vs_tiletools.pad(rgb, right=pw, bottom=ph, mode=mode)
                ref = rgb if same else vs_tiletools.pad(ref, right=int(round(pw * sx)), bottom=int(round(ph * sy)), mode=mode)
            pads.append((pw, ph, w + pw, h + ph))
            continue
        if kind == "tfix":
            # TemporalFix AI at this point of the chain (e.g. after an upscaler: line wobble the model adds)
            st = round(max(0.0, min(3.0, float(m.get("strength", 2.0)))), 2)
            if st > 0:
                import trt_temporalfix
                if trt_temporalfix.available():
                    out_t = trt_temporalfix.temporalfix(rgb, strength=st, log=lambda s: print(s, file=sys.stderr, flush=True))
                else:
                    import vs_temporalfix
                    out_t = vs_temporalfix.model(core.std.Expr(rgb, "x 0 max 1 min"), strength=st, backend=("cuda" if nnbackend.device().type == "cuda" else "cpu"))
                rgb = core.resize.Point(out_t, format=vs.RGBS)
            continue
        if kind == "gtfix":
            # guided temporal fix (gtfix.py): steadies what the model above added, judged on that model's input
            st = max(0.0, float(m.get("strength", 6.0)))
            if st > 0:
                import gtfix
                yo = core.resize.Bicubic(rgb, format=vs.YUV444P16, matrix_s="709")
                yg = core.resize.Bicubic(ref, format=vs.YUV444P16, matrix_s="709") if ref is not rgb else None
                fixed = gtfix.gtfix(yo, yg, radius=int(m.get("radius", 3)), strength=st)
                rgb = core.resize.Bicubic(fixed, format=vs.RGBS, matrix_in_s="709")
            continue
        if kind == "autocrop":
            if pads:
                # as vs_tiletools.crop (VapourKit's Crop (Auto)): removes exactly the padding the last Modulus added,
                # scaled to the size the picture has now (after a 2x model: twice the padding)
                pw, ph, PW, PH = pads.pop()
                cr, cb = int(round(pw * rgb.width / PW)), int(round(ph * rgb.height / PH))
                rr, rb = int(round(pw * ref.width / PW)), int(round(ph * ref.height / PH))
                same = ref is rgb
                if cr or cb:
                    rgb = core.std.Crop(rgb, right=cr, bottom=cb)
                ref = rgb if same else (core.std.Crop(ref, right=rr, bottom=rb) if rr or rb else ref)
                continue
            # no Modulus before it: black borders found once on the chain's input, scaled to the size now
            l, r, t, b = detect_borders(clip, int(m.get("threshold", 24)))
            sx, sy = rgb.width / clip.width, rgb.height / clip.height
            ev = lambda v, s: int(round(v * s / 2)) * 2
            l, r, t, b = ev(l, sx), ev(r, sx), ev(t, sy), ev(b, sy)
            if l + r < rgb.width - 16 and t + b < rgb.height - 16 and (l or r or t or b):
                same = ref is rgb
                kx, ky = ref.width / rgb.width, ref.height / rgb.height
                rgb = core.std.Crop(rgb, l, r, t, b)
                ref = rgb if same else core.std.Crop(ref, *(int(round(v * k)) for v, k in ((l, kx), (r, kx), (t, ky), (b, ky))))
            continue
        ref = rgb
        rgb = run_model(rgb, m["path"], float(m.get("strength", 1.0)), engine_settings(m))
    out = core.resize.Bicubic(rgb, format=vs.YUV444P16, matrix=matrix, range=0)
    return core.std.CopyFrameProps(out, props)
