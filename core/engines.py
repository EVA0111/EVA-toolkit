"""Built TensorRT engines of the user's AI models (engines\\): list them with their details, say which one a node uses, turn an
engine back into node settings (so the node reuses it instead of building again), delete engines.

Two families of names, by what the model is:
 .onnx models (aiupscale._TRTOnnx._engine):
  user_<model name[:40]>_<sha10><hc|bc|f><conv>o<opt>[n]_<1x3xHxW | dyn_<min>-<opt>-<max>>_trt<version>_<GPU>.engine
  .pth / .safetensors models (nnbackend.TRTNet): user_<name[:40]>_<fp16|bf16|fp32>_o<opt>_<sha10>_<1x3xHxW><dtype>_trt<version>_<GPU>.engine
  next to it (builds since 2026-11-28) <engine>.json: when it was built, how long it took, the settings.
An engine of the other family (a model that was an .onnx and is a .safetensors now, or the reverse) cannot be reused: listed, deletable."""
import json
import os
import re
import time

import aiupscale
import mixes
import anymodel
import nnbackend

ENGINE_DIR = nnbackend.ENGINE_DIR
NEW = re.compile(r"^user_(?P<stem>.+)_(?P<sha>[0-9a-f]{10})(?P<code>hc|bc|f)(?P<conv>\d*)(?P<mix>(?:m[bfx]\d+)?)o(?P<opt>\d)(?P<n>n?)(?P<sp>s?)(?P<til>t[123])?_(?P<shp>dyn_[\dx\-]+|[\dx]+)"
                 r"_trt(?P<trt>[\d.]+)_(?P<gpu>.+)\.engine$")
OLD = re.compile(r"^user_(?P<stem>.+)_(?P<prec>fp16|bf16|fp32)(?P<mix>(?:m[bfx]?\d+)?)(?P<n>n?)_o(?P<opt>\d)_(?P<sha>[0-9a-f]{10})_(?P<shp>[\dx]+?)(?P<dt>float16|bfloat16|float32)?"
                 r"_trt(?P<trt>[\d.]+)_(?P<gpu>.+)\.engine$")
CODE = {"hc": "fp16", "bc": "bf16", "f": "fp32"}
MIX = {v: k for k, v in mixes.CODE.items()}


def _mix(t):
    """the mix in a file name -> (its name, made by this version of the conversion)"""
    return MIX.get(t[:2], ""), not t or t[1 if t[1].isdigit() else 2:] == str(mixes.VERSION)
_INFO = {}


def _env():
    """TensorRT version and GPU name as the file names carry them."""
    gpu, trt = "", ""
    try:
        import tensorrt
        trt = tensorrt.__version__
        import torch
        gpu = torch.cuda.get_device_name(0).replace(" ", "_") if torch.cuda.is_available() else ""
    except Exception:                                    # noqa: BLE001
        pass
    return trt, gpu


def _info(path):
    try:
        key = (path, os.path.getmtime(path))             # (a file saved again under the same name is another model)
        if key not in _INFO:
            _INFO[key] = aiupscale.info(path)
        return _INFO[key]
    except Exception as e:                               # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def padded_shape(path, w, h, eng=None):
    """what the model is given for a w x h picture (aiupscale.geometry: padding, multiples, tiles; a fixed-size model its size)"""
    inf = _info(path)
    if inf.get("error") or inf.get("problem"):
        return None
    return aiupscale.geometry(inf, int(w), int(h), eng)["shape"]


def _built_from(path, eng=None):
    """the file the engine is built from: the model, or its rewritten copy (anymodel.run_file)"""
    inf = _info(path)
    if inf.get("error") or inf.get("problem") or not _is_onnx(path):
        return path
    return anymodel.run_file(path, anymodel.with_choices(inf, eng))


def _dims(s):
    return tuple(int(x) for x in s.split("x"))


def parse(name):
    """a file name -> its parts (None = not an engine of a user model)"""
    m = NEW.match(name)
    if m:
        d = m.groupdict()
        shp = d["shp"]
        dyn = None
        if shp.startswith("dyn_"):
            a, b, c = (_dims(x) for x in shp[4:].split("-"))
            dyn = {"min": a, "opt": b, "max": c}
        prec, (mix, now) = CODE[d["code"]], _mix(d["mix"])
        now = now and d["conv"] in ({str(aiupscale.CONV_VERSION[prec])} | ({"1"} if prec == "fp32" else set()))
        return {"stem": d["stem"], "sha": d["sha"], "precision": prec, "mix": mix, "now": now, "opt_level": int(d["opt"]), "tf32": d["n"] != "n", "sparse": d["sp"] == "s",
                "tiling": {"t1": "fast", "t2": "moderate", "t3": "full"}.get(d["til"], "none"),
                "shape": None if dyn else _dims(shp), "dynamic": dyn, "trt": d["trt"], "gpu": d["gpu"], "family": "onnx"}
    m = OLD.match(name)
    if m:
        d = m.groupdict()
        mix, now = _mix(d["mix"])
        now = now and (d["prec"] != "bf16" or bool(d["mix"]))
        return {"stem": d["stem"], "sha": d["sha"], "precision": d["prec"], "mix": mix, "now": now, "opt_level": int(d["opt"]), "tf32": d["n"] != "n",
                "shape": _dims(d["shp"]), "dynamic": None, "trt": d["trt"], "gpu": d["gpu"], "family": "torch"}
    return None


def _args_for(parts, input_name="input"):
    """trtexec text for an engine's settings (the engine dialog shows and parses it)"""
    nm = input_name
    s = ""
    if parts["dynamic"]:
        d = parts["dynamic"]
        s = " ".join(f"--{k}Shapes={nm}:{'x'.join(map(str, d[k]))}" for k in ("min", "opt", "max"))
    s += f" --saveEngine=OUTPUT_PATH --builderOptimizationLevel={parts['opt_level']}"
    if parts.get("sparse"):
        s += " --sparsity=enable"
    if parts.get("tiling") in ("fast", "moderate", "full"):
        s += f" --tilingOptimizationLevel={ {'fast': 1, 'moderate': 2, 'full': 3}[parts['tiling']] }"
    if parts["precision"] == "fp16":
        s += " --fp16"
    elif parts["precision"] == "bf16":
        s += " --bf16"
    return s.strip()


def settings_of(parts, path):
    """node settings (f.p.engine) that make the node's engine file exactly this one"""
    inf = _info(path)
    e = {"type": "image", "precision": parts["precision"], "opt_level": parts["opt_level"], "workspace": 0,
         "shape": "dynamic" if parts["dynamic"] else "static", "frames": 0}
    if parts["precision"] == "fp32":
        e["tf32"] = parts["tf32"]
    else:                                                # picked by hand: used as it is (only a broken picture is refused)
        e["fast"] = True
    if parts.get("mix"):
        e["mix"] = parts["mix"]
    e["sparse"], e["tiling"] = bool(parts.get("sparse")), parts.get("tiling") or "none"
    e["args"] = _args_for(parts, inf.get("input_name") or "input") if parts["dynamic"] else ""
    if parts["family"] == "torch":                       # a PyTorch model: one engine per input size, no size range
        e["shape"], e["args"] = "static", ""
    return e


def _fits(parts, key):
    d = parts["dynamic"]
    return bool(d) and len(d["min"]) == len(key) and all(a <= s <= b for a, s, b in zip(d["min"], key, d["max"]))


def _is_onnx(path):
    return os.path.splitext(path)[1].lower() == ".onnx"


def expected(path, eng, key):
    """the engine file a node with these settings uses for input shape `key`: the name aiupscale builds, without building"""
    if key is None:
        return None
    trt, gpu = _env()
    if not _is_onnx(path):                                # PyTorch model: nnbackend.TRTNet, one engine per input shape
        name, dt = aiupscale.torch_engine(path, eng)
        return f"{name}_{aiupscale._sha(path)}_{'x'.join(map(str, key))}{dt}_trt{trt}_{gpu}.engine"
    tag = aiupscale.engine_tag(_built_from(path, eng), eng, _info(path).get("weights") or "fp32")
    prof = eng.get("profile") if eng.get("shape") == "dynamic" else None
    if _info(path).get("fixed"):
        prof = None
    dyn = prof is not None and len(prof[0]) == len(key) and all(a <= s <= b for a, s, b in zip(prof[0], key, prof[2]))
    shp = ("dyn_" + "-".join("x".join(map(str, s)) for s in prof)) if dyn else "x".join(map(str, key))
    return f"user_{os.path.splitext(os.path.basename(path))[0][:40]}_{tag}_{shp}_trt{trt}_{gpu}.engine"


def _meta(file):
    try:
        with open(os.path.join(ENGINE_DIR, file + ".json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:                                    # noqa: BLE001
        return None


def write_meta(engine_path, seconds, eng, dyn_profile):
    """called by aiupscale after a build: how long it took and with what"""
    try:
        trt, gpu = _env()
        with open(engine_path + ".json", "w", encoding="utf-8") as f:
            json.dump({"built": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(seconds, 1), "precision": eng.get("precision"),
                       "mix": eng.get("mix") or "", "opt_level": eng.get("opt_level"), "workspace": eng.get("workspace"), "tf32": eng.get("tf32"),
                       "sparse": bool(eng.get("sparse")), "tiling": eng.get("tiling") or "none",
                       "dynamic": [list(s) for s in dyn_profile] if dyn_profile else None, "trt": trt, "gpu": gpu}, f)
    except Exception:                                    # noqa: BLE001
        pass


def listing(model, engine, w, h, settings):
    """everything the model library shows for one model. engine: the node's engine settings or None; settings(path, engine) -> the complete
    ones the node uses (blocks.ai_engine)."""
    path = str(model or "").strip().strip('"')
    if not path or not os.path.isfile(path):
        return {"error": "model file not found"}
    inf = _info(path)
    eng = settings(path, engine)
    trt, gpu = _env()
    key = padded_shape(path, w, h, eng)
    exp = expected(path, eng, key)
    stem = os.path.splitext(os.path.basename(path))[0][:40]
    sha = aiupscale._sha(_built_from(path, eng))
    rows, total = [], 0
    try:
        names = sorted(os.listdir(ENGINE_DIR))
    except OSError:
        names = []
    for n in names:
        if not n.endswith(".engine") or not n.startswith("user_"):
            continue
        parts = parse(n)
        if not parts or parts["stem"] != stem:
            continue
        fp = os.path.join(ENGINE_DIR, n)
        st = os.stat(fp)
        total += st.st_size
        why = ""
        if parts["family"] != ("onnx" if _is_onnx(path) else "torch"):
            why = "made for this model as another kind of file (.onnx / .pth) - it cannot reuse it"
        elif parts["sha"] != sha:
            why = "built for another copy of this model file"
        elif parts["trt"] != trt:
            why = f"built with TensorRT {parts['trt']} (this is {trt})"
        elif parts["gpu"] != gpu:
            why = f"built for {parts['gpu'].replace('_', ' ')}"
        elif not parts["now"]:
            why = "made by an older version of this app"
        fits = bool(key) and ((parts["shape"] is not None and tuple(parts["shape"]) == tuple(key)) or _fits(parts, key))
        rows.append({"file": n, "mb": round(st.st_size / 1e6, 1), "built": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
                     "precision": parts["precision"], "mix": parts["mix"], "option": mixes.option_of(dict(settings_of(parts, path), args="")), "opt_level": parts["opt_level"], "tf32": parts["tf32"],
                     "shape": list(parts["shape"]) if parts["shape"] else None,
                     "dynamic": {k: list(v) for k, v in parts["dynamic"].items()} if parts["dynamic"] else None,
                     "trt": parts["trt"], "gpu": parts["gpu"].replace("_", " "), "usable": not why, "why": why, "fits": fits and not why,
                     "current": n == exp, "meta": _meta(n)})
    rows.sort(key=lambda r: (not r["usable"], r["built"], r["file"]))      # a stable order: choosing an engine must not move its row
    return {"model": {"name": os.path.basename(path), "mb": round(os.path.getsize(path) / 1e6, 1), "info": inf}, "trt": trt, "gpu": gpu.replace("_", " "),
            "settings": {k: eng[k] for k in ("precision", "mix", "opt_level", "workspace", "shape", "tf32", "type", "frames", "args", "range", "bgr", "big")},
            "used": aiupscale.run_note(path).get("used"),
            "profile": [list(s) for s in eng["profile"]] if eng.get("profile") else None,
            "input": list(key) if key else None, "expected": exp, "engines": rows, "total_mb": round(total / 1e6, 1),
            "folder_mb": round(sum(os.path.getsize(os.path.join(ENGINE_DIR, n)) for n in names if os.path.isfile(os.path.join(ENGINE_DIR, n))) / 1e6)}


def pick(model, file):
    """node settings that make `model` use engine `file`"""
    path = str(model or "").strip().strip('"')
    parts = parse(os.path.basename(file))
    if not parts or parts["family"] != ("onnx" if _is_onnx(path) else "torch"):
        return {"error": "this engine cannot be reused by this model"}
    return {"engine": settings_of(parts, path)}


def fit(path, w, h, eng):
    """how a w x h picture goes through the model: {"in", "out", "how": whole / resize / tiles, "tile", "n"}"""
    sp = _info(path)
    g = aiupscale.geometry(sp, int(w), int(h), eng)
    a, b = g["resize"] or (int(w), int(h))
    s = sp.get("scale") or 1
    r = {"in": [int(w), int(h)], "out": [round(a * s), round(b * s)] if sp.get("scale") else None, "how": "resize" if g["resize"] else "whole", "tile": None, "n": 1}
    t = g["tile"]
    if not t:                                            # tiles because of the memory, found when it ran
        n = (aiupscale.run_note(path).get("tiles") or {}).get(f"{g['pw']}x{g['ph']}|{eng['precision']}")
        t = n and n["tile"]
        r["memory"] = bool(t)
    if t:
        r.update(how="tiles", tile=list(t), n=len(aiupscale.tile_starts(g["pw"], t[0])) * len(aiupscale.tile_starts(g["ph"], t[1])))
    elif g["resize"]:
        r["tile"] = list(g["resize"])
    return r


def _dual_status(path, w, h, eng):
    """a DUAL model's line: its engines are dual-convert's, one per picture size (dualmodel.py)"""
    import dualmodel
    if path.lower().endswith(".engine"):
        return {"n": 1, "fits": True, "current": True}
    trt, gpu = _env()
    g = aiupscale.geometry(_info(path), int(w), int(h), eng)
    size = tuple(g["tile"] or (g["pw"], g["ph"]))
    form = "routing-na" if str(eng.get("dual_routing") or "") == "routing-na" else "standard"
    ok = [e for e in dualmodel.built(path, anymodel.sha(path), form) if (e[3], e[4]) == (trt, gpu)]
    fits = any((e[1], e[2]) == size for e in ok)
    return {"n": len(ok), "fits": fits, "current": fits}


def status(paths, w, h, settings, chosen=None):
    """one line per model for the library table: {path: {"n": usable engines, "fits": the one these settings use for a w x h picture is built, "precision", "shape"}}"""
    out = {}
    for p in paths or []:
        try:
            c = anymodel.kept(p)
            if c is None:                                 # not checked yet: the window asks for the check first (reading every file here would block it)
                out[p] = {"n": 0, "fits": False, "pending": True}
                continue
            if c.get("problem"):
                out[p] = {"n": 0, "fits": False}
                continue
            e = (chosen or {}).get(p)
            if c.get("kind") == "dual":
                eng = settings(p, e)
                out[p] = dict(_dual_status(p, w, h, eng), used=aiupscale.run_note(p).get("used"), fit=fit(p, w, h, eng), precision=None, shape=None, dynamic=False)
                continue
            if not mixes.option_of(e):                    # nothing chosen: the engine that is really used, which may not be the FP16 one
                import enginetest
                a = enginetest.auto(p, e, w, h, settings)
                e = e if a in ("fast", "bf16") else {**(e or {}), **mixes.SETTINGS[a]}
            r = listing(p, e, w, h, settings)
            ok = [e for e in r.get("engines") or [] if e.get("usable")]
            now, eng = [e for e in ok if e.get("current")], settings(p, e)
            want = (eng["precision"], eng.get("mix") or "", eng["opt_level"], eng["precision"] != "fp32" or bool(eng["tf32"]))
            fits = now or [e for e in ok if e.get("fits") and (e["precision"], e["mix"], e["opt_level"], e["precision"] != "fp32" or e["tf32"]) == want]      # (a size range TensorRT could not build: one size)
            best = (fits or [e for e in ok if e.get("fits")] or ok or [None])[0]
            out[p] = {"n": len(ok), "fits": bool(fits), "current": bool(now), "used": r.get("used"), "fit": fit(p, w, h, eng), "precision": best and best.get("precision"), "option": best and best.get("option"), "chosen": mixes.option_of((chosen or {}).get(p)),
                      "shape": best and (best.get("shape") if not best.get("dynamic") else None), "dynamic": bool(best and best.get("dynamic"))}
        except Exception as e:                            # noqa: BLE001 - one unreadable model must not hide the others
            out[p] = {"n": 0, "fits": False, "error": str(e)[:80]}
    return out


def delete(files):
    """remove engines (and their .json); only files of this folder that look like engines"""
    done, gone_mb = [], 0.0
    for n in files or []:
        n = os.path.basename(str(n))
        fp = os.path.join(ENGINE_DIR, n)
        if not n.endswith(".engine") or not os.path.isfile(fp):
            continue
        try:
            gone_mb += os.path.getsize(fp) / 1e6
            os.remove(fp)
            done.append(n)
            for extra in (fp + ".json",):
                if os.path.isfile(extra):
                    os.remove(extra)
        except OSError:
            pass
    return {"deleted": done, "freed_mb": round(gone_mb, 1)}
