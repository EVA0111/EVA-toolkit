"""The precision options of a model in the model library (mixes.OPTIONS): which ones it has, how fast and how exact each is on this PC and for
this picture size, and the same place of one frame through all of them.

Speed is the model alone (no decoding, no other filters). Exactness is the difference to the model in full precision (Exact), in 8-bit
levels over the whole picture: the mean, and the level the worst 1 % of the values start at."""
import base64
import io
import json
import os
import time

import numpy as np

import aiupscale
import anymodel
import engines
import mixes
import nnbackend

FRAMES = 3                                               # of the video: the one shown and two more
CROP = (320, 240)                                        # the place shown side by side
BOOST = 100                                              # the difference picture is this much stronger


def way(path):
    """who runs this model with the backend chosen: trt / torch (PyTorch alone) / '' (no choice of precision there)"""
    sp, b = engines._info(path), nnbackend.backend()
    if sp.get("error") or sp.get("problem") or sp["kind"] in ("dual", "torchscript") or b == "directml":
        return ""
    if sp["kind"] == "onnx":
        return "trt" if nnbackend.tensorrt_available() else ""
    return "trt" if b == "tensorrt" and nnbackend.tensorrt_available() else "torch"


def _own(engine):
    """the choices that are not about precision: they stay whatever option is picked"""
    return {k: v for k, v in (engine or {}).items() if k in ("range", "bgr", "big")}


def _source(path, engine, settings):
    eng = settings(path, {**_own(engine), **mixes.SETTINGS["fast"]})
    src = engines._built_from(path, eng)
    return src, aiupscale._sha(src)


def _known(path, engine, settings, look=True):
    """what the model's layers are; a PyTorch model shows them only after its first engine (None until then)"""
    src, sha = _source(path, engine, settings)
    try:
        with open(mixes._kept_file(sha), encoding="utf-8") as f:
            d = json.load(f)
        if d.get("v") == mixes.VERSION:
            return d
    except (OSError, ValueError):
        pass
    return mixes.has(src, sha) if look and engines._is_onnx(path) else None


def _file(path):
    return os.path.join(anymodel.CHECK_DIR, aiupscale._sha(path) + ".options.json")


def _read(path):
    try:
        with open(_file(path), encoding="utf-8") as f:
            d = json.load(f)
        return d if d.get("v") == mixes.VERSION else {}
    except (OSError, ValueError):
        return {}


def _keep(path, key, change):
    d = _read(path)
    d["v"] = mixes.VERSION
    e = d.setdefault("sizes", {}).setdefault(key, {"rows": {}})
    change(e)
    e["when"] = time.time()
    os.makedirs(anymodel.CHECK_DIR, exist_ok=True)
    tmp = f"{_file(path)}.{os.getpid()}.part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
    os.replace(tmp, _file(path))


def _key(path, engine, w, h, how):
    trt, gpu = engines._env()
    return "|".join([how, trt if how == "trt" else "", gpu, str((engine or {}).get("range") or "auto"), f"{w}x{h}"])


def auto(path, engine, w, h, settings):
    """the option used while none is chosen: FP16 (BF16 for a file made for it), or what its check on the first run went on with"""
    eng = settings(path, _own(engine) or None)
    if eng["precision"] == "bf16":
        return "bf16"
    how = way(path)
    if how == "trt" and not engines._is_onnx(path):      # (its check keeps no file: what the last run ended with)
        u = aiupscale.run_note(path).get("used") or {}
        return u["option"] if u.get("off") and u.get("option") in mixes.NAMES else "fast"
    if how == "trt":
        try:
            src, sp = engines._built_from(path, eng), engines._info(path)
            t = aiupscale._TRTOnnx(src, eng, None, sp.get("weights") or "fp32")
            shape = aiupscale.geometry(sp, w, h, eng)["shape"]
            if os.path.isfile(t.mark(shape)):            # TensorRT could not build it
                return "high"
            with open(t.mark(shape, ".drawn1.json" if t.weights == "fp16" else ".drawn.json"), encoding="utf-8") as f:
                d = json.load(f).get("mean_diff")
            if d is not None and not d <= aiupscale.FP16_MAX_DIFF:
                return "balanced" if mixes.has(src, aiupscale._sha(src))["long"] else "exact"
        except (OSError, ValueError):
            pass
    return "fast"


def listing(path, engine, w, h, settings):
    """the rows of the list. settings(path, engine) -> the complete engine settings (blocks.ai_engine)"""
    path = str(path or "").strip().strip('"')
    if not os.path.isfile(path):
        return {"error": "model file not found"}
    w, h, how = int(w), int(h), way(path)
    if not how:
        return {"options": [], "backend": nnbackend.backend()}
    known = _known(path, engine, settings) if how == "trt" else None
    ids = mixes.fitting(known) if how == "trt" else ["fast", "exact", "bf16"]
    if how == "trt" and known is None:                   # a PyTorch model before its first engine: these two depend on its layers
        ids = [i for i in ids if i not in ("balanced", "xfine")]
    sizes = _read(path).get("sizes") or {}
    key = _key(path, engine, w, h, how)
    here, other = sizes.get(key), None
    if not here:                                         # measured with another picture size: better than nothing, and said
        same = [(v.get("when") or 0, k) for k, v in sizes.items() if k.rsplit("|", 1)[0] == key.rsplit("|", 1)[0]]
        if same:
            k = max(same)[1]
            here, other = sizes[k], k.rsplit("|", 1)[1]
    got = (here or {}).get("rows") or {}
    rows = []
    shape = engines.padded_shape(path, w, h, settings(path, _own(engine) or None))
    for i in ids:
        r = {"id": i, "name": mixes.NAMES[i], "what": mixes.words(i, known) if how == "trt" else {"fast": "FP16", "exact": "Full FP32", "bf16": "BF16"}[i],
             "settings": mixes.SETTINGS[i], **{k: got[i][k] for k in ("fps", "mean", "worst", "error") if i in got and k in got[i]}}
        if how == "trt":
            f = engines.expected(path, settings(path, {**_own(engine), **mixes.SETTINGS[i]}), shape)
            r["built"] = bool(f) and os.path.isfile(os.path.join(engines.ENGINE_DIR, f))
        rows.append(r)
    missing = [r["id"] for r in rows if not r.get("fps") and not r.get("error")]
    best, weak = mixes.rate(rows)
    if missing:                                          # nothing is suggested before all are known; the two that lost to another option on every model tried wait behind the link
        best = None
        weak |= {"bf16", "bf16fine"} & set(missing) if how == "trt" else set()
    for r in rows:
        r["weak"] = r["id"] in weak or bool(r.get("error"))
    return {"options": rows, "suggested": best, "chosen": mixes.option_of(engine), "auto": auto(path, engine, w, h, settings), "size": f"{w}x{h}",
            "other_size": other, "frames": (here or {}).get("frames"), "gpu": engines._env()[1].replace("_", " "), "way": how, "missing": missing}


# ---------------------------------------------------------------- running
class _Job:
    """one model, its input pictures, and its options opened one after another"""

    def __init__(self, path, engine, settings, clip, frames, w, h):
        import torch
        import vapoursynth as vs
        self.path, self.engine, self.settings, self.how = path, engine, settings, way(path)
        eng = settings(path, _own(engine) or None)
        self.sp = sp = anymodel.with_choices(anymodel.spec(path), eng)
        if sp.get("problem"):
            raise ValueError(f"{os.path.basename(path)} can't be used here. {sp['problem']}")
        if clip is not None:
            w, h = clip.width, clip.height
        self.g = g = aiupscale.geometry(sp, w, h, eng)
        self.size = (w, h)
        self.form = aiupscale._Form(sp, eng)
        if g["resize"] and clip is not None:
            clip = vs.core.resize.Spline36(clip, *g["resize"])
        self.w, self.h = g["resize"] or (w, h)
        tile = g["tile"]
        notes = [v["tile"] for k, v in (aiupscale.run_note(path).get("tiles") or {}).items() if k.startswith(f"{g['pw']}x{g['ph']}|")]
        if not tile and notes:                           # the whole picture did not fit into the graphics memory before
            tile = min(notes, key=lambda t: t[0] * t[1])
        self.tile = tuple(tile) if tile and tuple(tile) != (g["pw"], g["ph"]) else None
        self.runs = 1 if not self.tile else len(aiupscale.tile_starts(g["pw"], tile[0])) * len(aiupscale.tile_starts(g["ph"], tile[1]))
        dev = nnbackend.device()

        def load(n):
            f = clip.get_frame(n)
            t = torch.from_numpy(np.stack([np.asarray(f[p]) for p in range(3)]))[None].to(dev).clamp_(0, 1)
            return aiupscale._mirror(t, g["pad"], g["pw"] - self.w - g["pad"], g["pad"], g["ph"] - self.h - g["pad"]) if g["pad"] else t
        self.x = []                                      # (what the model is given, the picture itself)
        for n in frames if clip is not None else ():
            if g["vsr"]:
                T = g["vsr"][0]
                ts = [load(min(max(n + k, 0), clip.num_frames - 1)) for k in range(-(T // 2), T - T // 2)]
                self.x.append((aiupscale._vsr_input([self.cut(self.form.into(t)) for t in ts], g["vsr"][1]), self.cut(ts[T // 2])))
            else:
                t = self.cut(load(n))
                self.x.append((self.form.into(t), t))
        a, b = self.tile or (g["pw"], g["ph"])
        t = torch.from_numpy(anymodel.drawing(a, b))[None].to(dev)
        d = self.form.into(t)
        self.drawn = (aiupscale._vsr_input([d] * g["vsr"][0], g["vsr"][1]) if g["vsr"] else d, t)      # what the first run is checked on (aiupscale._probe)
        if not self.x:
            self.x = [self.drawn]
        self.file = engines._built_from(path, eng)
        self.run = self.net = None
        with aiupscale._LOCK:                            # the models of the chain give their graphics memory back (they load again when they are needed)
            for m in aiupscale._CACHE.values():
                m.run = None
        aiupscale._clear()

    def cut(self, t):
        if not self.tile:
            return t
        (a, b), (H, W) = self.tile, t.shape[-2:]
        y, x = max(0, (H - b) // 2), max(0, (W - a) // 2)
        return t[..., y:y + b, x:x + a].contiguous()

    def open(self, oid):
        """this option and nothing else: no going on with another one, that would measure the wrong thing"""
        self.close()
        eng = self.settings(self.path, {**_own(self.engine), **mixes.SETTINGS[oid]})
        if engines._is_onnx(self.path):
            self.run = aiupscale._TRTOnnx(self.file, eng, self.sp.get("fixed"), self.sp.get("weights") or "fp32")
            self.run.checked = True
            self.call = self.run
        else:
            self.run = r = aiupscale._Torch(self.path, eng)
            self.net = net = r.engine() if self.how == "trt" else r.net
            self.call = lambda x: net(x.to(r.dtype)).float()

    def close(self):
        self.run = self.net = self.call = None
        aiupscale._clear()

    def once(self, x):
        import torch
        with aiupscale._LOCK, torch.no_grad():
            o = self.call(x)
            if self.net is not None and getattr(self.net, "failed", False):
                raise RuntimeError(str(self.net.error))
            return o[0] if isinstance(o, (tuple, list)) else o

    def picture(self, x, t):
        """the result as the filter gives it out: 0..1, without the padding -> [3,h,w]"""
        o = self.once(x)
        if self.g["vsr"]:
            o = aiupscale._vsr_output(o, self.g["vsr"][0])
        if not bool(o.isfinite().all()):
            raise ArithmeticError("The picture is broken (numbers out of range)")
        o = self.form.back(o, t)
        p = self.g["pad"]
        if p and not self.tile:
            s = o.shape[-1] / self.g["pw"]
            o = o[..., int(p * s):int(p * s) + round(self.h * s), int(p * s):int(p * s) + round(self.w * s)]
        return o.clamp(0, 1)[0]

    def speed(self, stopped):
        """pictures per second, the best of three short runs"""
        import torch
        x, best = self.x[0][0], 0.0
        sync = torch.cuda.synchronize if x.is_cuda else (lambda: None)
        for _ in range(3):
            self.once(x)
        for _ in range(3):
            if stopped():
                raise nnbackend.BuildCancelled("stopped")
            sync()
            n, t0 = 0, time.perf_counter()
            while n < 6 or time.perf_counter() - t0 < 0.7:
                self.once(x)
                n += 1
            sync()
            best = max(best, n / (time.perf_counter() - t0))
        return best / self.runs


def _levels(a, b):
    """(mean, where the worst 1 % starts) of the difference of picture lists, in 8-bit levels"""
    import torch
    total, n, hist = 0.0, 0, torch.zeros(25501, dtype=torch.float64)
    for p, q in zip(a, b):
        d = (p.float() - q.to(p.device).float()).abs() * 255
        total, n = total + float(d.double().sum()), n + d.numel()
        hist += torch.bincount((d * 100).round().long().clamp(0, 25500).flatten().cpu(), minlength=25501).double()
    c = torch.cumsum(hist, 0)
    return total / n, float(torch.searchsorted(c, 0.99 * n)) / 100


def _plain(e):
    t = " ".join(str(e).split())
    if aiupscale._is_memory(e):
        return "Not enough graphics memory"
    if isinstance(e, ArithmeticError):
        return t
    return f"TensorRT can't build it: {t[:160]}"


def measure(path, engine, settings, clip=None, frames=(), w=720, h=480, say=None, stopped=None, ids=None):
    """builds what is missing, and measures every option (or the ones in ids). say(dict) is told before and after each; results are kept as
    they come, so a stopped measuring loses nothing. -> listing()"""
    say, stopped = say or (lambda d: None), stopped or (lambda: False)
    job = _Job(path, engine, settings, clip, list(frames), w, h)
    if not job.how:
        raise ValueError("There is nothing to choose here: this backend runs the model as the file is.")
    key = _key(path, engine, *job.size, job.how)
    of = lambda: [o["id"] for o in listing(path, engine, *job.size, settings)["options"]]
    todo, done, ref, k = ["exact"] + [i for i in of() if i != "exact"], [], None, 0
    try:
        while k < len(todo):
            i = todo[k]
            k += 1
            if ids and i not in ids and i != "exact":
                continue
            if stopped():
                raise nnbackend.BuildCancelled("stopped")
            say({"id": i, "name": mixes.NAMES[i], "n": k, "of": len(todo), "state": "building"})
            row = {}
            try:
                job.open(i)
                job.once(job.x[0][0])                    # (this builds the engine)
                say({"id": i, "name": mixes.NAMES[i], "n": k, "of": len(todo), "state": "measuring"})
                pics = [job.picture(x, t).cpu() for x, t in job.x]
                raw = job.once(job.drawn[0]).clamp(0, 1).cpu()
                row["fps"] = round(job.speed(stopped), 1)
                if i == "exact":
                    ref = (pics, raw)
                    row.update(mean=0.0, worst=0.0)
                elif ref:
                    m, q = _levels(pics, ref[0])
                    row.update(mean=round(m, 3), worst=round(q, 2))
                    _verdict(job, i, float((raw - ref[1]).abs().mean()) * 255)
            except nnbackend.BuildCancelled:
                raise
            except Exception as e:                       # noqa: BLE001 - this option only: said in its row
                row["error"] = _plain(e)
            job.close()
            _keep(path, key, lambda d: (d["rows"].__setitem__(i, row), d.update(frames=len(job.x) if clip is not None else 0)))
            done.append(i)
            say({"id": i, "name": mixes.NAMES[i], "n": k, "of": len(todo), "state": "done", "row": row})
            todo += [x for x in of() if x not in todo]   # a PyTorch model: its first engine showed which options it has
    finally:
        job.close()
    return listing(path, engine, *job.size, settings)


def _verdict(job, oid, d):
    """the check of an option's first run in the chain compares the same two engines on the same drawing: done here already"""
    r = job.run
    if not hasattr(r, "mark") or r.eng["precision"] == "fp32":
        return
    f = r.mark(job.drawn[0].shape, ".drawn1.json" if r.weights == "fp16" else ".drawn.json")
    if not os.path.isfile(f):
        with open(f, "w", encoding="utf-8") as fh:
            json.dump({"mean_diff": round(d, 3), "ok": d <= aiupscale.FP16_MAX_DIFF}, fh)


def _png(a):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG", compress_level=3)
    return base64.b64encode(b.getvalue()).decode("ascii")


def compare(path, engine, settings, clip, frame, say=None, stopped=None):
    """one frame through every option that is built: the same place of each picture (where the options differ most), and its difference to
    Exact, made BOOST times stronger"""
    import torch
    say, stopped = say or (lambda d: None), stopped or (lambda: False)
    job = _Job(path, engine, settings, clip, [frame], clip.width, clip.height)
    lst = listing(path, engine, *job.size, settings)["options"]
    ids = [r["id"] for r in lst if not r.get("error") and (r.get("built") or job.how == "torch")]
    if "exact" not in ids or len(ids) < 2:
        raise ValueError("Measure the options first, so there is something to compare.")
    pics, off = {}, {}
    try:
        for k, i in enumerate(["exact"] + [x for x in ids if x != "exact"]):
            if stopped():
                raise nnbackend.BuildCancelled("stopped")
            say({"id": i, "name": mixes.NAMES[i], "n": k + 1, "of": len(ids), "state": "measuring"})
            job.open(i)
            try:
                pics[i] = job.picture(*job.x[0]).cpu()
            except ArithmeticError:
                continue
            off[i] = _levels([pics[i]], [pics["exact"]])[0]
    finally:
        job.close()
    ref = pics["exact"]
    H, W = ref.shape[-2:]
    cw, ch = min(CROP[0], W), min(CROP[1], H)
    d = (pics[max(off, key=off.get)] - ref).abs().mean(0)[None, None]
    m = torch.nn.functional.avg_pool2d(d, (ch, cw), stride=8)[0, 0]
    y, x = divmod(int(m.argmax()), m.shape[1])
    y, x = min(y * 8, H - ch), min(x * 8, W - cw)
    rows = []
    for i in [r["id"] for r in lst if r["id"] in pics]:
        a, b = pics[i][:, y:y + ch, x:x + cw], ref[:, y:y + ch, x:x + cw]
        to8 = lambda t: (t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
        rows.append({"id": i, "name": mixes.NAMES[i], "off": round(off[i], 3), "pic": _png(to8(a)), "diff": _png(to8((a - b).abs() * BOOST))})
    return {"frame": frame, "rows": rows, "at": [x, y, cw, ch], "size": [W, H], "boost": BOOST}
