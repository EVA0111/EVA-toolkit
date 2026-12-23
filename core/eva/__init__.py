"""EVA toolkit for VapourSynth scripts: the app's repair steps as plain functions, for any YUV clip in any program.

    import eva
    clip = eva.source("episode.mkv")            # or any clip you already have
    clip = eva.ivtc(clip)                       # telecined NTSC film -> 23.976 fps  (eva.pal / eva.deinterlace for the rest)
    clip = eva.deblock(clip)                    # MPEG blocks and mosquito noise
    clip = eva.halos(clip, strength=0.8)        # halos, ringing, third lines
    clip = eva.colour_bleed(clip)
    clip.set_output()

Every function takes a clip first and gives back a clip of the same format, size and length (ivtc, pal, deinterlace, resize
and crop change what their name says). 8 to 16 bit and float, any subsampling, limited or full range. Settings that cannot
work say so instead of passing the picture through untouched.
eva.engine is the app's whole engine; scripts saved by the app use it, so they give the app's own frames.
"""
import functools as _ft
import hashlib as _hashlib
import importlib as _il
import json as _json
import os as _os
import sys as _sys

import vapoursynth as vs

_HERE = _os.path.dirname(_os.path.abspath(__file__))
PACKAGED = _os.path.isdir(_os.path.join(_HERE, "_core"))    # installed package: its own private copy of the engine
if not PACKAGED and _os.path.dirname(_HERE) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_HERE))            # inside EVA toolkit: core\eva next to the engine


def _mod(name):
    return _il.import_module(f"eva._core.{name}" if PACKAGED else name)


engine = _mod("vsgraph")
_nn, _paths, _ld = _mod("nnbackend"), _mod("paths"), _mod("ldtools")
core = vs.core
__version__ = "0.2.0"
__all__ = ["source", "ivtc", "pal", "deinterlace", "deblock", "dots", "halos", "colour_bleed", "repair", "colour_shift",
           "anti_alias", "stabilize", "sharpen", "grain", "resize", "crop", "grade", "field_align", "dropouts", "steady_colour",
           "credit_text", "backend", "job", "run", "jetpack", "engine", "EvaError"]


class EvaError(RuntimeError):
    """something a script can fix: a missing package, a clip or a value a function cannot work with"""


# ------------------------------------------------------------------ where the neural models run
_BACKEND = None


def backend(name=None, gpu=None):
    """Where the neural models run: "tensorrt" (NVIDIA, fastest; builds an engine once per picture size), "directml" (any
    Windows GPU), "pytorch", or "auto" = the best one here. Returns the one in use. gpu: DirectML adapter number."""
    global _BACKEND
    if name is not None or _BACKEND is None:
        want = "tensorrt" if name in (None, "auto") else str(name).lower()
        if want not in ("tensorrt", "directml", "pytorch"):
            raise EvaError(f'eva.backend: "{name}" is not one of auto, tensorrt, directml, pytorch')
        _nn.set_backend(want, gpu)
        _BACKEND = _nn.backend()
        if name not in (None, "auto") and _BACKEND != want:
            print(f"eva: {want} is not available here, using {_BACKEND}", file=_sys.stderr, flush=True)
    return _BACKEND


def _model(module, what, *args):
    """the engine module of a neural model, ready to run - or a message that says what is missing"""
    try:
        import torch  # noqa: F401
    except ImportError:
        raise EvaError(f"eva.{what} needs PyTorch: pip install torch (NVIDIA: from https://download.pytorch.org/whl/cu130)") from None
    m = _mod(module)
    if not m.available(*args):
        raise EvaError(f"eva.{what}: the model file is missing in {_paths.MODELS}")
    backend()
    return m


# ------------------------------------------------------------------ any clip in, the same kind of clip out
def _props(clip):
    return clip.get_frame(0).props


def _check(clip, what, colour=True):
    if not isinstance(clip, vs.VideoNode):
        raise EvaError(f"eva.{what}: the first argument must be a VapourSynth clip, not {type(clip).__name__}")
    if clip.format is None or not clip.width or not clip.height:
        raise EvaError(f"eva.{what}: the clip changes its format or size along the way; make it constant first")
    if clip.format.color_family == vs.RGB:
        raise EvaError(f"eva.{what} works on YUV: convert first, e.g. core.resize.Bicubic(clip, format=vs.YUV444P16, matrix_s='709')")
    if colour and clip.format.color_family == vs.GRAY:
        raise EvaError(f"eva.{what} works on colour, and this clip has none")
    return clip


def _full_range(clip):
    p = dict(_props(clip))                               # VapourSynth R81: _Range (1 = full); older scripts: _ColorRange (0 = full)
    return p["_Range"] == 1 if "_Range" in p else p.get("_ColorRange") == 0


def _through(clip, what, fn, planes="yuv", chroma="444", grey=False):
    """Runs fn on a 16-bit limited-range copy (chroma "444", or "420" for the models made for it) and adds what fn CHANGED to
    the original picture: what a step leaves alone stays exactly as it was, whatever the format. planes: "y", "uv", "yuv".
    grey: the step is of use on a clip without colour too."""
    f = _check(clip, what, colour=planes != "y" and not grey).format
    gray, full = f.color_family == vs.GRAY, _full_range(clip)
    fl = f.sample_type == vs.FLOAT
    hi = f.replace(bits_per_sample=16, sample_type=vs.INTEGER)          # the clip itself at 16 bit, its own subsampling
    kw = dict(range_in=1 if full else 0, range=0)
    base = core.resize.Point(clip, format=hi.id, **kw)
    px, py = clip.width % 2, clip.height % 2                             # odd sizes (4:4:4, grey): one column / line more for the model
    if px or py:                                                         # repeated picture, not a black edge
        W, H = clip.width + px, clip.height + py
        base = core.resize.Point(base, W, H, src_width=W, src_height=H)
    base = core.std.SetFrameProps(base, _Range=vs.RANGE_LIMITED)
    if gray:
        c = core.std.BlankClip(base, format=vs.YUV420P16 if chroma == "420" else vs.YUV444P16, color=[0, 32768, 32768], keep=True)
        c = core.std.CopyFrameProps(core.std.ShufflePlanes([base, c], [0, 1, 2], vs.YUV), base)
    else:
        want = vs.YUV420P16 if chroma == "420" else vs.YUV444P16
        c = base if hi.id == want else core.resize.Spline36(base, format=want)
    out = fn(c)
    if out.format.id != c.format.id:
        out = core.resize.Point(out, format=c.format.id)
    if gray:
        res = core.std.ShufflePlanes(out, 0, vs.GRAY)
    elif hi.id == c.format.id:
        res = out
    else:
        a, b = (core.resize.Spline36(q, format=hi.id) for q in (out, c))
        res = core.std.Expr([base, a, b], "x y + z -")
        res = core.std.ShufflePlanes([out, res], [0, 1, 2], vs.YUV)     # luma never went through the colour conversion
    if not gray and planes != "yuv":
        src = [res, base] if planes == "y" else [base, res]
        res = core.std.ShufflePlanes(src, [0, 1, 2], vs.YUV)
    if px or py:
        res = core.std.Crop(res, right=px, bottom=py)
    res = core.std.SetFrameProps(res, _Range=vs.RANGE_LIMITED)
    if f.id != hi.id or full:
        dk = {} if fl or f.bits_per_sample == 16 else dict(dither_type="error_diffusion")
        res = core.resize.Point(res, format=f.id, range_in=0, range=1 if full else 0, **dk)
    return core.std.CopyFrameProps(res, clip)


def _num(what, name, v, lo, hi):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise EvaError(f"eva.{what}: {name} must be a number from {lo:g} to {hi:g}, not {v!r}") from None
    if not lo <= x <= hi:
        raise EvaError(f"eva.{what}: {name}={v} is outside {lo:g} to {hi:g}")
    return x


def _pick(what, name, v, options):
    if v not in options:
        raise EvaError(f"eva.{what}: {name}={v!r} is not one of {', '.join(map(str, options))}")
    return v


# ------------------------------------------------------------------ loading and field handling
def source(path, start=0, end=None, order=None):
    """Opens a video file (any format BestSource reads): pulldown flags applied, damaged frames replaced by their neighbour,
    frame numbers on the file's clock, missing colour tags filled in. start / end: frames, end not included.
    order "tff" / "bff": field order, when the file says it wrongly."""
    path = _os.path.abspath(_os.path.expanduser(str(path)))
    if not _os.path.isfile(path):
        raise EvaError(f"eva.source: no such file: {path}")
    c = engine._skip_bad(engine.shared_source(path), engine.bad_frames(path))
    c = engine.fix_fps(c, {})
    p = _props(c)
    fb = {"tff": 2, "bff": 1, None: p.get("_FieldBased", 0)}[_pick("source", "order", order, ("tff", "bff", None))]
    if fb:
        holds = engine.timeline_holds(path, c.num_frames, float(c.fps))
        c = engine._hold(c, holds) if holds else c
    n = c.num_frames
    end = n if end is None else int(end)
    if not 0 <= int(start) < min(end, n):
        raise EvaError(f"eva.source: frames {start} to {end} are not in the file ({n} frames)")
    c = c[int(start):min(end, n)]
    tags = {"_FieldBased": fb}
    if c.format.color_family != vs.RGB and p.get("_Matrix", 2) == 2:
        m = 1 if c.height >= 720 else 5 if abs(float(c.fps) - 25) < 0.5 else 6
        tags.update(_Matrix=m, _Primaries=m, _Transfer=1 if m == 1 else 6)
    c = core.std.SetFrameProps(c, **tags)
    return core.akarin.PropExpr(c, lambda: {"_SrcN": f"N {int(start)} +"})


def _fields(clip, what, order):
    """8-bit 4:2:0 with its field order set: what the field matchers work on"""
    _check(clip, what)
    fb = _props(clip).get("_FieldBased", 0)
    o = _pick(what, "order", order, ("tff", "bff", None)) or ("bff" if fb == 1 else "tff")
    c = core.std.SetFieldBased(clip, 2 if o == "tff" else 1)
    if c.format.id != vs.YUV420P8:
        kw = dict(range_in=1, range=0) if _full_range(clip) else {}
        c = core.resize.Bicubic(c, format=vs.YUV420P8, dither_type="error_diffusion", **kw)
        c = core.std.SetFrameProps(c, _Range=vs.RANGE_LIMITED)
    if "_SrcN" not in _props(c):
        c = core.akarin.PropExpr(c, lambda: {"_SrcN": "N"})
    return c, o


def _workdir(key):
    d = _os.path.join(_paths.TEMP, "scripts", _hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:16])
    _os.makedirs(d, exist_ok=True)
    return d


def _quiet(fn, *a, **kw):
    """an analysis reports its progress on stdout, which is the video itself under vspipe"""
    import contextlib
    with contextlib.redirect_stdout(_sys.stderr):
        return fn(*a, **kw)


def _closed(work):
    """the field matcher writes its decisions when its filter is freed: free it now, the next filter reads them"""
    import gc
    import time
    for _ in range(50):
        gc.collect()
        if all(_os.path.isfile(f) and _os.path.getsize(f) for f in (_os.path.join(work, n) for n in ("tfm.txt", "tdec.txt"))):
            return
        time.sleep(0.1)
    raise EvaError("the VFR analysis was not written (is the disk full?): " + work)


def _clip_key(clip):
    """tells one clip from another without decoding all of it: its size, rate and 24 of its frames"""
    import zlib
    n = clip.num_frames
    crc = 0
    for k in sorted({int(i * (n - 1) / 23) for i in range(24)}):
        f = clip.get_frame(k)
        crc = zlib.crc32(bytes(memoryview(f[0]).cast("B")) if f.get_stride(0) == clip.width else b"".join(bytes(r) for r in _rows(f)), crc)
    return f"{clip.width}x{clip.height} {clip.fps} {n} {crc:08x}"


def _rows(f):
    import numpy as np
    a = np.asarray(f[0])
    return (a[y].tobytes() for y in range(a.shape[0]))


def ivtc(clip, mode="cfr", order=None, timecodes=None, **settings):
    """Inverse telecine of NTSC film (29.97 fps with 3:2 pulldown), leftover combing repaired.
    mode "cfr": constant 23.976 fps. "vfr": film at 23.976 and video parts at 29.97; the whole clip is analysed once (kept for
    the next time), and timecodes="file.txt" writes the frame times for the muxer. Other settings: eva.engine.DEFAULTS
    (cthresh, mi, comb, ivtc_repair ...)."""
    _pick("ivtc", "mode", mode, ("cfr", "vfr"))
    unknown = [k for k in settings if k not in engine.DEFAULTS and not k.startswith(("comb_", "ivtc_"))]
    if unknown:
        raise EvaError(f"eva.ivtc: unknown setting {', '.join(unknown)}")
    if engine.film_rate(clip):
        raise EvaError(f"eva.ivtc: this clip runs at {float(clip.fps):.3f} fps, there is no pulldown to take out")
    c, o = _fields(clip, "ivtc", order)
    backend()
    j = dict(settings, order=o, mode=mode, fps_num=30000, fps_den=1001, ai_model="off", backend=_BACKEND)
    if mode == "cfr":
        return engine.ivtc_cfr(c, j)
    j["work"] = _workdir("ivtc " + _clip_key(c) + _json.dumps(settings, sort_keys=True, default=str) + o)
    done = _os.path.join(j["work"], "done")
    if not _os.path.isfile(done):
        print(f"eva.ivtc: first use of this clip, looking at all {c.num_frames} frames (kept for the next time)", file=_sys.stderr, flush=True)
        _quiet(engine._vfr_pass1, j, c)
        _closed(j["work"])
        open(done, "w").close()
    out = engine.ivtc_vfr(c, j)
    if timecodes:
        import shutil
        out.get_frame(0)
        shutil.copyfile(_os.path.join(j["work"], "timecodes.txt"), str(timecodes))
    return out


def pal(clip, mode="auto", order=None):
    """25 fps material. mode "auto" looks at the clip and picks: "progressive" (nothing to do), "fieldmatch" (film whose fields
    are shifted), "deint50" (video, every field a frame) or "deint25"."""
    _pick("pal", "mode", mode, ("auto", "progressive", "fieldmatch", "deint50", "deint25"))
    c, o = _fields(clip, "pal", order)
    backend()
    j = dict(order=o, pal_mode=mode, fps_num=25, fps_den=1, ai_model="off", backend=_BACKEND)
    if mode == "auto":
        det = _quiet(engine.pal_detect, j, clip=c)
        j.update(pal_mode_resolved=det["mode"], order=order or det["order"])
        print(f"eva.pal: {det['mode']}, {j['order']}", file=_sys.stderr, flush=True)
    return engine.pal_process(c, j)


def deinterlace(clip, double_rate=True, order=None):
    """Interlaced video (tape, sport, concerts) -> whole frames (QTGMC): every field a frame, or double_rate=False for the
    clip's own frame rate."""
    c, o = _fields(clip, "deinterlace", order)
    out = engine.ntsc_bob(c, dict(order=o))
    return out if double_rate else out[::2]


# ------------------------------------------------------------------ repairs
def deblock(clip, strength=1.0, model="detail"):
    """MPEG blocks, mosquito noise and blocky colour (BlockNet). strength 0-1. model "detail" (keeps grain) or "smooth" (less grain)."""
    s = _num("deblock", "strength", strength, 0, 1)
    _pick("deblock", "model", model, ("detail", "smooth"))
    m = _model("blocknet", "deblock", model)
    return _through(clip, "deblock", lambda c: m.blocknet(c, s, model), chroma="420", grey=True) if s else _check(clip, "deblock")


def dots(clip, strength=1.0, model="precise"):
    """NTSC dot crawl and rainbows. strength 0-1. model "precise" (one frame) or "temporal" (five frames, slower)."""
    s = _num("dots", "strength", strength, 0, 1)
    _pick("dots", "model", model, ("precise", "temporal"))
    m = _model("dvdnet", "dots", model)
    return _through(clip, "dots", lambda c: m.dvdnet(c, s, model)) if s else _check(clip, "dots")


def halos(clip, strength=1.0, model="detail"):
    """Halos, ringing, short echoes and third lines beside outlines. strength 0-1. Luma only.
    model "detail" (keeps grain) or "smooth" (also smooths compression, less grain)."""
    s = _num("halos", "strength", strength, 0, 1)
    _pick("halos", "model", model, ("detail", "smooth"))
    m = _model("repairnet", "halos", model)
    return _through(clip, "halos", lambda c: m.repairnet(c, halo=s, bleed=0.0, model=model), planes="y") if s else _check(clip, "halos", False)


def colour_bleed(clip, strength=1.0):
    """Colour smeared over the outlines. strength 0-1. Colour only."""
    s = _num("colour_bleed", "strength", strength, 0, 1)
    m = _model("chromanet", "colour_bleed")
    return _through(clip, "colour_bleed", lambda c: m.chromanet(c, s), planes="uv") if s else _check(clip, "colour_bleed")


def repair(clip, halos=1.0, bleed=1.0, model="detail"):
    """Halos and colour bleed in one pass (faster than the two functions). 0-1 each.
    model "detail" (keeps grain; the colour of a 4:2:0 clip is freed of compression first) or "smooth" (also smooths compression, less grain)."""
    h, b = _num("repair", "halos", halos, 0, 1), _num("repair", "bleed", bleed, 0, 1)
    _pick("repair", "model", model, ("detail", "smooth"))
    m = _model("repairnet", "repair", model)
    _check(clip, "repair")
    if model == "detail" and b and (clip.format.subsampling_w, clip.format.subsampling_h) == (1, 1):
        q = _model("blocknet", "repair")
        clip = _through(clip, "repair", lambda c: q.blocknet(c, b, colour_only=True), chroma="420", planes="uv")
    return _through(clip, "repair", lambda c: m.repairnet(c, halo=h, bleed=b, model=model)) if h or b else clip


def colour_shift(clip, x=0.0, y=0.0):
    """Moves the colour against the picture, in luma pixels: + = right / down."""
    x, y = _num("colour_shift", "x", x, -32, 32), _num("colour_shift", "y", y, -32, 32)

    def move(c):
        p = [core.std.ShufflePlanes(c, i, vs.GRAY) for i in range(3)]
        p[1:] = [core.resize.Spline36(q, src_left=-x, src_top=-y) for q in p[1:]]
        return core.std.CopyFrameProps(core.std.ShufflePlanes(p, [0, 0, 0], vs.YUV), c)
    return _through(clip, "colour_shift", move, planes="uv") if x or y else _check(clip, "colour_shift")


def anti_alias(clip, strength=1.0, lines="all"):
    """Stair-steps on outlines (AANet). lines "sloped" touches only thin sloped lines. Luma only."""
    s = _num("anti_alias", "strength", strength, 0, 1)
    _pick("anti_alias", "lines", lines, ("all", "sloped"))
    m = _model("aanet", "anti_alias")
    fn = (lambda c: m.aanet(c, s)) if lines == "all" else _ld.sloped_lines
    return _through(clip, "anti_alias", fn, planes="y") if s else _check(clip, "anti_alias", False)


def stabilize(clip, method="ustab", level="normal"):
    """Shimmer, line wobble and flicker. method: ustab (every kind of shot), ttemp, gtfix, tfix_ai, mc, chain.
    level: light, normal, strong."""
    _pick("stabilize", "method", method, ("ustab", "ttemp", "gtfix", "tfix_ai", "mc", "chain"))
    _pick("stabilize", "level", level, ("light", "normal", "strong"))
    backend()
    try:
        return _through(clip, "stabilize", lambda c: engine.stabilize(c, dict(stab=method, stab_level=level, backend=_BACKEND)), grey=True)
    except ImportError as e:
        raise EvaError(f"eva.stabilize: method {method} needs a package that is not installed ({e})") from None


def sharpen(clip, luma=0.3, colour=0.0, lines=0.0):
    """Sharpening that cannot make halos (kept inside each pixel's own surroundings). lines: darkens thin outlines."""
    v = {k: _num("sharpen", k, x, 0, 3) for k, x in (("luma", luma), ("colour", colour), ("lines", lines))}
    j = {"sharp": {"luma": v["luma"], "chroma": v["colour"], "lines": v["lines"]}}
    return _through(clip, "sharpen", lambda c: engine.sharpen(engine.line_darken(c, j), j),
                    planes="yuv" if v["colour"] else "y")


def grain(clip, strength=1.0, model="soft", seed=0):
    """Film grain (GrainSynth by bendel), as the last step, at the final size. strength 0-3, 1 = as strong as the film it was measured
    from. model "soft" or "harsh". seed: another random pattern; the same seed always gives the same grain."""
    s = _num("grain", "strength", strength, 0, 3)
    _pick("grain", "model", model, ("soft", "harsh"))
    m = _model("grainsynth", "grain", model)
    return _through(clip, "grain", lambda c: m.grain(c, s, model, int(seed)), grey=True) if s else _check(clip, "grain", False)


def resize(clip, width, height, kernel="spline36"):
    """New size; the colour space follows (BT.709 from 720 lines up). kernel: see eva.engine.KERNELS, or "nnedi3"."""
    _check(clip, "resize")
    w, h = int(width), int(height)
    if w < 16 or h < 16:
        raise EvaError(f"eva.resize: {width}x{height} is too small")
    m, hd = _props(clip).get("_Matrix", 2), h >= 720
    sd = 1 if m == 1 else 5 if m == 5 else 1 if m == 2 and clip.height >= 720 else 6
    out = 1 if hd else sd
    kw = dict(format=clip.format.id, matrix_in=sd, matrix=out, primaries_in=sd, primaries=out,
              transfer_in=1 if sd == 1 else 6, transfer=1 if out == 1 else 6)
    if clip.format.bits_per_sample == 8:
        kw["dither_type"] = "error_diffusion"
    if kernel == "nnedi3" and (w > clip.width * 1.05 or h > clip.height * 1.05):
        return core.resize.Spline36(engine.nnedi3_double(clip), w, h, src_left=-0.5, src_top=-0.5, **kw)
    return engine._resize(clip, w, h, "spline36" if kernel == "nnedi3" else kernel, **kw)


def crop(clip, left=0, right=0, top=0, bottom=0):
    return core.std.Crop(clip, left, right, top, bottom)


def grade(clip, **settings):
    """Colour correction with the app's values: black, white, gamma, contrast, sat, temp, tint, hue, vibrance, lift, gamma_w,
    gain_w, curves, luts ... (eva.engine.GRADE lists them with their neutral values)."""
    bad = [k for k in settings if k not in engine.GRADE]
    if bad:
        raise EvaError(f"eva.grade: unknown setting {', '.join(bad)}; possible: {', '.join(engine.GRADE)}")
    pal_ = _props(_check(clip, "grade")).get("_Matrix") == 5
    j = {"grade": settings, "fps_num": 25 if pal_ else 30000, "fps_den": 1 if pal_ else 1001, "backend": backend()}
    return _through(clip, "grade", lambda c: engine.grade(c, j))


# ------------------------------------------------------------------ laserdisc and tape
def field_align(clip):
    """Captures: takes out the sideways timing error between the two fields. Before ivtc."""
    return _ld.field_align(_fields(clip, "field_align", None)[0])


def dropouts(clip):
    """Laserdisc / tape dropouts on one line of one field. Before ivtc."""
    return _ld.dropout_fix(_fields(clip, "dropouts", None)[0])


def steady_colour(clip):
    """Colour flicker and blotches averaged along the motion."""
    return _through(clip, "steady_colour", _ld.chroma_steady, planes="uv")


def credit_text(clip):
    """Text moving over black (credits) averaged along its motion."""
    return _through(clip, "credit_text", lambda c: _ld.creditroll(c), grey=True)


# ------------------------------------------------------------------ whole jobs: what scripts saved by the app use
def jetpack():
    """the vs-jetpack modules that are installed, by name: globals().update(eva.jetpack())"""
    out = {}
    for m in ("vstools", "vsdenoise", "vsaa", "vsdehalo", "vsdeinterlace", "vsscale", "vsmasktools", "vsrgtools", "vsdeband",
              "vskernels", "vsexprtools"):
        try:
            out[m] = _il.import_module(m)
        except Exception:                                # noqa: BLE001  (not installed)
            pass
    return out


def job(episode, settings=None):
    """The complete settings of one episode for eva.engine: `settings` holds only what differs from the defaults, `episode` the
    file and its frames. What the file says itself (frame rate, size) is read from it, and the analysis VFR needs is made
    when it is not there yet."""
    sparse = dict(settings or {}, **episode)
    src = sparse["source"] = _os.path.abspath(_os.path.expanduser(str(sparse.get("source") or "")))
    if not _os.path.isfile(src):
        raise EvaError(f"the video is not there: {src}  (change 'source' in the EPISODE block)")
    need = ("fps_num", "fps_den", "src_w", "src_h", "end")
    if any(sparse.get(k) is None for k in need):
        c = engine.shared_source(src, sparse.get("src_w"), sparse.get("src_h"))
        n = engine.fix_fps(c, {}) if sparse.get("fps_num") is None else c
        for k, v in zip(need, (n.fps.numerator, n.fps.denominator, c.width, c.height, c.num_frames)):
            if sparse.get(k) is None:
                sparse[k] = v
    sparse.setdefault("start", 0)
    j = {**engine.JOB_BASE, **engine.DEFAULTS, **sparse}
    if j.get("dar"):
        j.setdefault("dar_display", j["dar"])
    name = str(j.get("backend") or "tensorrt")
    backend(name if name in ("tensorrt", "directml", "pytorch") else "auto", j.get("dml_device") or None)
    vfr = j.get("mode") == "vfr" and not j.get("progressive") and not engine.is_pal(j)
    if j.get("work") and (not vfr or all(_os.path.isfile(_os.path.join(str(j["work"]), n)) for n in ("tfm.txt", "tdec.txt"))):
        return j                                         # inside the app: its own work folder with the analysis it made
    sig = _mod("pass1sig")
    j["work"] = _workdir("job " + sig.signature(j)).replace("\\", "/")
    if vfr and not sig.matches(j):
        print("eva: this episode's frame rates are analysed once (kept for the next time)", file=_sys.stderr, flush=True)
        _quiet(engine.vfr_pass1, j)
        _closed(j["work"])
        with open(_os.path.join(j["work"], "pass1.sig"), "w", encoding="utf-8") as fh:
            fh.write(sig.signature(j))
    return j


def run(episode, settings=None):
    """The app's whole chain on one episode: eva.run({"source": "episode.mkv"}, {"deblock": "normal", "ghost": "auto"})"""
    return engine.build(job(episode, settings))


del _ft
