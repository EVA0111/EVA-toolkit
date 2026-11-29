"""TemporalFix AI on TensorRT through the vs-mlrt plugin (PyPI: vapoursynth-mlrt-trt, VapourSynth API 4).

The engine is built here once per strength and frame size (the TensorRT Python package, cached in ./engines; strengths in between
blend the weights of the two neighbouring models, as vs_temporalfix does) and run by the plugin's core.trt.Model on the seven
frames n-3 .. n+3 (RGBH, clamped) - no Python in the frame loop. vs_temporalfix's own tensorrt backend is not used: with
VapourSynth R81 it fails in _get_engine (core.trt.Version() returns str, the library calls .decode() on it).
Before 2026-11-29 this module ran the engine itself from Python on every frame, believing the plugin was API 3: only the GitHub
build of vs-mlrt is; the PyPI one is current (thanks to the person who pointed that out).
"""
import os

import vapoursynth as vs
import paths  # noqa: E402  (core/paths.py: every folder in one place)

core = vs.core
ENGINE_DIR = paths.ENGINES
MODELS = {0: "temporalfix_s0_v1_op18_fp16.onnx", 1: "temporalfix_s1_v1.1_op18_fp16.onnx",
          2: "temporalfix_s2_v1_op18_fp16.onnx", 3: "temporalfix_s3_v1_op18_fp16.onnx"}


def available():
    """True when the vs-mlrt TensorRT plugin loads, matches the TensorRT Python package, and a CUDA GPU runs kernels."""
    try:
        import tensorrt
        import torch
        info = core.trt.Version()
        v = lambda x: int(x.decode() if isinstance(x, bytes) else x)
        if v(info["tensorrt_version"]) // 100 != int(tensorrt.__version__.split(".")[0]) * 100 + int(tensorrt.__version__.split(".")[1]):
            return False                                  # an engine built by one TensorRT cannot be loaded by another
        if not torch.cuda.is_available():
            return False
        (torch.ones(8, device="cuda") * 2).sum().item()
        return True
    except Exception:                                    # noqa: BLE001
        return False


def _onnx_for(strength, log=print):
    """ONNX file for a strength 0-3. Whole numbers are the trained models; in between, the weights of the two
    neighbouring models are blended linearly (as vs_temporalfix does for its own engines)."""
    import math
    import vs_temporalfix
    mdir = os.path.join(os.path.dirname(vs_temporalfix.__file__), "models")
    lo, hi = math.floor(strength), math.ceil(strength)
    if lo == hi:
        return os.path.join(mdir, MODELS[int(lo)])
    out = os.path.join(ENGINE_DIR, f"temporalfix_s{strength:.2f}_blend.onnx")
    if os.path.isfile(out):
        return out
    import numpy as np
    import onnx
    from onnx import numpy_helper
    log(f"TemporalFix AI: blending models {lo} and {hi} for strength {strength:.2f}...")
    a, b = onnx.load(os.path.join(mdir, MODELS[int(lo)])), onnx.load(os.path.join(mdir, MODELS[int(hi)]))
    wb = {t.name: t for t in b.graph.initializer}
    wgt = strength - lo
    for t in a.graph.initializer:
        x = numpy_helper.to_array(t)
        if x.dtype.kind == "f" and t.name in wb:
            y = numpy_helper.to_array(wb[t.name])
            if y.shape == x.shape:
                t.CopyFrom(numpy_helper.from_array((x.astype(np.float32) * (1 - wgt) + y.astype(np.float32) * wgt).astype(x.dtype), t.name))
    os.makedirs(ENGINE_DIR, exist_ok=True)
    onnx.save(a, out + ".part.onnx")
    os.replace(out + ".part.onnx", out)
    return out


def _engine_path(strength, w, h):
    import tensorrt as trt
    import torch
    gpu = torch.cuda.get_device_name(0).replace(" ", "_")
    tag = str(int(strength)) if float(strength).is_integer() else f"{strength:.2f}"
    return os.path.join(ENGINE_DIR, f"temporalfix_s{tag}_w{w}_h{h}_trt{trt.__version__}_{gpu}.engine")


def build_engine(strength, w, h, log=print):
    """Build (or reuse) the TensorRT engine; same settings as vs_temporalfix's own builder."""
    import tensorrt as trt
    import vs_temporalfix
    path = _engine_path(strength, w, h)
    if os.path.isfile(path) and os.path.getsize(path) > 512:
        return path
    os.makedirs(ENGINE_DIR, exist_ok=True)
    onnx = _onnx_for(strength, log)
    log(f"TemporalFix TensorRT: building engine for strength {strength}, {w}x{h} (once, about a minute)...")
    logger = __import__('nnbackend').trt_logger(trt)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx):
        raise RuntimeError("TensorRT could not parse " + onnx)
    config = builder.create_builder_config()
    network.get_input(0).allowed_formats = network.get_output(0).allowed_formats = 1 << int(trt.TensorFormat.LINEAR)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4096 << 20)
    config.builder_optimization_level = 3
    profile = builder.create_optimization_profile()
    shape = (1, 21, h, w)
    profile.set_shape(network.get_input(0).name, shape, shape, shape)
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    return __import__("nnbackend").save_engine(path, blob)


def temporalfix(clip, strength=2, log=print):
    """clip: RGB (any float/int). Returns RGBH with TemporalFix AI applied (strength 0-3, fractions blend two models)."""
    from vs_temporalfix.utils import gen_shifts

    strength = round(max(0.0, min(3.0, float(strength))), 2)
    if strength <= 0:
        return clip
    w, h = clip.width, clip.height
    path = build_engine(strength, w, h, log)

    src = core.std.Expr(core.resize.Point(clip, format=vs.RGBS), "x 0 max 1 min")        # clamped, like vs_temporalfix
    src = core.resize.Point(src, format=vs.RGBH)
    shifts = gen_shifts(src, radius=3)                   # n-3 .. n+3 (the edges repeat)
    # two CUDA streams + CUDA graphs: 195 -> 265 fps at 720x480 (RTX 5070 Ti). Past full HD one stream keeps the VRAM down.
    opts = dict(num_streams=2 if w * h <= 1920 * 1088 else 1, device_id=0, use_cuda_graph=1)
    try:
        out = core.trt.Model(shifts, engine_path=path, **opts)
    except vs.Error as e:
        msg = str(e).lower()
        if "serializ" in msg:
            log("TemporalFix TensorRT: the engine does not load (a TensorRT or driver update?) - building it again...")
            os.remove(path)
            out = core.trt.Model(shifts, engine_path=build_engine(strength, w, h, log), **opts)
        elif "use_cuda_graph" in msg or "num_streams" in msg:          # a plugin without these options
            out = core.trt.Model(shifts, engine_path=path, device_id=0)
        else:
            raise
    return core.std.CopyFrameProps(out, src)             # not the props of the shifted -3 clip
