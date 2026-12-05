"""The one TensorRT engine builder of EVA toolkit (every model path builds through build()).

What it does, the way chaiNNer-C's builder does (read from its source, written here from scratch):
  * a strongly typed network, TensorRT's own plugins registered first (its ONNX parser takes a DFT through them);
  * the build options of its Build Engine node: workspace (0 = TensorRT's default, as much as the GPU has), optimisation
    level, TF32, sparse weights, tiling optimisation, and for a size range the RUNTIME_ACTIVATION_RESIZE preview feature
    (a small picture then takes the memory of its own size, not of the largest);
  * a timing cache per model, GPU and TensorRT version (engines\\timing\\): the second build of a model, a retry, another
    picture size or another precision reuses what TensorRT already measured; written atomically, a cache from another GPU
    or TensorRT version is replaced;
  * the TensorRT messages logged during the build are kept, so a failure says why (a layer that wanted more scratch memory
    than the workspace, for example) instead of "engine build failed";
  * Stop (the progress monitor) raises BuildCancelled: never a failed build, never a retry with another precision.
A parse failure is BuildFailed.structural: the file is the problem, not the precision, so nobody retries it.
"""
import hashlib
import os
import re
import sys
import tempfile
import time

import nnbackend

TIMING_DIR = os.path.join(nnbackend.ENGINE_DIR, "timing")
TILING = ("none", "fast", "moderate", "full")
_MEMORY = re.compile(r"insufficient memory on requested size of (\d+)")


class BuildFailed(RuntimeError):
    """a TensorRT build that did not produce an engine. structural: the ONNX file itself cannot be built (a precision change
    will not help)."""

    def __init__(self, msg, structural=False):
        super().__init__(msg)
        self.structural = structural


def _gpu():
    import torch
    return torch.cuda.get_device_name(0).replace(" ", "_")


def timing_cache_path(key):
    import tensorrt as trt
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{key}_{_gpu()}_trt{trt.__version__}")
    return os.path.join(TIMING_DIR, safe[:150] + ".cache")


def _write_atomic(path, data):
    """through a temporary file and a rename: a build that ends midway, or two builds of one model, leave the old cache or
    the new one, never a cut-off file; a cache equal to the file is not written again"""
    try:
        if os.path.getsize(path) == len(data):
            with open(path, "rb") as f:
                if f.read() == data:
                    return False
    except OSError:
        pass
    folder, name = os.path.split(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return True


def _failure(messages, workspace_mb):
    """why a build failed, from the TensorRT messages logged while it ran"""
    msg = "TensorRT could not build the engine."
    errors = [t for lvl, t in messages if lvl <= 2]                    # ERROR and worse
    if errors:
        msg += " TensorRT: " + " ".join(e.strip().splitlines()[0][:220] for e in errors[-3:])
    skipped = [int(n) for _, t in messages for n in _MEMORY.findall(t)]
    if skipped:
        need = max(skipped) / 1024 ** 3
        if workspace_mb:
            msg += (f" Some layers needed {need:.2f} GB of scratch memory, more than the workspace of {workspace_mb / 1024:g} GB: "
                    f"raise it, set it to 0 (TensorRT's default: up to all of the GPU's memory) or lower the largest picture size.")
        else:
            msg += (f" Some layers needed {need:.2f} GB of scratch memory, more than the GPU had free: close other programs "
                    f"that use it or lower the largest picture size.")
    return msg


def build(onnx_path, *, label, profile=None, input_name=None, workspace_mb=0, opt_level=3, tf32=True, sparse=False,
          tiling="none", cache_key=None, onnx_bytes=None, fixed_shape=None):
    """Build an engine from an ONNX file (or bytes) and return its bytes.
    profile: (min, opt, max) input shapes for a size range, else the engine takes fixed_shape (or the ONNX's own shape).
    cache_key: names the timing cache (model + what it is built from); None = no timing cache."""
    import tensorrt as trt
    log = nnbackend.trt_logger(trt)
    try:
        trt.init_libnvinfer_plugins(log, "")
    except Exception:                                                  # noqa: BLE001 - older / odd installs: the build goes on
        pass
    builder = trt.Builder(log)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, log)
    ok = parser.parse(onnx_bytes) if onnx_bytes is not None else parser.parse_from_file(onnx_path)
    if not ok:
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        if "Plugin not found" in errs and "Dual" in errs:
            raise BuildFailed("This .onnx is a DUAL model that dual-convert wrote: its attention / routing layers are custom "
                              "TensorRT plugins, so only dual-convert can build an engine from it. Add the original DUAL "
                              ".safetensors checkpoint instead (EVA builds the engine with your dual-convert), or a ready "
                              ".engine from dual-convert with its .json next to it.", structural=True)
        raise BuildFailed("TensorRT cannot read this ONNX file: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)),
                          structural=True)
    cfg = builder.create_builder_config()
    if workspace_mb and int(workspace_mb) > 0:
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) << 20)
    cfg.builder_optimization_level = int(opt_level)
    if not tf32:
        cfg.clear_flag(trt.BuilderFlag.TF32)
    if sparse:
        cfg.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
    if tiling in TILING and tiling != "none" and hasattr(cfg, "tiling_optimization_level"):
        cfg.tiling_optimization_level = getattr(trt.TilingOptimizationLevel, tiling.upper())
    nm = input_name or net.get_input(0).name
    prof = builder.create_optimization_profile()
    if profile:
        prof.set_shape(nm, *profile)
        if tuple(profile[0]) != tuple(profile[2]):
            try:                                                       # a size range: smaller pictures take the memory of their own size
                cfg.set_preview_feature(trt.PreviewFeature.RUNTIME_ACTIVATION_RESIZE_10_10, True)
            except Exception:                                          # noqa: BLE001 - this TensorRT has no such feature
                pass
        cfg.add_optimization_profile(prof)
    elif fixed_shape:
        prof.set_shape(nm, fixed_shape, fixed_shape, fixed_shape)
        cfg.add_optimization_profile(prof)
    mon = nnbackend.progress_monitor(trt, label)
    if mon is not None:
        cfg.progress_monitor = mon
    tpath = timing_cache_path(cache_key) if cache_key else None
    if tpath:
        try:
            with open(tpath, "rb") as f:
                cache = cfg.create_timing_cache(f.read())
            if not cfg.set_timing_cache(cache, ignore_mismatch=False):
                print(f"{label}: the timing cache was made for another GPU or TensorRT - replaced", file=sys.stderr, flush=True)
        except FileNotFoundError:
            pass
        except Exception as e:                                         # noqa: BLE001
            print(f"{label}: the timing cache could not be read ({str(e)[:80]}) - starting a new one", file=sys.stderr, flush=True)
        if cfg.get_timing_cache() is None:                             # TensorRT saves only a cache that was set
            cfg.set_timing_cache(cfg.create_timing_cache(b""), ignore_mismatch=False)
    t0 = time.time()
    with nnbackend.capture_trt() as msgs:
        blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        if mon is not None and getattr(mon, "cancelled", False):
            raise nnbackend.BuildCancelled("engine build stopped")
        raise BuildFailed(_failure(msgs, workspace_mb))
    if tpath:
        try:
            tc = cfg.get_timing_cache()
            if tc is not None:
                _write_atomic(tpath, bytes(tc.serialize()))
        except Exception:                                              # noqa: BLE001 - a cache that cannot be written costs only time
            pass
    build.last_seconds = time.time() - t0
    return bytes(blob)


build.last_seconds = 0.0


def model_key(path):
    """a short stable name of a model file for its timing cache (content, not the name: a renamed copy shares it)"""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]
