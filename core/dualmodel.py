"""DUAL image models (Kim2091's DUAL, trained with traiNNer) inside EVA toolkit.

A DUAL checkpoint (.safetensors) is not an ordinary network: its attention and routed convolutions are custom GPU kernels,
so spandrel / ONNX cannot run it. The DUAL converter (dual-convert) turns one into a TensorRT engine with the kernels built
in; that engine is a plain FP32 [1,3,H,W] -> [1,3,H*s,W*s] engine that loads in the same TensorRT version.

What EVA does:
  * recognises a DUAL .safetensors (from its weight names - only the file's header is read) and a ready-built engine of
    dual-convert (.engine with its .json next to it) and lists them in the model library;
  * for a checkpoint, builds the engine for the picture size the first time it is needed, by running the user's own
    dual-convert (found next to the model: <model folder>\\converter, its parent's, EVA_DUAL_CONVERT, or <EVA>\\dual-convert),
    and keeps it in engines\\ (name: dual_<model>_<sha10>_<standard|routing-na>_<W>x<H>_trt<version>_<GPU>.engine);
  * runs the engine like any other model (CUDA graph replay: the engine is thousands of small kernels).
Setting "dual_routing" (engine dialog): standard, or routing-na for models trained with routing_na: true (the checkpoint does
not say which). EVA_DUAL_NOVERIFY=1 builds without dual-convert's own check against PyTorch.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

import nnbackend

_FLAG = {}
_SPEC = {}
_BUILD_LOCK = threading.Lock()
PRESETS = {(128, (4, 3, 3, 6), True): "light", (128, (4, 3, 3, 6), False): "xs", (160, (6,) * 6, False): "s",
           (192, (6,) * 6, False): "m", (224, (6,) * 10, False): "l", (256, (6,) * 12, False): "xl"}


def _sidecar(path):
    try:
        with open(path + ".json", encoding="utf-8") as f:
            j = json.load(f)
        return j if str(j.get("tool", "")).startswith("dual-convert") else None
    except (OSError, ValueError):
        return None


def _keys(path):
    """weight names and shapes of a .safetensors, read from its header"""
    from safetensors import safe_open
    with safe_open(path, framework="np") as f:
        return {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}


def is_dual(path):
    """a DUAL checkpoint (.safetensors) or an engine dual-convert built"""
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".safetensors", ".engine"):
        return False
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return False
    if key not in _FLAG:
        try:
            if ext == ".engine":
                _FLAG[key] = _sidecar(path) is not None
            else:
                k = _keys(path)
                _FLAG[key] = ("stem.weight" in k or "stem.direct.expand.weight" in k) and any(n.startswith("groups.0.layers.") for n in k) \
                    and any(n.startswith("tail.") for n in k)
        except Exception:                                # noqa: BLE001
            _FLAG[key] = False
    return _FLAG[key]


def spec(path):
    """{"preset", "scale", "fixed": (W, H) or None, "engine": bool} of a DUAL model"""
    if path in _SPEC:
        return _SPEC[path]
    if path.lower().endswith(".engine"):
        j = _sidecar(path) or {}
        size = str((j.get("input") or {}).get("size") or "")
        fixed = tuple(int(x) for x in size.split("x")) if "x" in size else None
        out = {"preset": j.get("preset"), "scale": j.get("scale"), "fixed": fixed, "engine": True, "routing": j.get("routing")}
    else:
        k = _keys(path)
        folded = "stem.weight" in k
        if folded:
            embed, cin = k["stem.weight"][:2]
        else:
            cin, embed = k["stem.direct.expand.weight"][1], k["stem.direct.reduce.weight"][0]

        def seq(prefix):
            ids = {int(n[len(prefix) + 1:].split(".", 1)[0]) for n in k if n.startswith(prefix + ".") and n[len(prefix) + 1:].split(".", 1)[0].isdigit()}
            return max(ids) + 1 if ids else 0
        unshuffle = cin == 12
        stages = (seq("tail") + 1) // 2 - 2 - int(unshuffle)
        depths = tuple(seq(f"groups.{g}.layers") for g in range(seq("groups")))
        out = {"preset": PRESETS.get((embed, depths, unshuffle)), "scale": 2 ** stages if stages in (0, 1, 2) else None,
               "fixed": None, "engine": False, "routing": None}
    _SPEC[path] = out
    return out


# ---------------------------------------------------------------- the converter
def converter(model_path):
    """(python.exe, converter folder) of the user's dual-convert, or None"""
    import paths
    here = os.path.dirname(os.path.abspath(model_path))
    cands = [os.environ.get("EVA_DUAL_CONVERT"), os.path.join(here, "converter"), os.path.join(os.path.dirname(here), "converter"),
             os.path.join(here, "DUAL-main", "converter"), os.path.join(str(paths.ROOT), "dual-convert"),
             os.path.join(str(paths.ROOT), "dual-convert", "converter")]
    for c in cands:
        if not c or not os.path.isfile(os.path.join(c, "dual_convert", "__main__.py")):
            continue
        for v in (os.path.join(c, "venv"), os.path.join(os.path.dirname(c), "venv")):
            py = os.path.join(v, "Scripts", "python.exe")
            if os.path.isfile(py):
                return py, c
    own = os.path.join(str(paths.ROOT), "dual-convert", "converter")       # the copy that comes with EVA: runs on EVA's own Python
    if os.path.isfile(os.path.join(own, "dual_convert", "__main__.py")):
        return sys.executable, own
    return None


NO_CONVERTER = ("this DUAL model needs its TensorRT engine, which EVA builds with dual-convert, but the dual-convert folder that comes with EVA is missing. Put it back (dual-convert/converter next to the app), or build the engine yourself and add the .engine file as the model.")


def _tail(text, n=6):
    return "\n".join([l for l in (text or "").splitlines() if l.strip()][-n:])


def build(ckpt, w, h, routing, dest, note=None):
    """dual-convert on the checkpoint for a W x H input -> the engine file at dest"""
    c = converter(ckpt)
    if not c:
        raise RuntimeError("DUAL: " + NO_CONVERTER)
    py, folder = c
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="dualbuild_", dir=os.path.dirname(dest))
    try:
        cmd = [py, "-m", "dual_convert", ckpt, "--engine", "--size", f"{w}x{h}", "--out", tmp, "--overwrite"]
        if routing:
            cmd.append("--routing-na")
        if os.environ.get("EVA_DUAL_NOVERIFY"):
            cmd.append("--no-verify")
        if note:
            note(f"DUAL: building the engine for {w}x{h} with dual-convert (the GPU kernels are compiled for this card, a few "
                 f"minutes; the check against PyTorch follows)...")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        env["PYTHONIOENCODING"] = "utf-8"
        import time
        pr = subprocess.Popen(cmd, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        out = []
        threading.Thread(target=lambda: out.extend(pr.stdout), daemon=True).start()          # keeps the pipe empty
        t0, last = time.time(), 0.0
        while pr.poll() is None:                                       # progress to the window; Stop kills the converter and its children
            time.sleep(0.3)
            hook = nnbackend.BUILD_HOOK[0]
            if hook and time.time() - last > 1.0:
                last = time.time()
                keep = hook({"event": "engine_build", "model": os.path.basename(ckpt), "build": 0, "frac": 0.0, "phase": "DUAL kernels + engine",
                             "elapsed": round(time.time() - t0, 1)})
                if not keep:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pr.pid)], capture_output=True,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    pr.wait()
                    raise nnbackend.BuildCancelled("engine build stopped")
        r = type("R", (), {"returncode": pr.returncode, "stdout": "".join(out), "stderr": ""})
        eng = [f for f in glob.glob(os.path.join(tmp, "*.engine"))]
        if r.returncode != 0 or not eng:
            failed = glob.glob(os.path.join(tmp, "*.engine.failed"))
            why = _tail((r.stdout or "") + "\n" + (r.stderr or ""))
            if failed:
                why += ("\n(the engine failed dual-convert's own check against PyTorch; EVA_DUAL_NOVERIFY=1 skips that check)")
            raise RuntimeError(f"DUAL: dual-convert could not build the engine for {w}x{h}:\n{why}")
        shutil.move(eng[0], dest)
        side = eng[0] + ".json"
        if os.path.isfile(side):
            shutil.move(side, dest + ".json")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dest


# ---------------------------------------------------------------- the runner
def _sha(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


def built(path, sha, routing=None):
    """the engines in engines\\ made from this DUAL checkpoint: [(file, w, h, TensorRT version, GPU)]"""
    import re
    out = []
    try:
        names = os.listdir(nnbackend.ENGINE_DIR)
    except OSError:
        names = []
    for n in names:
        m = re.match(r"dual_.+_" + re.escape(sha) + r"_(standard|routing-na)_(\d+)x(\d+)_trt([\d.]+)_(.+)\.engine$", n)
        if m and routing in (None, m.group(1)):
            out.append((n, int(m.group(2)), int(m.group(3)), m.group(4), m.group(5)))
    return out


class DualRunner:
    """callable like the other runners: [1,3,H,W] torch cuda float in 0..1 -> [1,3,h,w] float; one engine per input size"""
    MAX = 3

    def __init__(self, path, eng=None):
        self.path = path
        self.eng = eng or {}
        self.routing = str(self.eng.get("dual_routing") or "standard") == "routing-na"
        self.spec = spec(path)
        self.sha = None if self.spec["engine"] else _sha(path)
        self.ctx = {}

    def _file(self, h, w):
        import tensorrt as trt
        import torch
        if self.spec["engine"]:
            return self.path
        gpu = torch.cuda.get_device_name(0).replace(" ", "_")
        form = "routing-na" if self.routing else "standard"
        stem = os.path.splitext(os.path.basename(self.path))[0][:40]
        return os.path.join(nnbackend.ENGINE_DIR, f"dual_{stem}_{self.sha}_{form}_{w}x{h}_trt{trt.__version__}_{gpu}.engine")

    def _entry(self, h, w):
        import tensorrt as trt
        import torch
        key = (h, w)
        if key in self.ctx:
            self.ctx[key] = self.ctx.pop(key)
            return self.ctx[key]
        if self.spec["engine"] and self.spec["fixed"] and tuple(self.spec["fixed"]) != (w, h):
            raise RuntimeError(f"DUAL engine {os.path.basename(self.path)} takes {self.spec['fixed'][0]}x{self.spec['fixed'][1]} only (got {w}x{h})")
        while len(self.ctx) >= self.MAX:
            self.ctx.pop(next(iter(self.ctx)))
            torch.cuda.empty_cache()
        ep = self._file(h, w)
        if not (os.path.isfile(ep) and os.path.getsize(ep) > 512):
            with _BUILD_LOCK:
                if not (os.path.isfile(ep) and os.path.getsize(ep) > 512):
                    print(f"DUAL: building the engine of {os.path.basename(self.path)} for {w}x{h} ...", file=sys.stderr, flush=True)
                    build(self.path, w, h, self.routing, ep, lambda m: print(m, file=sys.stderr, flush=True))
        rt = nnbackend.runtime()
        with open(ep, "rb") as f:
            engine = rt.deserialize_cuda_engine(f.read())
        if engine is None:
            raise RuntimeError(f"DUAL: {os.path.basename(ep)} could not be loaded (an engine only loads in the TensorRT version and on the GPU model that built it; EVA has {trt.__version__})")
        ctx = engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        iname = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        oname = next(n for n in names if n != iname)
        if -1 in tuple(engine.get_tensor_shape(iname)):
            ctx.set_input_shape(iname, (1, 3, h, w))
        xin = torch.zeros((1, 3, h, w), dtype=torch.float32, device="cuda")
        xout = torch.empty(tuple(ctx.get_tensor_shape(oname)), dtype=torch.float32, device="cuda")
        ctx.set_tensor_address(iname, xin.data_ptr())
        ctx.set_tensor_address(oname, xout.data_ptr())
        stream = torch.cuda.current_stream()
        if not ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("DUAL: TensorRT failed to run the engine")
        stream.synchronize()
        graph = None
        try:                                              # one launch per frame instead of thousands (the engine is many small kernels)
            side = torch.cuda.Stream()
            side.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
        except Exception as e:                           # noqa: BLE001
            print(f"DUAL: CUDA graph not used ({e})", file=sys.stderr, flush=True)
            graph = None
        self.ctx[key] = (engine, ctx, xin, xout, graph)
        return self.ctx[key]

    def __call__(self, x):
        import torch
        h, w = int(x.shape[-2]), int(x.shape[-1])
        if h % 4 or w % 4:
            raise RuntimeError(f"DUAL models take sizes that are multiples of 4 (got {w}x{h})")
        with nnbackend.TRT_LOCK:
            engine, ctx, xin, xout, graph = self._entry(h, w)
            xin.copy_(x.float())
            if graph is not None:
                graph.replay()
            else:
                stream = torch.cuda.current_stream()
                ctx.execute_async_v3(stream.cuda_stream)
            torch.cuda.current_stream().synchronize()
            return xout.clone()
