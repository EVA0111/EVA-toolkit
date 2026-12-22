"""Where the neural models run: PyTorch, TensorRT (NVIDIA) or DirectML (any DirectX 12 GPU: AMD, Intel, NVIDIA).

PyTorch runs on an NVIDIA card (CUDA build) or an AMD card (ROCm build: it answers to the same "cuda" device), else on
the CPU. DirectML: each network is exported to ONNX once per input size (kept in ./engines) and run by ONNX Runtime's
DirectML provider on the GPU chosen in Settings (EVA_DML_DEVICE / set_backend(..., dml_device=)); PyTorch only prepares
the frames then (a CPU build is enough).

Every model module (dvdnet, dotnet, chromanet, halonet, blocknet, clipnet, aanet) builds its PyTorch network
as before and passes it through wrap(). With the backend set to "tensorrt" the network is exported to ONNX
and compiled into a TensorRT engine the first time it sees a frame size; the engine is cached in ./engines
(one file per model, weights, input shape, TensorRT version and GPU), so later runs start at once.

The engine is built from the very network PyTorch runs (half precision, first layer in float32 where the
model does that), as a strongly typed network: TensorRT keeps exactly those precisions, so the output matches
PyTorch to rounding. Inputs and outputs stay on the GPU in PyTorch tensors, nothing is copied extra.

If TensorRT is missing, the build fails or the input is not on the GPU, the model quietly runs on PyTorch
and a note goes to stderr once.
"""
import hashlib
import os
import sys
import threading
import paths  # noqa: E402  (core/paths.py: every folder in one place)

ENGINE_DIR = paths.ENGINES
BACKENDS = ("pytorch", "tensorrt", "directml")
_backend = os.environ.get("DVDRESTORE_BACKEND", "pytorch")
_warned = set()
_build_lock = threading.Lock()
# Every TensorRT call (engine load, context creation, launch) goes through this one lock: two models loading /
# launching engines at the same moment on different VapourSynth threads crashed TensorRT (access violation,
# seen when Play fetched frames in parallel). The GPU still works while the next frame is prepared.
TRT_LOCK = threading.RLock()
# DirectML runs one thing at a time: two threads calling Run (VapourSynth worker threads of an export) crashed it (0xc0000005)
DML_LOCK = threading.RLock()


_RT = None


def warmup():
    """Start CUDA (PyTorch) and one TensorRT runtime on the calling thread, once. If the first CUDA / TensorRT
    use happens on two threads at once (a VapourSynth worker loading an engine while the chain is still
    being built and checks CUDA), TensorRT crashed with an access violation. Call from the main thread
    before frames are requested (server start, set_backend)."""
    global _RT
    if _RT is not None:
        return _RT
    try:
        import torch
        if torch.cuda.is_available():
            torch.ones(1, device="cuda").sum().item()
        import tensorrt as trt
        _RT = (trt_logger(trt),)
        _RT = (_RT[0], trt.Runtime(_RT[0]))
    except Exception:                                    # noqa: BLE001
        _RT = False
    return _RT


def runtime():
    """The process-wide TensorRT runtime (lives as long as the process, as engines need)."""
    r = warmup()
    if not r:
        import tensorrt as trt
        lg = trt_logger(trt)
        return trt.Runtime(lg)
    return r[1]


def set_backend(name, dml_device=None):
    """'pytorch', 'tensorrt' or 'directml'. Takes effect for networks wrapped from now on (model caches are per backend).
    A backend this machine cannot run becomes the best one it can (tensorrt -> directml / pytorch, directml -> pytorch)."""
    global _backend
    _backend = name if name in BACKENDS else "pytorch"
    if dml_device is not None and str(dml_device) != "":
        os.environ["EVA_DML_DEVICE"] = str(int(dml_device))
    if _backend == "tensorrt" and not tensorrt_available():       # PyTorch is on the GPU (NVIDIA, AMD with ROCm); else DirectML when it is there
        _backend = "pytorch" if gpu_vendor() or not directml_available() else "directml"
    if _backend == "directml" and not directml_available():
        _backend = "pytorch"
    if _backend == "tensorrt":
        warmup()


def backend():
    return _backend


def tensorrt_available():
    try:
        import tensorrt  # noqa: F401
        import torch
        return torch.cuda.is_available()
    except Exception:                                    # noqa: BLE001
        return False


def device():
    """where PyTorch works: the GPU (NVIDIA CUDA or AMD ROCm build), else the CPU"""
    import torch
    try:
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:                                    # noqa: BLE001
        pass
    return torch.device("cpu")


def gpu_vendor():
    """'nvidia' (CUDA PyTorch), 'amd' (ROCm PyTorch) or '' (no GPU PyTorch)"""
    try:
        import torch
        if not torch.cuda.is_available():
            return ""
        return "amd" if getattr(torch.version, "hip", None) else "nvidia"
    except Exception:                                    # noqa: BLE001
        return ""


def directml_available():
    try:
        import onnxruntime as ort
        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:                                    # noqa: BLE001
        return False


def dml_device():
    """the GPU chosen in Settings. With GPU PyTorch nobody chooses one (DirectML is only the backup for a model TensorRT cannot build): the
    adapter with the most memory, never the small one inside the processor"""
    v = os.environ.get("EVA_DML_DEVICE", "")
    if v.isdigit() and not (v == "0" and gpu_vendor()):
        return int(v)
    if gpu_vendor():
        ad = dml_adapters()
        return max(ad, key=lambda a: a["mb"])["id"] if ad else 0
    return 0


def dml_adapters():
    """the DirectX 12 adapters in the order DirectML numbers them: [{id, name, vendor, mb}] (software renderers left out)"""
    import ctypes
    from ctypes import wintypes
    out = []
    try:
        class LUID(ctypes.Structure):
            _fields_ = [("Low", wintypes.DWORD), ("High", wintypes.LONG)]

        class DESC1(ctypes.Structure):
            _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT), ("DeviceId", wintypes.UINT),
                        ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT), ("DedicatedVideoMemory", ctypes.c_size_t),
                        ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                        ("AdapterLuid", LUID), ("Flags", wintypes.UINT)]

        class GUID(ctypes.Structure):
            _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]
        iid = GUID(0x770aae78, 0xf26f, 0x4dba, (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))  # IDXGIFactory1
        fac = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(fac)) != 0:
            return out

        def vcall(obj, idx, *types):
            vt = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *types)(vt[idx])
        i = 0
        while True:
            ad = ctypes.c_void_p()
            if vcall(fac, 12, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(fac, i, ctypes.byref(ad)) != 0:  # EnumAdapters1
                break
            d = DESC1()
            vcall(ad, 10, ctypes.POINTER(DESC1))(ad, ctypes.byref(d))                                        # GetDesc1
            vcall(ad, 2)(ad)                                                                                 # Release
            if not d.Flags & 2 and d.VendorId != 0x1414:                                                     # software renderers (Microsoft Basic Render)
                out.append({"id": i, "name": d.Description, "vendor": {0x10DE: "nvidia", 0x1002: "amd", 0x8086: "intel"}.get(d.VendorId, ""),
                            "mb": int(d.DedicatedVideoMemory // (1 << 20))})
            i += 1
        vcall(fac, 2)(fac)
    except Exception:                                    # noqa: BLE001
        pass
    return out


def _note(key, msg):
    if key not in _warned:
        _warned.add(key)
        print(msg, file=sys.stderr, flush=True)


_wrapped = {}


def wrap(name, net, weights, level=3, workspace=0, tf32=True, convert=None):
    """net: the PyTorch module, already on its device and in its precision. Returns something callable
    like the module: the module itself (PyTorch) or a TensorRT runner. Cheap to call for every frame.
    convert (TensorRT): exported .onnx file -> the bytes of the network to build instead (None: the file as it is)."""
    if _backend == "directml":
        key = ("dml", name, id(net))
        w = _wrapped.get(key)
        if w is None:
            w = _wrapped[key] = DMLNet(name, net, weights)
        return w
    if _backend != "tensorrt":
        return net
    key = (name, id(net))
    w = _wrapped.get(key)
    if w is None:
        if not tensorrt_available():
            _note("no-trt", "TensorRT is not installed or no CUDA GPU: running the models on PyTorch")
            return net
        w = _wrapped[key] = TRTNet(name, net, weights, level, workspace, tf32, convert)
    return w


def _weights_tag(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


MAX_ENGINES = 3                                          # frame sizes kept per model (crop changes make new ones)

# A build the user asked for in the model library reports its progress: BUILD_HOOK[0] = callable(event dict) -> keep going (bool), set by the
# server for the length of that build (None = builds the preview / export start are silent, as before).
BUILD_HOOK = [None]
_BUILD_NO = [0]


class BuildCancelled(Exception):
    """the user pressed Stop during an engine build: not a failed build (no precision fallback, no .nobuild mark)"""


def progress_monitor(trt, label):
    """a TensorRT IProgressMonitor that reports to BUILD_HOOK (None when nobody asked: then no monitor at all)"""
    hook = BUILD_HOOK[0]
    if hook is None:
        return None
    import time as _t
    _BUILD_NO[0] += 1
    no = _BUILD_NO[0]

    class Mon(trt.IProgressMonitor):
        def __init__(self):
            super().__init__()
            self.t0, self.last, self.best = _t.time(), 0.0, 0.0
            self.cancelled = False
            self.ph = {}                                  # name -> [parent, steps, completed]

        def _frac(self, name):
            f, chain = 0.0, []
            p = name
            while p is not None and p in self.ph:         # this phase up to the top one
                chain.append(p)
                p = self.ph[p][0]
            for k, nm in enumerate(chain):
                par, n, done = self.ph[nm]
                f = (done / n if n else 0.0) if k == 0 else (done + f) / max(1, n)
            return f

        def _emit(self, name, force=False):
            now = _t.time()
            if not force and now - self.last < 0.25:
                return True
            self.last = now
            self.best = max(self.best, self._frac(name))      # never backwards (the phases restart)
            keep = bool(hook({"event": "engine_build", "model": label, "build": no, "frac": round(self.best, 4), "phase": name,
                              "elapsed": round(now - self.t0, 1)}))
            if not keep:
                self.cancelled = True
            return keep

        def phase_start(self, phase_name, parent_phase, num_steps):
            self.ph[phase_name] = [parent_phase, int(num_steps), 0]
            return self._emit(phase_name, True) and None

        def step_complete(self, phase_name, step):
            if phase_name in self.ph:
                self.ph[phase_name][2] = int(step) + 1
            return self._emit(phase_name)

        def phase_finish(self, phase_name):
            if phase_name in self.ph:
                self.ph[phase_name][2] = self.ph[phase_name][1]
            self._emit(phase_name, True)

    return Mon()


class TRTNet:
    """Callable like the module. One engine + execution context per input shape set."""

    def __init__(self, name, net, weights, level=3, workspace=0, tf32=True, convert=None):
        self.name, self.net, self.weights = name, net, weights
        self.tf32, self.convert, self.error = tf32, convert, None
        self.level, self.workspace = level, workspace
        self.tag = _weights_tag(weights)
        self.engines = {}                                # shapes -> (engine, context, output specs) or None
        self.failed = False

    def __getattr__(self, k):                            # e.g. .head, .t used by some modules
        return getattr(self.__dict__["net"], k)

    def _path(self, key):
        import tensorrt as trt
        import torch
        gpu = torch.cuda.get_device_name(0).replace(" ", "_")
        shp = "_".join("x".join(map(str, s)) + d for s, d in key)
        return os.path.join(ENGINE_DIR, f"{self.name}_{self.tag}_{shp}_trt{trt.__version__}_{gpu}.engine")

    def _build(self, args, path):
        import tensorrt as trt
        import torch
        os.makedirs(ENGINE_DIR, exist_ok=True)
        onnx_path = path[:-7] + ".onnx"
        n_in = len(args)
        with torch.no_grad():
            outs = self.net(*args)
        n_out = len(outs) if isinstance(outs, (tuple, list)) else 1
        print(f"TensorRT: building the {self.name} engine for {'x'.join(map(str, args[0].shape[-2:]))} "
              f"(once per frame size, up to a few minutes)...", file=sys.stderr, flush=True)
        torch.onnx.export(self.net, tuple(args), onnx_path, opset_version=18, dynamo=False,
                          input_names=[f"in{i}" for i in range(n_in)], output_names=[f"out{i}" for i in range(n_out)])
        import trtbuild
        _t0 = __import__("time").time()
        data = self.convert(onnx_path) if self.convert else None
        blob = trtbuild.build(onnx_path, onnx_bytes=data, label=self.name, workspace_mb=self.workspace, opt_level=self.level, tf32=self.tf32,
                              cache_key=f"{self.name}_{self.tag}")
        save_engine(path, blob)
        try:                                              # how long it took (the model library lists it)
            import engines
            engines.write_meta(path, __import__("time").time() - _t0, {"opt_level": self.level, "workspace": self.workspace}, None)
        except Exception:                                # noqa: BLE001
            pass
        try:
            os.remove(onnx_path)
        except OSError:
            pass

    def _load(self, args):
        import tensorrt as trt
        import torch
        key = tuple((tuple(a.shape), str(a.dtype).replace("torch.", "")) for a in args)
        if key in self.engines:
            self.engines[key] = self.engines.pop(key)    # most recently used last
            return self.engines[key]
        while len(self.engines) >= MAX_ENGINES:          # each engine + context holds GPU memory: drop the least used
            old_key = next(iter(self.engines))
            ent = self.engines.pop(old_key)
            del ent
            torch.cuda.empty_cache()
        path = self._path(key)
        with _build_lock:
            if not (os.path.isfile(path) and os.path.getsize(path) > 512):
                self._build(args, path)
            # the runtime (and its logger) must live as long as the engine: freed early it crashed TensorRT
            # (access violation) as soon as frames were fetched in parallel (Play)
            runtime = globals()["runtime"]()
            with open(path, "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            if engine is None:                           # TensorRT / driver changed: build again
                os.remove(path)
                self._build(args, path)
                with open(path, "rb") as f:
                    engine = runtime.deserialize_cuda_engine(f.read())
        ctx = engine.create_execution_context()
        dt = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32, trt.DataType.BF16: torch.bfloat16}
        outs = []
        for i in range(engine.num_io_tensors):
            nm = engine.get_tensor_name(i)
            if engine.get_tensor_mode(nm) == trt.TensorIOMode.OUTPUT:
                outs.append((nm, tuple(engine.get_tensor_shape(nm)), dt[engine.get_tensor_dtype(nm)]))
        outs.sort(key=lambda o: int(o[0][3:]))
        self.engines[key] = (engine, ctx, outs)
        return self.engines[key]

    def __call__(self, *args):
        import torch
        if self.failed or not all(a.is_cuda for a in args):
            return self.net(*args)
        with TRT_LOCK:
            try:
                engine, ctx, outs = self._load(args)
            except BuildCancelled:                       # Stop: not a failed build
                raise
            except Exception as e:                       # noqa: BLE001
                self.failed, self.error = True, e
                _note("fail-" + self.name, f"TensorRT could not build {self.name} ({e}); running it on PyTorch")
                return self.net(*args)
            args = [a.contiguous() for a in args]
            for i, a in enumerate(args):
                ctx.set_tensor_address(f"in{i}", a.data_ptr())
            res = [torch.empty(s, dtype=d, device=args[0].device) for _, s, d in outs]
            for (nm, _, _), r in zip(outs, res):
                ctx.set_tensor_address(nm, r.data_ptr())
            stream = torch.cuda.current_stream(args[0].device)
            ctx.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
        return res[0] if len(res) == 1 else tuple(res)


class DMLNet:
    """a PyTorch network run by ONNX Runtime + DirectML: exported to ONNX once per input size (engines\\<name>_<weights>_<shape>.dml.onnx),
    inputs and outputs pass through the CPU (DirectML has no PyTorch tensors). Anything that fails runs the network on PyTorch."""

    def __init__(self, name, net, weights):
        self.name, self.net = name, net
        self.tag = _weights_tag(weights) if weights and os.path.isfile(weights) else "x"
        self.sessions = {}
        self.failed = False

    def __getattr__(self, k):
        return getattr(self.__dict__["net"], k)

    def _session(self, args):
        import torch
        key = tuple((tuple(a.shape), str(a.dtype).replace("torch.", "")) for a in args)
        if key in self.sessions:
            return self.sessions[key]
        while len(self.sessions) >= MAX_ENGINES:
            self.sessions.pop(next(iter(self.sessions)))
        shp = "_".join("x".join(map(str, s)) + d for s, d in key)
        path = os.path.join(ENGINE_DIR, f"{self.name}_{self.tag}_{shp}.dml.onnx")
        with _build_lock:
            if not (os.path.isfile(path) and os.path.getsize(path) > 512):
                os.makedirs(ENGINE_DIR, exist_ok=True)
                with torch.no_grad():
                    outs = self.net(*args)
                n_out = len(outs) if isinstance(outs, (tuple, list)) else 1
                print(f"DirectML: preparing {self.name} for {'x'.join(map(str, args[0].shape[-2:]))} (once per frame size)...",
                      file=sys.stderr, flush=True)
                tmp = f"{path}.{os.getpid()}.part"
                torch.onnx.export(self.net, tuple(args), tmp, opset_version=18, dynamo=False,
                                  input_names=[f"in{i}" for i in range(len(args))], output_names=[f"out{i}" for i in range(n_out)])
                try:
                    os.replace(tmp, path)
                except OSError:
                    if not os.path.exists(path):
                        raise
            with DML_LOCK:
                s = dml_session(path)
        self.sessions[key] = s
        return s

    def __call__(self, *args):
        import torch
        if self.failed:
            return self.net(*args)
        try:
            s = self._session(args)
            feed = {f"in{i}": a.detach().contiguous().cpu().numpy() for i, a in enumerate(args)}
            with DML_LOCK:
                res = s.run(None, feed)
        except Exception as e:                           # noqa: BLE001
            self.failed = True
            _note("dml-" + self.name, f"DirectML could not run {self.name} ({str(e)[:300]}); running it on PyTorch")
            return self.net(*args)
        dev = args[0].device
        res = [torch.from_numpy(r).to(dev) for r in res]
        return res[0] if len(res) == 1 else tuple(res)


def dml_session(path):
    """an ONNX Runtime session on the DirectML GPU chosen in Settings (DirectML wants no memory patterns, one run at a time)"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=[("DmlExecutionProvider", {"device_id": dml_device()}), "CPUExecutionProvider"])


_TRT_LOGGER = None
_CAPTURES = []


class capture_trt:
    """with capture_trt() as msgs: the (severity, text) pairs TensorRT logged at WARNING or worse while the block ran (any thread)"""

    def __enter__(self):
        self.msgs = []
        _CAPTURES.append(self.msgs)
        return self.msgs

    def __exit__(self, *a):
        try:
            _CAPTURES.remove(self.msgs)
        except ValueError:
            pass
        return False


def trt_logger(trt=None):
    """One TensorRT logger for the whole process that writes to STDERR. TensorRT's own trt.Logger prints to stdout -
    and in an export stdout is the video pipe (vspipe -> ffmpeg): a failed engine build (FDAT upscale model) put its
    "[TRT] [E] ..." lines in front of the Y4M header, ffmpeg found no video stream and wrote an empty file, and the
    episode was muxed without picture ("Audio sync check ... out of sync")."""
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        if trt is None:
            import tensorrt as trt

        class _Err(trt.ILogger):
            def __init__(self):
                trt.ILogger.__init__(self)

            def log(self, severity, msg):
                if _CAPTURES and severity <= trt.ILogger.Severity.WARNING:
                    for c in _CAPTURES:                   # a build in progress keeps what TensorRT said (trtbuild: why it failed)
                        c.append((int(severity), str(msg)))
                if severity <= trt.ILogger.Severity.ERROR:
                    # one short line: a failed build (with a fallback after it) dumped whole tensor listings
                    line = str(msg).strip().splitlines()[0] if str(msg).strip() else ""
                    if line:
                        print(f"[TRT] {line[:200]}", file=sys.stderr, flush=True)
        _TRT_LOGGER = _Err()
    return _TRT_LOGGER


def save_engine(path, blob):
    """Write a built engine atomically. The preview and the export can build the SAME engine at once (TemporalFix
    1416x1080: "[WinError 32] ... .engine.part -> .engine" killed the preview): each process writes its own temporary
    file, and if the other finished first (the target exists / is open) its engine is kept."""
    import os
    tmp = f"{path}.{os.getpid()}.part"
    with open(tmp, "wb") as f:
        f.write(blob)
    try:
        os.replace(tmp, path)
    except OSError:
        if not os.path.exists(path):
            raise
        try:
            os.remove(tmp)
        except OSError:
            pass
    return path
