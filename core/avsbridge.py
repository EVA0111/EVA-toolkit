"""64-bit AviSynth+ inside VapourSynth, without a helper process.

AvsProxy (avsw.Eval) only runs 32-bit AviSynth. This module drives the installed 64-bit AviSynth+ (System32\\AviSynth.dll) through its
C interface with ctypes, in this process:
  * the chain's picture is handed to AviSynth as `last` by a small filter written here (AviSynth asks for frame n, the callback pulls it from
    the VapourSynth clip),
  * the script runs in AviSynth (Eval), and the clip it returns is brought back as a VapourSynth clip (std.ModifyFrame filling frames from
    avs_get_frame).
Bit depth is kept (8 to 16 bit planar YUV / gray / planar RGB), nothing is converted to 8-bit. Plugins of the 64-bit AviSynth+ (its own
plugins64+ folder) load as usual, plus the folder given (my_filters/avisynth: its 64-bit DLLs and .avsi files, via AddAutoloadDir).
"""
import ctypes as C
import os
import re
import shutil
import threading

import numpy as np
import vapoursynth as vs

core = vs.core

PLANE_Y, PLANE_U, PLANE_V = 1, 2, 4                  # AVS_PLANAR_Y / U / V (= G / B / R for planar RGB)


class AvsError(RuntimeError):
    pass


class _Union(C.Union):
    _fields_ = [("clip", C.c_void_p), ("boolean", C.c_char), ("integer", C.c_int), ("floating", C.c_float),
                ("string", C.c_char_p), ("array", C.c_void_p)]


class AvsValue(C.Structure):
    _fields_ = [("type", C.c_short), ("array_size", C.c_short), ("d", _Union)]


class VideoInfo(C.Structure):
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("fps_numerator", C.c_uint), ("fps_denominator", C.c_uint),
                ("num_frames", C.c_int), ("pixel_type", C.c_int), ("audio_samples_per_second", C.c_int), ("sample_type", C.c_int),
                ("num_audio_samples", C.c_int64), ("nchannels", C.c_int), ("image_type", C.c_int)]


class FilterInfo(C.Structure):
    _fields_ = [("child", C.c_void_p), ("vi", VideoInfo), ("env", C.c_void_p), ("get_frame", C.c_void_p), ("get_parity", C.c_void_p),
                ("get_audio", C.c_void_p), ("set_cache_hints", C.c_void_p), ("free_filter", C.c_void_p), ("error", C.c_char_p),
                ("user_data", C.c_void_p)]


_GET_FRAME = C.CFUNCTYPE(C.c_void_p, C.POINTER(FilterInfo), C.c_int)
_GET_PARITY = C.CFUNCTYPE(C.c_int, C.POINTER(FilterInfo), C.c_int)
_GET_AUDIO = C.CFUNCTYPE(C.c_int, C.POINTER(FilterInfo), C.c_void_p, C.c_int64, C.c_int64)
_SET_HINTS = C.CFUNCTYPE(C.c_int, C.POINTER(FilterInfo), C.c_int, C.c_int)
_FREE = C.CFUNCTYPE(None, C.POINTER(FilterInfo))


def _portable_dir():
    import paths
    return os.path.join(paths.RUNTIME, "avisynth")                # the portable AviSynth+ the Dependencies window downloads


def _dll_path():
    """the AviSynth+ to use: an installed 64-bit one first (its own plugin folders and registry settings), else the portable copy in
    runtime\avisynth (the Dependencies window's download). EVA_AVISYNTH_DLL names one by hand."""
    env = os.environ.get("EVA_AVISYNTH_DLL")
    if env and os.path.isfile(env):
        return env
    sysdir = os.environ.get("SystemRoot", r"C:\Windows")
    for p in (os.path.join(sysdir, "System32", "AviSynth.dll"),      # 64-bit on a 64-bit Windows (a 64-bit process sees System32 itself)
              os.path.join(_portable_dir(), "AviSynth.dll")):
        if os.path.isfile(p):
            return p
    return None


def available():
    """-> (True, "") or (False, why)"""
    p = _dll_path()
    if not p:
        return False, "AviSynth+ (64-bit) is not installed - tick it in Help > Dependencies, or get it from github.com/AviSynth/AviSynthPlus/releases"
    try:
        _lib()
    except OSError as e:
        return False, f"AviSynth.dll could not be loaded: {e}"
    return True, ""


_LIB = None
_LIB_LOCK = threading.Lock()


def _lib():
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        L = C.WinDLL(_dll_path())
        V, P, I, S = AvsValue, C.c_void_p, C.c_int, C.c_char_p

        def f(name, res, *args):
            fn = getattr(L, name)
            fn.restype, fn.argtypes = res, list(args)
            return fn
        L.create_env = f("avs_create_script_environment", P, I)
        L.delete_env = f("avs_delete_script_environment", None, P)
        L.invoke = f("avs_invoke", V, P, S, V, P)
        L.get_var = f("avs_get_var", V, P, S)
        L.set_var = f("avs_set_var", I, P, S, V)
        L.new_filter = f("avs_new_c_filter", P, P, C.POINTER(C.POINTER(FilterInfo)), V, I)
        L.take_clip = f("avs_take_clip", P, V, P)
        L.copy_clip = f("avs_copy_clip", P, P)
        L.release_clip = f("avs_release_clip", None, P)
        L.release_value = f("avs_release_value", None, V)
        L.set_to_clip = f("avs_set_to_clip", None, P, P)
        L.get_frame = f("avs_get_frame", P, P, I)
        L.clip_error = f("avs_clip_get_error", S, P)
        L.get_vi = f("avs_get_video_info", C.POINTER(VideoInfo), P)
        L.new_frame = f("avs_new_video_frame_a", P, P, C.POINTER(VideoInfo), I)
        L.release_frame = f("avs_release_video_frame", None, P)
        L.pitch = f("avs_get_pitch_p", I, P, I)
        L.row_size = f("avs_get_row_size_p", I, P, I)
        L.height = f("avs_get_height_p", I, P, I)
        L.read_ptr = f("avs_get_read_ptr_p", P, P, I)
        L.write_ptr = f("avs_get_write_ptr_p", P, P, I)
        _LIB = L
        return L


def _str_value(b):
    v = AvsValue()
    v.type, v.array_size = ord("s"), 0
    v.d.string = b
    return v


def _void_value():
    v = AvsValue()
    v.type, v.array_size = ord("v"), 0
    return v


def _clip_value(L, clip_ptr):
    v = AvsValue()
    L.set_to_clip(C.byref(v), clip_ptr)          # builds the AVSValue the way AviSynth wants it (the AVS_Clip wrapper holds a PClip)
    return v


# ---- formats: AviSynth's pixel_type numbers are asked from AviSynth itself (a BlankClip of each format), not hard-coded
_FORMATS = {}          # (family, bits, ssw, ssh) -> avs pixel_type name candidates
for _b in (8, 10, 12, 14, 16):
    _FORMATS[("YUV", _b, 1, 1)] = ["YV12"] if _b == 8 else [f"YUV420P{_b}"]
    _FORMATS[("YUV", _b, 1, 0)] = ["YV16"] if _b == 8 else [f"YUV422P{_b}"]
    _FORMATS[("YUV", _b, 0, 0)] = ["YV24"] if _b == 8 else [f"YUV444P{_b}"]
    _FORMATS[("GRAY", _b, 0, 0)] = ["Y8"] if _b == 8 else [f"Y{_b}"]
    _FORMATS[("RGB", _b, 0, 0)] = ["RGBP8", "RGBP"] if _b == 8 else [f"RGBP{_b}"]
_FAMILY = {vs.YUV: "YUV", vs.GRAY: "GRAY", vs.RGB: "RGB"}


def _key(fmt):
    if fmt.sample_type != vs.INTEGER or fmt.color_family not in _FAMILY:
        return None
    return (_FAMILY[fmt.color_family], fmt.bits_per_sample, fmt.subsampling_w, fmt.subsampling_h)


def _vs_format(key):
    fam = {"YUV": vs.YUV, "GRAY": vs.GRAY, "RGB": vs.RGB}[key[0]]
    return core.query_video_format(fam, vs.INTEGER, key[1], key[2], key[3])


def fit_format(clip):
    """the VapourSynth format of this clip that AviSynth can carry (8-16 bit integer planar YUV 420/422/444, gray, planar RGB)"""
    f = clip.format
    k = _key(f)
    if k in _FORMATS:
        return f
    fam = _FAMILY.get(f.color_family, "YUV")
    bits = 16 if f.sample_type == vs.FLOAT else next((b for b in (8, 10, 12, 14, 16) if f.bits_per_sample <= b), 16)
    if fam == "YUV":
        ssw, ssh = (1, 1) if f.subsampling_w else (0, 0)
        if f.subsampling_w and not f.subsampling_h:
            ssw, ssh = 1, 0
    else:
        ssw = ssh = 0
    return _vs_format((fam, bits, ssw, ssh))


MEMORY_MB = 1200                                  # AviSynth frame cache per script environment (MB); a script can set its own


class Bridge:
    """one AviSynth environment, fed with `clip` as `last`; .out is the VapourSynth clip of the script's result"""

    def __init__(self, clip, script, autoload_dirs=()):
        self.L = _lib()
        self.lock = threading.RLock()
        self.src = clip
        self.script = script
        self.dirs = list(autoload_dirs)
        self.env = None
        self._open()
        self._build_out()
        _register(self)

    def _open(self):
        """creates the AviSynth environment, hands the picture over as `last` and runs the script (again after close())"""
        L = self.L
        self.env = L.create_env(8)
        if not self.env:
            raise AvsError("AviSynth: the script environment could not be created")
        self._refs = []
        self._out_clip = self._last_clip = None
        self._invoke_str("Eval", "SetMemoryMax(%d)" % MEMORY_MB, silent=True)    # one environment must not take the machine's memory
        for d in self.dirs:                              # the user's plugin folder (its 64-bit plugins and .avsi files)
            self._invoke_str("AddAutoloadDir", d.replace("\\", "/"), silent=True)
        self._types = self._pixel_types()
        self._frame_planes = None
        self._last_clip = self._make_source(self.src)
        L.set_var(self.env, b"last", self._last_clip_value)
        self._take_result(self._eval(self.script))

    def close(self):
        """frees the AviSynth environment (its frame caches) - called when the VapourSynth clip is gone"""
        L, env = getattr(self, "L", None), getattr(self, "env", None)
        if not L or not env:
            return
        with self.lock:
            self.env = None
            for c in (getattr(self, "_out_clip", None), getattr(self, "_last_clip", None)):
                if c:
                    try:
                        L.release_clip(c)
                    except Exception:                    # noqa: BLE001
                        pass
            self._out_clip = self._last_clip = None
            try:
                L.delete_env(env)
            except Exception:                            # noqa: BLE001
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:                                # noqa: BLE001
            pass

    # -- helpers
    def _check(self, v, what="script"):
        if v.type == ord("e"):
            msg = (v.d.string or b"").decode("utf-8", "replace")
            raise AvsError(msg or "unknown AviSynth error")
        return v

    def _invoke_str(self, fn, arg, silent=False):
        L = self.L
        args = AvsValue()
        s = _str_value(arg.encode("utf-8"))
        arr = (AvsValue * 1)(s)
        args.type, args.array_size = ord("a"), 1
        args.d.array = C.cast(arr, C.c_void_p)
        self._refs.append((arr, s))
        v = L.invoke(self.env, fn.encode(), args, None)
        if v.type == ord("e") and not silent:
            self._check(v)
        return v

    def _eval(self, script):
        return self._check(self._invoke_str("Eval", script))

    def _pixel_types(self):
        """{(family, bits, ssw, ssh): avs pixel_type number} for the formats this AviSynth knows"""
        out = {}
        for key, names in _FORMATS.items():
            for nm in names:
                v = self._invoke_str("Eval", f'BlankClip(length=1, width=64, height=64, pixel_type="{nm}")', silent=True)
                if v.type == ord("c"):
                    c = self.L.take_clip(v, self.env)
                    out[key] = self.L.get_vi(c).contents.pixel_type
                    self.L.release_clip(c)
                    break
        return out

    # -- the chain's picture as `last`
    def _make_source(self, clip):
        L = self.L
        f = clip.format
        key = _key(f)
        if key not in self._types:
            raise AvsError(f"AviSynth: this AviSynth+ does not know the picture format {f.name}")
        self._in_planes = self._plane_ids(f)
        fi_ptr = C.POINTER(FilterInfo)()
        c = L.new_filter(self.env, C.byref(fi_ptr), _void_value(), 0)
        fi = fi_ptr.contents
        fi.vi.width, fi.vi.height = clip.width, clip.height
        fps = clip.fps if clip.fps_num else None
        fi.vi.fps_numerator, fi.vi.fps_denominator = (clip.fps_num, clip.fps_den) if fps else (24, 1)
        fi.vi.num_frames = clip.num_frames
        fi.vi.pixel_type = self._types[key]
        fi.vi.audio_samples_per_second = 0
        fi.vi.sample_type = 0
        fi.vi.num_audio_samples = 0
        fi.vi.nchannels = 0
        fi.vi.image_type = 0
        self._cb_get = _GET_FRAME(self._cb_get_frame)
        self._cb_par = _GET_PARITY(lambda fi, n: 0)
        self._cb_aud = _GET_AUDIO(lambda fi, buf, s, n: 0)
        self._cb_hint = _SET_HINTS(lambda fi, h, r: 0)
        self._cb_free = _FREE(lambda fi: None)
        for name, cb in (("get_frame", self._cb_get), ("get_parity", self._cb_par), ("get_audio", self._cb_aud),
                         ("set_cache_hints", self._cb_hint), ("free_filter", self._cb_free)):
            setattr(fi, name, C.cast(cb, C.c_void_p).value)
        self._fi = fi_ptr
        self._last_clip_value = _clip_value(L, c)
        return c

    @staticmethod
    def _plane_ids(fmt):
        if fmt.color_family == vs.GRAY:
            return [PLANE_Y]
        if fmt.color_family == vs.RGB:
            return [PLANE_V, PLANE_Y, PLANE_U]                      # VapourSynth R, G, B = AviSynth planes V(R), Y(G), U(B)
        return [PLANE_Y, PLANE_U, PLANE_V]

    def _cb_get_frame(self, fi, n):
        L = self.L
        try:
            n = max(0, min(n, self.src.num_frames - 1))
            vf = self.src.get_frame(n)
            frame = L.new_frame(self.env, C.byref(fi.contents.vi), 64)
            bps = (self.src.format.bits_per_sample + 7) // 8
            dt = np.uint8 if bps == 1 else np.uint16
            for p, pid in enumerate(self._in_planes):
                src = np.asarray(vf[p])
                rows, cols = src.shape
                pitch = L.pitch(frame, pid)
                ptr = L.write_ptr(frame, pid)
                buf = (C.c_ubyte * (pitch * rows)).from_address(ptr)
                dst = np.ndarray((rows, cols), dtype=dt, buffer=buf, strides=(pitch, bps))
                dst[:] = src
            return frame
        except Exception as e:                           # noqa: BLE001  (an exception must not cross into AviSynth)
            self._error = e
            fi.contents.error = str(e).encode("utf-8", "replace")
            return None

    # -- the script's result as a VapourSynth clip
    def _take_result(self, res):
        L = self.L
        if res.type != ord("c"):                         # like a .avs file: without `return`, the result is the implicit `last`
            lv = L.get_var(self.env, b"last")
            if lv.type == ord("c"):
                res = lv
            else:
                raise AvsError("the script does not end with a picture (give the clip back with `return clip` or end with it)")
        c = L.take_clip(res, self.env)
        vi = L.get_vi(c).contents
        key = next((k for k, pt in self._types.items() if pt == vi.pixel_type), None)
        if key is None:                                  # YUY2 / interleaved RGB / ...: AviSynth converts to a planar format
            conv = "ConvertToPlanarRGB" if vi.pixel_type & (1 << 28) else "ConvertToYV16"
            L.set_var(self.env, b"__eva_r", _clip_value(L, c))
            L.release_clip(c)
            c = L.take_clip(self._eval_value(f"__eva_r.{conv}()"), self.env)
            vi = L.get_vi(c).contents
            key = next((k for k, pt in self._types.items() if pt == vi.pixel_type), None)
            if key is None:
                raise AvsError("the script's result has a picture format that cannot be brought back; end it with ConvertToYV12(), ConvertToYV24() or ConvertToPlanarRGB()")
        self._out_clip = c
        self._out_key = key
        vi_now = (vi.width, vi.height, vi.fps_numerator, vi.fps_denominator, vi.num_frames)
        if getattr(self, "_out_vi", None) not in (None, vi_now):
            raise AvsError("the script gave a different picture size or length the second time it ran")
        self._out_vi = vi_now

    def _build_out(self):
        w, h, fn, fd, nf = self._out_vi
        fmt = _vs_format(self._out_key)
        blank = core.std.BlankClip(width=w, height=h, format=fmt.id, length=max(1, nf), fpsnum=max(1, fn), fpsden=max(1, fd), keep=True)
        self._out_planes = self._plane_ids(fmt)
        self._out_fmt = fmt
        self.out = core.std.ModifyFrame(blank, blank, self._fill)

    def _eval_value(self, script):
        return self._check(self._invoke_str("Eval", script))

    def _fill(self, n, f):
        L = self.L
        fout = f.copy()
        _touch(self)                                     # (may close the environments of the least used scripts first)
        with self.lock:
            if self.env is None:
                self._open()                             # it was closed to free memory: runs the script again
            self._error = None
            fr = L.get_frame(self._out_clip, n)
            err = L.clip_error(self._out_clip)
            if err or not fr:
                if fr:
                    L.release_frame(fr)
                msg = (err.decode("utf-8", "replace") if err else None) or (str(self._error) if getattr(self, "_error", None) else "AviSynth gave no frame")
                raise AvsError(msg)
            try:
                bps = (self._out_fmt.bits_per_sample + 7) // 8
                dt = np.uint8 if bps == 1 else np.uint16
                for p, pid in enumerate(self._out_planes):
                    dst = np.asarray(fout[p])
                    rows, cols = dst.shape
                    pitch = L.pitch(fr, pid)
                    buf = (C.c_ubyte * (pitch * rows)).from_address(L.read_ptr(fr, pid))
                    src = np.ndarray((rows, cols), dtype=dt, buffer=buf, strides=(pitch, bps))
                    dst[:] = src
            finally:
                L.release_frame(fr)
        return fout


MAX_LIVE = 3                                           # AviSynth environments kept open at the same time (each has frame caches)
_LIVE = []
_LIVE_LOCK = threading.Lock()


def _register(b):
    _touch(b)


def _touch(b):
    """b is the most recently used; the environments beyond MAX_LIVE are closed (they open again by themselves when asked for a frame)"""
    victims = []
    with _LIVE_LOCK:
        if b in _LIVE:
            _LIVE.remove(b)
        _LIVE.append(b)
        while len(_LIVE) > MAX_LIVE:
            victims.append(_LIVE.pop(0))
    for v in victims:
        v.close()


def stage_plugins(folder, stage, machine=0x8664):
    """a folder holding a whole collection (DLLs of both bitnesses, runtime DLLs, .exe, docs, old copies of a script) -> a folder with only
    the DLLs of this bitness and the .avsi files, which AddAutoloadDir takes. 0x8664 = 64-bit, 0x14C = 32-bit"""
    os.makedirs(stage, exist_ok=True)
    want = set()
    for n in os.listdir(folder):
        src = os.path.join(folder, n)
        low = n.lower()
        if not os.path.isfile(src):
            continue
        if low.endswith(".dll"):
            try:
                with open(src, "rb") as fh:
                    b = fh.read(4096)
                off = int.from_bytes(b[0x3C:0x40], "little")
                if int.from_bytes(b[off + 4:off + 6], "little") != machine:
                    continue
            except (OSError, ValueError):
                continue
        elif not low.endswith(".avsi"):
            continue
        want.add(n)
        dst = os.path.join(stage, n)
        try:
            if not os.path.isfile(dst) or os.path.getmtime(dst) < os.path.getmtime(src) or os.path.getsize(dst) != os.path.getsize(src):
                shutil.copy2(src, dst)
        except OSError:
            pass
    for n in os.listdir(stage):
        if n not in want:
            try:
                os.remove(os.path.join(stage, n))
            except OSError:
                pass
    return stage


def run(clip, script, folder, stage):
    """the clip `last` goes through the script -> (clip, bridge). Raises AvsError with AviSynth's message."""
    ok, why = available()
    if not ok:
        raise AvsError(why)
    dirs = [stage_plugins(folder, stage)] if folder and os.path.isdir(folder) else []
    pp = os.path.join(os.path.dirname(_dll_path()), "plugins")        # a portable AviSynth+ brings its own few plugins (none registered)
    if os.path.isdir(pp) and not os.path.isfile(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "AviSynth.dll")):
        dirs.append(pp)
    br = Bridge(clip, script, dirs)
    return br.out, br
