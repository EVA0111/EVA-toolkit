"""Every folder EVA toolkit uses, in one place. The engine lives in core/, the project root is one level up:
    app/       Electron front-end            models/    network weights (+ the network code some of them need)
    core/      this engine (Python)          engines/   TensorRT engines, built once per model and size (cache)
    runtime/   portable version only: python/, ffmpeg/, mkvtoolnix/   temp/  work folders (cache)
Bundled tools in runtime/ are used first, so a portable copy runs without anything installed."""
import os
import sys

CORE = os.path.dirname(os.path.abspath(__file__))
PACKAGED = os.path.basename(CORE) == "_core"         # inside the installed `eva` package (tools/build_package.py)
if PACKAGED:                                         # nothing is ever written into site-packages
    _base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    ROOT = os.environ.get("EVA_HOME") or os.path.join(_base, "eva-toolkit")
else:
    ROOT = os.path.dirname(CORE)
MODELS = os.environ.get("EVA_MODELS") or (os.path.join(os.path.dirname(CORE), "models") if PACKAGED else os.path.join(ROOT, "models"))
ENGINES = os.path.join(ROOT, "engines")
TEMP = os.path.join(ROOT, "temp")
RUNTIME = os.path.join(ROOT, "runtime")
SETTINGS = os.path.join(ROOT, "settings.json")
MY_FILTERS = os.path.join(ROOT, "my_filters")      # your own filters: *.py functions, plugins\*.dll


def model(name):
    """path of a weights file in models/"""
    return os.path.join(MODELS, name)


def tool(*parts):
    """path of a bundled tool in runtime/ (may not exist: then the installed one is used)"""
    return os.path.join(RUNTIME, *parts)


def hard_exit(code=0):
    """End this process now. On Windows os._exit still runs the clean-up code of every loaded DLL, and with the GPU libraries that can
    lock up: a finished process stayed behind with one thread, no CPU use and 4.4 GB of memory (2026-12-23). TerminateProcess skips it."""
    if os.name == "nt":
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k.TerminateProcess(k.GetCurrentProcess(), int(code))
    os._exit(int(code))


# libraries some plugins need (FFTW, Visual C++ runtime): on PATH for this process too (the app's engine gets the same from main.js)
# Both ways, always: Python and VapourSynth do not look at PATH for the libraries of a .pyd / plugin, only at registered folders (vspipe.exe has
# its own folder, so python.exe's - where the msvc-runtime package puts the Visual C++ runtime - is registered too)
_LIBS = os.path.join(MY_FILTERS, "plugins", "_libs")
for _d in (_LIBS, sys.prefix) if os.name == "nt" else ():
    if os.path.isdir(_d):
        if _d.lower() not in os.environ.get("PATH", "").lower().split(os.pathsep):
            os.environ["PATH"] = _d + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(_d)
        except (AttributeError, OSError):
            pass
