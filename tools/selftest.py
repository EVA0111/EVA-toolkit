"""EVA toolkit self-test: checks that everything the app needs is present and that every stage runs.
Uses only test footage it makes itself (ffmpeg's test patterns), so it works on any PC - also the portable version.

    runtime\\python\\python.exe tools\\selftest.py        (portable)      python tools\\selftest.py   (installed Python)
    options:  --quick   skip the slower model / stabilizer passes

Prints one line per check and a summary; exit code 0 = all passed."""
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

QUICK = "--quick" in sys.argv
RESULTS = []


def check(name, fn):
    t = time.time()
    try:
        info = fn()
        RESULTS.append((name, True))
        print(f"  OK    {name:46s} {time.time() - t:6.1f} s  {info or ''}", flush=True)
        return True
    except Exception as e:                               # noqa: BLE001
        RESULTS.append((name, False))
        print(f"  FAIL  {name:46s} {type(e).__name__}: {str(e)[:200]}", flush=True)
        if "--trace" in sys.argv:
            traceback.print_exc()
        return False


def main():
    import paths
    work = os.path.join(paths.TEMP, "selftest")
    os.makedirs(work, exist_ok=True)
    print(f"EVA toolkit self-test - {ROOT}")
    print("1. Python packages and tools")
    mods = {}

    def imp(name):
        def f():
            m = __import__(name)
            mods[name] = m
            return getattr(m, "__version__", "")
        return f
    for name in ("numpy", "vapoursynth", "torch", "PIL", "scipy"):
        check(f"import {name}", imp(name))
    def gpu():                                            # NVIDIA (CUDA), AMD (ROCm PyTorch) or any DirectX 12 GPU (DirectML)
        t = mods["torch"]
        if t.cuda.is_available():
            return t.cuda.get_device_name(0) + (f" (AMD ROCm {t.version.hip})" if getattr(t.version, "hip", None) else "")
        import nnbackend
        if nnbackend.directml_available():
            ad = nnbackend.dml_adapters()
            return "DirectML: " + (", ".join(a["name"] for a in ad) or "yes")
        raise RuntimeError("no GPU (CUDA, ROCm or DirectML) - neural stages will be very slow")
    check("GPU", gpu)
    if mods["torch"].cuda.is_available() and not getattr(mods["torch"].version, "hip", None):
        check("TensorRT (optional)", imp("tensorrt"))             # NVIDIA only: an AMD / Intel setup has no TensorRT
    def version_strings():                               # the version is typed ONCE (app\package.json): a number left in a page or window title goes stale
        import json
        import re
        want = json.load(open(os.path.join(ROOT, "app", "package.json"), encoding="utf-8"))["version"]
        pat = re.compile(r"(?<![\w./-])v?0\.\d{2}(?:\.\d+)?[ -]alpha\b", re.I)
        bad = []
        for sub, exts in (("app", (".js", ".html", ".css")), ("tools", (".cs", ".py")), ("core", (".txt",))):
            for root, dirs, files in os.walk(os.path.join(ROOT, sub)):
                dirs[:] = [d for d in dirs if d not in ("node_modules", "__pycache__")]
                for f in files:
                    if f.endswith(exts) and f != "package-lock.json":
                        for i, line in enumerate(open(os.path.join(root, f), encoding="utf-8", errors="replace"), 1):
                            if pat.search(line) and "usage" not in line.lower() and "--version" not in line:
                                bad.append(f"{os.path.relpath(os.path.join(root, f), ROOT)}:{i}")
        if bad:
            raise RuntimeError(f"a version number is typed in {', '.join(bad[:6])} - only app\\package.json ({want}) may have it")
        return want
    check("version typed only in package.json", version_strings)

    def packages():                                      # what requirements.txt promises is what is installed, and the pins fit each other
        import importlib.metadata as md
        from packaging.requirements import Requirement
        from packaging.version import Version
        norm = lambda n: n.lower().replace("_", "-").replace(".", "-")
        pins = {}
        for line in open(os.path.join(ROOT, "core", "requirements.txt"), encoding="utf-8"):
            line = line.split("#")[0].strip()
            if line and not line.startswith("-"):
                name, ver = line.split("==")
                pins[norm(name)] = ver
        bad = []
        try:
            kind = open(os.path.join(ROOT, "runtime", "gpu.txt")).read().strip()
        except OSError:
            kind = "cuda"
        nvidia = {"torch", "torchvision", "triton-windows", "tensorrt-cu13", "tensorrt-cu13-bindings", "tensorrt-cu13-libs", "vapoursynth-mlrt-trt",
                  "cuda-bindings", "cuda-pathfinder"} if kind == "rocm" or kind == "directml" and "+cpu" in md.version("torch") else set()
        for name, ver in pins.items():
            if name in nvidia:
                continue                                 # (AMD / Intel: another list has these)
            try:
                d = md.distribution(name)
            except md.PackageNotFoundError:
                bad.append(f"{name} is not installed")
                continue
            if Version(d.version) != Version(ver):
                bad.append(f"{name} is {d.version}, the list says {ver}")
            for r in map(Requirement, d.requires or []):
                if r.marker and not r.marker.evaluate({"extra": ""}):
                    continue
                if norm(r.name) not in pins:
                    bad.append(f"{name} needs {r.name}: not in the list")
                elif norm(r.name) not in nvidia and not r.specifier.contains(pins[norm(r.name)], prereleases=True):
                    bad.append(f"{name} needs {r}, the list says {pins[norm(r.name)]}")
        if bad:
            raise RuntimeError("; ".join(bad[:6]))
        return f"{len(pins)} packages"
    check("packages match requirements.txt", packages)

    def cpp_runtime():                                   # a Windows without Microsoft's C++ runtime: the engine brings its own
        import ctypes
        import torch  # noqa: F401
        k = ctypes.windll.kernel32
        k.GetModuleHandleW.restype = ctypes.c_void_p
        k.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
        for dll in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            if not os.path.isfile(os.path.join(sys.prefix, dll)):
                raise FileNotFoundError(f"{dll} is not next to python.exe")
        buf = ctypes.create_unicode_buffer(600)
        k.GetModuleFileNameW(k.GetModuleHandleW("msvcp140.dll"), buf, 600)
        if os.path.dirname(buf.value).lower() != sys.prefix.lower():
            raise RuntimeError(f"PyTorch took it from {buf.value}")
        return "the app's own"
    check("Visual C++ runtime comes with the app", cpp_runtime)
    import runner
    for t in ("ffmpeg", "ffprobe", "vspipe", "mkvmerge"):
        check(f"tool {t}", lambda t=t: runner.TOOLS[t] or (_ for _ in ()).throw(FileNotFoundError(t + " not found")))
    core = mods["vapoursynth"].core
    for ns in ("bs", "tivtc", "vivtc", "mv", "akarin", "awarp", "zsmooth", "resize", "resize2", "composite", "bwdif", "znedi3"):
        check(f"VapourSynth plugin {ns}", lambda ns=ns: hasattr(core, ns) or (_ for _ in ()).throw(ImportError(ns + " missing")))
    print("2. Model files")
    for m in ("dvdnet_precise.pt", "dvdnet_temporal.pt", "halonet.pt", "blocknet.pt",
              "chromanet.pt", "aanet.pt", "combnet.pt", "clipnet.pt", "dotnet.pt", "repairnet.pt", "repairnet_v1.pt", "blocknet_v2.pt",
              os.path.join("grain", "mega_v1.pth"), os.path.join("grain", "real_v5.pth")):
        check(f"model {m}", lambda m=m: os.path.isfile(paths.model(m)) or (_ for _ in ()).throw(FileNotFoundError(m)))

    print("3. Test footage (made here)")
    ff = runner.TOOLS["ffmpeg"]
    import subprocess
    ntsc = os.path.join(work, "ntsc_test.mkv")
    prog = os.path.join(work, "progressive_test.mp4")
    png = os.path.join(work, "still_test.png")
    odd = os.path.join(work, "odd_size_test.png")          # an image whose size 4:2:0 cannot hold as it is

    def make(args, out):
        r = subprocess.run([ff, "-v", "error", "-y", *args, out], capture_output=True, text=True)
        if r.returncode or not os.path.isfile(out):
            raise RuntimeError(r.stderr[-300:])
        return os.path.basename(out)
    # 720x480 29.97 interlaced MPEG-2 with stereo audio, like a DVD title
    check("NTSC MPEG-2 clip", lambda: make(["-f", "lavfi", "-i", "testsrc2=size=720x480:rate=30000/1001:duration=4",
                                            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                                            # setfield=tff marks top field first (ffmpeg 9 dropped the "-top" option)
                                            "-vf", "setsar=8/9,setfield=tff,format=yuv420p", "-c:v", "mpeg2video", "-b:v", "6M",
                                            "-flags", "+ilme+ildct", "-c:a", "ac3", "-b:a", "192k"], ntsc))
    check("progressive H.264 clip", lambda: make(["-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24000/1001:duration=3",
                                                  "-c:v", "libx264", "-pix_fmt", "yuv420p"], prog))
    check("still image", lambda: make(["-f", "lavfi", "-i", "testsrc2=size=720x480", "-frames:v", "1"], png))
    check("odd-sized image (708x531)", lambda: make(["-f", "lavfi", "-i", "testsrc2=size=708x531", "-frames:v", "1"], odd))

    print("4. Engine")
    import server
    import vsgraph

    def job_for(path, **st_extra):
        info = runner.probe(path)
        eps = runner.detect_episodes(info)
        st = {"info": info, "episodes": [list(e) for e in eps], "selected": [0], "out_dir": os.path.join(work, "out"),
              "mode": "cfr", "size": "keep", "encoder": "x264"}
        st.update(st_extra)
        return info, st
    info, st = job_for(ntsc)
    check("probe NTSC clip", lambda: f"{info['width']}x{info['height']} {info['frames']} frames, progressive={info['progressive']}")
    res = {}
    check("Analyze (auto-detect all)", lambda: res.update(vsgraph.auto_detect(server.detect_job(dict(st, ai_model="precise"), "st_auto")))
          or f"crawl {res.get('crawl')}, stab {res.get('stab')}")

    def frames(clip, n=6):
        for k in range(min(n, clip.num_frames)):
            clip.get_frame(k)
        return f"{clip.width}x{clip.height} {clip.format.name}"

    def build(**kw):
        return lambda: frames(vsgraph.build(server.make_job(dict(st, **kw), 0)))
    def start_settings():                                # a new video starts with every repair off: nothing is built or run by a neural network
        import re
        import nnbackend
        src = open(os.path.join(ROOT, "app", "renderer", "app.js"), encoding="utf-8").read()
        src = src[src.index("const S = {"):src.index("\n};", src.index("const S = {"))]
        keys = ("comb", "ai_model", "stab", "crawl", "rainbow", "composite", "ghost", "deblock", "ivtc_repair", "chroma_unmix", "deblend", "aa", "bleed",
                "neutral", "chroma_steady", "shimmer", "grain_clean", "credit_text", "field_align", "dropout_fix", "comb_small", "halo_rx", "sx", "sy")
        val = {}
        for k in keys:
            m = re.search(rf'\b{k}: ("[^"]*"|[\w.-]+)', src)
            val[k] = {"true": True, "false": False}.get(m[1], m[1].strip('"')) if m[1][0] in '"tf' else float(m[1])
        used, real = [], nnbackend.wrap
        nnbackend.wrap = lambda name, *a, **k: (used.append(name), real(name, *a, **k))[1]
        try:
            build(**val)()
            quiet = sorted(set(used))
            build(**dict(val, bleed="ai|normal", repairnet="off"))()      # (the count works: ChromaNet has to show up here)
        finally:
            nnbackend.wrap = real
        if quiet or "chromanet" not in used:
            raise RuntimeError(f"runs without being asked: {', '.join(quiet)}" if quiet else "the check itself does not see ChromaNet")
        return "no neural network runs"
    check("a new video starts with everything off", start_settings)
    models = ["off", "precise"] if QUICK else ["off", "precise", "temporal"]
    for m in models:
        check(f"cleanup model: {m}", build(ai_model=m, crawl="normal", rainbow="normal"))

    def gone_models():                                   # models taken out (2026-12-23): an old script gets a plain message, never another picture
        import dvdrestore_vk
        import vapoursynth as vs
        c = vs.core.std.BlankClip(width=720, height=480, format=vs.YUV420P8, length=8)
        tries = [(m, build(ai_model=m)) for m in ("field", "uni", "stable")]
        tries += [("uni", lambda: dvdrestore_vk.ai_cleanup(c, model="uni")), ("uni", lambda: dvdrestore_vk.ai_cleanup(c, mpeg=1.0))]
        for m, f in tries:
            try:
                f()
            except Exception as e:                       # noqa: BLE001
                if "no longer part of the EVA toolkit" not in str(e):
                    raise
            else:
                raise RuntimeError(f"{m}: no message")
        return "FieldNet, UniNet, StableNet: a clear message"
    check("a removed model says so", gone_models)
    for s in (["ustab"] if QUICK else ["ustab", "chain", "plus", "gtfix", "ttemp", "mc"]):
        check(f"stabilizer: {s}", build(ai_model="precise", crawl="normal", rainbow="normal", stab=s, stab_level="normal"))
    check("halo removal (RepairNet)", build(ghost="auto", halo_rx=2.0, halo_method="ai"))
    check("halo removal (HaloNet, RepairNet off)", build(ghost="auto", halo_rx=2.0, halo_method="ai", repairnet="off"))
    check("MPEG repair (BlockNet)", build(deblock="normal"))
    check("colour alignment + bleed (RepairNet)", build(sx=-0.75, bleed="ai|normal"))

    def model_choice():                                  # Model in the Halos / Colour alignment / Compression steps: the chosen network runs
        import nnbackend
        used, real = [], nnbackend.wrap
        nnbackend.wrap = lambda name, *a, **k: (used.append(name), real(name, *a, **k))[1]
        try:
            for kw, want in ((dict(bleed="ai|normal"), {"repairnet", "blocknet"}),          # Detail: the colour is freed of compression first
                             (dict(bleed="ai|normal", repairnet="smooth"), {"repairnet_v1"}), (dict(bleed="ai|normal", repairnet="off"), {"chromanet"}),
                             (dict(bleed="off|normal", deblock="normal"), {"blocknet"}),
                             (dict(bleed="off|normal", deblock="normal", deblock_model="smooth"), {"blocknet_v2"})):
                used.clear()
                build(ai_model="off", **kw)()
                if set(used) != want:
                    raise RuntimeError(f"{kw}: ran {sorted(set(used))}, not {sorted(want)}")
        finally:
            nnbackend.wrap = real
        import numpy as np                               # the colour clean before RepairNet Detail leaves the brightness exactly as it is
        import vapoursynth as vs
        import blocknet
        c = vs.core.resize.Point(vsgraph.source(server.make_job(dict(st), 0)), format=vs.YUV420P8)
        o = blocknet.blocknet(c, colour_only=True).get_frame(3)
        same = [np.array_equal(np.asarray(o[p]), np.asarray(c.get_frame(3)[p])) for p in range(3)]
        if same != [True, False, False]:
            raise RuntimeError(f"colour_only: planes left alone {same}")
        return "Detail, Smooth and separate models"
    check("the chosen repair model runs", model_choice)

    def film_grain():                                    # Film grain: added last, only grain, the same again for the same frame
        import numpy as np
        import vapoursynth as vs
        off = dict(ai_model="off", bleed="off|normal", neutral=False, ghost="off")
        node = lambda **p: dict(off, vs_groups=[{"pos": "end", "on": True, "filters": [{"type": "grain", "on": True, "p": p}]}])
        pic = lambda **kw: vsgraph.build(server.make_job(dict(st, **kw), 0))
        arr = lambda c, k=5: [np.asarray(c.get_frame(k)[p]).astype(int) for p in range(3)]
        base, res = arr(pic(**off)), []
        for m in ("soft", "harsh"):
            a, b = arr(pic(**node(model=m))), arr(pic(**node(model=m)))
            if not all(np.array_equal(x, y) for x, y in zip(a, b)):
                raise RuntimeError(f"{m}: the same frame got other grain the second time")
            res.append(float((a[0] - base[0]).std()) / 4)
        if not all(np.array_equal(x, y) for x, y in zip(arr(pic(**node(strength=0))), base)):
            raise RuntimeError("strength 0 changes the picture")
        flat = vs.core.std.BlankClip(format=vs.YUV420P10, width=720, height=480, length=4, color=[400, 500, 520])
        import grainsynth
        g = [np.asarray(grainsynth.grain(flat, 1, "soft", s).get_frame(k)[0]).astype(float) - 400 for s, k in ((0, 1), (0, 2), (9, 1))]
        if abs(g[0].mean()) > 0.2 or not 6 < g[0].std() < 14 or abs(np.corrcoef(g[0].ravel(), g[1].ravel())[0, 1]) > 0.05 \
                or abs(np.corrcoef(g[0].ravel(), g[2].ravel())[0, 1]) > 0.05:
            raise RuntimeError(f"grain mean {g[0].mean():.2f}, strength {g[0].std():.2f} (10 bit)")
        return f"soft {res[0]:.1f}, harsh {res[1]:.1f} levels"
    check("film grain (GrainSynth)", film_grain)
    ld = dict(ai_model="precise", crawl="normal", rainbow="normal", comb="thorough", chroma_steady="on", shimmer="zoom",
              grain_clean="rows", credit_text="on", replace_frames=[[20, 1], [40, -1]], credit_rolls=[[10, 100]])
    check("laserdisc tools (replace frame, thorough comb, colour steadying, shimmer, grain pattern, credits)", build(**ld))

    def ld_script():                                    # every one of them has its line in the script, and the script runs
        txt = vsgraph.script_text(server.make_job(dict(st, **ld), 0))
        need = ["replace_frames", "steady_extras", "credit_rolls"]
        miss = [n for n in need if n not in txt]
        if miss:
            raise RuntimeError("missing in the script: " + ", ".join(miss))
        ns = {}
        exec(compile(txt.replace("clip.set_output()", ""), "ld.vpy", "exec"), ns)
        return frames(ns["clip"], 3)
    check("laserdisc tools in the script view", ld_script)

    def same_frames():                                   # a saved script must give the app's own frames, wherever it runs
        import numpy as np
        job = server.make_job(dict(st, ai_model="off", size="720p", crawl="off"), 0)
        ref = vsgraph.build(job)
        for how, txt in (("saved", vsgraph.script_text(job)), ("export", vsgraph.set_episode(vsgraph.script_text(job), server.episode_of(job)))):
            c = vsgraph.run_script(txt)
            if (c.num_frames, c.format.id, c.fps) != (ref.num_frames, ref.format.id, ref.fps):
                raise RuntimeError(f"{how}: {c.num_frames} frames {c.format.name}, the app gives {ref.num_frames} {ref.format.name}")
            for k in (0, 5, ref.num_frames - 1):
                for p in range(3):
                    if not np.array_equal(np.asarray(c.get_frame(k)[p]), np.asarray(ref.get_frame(k)[p])):
                        raise RuntimeError(f"{how}: frame {k} differs from the app's")
        return "identical"
    check("saved script = the app's frames", same_frames)

    def eva_functions():                                 # `import eva`: every function keeps the clip's own format
        import eva
        import vapoursynth as vs
        src = eva.source(ntsc, 0, 40)
        film = eva.ivtc(src)[:4]
        if abs(float(film.fps) - 23.976) > 0.01:
            raise RuntimeError(f"ivtc: {film.fps}")
        fns = {"deblock": eva.deblock, "dots": eva.dots, "halos": eva.halos, "colour_bleed": eva.colour_bleed, "repair": eva.repair,
               "colour_shift": lambda c: eva.colour_shift(c, 1), "anti_alias": eva.anti_alias, "sharpen": eva.sharpen,
               "stabilize": lambda c: eva.stabilize(c, "ttemp"), "grain": eva.grain, "grade": lambda c: eva.grade(c, gamma=1.1)}
        kinds = [vs.YUV420P8] if QUICK else [vs.YUV420P8, vs.YUV422P10, vs.YUV444PS]
        for fmt in kinds:
            c = vs.core.resize.Bicubic(film, format=fmt)
            for n, f in fns.items():
                o = f(c)
                o.get_frame(1)
                if (o.format.id, o.width, o.height, o.num_frames, o.fps) != (c.format.id, c.width, c.height, c.num_frames, c.fps):
                    raise RuntimeError(f"{n} changed the clip: {c.format.name} {c.width}x{c.height} -> {o.format.name} {o.width}x{o.height}")
        try:
            eva.halos(vs.core.std.BlankClip(format=vs.RGB24))
        except eva.EvaError:
            return f"{len(fns) + 2} functions, {len(kinds)} format(s)"
        raise RuntimeError("RGB went through without a message")
    check("eva functions (import eva)", eva_functions)

    def eva_package():                                   # the package's rewritten imports: none of the engine's plain names left
        import ast
        import build_package as bp
        mods = {f[:-3]: os.path.join(ROOT, "core", f) for f in os.listdir(os.path.join(ROOT, "core")) if f.endswith(".py") and f[:-3] not in bp.APP_ONLY}
        mods.update({m: os.path.join(ROOT, "models", m + ".py") for m in bp.MODEL_CODE})
        left = []
        for m, p in mods.items():
            new, _ = bp.rewrite(open(p, encoding="utf-8-sig").read(), set(mods) | {"eva_toolbox"}, p)
            for node in ast.walk(ast.parse(new)):
                got = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and not node.level else []
                left += [f"{m}: {g}" for g in got if g.split(".")[0] in set(mods) | bp.APP_ONLY]
        if left:
            raise RuntimeError("not rewritten: " + ", ".join(left[:6]))
        return f"{len(mods)} modules"
    if os.path.isfile(os.path.join(ROOT, "tools", "build_package.py")):      # (not in the portable copy)
        check("eva package imports", eva_package)
    check("analog capture tools (field jitter, dropouts, small combing, overlay range, sloped lines)",
          build(ai_model="off", comb="thorough", field_align="on", dropout_fix="on", comb_small="on", overlay_ranges=[[10, 60]],
                aa="sloped", crop={"l": 8, "r": 8, "t": 0, "b": 0}))

    def two_drawings():                                 # a mouth woven from two drawings is found; a clean frame is not
        import ldtools
        import numpy as np
        A = np.full((480, 720), 180.0, np.float32)
        B = A.copy()
        A[200:206, 300:340] = 40                         # mouth shut
        B[200:224, 300:340] = 40                         # mouth open
        W = A.copy()
        W[1::2] = B[1::2]
        hit = ldtools.twopose_score(W, {-1: A, 1: B})[0]
        clean = ldtools.twopose_score(B, {-1: A, 1: B})[0]
        if hit < 12 or clean:
            raise RuntimeError(f"woven {hit}, clean {clean}")
        return f"woven {hit}, clean {clean}"
    check("two-drawing combing detection", two_drawings)

    def jitter():                                       # a field moved sideways by a known amount is measured right
        import ldtools
        import numpy as np
        from scipy import ndimage as ndi
        F = ndi.gaussian_filter(np.random.default_rng(1).uniform(0, 255, (480, 720)).astype(np.float32), 2.5) * 6 % 255
        F = ndi.gaussian_filter(F, 1.0)
        prof, info = ldtools._fa_profile(F[0::2], ldtools._fa_cshift(F[1::2], 0.3))
        if prof is None or abs(float(prof.mean()) + 0.3) > 0.05:
            raise RuntimeError(f"expected -0.30 px, got {None if prof is None else round(float(prof.mean()), 3)} ({info})")
        return f"{prof.mean():+.2f} px for a 0.30 px shift"
    check("field jitter measurement", jitter)
    vsf = lambda call, **a: {"type": "jet" if call.startswith("vs") and not call.startswith("vszip") else "vs", "on": True,
                             "p": {"call": call, "args": a}}
    check("VapourSynth filters: MVTools + clip settings", build(vs_filters_pos="repairs", vs_filters=[
        vsf("mv.Degrain2"), vsf("mvu.Degrain3"), vsf("vsrgtools.contrasharpening", src="group"),
        vsf("vszip.LimitFilter", src="@group"), vsf("std.MaskedMerge", clipb="@prev"),
        # the size tokens, on the built-in resizer (an installed descale plugin wants float input and is not what is tested)
        vsf("resize.Spline36", width="@w", height="@h")]))
    check("resize to 1080 lines, EWA (GPU)", build(size="1080", kernel="ewa_lanczossharp"))

    def dual_detect():                                  # DUAL checkpoints are recognised from the weight names alone
        import numpy as np
        from safetensors.numpy import save_file
        import dualmodel
        z = lambda *sh: np.zeros(sh, np.float32)
        good, other = os.path.join(work, "dual_fake.safetensors"), os.path.join(work, "plain_fake.safetensors")
        tail = {f"tail.{i}.weight": z(8, 8, 3, 3) for i in range(5)}
        layers = {f"groups.{g}.layers.{i}.w": z(1) for g, n in enumerate((4, 3, 3, 6)) for i in range(n)}
        save_file({"stem.weight": z(128, 12, 3, 3), **layers, **tail}, good)
        save_file({"conv.weight": z(8, 3, 3, 3)}, other)
        sp = dualmodel.spec(good)
        if not (dualmodel.is_dual(good) and not dualmodel.is_dual(other) and sp["preset"] == "light" and sp["scale"] == 1):
            raise RuntimeError(f"not recognised: {sp}")
        return f"DUAL {sp['preset']} x{sp['scale']}"
    check("DUAL model detection", dual_detect)

    def any_model():                                    # small models with a known result (the picture itself, or its pixels doubled), one per kind
        import numpy as np
        import onnx
        import vapoursynth as vs
        from onnx import TensorProto as T, helper as h, numpy_helper as nh
        import anymodel
        import blocks
        import nnbackend
        core = vs.core

        def make_net(name, c=3, scale=2, size=(None, None), before=(), after=(), src="x", kind=T.FLOAT, extra=(), outs=(), shape=None):
            n = c * scale * scale
            w = np.zeros((n, c, 3, 3), np.float32)
            for o in range(n):
                w[o, o // (scale * scale), 1, 1] = 1
            mid = [h.make_node("Conv", [src, "w"], ["a"], pads=[1, 1, 1, 1]), h.make_node("Relu", ["a"], ["b"]),
                   h.make_node("DepthToSpace", ["b"], ["c" if after else "y"], blocksize=scale, mode="CRD")]
            io = lambda q, sh, k=kind: h.make_tensor_value_info(q, k, sh)
            g = h.make_graph([*before, *mid, *after], "t", [io("x", shape or [1, c, *size]), *extra],
                             [*outs, io("y", [None] * 4)], [nh.from_array(w, "w"), *CONST])
            f = os.path.join(work, f"selftest_{name}.onnx")
            onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8), f)
            return f
        num = lambda q, v, t=np.float32: nh.from_array(np.array(v, t), q)
        CONST = [num("k255", 255), num("k15", 1.5), num("k0", 0), num("half", 0.5)]
        N = h.make_node
        files = {
            "plain": make_net("2x_plain"),
            "grey": make_net("1x_grey", c=1, scale=1),
            "0..255": make_net("2x_0to255", src="m", before=[N("Greater", ["x", "k15"], ["g"]), N("Cast", ["g"], ["f"], to=T.FLOAT), N("Mul", ["x", "f"], ["m"])]),
            "noise level": make_net("1x_noise", scale=1, src="m", before=[N("Mul", ["sigma", "k0"], ["z"]), N("Add", ["x", "z"], ["m"])],
                                    extra=[h.make_tensor_value_info("sigma", T.FLOAT, [1])]),
            "one size": make_net("2x_256", size=(256, 256)),
            "8-bit, colours last": make_net("2x_u8", kind=T.UINT8, shape=[1, None, None, 3], src="m",
                before=[N("Cast", ["x"], ["f"], to=T.FLOAT), N("Div", ["f", "k255"], ["d"]), N("Transpose", ["d"], ["m"], perm=[0, 3, 1, 2])],
                after=[N("Mul", ["c", "k255"], ["e"]), N("Add", ["e", "half"], ["r"]), N("Clip", ["r", "k0", "k255"], ["q"]), N("Transpose", ["q"], ["t"], perm=[0, 2, 3, 1]),
                       N("Cast", ["t"], ["y"], to=T.UINT8)]),
            "needs its own last result": make_net("1x_memory", scale=1, src="m", before=[N("Add", ["x", "state"], ["m"]), N("Identity", ["m"], ["state_out"])],
                extra=[h.make_tensor_value_info("state", T.FLOAT, [1, 3, None, None])], outs=[h.make_tensor_value_info("state_out", T.FLOAT, [1, 3, None, None])]),
        }
        yy, xx = np.mgrid[0:240, 0:360].astype(np.float32)
        pic = np.stack([0.5 + 0.4 * np.sin(xx / 23 + yy / 41), 0.5 + 0.3 * np.cos(yy / 17), 0.1 + 0.8 * xx / 360])

        def fill(n, f):
            g = f.copy()
            for q in range(3):
                np.copyto(np.asarray(g[q]), pic[q])
            return g
        clip = core.std.BlankClip(format=vs.RGBS, width=360, height=240, length=2)
        clip = core.std.ModifyFrame(clip, clip, fill)
        wrong = []
        nnbackend.set_backend("tensorrt")                # (the best this PC has when TensorRT is not there)
        backend = nnbackend.backend()
        for kind, f in files.items():
            sp = anymodel.spec(f)
            if kind == "needs its own last result":
                if not sp["problem"]:
                    wrong.append(f"{kind}: not refused")
                server.m_ai_model_delete({"path": f})
                continue
            want = {"plain": sp["scale"] == 2, "grey": sp["colour"] == "gray", "0..255": sp["range"] == "255", "noise level": sp["noise"], "one size": tuple(sp["fixed"] or ()) == (256, 256),
                    "8-bit, colours last": sp["scale"] == 2}[kind]
            if sp["problem"] or not want:
                wrong.append(f"{kind}: {sp['problem'] or 'read wrongly'}")
                continue
            s = sp["scale"]
            out = blocks.run_ai(clip, {"backend": backend}, {"args": {"model": f}, "engine": {"precision": "fp32", "opt_level": 0, "shape": "static"}}, {}).get_frame(1)
            got, ref = np.stack([np.asarray(out[q]) for q in range(3)]), pic.repeat(s, 1).repeat(s, 2)
            d = float(np.abs(got - ref).mean() * 255) if got.shape == ref.shape else 999
            if d > 1:
                wrong.append(f"{kind}: {d:.1f} levels off")
            server.m_ai_model_delete({"path": f})
        # every model is a node of its own: a group of an older project, split into nodes, has to give the same picture to the last bit
        import vsgraph
        two = [make_net("1x_node_a", scale=1), make_net("2x_node_b")]
        item = [{"type": "ai", "on": True, "label": os.path.basename(f), "p": {"call": "ai.model", "args": {"model": f, "strength": "1", "colour_fix": "off"},
                 "engine": {"precision": "fp32", "opt_level": 0, "shape": "static"}}} for f in two]
        yuv = core.resize.Bicubic(clip, format=vs.YUV420P10, matrix=6)
        node = lambda i, *fl, **k: {"id": i, "after": "halos", "pos": "after_halos", "on": True, "ranges": [], "filters": list(fl), **k}

        def run(*nodes):
            fr = vsgraph.vs_filters(yuv, {"backend": backend, "vs_groups": list(nodes)}, "after_halos").get_frame(1)
            return [np.asarray(fr[q]).copy() for q in range(3)]
        same = lambda a, b: all(p.shape == q.shape and np.array_equal(p, q) for p, q in zip(a, b))
        group = run(node("g", *item))
        if not same(group, run(node("g", item[0], **{"from": "g"}), node("g-1", item[1], **{"from": "g"}))):
            wrong.append("a group split into nodes gives another picture")
        if not same(group, run(node("a", item[0]), node("b", item[1]))):
            wrong.append("two model nodes in a row lose colour between them")
        if same(group, run(node("a", item[0]))):
            wrong.append("the node check compares nothing")
        for f in two:
            server.m_ai_model_delete({"path": f})
        if wrong:
            raise RuntimeError("; ".join(wrong))
        return f"{len(files) - 1} kinds give the right picture, 1 is refused in words; nodes = the old group"

    check("AI models of many kinds", any_model)

    def precisions():                                   # the options of the model library: exact rewrites, honest names, right numbers
        import numpy as np
        import onnx
        import vapoursynth as vs
        from onnx import TensorProto as T, helper as h, numpy_helper as nh
        import blocks
        import engines
        import enginetest
        import mixes
        import nnbackend
        rng = np.random.default_rng(3)
        W = 48                                          # 48 x 48 pixels: sums over 2304 values
        num = lambda q, v, t=np.float32: nh.from_array(np.asarray(v, t), q)
        eye = np.zeros((16, 3, 3, 3), np.float32)
        for o in range(16):
            eye[o, o % 3, 1, 1] = 1 + o / 40
        N = h.make_node
        nodes = [N("Conv", ["x", "w1"], ["a0"], pads=[1] * 4, name="first"), N("Clip", ["a0", "k0", ""], ["a"], name="low"),
                 N("Reshape", ["a", "flat"], ["f"], name="flat"), N("ReduceL2", ["f"], ["n0"], axes=[2], keepdims=1, name="norm"), N("Clip", ["n0", "eps", ""], ["n1"], name="floor"),
                 N("Div", ["f", "n1"], ["q"], name="unit"), N("Transpose", ["q"], ["qt"], perm=[0, 2, 1], name="turn"),
                 N("MatMul", ["q", "qt"], ["m"], name="long_product"), N("Softmax", ["m"], ["p"], axis=-1, name="weights"), N("MatMul", ["p", "f"], ["r"], name="mix"),
                 N("Reshape", ["r", "square"], ["r2"], name="square"), N("Mul", ["r2", "tenth"], ["r3"], name="less"), N("Add", ["a", "r3"], ["s0"], name="sum"),
                 *[n for i in range(4) for n in (N("Conv", [f"s{i}", f"wb{i}"], [f"b{i}"], pads=[1] * 4, name=f"block{i}"), N("Relu", [f"b{i}"], [f"d{i}"], name=f"act{i}"),
                                                 N("Add", [f"s{i}", f"d{i}"], [f"s{i + 1}"], name=f"sum{i}"))],
                 N("ConvTranspose", ["s4", "up"], ["u"], strides=[2, 2], pads=[1] * 4, name="up"), N("Relu", ["u"], ["v"], name="act"),
                 N("Conv", ["v", "w2"], ["y0"], pads=[1] * 4, name="last"), N("Clip", ["y0", "", "k1"], ["y"], name="high")]
        out = np.zeros((3, 16, 3, 3), np.float32)
        for o in range(3):
            out[o, o::3, 1, 1] = 0.13
        consts = [num("w1", eye), num("w2", out + rng.normal(0, 0.002, out.shape)), num("up", rng.uniform(0, 0.03, (16, 16, 4, 4)) + np.eye(16)[:, :, None, None] * 0.2),
                  *[num(f"wb{i}", rng.normal(0, 0.01, (16, 16, 3, 3))) for i in range(4)], num("k0", 0), num("k1", 1), num("eps", 1e-12), num("tenth", 0.1), num("flat", [1, 16, W * W], np.int64), num("square", [1, 16, W, W], np.int64)]
        g = h.make_graph(nodes, "t", [h.make_tensor_value_info("x", T.FLOAT, [1, 3, W, W])], [h.make_tensor_value_info("y", T.FLOAT, [1, 3, 2 * W, 2 * W])], consts)
        path = os.path.join(work, "selftest_2x_options.onnx")
        onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
        wrong = []
        # 1. what is rewritten for TensorRT gives the same numbers (on the processor)
        import onnxruntime as ort
        x = rng.uniform(0, 1, (1, 3, W, W)).astype(np.float32)
        run = lambda m: ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        ref = run(onnx.load(path))
        base, P = mixes.plan(onnx.load(path))
        left = [n.op_type for n in base.graph.node if n.op_type == "ConvTranspose" or n.op_type == "Clip"]
        d = float(np.abs(run(base) - ref).max()) * 255
        if d > 0.01 or left:
            wrong.append(f"the rewritten layers are {d:.3f} levels off, left as they were: {left}")
        if not {"norm", "long_product"} <= set(P["long"]) or not P["tail"] or not P["sums"] or P["long"] & P["tail"]:
            wrong.append(f"the layers are read wrongly: {P}")
        for k in mixes.MIXES:
            m, _ = mixes.convert(onnx.load(path), "fp16", k)
            d = float(np.abs(run(m) - ref).max()) * 255
            if not d < 1:
                wrong.append(f"{k}: {d:.2f} levels off on the processor")
        # 2. an engine's file name says which option it is
        ids = [o[0] for o in mixes.OPTIONS]
        for i in ids:
            if mixes.option_of(dict(blocks.ai_engine(path, mixes.SETTINGS[i]), args="")) != i:
                wrong.append(f"the settings of {i} are read back as another option")
        nnbackend.set_backend("tensorrt")
        if nnbackend.backend() != "tensorrt" or not nnbackend.tensorrt_available():
            if wrong:
                raise RuntimeError("; ".join(wrong))
            return "rewritten layers exact (no TensorRT here: nothing to measure)"
        names = {i: engines.expected(path, blocks.ai_engine(path, mixes.SETTINGS[i]), (1, 3, W, W)) for i in ids}
        for i, n in names.items():
            p = engines.parse(n)
            if not p or not p["now"] or mixes.option_of(dict(engines.settings_of(p, path), args="")) != i:
                wrong.append(f"the engine {n} is not read as {i}")
        if len(set(names.values())) != len(ids):
            wrong.append("two options share an engine file")
        # 3. measured: every option is built and close to the original, and the list is what the window needs
        try:
            o = enginetest.measure(path, None, blocks.ai_engine, w=W, h=W)
            rows = {r["id"]: r for r in o["options"]}
            if list(rows) != ids:
                wrong.append(f"options listed: {list(rows)}")
            for i, r in rows.items():
                if r.get("error") or not r.get("fps") or not r["built"] or r.get("mean") is None or r["mean"] > 2:
                    wrong.append(f"{i}: {r}")
            if not wrong and not (rows["exact"]["mean"] == 0 and rows["fine"]["mean"] < rows["fast"]["mean"] and o["suggested"]):
                wrong.append(f"the numbers do not fit: {[(i, r['mean']) for i, r in rows.items()]}")
            clip = vs.core.std.BlankClip(format=vs.RGBS, width=W, height=W, length=2, color=[0.2, 0.5, 0.7])
            got = np.asarray(blocks.run_ai(clip, {"backend": "tensorrt"}, {"args": {"model": path}, "engine": mixes.SETTINGS["fine"]}, {}).get_frame(1)[0])
            if got.shape != (2 * W, 2 * W) or not np.isfinite(got).all() or enginetest.listing(path, mixes.SETTINGS["fine"], W, W, blocks.ai_engine)["chosen"] != "fine":
                wrong.append("the chosen option does not run in the chain")
        finally:
            server.m_ai_model_delete({"path": path})
        rest = [f for f in os.listdir(engines.ENGINE_DIR) if "selftest_2x_options" in f]
        if rest:
            wrong.append(f"left behind: {rest}")
        if wrong:
            raise RuntimeError("; ".join(wrong))
        return "rewritten layers exact; " + ", ".join(f"{r['name']} {r['mean']:.3f}" for r in o["options"]) + " levels"

    check("precision options of a model", precisions)

    print("5. Export")

    def export(path, out_name, **kw):
        _, s2 = job_for(path, **kw)
        job = server.make_job(s2, 0)
        job["output"] = os.path.join(work, "out", out_name)
        log = []
        runner.JobRunner(lambda m, *a: log.append(m) if m else None).run(job)
        out = job["output"] if not out_name.endswith(".png") else os.path.splitext(job["output"])[0] + ".png"
        if not os.path.isfile(out) or os.path.getsize(out) < 1000:
            raise RuntimeError("no output: " + " | ".join(log[-3:]))
        sync = [l for l in log if l.startswith("Audio sync")]
        return f"{os.path.getsize(out) // 1024} KB" + (f", {sync[0]}" if sync else "")
    check("export NTSC -> MKV (cleanup + Universal)", lambda: export(ntsc, "ntsc_out.mkv", ai_model="precise", crawl="normal",
                                                                     rainbow="normal", stab="ustab"))
    check("export progressive (frame rate kept)", lambda: export(prog, "progressive_out.mkv", ai_model="off"))

    def own_ivtc():                                    # Repair -> VapourSynth filters "instead of the app's IVTC"
        r = export(ntsc, "own_ivtc_out.mkv", ai_model="off", mode="vfr", vs_filters_pos="ivtc",
                   vs_filters=[{"type": "vs", "on": True, "p": {"call": "vivtc.VFM", "args": {"order": "1"}}},
                               {"type": "vs", "on": True, "p": {"call": "vivtc.VDecimate", "args": {}}}])
        fr = runner._run([runner.TOOLS["ffprobe"], "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                          "-of", "csv=p=0", os.path.join(work, "out", "own_ivtc_out.mkv")]).stdout.strip()
        if fr not in ("24000/1001", "2997/125"):
            raise RuntimeError(f"frame rate {fr}, expected 23.976")
        return f"{r}, {fr} fps"
    check("export with your own IVTC (vivtc VFM + VDecimate)", own_ivtc)
    check("export image -> PNG", lambda: export(png, "still_out.png", ai_model="precise", crawl="normal", rainbow="normal"))
    check("export odd-sized image -> PNG", lambda: export(odd, "odd_out.png", ai_model="precise", crawl="normal", rainbow="normal"))

    def safe_output():                                 # an export never lands on its own source, nor two episodes on one file
        import shutil
        d = os.path.join(work, "same")
        os.makedirs(d, exist_ok=True)
        src = shutil.copy(png, os.path.join(d, "still.png"))
        before = open(src, "rb").read()
        _, s2 = job_for(src, ai_model="off")
        s2["out_dir"] = d
        out = runner.JobRunner(lambda *a: None).run(server.make_job(s2, 0))
        if open(src, "rb").read() != before or os.path.samefile(out, src):
            raise RuntimeError("the source file was overwritten")
        _, s3 = job_for(ntsc, ai_model="off")
        s3.update(episodes=[[0, 40], [40, 80]], name="same")
        names = [server.make_job(s3, k)["output"] for k in (0, 1)]
        if names[0] == names[1]:
            raise RuntimeError(f"two episodes share {names[0]}")
        return ", ".join(os.path.basename(n) for n in (out, *names))
    check("export never overwrites the source or another episode", safe_output)

    def before_export():                               # the check before jobs go into the queue
        d = os.path.join(work, "check")
        os.makedirs(d, exist_ok=True)
        _, s2 = job_for(ntsc, ai_model="off")
        s2.update(episodes=[[0, 40], [40, 80], [80, 100]], selected=[0, 1, 2], name="E{n}", out_dir=d)
        open(os.path.join(d, "E1.mkv"), "wb").close()
        r = server.m_export_check({"states": [s2], "taken": [os.path.join(d, "E2.mkv")]})
        got = [(x["status"], x["alt"]) for x in r["rows"]]
        if got != [("exists", "E1 (2)"), ("queued", "E2 (2)"), ("new", "E3")] or not r["drives"]:
            raise RuntimeError(str(got))
        name = os.path.basename(server.make_job(dict(s2, out_names={"0": "E1 (2)"}), 0)["output"])
        if name != "E1 (2).mkv":
            raise RuntimeError(f"Keep both gave {name}")
        return "existing, queued and new files told apart"
    check("check before export", before_export)

    def import_beside_export():                        # a disc title can be imported while the queue runs, and its Stop ends only the import
        import threading
        import time
        got, real, real_run = [], server.emit, runner.JobRunner
        free = threading.Event()

        def hold(r):                                   # a task that runs until it is stopped or released
            r.log(None, 1, 4)
            while not free.wait(0.01):
                r._check()
            return "done"

        class Fake(real_run):
            def import_title(self, *a):
                return hold(self)
        server.emit, runner.JobRunner = got.append, Fake
        title = {"path": "x", "title": 1}

        def wait(fn, what):
            t0 = time.time()
            while not fn():
                if time.time() - t0 > 10:
                    raise RuntimeError(f"{what}: {got}")
                time.sleep(0.01)
        try:
            server.TASKS.start("export", hold, "process")
            server.m_import(title, "import")
            wait(lambda: {"event": "import", "busy": True, "cur": 1, "tot": 4} in got, "the import did not run beside the export")
            server.m_import(title, "second")
            if not any(m.get("id") == "second" and "error" in m for m in got):
                raise RuntimeError("two imports ran at the same time")
            if {"event": "busy", "busy": True, "what": "process"} not in got:
                raise RuntimeError(f"the window is not told what runs: {got}")
            server.m_cancel({"what": "import"})
            wait(lambda: not server.IMPORTS.busy(), "Stop import did not end it")
            if not server.TASKS.busy():
                raise RuntimeError("Stop import also ended the export")
            server.m_import(title, "again")
            server.m_cancel({})
            wait(lambda: not server.TASKS.busy(), "Stop did not end the export")
            if not server.IMPORTS.busy():
                raise RuntimeError("Stop also ended the import")
            free.set()
            wait(lambda: {"id": "again", "result": "done"} in got, "the import did not finish")
        finally:
            free.set()
            server.emit, runner.JobRunner = real, real_run
        return "runs beside it, each with its own Stop"
    check("import a disc title during an export", import_beside_export)

    def stops():                                       # Stop pressed between two steps ends the export (it ran on)
        for at in ("filtering + encoding", "Frame count check"):
            _, s2 = job_for(ntsc, ai_model="off")
            job = server.make_job(s2, 0)
            job["output"] = os.path.join(work, "out", "stopped.mkv")
            if os.path.exists(job["output"]):
                os.remove(job["output"])
            r = runner.JobRunner(lambda m, *a: r.cancel() if m and at in str(m) else None)
            try:
                r.run(job)
            except runner.Cancelled:
                if os.path.exists(job["output"]):
                    raise RuntimeError("a stopped export left a file") from None
                continue
            raise RuntimeError(f"Stop at '{at}' was ignored")
    check("Stop between two export steps", stops)

    def broken_encoder():                              # the sound is cut in a second thread: a failed encode says why and leaves nothing running
        import encoding
        import threading
        real, (_, s2) = encoding.video_args, job_for(ntsc, ai_model="off")
        job = server.make_job(s2, 0)
        job["output"] = os.path.join(work, "out", "broken.mkv")
        encoding.video_args = lambda j: ["-c:v", "ffv1", "-level", "nonsense"]
        r = runner.JobRunner(lambda *a: None)
        try:
            r.run(job)
        except RuntimeError as e:
            if "Encoding failed" not in str(e):
                raise
        else:
            raise RuntimeError("a broken encoder was not noticed")
        finally:
            encoding.video_args = real
        time.sleep(0.5)
        if [p for p in r.proc if p.poll() is None] or [t for t in threading.enumerate() if "_cut_sound" in repr(getattr(t, "_target", ""))]:
            raise RuntimeError("something is still running")
        return "error shown, nothing left running"
    check("a failing encoder", broken_encoder)

    print("6. Bugs that must not come back")

    def shapes():                                      # the shape a file is shown in (only DVD sizes are 4:3 / 16:9 by rule)
        want = [((1920, 800, None), 2.4), ((1080, 1080, None), 1), ((1280, 720, None), 16 / 9), ((1440, 1080, "4:3"), 4 / 3), ((720, 480, "4:3"), 4 / 3),
                ((720, 480, "16:9"), 16 / 9), ((720, 480, None), 4 / 3), ((720, 576, "64:45"), 4 / 3), ((3840, 1600, "12:5"), 2.4)]
        bad = [(v, round(runner.display_shape(dict(width=v[0], height=v[1], display_aspect_ratio=v[2])), 3)) for v, a in want
               if abs(runner.display_shape(dict(width=v[0], height=v[1], display_aspect_ratio=v[2])) - a) > 0.02]
        if bad:
            raise RuntimeError(f"wrong shapes: {bad}")
        return f"{len(want)} sizes"
    check("shape of files that are not DVDs", shapes)

    def library_again():                               # adding an own filter broke the filter library until the app was restarted
        import blocks
        import shutil
        d, real = os.path.join(work, "mine"), blocks.my_dir
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(os.path.join(d, "plugins"), exist_ok=True)
        src = os.path.join(work, "selftest_filter.py")
        with open(src, "w", encoding="utf-8") as f:
            f.write("def selftest_same(clip):\n    return clip\n")
        blocks.my_dir = lambda: d
        try:
            a = server.m_block_library({})
            added = server.m_my_filter_add({"paths": [src]})["added"]
            b = server.m_block_library({})
        finally:
            blocks.my_dir = real
            server._LIBRARY = {}
        if added != ["selftest_filter.py"] or not a or "selftest_same" in str(a["my"]) or "selftest_same" not in str(b["my"]):
            raise RuntimeError(f"added {added}, library {len(a or ())} -> {len(b or ())} parts")
        return "read again"
    check("filter library after adding a filter", library_again)

    def too_short():                                   # a few frames only: a sentence, not "Trim: invalid last frame"
        _, s2 = job_for(prog, ai_model="off", stab="chain", episodes=[[0, 3]])
        try:
            vsgraph.build(server.make_job(s2, 0)).get_frame(0)
        except ValueError as e:
            if "too short" not in str(e) and "only" not in str(e):
                raise
            return "says so"
        return "works"
    check("an episode of 3 frames", too_short)

    def engine_dies():                                 # an engine that crashed left its encoder running: it held the work file, every later export failed
        code = ("import os, subprocess, sys; sys.path.insert(0, sys.argv[1]); import runner\n"
                "p = subprocess.Popen([runner.TOOLS['ffmpeg'], '-v', 'error', '-re', '-f', 'lavfi', '-i', 'testsrc', '-t', '60', '-f', 'null', '-'])\n"
                "runner.end_with_engine(p); print(p.pid, flush=True); os.kill(os.getpid(), 9)")
        r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "core")], capture_output=True, text=True, timeout=60)
        if not r.stdout.strip().isdigit():
            raise RuntimeError(f"the test engine did not start: {r.stderr[-200:]}")
        pid = int(r.stdout)
        for _ in range(20):
            if str(pid) not in subprocess.run(["tasklist", "/fi", f"PID eq {pid}", "/nh"], capture_output=True, text=True).stdout:
                return "its encoder ended too"
            time.sleep(0.25)
        raise RuntimeError("the encoder ran on after the engine was gone")
    check("the engine crashes during an export", engine_dies)

    def gone_file():                                   # a moved file said "No video stream found"
        try:
            runner.probe(os.path.join(work, "not there.mkv"))
        except RuntimeError as e:
            if "not there any more" in str(e):
                return "says so"
            raise
        raise RuntimeError("a missing file was opened")
    check("a file that was moved", gone_file)

    bad = [n for n, ok in RESULTS if not ok]
    opt = [n for n in bad if "optional" in n]
    print(f"\n{len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed" + (f" - failed: {', '.join(bad)}" if bad else ""))
    return 0 if len(bad) == len(opt) else 1


if __name__ == "__main__":
    sys.exit(main())
