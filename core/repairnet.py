"""RepairNet in the app: halos / ringing / echoes + colour bleed in ONE pass, in place of HaloNet + ChromaNet.
(v3, 2026-12-22: models/repairnet_core.py RepairNet3, trained by models/repairnet3_train.py; v1 weights still load, they
are told apart by the number of inputs.)

MPEG damage is BlockNet's job, RepairNet leaves it alone: BlockNet (MPEG repair step) -> ... -> colour shift -> RepairNet
(halos + tertiary lines + bleed, dials).
Measured v1 -> v3: fine detail kept on a clean picture 98.8 / 74.0 / 95.1 -> 99.9 / 99.1 / 98.8 % (anime / cartoon / live
action), colour bleed removed 37 / 33 / 27 -> 48 / 46 / 45 %, fine texture kept on six real discs 80-93 -> 93-99.6 %, third
line beside the outlines of a badly affected disc (-2.1 % on the disc) -1.6 -> -1.2 %, drawn screentones kept 98.5 -> 98.9 %.
Its luma goes through halonet._guard (ink-line cores keep their darkness, small highlights their brightness).

Dials: halo 0..1 (0 = leave halos), bleed 0..1 (0 = leave the colour smear). Input: any YUV clip; output YUV444P16
(what the colour step hands on)."""
import os
import sys
import threading
from collections import OrderedDict

import numpy as np
import vapoursynth as vs

import nnbackend
import paths  # noqa: E402

core = vs.core
MODEL = paths.model("repairnet.pt")
# "detail" = v3; "smooth" = v1, the RepairNet of the releases up to v0.46: it was trained on compressed pictures too, so it also smooths MPEG
# blocks and mosquito noise (and with them some grain and fine detail). The user picks one in the Halos / Colour alignment step
MODELS = {"detail": MODEL, "smooth": paths.model("repairnet_v1.pt")}
_NETS = {}
_LOCK = threading.Lock()
# All GPU work on ONE thread: PyTorch makes a cuDNN handle per thread on its first GPU call (0.3-1.3 s each), and
# VapourSynth hands frames to up to 24 threads - the warm-up alone made the first ~30 frames run at 2.6 fps.
_GPU = None


def _gpu():
    global _GPU
    if _GPU is None:
        from concurrent.futures import ThreadPoolExecutor
        _GPU = ThreadPoolExecutor(1, thread_name_prefix="repairnet-gpu")
    return _GPU


def available(model="detail"):
    if not os.path.isfile(MODELS[model]) or not (paths.PACKAGED or os.path.isfile(os.path.join(paths.MODELS, "repairnet_core.py"))):
        return False
    try:
        import torch  # noqa: F401
        return True
    except Exception:                                    # noqa: BLE001
        return False


def _net(model="detail"):
    if model not in _NETS:
        import torch
        if paths.MODELS not in sys.path:
            sys.path.insert(0, paths.MODELS)
        from repairnet_core import RepairNet, RepairNet3
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sd = torch.load(MODELS[model], map_location="cpu", weights_only=True)
        net = RepairNet3() if sd["inp.weight"].shape[1] == 14 else RepairNet()
        net.load_state_dict(sd)
        net = net.to(dev).eval()
        if dev.type == "cuda":
            net = net.half()
        _NETS[model] = (net, dev)
    return _NETS[model]


def _full_colour(model="detail"):
    """True for v3 weights (RepairNet3: colour folded 2x2 into 8 input channels instead of 2 planes at half size)"""
    return hasattr(_net(model)[0], "full_colour")


def repairnet(clip, halo=1.0, bleed=1.0, model="detail"):
    import torch
    import halonet
    halo, bleed = float(max(0.0, min(1.0, halo))), float(max(0.0, min(1.0, bleed)))
    c = core.resize.Point(clip, format=vs.YUV444P16) if clip.format.id != vs.YUV444P16 else clip
    W, H = c.width, c.height
    Hp, Wp = -(-H // 16) * 16, -(-W // 16) * 16                  # the U-Net needs multiples of 16
    yf = core.std.ShufflePlanes(c, 0, vs.GRAY)
    uf, vf = core.std.ShufflePlanes(c, 1, vs.GRAY), core.std.ShufflePlanes(c, 2, vs.GRAY)
    k = 1 if _full_colour(model) else 2                               # v3: colour at full resolution; v1: at the DVD's own 4:2:0
    if k == 2:                                                   # (training averaged 2x2)
        uf, vf = (core.resize.Bilinear(p, W // 2, H // 2) for p in (uf, vf))
    cache, clock, busy = OrderedDict(), threading.Lock(), {}

    def run(n, fy, fu, fv):
        # Y, U and V are asked for in parallel: the first request runs the network, the others wait for its result
        with clock:
            if n in cache:
                return cache[n]
            ev = busy.get(n)
            mine = ev is None
            if mine:
                ev = busy[n] = threading.Event()
        if not mine:
            ev.wait()
            with clock:
                if n in cache:
                    return cache[n]
            return run(n, fy, fu, fv)
        try:
            ay, au, av = (np.asarray(fr[0]).astype(np.int32) for fr in (fy, fu, fv))

            def work():
                net, dev = _net(model)
                net_ = nnbackend.wrap("repairnet" if model == "detail" else "repairnet_v1", net, MODELS[model])
                dt = torch.float16 if dev.type == "cuda" else torch.float32
                g = lambda a: torch.from_numpy(a).to(dev).float() / 256
                with torch.no_grad():
                    y = (g(ay) - 16) / 219
                    uv = (torch.stack([g(au), g(av)]) - 128) / 224
                    if (Hp, Wp) != (H, W):
                        y = torch.nn.functional.pad(y[None, None], (0, Wp - W, 0, Hp - H), mode="reflect")[0, 0]
                        uv = torch.nn.functional.pad(uv[None], (0, Wp // k - uv.shape[2], 0, Hp // k - uv.shape[1]), mode="reflect")[0]
                    ty = y[None, None]
                    oy, oc = net_(ty.to(dt), uv[None].to(dt), torch.tensor([[halo, bleed]], device=dev, dtype=dt))
                    oy = halonet._guard(ty, oy.float().clamp(-0.1, 1.1))[0, 0, :H, :W] * 219 + 16
                    oc = oc.float()[0, :, :H // k, :W // k] * 224 + 128
                    q = lambda a: (a * 256).round().clamp(0, 65535).to(torch.int32).cpu().numpy().astype(np.uint16)
                    return q(oy), q(oc[0]), q(oc[1])
            res = _gpu().submit(work).result()
            with clock:
                cache[n] = res
                while len(cache) > 24:
                    cache.popitem(last=False)
            return res
        finally:
            with clock:
                busy.pop(n, None)
            ev.set()

    def plane(i, base):
        def sel(n, f):                                     # f: [base frame, Y, U, V] (base = the plane's own size)
            out = f[0].copy()
            np.copyto(np.asarray(out[0]), run(n, f[1], f[2], f[3])[i])
            return out
        return core.std.ModifyFrame(base, clips=[base, yf, uf, vf], selector=sel)

    yo = plane(0, yf)
    uo, vo = plane(1, uf), plane(2, vf)
    if k == 2:                                                   # back to 4:4:4 for the rest of the chain
        uo, vo = (core.resize.Spline36(p, W, H) for p in (uo, vo))
    out = core.std.ShufflePlanes([yo, uo, vo], [0, 0, 0], vs.YUV)
    return core.std.CopyFrameProps(out, c)
