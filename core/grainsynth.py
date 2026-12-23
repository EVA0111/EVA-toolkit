"""Film grain, added as the last step (Filter library -> Film grain).

The model is GrainSynth by bendel (github.com/bendelmusic/misc, release "filter"): about 500 numbers fitted to the grain of real film
scans. White noise goes through a small filter (how coarse the grain is), gets cloudier and thinner patches (real grain clumps) and an
amount that follows the brightness of the picture; colour grain has its own, coarser filter. The two weight files are bendel's; this
code is written for EVA toolkit and gives the same grain as the original for the same seed (tools/selftest.py checks the parts).

Different from the original: the picture itself never goes to RGB and back. Only the grain is worked out there and added to the picture,
so nothing else changes - no softer colour on 4:2:0, no lost bright whites. Works on NVIDIA and AMD (ROCm); without either on the
processor, slower. Frame n always gets the noise of seed + n: the same picture on every preview, seek and export."""
import os
import threading

import numpy as np
import vapoursynth as vs

import paths

core = vs.core
MODELS = {"harsh": paths.model(os.path.join("grain", "mega_v1.pth")), "soft": paths.model(os.path.join("grain", "real_v5.pth"))}
_NETS = {}
_LOCK = threading.Lock()
KR, KG, KB = 0.2126, 0.7152, 0.0722                      # the grain is described in BT.709 terms, whatever the picture is


def available(model="soft"):
    return os.path.isfile(MODELS[model])


def _load(model):
    if model not in _NETS:
        import torch
        import torch.nn.functional as F
        if not available(model):
            raise RuntimeError(f"the grain model is missing: {MODELS[model]}")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sd = torch.load(MODELS[model], map_location="cpu", weights_only=True)["state_dict"]
        unit = lambda k: k / k.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, *[1] * (k.ndim - 1))
        _NETS[model] = {k: v.to(dev) for k, v in dict(
            amount=F.softplus(sd["sigma_lut.raw"]),                    # 3 (Y, B-Y, R-Y) x brightness steps
            luma=unit(sd["k_luma.weight"]), chroma=unit(sd["k_chroma.weight"]), mix=unit(sd["chroma_mix"]),
            clump=sd["clump_blur.weights"], clump_amount=sd["clump_amount"]).items()} | {"dev": dev}
    return _NETS[model]


def _noise(net, h, w, seed):
    """the grain at strength 1 in every brightness: 1 x 3 (Y, B-Y, R-Y) x h x w, before the amount"""
    import torch
    import torch.nn.functional as F
    dev = net["dev"]
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    z = torch.randn(1, 3, h, w, device=dev, generator=gen)
    u = torch.randn(1, 1, h, w, device=dev, generator=gen)

    def shape(x, k):
        r = k.shape[-1] // 2
        return F.conv2d(F.pad(x, (r,) * 4, mode="reflect"), k, groups=x.shape[1])
    n = torch.cat([shape(z[:, :1], net["luma"]), torch.einsum("ij,bjhw->bihw", net["mix"], shape(z[:, 1:], net["chroma"]))], 1)
    cloud = 0
    for i, wt in enumerate(net["clump"]):
        s = 2 ** i
        if s > min(h, w):
            break
        cloud = cloud + wt * (u if i == 0 else s * F.interpolate(F.avg_pool2d(u, s, s, ceil_mode=True), size=(h, w), mode="bilinear", align_corners=False))
    cloud = cloud / cloud.std().clamp_min(1e-6)
    a = net["clump_amount"]
    return n * torch.exp(a * cloud - a * a)


def _to_yuv(matrix):
    """3 x 3: the grain's (Y, B-Y, R-Y) in BT.709 terms -> Y, Cb, Cr of the picture's own matrix, 0-1 / +-0.5"""
    rgb = np.array([[1, 0, 1], [1, -KB / KG, -KR / KG], [1, 1, 0]])                # R, G, B of (y, b-y, r-y)
    kr, kb = (KR, KB) if matrix == 1 else (0.299, 0.114)
    y = np.array([kr, 1 - kr - kb, kb])
    return np.stack([y, (np.array([0, 0, 1]) - y) / (2 * (1 - kb)), (np.array([1, 0, 0]) - y) / (2 * (1 - kr))]) @ rgb


def grain(clip, strength=1.0, model="soft", seed=0):
    """clip: YUV or grey, 8-16 bit integer, limited range. Returns the same format. strength 1 = as fitted; only the amount changes with it."""
    import torch
    import torch.nn.functional as F
    f = clip.format
    if f.color_family not in (vs.YUV, vs.GRAY) or f.sample_type != vs.INTEGER:
        raise ValueError(f"film grain works on 8-16 bit YUV, not {f.name}")
    strength = float(strength)
    if strength <= 0:
        return clip
    net = _load(model)
    dev, sw, sh = net["dev"], f.subsampling_w, f.subsampling_h
    unit, peak = 1 << (f.bits_per_sample - 8), (1 << f.bits_per_sample) - 1
    steps = net["amount"].shape[1]
    lum = dict(clip.get_frame(0).props).get("_Matrix", 2)
    M = torch.tensor(_to_yuv(1 if lum == 1 or (lum == 2 and clip.height >= 720) else 6), dtype=torch.float32, device=dev)
    # colour at half size: what a bilinear resize of the full-size grain gives, at the DVD / HD position (left, between two lines)
    kx = torch.tensor([.25, .5, .25] if sw else [1.], device=dev)
    ky = torch.tensor([.125, .375, .375, .125] if sh else [1.], device=dev)
    small = (ky[:, None] * kx[None]).expand(2, 1, -1, -1)

    def proc(n, f):
        out = f.copy()
        src = [np.asarray(f[p]) for p in range(f.format.num_planes)]
        with _LOCK, torch.inference_mode():
            y = torch.from_numpy(src[0].astype(np.float32)).to(dev)[None, None]
            t = ((y / unit - 16) / 219).clamp(0, 1) * (steps - 1)
            i = t.floor().long().clamp(0, steps - 2)
            t = t - i
            amount = torch.cat([a[i] * (1 - t) + a[i + 1] * t for a in net["amount"]], 1)
            g = torch.einsum("ij,bjhw->bihw", M, amount * _noise(net, y.shape[2], y.shape[3], seed + n)) * strength
            # never past black and white - except where the picture itself already is
            lo, hi = y.clamp(max=16 * unit), y.clamp(min=235 * unit)
            res = [torch.maximum(torch.minimum(y + g[:, :1] * 219 * unit, hi), lo)[0, 0]]
            if len(src) > 1:
                c = torch.from_numpy(np.stack(src[1:]).astype(np.float32)).to(dev)
                d = g[:, 1:] * 224 * unit
                if sw or sh:
                    d = F.conv2d(F.pad(d, (sw, sw, sh, sh), mode="replicate"), small, stride=(1 << sh, 1 << sw), groups=2)[..., :c.shape[1], :c.shape[2]]
                res += list(c + d[0])
            res = [r.round_().clamp_(0, peak).cpu().numpy() for r in res]
        for p, r in enumerate(res):
            np.copyto(np.asarray(out[p]), r.astype(src[p].dtype))
        return out
    return core.std.ModifyFrame(clip, clips=clip, selector=proc)
