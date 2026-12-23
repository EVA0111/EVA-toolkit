"""StillLock in the app: long memory for still areas. Fine detail is averaged over many frames where nothing really
changes; any real change resets it. Stateful: frames are computed in order (n waits briefly for n-1), cuts reset it, a
seek warms it up over the frames before it.
Input / output: YUV, limited range, any subsampling; returns the clip's format."""
import math
import threading

import numpy as np
import torch
import torch.nn.functional as F
import vapoursynth as vs

core = vs.core
WARM = 12                          # still-lock warm-up after a seek
CUT = 0.08                         # mean luma change (0..1, 1/8 size) that counts as a scene cut
WAIT_S = 20.0
_LOCK = threading.Lock()


def _gauss(s, dev, dt):
    r = int(math.ceil(3 * s))
    x = torch.arange(-r, r + 1, device=dev, dtype=dt)
    k = torch.exp(-x * x / (2 * s * s)); return k / k.sum(), r


def blur(x, s=1.5):
    """separable Gaussian, reflect padding, per channel"""
    k, r = _gauss(s, x.device, x.dtype)
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


class StillLock:
    """long memory for still areas (the prototype that won the Courage rug comparison): the picture is split into a
    blurred base and fine detail; where the base has not really changed, the detail is a running mean (then a long
    EMA, keep) of its history; any real change nearby resets it. Stateful, one clip / shot at a time; call reset() at
    cuts and seeks. Works on [B,3,H,W] (all channels; the change test uses every channel)."""
    def __init__(self, s=1.5, thr=1.0 / 255, keep=0.97, anchor=False, fade=False, chroma=False):
        # anchor: the change test compares with the running MEAN of the locked area (not a fast-following copy), so a
        # slow drift (camera creeping < 0.5 px per frame) adds up and resets the lock, while zero-mean shimmer does not
        # fade: a fade in / out scales the picture; the memory is scaled by the local brightness ratio first, so the
        # lock holds through fades instead of resetting everywhere (the letters boiled during Courage's fade from black)
        self.s, self.thr, self.keep, self.anchor, self.fade = s, thr, keep, anchor, fade
        self.chroma = chroma          # also lock the colour planes (leftover rainbows), still judged by the luma test
        self.reset()

    def reset(self):
        self.base = self.det = self.age = None

    @torch.no_grad()
    def __call__(self, f, moving=None):
        b = blur(f, self.s); d = f - b
        if self.base is None or self.base.shape != b.shape:
            self.base, self.det, self.age = b.clone(), d.clone(), torch.zeros_like(b[:, :1])
            return f
        # change test on LUMA only, lock applied to luma only (as the prototype that won the comparison): testing the
        # colour planes too let colour noise reset the memory everywhere (real disc: letters shimmer 0.41 vs 0.04)
        if self.fade:
            big = lambda t: blur(t, 12.0)
            g = ((big(b[:, :1]) + 0.02) / (big(self.base[:, :1]) + 0.02)).clamp(0.5, 2.0)
            self.base = self.base * g                  # colour (centred on 0) scales with a fade like luma
            self.det = self.det * g
        ch = (b[:, :1] - self.base[:, :1]).abs()
        ch = F.max_pool2d(ch, 5, 1, 2) > self.thr
        if moving is not None:                         # motion tracking says this moved: never lock it
            ch = ch | (F.max_pool2d(moving, 5, 1, 2) > 0.5)
        self.age = torch.where(ch, torch.zeros_like(self.age), self.age + 1)
        a = torch.where(ch, torch.ones_like(self.age), torch.clamp(1 / (self.age + 1), min=1 - self.keep))
        self.det = self.det + a * (d - self.det)
        if self.anchor:
            self.base = self.base + torch.where(ch, torch.ones_like(self.age), torch.clamp(1 / (self.age + 1), min=1 - self.keep)) * (b - self.base)
        else:
            self.base = self.base + torch.where(ch, torch.ones_like(self.age), torch.full_like(self.age, 0.5)) * (b - self.base)
        out = f.clone()
        out[:, :1] = b[:, :1] + self.det[:, :1]
        if self.chroma:                                # colour: the long-run mean of the whole colour (rainbows are broad)
            out[:, 1:] = self.base[:, 1:] + self.det[:, 1:]
        return out


def _at(c, k, n_):
    if k < 0:
        return c[0] * (-k) + c[:n_ + k]
    if k > 0:
        return c[k:] + c[-1] * k
    return c


def still_lock(clip, keep=0.97, thr=1.0, s=1.5, motion=None, anchor=False, fade=False, chroma=False):
    """the still-area lock on its own (the last part of the Steady stabilizers): luma fine
    detail averaged over a long memory where the picture has not really changed, reset by any real change. Frames are
    computed in order (n waits briefly for n-1); cuts reset it; a seek warms it up over the WARM frames before.
    Real Courage disc (mc + gtfix + ttemp + lock): door / rug 0.11, WELCOME letters shimmer 0.04, wobble 0.38."""
    full = core.resize.Bicubic(clip, format=vs.YUV444PS, range_in=0, range=1)
    n_all = full.num_frames
    shifted = [_at(full, k, n_all) for k in range(-WARM, 1)]
    if motion is not None:                                     # GRAY float clip, > 0.5 where something moved
        mo = core.resize.Point(motion, format=vs.GRAYS)
        shifted += [_at(mo, k, n_all) for k in range(-WARM, 1)]
    state = {"lock": None, "last": None}
    cond = threading.Condition()

    def proc(n, f):
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        pos = lambda t: t - n + WARM
        ok = lambda t: 0 <= t < n_all and 0 <= pos(t) <= WARM

        def lowy(t):
            return np.asarray(f[pos(t)][0])[::8, ::8]

        def cut_at(t):
            return t > 0 and ok(t) and ok(t - 1) and float(np.mean(np.abs(lowy(t) - lowy(t - 1)))) > CUT

        def frame(t):
            return torch.from_numpy(np.stack([np.asarray(f[pos(t)][p]) for p in range(3)])).to(dev)[None]

        def mov(t):
            if motion is None:
                return None
            return torch.from_numpy(np.asarray(f[WARM + 1 + pos(t)][0]).copy()).to(dev)[None, None]

        cut_n = cut_at(n)
        with cond:
            running = state["last"] is not None and state["last"] in (n - 1, n - 2)
            if running and state["last"] != n - 1 and not cut_n:
                cond.wait_for(lambda: state["last"] == n - 1, timeout=WAIT_S)
        with _LOCK, torch.no_grad():
            lk = state["lock"]
            if cut_n or lk is None or state["last"] != n - 1:
                lk = StillLock(s=s, thr=thr / 255, keep=keep, anchor=bool(anchor), fade=bool(fade), chroma=bool(chroma))
                if not cut_n:                                  # seek / start: warm up over the frames before n (same scene)
                    a = n
                    while ok(a - 1) and not cut_at(a):
                        a -= 1
                    for t in range(a, n):
                        lk(frame(t), mov(t))
                state["lock"] = lk
            o = lk(frame(n), mov(n))
        with cond:
            state["last"] = n
            cond.notify_all()
        dst = f[WARM].copy()
        oc = o[0].cpu().numpy()
        for p_ in range(3):
            np.copyto(np.asarray(dst[p_]), oc[p_])
        return dst

    out = core.std.ModifyFrame(full, clips=shifted, selector=proc)
    out = core.resize.Bicubic(out, format=clip.format.id, range_in=1, range=0)
    return core.std.CopyFrameProps(out, clip)
