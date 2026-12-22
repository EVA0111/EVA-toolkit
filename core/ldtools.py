"""Clean-up tools first made for the Armitage III laserdisc restoration, made general for every source.
Each was measured on real footage before it went in (numbers in the comments of each function):
  replace_frames  - a broken frame (combed / soft / rainbowed first frame of a shot) replaced by its neighbour
  chroma_steady   - colour (U/V) averaged along the motion over +-3 frames; luma untouched, a guard keeps moving colour
  grain_clean     - the video's fixed patterns (line-to-line alternation, fine dot band, row flicker) taken out of the
                    grain layer only; the clean picture and film grain stay
  shimmer         - thin lines that shimmer in slow pans (panavg) and slow zooms (zoomavg) averaged along the camera move
  credit_roll     - a scrolling credit roll rebuilt from one clean strip (rollbuild / rollrebuild), and moving text on black
                    averaged along its motion (creditroll)
  field_align     - a capture's sideways field timing error taken out before the comb check (field_align)
  dropout_fix     - laserdisc / tape dropouts (a burst on one line of one field) taken out before the comb check
  twopose         - finds small areas whose two fields hold two different drawings (mouths); vsgraph rebuilds them
  sloped_lines    - stair-steps / beads on thin sloped lines
"""
import threading as _th

import numpy as np
import vapoursynth as vs

core = vs.core


def _to444(c):
    return c if c.format.id == vs.YUV444P16 else core.resize.Bicubic(c, format=vs.YUV444P16)


def _edge_mask(c16, thr=24.0, grow=1, soft=0):
    y = core.std.ShufflePlanes(c16, 0, vs.GRAY)
    e = core.std.Prewitt(y)
    m = core.akarin.Expr(e, f"x {thr * 256} - 0 max {256 * 6} * 65535 min")
    for _ in range(int(grow)):
        m = core.std.Maximum(m)
    for _ in range(int(soft)):
        m = core.std.BoxBlur(m, hradius=1, vradius=1)
    return m




def chroma_steady_raw(clip, tr=2, thsadc=300, thsad=400, pel=2, guard=0.0, grow=2):
    """Steadies the colour over time: the colour planes are averaged along the motion with the `tr` frames before and after,
    the motion found on the (clean) luma with small overlapping blocks (8 px, pel 2), so the colour that boils from frame to
    frame around outlines and in flat areas settles while moving colour stays where it is. A frame only lends its colour where
    its luma matches (thsadc = block SAD limit, 8-bit levels x 64 px); the luma itself is returned untouched."""
    fmt = clip.format
    x = _to444(clip)
    Yc = core.std.ShufflePlanes(x, 0, vs.GRAY)
    pre = core.std.BoxBlur(Yc, hradius=1, vradius=1)
    pre = core.std.ShufflePlanes([pre, x, x], [0, 1, 2], vs.YUV)
    sup = core.mv.Super(pre, pel=int(pel), sharp=2, rfilter=4)
    sup_o = core.mv.Super(x, pel=int(pel), sharp=2, levels=1)
    kw = dict(blksize=8, overlap=4, truemotion=True, search=4, searchparam=3, chroma=False)
    v = []
    for d in range(1, int(tr) + 1):
        bv = core.mv.Analyse(sup, isb=True, delta=d, **kw)
        fv = core.mv.Analyse(sup, isb=False, delta=d, **kw)
        bv = core.mv.Recalculate(sup, bv, blksize=4, overlap=2, chroma=False, truemotion=True)
        fv = core.mv.Recalculate(sup, fv, blksize=4, overlap=2, chroma=False, truemotion=True)
        v += [bv, fv]
    deg = getattr(core.mv, f"Degrain{int(tr)}")
    out = deg(x, sup_o, *v, thsad=int(thsad), thsadc=int(thsadc), plane=3)
    if guard > 0:
        # ghost guard: a block whose motion was matched on luma alone can carry another object's colour (skin colour left
        # behind beside a walking leg, S1 2:11). Flicker the averaging is meant to settle is a few levels; where the colour
        # moved more than `guard` 8-bit levels (U or V), grown by `grow` px, the frame keeps its own colour.
        sc = float(1 << (x.format.bits_per_sample - 8)) if x.format.sample_type == vs.INTEGER else 1.0 / 255
        pl = lambda c, i: core.std.ShufflePlanes(c, i, vs.GRAY)
        m = core.akarin.Expr([pl(out, 1), pl(x, 1), pl(out, 2), pl(x, 2)],
                             f"x y - abs z a - abs max {guard * sc} > {(1 << x.format.bits_per_sample) - 1 if x.format.sample_type == vs.INTEGER else 1} 0 ?")
        for _ in range(int(grow)):
            m = core.std.Maximum(m)
        m = core.std.BoxBlur(m, hradius=1, vradius=1)
        out = core.std.MaskedMerge(out, x, core.std.ShufflePlanes([m, m, m], [0, 0, 0], vs.YUV), planes=[1, 2])
    out = core.std.ShufflePlanes([x, out, out], [0, 1, 2], vs.YUV)
    return out if fmt.id == out.format.id else core.resize.Bicubic(out, format=fmt.id, dither_type="error_diffusion")




def _grain_depattern(G):
    """the laserdisc's two fixed patterns removed from a grain layer (16-bit, 32768 = 0), luma only. Measured on S1 flat areas
    (v2, 735 tiles): (1) every other line lighter / darker = the finest vertical frequency at (almost) no horizontal frequency;
    (2) fine dots about 2.7 px apart along the line = a horizontal band around 0.375 cycles/px. Each is isolated with a narrow
    filter and subtracted; film grain (0.06-0.31 cycles/px) passes: line filter vertical sin^6 (0.25 c/px: 12 %), times a
    9-tap binomial along the line (0.19 c/px: 22 %, 0.25: 6 %); dot band-pass Hann 15 taps (0.25 c/px: 0 %, 0.31: 47 %)."""
    v = [-1, 6, -15, 20, -15, 6, -1]                   # +1 on the line-to-line alternation
    ev = " ".join(f"x[0,{i - 3}] {c} *" for i, c in enumerate(v)) + " +" * (len(v) - 1) + " 64 / 32768 +"
    Lv = core.akarin.Expr(G, [ev, "", ""])
    hb = [1, 8, 28, 56, 70, 56, 28, 8, 1]
    eh = " ".join(f"x[{i - 4},0] {c} *" for i, c in enumerate(hb)) + " +" * (len(hb) - 1) + " 256 /"
    L = core.akarin.Expr(Lv, [eh, "", ""])
    k = np.arange(-7, 8); w = 0.5 + 0.5 * np.cos(np.pi * k / 8); c = w * np.cos(2 * np.pi * 0.375 * k)
    c = c / (c * np.cos(2 * np.pi * 0.375 * k)).sum()
    ed = " ".join(f"x[{int(i)},0] {float(t):.9f} *" for i, t in zip(k, c)) + " +" * (len(k) - 1)
    D = core.akarin.Expr(G, [ed + " 32768 +", "", ""])
    return core.akarin.Expr([G, L, D], ["x y - z - 65536 +", "", ""])



def _grain_rowfix(G, S, fb_sigma=(1.0, 60.0), fb_cap=1.5, row_sigma=2.5, row_cap=2.0):
    """row flicker taken out of a grain layer (16-bit, 32768 = 0), luma only, two steps, both weighted by how flat the clean
    signal S is (|Sobel|/4 of S blurred 1.2: full weight below 4 8-bit levels, none from 8):
      1. field balance: the two fields' levels drift against each other from frame to frame in short stretches along the line
         (seen as line twitter: 25-50 % of the row flicker sits at the vertical Nyquist frequency, film grain has ~2 %). The
         local difference of each line to the mean of its two neighbours (signed by field), averaged anisotropically (gaussian
         `fb_sigma` rows x px) and capped at `fb_cap`, is taken half out of each field.
      2. whole-row offsets per field: what is left of each field row's thin part (vertical high-pass, gaussian `row_sigma`
         field lines), its flat-weighted mean along the whole row, capped at `row_cap`, faded where fewer than 120 flat px fed it.
    V2 shaft row flicker 0.341 -> 0.104 (box destripe 0.194), still shots 0.391 -> 0.182 / 0.361 -> 0.121, fine grain 96-99 %
    kept, broad change <= 0.56 levels (2026-12-13). Works only on the grain layer: the picture is never moved, motion cannot
    paint bands."""
    import numpy as np
    from scipy import ndimage as ndi
    def proc(n, f):
        f = list(f) if isinstance(f, (list, tuple)) else [f]
        g = (np.asarray(f[0][0]).astype(np.float64) - 32768) / 257
        s = np.asarray(f[1][0]).astype(np.float64) / 257
        sm = ndi.gaussian_filter(s, 1.2); gr = np.hypot(ndi.sobel(sm, 0), ndi.sobel(sm, 1)) / 4
        w = np.clip((8 - gr) / 4, 0, 1)
        par = np.where(np.arange(g.shape[0]) % 2 == 0, 1.0, -1.0)[:, None]
        nb = np.empty_like(g); nb[1:-1] = (g[:-2] + g[2:]) / 2; nb[0] = g[1]; nb[-1] = g[-2]
        num = ndi.gaussian_filter((g - nb) * par * w, fb_sigma); den = ndi.gaussian_filter(w, fb_sigma)
        o = np.clip(num / np.maximum(den, 0.05) * np.minimum(den / 0.3, 1), -fb_cap, fb_cap)
        cor = o * par / 2
        r = g - cor
        for q in (0, 1):
            fr = r[q::2]; hp = fr - ndi.gaussian_filter1d(fr, row_sigma, axis=0); ww = w[q::2]
            nu = (hp * ww).sum(1); de = ww.sum(1)
            off = np.where(de > 60, nu / np.maximum(de, 1e-9), 0) * np.minimum(de / 120, 1)
            cor[q::2] += np.clip(off, -row_cap, row_cap)[:, None]
        fo = f[0].copy()
        np.asarray(fo[0])[:] = np.clip(np.asarray(f[0][0]).astype(np.float64) - cor * 257 + 0.5, 0, 65535).astype(np.uint16)
        return fo
    return core.std.ModifyFrame(G, [G, S], proc)



def freeze_src(clip, frames=(), use=-1):
    """frames: source frame numbers (_SrcN) to replace; use -1 = the previous output frame, +1 = the next one.
    Every other frame is passed through untouched; the replaced frame keeps its own properties (timing)."""
    srcs = set(int(x) for x in frames)
    if not srcs:
        return clip
    nb = clip[0] + clip[:-1] if int(use) < 0 else clip[1:] + clip[-1]
    nb = core.std.CopyFrameProps(nb, clip)
    return core.std.FrameEval(clip, lambda n, f: nb if int(f.props.get("_SrcN", -1)) in srcs else clip, prop_src=clip)


# ---------------------------------------------------------------------------------------------------------------------------
# credit rolls: the letters shimmer because the roll moves a non-whole number of pixels per frame (S2 end roll ~2.93 px), so each
# frame samples the thin letters at another sub-pixel phase, plus the disc noise. A roll is rigid: every frame is lined up with
# its neighbours (2-D phase correlation, sub-pixel, band-limited Fourier shift, so no interpolation softening) and averaged per
# pixel - only neighbours within `thr` levels (8-bit) of the median are taken. Measured on S2 16:30 (60 frames): letter
# sharpness swing p90 10.6 % -> 3.8 %, brightness swing 0.37 % -> 0.17 %, strong-edge gradient 152.6 -> 153.1 (no softening).
# Only frames that are text on black (as the title-card test) and move (|dy| >= min_move px per frame) are touched; luma only.
_ROLL_LOCK = _th.Lock()


def creditroll(clip, radius=3, thr=12.0, min_move=0.5, margin=40, max_resid=15.0, min_peak=0.05, flat=0.6):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bits = clip.format.bits_per_sample
    mx = float((1 << bits) - 1)
    k8 = 255.0 / mx
    R = int(radius)
    n = nfr = clip.num_frames
    nbs = []
    for k in range(-R, R + 1):
        if k < 0:
            nb = clip[0] * (-k) + clip[:n + k]
        elif k > 0:
            nb = clip[k:] + clip[-1] * k
        else:
            nb = clip
        nbs.append(nb)

    def is_card(a):
        med = float(np.median(a))
        return med < 56 and float((np.abs(a - med) <= 8).mean()) >= flat and float((a > 110).mean()) >= 0.002

    cache = {}

    def fq(H, W):
        key = (H, W)
        if key not in cache:
            ky = torch.fft.fftfreq(2 * H, device=dev)[:, None].float()
            kx = torch.fft.fftfreq(2 * W, device=dev)[None, :].float()
            cache[key] = (ky, kx)
        return cache[key]

    def pc(a, b):
        A = torch.fft.fft2(a - a.mean()); B = torch.fft.fft2(b - b.mean())
        Rm = A * torch.conj(B); Rm = Rm / (Rm.abs() + 1e-6)
        r = torch.fft.ifft2(Rm).real
        H, W = r.shape
        idx = int(torch.argmax(r)); iy, ix = idx // W, idx % W
        c0 = float(r[iy, ix])
        def para(m1, p1):
            d = 2 * (m1 - 2 * c0 + p1)
            return (m1 - p1) / d if abs(d) > 1e-9 else 0.0
        y = iy + para(float(r[(iy - 1) % H, ix]), float(r[(iy + 1) % H, ix]))
        x = ix + para(float(r[iy, (ix - 1) % W]), float(r[iy, (ix + 1) % W]))
        if y > H / 2: y -= H
        if x > W / 2: x -= W
        return y, x, c0

    def shift2(a, dy, dx):
        H, W = a.shape
        P = torch.zeros((2 * H, 2 * W), dtype=torch.float32, device=dev); P[:H, :W] = a
        ky, kx = fq(H, W)
        ph = torch.exp(-2j * np.pi * (ky * dy + kx * dx))
        return torch.fft.ifft2(torch.fft.fft2(P) * ph).real[:H, :W]

    def proc(n, f):
        nn = n
        if int(f[R].props.get("_RollRebuilt", 0)):     # rebuilt from the clean roll strip (rollrebuild)
            return f[R]
        c_np = np.asarray(f[R][0])
        if not is_card(c_np.astype(np.float32) * k8):
            return f[R]
        with _ROLL_LOCK, torch.no_grad():
            c = torch.from_numpy(c_np.astype(np.float32) * k8).to(dev)
            H, W = c.shape
            M = int(margin)
            cc = c[M:H - M, M:W - M]
            tm = cc > 60
            st, vm, moved = [c], [torch.ones_like(c, dtype=torch.bool)], False
            for i, k in enumerate(range(-R, R + 1)):
                if k == 0 or not (0 <= nn + k < nfr):
                    continue
                nb = torch.from_numpy(np.asarray(f[i][0]).astype(np.float32) * k8).to(dev)
                dy, dx, pk = pc(cc, nb[M:H - M, M:W - M])
                if pk < min_peak:
                    continue
                if abs(k) == 1 and abs(dy) >= min_move:
                    moved = True
                a = shift2(nb, dy, dx)
                if tm.any() and float((a[M:H - M, M:W - M] - cc).abs()[tm].mean()) > max_resid:
                    continue
                v = torch.zeros_like(c, dtype=torch.bool)
                y0 = int(np.ceil(max(dy, 0))) + 2; y1 = H + int(np.floor(min(dy, 0))) - 2
                x0 = int(np.ceil(max(dx, 0))) + 2; x1 = W + int(np.floor(min(dx, 0))) - 2
                v[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
                st.append(a); vm.append(v)
            if not moved or len(st) < 2:
                return f[R]
            S = torch.stack(st); V = torch.stack(vm)
            med = torch.nanmedian(torch.where(V, S, torch.full_like(S, float("nan"))), dim=0).values
            ok = V & ((S - med).abs() < float(thr)); ok[0] = True
            out = torch.where(ok, S, torch.zeros_like(S)).sum(0) / ok.sum(0)
            o = (out / k8).round().clamp(0, mx).cpu().numpy().astype(c_np.dtype)
        fo = f[R].copy()
        np.copyto(np.asarray(fo[0]), o)
        return fo

    return core.std.ModifyFrame(clip, nbs, proc)


# ---------------------------------------------------------------------------------------------------------------------------
# pans: a thin sharp line (window frames, poles) drifting a non-integer distance per frame lands on a different sub-pixel phase
# every frame, so its darkness/width flickers (on the disc itself; S1 4:33 station window: mullion frame-to-frame change 3.6x
# the glass around it). Same cure as the credit roll: every frame of a pan is the per-pixel average of itself and its +-R
# neighbours, each lined up by its global sub-pixel shift (phase correlation, Lucas-Kanade, band-limited Fourier shift).
# Pixels a neighbour does not match (a character moving on its own, parallax, a cut) are left out per pixel (gated against the
# current frame),
# frames that do not move or whose neighbours do not fit one shift are untouched. S1 4:33 (encoded): mullion frame-to-frame
# change 4.1 -> 1.6, glass 1.2 -> 0.5, edge sharpness 99 %; walking shot after it: no ghosting (coat change = noise level).
# Flat areas keep the frame's own grain (only lines and edges take the average): flat-area grain 1.26 in v3, 1.26 here.
_PAN_LOCK = _th.Lock()


def panavg(clip, radius=3, thr=16.0, cthr=8.0, area=0.08, grain=True, g0=3.0, g1=8.0, min_move=0.5, margin=40, max_resid=4.0, min_peak=0.05):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fshift, pc, lk = _rb_tools(dev)
    bits = clip.format.bits_per_sample
    mx = float((1 << bits) - 1)
    k8 = 255.0 / mx
    sw, sh = clip.format.subsampling_w, clip.format.subsampling_h
    R = int(radius)
    n = nfr = clip.num_frames
    nbs = []
    for k in range(-R, R + 1):
        if k < 0:
            nb = clip[0] * (-k) + clip[:n + k]
        elif k > 0:
            nb = clip[k:] + clip[-1] * k
        else:
            nb = clip
        nbs.append(nb)
    M = int(margin)

    def plane(fr, p):
        return torch.from_numpy(np.asarray(fr[p]).astype(np.float32) * k8).to(dev)

    def valid(shape, dy, dx, pad=2):
        H, W = shape
        v = torch.zeros(shape, dtype=torch.bool, device=dev)
        y0 = int(np.ceil(max(dy, 0))) + pad; y1 = H + int(np.floor(min(dy, 0))) - pad
        x0 = int(np.ceil(max(dx, 0))) + pad; x1 = W + int(np.floor(min(dx, 0))) - pad
        v[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
        return v

    def merge(S, V, t):
        # each neighbour pixel is used only where it and its 3x3 surroundings match the current frame: no ghosts of anything
        # that moves on its own, no half-blended outlines
        e = (S - S[0:1])[:, None]
        d = torch.nn.functional.max_pool2d(e.abs(), 3, 1, 1)[:, 0]
        # low-contrast motion (dark folds sliding): the 15x15 mean of the signed difference. A thin line's sub-pixel shimmer
        # only moves light around inside the block, so it averages out; something moving on its own does not.
        a = torch.nn.functional.avg_pool2d(e, 15, 1, 7, count_include_pad=False)[:, 0].abs()
        ok = V & (d < t) & (a < t * area); ok[0] = True
        return torch.where(ok, S, torch.zeros_like(S)).sum(0) / ok.sum(0), ok

    fc = _FFTCache(dev, plane, size=8 * (2 * R + 1))   # per frame: 3 planes, 3 padded FFTs, 1 crop FFT

    def proc(n, f):
        nn = n
        fr = f[R]
        if int(fr.props.get("_RollRebuilt", 0)):
            return fr
        c_np = np.asarray(fr[0])
        if _rb_card(c_np.astype(np.float32) * k8):           # credit cards / rolls: creditroll's job
            return fr
        with _PAN_LOCK, torch.no_grad():
            c = fc.plane(nn, fr, 0)
            H, W = c.shape
            cc = c[M:H - M, M:W - M]
            A0 = fc.crop(nn, fr, M)
            moved = False
            pcs = {}
            for k in (-1, 1):
                if 0 <= nn + k < nfr:
                    pcs[k] = fc.pc(A0, fc.crop(nn + k, f[R + k], M))
                    dy, dx, pk = pcs[k]
                    if pk >= min_peak and max(abs(dy), abs(dx)) >= min_move:
                        moved = True
            if not moved:
                return fr
            sel = []
            for i, k in enumerate(range(-R, R + 1)):
                if k == 0 or not (0 <= nn + k < nfr):
                    continue
                nb = fc.plane(nn + k, f[i], 0)
                dy, dx, pk = pcs[k] if k in pcs else fc.pc(A0, fc.crop(nn + k, f[i], M))
                if pk < min_peak:
                    continue
                Fn = fc.pad(nn + k, f[i], 0)
                dy, dx = fc.lk(c, Fn, H, W, dy, dx, M=M)
                a = fc.fshift(Fn, H, W, dy, dx)
                if float((a[M:H - M, M:W - M] - cc).abs().median()) > max_resid:   # one shift does not explain this frame
                    continue
                sel.append((i, dy, dx, a))
            if not sel:
                return fr
            S = torch.stack([c] + [s[3] for s in sel])
            V = torch.stack([torch.ones_like(c, dtype=torch.bool)] + [valid((H, W), s[1], s[2]) for s in sel])
            outY, okY = merge(S, V, float(thr))
            # grain: only lines and edges need the average (that is where the shimmer is); flat areas keep the frame's own
            # grain, so a pan looks as grainy as a still shot. Weight from the averaged frame's gradient, widened and soft.
            wg = None
            if grain:
                gy = torch.zeros_like(outY); gx = torch.zeros_like(outY)
                gy[1:-1] = (outY[2:] - outY[:-2]) * 0.5; gx[:, 1:-1] = (outY[:, 2:] - outY[:, :-2]) * 0.5
                g = torch.sqrt(gy * gy + gx * gx)
                wg = ((g - g0) / (g1 - g0)).clamp(0, 1)
                wg = torch.nn.functional.max_pool2d(wg[None, None], 5, 1, 2)
                wg = torch.nn.functional.avg_pool2d(wg, 3, 1, 1, count_include_pad=False)[0, 0]
                outY = c + wg * (outY - c)
            res = [outY]
            for p in (1, 2):
                cp = fc.plane(nn, fr, p)
                h, w = cp.shape
                okc = torch.nn.functional.max_pool2d((~okY).float()[:, None], (1 << sh, 1 << sw))[:, 0, :h, :w] < 0.5
                Sc = [cp]; Vc = [torch.ones_like(cp, dtype=torch.bool)]
                for i, dy, dx, _ in sel:
                    dyc, dxc = dy / (1 << sh), dx / (1 << sw)
                    Sc.append(fc.fshift(fc.pad(nn + i - R, f[i], p), h, w, dyc, dxc)); Vc.append(valid((h, w), dyc, dxc))
                Sc = torch.stack(Sc); Vc = torch.stack(Vc) & okc
                oc = merge(Sc, Vc, float(cthr))[0]
                if wg is not None:
                    wc = torch.nn.functional.max_pool2d(wg[None, None], (1 << sh, 1 << sw))[0, 0, :h, :w]
                    oc = cp + wc * (oc - cp)
                res.append(oc)
            outs = [(r / k8).round().clamp(0, mx).cpu().numpy().astype(c_np.dtype) for r in res]
        fo = fr.copy()
        for p in range(3):
            np.copyto(np.asarray(fo[p]), outs[p])
        return fo

    return core.std.ModifyFrame(clip, nbs, proc)


# ---------------------------------------------------------------------------------------------------------------------------
# zooms (2026-12-11): on the disc a camera zoom does not grow evenly - each frame's scale step swings (S2 2:37: 3..16 x 1e-4 a
# frame, alternating) and the centre jitters by up to ~0.5 px, so outlines near the frame edges shimmer back and forth.  panavg
# only handles sideways pans (>= 0.5 px shift), so zooms were untouched.  Per frame: a similarity fit (scale + shift, Gauss-Newton
# on the whole picture) to each neighbour within +-steady frames; the Gaussian mean of those transforms is where the frame would be
# on an even zoom path, and the frame is moved there (band-limited 2x warp: no softening).  Then, as in panavg, the lined-up
# neighbours within +-radius are averaged on lines and edges only (flat areas keep the frame's own grain), and only where a
# neighbour matches the frame (nothing moving on its own is blended).  Pans, stills and cards are passed through untouched.
_ZOOM_LOCK = _th.Lock()


def zoomavg(clip, radius=3, steady=6, sigma=3.0, zmin=0.15, pan_max=0.5, thr=16.0, area=0.08, g0=3.0, g1=8.0,
                     max_resid=4.0, zres=1.2, kmin=2, margin=40):
    import torch
    F = torch.nn.functional
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bits = clip.format.bits_per_sample
    mx = float((1 << bits) - 1)
    k8 = 255.0 / mx
    sw, sh = clip.format.subsampling_w, clip.format.subsampling_h
    R, Rs = int(radius), max(int(steady), int(radius))
    n_all = clip.num_frames
    nbs = []
    for k in range(-Rs, Rs + 1):
        nbs.append(clip[0] * (-k) + clip[:n_all + k] if k < 0 else (clip[k:] + clip[-1] * k if k > 0 else clip))
    M = int(margin)
    grids = {}
    fits = {}

    def grid(H, W):
        if (H, W) not in grids:
            yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                                    torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
            grids[(H, W)] = (yy, xx, (H - 1) / 2, (W - 1) / 2)
        return grids[(H, W)]

    def warp(img, s, ty, tx, U=None):
        """img sampled at s*(p-c)+c+t; from the band-limited 2x upsample U when given (no bicubic softening)"""
        H, W = img.shape
        yy, xx, cy, cx = grid(H, W)
        sy = s * (yy - cy) + cy + ty; sx = s * (xx - cx) + cx + tx
        if U is None:
            g = torch.stack([sx / (W - 1) * 2 - 1, sy / (H - 1) * 2 - 1], -1)[None]
            return F.grid_sample(img[None, None], g, mode="bicubic", padding_mode="border", align_corners=True)[0, 0]
        g = torch.stack([(2 * sx) / (2 * W - 1) * 2 - 1, (2 * sy) / (2 * H - 1) * 2 - 1], -1)[None]
        return F.grid_sample(U[None, None], g, mode="bicubic", padding_mode="border", align_corners=True)[0, 0]

    def up2(img):
        H, W = img.shape
        P = torch.cat([img, img.flip(0)], 0); P = torch.cat([P, P.flip(1)], 1)
        Fq = torch.fft.fftshift(torch.fft.fft2(P)); h, w = P.shape
        Z = torch.zeros((2 * h, 2 * w), dtype=Fq.dtype, device=dev); Z[h // 2:h // 2 + h, w // 2:w // 2 + w] = Fq
        return (torch.fft.ifft2(torch.fft.ifftshift(Z)).real * 4)[:2 * H, :2 * W]

    def fit(cur, nb, it=12):
        """(s, ty, tx) so that warp(nb, s, ty, tx) ~ cur, and the median residual (8-bit)"""
        H, W = cur.shape
        yy, xx, cy, cx = grid(H, W)
        s, ty, tx = 1.0, 0.0, 0.0
        for _ in range(it):
            w = warp(nb, s, ty, tx)
            gy = torch.zeros_like(w); gx = torch.zeros_like(w)
            gy[1:-1] = (w[2:] - w[:-2]) / 2; gx[:, 1:-1] = (w[:, 2:] - w[:, :-2]) / 2
            J = torch.stack([gy * (yy - cy) + gx * (xx - cx), gy, gx], -1)[M:H - M, M:W - M].reshape(-1, 3).double()
            r = (cur - w)[M:H - M, M:W - M].reshape(-1).double()
            d = torch.linalg.solve(J.T @ J + 1e-9 * torch.eye(3, device=dev, dtype=torch.float64), J.T @ r)
            s += float(d[0]); ty += float(d[1]); tx += float(d[2])
            if abs(float(d[0])) * 400 < 1e-3 and abs(float(d[1])) < 1e-3 and abs(float(d[2])) < 1e-3:
                break
        res = float((warp(nb, s, ty, tx) - cur)[M:H - M, M:W - M].abs().median())
        return s, ty, tx, res

    def plane(fr, p):
        return torch.from_numpy(np.asarray(fr[p]).astype(np.float32) * k8).to(dev)

    def proc(n, f):
        fr = f[Rs]
        if int(fr.props.get("_RollRebuilt", 0)):
            return fr
        c_np = np.asarray(fr[0])
        if _rb_card(c_np.astype(np.float32) * k8):
            return fr
        with _ZOOM_LOCK, torch.no_grad():
            c = plane(fr, 0)
            H, W = c.shape
            D = float(np.hypot(H, W) / 2)
            Y = {}

            def get(k):
                if (n, k) not in fits:
                    if len(fits) > 4096:
                        fits.clear()
                    Y.setdefault(k, plane(f[Rs + k], 0))
                    fits[(n, k)] = fit(c, Y[k])
                return fits[(n, k)]
            # zoom here?  both direct neighbours fit by one similarity, scale moves the frame edges >= zmin px, centre < pan_max
            near = [k for k in (-1, 1) if 0 <= n + k < n_all]
            if not near:
                return fr
            for k in near:
                s, ty, tx, res = get(k)
                if res > zres or max(abs(ty), abs(tx)) >= pan_max:
                    return fr
            # steady path: symmetric window of neighbours that one similarity explains closely (stops at a cut, the clip end or
            # something moving on its own: a character moving in a still shot fits a 'scale' too, but loosely and at random)
            K = 0
            for k in range(1, Rs + 1):
                if not (0 <= n - k and n + k < n_all):
                    break
                if get(-k)[3] > zres or get(k)[3] > zres:
                    break
                K = k
            if K < int(kmin):
                return fr
            # a zoom keeps its direction: the scale rate (log s per frame) has one sign over the whole window, and moves the frame
            # edges by >= zmin px a frame on average
            rates = [np.log(get(k)[0]) / k for k in range(-K, K + 1) if k]
            if not (all(r > 0 for r in rates) or all(r < 0 for r in rates)) or abs(float(np.mean(rates))) * D < zmin:
                return fr
            ls, ty_, tx_, wsum = 0.0, 0.0, 0.0, 0.0
            for k in range(-K, K + 1):
                wk = float(np.exp(-0.5 * (k / float(sigma)) ** 2))
                s, ty, tx = (1.0, 0.0, 0.0) if k == 0 else get(k)[:3]
                ls += wk * np.log(s); ty_ += wk * ty; tx_ += wk * tx; wsum += wk
            sG, tyG, txG = float(np.exp(ls / wsum)), ty_ / wsum, tx_ / wsum
            sG, tyG, txG = 1.0 / sG, -tyG / sG, -txG / sG      # the frame moves onto the path: sample it at the inverse
            Uc = up2(c)
            cw = warp(c, sG, tyG, txG, Uc)
            S, V = [cw], [torch.ones_like(c, dtype=torch.bool)]
            for k in range(-R, R + 1):
                if k == 0 or not (0 <= n + k < n_all):
                    continue
                s, ty, tx, res = get(k)
                if res > max_resid:
                    continue
                Yk = Y.get(k)
                if Yk is None:
                    Yk = plane(f[Rs + k], 0)
                a = warp(Yk, s * sG, s * tyG + ty, s * txG + tx, up2(Yk))
                v = torch.zeros_like(c, dtype=torch.bool)
                m = int(np.ceil(abs(s * sG - 1) * D + abs(s * tyG + ty) + abs(s * txG + tx))) + 2
                v[m:H - m, m:W - m] = True
                S.append(a); V.append(v)
            S = torch.stack(S); V = torch.stack(V)
            e = (S - S[0:1])[:, None]
            d = F.max_pool2d(e.abs(), 3, 1, 1)[:, 0]
            a = F.avg_pool2d(e, 15, 1, 7, count_include_pad=False)[:, 0].abs()
            ok = V & (d < float(thr)) & (a < float(thr) * float(area)); ok[0] = True
            out = torch.where(ok, S, torch.zeros_like(S)).sum(0) / ok.sum(0)
            gy = torch.zeros_like(out); gx = torch.zeros_like(out)
            gy[1:-1] = (out[2:] - out[:-2]) * 0.5; gx[:, 1:-1] = (out[:, 2:] - out[:, :-2]) * 0.5
            wg = ((torch.sqrt(gy * gy + gx * gx) - g0) / (g1 - g0)).clamp(0, 1)
            wg = F.max_pool2d(wg[None, None], 5, 1, 2)
            wg = F.avg_pool2d(wg, 3, 1, 1, count_include_pad=False)[0, 0]
            outY = cw + wg * (out - cw)
            res_ = [outY]
            for p in (1, 2):                              # colour: moved onto the same steady path (no averaging)
                cp = plane(fr, p)
                h, w = cp.shape
                fy, fx = (h - 1) / 2 - ((H - 1) / 2) / (1 << sh), (w - 1) / 2 - ((W - 1) / 2) / (1 << sw)
                # chroma centre sits at the luma centre: shift terms scaled, plus the centre offset of the subsampled grid
                tyc = tyG / (1 << sh) + (1 - sG) * (-fy); txc = txG / (1 << sw) + (1 - sG) * (-fx)
                res_.append(warp(cp, sG, tyc, txc, up2(cp)))
            outs = [(r / k8).round().clamp(0, mx).cpu().numpy().astype(c_np.dtype) for r in res_]
        fo = fr.copy()
        for p in range(3):
            np.copyto(np.asarray(fo[p]), outs[p])
        fo.props["_ZoomAvg"] = 1
        return fo

    return core.std.ModifyFrame(clip, nbs, proc)



_RB_LOCK = _th.Lock()
_RB = {}


def _rb_src(f):
    """the disc's own frame number (_SrcN; SrcN counts from the start of a trimmed range)"""
    return int(f.props["_SrcN"]) if "_SrcN" in f.props else int(f.props.get("SrcN", -1))


def _rb_tools(dev):
    import torch

    def fshift(a, dy, dx):
        h, w = a.shape
        P = torch.zeros((2 * h, 2 * w), dtype=torch.float32, device=dev); P[:h, :w] = a
        ky = torch.fft.fftfreq(2 * h, device=dev)[:, None]; kx = torch.fft.fftfreq(2 * w, device=dev)[None, :]
        return torch.fft.ifft2(torch.fft.fft2(P) * torch.exp(-2j * np.pi * (ky * dy + kx * dx))).real[:h, :w]

    def pc(a, b):
        A = torch.fft.fft2(a - a.mean()); B = torch.fft.fft2(b - b.mean()); Rm = A * torch.conj(B); Rm = Rm / (Rm.abs() + 1e-6)
        r = torch.fft.ifft2(Rm).real; h, w = r.shape; idx = int(torch.argmax(r)); iy, ix = idx // w, idx % w; c0 = float(r[iy, ix])
        def para(m1, p1):
            d = 2 * (m1 - 2 * c0 + p1); return (m1 - p1) / d if abs(d) > 1e-9 else 0.0
        y = iy + para(float(r[(iy - 1) % h, ix]), float(r[(iy + 1) % h, ix])); x = ix + para(float(r[iy, (ix - 1) % w]), float(r[iy, (ix + 1) % w]))
        if y > h / 2: y -= h
        if x > w / 2: x -= w
        return y, x, c0

    def lk(win, f, dy=0.0, dx=0.0, M=40, it=10):
        """(dy, dx) so that fshift(f, dy, dx) ~ win (least squares on the band-limited shift)"""
        h, w = f.shape
        ky = torch.fft.fftfreq(2 * h, device=dev)[:, None]; kx = torch.fft.fftfreq(2 * w, device=dev)[None, :]
        P = torch.zeros((2 * h, 2 * w), dtype=torch.float32, device=dev); P[:h, :w] = f; F = torch.fft.fft2(P)
        tgt = win[M:h - M, M:w - M]
        for _ in range(it):
            G = F * torch.exp(-2j * np.pi * (ky * dy + kx * dx))
            g = torch.fft.ifft2(G).real[M:h - M, M:w - M]
            gy = torch.fft.ifft2(G * (-2j * np.pi * ky)).real[M:h - M, M:w - M]
            gx = torch.fft.ifft2(G * (-2j * np.pi * kx)).real[M:h - M, M:w - M]
            r = tgt - g
            A = torch.stack([torch.stack([(gy * gy).sum(), (gy * gx).sum()]), torch.stack([(gx * gy).sum(), (gx * gx).sum()])]).double()
            b = torch.stack([(gy * r).sum(), (gx * r).sum()]).double()
            d = torch.linalg.solve(A, b); dy += float(d[0]); dx += float(d[1])
            if abs(float(d[0])) < 1e-3 and abs(float(d[1])) < 1e-3:
                break
        return dy, dx
    return fshift, pc, lk


class _FFTCache:
    """per-frame FFTs for the pan filters (panavg / armitage_destreak). _rb_tools' pc / lk / fshift transform the same
    frames again and again (the current frame once per neighbour, every neighbour once for its alignment and once more for its
    shift, and again for each of the 6-8 frames that use it as a neighbour). Here each transform is made once per frame and
    reused; every operation and its order are the same as in _rb_tools, so the output is bit-identical."""

    def __init__(self, dev, plane_fn, size=24):
        import collections
        self.dev, self.plane_fn, self.size = dev, plane_fn, size
        self.d = collections.OrderedDict()
        self.k = {}

    def _get(self, key, make):
        v = self.d.get(key)
        if v is None:
            v = self.d[key] = make()
            while len(self.d) > self.size:
                self.d.popitem(last=False)
        else:
            self.d.move_to_end(key)
        return v

    def freqs(self, h, w):
        import torch
        k = self.k.get((h, w))
        if k is None:
            k = self.k[(h, w)] = (torch.fft.fftfreq(2 * h, device=self.dev)[:, None], torch.fft.fftfreq(2 * w, device=self.dev)[None, :])
        return k

    def plane(self, idx, fr, p=0):
        return self._get(("p", idx, p), lambda: self.plane_fn(fr, p))

    def pad(self, idx, fr, p=0):
        import torch
        def make():
            a = self.plane(idx, fr, p); h, w = a.shape
            P = torch.zeros((2 * h, 2 * w), dtype=torch.float32, device=self.dev); P[:h, :w] = a
            return torch.fft.fft2(P)
        return self._get(("F", idx, p), make)

    def crop(self, idx, fr, M):
        import torch
        def make():
            a = self.plane(idx, fr, 0); H, W = a.shape; b = a[M:H - M, M:W - M]
            return torch.fft.fft2(b - b.mean())
        return self._get(("C", idx, M), make)

    def pc(self, A, B):
        import torch
        Rm = A * torch.conj(B); Rm = Rm / (Rm.abs() + 1e-6)
        r = torch.fft.ifft2(Rm).real; h, w = r.shape; idx = int(torch.argmax(r)); iy, ix = idx // w, idx % w; c0 = float(r[iy, ix])

        def para(m1, p1):
            d = 2 * (m1 - 2 * c0 + p1); return (m1 - p1) / d if abs(d) > 1e-9 else 0.0
        y = iy + para(float(r[(iy - 1) % h, ix]), float(r[(iy + 1) % h, ix])); x = ix + para(float(r[iy, (ix - 1) % w]), float(r[iy, (ix + 1) % w]))
        if y > h / 2: y -= h
        if x > w / 2: x -= w
        return y, x, c0

    def lk(self, win, F, h, w, dy=0.0, dx=0.0, M=40, it=10):
        import torch
        ky, kx = self.freqs(h, w)
        tgt = win[M:h - M, M:w - M]
        for _ in range(it):
            G = F * torch.exp(-2j * np.pi * (ky * dy + kx * dx))
            g = torch.fft.ifft2(G).real[M:h - M, M:w - M]
            gy = torch.fft.ifft2(G * (-2j * np.pi * ky)).real[M:h - M, M:w - M]
            gx = torch.fft.ifft2(G * (-2j * np.pi * kx)).real[M:h - M, M:w - M]
            r = tgt - g
            A = torch.stack([torch.stack([(gy * gy).sum(), (gy * gx).sum()]), torch.stack([(gx * gy).sum(), (gx * gx).sum()])]).double()
            b = torch.stack([(gy * r).sum(), (gx * r).sum()]).double()
            d = torch.linalg.solve(A, b); dy += float(d[0]); dx += float(d[1])
            if abs(float(d[0])) < 1e-3 and abs(float(d[1])) < 1e-3:
                break
        return dy, dx

    def fshift(self, F, h, w, dy, dx):
        import torch
        ky, kx = self.freqs(h, w)
        return torch.fft.ifft2(F * torch.exp(-2j * np.pi * (ky * dy + kx * dx))).real[:h, :w]


def _rb_card(Y8, flat=0.6):
    med = float(np.median(Y8))
    return med < 56 and float((np.abs(Y8 - med) <= 8).mean()) >= flat and float((Y8 > 110).mean()) >= 0.002


def _rb_find(clip, src):
    """first output frame whose source frame is >= src (binary search on the frame props)"""
    lo, hi = 0, clip.num_frames
    while lo < hi:
        mid = (lo + hi) // 2
        if _rb_src(clip.get_frame(mid)) < src:
            lo = mid + 1
        else:
            hi = mid
    return lo


def rollbuild(clip, cache, src_range, trim=12.0, min_move=0.5, smooth=12.0, refine=0, log=print):
    """build the clean strip of the credit roll inside source frames src_range = (s0, s1 or None) and save it to `cache`.
    refine=N (V2, 2026-12-13): after the first strip, every frame is measured again directly against the strip (not frame
    to frame) and the strip rebuilt, N times. The frame-to-frame path adds up every error: on V2 one wrong match at the
    roll start (4.8 px sideways in a purely vertical roll) shifted the rest of the path and the rebuilt letters slid
    sideways / were cut. 0 = the original method (S2, delivered)."""
    import torch, time, os
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fshift, pc, lk = _rb_tools(dev)
    fmt = clip.format; bits = fmt.bits_per_sample; k8 = 255.0 / ((1 << bits) - 1)
    sw, sh = fmt.subsampling_w, fmt.subsampling_h
    W, H = clip.width, clip.height
    s0, s1 = src_range
    a = _rb_find(clip, int(s0)); b = clip.num_frames - 1 if s1 is None else _rb_find(clip, int(s1)) - 1
    n = b - a + 1
    log(f"Credit roll: analysing output frames {a}-{b} ({n} frames)...")
    pw, ph = W >> sw, H >> sh
    fs = W * H + 2 * pw * ph
    tmp = cache + ".frames.tmp"
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=(n, fs))
    card = np.zeros(n, bool); mot = np.zeros((n, 2)); srcn = np.zeros(n, np.int64)
    prev = None; t0 = time.time()
    if n <= 0:
        log("Credit roll: the range holds no frames - nothing rebuilt"); del mm; os.remove(tmp); return None
    for k, f in enumerate(clip[a:b + 1].frames(prefetch=16, backlog=48)):
        Y = np.asarray(f[0]); U = np.asarray(f[1]); V = np.asarray(f[2])
        mm[k, :W * H] = Y.ravel(); mm[k, W * H:W * H + pw * ph] = U.ravel(); mm[k, W * H + pw * ph:] = V.ravel()
        srcn[k] = _rb_src(f)
        y8 = Y.astype(np.float32) * k8
        card[k] = _rb_card(y8)
        y = torch.from_numpy(y8).to(dev)
        if prev is not None:
            dy0, dx0, _ = pc(prev[40:-40, 40:-40], y[40:-40, 40:-40])        # moves this frame onto the previous one
            dy, dx = lk(prev, y, dy0, dx0)
            mot[k] = (dy, dx)
        prev = y
        if k % 500 == 0 and k:
            log(f"  {k}/{n} frames ({k / (time.time() - t0):.1f} fps)")
    mm.flush()
    moving = card & (np.abs(mot[:, 0]) >= min_move)
    # the roll = the longest run of moving text-on-black frames (gaps of up to 3 frames bridged)
    runs, st, gap = [], None, 0
    for k in range(n):
        if moving[k]:
            st = k if st is None else st; gap = 0; end = k
        elif st is not None:
            gap += 1
            if gap > 3:
                runs.append((st, end)); st = None
    if st is not None:
        runs.append((st, end))
    if not runs:
        log("Credit roll: no moving roll found - nothing rebuilt"); del mm; os.remove(tmp); return None
    r0, r1 = max(runs, key=lambda r: r[1] - r[0])
    sp = np.median(mot[r0 + 1:r1 + 1, 0])
    log(f"Credit roll: frames {a + r0}-{a + r1} move {-sp:.3f} px/frame")
    P = np.zeros(n); X = np.zeros(n)
    for k in range(r0 + 1, r1 + 1):
        P[k] = P[k - 1] + mot[k, 0]; X[k] = X[k - 1] + mot[k, 1]
    P -= P[r0]; X -= X[r0]
    # strip coordinates: strip row = frame row + P (mot = shift moving a frame onto the one before: P grows as the roll moves up)
    SH = int(np.ceil(P[r0:r1 + 1].max())) + H + 8; E = 4

    def frame(k, pl):
        row = mm[k]
        arr = row[:W * H].reshape(H, W) if pl == 0 else (row[W * H:W * H + pw * ph] if pl == 1 else row[W * H + pw * ph:]).reshape(ph, pw)
        return torch.from_numpy(arr.astype(np.float32)).to(dev)

    def accumulate(pl, ref=None, T=None):
        s_y, s_x = (1, 1) if pl == 0 else (1 << sh, 1 << sw)
        h, w = (H, W) if pl == 0 else (ph, pw)
        acc = torch.zeros((SH // s_y + 4, w), device=dev); cnt = torch.zeros_like(acc)
        for k in range(r0, r1 + 1):
            p = P[k] / s_y; x = X[k] / s_x; ip = int(np.floor(p))
            g = fshift(frame(k, pl), p - ip, x)[E:h - E, E:w - E]
            rows = slice(ip + E, ip + h - E)
            wgt = torch.ones_like(g) if ref is None else ((g - ref[rows, E:w - E]).abs() < T).float()
            acc[rows, E:w - E] += g * wgt; cnt[rows, E:w - E] += wgt
        return acc / cnt.clamp(min=1), cnt
    T = trim / k8
    for it in range(int(refine)):
        # absolute re-measure: each frame vs the luma strip drawn at its current position (P, X) -> correction (dy, dx)
        m0, _ = accumulate(0); S0, _ = accumulate(0, m0, T)
        dP = np.zeros(n); dX = np.zeros(n); ok = 0
        for k in range(r0, r1 + 1):
            p = P[k]; ip = int(np.floor(p))
            blk = torch.zeros((H + 4, W), device=dev); seg = S0[max(ip, 0):ip + H + 4]
            if seg.shape[0] == 0:
                continue
            blk[max(ip, 0) - ip:max(ip, 0) - ip + seg.shape[0]] = seg
            ref = fshift(blk, -(p - ip), -X[k])[:H]
            try:
                dy, dx = lk(ref, frame(k, 0))
            except Exception:                                                     # noqa: BLE001 - singular (almost no text)
                continue
            if np.isfinite(dy) and np.isfinite(dx) and abs(dy) < 8 and abs(dx) < 8:
                dP[k], dX[k] = dy, dx; ok += 1
        P[r0:r1 + 1] += dP[r0:r1 + 1]; X[r0:r1 + 1] += dX[r0:r1 + 1]
        P -= P[r0:r1 + 1].min(); X -= np.median(X[r0:r1 + 1])
        SH = int(np.ceil(P[r0:r1 + 1].max())) + H + 8
        log(f"Credit roll: refine {it + 1}/{int(refine)}: {ok} frames re-measured against the strip, "
            f"correction median |dy| {np.median(np.abs(dP[r0:r1 + 1])):.3f} |dx| {np.median(np.abs(dX[r0:r1 + 1])):.3f}, "
            f"max |dy| {np.abs(dP).max():.2f} |dx| {np.abs(dX).max():.2f}; sideways path now {X[r0:r1 + 1].min():.2f}..{X[r0:r1 + 1].max():.2f} px")
    strips, counts = [], []
    for pl in range(3):
        m0, _ = accumulate(pl)
        st_, c_ = accumulate(pl, m0, T)
        strips.append(st_.cpu().numpy()); counts.append(c_.cpu().numpy().astype(np.uint16))
    # smooth path over the roll (Gaussian, `smooth` frames) - even motion, keeps a slow start / stop
    t = np.arange(r0, r1 + 1)
    def gsm(v):
        r = int(3 * smooth); kk = np.exp(-0.5 * (np.arange(-r, r + 1) / smooth) ** 2); kk /= kk.sum()
        vp = np.concatenate([2 * v[0] - v[r:0:-1], v, 2 * v[-1] - v[-2:-r - 2:-1]])
        return np.convolve(vp, kk, mode="valid")
    Ps = np.full(n, np.nan); Xs = np.full(n, np.nan)
    Pq, Xq = P[r0:r1 + 1].copy(), X[r0:r1 + 1].copy()
    if refine:
        # the OUTPUT path ignores frames that sit off the path of their neighbours (V2 39769, first roll frame: 4 px left and
        # 3 px low; smoothed in, it slid the first second of the rebuilt roll sideways). Their own position (Pm/Xm) still
        # serves the guard.
        from scipy.ndimage import median_filter
        kk = np.arange(len(Pq), dtype=np.float64); sp_ = np.median(np.diff(Pq))
        for v, sl in ((Pq, sp_), (Xq, 0.0)):
            dt = v - sl * kk; med = median_filter(dt, 15, mode="mirror"); out = np.abs(dt - med) > 0.75
            v[out] = med[out] + sl * kk[out]
            log(f"Credit roll: {int(out.sum())} frames off the path left out of the smoothed {'vertical' if sl else 'sideways'} path")
    Ps[r0:r1 + 1] = gsm(Pq); Xs[r0:r1 + 1] = gsm(Xq)
    # text-on-black frames just before the roll (first lines coming in): the path continued backwards at the starting speed
    q0 = r0
    while q0 > 0 and card[q0 - 1] and r0 - q0 < 48:
        q0 -= 1
    v0 = (Ps[min(r0 + 24, r1)] - Ps[r0]) / max(1, min(24, r1 - r0)); vx = (Xs[min(r0 + 24, r1)] - Xs[r0]) / max(1, min(24, r1 - r0))
    for k in range(q0, r0):
        Ps[k] = Ps[r0] - v0 * (r0 - k); Xs[k] = Xs[r0] - vx * (r0 - k)
    Pm = P.copy(); Xm = X.copy(); Pm[q0:r0] = Ps[q0:r0]; Xm[q0:r0] = Xs[q0:r0]
    np.savez(cache + ".tmp.npz", Y=strips[0], U=strips[1], V=strips[2], cY=counts[0], cC=counts[1],
             first=a + q0, last=a + r1, Ps=Ps[q0:r1 + 1], Xs=Xs[q0:r1 + 1], Pm=Pm[q0:r1 + 1], Xm=Xm[q0:r1 + 1], srcn=srcn[q0:r1 + 1],
             W=W, H=H, bits=bits, sw=sw, sh=sh, trim=trim)
    os.replace(cache + ".tmp.npz", cache)
    del mm
    try:
        os.remove(tmp)
    except OSError:
        pass
    log(f"Credit roll: strip of {SH} rows from {r1 - r0 + 1} frames saved ({cache}); frames {a + q0}-{a + r1} will be rebuilt")
    return cache


def rollrebuild(clip, cache, src_range=None, cover=20, area_thr=10.0, nbcheck=False, measured=False):
    """draw the credit roll frames from the strip rollbuild saved (see above); every other frame passes untouched.
    No cache yet (or a different clip): the clip is returned unchanged.
    Where a frame differs from the strip (area_thr) it keeps its own pixels (something that is not part of the roll).
    nbcheck=True (V2, 2026-12-13): it keeps them only where that content stands still on screen (same as a neighbour frame
    at the same position). Broken letters moving with the roll (V2: field-matched / comb-repaired frames -> half-grey
    flickering letters) are then drawn from the strip like the rest; logos / captions that stay put are kept.
    False = S2 as delivered.
    measured=True (V4, 2026-12-14): each frame is drawn at its own measured position, not on the smoothed path. For a roll
    whose steps are uneven (V4: 24p and 30p frames mixed, 1.7-4.9 px a frame) the smoothed path is up to ~4 px off the
    frame's content, and the pixels the frame keeps then sit beside strip letters drawn elsewhere (broken letters).
    The vertical motion stays as on the disc; the sideways position stays smoothed."""
    import os, sys
    if not cache or not os.path.isfile(cache):
        print(f"rollrebuild: no roll strip ({cache}) - roll left as it is", file=sys.stderr)
        return clip
    d = dict(np.load(cache))
    if int(d["W"]) != clip.width or int(d["H"]) != clip.height or int(d["bits"]) != clip.format.bits_per_sample:
        print("rollrebuild: the strip was built for another clip - roll left as it is", file=sys.stderr)
        return clip
    import torch, torch.nn.functional as Fn
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fshift, _, _ = _rb_tools(dev)
    first, last = int(d["first"]), int(d["last"])
    W, H = clip.width, clip.height; sw, sh = int(d["sw"]), int(d["sh"])
    mx = float((1 << clip.format.bits_per_sample) - 1); k8 = 255.0 / mx
    S = [torch.from_numpy(d[c].astype(np.float32)).to(dev) for c in ("Y", "U", "V")]
    CY = torch.from_numpy(d["cY"].astype(np.float32)).to(dev); CC = torch.from_numpy(d["cC"].astype(np.float32)).to(dev)
    Ps, Xs, Pm, Xm, srcn = d["Ps"], d["Xs"], d["Pm"], d["Xm"], d["srcn"]
    if measured:
        Ps = Pm   # vertical only: the sideways measure is noise (~0.3 px) on a roll that does not move sideways
    T = area_thr / k8

    def window(src, p, x, h, w, sy, sx):
        p = p / sy; x = x / sx; ip = int(np.floor(p)); lo = max(ip, 0)
        blk = torch.zeros((h + 4, w), device=dev)
        seg = src[lo:ip + h + 4]
        if seg.shape[0] > 0:
            blk[lo - ip:lo - ip + seg.shape[0]] = seg
        return fshift(blk, -(p - ip), -x)[:h]

    def proc(n, f):
        if nbcheck:
            f, fp, fn_ = f
        if n < first or n > last:
            return f
        k = n - first
        if _rb_src(f) != int(srcn[k]):                    # not the frame the strip was built for: leave it
            return f
        with _RB_LOCK, torch.no_grad():
            o = torch.from_numpy(np.asarray(f[0]).astype(np.float32)).to(dev)
            cov = window(CY, Ps[k], Xs[k], H, W, 1, 1) > cover
            bl = lambda z: Fn.avg_pool2d(z[None, None], 9, 1, 4, count_include_pad=False)

            def badmask(img, kk):
                Rk = window(S[0], Pm[kk], Xm[kk], H, W, 1, 1)
                dv = Fn.avg_pool2d((bl(img) - bl(Rk)).abs(), 15, 1, 7, count_include_pad=False)[0, 0]
                return Fn.max_pool2d((dv > T).float()[None, None], 9, 1, 4)[0, 0]
            bad = badmask(o, k)
            if nbcheck and float(bad.max()) > 0:
                # kept only where the frame's own content stands still on screen (matches a neighbour frame at the SAME
                # position): what is not part of the roll (a logo, a caption) does not move; roll letters move ~3 px a
                # frame, so a broken letter (also broken a little in its neighbours, V2 39964-39966) is drawn from the strip.
                still = torch.zeros_like(bad)
                for g in (fp, fn_):
                    gg = torch.from_numpy(np.asarray(g[0]).astype(np.float32)).to(dev)
                    ds = Fn.avg_pool2d((o - gg).abs()[None, None], 5, 1, 2, count_include_pad=False)[0, 0]   # sharp: a 3 px move of a letter counts
                    still = torch.maximum(still, (ds <= T).float())
                bad = bad * still          # not spread: the still black around a letter must not cover the letter itself
            use = Fn.avg_pool2d((cov.float() * (1 - bad))[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
            fo = f.copy()
            for pl in range(3):
                arr = np.asarray(f[pl]); h, w = arr.shape
                sy, sx = (1, 1) if pl == 0 else (1 << sh, 1 << sw)
                R = window(S[pl], Ps[k], Xs[k], h, w, sy, sx)
                if pl == 0:
                    u = use
                else:
                    cc = (window(CC, Ps[k], Xs[k], h, w, sy, sx) > cover).float()
                    cc = -Fn.max_pool2d(-Fn.pad(cc[None, None], (2, 2, 2, 2)), 5, 1, 0)[0, 0]
                    cc[:4] = 0; cc[-4:] = 0; cc[:, :4] = 0; cc[:, -4:] = 0
                    u = Fn.avg_pool2d(use[None, None], (sy, sx), (sy, sx))[0, 0][:h, :w] * cc
                oo = o if pl == 0 else torch.from_numpy(arr.astype(np.float32)).to(dev)
                q = (oo + (R - oo) * u).round().clamp(0, mx).cpu().numpy().astype(arr.dtype)
                np.copyto(np.asarray(fo[pl]), q)
            fo.props["_RollRebuilt"] = 1
        return fo

    if nbcheck:
        prv = clip[0] + clip[:-1]; nxt = clip[1:] + clip[-1]
        return core.std.ModifyFrame(clip, [clip, prv, nxt], proc)
    return core.std.ModifyFrame(clip, clip, proc)


# ---------------------------------------------------------------------------------------------------------------------------


# ---- de-alias of sloped thin lines (2026-12-18): "beads" / combing on window bars, rails, panel lines ----
# A thin straight stroke at a shallow slope is sampled by each field only every 2 rows, so its brightness pulses once per
# 2-row phase cycle (every 2/|slope| px) along the line (S1 7:47-7:52 window bars: 75-96 % of the bead variation is that
# rhythm; the fields themselves line up to 0.1 row). Per pixel: slope from long straight edges of the drawing (sub-pixel
# vertical-gradient peaks linked column to column, straight over 41 px to 0.2 px, painted +-7 rows), Lanczos samples along
# that slope over >= 3 cycles until a real crossing edge (steep, >= 5 rows tall), least squares on the rhythm's harmonics
# (0.5, 1, 1.5 x the 1-row rate) plus a quadratic trend, and ONLY the phase-locked part is subtracted; the rest of the line
# (its mass, centre, real variation) stays. Gated by amplitude (2-5 levels) and by the share of the variation the rhythm
# explains (0.55-0.75); |slope| 0.065-0.5 (flatter lines have beads longer than the window can prove); real objects spaced
# like the rhythm (lamps) are told apart by the 5-row band mean (see _dl_delta). Pixels it does not
# correct are bit-identical. 821 harvested frames: median changed area 0.001 %; bars ripple 30 -> 18, line mass unchanged.
_DEALIAS_LOCK = _th.Lock()


def _dl_edge_slopes(y, g_min=12.0, link=0.7, win=41, res_max=0.2, s_lo=0.02, s_hi=0.55, reach=7.0):
    """slope map from long straight edges: sub-pixel vertical-gradient peaks, mutual-nearest linking column to column, straight fits over `win` chain points by
    walking the links, chain ends take the nearest full window's fit, then the same painting."""
    from scipy import ndimage as ndi
    H, W = y.shape
    g = ndi.gaussian_filter(y, 0.8)
    gy = np.zeros_like(g); gy[1:-1] = (g[2:] - g[:-2]) / 2
    a = np.abs(gy)
    pk = (a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:]) & (a[1:-1] > g_min)
    rr, cc = np.nonzero(pk); rr = rr + 1
    gm, g0, gp = gy[rr - 1, cc], gy[rr, cc], gy[rr + 1, cc]
    den = gm - 2 * g0 + gp
    off = np.where(np.abs(den) > 1e-6, 0.5 * (gm - gp) / np.where(np.abs(den) > 1e-6, den, 1.0), 0.0).clip(-0.5, 0.5)
    ysub = rr + off; sgn = np.sign(g0)
    order = np.lexsort((ysub, cc)); cc, ysub, sgn = cc[order], ysub[order], sgn[order]
    N = len(cc); nxt = np.full(N, -1); prv = np.full(N, -1)
    starts = np.searchsorted(cc, np.arange(W + 1))
    for x in range(W - 1):
        A = np.arange(starts[x], starts[x + 1]); B = np.arange(starts[x + 1], starts[x + 2])
        if len(A) == 0 or len(B) == 0:
            continue
        d = np.abs(ysub[A][:, None] - ysub[B][None, :]); d[sgn[A][:, None] != sgn[B][None, :]] = np.inf
        ab = np.argmin(d, 1); ba = np.argmin(d, 0)
        ok = (d[np.arange(len(A)), ab] < link) & (ba[ab] == np.arange(len(A)))
        nxt[A[ok]] = B[ab[ok]]; prv[B[ab[ok]]] = A[ok]
    h = win // 2
    X = np.zeros((N, win)); Y = np.zeros((N, win)); full = np.ones(N, bool)
    X[:, h] = cc; Y[:, h] = ysub
    cur = np.arange(N)
    for k in range(1, h + 1):
        cur = np.where(cur >= 0, nxt[np.maximum(cur, 0)], -1); cur = np.where(full, cur, -1); full &= cur >= 0
        X[:, h + k] = np.where(cur >= 0, cc[np.maximum(cur, 0)], 0); Y[:, h + k] = np.where(cur >= 0, ysub[np.maximum(cur, 0)], 0)
    cur = np.arange(N)
    for k in range(1, h + 1):
        cur = np.where(cur >= 0, prv[np.maximum(cur, 0)], -1); cur = np.where(full, cur, -1); full &= cur >= 0
        X[:, h - k] = np.where(cur >= 0, cc[np.maximum(cur, 0)], 0); Y[:, h - k] = np.where(cur >= 0, ysub[np.maximum(cur, 0)], 0)
    xm = X.mean(1, keepdims=True); ym = Y.mean(1, keepdims=True)
    sl = ((X - xm) * (Y - ym)).sum(1) / np.maximum(((X - xm) ** 2).sum(1), 1e-9)
    res = np.sqrt((((Y - ym) - sl[:, None] * (X - xm)) ** 2).mean(1))
    good = full & (res <= res_max) & (np.abs(sl) >= s_lo) & (np.abs(sl) <= s_hi)
    fs = np.where(full, sl, np.nan); fg = np.where(full, good, False)
    # chain end points: take the nearest full window along the chain (walk inward up to h links)
    for links in (nxt, prv):
        cur = np.arange(N); val_s = fs.copy(); val_g = fg.copy()
        for k in range(1, h + 1):
            cur = np.where(cur >= 0, links[np.maximum(cur, 0)], -1)
            take = np.isnan(val_s) & (cur >= 0) & full[np.maximum(cur, 0)]
            val_s = np.where(take, sl[np.maximum(cur, 0)], val_s); val_g = np.where(take, good[np.maximum(cur, 0)], val_g)
        miss = np.isnan(fs); fs = np.where(miss & ~np.isnan(val_s), val_s, fs); fg = np.where(miss & ~np.isnan(val_s), val_g, fg)
    p = np.nonzero(fg)[0]
    acc = np.zeros(H * W); wsum = np.zeros(H * W)
    for o in range(-int(reach), int(reach) + 2):
        r = np.floor(ysub[p]).astype(np.int64) + o
        ok = (r >= 0) & (r < H)
        w = np.exp(-((r - ysub[p]) / (reach / 1.5)) ** 2) * ok
        idx = np.clip(r, 0, H - 1) * W + cc[p]
        np.add.at(acc, idx[ok], (w * fs[p])[ok]); np.add.at(wsum, idx[ok], w[ok])
    acc = acc.reshape(H, W); wsum = wsum.reshape(H, W)
    return np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), 0.0), wsum


def _dl_cross(yt):
    import torch, torch.nn.functional as F
    k = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=yt.device) / 8.0
    x = F.pad(yt[None, None], (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(x, k[None, None])[0, 0]; gy = F.conv2d(x, k.t()[None, None])[0, 0]
    E = ((gx.abs() > 12) & (gx.abs() > 0.75 * gy.abs())).float()
    Ed = F.max_pool2d(E[None, None], (1, 5), stride=1, padding=(0, 2))[0, 0]          # a slanted crossing drifts <= 2 px in 5 rows
    run = F.avg_pool2d(Ed[None, None], (5, 1), stride=1, padding=(2, 0))[0, 0] >= 0.999  # 5 rows in a row
    tall = F.max_pool2d(run.float()[None, None], (5, 1), stride=1, padding=(2, 0))[0, 0] * E  # pixels of such runs
    return F.max_pool2d(tall[None, None], 3, stride=1, padding=1)[0, 0] > 0


def _dl_phase_fit(yt, ys_, xs_, s, Kmax, cross, cycles, harm=(0.5, 1.0, 1.5), chunk=20000):
    """batched phase_fit_t: all offsets of both sides at once (chunks of pixels to bound memory); same maths."""
    import torch
    H, W = yt.shape; dev = yt.device; NB = 3 + 2 * len(harm); fmin = min(harm); nh = len(harm)
    yf = yt.reshape(-1)
    ks = torch.arange(1, Kmax + 1, device=dev, dtype=torch.float32)
    outs = []
    for a in range(0, ys_.numel(), chunk):
        yy, xx, ss = ys_[a:a + chunk], xs_[a:a + chunk], s[a:a + chunk]; n = yy.numel()
        Kp = torch.clamp(torch.ceil(cycles / 2 / torch.clamp(ss.abs() * fmin, min=1e-3)), 6, Kmax)
        w = torch.where(ks[None, :] <= Kp[:, None], 0.5 + 0.5 * torch.cos(np.pi * ks[None, :] / (Kp[:, None] + 1)), torch.zeros((), device=dev))
        v0 = yt[yy, xx]
        Vs, Ws, Ps, Kk = [v0[:, None]], [torch.ones(n, 1, device=dev)], [torch.zeros(n, 1, device=dev)], [torch.zeros(n, 1, device=dev)]
        for sg in (1, -1):
            kk = sg * ks[None, :]
            xk = xx[:, None] + (sg * ks[None, :]).long(); yk = yy[:, None].float() + ss[:, None] * kk
            inside = (xk >= 0) & (xk < W) & (yk >= 1) & (yk < H - 2)
            xr = xk.clamp(0, W - 1); yr = torch.round(yk).long().clamp(0, H - 1)
            ok = inside & ~cross[yr, xr]
            alive = torch.cumprod(ok.to(torch.int32), 1).bool()
            y0 = torch.floor(yk); fr = yk - y0; y0 = y0.long()
            v = torch.zeros_like(yk); wsum = torch.zeros_like(yk)
            for o in range(-2, 4):
                t = fr - o; lw = torch.where(t.abs() < 3, torch.sinc(t) * torch.sinc(t / 3), torch.zeros((), device=dev))
                v += lw * yf[(y0 + o).clamp(0, H - 1) * W + xr]; wsum += lw
            Vs.append(v / wsum); Ws.append(torch.where(alive, w, torch.zeros((), device=dev)))
            Ps.append(2 * np.pi * ss[:, None] * kk); Kk.append(kk.expand(n, -1) / 20.0)
        V = torch.cat(Vs, 1) - v0[:, None]; Wt = torch.cat(Ws, 1); Ph = torch.cat(Ps, 1); KK = torch.cat(Kk, 1)
        b = [torch.ones_like(Ph)]
        for f in harm:
            b += [torch.cos(f * Ph), torch.sin(f * Ph)]
        b += [KK, KK * KK]
        Bm = torch.stack(b, -1)                                            # (n, 1 + 2K, NB)
        G = torch.einsum("nk,nki,nkj->nij", Wt, Bm, Bm); R = torch.einsum("nk,nk,nki->ni", Wt, V, Bm)
        S0 = Wt.sum(1); Sv = (Wt * V).sum(1); Svv = (Wt * V * V).sum(1); span = (Wt[:, 1:] > 0).float().sum(1)
        coef = torch.linalg.solve(G + torch.eye(NB, device=dev) * 1e-4, R[..., None])[..., 0]
        mean = Sv / S0; var = torch.clamp(Svv / S0 - mean ** 2, min=0)
        fit_mean = (G[:, 0, :] * coef).sum(1) / S0
        fitted_var = torch.clamp(torch.einsum("ni,nij,nj->n", coef, G, coef) / S0 - fit_mean ** 2, min=0)
        resid = torch.clamp(var - fitted_var, min=0)
        it = [0, NB - 2, NB - 1]
        Gt = G[:, it][:, :, it]; Rt = R[:, it]
        ct = torch.linalg.solve(Gt + torch.eye(3, device=dev) * 1e-4, Rt[..., None])[..., 0]
        fm_t = (Gt[:, 0, :] * ct).sum(1) / S0
        fv_t = torch.clamp(torch.einsum("ni,nij,nj->n", ct, Gt, ct) / S0 - fm_t ** 2, min=0)
        var = torch.clamp(var - fv_t, min=0)
        locked0 = coef[:, 1:1 + 2 * nh:2].sum(1); amp = torch.sqrt((coef[:, 1:1 + 2 * nh] ** 2).sum(1))
        enough = span >= cycles / torch.clamp(ss.abs() * fmin, min=1e-3)       # three FULL cycles (Astra r13)
        outs.append((locked0, var, resid, amp, enough))
    return tuple(torch.cat([o[i] for o in outs]) for i in range(5))


def _dl_delta(y, Kmax=48, s_lo=0.065, s_hi=0.5, amp0=2.0, amp1=5.0, fit0=0.55, fit1=0.75, cycles=3.0, w_min=0.1,
              band0=0.55, band1=0.70, bwin=(7, 61)):
    """correction to add to y (8-bit-scale float luma); exactly 0 where nothing is corrected.
    Band gate (S2 5630-5644: lamps on a walkway spaced like the rhythm): an aliasing bead mostly moves the line's light between
    rows, so the 5-row band mean along the line keeps much less of the rhythm (bars: ratio ~0.43); real objects on a line
    carry it in the band mean too (lamps ~0.80). Ratio averaged along the line (amplitude-weighted, bwin), full correction
    at <= band0, none at >= band1. Lamps: max change <= 0.55 levels; bead lines keep 95-100 % of the
    correction (lowest: V3 15480 90 %, S1 29640 84 %, where some lines carry real detail). Astra r14: GO."""
    import torch, torch.nn.functional as F
    slope_e, wgt = _dl_edge_slopes(y)                 # numpy, outside the GPU lock
    with _DEALIAS_LOCK, torch.no_grad():
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).to(dev)
        cross = _dl_cross(yt)
        st = torch.from_numpy(slope_e.astype(np.float32)).to(dev); wt = torch.from_numpy(wgt.astype(np.float32)).to(dev)
        cand = ~cross & (wt > w_min) & (st.abs() >= s_lo) & (st.abs() <= s_hi)
        ys_, xs_ = torch.nonzero(cand, as_tuple=True)
        if ys_.numel() == 0:
            return None
        s_ = st[ys_, xs_]
        locked0, var, resid, amp, enough = _dl_phase_fit(yt, ys_, xs_, s_, Kmax, cross, cycles)
        frac = torch.clamp(1 - resid / (var + 1e-3), 0, 1)
        g = torch.clamp((amp - amp0) / (amp1 - amp0), 0, 1) * torch.clamp((frac - fit0) / (fit1 - fit0), 0, 1) * enough.float()
        H, W = y.shape
        sel = g > 0
        if bool(sel.any()):
            yb = F.avg_pool2d(F.pad(yt[None, None], (0, 0, 2, 2), mode="replicate"), (5, 1), stride=1)[0, 0]
            _, _, _, ampb, _ = _dl_phase_fit(yb, ys_[sel], xs_[sel], s_[sel], Kmax, cross, cycles)
            Wm = torch.zeros(H, W, device=dev); RW = torch.zeros(H, W, device=dev)
            w_ = g[sel] * amp[sel]
            Wm[ys_[sel], xs_[sel]] = w_; RW[ys_[sel], xs_[sel]] = w_ * ampb / torch.clamp(amp[sel], min=1e-3)
            ph, pw = bwin[0] // 2, bwin[1] // 2
            bx = lambda a: F.avg_pool2d(F.pad(a[None, None], (pw, pw, ph, ph), mode="constant"), tuple(bwin), stride=1)[0, 0]
            R = bx(RW) / torch.clamp(bx(Wm), min=1e-12)
            g = g * torch.clamp((band1 - R[ys_, xs_]) / (band1 - band0), 0, 1)
        M = torch.zeros(H, W, device=dev); C = torch.zeros(H, W, device=dev)
        M[ys_, xs_] = g; C[ys_, xs_] = locked0
        ok = M > 0                                    # only pixels that passed every gate themselves (Astra r13)
        M = -F.max_pool2d(-F.max_pool2d(M[None, None], (1, 3), stride=1, padding=(0, 1)), (1, 3), stride=1, padding=(0, 1))[0, 0]
        M = F.avg_pool2d(F.pad(M[None, None], (2, 2, 1, 1), mode="constant"), (3, 5), stride=1)[0, 0] * ok
        return (-M * C).cpu().numpy()


# ---- field alignment (2026-12-18) ----
# The disc capture puts every FIELD at its own sideways position: a whole-field timing error, different for every field, up to
# ~0.5 px between the two fields of one film frame (S1 still title card 8100-8160: field positions sd 0.13 px, top vs bottom up to
# 0.39 px; 402 comb-flagged S1 frames: |offset| median 0.25 px, the same in every band of the picture to 0.01-0.03 px).  Woven, it
# is a fine zipper on every vertical edge, and the comb safety net took it for combing: S1 flagged 3222 frames, most of them
# correct film pairs, and rebuilt those areas from ONE field - the beads on the S1 7:47 window bars (user 2026-12-18 "combing").
# Here each output frame's bottom field is measured against its top field (per tile, a straight line across the line) and both
# are moved half way (Lanczos-8 per column, a sub-pixel resample of the rows; offset 0 = exact copy), BEFORE the comb detection.
# Frames that are not one rigid offset (a layer moving between the fields, real combing, credits) are left alone and still
# flagged and repaired as before; a local guard keeps the captured weave wherever the aligned one would comb more. Astra r16 GO.
def _fa_ramp(width, sx, keep, edge, fade):
    """per column (plane of `width` columns, sx luma px per column): 0 on the border + its edge, rising to 1 over `fade` px"""
    x = (np.arange(width, dtype=np.float32) + 0.5) * sx
    W = width * sx
    wl = (x - (int(keep[0]) + edge)) / fade
    wr = ((W - int(keep[1]) - edge) - x) / fade
    return np.clip(np.minimum(wl, wr), 0.0, 1.0).astype(np.float32)


def _fa_lanczos(t, taps=8):
    w = np.sinc(t) * np.sinc(t / taps)
    w[np.abs(t) >= taps] = 0.0
    return w


def _fa_cshift(a, s, taps=8):
    """rows of a moved right by a constant s px (Lanczos-8, reflected ends): out[x] = a(x - s); |s| < 1.5"""
    m = np.arange(-taps - 1, taps + 2)
    w = _fa_lanczos(-s - m.astype(np.float64), taps)
    from scipy import ndimage as ndi
    return ndi.correlate1d(np.asarray(a, dtype=np.float32), (w / w.sum()).astype(np.float32), axis=1, mode="reflect")


def _fa_warp(a, s, taps=8):
    """rows of a moved right by s[x] px, column by column (Lanczos-8, reflected ends): out[:, x] = a(x - s[x]); s = 0 copies exactly"""
    a = np.asarray(a, dtype=np.float32)
    W = a.shape[1]
    src = np.arange(W, dtype=np.float64) - np.asarray(s, dtype=np.float64)
    i0 = np.floor(src).astype(np.int64)
    out = np.zeros(a.shape, dtype=np.float32)
    ws, ids = [], []
    for k in range(-taps + 1, taps + 1):
        idx = i0 + k
        ws.append(_fa_lanczos(src - idx, taps))
        idx = np.abs(idx)
        ids.append(np.where(idx > W - 1, 2 * (W - 1) - idx, idx))
    norm = np.sum(ws, axis=0)
    for w, idx in zip(ws, ids):
        out += a[:, idx] * (w / norm).astype(np.float32)[None]
    return out


def _fa_grid(T, B, band=24, cols=8, margin=24, edge_min=4.0, it=4):
    """per tile (`band` field rows x 1/cols of the width): the shift that puts B on T (T interpolated onto B's rows), 1-D
    Lucas-Kanade on low-passed fields. Returns column centres (px) and the band x column grid (nan = too little detail)"""
    from scipy import ndimage as ndi
    T = ndi.gaussian_filter(np.asarray(T, dtype=np.float32), (0.7, 0.6))
    B = ndi.gaussian_filter(np.asarray(B, dtype=np.float32), (0.7, 0.6))
    Ti = (T + np.roll(T, -1, 0)) / 2
    xs = np.linspace(margin, T.shape[1] - margin, cols + 1).astype(int)
    r0s = list(range(6, T.shape[0] - band - 6, band))
    E = np.full((len(r0s), cols), np.nan, dtype=np.float64)
    pad = 12
    for bi, r0 in enumerate(r0s):
        for c in range(cols):
            x0, x1 = int(xs[c]), int(xs[c + 1])
            A = Ti[r0:r0 + band, x0:x1]
            Bb = B[r0:r0 + band, max(0, x0 - pad):x1 + pad]
            o0 = x0 - max(0, x0 - pad)
            s = 0.0
            for _ in range(it):
                Bs = _fa_cshift(Bb, s)[:, o0:o0 + (x1 - x0)]
                gx = np.gradient(Bs, axis=1)
                den = float((gx * gx).sum())
                if den < 1e-3:
                    s = np.nan
                    break
                ds = float(np.clip(-(gx * (A - Bs)).sum() / den, -0.5, 0.5))
                s += ds
                if abs(ds) < 1e-3:
                    break
            if not np.isnan(s) and den / A.size >= edge_min and abs(s) < 1.5:
                E[bi, c] = s
    return (xs[:-1] + xs[1:]) / 2.0, E


def _fa_profile(T, B, band_tol=0.20, tile_tol=0.15, **kw):
    """the field offset as a function of x: one robust straight line a + b*x through all tiles (Theil-Sen; a constant when the
    tiles cover fewer than 3 columns). Sampled S1/S2/V2 frames: across the line the offset differs by 0.07-0.11 px typically,
    0.17-0.20 at p90, and a line leaves 0.03-0.05 px; a title on black has detail in one band only (S1 6532: +0.19 .. -0.14 across
    the line in its one band - a slope, not scatter). The frame must be RIGID: no band and no column (>= 3 tiles) may sit more than
    band_tol px off the line (median of its tiles) and the tiles may not scatter by more than tile_tol (MAD) - otherwise None and
    the frame is left as it is (V2 27510-27528: a layer moves between the fields over a still foreground, the bottom band +0.1 px,
    the rest -0.2..-0.5; aligned, the foreground combed). Noisy tiles around one clear offset are fine (S1 23092: -0.64..+0.19,
    centred on -0.25, worst group 0.15; the V2 layer-motion frames 0.25-0.44, S1 12159 real combing 0.26; what a rigid frame
    still gets wrong locally is caught by the local guard in field_align). Returns (offset over the luma columns or None, info)"""
    xc, E = _fa_grid(T, B, **kw)
    W = T.shape[1]
    bi, ci = np.nonzero(np.isfinite(E))
    v = E[bi, ci]
    x = xc[ci]
    info = {"tiles": int(v.size)}
    if v.size < 4:
        info["mode"] = "none"
        return None, info
    lo, hi = float(x.min()), float(x.max())
    if np.unique(ci).size >= 3 and hi - lo >= 0.45 * W:            # a slope only from tiles spread over the line (Astra r16)
        dx = x[None, :] - x[:, None]
        dv = v[None, :] - v[:, None]
        k = dx > 0
        slope = float(np.median(dv[k] / dx[k]))
    else:
        slope = 0.0
    icpt = float(np.median(v - slope * x))
    r = v - (icpt + slope * x)
    worst = 0.0
    for ids in (bi, ci):
        for g in np.unique(ids):
            rg = r[ids == g]
            if rg.size >= 3:
                worst = max(worst, abs(float(np.median(rg))))
    scat = float(np.median(np.abs(r - np.median(r))))
    info.update(slope_per100=slope * 100, worst=worst, scatter=scat)
    if worst > band_tol or scat > tile_tol:
        info["mode"] = "nonrigid"
        return None, info
    info["mode"] = "line"
    pitch = (xc[1] - xc[0]) if len(xc) > 1 else W
    xx = np.clip(np.arange(W, dtype=np.float64), lo - pitch / 2, hi + pitch / 2)     # flat beyond the outer tiles: no extrapolation
    return icpt + slope * xx, info


def field_align(clip, keep=(0, 0, 0, 0), edge=4, fade=8, min_off=0.03, max_off=1.0, guard_box=(8, 16),
                        guard_rel=0.15, guard_abs=8.0, guard_blend=(9, 17), **kw):
    """both fields of every frame put on one line (see above). The offset is measured per tile (8 across the line, bands of 24
    field rows) and applied as a straight line across the line (_fa_profile); frames that are not one rigid offset, have too little
    detail or an offset outside min_off..max_off pass through untouched. Frame
    props _FieldAlign = mean applied offset (px, 0 = untouched), _FieldAlignMax = largest |offset|, _FieldAlignKept = share of the
    picture where the captured weave was kept (local guard: aligned interlace energy above captured * (1 + guard_rel) + guard_abs
    over a guard_box, or more of the comb detector's interlace-signature pixels in any 9 x 9 block; blended over guard_blend).
    keep = (left, right, top, bottom) = the disc's crop. The black border and its edge are part of the capture, not of the picture
    (field offset there <= 0.03 px while the picture's is 0.2-0.35 px): moved with the picture they became a zipper the comb
    detection took for combing, and the edge reaches into the kept picture (S1 left edge x 10-18, overshoot at 17; crop 16). So the
    offset is 0 up to `edge` px inside the crop and fades in over the next `fade` px (left and right); the crop's top / bottom rows
    stay as captured (a horizontal edge does not change with a sideways shift). Shifts: Lanczos-8 per column, an exact copy where
    the offset is 0."""
    fmt = clip.format
    ssw = fmt.subsampling_w
    top = (1 << fmt.bits_per_sample) - 1 if fmt.sample_type == vs.INTEGER else None

    sc8 = 255.0 / top if top else 255.0                 # thresholds (edge_min, guard_abs, comb test) are in 8-bit units

    def proc(n, f):
        y = np.asarray(f[0])
        prof, info = _fa_profile(y[0::2] * sc8, y[1::2] * sc8, **kw)
        dst = f.copy()
        big = 0.0 if prof is None else float(np.abs(prof).max())
        if prof is None or big < min_off or big > max_off:
            dst.props["_FieldAlign"] = 0.0
            dst.props["_FieldAlignMax"] = 0.0
            return dst
        W = y.shape[1]
        s_l = prof * _fa_ramp(W, 1, keep, edge, fade)
        # do no harm, locally: where the aligned weave has MORE interlace energy (vertical Nyquist, the comb detectors' measure)
        # than the captured one, the captured weave is kept - an element that does not jitter with the film picture (S1 608-624
        # opening display: rigid grid, yet aligned it gave PSM 61 / 29 vs 17 captured)
        from scipy import ndimage as ndi
        yf = y.astype(np.float32)
        oy = np.empty(yf.shape, dtype=np.float32)
        oy[0::2] = _fa_warp(yf[0::2], -s_l / 2)
        oy[1::2] = _fa_warp(yf[1::2], s_l / 2)

        def nyq(F):
            d = np.zeros(F.shape, dtype=np.float32)
            d[1:-1] = F[:-2] - 2 * F[1:-1] + F[2:]
            return ndi.uniform_filter(d * d, size=guard_box, mode="nearest")

        def combpx(F):
            # the comb safety net's own interlace-signature pixel test (vsgraph._combmask, on 8-bit), as a 9 x 9 count
            F = F * (255.0 / top) if top else F * 255.0
            u, dn, u2, d2 = (np.roll(F, k, 0) for k in (1, -1, 2, -2))
            c = ((F - u) * (F - dn) > 400) & (np.abs(F - u2) < 12) & (np.abs(F - d2) < 12)
            c[:2] = c[-2:] = False
            return ndi.uniform_filter(c.astype(np.float32), size=9, mode="nearest") * 81
        ok = (nyq(oy * sc8) <= nyq(yf * sc8) * (1 + guard_rel) + guard_abs) & (combpx(oy) <= combpx(yf) + 0.5)
        # spread the keep-captured spots by the blend size first, then blend: the captured weave is kept FULLY on every pixel
        # where aligning would add combing (a plain blend let ~90 % of the alignment through there - S1 673 CombFine 51 -> 62)
        m = ndi.uniform_filter(ndi.minimum_filter(ok.astype(np.float32), size=guard_blend, mode="nearest"), size=guard_blend, mode="nearest")
        kept = float((m < 0.5).mean())
        for p in range(fmt.num_planes):
            a = np.asarray(f[p])
            sx = 1 if p == 0 else 1 << ssw
            sy = 1 if p == 0 else 1 << fmt.subsampling_h
            # chroma rows belong to the fields the same way (interlaced sampling); a chroma column sits at luma x = c * sx
            s = s_l if p == 0 else np.interp(np.arange(a.shape[1]) * sx, np.arange(W), s_l) / sx
            if p == 0:
                o = oy
                mp = m
            else:
                o = np.empty(a.shape, dtype=np.float32)
                o[0::2] = _fa_warp(a[0::2], -s / 2)
                o[1::2] = _fa_warp(a[1::2], s / 2)
                mp = ndi.zoom(m, (a.shape[0] / m.shape[0], a.shape[1] / m.shape[1]), order=1, mode="nearest")
            o = a + mp * (o - a)
            if top is not None:
                o = np.clip(np.round(o), 0, top)
            o = o.astype(a.dtype)
            kt, kb = -(-int(keep[2]) // sy), -(-int(keep[3]) // sy)
            if kt: o[:kt] = a[:kt]
            if kb: o[-kb:] = a[-kb:]
            np.copyto(np.asarray(dst[p]), o)
        dst.props["_FieldAlign"] = float(s_l[int(keep[0]) + edge + fade:W - int(keep[1]) - edge - fade].mean())
        dst.props["_FieldAlignMax"] = big
        dst.props["_FieldAlignKept"] = kept
        return dst
    return core.std.ModifyFrame(clip, clip, proc)


# ---- LD dropouts taken out before the comb detection (2026-12-19) ----
# A laserdisc dropout is a burst on ONE line of ONE field: a bright / dark spike, often clipped to 0 / 255, ringing to the right
# (S1 27047 row 112: 255 74 1 104 73 10 64 over paint at 41). Woven it is a one-line interlace signature, so the comb safety
# net takes the frame for combed and rebuilds the area from one field before DropNet (after the IVTC) gets to the dropout.
# Here only the clear ones are taken out, before detection. A burst is a line segment that
#   1. the other field (same film frame) does not predict: |line - clamped cubic of the other field| >= e_t, horizontal high
#      frequency >= hf_t and >= ratio x that of the own field's neighbour lines (the burst is on one line only),
#   2. in an area the other field otherwise predicts well (90th percentile of |residual| on the rows 2-8 away <= nb_t; video-rate
#      combing, scan-line stripes and credits fail it), is short (<= max_len px; a longer one is a drawn line) and stays on its
#      line: at its peak the other field's lines (y-1, y+1) move towards it by at most spread[1] of its height above the own
#      field's lines (y-2, y+2). A dropout is in one field only (-0.20..0.15 on every one checked); anything in the film picture
#      - lights, sparkles, particles, dust specks, texture, text - is blurred over both fields (0.28..2.1),
#   3. with positive temporal evidence: in a neighbouring film frame, motion-compensated from the rows around the burst, the
#      repaired line matches clearly better than the captured one (best of +-1 row / px, so a thin drawn line always finds itself),
#      and no neighbour matches the captured line at least as well as the repaired one (veto). A neighbour that holds the very
#      same field (bit-identical) is ignored.
# Repair: the burst pixels (+1 px) get the other field's clamped cubic; chroma on the burst's chroma line only where it is off by
# >= 3 levels. Every other pixel stays bit-identical. Frame props _DropFix = bursts repaired, _DropFixPx = luma pixels changed.
def _dd_resid(Y):
    """residual of every line against its prediction from the other field (cubic of y-3, y-1, y+1, y+3, clamped to y-1..y+1)"""
    P = Y.copy()
    u1, d1, u3, d3 = Y[2:-4], Y[4:-2], Y[0:-6], Y[6:]
    P[3:-3] = np.clip((9 * (u1 + d1) - (u3 + d3)) / 16, np.minimum(u1, d1), np.maximum(u1, d1))
    e = Y - P
    e[:3] = 0
    e[-3:] = 0
    return e, P


def _dd_bursts(Y, keep, e_t=40.0, hf_t=25.0, ratio=3.0, nb_t=24.0, max_len=40, left=8, right=24, ring_t=10.0,
               spread=(-0.25, 0.15)):
    """[(row, x0, x1, amplitude)] of the dropout candidates of an 8-bit-scaled luma frame (rules 1-2), and its prediction"""
    from scipy import ndimage as ndi
    H, W = Y.shape
    e, P = _dd_resid(Y)
    ahf = np.abs(e - ndi.uniform_filter1d(e, 7, axis=1, mode="nearest"))
    own = ndi.maximum_filter1d(np.maximum(np.roll(ahf, 2, 0), np.roll(ahf, -2, 0)), 9, axis=1)
    loc = ndi.maximum_filter1d(ahf, 7, axis=1)
    c = (np.abs(e) >= e_t) & (loc >= hf_t) & (loc >= ratio * np.maximum(own, 1.0))
    L, R, T, B = (int(v) for v in keep)
    c[:, :L] = False
    if R:
        c[:, W - R:] = False
    c[:max(4, T)] = False
    c[H - max(4, B):] = False
    ae = np.abs(e)
    out = []
    for r in np.unique(np.nonzero(c)[0]):
        xs = np.nonzero(c[r])[0]
        rows = [k for k in range(max(3, r - 8), min(H - 3, r + 9)) if abs(k - r) in (2, 4, 5, 6, 7, 8)]   # not r+-1 / +-3 (their
        for g in np.split(xs, np.nonzero(np.diff(xs) > 6)[0] + 1):                                       # prediction uses line r)
            nb = float(np.percentile(ae[rows, max(0, g[0] - 24):min(W, g[-1] + 25)], 90))
            if nb > nb_t:
                continue
            rt = max(ring_t, 2.5 * nb)
            x0, x1 = int(g[0]), int(g[-1])
            gap, x = 0, x1 + 1
            while x < min(W, int(g[-1]) + right + 1):
                if ae[r, x] >= rt:
                    x1, gap = x, 0
                else:
                    gap += 1
                    if gap > 2:
                        break
                x += 1
            gap, x = 0, x0 - 1
            while x > max(-1, int(g[0]) - left - 1):
                if ae[r, x] >= rt:
                    x0, gap = x, 0
                else:
                    gap += 1
                    if gap > 2:
                        break
                x -= 1
            if x1 - x0 + 1 > max_len:
                continue
            bg = (Y[r - 2, x0:x1 + 1] + Y[r + 2, x0:x1 + 1]) / 2
            a = Y[r, x0:x1 + 1] - bg
            pk = int(np.argmax(np.abs(a)))
            k = slice(max(0, pk - 1), pk + 2)
            sg = np.sign(a[pk])
            sp = max(float((sg * (Y[r - 1, x0:x1 + 1] - bg)[k]).sum()), float((sg * (Y[r + 1, x0:x1 + 1] - bg)[k]).sum()))
            sp /= max(float(np.abs(a[k]).sum()), 1e-3)
            if spread[0] <= sp <= spread[1]:
                out.append((int(r), max(0, x0 - 1), min(W - 1, x1 + 1), float(ae[r, x0:x1 + 1].mean())))
    return out, P


def _dd_evidence(Y, P, Np, r, x0, x1, amp, sr=(8, 16), pad=(18, 20)):
    """+1: the neighbour (padded by pad) shows the repaired line, -1: it shows the captured line, 0: no evidence / same field"""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    H, W = Y.shape
    py, px = pad
    rows = np.array([k for k in range(r - 8, r + 9) if k != r and 0 <= k < H])
    xa, xb = max(0, x0 - 16), min(W, x1 + 17)
    Bk = Y[rows, xa:xb]
    best = (np.inf, 0, 0)
    for dy in range(-sr[0], sr[0] + 1):
        S = Np[rows + dy + py, xa - sr[1] + px:xb + sr[1] + px]
        sad = np.abs(swv(S, xb - xa, axis=1) - Bk[:, None, :]).mean(axis=(0, 2))
        k = int(np.argmin(sad))
        if sad[k] < best[0]:
            best = (float(sad[k]), dy, k - sr[1])
    s, dy, dx = best
    if s > min(10.0, 0.4 * amp):                      # the neighbour does not show this area (cut, fast motion): no evidence
        return 0
    o, p = Y[r, x0:x1 + 1], P[r, x0:x1 + 1]

    def d(v):
        return min(float(np.abs(v - Np[r + dy + a + py, x0 + dx + b + px:x1 + dx + b + px + 1]).mean())
                   for a in (-1, 0, 1) for b in (-1, 0, 1))
    if float(np.abs(o - Np[r + dy + py, x0 + dx + px:x1 + dx + px + 1]).mean()) < 0.5:
        return 0                                     # the same captured field (a rematched frame shares it): no evidence
    do, dr = d(o), d(p)
    margin = max(6.0, 0.35 * float(np.abs(o - p).mean()))
    if do - dr >= margin and dr <= 1.5 * s + 3:
        return 1
    if dr >= do:                                     # the neighbour shows the captured line at least as well: a veto
        return -1
    return 0


def dropout_fix(clip, keep=(0, 0, 0, 0), chroma_t=3.0, show=False, **kw):
    """LD dropouts taken out before the comb detection (see above). keep = the disc's crop (left, right, top, bottom): bursts
    are looked for inside it. Thresholds in 8-bit units; integer or float YUV / GRAY. show=True paints repaired pixels white."""
    fmt = clip.format
    top = (1 << fmt.bits_per_sample) - 1 if fmt.sample_type == vs.INTEGER else None
    sc8 = 255.0 / top if top else 255.0
    sw, sh = fmt.subsampling_w, fmt.subsampling_h
    prv, nxt = clip[:1] + clip[:-1], clip[1:] + clip[-1:]
    pad = (18, 20)

    def proc(n, f):
        cur, fp, fn = f
        y = np.asarray(cur[0]).astype(np.float32) * sc8
        bursts, P = _dd_bursts(y, keep, **kw)
        dst = cur.copy()
        fixed = []
        if bursts:
            nbs = [np.pad(np.asarray(g[0]).astype(np.float32) * sc8, ((pad[0], pad[0]), (pad[1], pad[1])), mode="edge")
                   for g in (fp, fn)]
            for r, x0, x1, amp in bursts:
                ev = [_dd_evidence(y, P, Np, r, x0, x1, amp, pad=pad) for Np in nbs]
                if 1 in ev and -1 not in ev:
                    fixed.append((r, x0, x1))
        px = 0

        def put(o, r, c0, c1, v):
            if top is not None:
                v = np.clip(np.round(v), 0, top)
            o[r, c0:c1] = v
        if fixed:
            for p in range(fmt.num_planes):
                a = np.asarray(cur[p])
                o = a.copy()
                if p == 0:
                    for r, x0, x1 in fixed:
                        v = np.full(x1 - x0 + 1, float(top) if top else 1.0) if show else P[r, x0:x1 + 1] / sc8
                        put(o, r, x0, x1 + 1, v)
                        px += x1 - x0 + 1
                else:
                    af = a.astype(np.float32) * sc8
                    Pc = _dd_resid(af)[1]
                    for r, x0, x1 in fixed:
                        cr = 2 * ((r // 2) >> 1) + (r & 1) if sh else r     # the chroma line of luma line r (interlaced 4:2:0)
                        c0, c1 = x0 >> sw, min(a.shape[1], (x1 >> sw) + 1)
                        if not 3 <= cr < a.shape[0] - 3:
                            continue
                        bad = np.abs(af[cr, c0:c1] - Pc[cr, c0:c1]) >= chroma_t
                        v = o[cr, c0:c1].astype(np.float32)
                        v[bad] = (float((top + 1) // 2) if top else 0.0) if show else Pc[cr, c0:c1][bad] / sc8
                        put(o, cr, c0, c1, v)
                np.copyto(np.asarray(dst[p]), o)
        dst.props["_DropFix"] = len(fixed)
        dst.props["_DropFixPx"] = px
        return dst
    return core.std.ModifyFrame(clip, [clip, prv, nxt], proc)


# ---- two-drawing combing, found before the comb repair (2026-12-19) ----
# S1 40462 / 40463 / 40469 (user report): Naomi's mouth flaps between two drawings in a stretch where field matching has no
# steady cadence, and some frames weave the top field of one drawing with the bottom field of the other - the lips show
# stacked lines. The whole-frame comb measures cannot see it: the comb signature fires on 3-4 pixels (two drawings do not make
# a clean every-other-row pattern) and their motion test blurs a mouth change away. twopose_score looks at 16 x 32 windows: the
# top field must be one neighbouring frame's drawing (within +-2) and the bottom field another's, both almost everywhere in the
# window and above all where those two neighbours differ, and the frame's row alternation must rise over both neighbours'.
# A pan, a held drawing, a clean drawing change or a new object fails one of these. vsgraph comb_safety_net (job key
# comb_twopose) repairs those windows of such frames like combed areas (masked rebuild of combed, moving pixels).
def _tp_cells(m, ch=8, cw=16):
    """sum of a 0/1 map over cells of ch rows x cw columns, separately for even and odd rows -> (even, odd)"""
    H, W = m.shape
    H2, W2 = H // ch * ch, W // cw * cw
    m = m[:H2, :W2].astype(np.int32)
    ev = m[0::2].reshape(H2 // ch, ch // 2, W2 // cw, cw).sum((1, 3))
    od = m[1::2].reshape(H2 // ch, ch // 2, W2 // cw, cw).sum((1, 3))
    return ev, od


def _tp_win(c):
    """2 x 2 cells = windows of 16 rows x 32 columns, step 8 x 16"""
    return c[:-1, :-1] + c[1:, :-1] + c[:-1, 1:] + c[1:, 1:]


def _tp_alt(Y, t=10.0):
    """rows that differ from the rows above and below the same way by > t (a comb tooth)"""
    a = np.zeros(Y.shape, bool)
    c, u, d = Y[1:-1], Y[:-2], Y[2:]
    a[1:-1] = ((c - u > t) & (c - d > t)) | ((u - c > t) & (d - c > t))
    return a


def twopose_score(Y, NB, keep=(0, 0, 0, 0), ts=10.0, tb=28.0, tc=16.0, tm=12.0, full=0.85, mind=12, wmin=12, area=0.6, hmin=6):
    """Y: frame luma (float, 8-bit scale); NB: {offset: luma} of the neighbouring frames (-2..2).
    For an ordered pair of neighbours (k1, k2), a window holds two drawings when its top field matches k1 (>= full of its
    pixels within ts) and its bottom field matches k2 just as fully; where k1 and k2 differ (> tb) the top field is k1's
    drawing (within tc, and nearer to k1 than to k2 by >= tm: a frame half-way between k1 and k2 - a slow pan - is near
    both) at >= 75 % and >= mind pixels and the bottom field k2's likewise; and the frame's row alternation is
    >= 1.6 x and >= 24 over the larger of k1's and k2's. Score = min(those two pixel counts). Then the whole connected area
    where k1 and k2 differ (> tc, grown 1 px) that the window touches must hold the two drawings the same way (>= area of its
    top-field pixels k1's, of its bottom-field pixels k2's): a mouth does (S1 40462: 0.97 / 0.86), while a window that passes
    by chance on an edge in a pan does not over the rest of the moving picture (V2 10060: 0.30 / 0.34). And that area must be
    >= hmin rows tall: a strip of 3-4 rows along a horizontal edge moving by a line (S2 7752, window bars in a slow pan) is not
    told apart from a progressive frame between the two positions (a mouth, eye or limb: 6-91 rows).
    Returns (best score, its row, its column, k1, k2, A, B, alt frame, alt neighbours, windows): windows = [(row, col, k1, k2),
    ...] of every window scoring >= wmin (each with the pair of neighbours that scores highest there)."""
    H, W = Y.shape
    L, R, T, B_ = keep
    inside = np.zeros(Y.shape, bool)
    inside[T + 2:H - B_ - 2, L + 2:W - R - 2] = True
    none = (0, -1, -1, 0, 0, 0, 0, 0, 0, [])
    if len(NB) < 2:
        return none
    altn = _tp_win(sum(_tp_cells(_tp_alt(Y) & inside)))
    altk = {k: _tp_win(sum(_tp_cells(_tp_alt(Z) & inside))) for k, Z in NB.items()}
    amin = np.minimum.reduce(list(altk.values()))
    if not ((altn >= 1.6 * amin) & (altn - amin >= 24)).any():   # the gate below needs this for every pair: most frames end here
        return none
    ne, no = (_tp_win(c) for c in _tp_cells(inside))
    ok = (ne > 0) & (no > 0)
    sm, dk = {}, {}
    for k, Z in NB.items():
        dk[k] = np.abs(Y - Z)
        sm[k] = [_tp_win(c) for c in _tp_cells((dk[k] < ts) & inside)]
    top = np.zeros(altn.shape, np.int32)
    pair = np.zeros(altn.shape + (4,), np.int32)
    ks = list(NB)
    for i1, k1 in enumerate(ks):
        for k2 in ks[i1 + 1:]:
            C = (np.abs(NB[k1] - NB[k2]) > tb) & inside              # where the two neighbours differ (two drawings)
            Ct, Cb = (_tp_win(c) for c in _tp_cells(C))
            if not (Ct >= mind).any():
                continue
            for a, b in ((k1, k2), (k2, k1)):
                ak = np.maximum(altk[a], altk[b])
                g = ok & (sm[a][0] >= full * ne) & (sm[b][1] >= full * no) & (altn >= 1.6 * ak) & (altn - ak >= 24)
                if not g.any():
                    continue
                A = _tp_win(_tp_cells(C & (dk[a] < tc) & (dk[b] - dk[a] >= tm))[0])   # where they differ: the top field is a's drawing
                Bc = _tp_win(_tp_cells(C & (dk[b] < tc) & (dk[a] - dk[b] >= tm))[1])  # and the bottom field b's
                s = np.where(g & (A >= mind) & (Bc >= mind) & (A >= 0.75 * Ct) & (Bc >= 0.75 * Cb), np.minimum(A, Bc), 0)
                up = (s >= wmin) & (s > top)
                top[up] = s[up]
                pair[up] = np.stack([np.full(up.sum(), a), np.full(up.sum(), b), A[up], Bc[up]], 1)
    if not top.any():
        return none
    from scipy import ndimage
    best, wins, cache = none[:9], [], {}
    for r, c in zip(*np.nonzero(top)):
        a, b, Aw, Bw = (int(v) for v in pair[r, c])
        if (a, b) not in cache:
            C = (np.abs(NB[a] - NB[b]) > tc) & inside
            lab = ndimage.label(ndimage.binary_dilation(C, np.ones((3, 3), bool)))[0]
            cache[(a, b)] = (C, lab, C & (dk[a] < tc) & (dk[b] - dk[a] >= tm), C & (dk[b] < tc) & (dk[a] - dk[b] >= tm))
        C, lab, ft, fb = cache[(a, b)]
        r0, c0 = int(r) * 8, int(c) * 16
        ids = np.unique(lab[r0:r0 + 16, c0:c0 + 32])
        m = np.isin(lab, ids[ids > 0]) & C
        me, mo = m[0::2], m[1::2]
        if not (me.any() and mo.any() and ft[0::2][me].mean() >= area and fb[1::2][mo].mean() >= area):
            continue
        sl = ndimage.find_objects(lab)                      # row extent of each connected area (not of two thin ones together)
        if max(sl[i - 1][0].stop - sl[i - 1][0].start for i in ids[ids > 0]) - 2 < hmin:     # - 2: the 1 px growth
            continue
        wins.append((r0, c0, a, b))
        if top[r, c] > best[0]:
            ak = max(altk[a][r, c], altk[b][r, c])
            best = (int(top[r, c]), r0, c0, a, b, Aw, Bw, int(altn[r, c]), int(ak))
    return best + (wins,)


def twopose(clip, keep=(0, 0, 0, 0), **kw):
    """frame props _TwoPose = twopose_score of the frame (0 = none) and _TwoPoseWin = [row, col, k1, k2, ...] of its windows
    (16 x 32) that score, with the two neighbours (frame offsets) whose drawings they hold; keep = the disc's crop (left, right,
    top, bottom). The picture is not changed."""
    fmt = clip.format
    top = (1 << fmt.bits_per_sample) - 1 if fmt.sample_type == vs.INTEGER else None
    sc8 = 255.0 / top if top else 255.0
    N = clip.num_frames
    nbs = [clip[:1] * 2 + clip[:-2], clip[:1] + clip[:-1], clip[1:] + clip[-1:], clip[2:] + clip[-1:] * 2]

    def proc(n, f):
        y = lambda g: np.asarray(g[0]).astype(np.float32) * sc8
        NB = {o: y(g) for o, g in zip((-2, -1, 1, 2), f[1:]) if 0 <= n + o < N}
        s = twopose_score(y(f[0]), NB, keep=keep, **kw)
        dst = f[0].copy()
        dst.props["_TwoPose"] = int(s[0])
        dst.props["_TwoPoseWin"] = [v for w in s[9] for v in w] or [-1]
        return dst
    return core.std.ModifyFrame(clip, [clip] + nbs, proc)


def sloped_lines(clip):
    """stair-steps / beads on thin sloped lines (window bars, rails, wires) taken off the brightness. They are measured on a
    motion-averaged copy, so grain does not hide or fake them, and only the correction is added to the frame: every pixel that
    is not corrected (and all colour) stays bit-identical."""
    import vsdenoise as dn
    fmt = clip.format
    if fmt.color_family not in (vs.YUV, vs.GRAY):
        return clip
    y = core.resize.Point(core.std.ShufflePlanes(clip, 0, vs.GRAY), format=vs.GRAY16)
    S = y
    if clip.num_frames > 1:
        pre = lambda c: core.std.BoxBlur(c, hradius=1, vradius=1)
        S = dn.mc_degrain(y, tr=3, thsad=250, blksize=16, refine=2, prefilter=pre, planes=[0])
    top = (1 << fmt.bits_per_sample) - 1 if fmt.sample_type == vs.INTEGER else None
    sc = (1 << (fmt.bits_per_sample - 8)) if top else 1 / 255.0

    def proc(n, f):
        d = _dl_delta(np.asarray(f[1][0]).astype(np.float64) / 256.0)
        if d is None or not d.any():
            return f[0]
        dst = f[0].copy()
        a = np.asarray(f[0][0])
        o = a + d.astype(np.float64) * sc
        if top:
            o = np.clip(np.round(o), 0, top)
        np.copyto(np.asarray(dst[0]), np.where(d != 0, o, a).astype(a.dtype))
        return dst
    return core.std.ModifyFrame(clip, [clip, S], proc)


# the toolkit's steps (vsgraph calls these; settings and defaults are the ones the Armitage restoration ended with)

def replace_frames(clip, items):
    """items: [[source frame (_SrcN), use]], use +1 = the next frame, -1 = the previous one. The first frame of a shot is
    often combed (two poses woven), soft or rainbowed: it is replaced by its neighbour (Armitage S1 / S2: every such frame
    the user found). Every other frame is passed through untouched; the replaced frame keeps its own timing."""
    nxt, prv = set(), set()
    for it in items or []:
        try:
            s, u = int(it[0]), int(it[1])
        except (TypeError, ValueError, IndexError):
            continue
        (nxt if u > 0 else prv).add(s)
    if not nxt and not prv:
        return clip
    nb_n = core.std.CopyFrameProps(clip[1:] + clip[-1], clip)
    nb_p = core.std.CopyFrameProps(clip[0] + clip[:-1], clip)

    def pick(n, f):
        s = int(f.props.get("_SrcN", -1))
        return nb_n if s in nxt else nb_p if s in prv else clip
    return core.std.FrameEval(clip, pick, prop_src=clip)


def chroma_steady(clip):
    """colour (U / V) averaged along the motion over +-3 frames, motion found on the luma; luma bit-identical. Where the
    colour moved more than 3 levels the frame keeps its own (no colour left behind beside a moving leg).
    Armitage S1: flat-area colour flicker 2.42 -> 1.26, next to outlines 4.18 -> 2.50, colour detail kept."""
    return chroma_steady_raw(clip, tr=3, thsadc=300, pel=2, guard=3.0)


def grain_clean(clip, mode="pattern"):
    """the video's fixed noise patterns taken out of the GRAIN only, in flat areas: the picture is split into a clean
    signal (motion-matched 7-frame average) and a grain layer, the patterns are removed from the grain layer and the two are
    added back together - where nothing is removed the output is the input exactly.
      pattern: every-other-line lighter / darker + the fine dot band (~0.375 cycles / px) of laserdisc / composite video
               (Armitage: pattern removed, film grain size 99 %)
      rows:    as pattern, plus field-to-field twitter and whole-row offsets (row flicker 0.34 -> 0.10, fine grain 96-99 %)"""
    import vsdenoise as dn
    fmt = clip.format
    x = _to444(clip)
    pre = lambda c: core.std.BoxBlur(c, hradius=1, vradius=1)
    S = dn.mc_degrain(x, tr=3, thsad=250, blksize=16, refine=2, prefilter=pre, planes=[0])
    S = core.std.ShufflePlanes([S, x, x], [0, 1, 2], vs.YUV)
    G = core.akarin.Expr([x, S], ["x y - 32768 +", "", ""])
    dm = _edge_mask(S, 3.0, 1, 1)
    G2 = core.std.MaskedMerge(_grain_depattern(G), G, core.std.ShufflePlanes([dm, dm, dm], [0, 0, 0], vs.YUV), planes=[0])
    if mode == "rows":
        G2 = _grain_rowfix(G2, S)
    Y = core.akarin.Expr([S, G2], ["x y + 32768 -", "", ""])
    out = core.std.ShufflePlanes([Y, x, x], [0, 1, 2], vs.YUV)
    return out if fmt.id == out.format.id else core.resize.Bicubic(out, format=fmt.id, dither_type="error_diffusion")


def shimmer(clip, mode="pan"):
    """thin lines that shimmer in slow pans (the camera moves a non-whole number of pixels a frame) averaged along the
    camera move with +-3 frames, only where the frames agree (walking people are not ghosted). "zoom" also does slow zooms.
    Armitage: window mullion shimmer 4.1 -> 1.6 (pan), zoom edge shimmer 2.61 -> 1.14, sharpness 99-100 %."""
    out = panavg(clip)
    if mode == "zoom":
        out = zoomavg(out)
    return out


def credit_roll(clip, rolls, cache_dir, sig, build=True, text=False, log=None):
    """rolls: [[first source frame, last source frame]] of scrolling credit rolls. Each roll is rebuilt from one clean strip
    (every frame lined up on the roll, averaged per pixel, drawn back on a smoothed path): letter flicker 6.8 -> 1.5,
    sharpness -1 % (Armitage V2). The strip is built once (a few minutes) and kept in cache_dir; build=False (preview)
    leaves a roll whose strip is not built yet as it is. text=True: any other moving text on black is averaged along its
    motion over +-3 frames (creditroll)."""
    import hashlib
    import os
    import sys
    log = log or (lambda m: print(m, file=sys.stderr, flush=True))
    for r in rolls or []:
        try:
            s0, s1 = int(r[0]), int(r[1])
        except (TypeError, ValueError, IndexError):
            continue
        if s1 <= s0:
            continue
        h = hashlib.sha1(f"{sig}|{s0}|{s1}|{clip.width}x{clip.height}|{clip.format.id}".encode()).hexdigest()[:12]
        cache = os.path.join(cache_dir, f"roll_{s0}_{s1}_{h}.npz")
        if os.path.isfile(cache + ".none"):              # built before: no moving roll in this range
            continue
        if not os.path.isfile(cache):
            if not build:
                log(f"Credit roll {s0}-{s1}: not built yet - it is built at the export (or with Build now); shown as it is")
                continue
            os.makedirs(cache_dir, exist_ok=True)
            if rollbuild(clip, cache, (s0, s1 + 1), refine=2, log=log) is None:
                open(cache + ".none", "w").close()
                continue
        # a roll with uneven steps (24p and 30p frames mixed: Armitage V4, 1.7-4.9 px a frame) is drawn at each frame's
        # measured height - on the smoothed path its letters broke; an even roll (V2 / V3) keeps the smoothed path
        pm = np.load(cache)["Pm"]
        uneven = len(pm) > 8 and float(np.std(np.diff(pm))) > 0.5
        clip = rollrebuild(clip, cache, nbcheck=True, cover=8, measured=uneven)
    if text:
        clip = creditroll(clip)
    return clip

