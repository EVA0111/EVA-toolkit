"""STGMC for VapourSynth - a port of the AviSynth+ STGMC / QTGMC 3.387s mod (A.SONY, based on Dogway's 3.34d).

It sits on vs-jetpack's QTempGaussMC (a rewrite of QTGMC) and speaks the AviSynth argument names, so an STGMC( ... )
line can be moved over nearly as it is:

    from stgmc import STGMC
    clip = STGMC(clip, Preset="Slower", TFF=True, FastMA=True, Refinemotion=True)

What the mod adds over stock QTGMC 3.33, and where it lands here:
  Refinemotion        MRecalculate at half block size             -> QTempGaussMC.analyze(refine=1) (RefineMotion2: 2)
  FastMA              8-bit search clip for the motion analysis    -> done in _STGMC._apply_analyze
  ESearchP            wider SearchParam for hex / UMH search       -> done in the preset table below
  xflateMaTo          masktools inflate/deflate for the shimmer masks -> std.Inflate / std.Deflate is what jetpack
                      already uses, so the flag is accepted and does nothing
  TV_range, Str, Amp  Dither_Luma_Rebuild on the search clip       -> jetpack's prefilter_to_full_range (always on)
  EdiMode BWDIF+NNEDI3 / BWDIF+EEDI3                               -> _BwdifEdi bobber (EEDI3 needs eedi3m or eedi3cl)
  STGMC2Def           the author's recommended settings            -> FastMA + xflateMaTo (+ BWDIF+EEDI3 when available)
Not ported (no source for them on this machine, they come from QTGMC 3.393s): PhosphorSoft, MEus, trymany's wrapper
side, RefineMotionAll/Search/Radius. They are accepted and warn; `trymany` and the RefineMotion count do work.
Arguments with no VapourSynth meaning (lsb, lsbd, n16, n16d, FftThreads, EdiThreads, device_*, ...) are ignored.
"""
import warnings

from vstools import core, vs

from vsdeinterlace import QTempGaussMC
from vsdenoise import MVToolsPreset, MVTools, refine_blksize
from vsaa import NNEDI3
from vskernels import Bobber

# Preset rows: Placebo, Very Slow, Slower, Slow, Medium, Fast, Faster, Very Fast, Super Fast, Ultra Fast, Draft
_PRESETS = ["Placebo", "Very Slow", "Slower", "Slow", "Medium", "Fast", "Faster", "Very Fast", "Super Fast",
            "Ultra Fast", "Draft"]
_T = {
    "TR0": (2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0), "TR1": (2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1),
    "TR2": (3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0), "Rep0": (4, 4, 4, 4, 3, 3, 0, 0, 0, 0, 0),
    "Rep1": (0,) * 11, "Rep2": (4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 0),
    "NNSize": (1, 1, 1, 1, 5, 5, 4, 4, 4, 4, 4), "NNeurons": (2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0),
    "EdiQual": (1,) * 11, "SMode": (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0), "SLMode": (2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0),
    "SLRad": (3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), "SubPel": (2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1),
    "Search": (5, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0), "SearchParam": (2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1),
    "PelSearch": (2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1),
    "ChromaMotion": (True, True, True, False, False, False, False, False, False, False, False),
    "SrchClipPP": (3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 0),
}
# overlap divisor: blksize/2 for the first 7, blksize/4 after; bigger blocks (x2) from "Faster" down
_BIGBLK = (False,) * 6 + (True,) * 5


class _BwdifEdi(Bobber):
    """BWDIF whose spatial interpolation (edeint) comes from NNEDI3 or EEDI3 - the "BWDIF+NNEDI3 / BWDIF+EEDI3" modes."""
    _static_kernel_radius = 2

    def __init__(self, edi, **kw):
        super().__init__(**kw)
        self._edi = edi

    def bob(self, clip, *, tff=None, **kw):
        from vstools import FieldBased
        tff_b = FieldBased.from_param_or_video(tff, clip, True, self.__class__).is_tff
        edeint = self._edi.bob(clip, tff=tff_b)
        return core.bwdif.Bwdif(clip, field=2 if tff_b else 3, edeint=edeint)


class _STGMC(QTempGaussMC):
    fast_ma = False
    search_cfg: dict = {}

    def _apply_analyze(self):
        # same as the jetpack stage, but the search clip may be dropped to 8 bits first (FastMA)
        if self.fast_ma and self.prefilter_output.format.bits_per_sample > 8:
            from vstools import depth
            self.prefilter_output = depth(self.prefilter_output, 8, dither_type="ordered")
        super()._apply_analyze()


def _bobber(edi_mode, nsize, nns, qual, edimaxd):
    mode = (edi_mode or "NNEDI3").upper()
    nn = NNEDI3(nsize=nsize, nns=nns, qual=min(qual, 2))
    if mode in ("NNEDI3", "NNEDI3CL"):
        return nn
    if mode in ("BWDIF+NNEDI3", "BWDIF+NNEDI3CL"):
        return _BwdifEdi(nn)
    if mode in ("BWDIF+EEDI3", "BWDIF+EEDI3CL", "EEDI3", "EEDI3+NNEDI3"):
        from vsaa import EEDI3
        edi = EEDI3(mdis=edimaxd)
        return _BwdifEdi(edi) if mode.startswith("BWDIF") else edi
    raise ValueError(f"STGMC: EdiMode {edi_mode!r} is not supported here (NNEDI3, BWDIF+NNEDI3, BWDIF+EEDI3, EEDI3)")


def STGMC(clip, Preset="Slower", TR0=None, TR1=None, TR2=None, Rep0=None, Rep1=None, Rep2=None, EdiMode=None,
          NNSize=None, NNeurons=None, EdiQual=None, EdiMaxD=8, Sharpness=None, SMode=None, SLMode=None, SLRad=None,
          SubPel=None, BlockSize=16, Overlap=None, Search=None, SearchParam=None, PelSearch=None,
          ChromaMotion=None, TrueMotion=None, Lambda=None, GlobalMotion=True, DCT=0, ThSAD1=640, ThSAD2=256,
          ThSCD1=180, ThSCD2=98, SourceMatch=0, MatchEnhance=0.5, MatchTR2=1, Lossless=0, ForceTR=0,
          FPSDivisor=1, TFF=None, FastMA=False, ESearchP=False, Refinemotion=False, Refinemotion2=False,
          xflateMaTo=False, STGMC2Def=False, trymany=False, PhosphorSoft=False, MEus=False,
          RefineMotionAll=False, **ignored):
    """STGMC(clip, ...) with AviSynth names. Returns the deinterlaced clip (double rate unless FPSDivisor=2).

    Refinemotion/Refinemotion2 are the mod's flag; as in jetpack the vectors are always refined once, so
    Refinemotion=False here means refine=0 (stock QTGMC 3.33 behaviour), True means 1, Refinemotion2=True means 2."""
    if Preset not in _PRESETS:
        raise ValueError(f"STGMC: unknown Preset {Preset!r}")
    p = _PRESETS.index(Preset)

    def pick(name, val):
        return val if val is not None else _T[name][p]

    if STGMC2Def:
        FastMA = xflateMaTo = True
        if EdiMode is None:
            EdiMode = "BWDIF+NNEDI3"          # BWDIF+EEDI3 in the original; no eedi3 plugin is bundled with this app
    for name, on in (("PhosphorSoft", PhosphorSoft), ("MEus", MEus), ("RefineMotionAll", RefineMotionAll)):
        if on:
            warnings.warn(f"STGMC: {name} comes from QTGMC 3.393s, which isn't on this machine - ignored")

    tr0, tr1, tr2 = pick("TR0", TR0), pick("TR1", TR1), pick("TR2", TR2)
    if SourceMatch and TR2 is None:
        tr2 = max(tr2, 1)                       # TR2 is at least 1 with source match
    rep0 = 0 if (tr0 < 1 and Rep0 is None) else pick("Rep0", Rep0)
    rep1, rep2 = pick("Rep1", Rep1), pick("Rep2", Rep2)

    big = _BIGBLK[p]
    blk = BlockSize * 2 if big and BlockSize <= 16 else BlockSize
    ovl = Overlap if Overlap is not None else (blk // 2 if p < 7 else blk // 4)
    search = pick("Search", Search)
    sparam = pick("SearchParam", SearchParam)
    if ESearchP and search in (4, 5) and SearchParam is None:
        sparam = 24 if p < 4 else 16 if p < 8 else sparam
    refine = 2 if Refinemotion2 else 1 if Refinemotion else 0

    chroma = pick("ChromaMotion", ChromaMotion)
    mv_pre = {**MVToolsPreset.HQ_SAD,
              "pel": pick("SubPel", SubPel), "chroma": chroma,
              "analyze_args": {"blksize": blk, "overlap_div": 2 if p < 7 else 4, "search": search,
                               "searchparam": sparam, "pelsearch": pick("PelSearch", PelSearch),
                               "globalmv": GlobalMotion, "trymany": trymany, "mvlambda": 0},
              "recalculate_args": {"blksize": max(blk // 2, 4), "overlap_div": 2, "satd": True, "mvlambda": 0}}

    bobber = _bobber(EdiMode, pick("NNSize", NNSize), pick("NNeurons", NNeurons), pick("EdiQual", EdiQual), EdiMaxD)

    kw = dict(
        prefilter_tr=tr0, prefilter_mask_shimmer_args={"erosion_distance": rep0},
        analyze_force_tr=ForceTR, analyze_preset=mv_pre, analyze_blksize=blk, analyze_overlap=2 if p < 7 else 4,
        analyze_refine=refine, analyze_thscd=(ThSCD1, ThSCD2 * 100 / 255 if ThSCD2 > 100 else ThSCD2),
        basic_tr=tr1, basic_thsad=ThSAD1, basic_bobber=bobber, basic_mask_shimmer_args={"erosion_distance": rep1},
        final_tr=tr2, final_thsad=ThSAD2, final_mask_shimmer_args={"erosion_distance": rep2},
        source_match_mode=QTempGaussMC.SourceMatchMode(int(SourceMatch)), source_match_enhance=MatchEnhance,
        source_match_tr=MatchTR2, lossless_mode=QTempGaussMC.LosslessMode(int(Lossless)),
        motion_blur_fps_divisor=FPSDivisor,
    )
    q = _STGMC(**kw)
    q.fast_ma = FastMA
    if Sharpness is not None:
        q.sharpen_strength = Sharpness
    return q.bob(clip, tff=TFF) if FPSDivisor == 1 else q.deinterlace(clip, tff=TFF)

