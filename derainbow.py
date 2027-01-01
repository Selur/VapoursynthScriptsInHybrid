from __future__ import annotations
from typing import Any, Mapping, Optional, Sequence
import math
import warnings
import vapoursynth as vs

core = vs.core

from helpers import GetPlane, scale, bilateral_function, bilateral_port_args, get_expr, gpu_download, pick_tool, pick_zsmooth, run_at_16, zsmooth_namespace, tool_function

try:
    from color import Tweak as _color_tweak  # type: ignore
except ImportError:
    _color_tweak = None  # type: ignore[assignment]

try:
    from sharpen import ContraSharpening as _contra_sharpening  # type: ignore
except ImportError:
    _contra_sharpening = None  # type: ignore[assignment]

from misc import get_mv, SCDetect

# ---------------------------------------------------------------------------
# Plugin wrappers — each wrapper tries the fastest available backend first
# ---------------------------------------------------------------------------

def _expr(clips: vs.VideoNode | list[vs.VideoNode], expr: str | list[str], tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Expr — tools['expr'], else akarin → cranexpr → std."""
    return get_expr(tools)(clips, expr)


def _box_blur(
    clip: vs.VideoNode,
    hradius: int = 1,
    hpasses: int = 1,
    vradius: int = 1,
    vpasses: int = 1,
    planes: list[int] | None = None,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    """BoxBlur — tools['boxblur'], else vszip, else std."""
    kwargs: dict = dict(hradius=hradius, hpasses=hpasses, vradius=vradius, vpasses=vpasses)
    if planes is not None:
        kwargs["planes"] = planes
    return tool_function(tools, 'boxblur', 'BoxBlur')(clip, **kwargs)


def _repair(clip: vs.VideoNode, ref: vs.VideoNode, mode: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Repair — tools['rg'], else zsmooth, else rgvs.
    Note: mode semantics differ slightly between backends; modes 1–3 are
    safe across both. Mode 5 in rgvs ≠ mode 5 in zsmooth — avoid mode 5
    if portability across backends matters.
    """
    return tool_function(tools, 'rg', 'Repair')(clip, ref, mode)


def _fft3d(clip: vs.VideoNode, tools: Optional[Mapping[str, str]] = None, **kwargs: Any) -> vs.VideoNode:
    """FFT3D — tools['fft3d'], else neo_fft, neo_fft3d, fft3dfilter."""
    return tool_function(tools, 'fft3d', 'FFT3D')(clip, **kwargs)


_BILATERAL_PORTS = ("bilateralgpu_rtc", "bilateralgpu", "vszipcl", "vszipcu", "vsfeel")


def _bilateral(clip: vs.VideoNode, sigmaS: float = 3.0, sigmaR: float = 0.02, gpu: bool | None = None, tools: Optional[Mapping[str, str]] = None,
               **kwargs: Any) -> vs.VideoNode:
    """Bilateral filter — tools['bilateral'], else a loaded GPU port (bilateralgpu_rtc, bilateralgpu, vszipcl, vszipcu, vsfeel) unless gpu is False, then vszip, then bilateral."""
    order = (() if gpu is False else _BILATERAL_PORTS) + ("vszip", "bilateral")
    namespace = pick_tool(tools, 'bilateral', order, lambda name: hasattr(core, name),
                          candidates=_BILATERAL_PORTS + ("vszip", "bilateral"))
    # The GPU ports name the sigmas sigma_spatial/sigma_color, on the same scale as sigmaS/sigmaR.
    if namespace in _BILATERAL_PORTS:
        def port(work: vs.VideoNode, **args: Any) -> vs.VideoNode:
            return gpu_download(namespace, getattr(core, namespace).Bilateral(work, **args))

        args = dict(sigma_spatial=sigmaS, sigma_color=sigmaR, **bilateral_port_args(namespace, sigmaS), **kwargs)
        # vsfeel takes 16 bit integer or float only, vszipcu and vszipcl no 9-15 bit; other integer depths run at 16 bit.
        if namespace == 'vsfeel' and clip.format.sample_type == vs.INTEGER and clip.format.bits_per_sample != 16:
            return core.resize.Point(port(core.resize.Point(clip, format=clip.format.replace(bits_per_sample=16)), **args), format=clip.format)
        return run_at_16(port, clip, **args) if namespace in ('vszipcu', 'vszipcl') else port(clip, **args)
    if namespace is not None:
        return bilateral_function(namespace)(clip, sigmaS=sigmaS, sigmaR=sigmaR, **kwargs)
    raise RuntimeError(
        "srfcomb: a bilateral filter plugin is required (vszipcl, vszipcu, bilateralgpu, vszip, or bilateral) — "
        "install one from https://github.com/dnjulek/vapoursynth-zip"
    )


def _temporal_soften(
    clip: vs.VideoNode,
    radius: int,
    luma_threshold: int,
    chroma_threshold: int,
    scenechange: int,
    mode: int,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    """TemporalSoften — tools['temporalsoften'], else focus2, else zsmooth."""
    soften = pick_zsmooth(tools, 'temporalsoften', ('focus2', 'zsmooth'), lambda name: name == 'zsmooth' or hasattr(core, 'focus2'))
    if soften == 'focus2':
        return core.focus2.TemporalSoften2(
            clip, radius, luma_threshold, chroma_threshold, scenechange, mode
        )
    return getattr(core, 'neo_smo' if soften == 'neo_smo' else 'zsmooth').TemporalSoften(
        clip, radius, [luma_threshold, chroma_threshold], scenechange
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _luma(clip: vs.VideoNode) -> vs.VideoNode:
    return core.std.ShufflePlanes(clip, 0, vs.GRAY)


def _weave_fields(clip: vs.VideoNode) -> vs.VideoNode:
    """DoubleWeave then drop odd frames — equivalent to AviSynth Weave()."""
    return core.std.DoubleWeave(clip)[::2]


def _mt_logic(a: vs.VideoNode, b: vs.VideoNode, mode: str = "min", tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    op = "x y min" if mode == "min" else "x y max"
    return _expr([a, b], op, tools=tools)


def _mt_edge(clip: vs.VideoNode, matrix: Sequence[int], divisor: int, low: int, high: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """mt_edge with a custom kernel: 0 up to low, full above high, the absolute value in between (8-bit thresholds)."""
    edge = core.std.Convolution(clip, list(matrix), divisor=divisor, saturate=False)
    unit = 1 << (clip.format.bits_per_sample - 8)
    return _expr([edge], f"x {low * unit} <= 0 x {high * unit} > {(1 << clip.format.bits_per_sample) - 1} x ? ?", tools=tools)


def _mt_binarize(clip: vs.VideoNode, threshold: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    peak = (1 << clip.format.bits_per_sample) - 1
    return _expr([clip], f"x {threshold} > {peak} 0 ?", tools=tools)


def _mt_expand(clip: vs.VideoNode, n: int = 1) -> vs.VideoNode:
    for _ in range(n):
        clip = core.std.Maximum(clip)
    return clip


def _mt_expand_horizontal(clip: vs.VideoNode, n: int = 1) -> vs.VideoNode:
    for _ in range(n):
        clip = core.std.Maximum(clip, coordinates=[0, 0, 0, 1, 1, 0, 0, 0])
    return clip


def _mt_inflate(clip: vs.VideoNode, n: int = 1) -> vs.VideoNode:
    for _ in range(n):
        clip = core.std.Inflate(clip)
    return clip


def _scale_chroma_mask(
    mask: vs.VideoNode,
    target_width: int,
    target_height: int,
    is_420_or_422: bool,
) -> vs.VideoNode:
    """Resize a mask between luma and chroma size with the sub-sampling offset of left-sited chroma."""
    src_left = 0.0 if not is_420_or_422 else 0.25 if target_width > mask.width else -0.25
    return core.resize.Bilinear(mask, target_width, target_height, src_left=src_left)


# ---------------------------------------------------------------------------
# Public function: LUTDeRainbow
# ---------------------------------------------------------------------------

def LUTDeRainbow(
    input: vs.VideoNode,
    cthresh: int = 10,
    ythresh: int = 10,
    y: bool = True,
    linkUV: bool = True,
    mask: bool = False,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    """
    LUTDeRainbow — frame-based derainbowing by Scintilla.
    Last updated 10/3/08 (date of the original AviSynth script).

    Requires YUV input, frame-based only.

    Parameters
    ----------
    cthresh : int
        How close chroma values in prev/next frames must be to trigger
        correction. Higher values catch more rainbows but may introduce
        artifacts. Keep below ~20.
    ythresh : int
        Same as cthresh but for luma (only used when y=True).
    y : bool
        Whether luma difference is considered when selecting pixels to fix.
    linkUV : bool
        When True, a pixel is only fixed if both U and V meet the threshold.
        When False, U and V are masked independently.
    mask : bool
        When True, return the combined UV mask instead of the processed clip.
    """
    inputbits = input.format.bits_per_sample
    if not isinstance(input, vs.VideoNode) or input.format.color_family != vs.YUV or inputbits > 16:
        raise vs.Error('LUTDeRainbow: This is not an 8-16 bit YUV clip')

    # LUT2 cannot handle clips with more than 10 bits; use Expr + MaskedMerge instead.
    useExpr = inputbits > 10

    shift = inputbits - 8
    peak  = (1 << inputbits) - 1

    cthresh_scaled = scale(cthresh, peak)
    ythresh_scaled = scale(ythresh, peak)

    input_minus = input.std.DuplicateFrames(frames=[0])
    input_plus  = input.std.Trim(first=1) + input.std.Trim(first=input.num_frames - 1)

    input_u       = GetPlane(input, 1)
    input_v       = GetPlane(input, 2)
    input_minus_y = GetPlane(input_minus, 0)
    input_minus_u = GetPlane(input_minus, 1)
    input_minus_v = GetPlane(input_minus, 2)
    input_plus_y  = GetPlane(input_plus, 0)
    input_plus_u  = GetPlane(input_plus, 1)
    input_plus_v  = GetPlane(input_plus, 2)

    average_y = _expr(
        [input_minus_y, input_plus_y],
        f'x y - abs {ythresh_scaled} < {peak} 0 ?',
    tools=tools).resize.Bilinear(input_u.width, input_u.height)

    average_u = _expr(
        [input_minus_u, input_plus_u],
        f'x y - abs {cthresh_scaled} < x y + 2 / 0 ?',
    tools=tools)
    average_v = _expr(
        [input_minus_v, input_plus_v],
        f'x y - abs {cthresh_scaled} < x y + 2 / 0 ?',
    tools=tools)

    umask = average_u.std.Binarize(threshold=21 << shift)
    vmask = average_v.std.Binarize(threshold=21 << shift)

    if useExpr:
        themask = _expr([umask, vmask], f'x y + {peak + 1} < 0 {peak} ?', tools=tools)
        if y:
            umask   = core.std.MaskedMerge(core.std.BlankClip(average_y), average_y, umask)
            vmask   = core.std.MaskedMerge(core.std.BlankClip(average_y), average_y, vmask)
            themask = core.std.MaskedMerge(core.std.BlankClip(average_y), average_y, themask)
    else:
        themask = core.std.Lut2(umask, vmask, function=lambda x, y: x & y)
        if y:
            umask   = core.std.Lut2(umask,   average_y, function=lambda x, y: x & y)
            vmask   = core.std.Lut2(vmask,   average_y, function=lambda x, y: x & y)
            themask = core.std.Lut2(themask, average_y, function=lambda x, y: x & y)

    fixed_u = core.std.Merge(average_u, input_u)
    fixed_v = core.std.Merge(average_v, input_v)

    output_u = core.std.MaskedMerge(input_u, fixed_u, themask if linkUV else umask)
    output_v = core.std.MaskedMerge(input_v, fixed_v, themask if linkUV else vmask)

    output = core.std.ShufflePlanes(
        [input, output_u, output_v], planes=[0, 0, 0],
        colorfamily=input.format.color_family,
    )

    if mask:
        return themask.resize.Point(input.width, input.height)
    return output


# ---------------------------------------------------------------------------
# Public function: SRFComb (field-space version)
# ---------------------------------------------------------------------------

def SRFComb(
    clip: vs.VideoNode,
    DotCrawlThSAD: int = 500,
    RainbowThSAD: int = 500,
    SpatialDeDotCraw: bool = True,
    tff: bool | None = None,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    """
    SRFComb by real.finder — field-space version.
    https://github.com/realfinder/AVS-Stuff/blob/master/avs%202.6%20and%20up/SRFComb.avsi

    Best of many AVS Rainbow & Dot Crawl Removal approaches.
    Version 1.01 — converted to VapourSynth.

    Requires: mv, rgvs/zsmooth, std, resize core plugins,
              color.Tweak (optional, falls back to approximation if unavailable)
    Optional: zsmooth (faster Repair), vszip (Checkmate + faster BoxBlur)

    Parameters
    ----------
    DotCrawlThSAD : int
        SAD threshold for dot-crawl motion compensation.
    RainbowThSAD : int
        SAD threshold for rainbow motion compensation.
    SpatialDeDotCraw : bool
        Enable spatial luma de-dot-crawl pre-processing step.
    tff : bool, optional
        True = top-field-first, False = bottom-field-first.
        When omitted, auto-detected from the ``_FieldBased`` frame property.
    """
    fmt = clip.format
    assert fmt is not None,             "SRFComb: clip must have a known format"
    assert fmt.color_family != vs.RGB,  "SRFComb: Planar YUV input only"
    assert fmt.color_family != vs.GRAY, "SRFComb: does not work with Greyscale video"
    if fmt.bits_per_sample != 8 and hasattr(getattr(core, "vszip", None), "Checkmate"):
        raise vs.Error("SRFComb: only 8 bit input is supported (vszip.Checkmate)")

    # Resolve field order from frame property when not explicitly given
    if tff is None:
        field_based = clip.get_frame(0).props.get('_FieldBased', 2)
        # _FieldBased: 0 = progressive, 1 = BFF, 2 = TFF
        tff = (field_based != 1)  # treat progressive/unknown as TFF

    fullchr = fmt.subsampling_w == 0 and fmt.subsampling_h == 0  # 4:4:4
    chr420  = fmt.subsampling_w == 1 and fmt.subsampling_h == 1  # 4:2:0
    chr422  = fmt.subsampling_w == 1 and fmt.subsampling_h == 0  # 4:2:2

    if not (fullchr or chr420 or chr422):
        raise ValueError("SRFComb: unsupported chroma subsampling (only 4:4:4, 4:2:2, 4:2:0)")

    half  = 1 << (fmt.bits_per_sample - 1)

    thSAD  = DotCrawlThSAD
    thSADC = RainbowThSAD

    # Everything works in field-space until the final Weave
    separated = core.std.SeparateFields(clip, tff=tff)
    ogs = separated

    # --- LumaSpatialDeDot (field-space) ---
    if SpatialDeDotCraw:
        sep_y = core.std.ShufflePlanes(separated, 0, vs.GRAY)
        sep_u = core.std.ShufflePlanes(separated, 1, vs.GRAY)
        sep_v = core.std.ShufflePlanes(separated, 2, vs.GRAY)
        blurred          = _box_blur(sep_y, hradius=1, hpasses=3, vradius=0, vpasses=0, tools=tools)
        sharpened        = core.std.Convolution(blurred, [0, -1, 0, -1, 5, -1, 0, -1, 0])
        luma_dedc        = core.std.ShufflePlanes([sharpened, sep_u, sep_v], [0, 0, 0], vs.YUV)
        LumaSpatialDeDot = _repair(luma_dedc, separated, 5, tools=tools)
    else:
        LumaSpatialDeDot = separated

    # --- pre: luma processing chain (frame-space, then separated) ---
    ogy    = core.std.ShufflePlanes(clip, 0, vs.GRAY)
    dedc   = _repair(ogy, _box_blur(ogy, hradius=1, hpasses=1, vradius=1, vpasses=1, tools=tools), 1, tools=tools)
    tr1    = _repair(dedc, ogy, 3, tools=tools)
    # Checkmate: suppress residual interlacing artefacts if vszip present
    cm     = core.vszip.Checkmate(tr1) if hasattr(getattr(core, "vszip", None), "Checkmate") else tr1
    tr2    = _repair(cm, ogy, 3, tools=tools)
    rep    = _repair(tr2, ogy, 1, tools=tools)
    rep_sf   = core.std.SeparateFields(rep, tff=tff)
    ablurred = _box_blur(rep_sf,   hradius=1, hpasses=1, vradius=0, vpasses=0, tools=tools)
    blurred2 = _box_blur(ablurred, hradius=1, hpasses=3, vradius=0, vpasses=0, tools=tools)
    pre_y    = core.std.Convolution(blurred2, [0, -1, 0, -1, 5, -1, 0, -1, 0])

    pre = core.std.ShufflePlanes(
        [pre_y,
         core.std.ShufflePlanes(ogs, 1, vs.GRAY),
         core.std.ShufflePlanes(ogs, 2, vs.GRAY)],
        [0, 0, 0], vs.YUV,
    )

    # --- preymask: horizontal edge mask on separated luma ---
    from dehalo import Blur, Sharpen
    ogy_sf    = core.std.SeparateFields(ogy, tff=tff)
    ogy_vshrp = Sharpen(Blur(ogy_sf, 0, 1.58), 0.1, 1)
    preymask  = _mt_edge(ogy_vshrp, [0, 0, 0, -1, 0, 1, 0, 0, 0], 1, 4, 8, tools=tools)

    # --- precmask: horizontal edge mask on pre_y ---
    precmask   = _mt_edge(pre_y, [0, 0, 0, -1, 0, 1, 0, 0, 0], 1, 1, 3, tools=tools)

    # --- cuvmask: chroma activity mask ---
    if _color_tweak is not None:
        sat0  = _color_tweak(ogs, sat=0.0,  tools=tools)
        sat10 = _color_tweak(ogs, sat=10.0, tools=tools)
    else:
        # Fallback approximation when color.py is unavailable.
        # sat=0 → U and V set to mid-grey (half), luma preserved.
        # sat=10 → no accurate boost available; use original chroma as approximation.
        blank_uv = core.std.BlankClip(
            core.std.ShufflePlanes(ogs, 1, vs.GRAY), color=[half]
        )
        sat0 = core.std.ShufflePlanes(
            [ogs, blank_uv, blank_uv],
            [0, 0, 0], vs.YUV,
        )
        sat10 = ogs  # simplified; true sat=10 boost not available without color.py

    diff_u = core.std.MakeDiff(
        core.std.ShufflePlanes(sat0,  1, vs.GRAY),
        core.std.ShufflePlanes(sat10, 1, vs.GRAY),
    )
    diff_v = core.std.MakeDiff(
        core.std.ShufflePlanes(sat0,  2, vs.GRAY),
        core.std.ShufflePlanes(sat10, 2, vs.GRAY),
    )
    lut_expr = f"x {half} = 0 x {half} - abs 2.28 * ?"
    cuvmask  = _expr([_expr(diff_u, lut_expr, tools=tools), _expr(diff_v, lut_expr, tools=tools)], "x y max", tools=tools)

    # Upscale cuvmask to full luma field dimensions
    field_w = ogs.width
    field_h = ogs.height
    if chr422 or chr420:
        shift_val = 0.25
    elif fullchr:
        shift_val = 0.0
    else:
        # Should not be reached due to format check above, but be explicit
        raise ValueError("SRFComb: unsupported chroma subsampling")

    cuvmaskf = core.resize.Bilinear(cuvmask, field_w, field_h, src_left=shift_val)

    # --- premask: intersection of chroma activity and pre edge ---
    premask = _expr([cuvmaskf, precmask], "x y min", tools=tools)
    premask = core.std.Maximum(premask, coordinates=[0, 0, 0, 1, 1, 0, 0, 0])
    premask = core.std.Inflate(premask)

    # --- ycombmask: intersection of chroma activity and luma edge ---
    ycombmask = _expr([cuvmaskf, preymask], "x y min", tools=tools)
    ycombmask = core.std.Maximum(ycombmask, coordinates=[0, 0, 0, 1, 1, 0, 0, 0])
    ycombmask = core.std.Maximum(ycombmask, coordinates=[0, 0, 0, 1, 1, 0, 0, 0])
    ycombmask = core.std.Inflate(ycombmask)

    # uvcombmask: downscale premask to chroma dimensions, then back up for MaskedMerge
    cuv_w = diff_u.width
    cuv_h = diff_u.height
    if chr422 or chr420:
        neg_shift = -0.25
    elif fullchr:
        neg_shift = 0.0
    else:
        raise ValueError("SRFComb: unsupported chroma subsampling")

    uvcombmask      = core.resize.Bilinear(premask, cuv_w, cuv_h, src_left=neg_shift)
    uvcombmask_full = core.resize.Bilinear(uvcombmask, field_w, field_h)

    # --- pre2: blend pre into ogs on luma using premask ---
    pre2 = core.std.MaskedMerge(ogs, pre, premask, planes=[0])
    pre2 = core.std.Merge(pre2, _repair(pre2, ogs, 1, tools=tools))

    # --- MVTools motion analysis ---
    MV = get_mv(tools)
    super_search = MV.Super(pre2, pel=4, rfilter=4, blksize=8, overlap=2)
    bv1 = MV.Analyse(super_search, blksize=8, isb=True,  delta=2, overlap=2, dct=8)
    fv1 = MV.Analyse(super_search, blksize=8, isb=False, delta=2, overlap=2, dct=8)

    # --- lastLumaSpatialDeDot ---
    lastLSD   = core.std.MaskedMerge(separated, LumaSpatialDeDot, ycombmask, planes=[0])
    super_lsd = MV.Super(lastLSD, pel=4, levels=1, blksize=8, overlap=2)
    degrained = MV.Degrain1(lastLSD, super_lsd, bv1, fv1, thsad=thSAD, thsadc=thSADC)

    # --- Final merge: ycombmask on luma, uvcombmask on chroma ---
    merged = core.std.MaskedMerge(ogs,    degrained, ycombmask,       planes=[0])
    merged = core.std.MaskedMerge(merged, degrained, uvcombmask_full, planes=[1, 2])

    return _weave_fields(merged)


# ---------------------------------------------------------------------------
# Public function: SRFComb2
# ---------------------------------------------------------------------------

"""
SRFComb2 — VapourSynth port of the AviSynth function by real.finder (Doom9).
https://forum.doom9.org/showthread.php?t=186908 + https://github.com/realfinder/AVS-Stuff/blob/master/avs%202.6%20and%20up/SRFComb.avsi
Spatial/temporal dot-crawl and rainbow suppression for analogue captures.
Handles both interlaced and progressive sources.

Requirements
------------
  mv          https://github.com/Mr-Z-2697/vapoursynth-mvtools
  zsmooth     https://github.com/adworacz/zsmooth
  warp        https://github.com/Selur/vapoursynth-awarpsharp2  (API 4) or awarp https://github.com/HolyWu/VapourSynth-AWarp
  neo_fft     https://github.com/HomeOfAviSynthPlusEvolution/neo-fft
  neo_fft3d   https://github.com/HomeOfAviSynthPlusEvolution/neo_FFT3D  (API 3, fallback for neo_fft)
  fft3dfilter https://github.com/myrsloik/VapourSynth-FFT3DFilter  (API 3, fallback for neo_fft)
  bilateralgpu https://github.com/WolframRhodium/VapourSynth-BilateralGPU
  vszip       https://github.com/dnjulek/vapoursynth-zip
  bilateral   https://github.com/HomeOfVapourSynthEvolution/VapourSynth-Bilateral (fallback)
  akarin      https://github.com/AkarinVS                           (fallback)
  cranexpr    https://github.com/sgt0/cranexpr                      (fallback)

Optional Python modules
-----------------------
  color.py    https://github.com/Selur/VapoursynthScriptsInHybrid/blob/master/color.py
              Provides Tweak() for an accurate chroma-activity mask (ouvm).
              If not importable, a simpler approximation is used as fallback.
  sharpen.py  https://github.com/Selur/VapoursynthScriptsInHybrid/blob/master/sharpen.py
              Provides ContraSharpening() for post-degrain detail recovery.
              If not importable, contra-sharpening is silently skipped.
"""


def SRFComb2(
    clip: vs.VideoNode,
    *,
    dedot: bool | None = None,
    derainbow: bool | None = None,
    thsad: int | None = None,
    thsadc: int | None = None,
    pal: bool | None = None,
    progressive: bool | None = None,
    contrasharp: bool = True,
    bilateral_gpu: bool | None = None,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    """
    SRFComb2 — spatial + temporal dot-crawl and rainbow artefact reduction.

    Ported from the AviSynth function by real.finder (Doom9), v1.01.

    Parameters
    ----------
    clip : vs.VideoNode
        YUV planar input. Both interlaced and progressive are supported.
        For interlaced material the clip should *not* be pre-separated;
        fields are separated internally.
    dedot : bool, optional
        Enable luma (dot-crawl) reduction. Defaults to True for progressive,
        False for interlaced.
    derainbow : bool, optional
        Enable chroma (rainbow) reduction. Defaults to True for progressive,
        False for interlaced.
    thsad : int, optional
        SAD threshold for dot-crawl motion compensation.
        Defaults to 700 (progressive) or 500 (interlaced).
    thsadc : int, optional
        SAD threshold for rainbow motion compensation.
        Defaults to 700 (progressive) or 500 (interlaced).
    pal : bool, optional
        Hint that the source is PAL (25 fps). Affects mask expansion
        direction. Auto-detected from frame-rate when not given.
    progressive : bool, optional
        Force progressive (``True``) or interlaced (``False``) handling.
        When omitted, auto-detected from the ``_FieldBased`` frame
        property (0 = progressive, 1 = BFF, 2 = TFF). Override this
        if the source is mistagged.
    contrasharp : bool
        Apply contra-sharpening to the spatial clean against the degrain
        result (default ``True``); only used when ``dedot`` is on.
    bilateral_gpu : bool, optional
        ``False`` keeps the chroma bilateral filter on the CPU (vszip) even
        when a GPU port is loaded; by default a loaded GPU port
        (bilateralgpu_rtc, bilateralgpu, vszipcl, vszipcu) is used.

    Returns
    -------
    vs.VideoNode
        Processed clip in the same format as the input.

    Raises
    ------
    ValueError
        If the input is not planar YUV, or is greyscale.
    """

    if clip.format.color_family != vs.YUV:
        raise ValueError("SRFComb2: YUV planar input required")
    if clip.format.num_planes == 1:
        raise ValueError("SRFComb2: greyscale input is not supported")
    if clip.format.bits_per_sample != 8:
        raise vs.Error("SRFComb2: only 8 bit input is supported (vszip.Checkmate)")

    # ------------------------------------------------------------------
    # Resolve defaults
    # ------------------------------------------------------------------
    if progressive is None:
        field_based = clip.get_frame(0).props.get('_FieldBased', 0)
        progressive = field_based == 0
    else:
        field_based = 0 if progressive else 2  # assume TFF if forced interlaced

    dedot     = progressive if dedot     is None else dedot
    derainbow = progressive if derainbow is None else derainbow
    thsad     = (700 if progressive else 500) if thsad  is None else thsad
    thsadc    = (700 if progressive else 500) if thsadc is None else thsadc
    if pal is None:
        fps = clip.fps_num / clip.fps_den if clip.fps_den else 0
        pal = abs(fps - 25.0) < 0.1

    ss     = clip.format.subsampling_w  # 0 = 4:4:4, 1 = 4:2:2 / 4:2:0
    is_sub = ss > 0                     # True for 420 / 422

    # ------------------------------------------------------------------
    # Field separation (interlaced path)
    # ------------------------------------------------------------------
    fields = clip if progressive else core.std.SeparateFields(clip, tff=field_based == 2)
    oY = _luma(fields)

    # ------------------------------------------------------------------
    # Luma edge / comb mask
    # ------------------------------------------------------------------
    e_h = _mt_edge(oY, [0, 0, 0, -16, 0, 16, 0, 0, 0], 1, 0, 0, tools=tools)
    e_v = _mt_edge(oY, [0, 0, 0, 0, 2, -2, 0, 0, 0], 2, 3, 5, tools=tools)

    luma_edge = _mt_logic(e_h, e_v, "min", tools=tools)
    luma_edge = _mt_logic(luma_edge, core.std.Invert(oY), "min", tools=tools)

    # ------------------------------------------------------------------
    # UV difference mask (ouvm) — chroma activity map
    #
    # AviSynth: MakeDiff(Tweak(sat=0), Tweak(sat=PAL?20:10))
    # The diff between a fully desaturated clip and a heavily boosted one
    # is zero where chroma is already neutral and grows with colour content.
    # The U and V channels of that diff are then mapped through:
    #   x == range_half → 0,  else abs(range_half - x) * 2.28
    # and the per-pixel max of U and V is used as the activity signal.
    # ------------------------------------------------------------------
    mid = 1 << (clip.format.bits_per_sample - 1)

    if _color_tweak is not None:
        # Accurate path — uses color.Tweak
        tweak_zero  = _color_tweak(fields, sat=0, tools=tools)
        tweak_boost = _color_tweak(fields, sat=20 if pal else 10, tools=tools)
        chroma_diff = core.std.MakeDiff(tweak_zero, tweak_boost)
        u_diff_raw  = core.std.ShufflePlanes(chroma_diff, 1, vs.GRAY)
        v_diff_raw  = core.std.ShufflePlanes(chroma_diff, 2, vs.GRAY)
        uv_diff     = core.std.Interleave([u_diff_raw, v_diff_raw])
        uv_mapped   = _expr([uv_diff], f"x {mid} = 0 {mid} x - abs 2.28 * ?", tools=tools)
        ouvm_u      = core.std.SelectEvery(uv_mapped, 2, [0])
        ouvm_v      = core.std.SelectEvery(uv_mapped, 2, [1])
        ouvm_sub    = _mt_logic(ouvm_u, ouvm_v, "max", tools=tools)
    else:
        # Fallback — raw plane deviation from mid-grey
        u_plane  = core.std.ShufflePlanes(fields, 1, vs.GRAY)
        v_plane  = core.std.ShufflePlanes(fields, 2, vs.GRAY)
        u_dev    = _expr([u_plane], f"x {mid} - abs 2.28 *", tools=tools)
        v_dev    = _expr([v_plane], f"x {mid} - abs 2.28 *", tools=tools)
        ouvm_sub = _mt_logic(u_dev, v_dev, "max", tools=tools)

    # Resize ouvm to luma dimensions for mask combination
    ouvm      = _scale_chroma_mask(ouvm_sub, oY.width, oY.height, is_sub)
    # PAL expands in all directions, NTSC only horizontally
    ouvm      = _mt_expand(ouvm) if pal else _mt_expand_horizontal(ouvm)
    luma_mask = _mt_logic(ouvm, _mt_binarize(luma_edge, 30, tools=tools), "min", tools=tools)
    luma_mask = _mt_inflate(_mt_expand_horizontal(luma_mask, 2))

    # ------------------------------------------------------------------
    # Luma denoise (FFT3D)
    # ------------------------------------------------------------------
    cle_y = _fft3d(
        oY,
        sigma =15 if progressive else 33,
        sigma2=15 if progressive else 33,
        sigma3=10 if progressive else 22,
        sigma4=0,
        bt=1,
    tools=tools)

    if progressive:
        blur   = _box_blur(oY, hradius=1, vradius=1, tools=tools)
        detail = core.std.MakeDiff(oY, blur)
        cle_y  = core.std.MergeDiff(cle_y, _expr([detail], "x 0.25 *", tools=tools))
    else:
        # ABlur(blur=2): two passes of a separable 1-4-6-4-1 blur; awarp has no ABlur, std.Convolution approximates it
        warp_impl = pick_tool(tools, 'warp', ('awarpsharpmt', 'warp', 'awarp'))
        if warp_impl == 'awarpsharpmt':
            ablur = core.awarpsharpmt.aBlur(oY, blur=2, chroma=3)
        elif warp_impl == 'warp':
            ablur = core.warp.ABlur(oY, blur=2)
        else:
            ablur = core.std.Convolution(oY, [1, 4, 6, 4, 1], mode='hv')
            ablur = core.std.Convolution(ablur, [1, 4, 6, 4, 1], mode='hv')
        cle_y = core.std.Merge(cle_y, ablur)

    # ------------------------------------------------------------------
    # Luma repair chain
    # ------------------------------------------------------------------
    if progressive:
        # Progressive: no field separation involved, operate directly on frames.
        cle_y_rep = cle_y

        # Checkmate: suppress residual interlacing artefacts if vszip present
        cle_y_rep = core.vszip.Checkmate(cle_y_rep)

        # TemporalRepair: constrain temporally; reference is original unfiltered luma
        cle_y_rep = core.zsmooth.TemporalRepair(cle_y_rep, oY, mode=3)

        # Repair: constrain spatially to original luma
        cle_y_rep = _repair(cle_y_rep, oY, mode=3, tools=tools)

        cle_y_woven = cle_y_rep  # no weave needed for progressive
    else:
        # Interlaced: weave field pairs into frames for temporal operations,
        # then re-separate for field-level spatial repair, then re-weave.
        cle_y_woven = _weave_fields(cle_y)
        cle_y_woven = core.vszip.Checkmate(cle_y_woven)

        # TemporalRepair on woven frames; reference is woven original luma
        oY_woven    = _weave_fields(oY)
        cle_y_woven = core.zsmooth.TemporalRepair(cle_y_woven, oY_woven, mode=3)

        # Repair at field level: re-separate so dimensions match cle_y and the fields clip below
        cle_y_sep   = core.std.SeparateFields(cle_y_woven, tff=field_based == 2)
        cle_y_woven = _repair(cle_y_sep, cle_y, mode=3, tools=tools)

    # Replace luma in fields clip with repaired luma, then apply luma mask
    luma_cleaned_yuv = core.std.ShufflePlanes(
        [cle_y_woven, fields, fields], [0, 1, 2], vs.YUV
    )
    luma_merged = core.std.MaskedMerge(fields, luma_cleaned_yuv, luma_mask)

    # ------------------------------------------------------------------
    # Chroma comb mask
    # ------------------------------------------------------------------
    chm_h = _mt_expand_horizontal(_mt_edge(oY, [0, 0, 0, -1, 0, 1, 0, 0, 0], 1, 10, 10, tools=tools))

    chm = _mt_logic(chm_h, e_v, "min", tools=tools)
    chm = _mt_logic(chm, _mt_binarize(core.std.Invert(oY), 50, tools=tools), "min", tools=tools)
    chm = _mt_expand_horizontal(chm)
    chm = _mt_inflate(chm)

    # ------------------------------------------------------------------
    # Chroma denoise (FFT3D, sigma2/3/4 only → chroma planes)
    # ------------------------------------------------------------------
    chroma_clean = _fft3d(
        luma_merged,
        sigma =0,
        sigma2=11 if progressive else 22,
        sigma3= 5 if progressive else 11,
        sigma4=22 if progressive else 44,
        bt=1,
    tools=tools)
    spati_comb_c = core.std.MaskedMerge(luma_merged, chroma_clean, chm)

    # ------------------------------------------------------------------
    # UV bilateral smoothing
    # ------------------------------------------------------------------
    u_in = core.std.ShufflePlanes(spati_comb_c, 1, vs.GRAY)
    v_in = core.std.ShufflePlanes(spati_comb_c, 2, vs.GRAY)
    uv_interleaved = core.std.Interleave([u_in, v_in])
    uv_filtered    = _bilateral(uv_interleaved, sigmaS=1.4, sigmaR=0.028, gpu=bilateral_gpu, tools=tools)
    u_filtered     = core.std.SelectEvery(uv_filtered, 2, [0])
    v_filtered     = core.std.SelectEvery(uv_filtered, 2, [1])
    spati_comb_c   = core.std.ShufflePlanes(
        [spati_comb_c, u_filtered, v_filtered], [0, 0, 0], vs.YUV
    )

    # ------------------------------------------------------------------
    # aWarpSharp2 chroma sharpening
    # ------------------------------------------------------------------
    if pick_tool(tools, 'warp', ('awarpsharpmt', 'warp', 'awarp')) == 'warp':
        spati_comb_c = core.warp.AWarpSharp2(spati_comb_c, depth=[16, 8, 8], chroma=1, planes=[1, 2])
    else:
        import sharpen
        spati_comb_c = sharpen.AWarpSharp2(spati_comb_c, depth=[16, 8, 8], chroma=1, planes=[1, 2], tools=tools)

    # Combined luma+chroma combmask for the final merge
    chm_uv_resized = _scale_chroma_mask(chm, ouvm_sub.width, ouvm_sub.height, is_sub)
    full_comb_mask = core.std.ShufflePlanes(
        [luma_mask, chm_uv_resized, chm_uv_resized], [0, 0, 0], vs.YUV
    )

    # ------------------------------------------------------------------
    # Motion compensation — separate search super and degrain super
    # ------------------------------------------------------------------
    MV = get_mv(tools)
    if progressive:
        super_search  = MV.Super(spati_comb_c, rfilter=4, blksize=8, overlap=2)
        super_degrain = MV.Super(fields, levels=1, blksize=8, overlap=2)

        bv = MV.Analyse(super_search, isb=True,  delta=1, overlap=2, dct=8)
        fv = MV.Analyse(super_search, isb=False, delta=1, overlap=2, dct=8)

        degrain = MV.Degrain1(fields, super_degrain, bv, fv,
                                   thsad=thsad, thsadc=thsadc)
    else:
        even_sc = core.std.SelectEvery(spati_comb_c, 2, [0])
        odd_sc  = core.std.SelectEvery(spati_comb_c, 2, [1])
        even_o  = core.std.SelectEvery(fields, 2, [0])
        odd_o   = core.std.SelectEvery(fields, 2, [1])

        sup_se = MV.Super(even_sc, rfilter=4, blksize=8, overlap=2)
        sup_so = MV.Super(odd_sc,  rfilter=4, blksize=8, overlap=2)
        sup_de = MV.Super(even_o,  levels=1, blksize=8, overlap=2)
        sup_do = MV.Super(odd_o,   levels=1, blksize=8, overlap=2)

        bv_e = MV.Analyse(sup_se, isb=True,  delta=1, overlap=2, dct=8)
        fv_e = MV.Analyse(sup_se, isb=False, delta=1, overlap=2, dct=8)
        bv_o = MV.Analyse(sup_so, isb=True,  delta=1, overlap=2, dct=8)
        fv_o = MV.Analyse(sup_so, isb=False, delta=1, overlap=2, dct=8)

        even_d  = MV.Degrain1(even_o, sup_de, bv_e, fv_e, thsad=thsad, thsadc=thsadc)
        odd_d   = MV.Degrain1(odd_o,  sup_do, bv_o, fv_o, thsad=thsad, thsadc=thsadc)
        degrain = core.std.Interleave([even_d, odd_d])

    # ------------------------------------------------------------------
    # Motion mask + selective degrain merge
    # ------------------------------------------------------------------
    if dedot or derainbow:
        if progressive:
            mmask_bv    = MV.Mask(fields, bv, kind=0, ml=1, ysc=255)
            mmask_fv    = MV.Mask(fields, fv, kind=0, ml=1, ysc=255)
            motion_mask = _mt_logic(mmask_bv, mmask_fv, "max", tools=tools)
        else:
            mmask_bv_e  = MV.Mask(even_o, bv_e, kind=0, ml=1, ysc=255)
            mmask_fv_e  = MV.Mask(even_o, fv_e, kind=0, ml=1, ysc=255)
            mmask_bv_o  = MV.Mask(odd_o,  bv_o, kind=0, ml=1, ysc=255)
            mmask_fv_o  = MV.Mask(odd_o,  fv_o, kind=0, ml=1, ysc=255)
            mmask_e     = _mt_logic(mmask_bv_e, mmask_fv_e, "max", tools=tools)
            mmask_o     = _mt_logic(mmask_bv_o, mmask_fv_o, "max", tools=tools)
            motion_mask = core.std.Interleave([mmask_e, mmask_o])

        # TemporalSoften + expand to smooth and widen the motion mask
        ts          = _temporal_soften(motion_mask, 2, 255, 255, 0, 2, tools=tools)
        motion_mask = _mt_logic(motion_mask, _mt_expand(ts, 1), "max", tools=tools)
        motion_mask = _mt_expand(motion_mask, 1)
        motion_mask = _mt_expand_horizontal(motion_mask)
        motion_mask = _mt_inflate(motion_mask)

        # ContraSharpening on the spatial clean against the degrain result, only with dedot
        if dedot and contrasharp and _contra_sharpening is not None:
            sharp = _contra_sharpening(spati_comb_c, degrain, tools=tools)
        else:
            sharp = spati_comb_c

        # Spatial clean where there is motion, degrain result where there is none; planes that are off keep the degrain result
        if dedot and derainbow:
            mc_merged = core.std.MaskedMerge(degrain, sharp, motion_mask, planes=[0, 1, 2])
        elif dedot:
            mc_merged = core.std.MaskedMerge(degrain, sharp, motion_mask, planes=[0])
        else:  # derainbow only
            mc_merged = core.std.MaskedMerge(degrain, sharp, motion_mask, planes=[1, 2])
    else:
        mc_merged = degrain

    # ------------------------------------------------------------------
    # Final merge: blend result back over original via full combmask
    # ------------------------------------------------------------------
    final = core.std.MaskedMerge(fields, mc_merged, full_comb_mask)

    return final if progressive else _weave_fields(final)
    
    
# requires:
#   BiFrost: https://github.com/dubhatervapoursynth/vapoursynth-bifrost
#   CNR2 (used as fallback when zsmooth is not installed):
#            https://github.com/dubhatervapoursynth/vapoursynth-cnr2
#   TemporalSoften (used as fallback when zsmooth is not installed):
#            https://github.com/dubhatervapoursynth/vapoursynth-temporalsoften
# optional, used automatically when present:
#   akarin:  https://github.com/AkarinVS/vapoursynth-plugin      (faster Expr; falls back to std.Expr)
#   zsmooth: https://github.com/adworacz/zsmooth                 (Cnr4 + faster TemporalSoften)
#   scenechange: https://github.com/Tatsh/scenechange            (feeds the scene-change props
#            that Cnr4 and TemporalSoften consume; without it misc.SCDetect steps in, which
#            needs no plugin at all)
def ChubbyRain2(c: vs.VideoNode, th: int = 10, radius: int = 10, show: bool = False, sft: int = 10, interlaced: bool = False, scd_thscd1: float = 400.0, scd_thscd2: float = 130.0, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    if interlaced:
        c = core.std.SeparateFields(c)

    bits = c.format.bits_per_sample
    is_float = c.format.sample_type == vs.FLOAT
    # th/sft are tuned on an 8bit (0-255) scale; scale to the clip's actual range
    peak = 1.0 if is_float else (1 << bits) - 1
    th_scaled = th / 255 if is_float else th * peak // 255

    u = core.std.ShufflePlanes(c, 1, vs.GRAY)
    v = core.std.ShufflePlanes(c, 2, vs.GRAY)

    uc = core.std.Convolution(u, matrix=[1, -2, 1], mode="v")
    vc = core.std.Convolution(v, matrix=[1, -2, 1], mode="v")

    cc = core.std.Convolution(c, matrix=[1, 2, 1], mode="v", divisor=4, planes=[0, 1, 2])
    cc = core.bifrost.Bifrost(cc, interlaced=False)

    cnr4 = zsmooth_namespace(tools, 'cnr', ('zsmooth', 'cnr2'))
    if cnr4:
        # Cnr4 and the TemporalSoften below both consume _SceneChangePrev/Next; Cnr2 did
        # the detection internally via scdthr=10.0, so reproduce that ~10% threshold here.
        if pick_tool(tools, 'scd', ('scd', 'misc', 'std'), lambda name: name != 'scd' or (hasattr(core, 'scd') and not is_float),
                     candidates=('scd', 'misc', 'std', 'mv')) == 'scd':
            # scd.Detect's thresh is an absolute 0-254 (x2^(bits-8)) luma-diff value, not a
            # percentage, so scale the 10% onto that range.
            thresh = max(1, round(0.10 * 254 * (1 << max(bits - 8, 0))))
            cc = core.scd.Detect(clip=cc, thresh=thresh)
        else:
            cc = SCDetect(clip=cc, threshold=0.10, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)

        # mode/tmode/radius/sense/str below reproduce Cnr2's defaults
        # (mode="oxx", scdthr=10.0, ln/un/vn=35/47/47, lm/um/vm=192/255/255)
        cc = getattr(core, cnr4).Cnr4(cc, mode="oxx", tmode=2, radius=2, sense=[35, 47, 47], str=[192, 255, 255], scenechange=True)
    else:
        cc = core.cnr2.Cnr2(cc)  # defaults: mode="oxx", scdthr=10.0, ln=35, lm=192, un=47, um=255, vn=47, vm=255

    focus2 = (tools or {}).get('temporalsoften') == 'focus2' and hasattr(core, 'focus2') and 1 <= radius <= 7
    soften_tools = tools
    if (tools or {}).get('temporalsoften') == 'focus2' and not focus2:
        warnings.warn('tools: temporalsoften "focus2" cannot serve this call (radius 1 to 7), using the default order')
    if (tools or {}).get('temporalsoften') == 'focus2':
        soften_tools = {key: value for key, value in tools.items() if key != 'temporalsoften'}
    soften = zsmooth_namespace(soften_tools, 'temporalsoften', ('zsmooth', 'focus'))
    if focus2:
        # focus2 reads _SceneChangePrev/Next whenever scenechange > 0; the Cnr2 path above sets none
        if not cnr4:
            cc = SCDetect(clip=cc, threshold=0.10, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)
        # focus2 compares chroma_threshold with raw samples, so sft is scaled like zsmooth's scalep
        sft_scaled = sft / 255 if is_float else sft * peak // 255
        cc = core.focus2.TemporalSoften2(cc, radius=radius, luma_threshold=0, chroma_threshold=sft_scaled, scenechange=1, mode=2)
    elif soften:
        # zsmooth takes one threshold per plane and scales it itself (scalep=True)
        # scenechange=-1 consumes the props set above; any positive value makes zsmooth
        # demand the miscfilters plugin so it can detect scene changes itself
        cc = getattr(core, soften).TemporalSoften(cc, radius=radius, threshold=[0, sft, sft], scenechange=-1, scalep=True)
    else:
        # dubhater's focus.TemporalSoften; effectively 8bit-only, so no manual scaling here
        cc = core.focus.TemporalSoften(cc, radius=radius, luma_threshold=0, chroma_threshold=sft, scenechange=2, mode=2)

    expr = f"x y + {th_scaled} > {peak} 0 ?"
    rainbow = getattr(core, pick_tool(tools, 'expr', ('akarin', 'std'))).Expr([uc, vc], expr)
    rainbow = core.resize.Point(rainbow, width=c.width, height=c.height)

    for _ in range(3):
        rainbow = core.std.Maximum(rainbow)

    # like the original only chroma is replaced; luma stays untouched
    output = core.std.MaskedMerge(c, cc, rainbow, planes=[1, 2])

    if show:
        # hand the mask back in the source format, so the caller's chain keeps its
        # colour family and the interlaced case still weaves
        output = core.resize.Point(rainbow, format=c.format.id)

    if interlaced:
        output = core.std.DoubleWeave(output)
        output = core.std.SelectEvery(output, cycle=2, offsets=0)

    return output