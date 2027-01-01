from __future__ import annotations
import vapoursynth as vs
core = vs.core
from misc import get_mv, SCDetect
from helpers import GetPlane, get_expr, is_limited_range, tool_function, zsmooth_namespace

"""
SpotDelta (Spotless + Delta Restore) – VapourSynth Port
======================================================
Original AviSynth script by chmars (17/06/2021)
VapourSynth port based on the AviSynth source and the VS SpotLess implementation.

Avisynth SpotLessDelta: https://forum.doom9.org/showthread.php?p=1946031
Avisynth SpotLess: https://forum.doom9.org/showthread.php?t=181777

Requirements
------------
  mvtools      (core.mv)
  tmedian      (core.tmedian)  – or zsmooth / ttmpsm
  misc         (core.misc)     – or hysteresis
  akarin / cranexpr / std.Expr – for mask Expr operations
  spotless     (core.spotless) – optional, does the sharpening and the masks of SpotDelta much faster, same result

Usage
-----
  import vapoursynth as vs
  from SpotLess import SpotDelta

  core = vs.core
  src  = core.lsmas.LWLibavSource("myclip.mkv")

  # Option A – cleaned clip (default):
  SpotDelta(src).set_output()

  # Option B – with grain restoration:
  SpotDelta(src, thsad=5000, rgr=True, rgr1=5, rgr2=10).set_output()

  # Option C – side-by-side comparison (source | SpotLess | SpotDelta):
  SpotDelta(src, output='stacked').set_output()

  # Option D – interleaved comparison:
  SpotDelta(src, output='interleaved').set_output()

  # Option E – SpotLess vs SpotDelta + exaggerated-chroma diff:
  SpotDelta(src, output='versus_stacked').set_output()

  # Option F – all four panels including exaggerated-chroma diff:
  SpotDelta(src, output='full_stacked').set_output()
"""

from typing import Any, Callable, Dict, Mapping, Optional

# ---------------------------------------------------------------------------
# Plugin selectors
# ---------------------------------------------------------------------------

def _expr_fn(tools: Optional[Mapping[str, str]] = None) -> Callable[..., vs.VideoNode]:
    """Pick the Expr plugin: tools['expr'], else akarin, cranexpr, std."""
    return get_expr(tools)

def _boxblur_fn(tools: Optional[Mapping[str, str]] = None) -> Callable[..., vs.VideoNode]:
    """Pick the BoxBlur: tools['boxblur'], else vszip, else std."""
    return tool_function(tools, 'boxblur', 'BoxBlur')

def _hysteresis_fn(tools: Optional[Mapping[str, str]] = None) -> Callable[..., vs.VideoNode]:
    """Pick the Hysteresis: tools['hysteresis'], else hysteresis, else misc."""
    return tool_function(tools, 'hysteresis', 'Hysteresis')


# ---------------------------------------------------------------------------
# Thin Expr wrappers  (single-plane / GRAY only)
# ---------------------------------------------------------------------------

def _expr1(clip: vs.VideoNode, expr: str, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Single-input Expr on a GRAY clip."""
    assert clip.format.num_planes == 1, "_expr1 requires a GRAY clip"
    return _expr_fn(tools=tools)([clip], [expr])

def _expr2(a: vs.VideoNode, b: vs.VideoNode, expr: str, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Two-input Expr on two GRAY clips with identical format."""
    assert a.format.num_planes == 1 and b.format.num_planes == 1, \
        "_expr2 requires GRAY inputs"
    return _expr_fn(tools=tools)([a, b], [expr])


# ---------------------------------------------------------------------------
# Plane helpers
# ---------------------------------------------------------------------------

def _scale8(value: float, clip: vs.VideoNode) -> float:
    """An 8-bit value (0-255) scaled to the bit depth of clip, like rgr1/rgr2."""
    return value * ((1 << clip.format.bits_per_sample) - 1) / 255.0

def _blank_gray(ref: vs.VideoNode) -> vs.VideoNode:
    """Black GRAY clip matching the format/size of ref (which may be GRAY or YUV)."""
    gray_fmt = core.query_video_format(
        vs.GRAY,
        ref.format.sample_type,
        ref.format.bits_per_sample
    )
    return core.std.BlankClip(ref, format=gray_fmt.id)


# ---------------------------------------------------------------------------
# Diff helpers
# ---------------------------------------------------------------------------

def _makediff(a: vs.VideoNode, b: vs.VideoNode) -> vs.VideoNode:
    """
    core.std.MakeDiff on two GRAY clips.
    Stores (a - b + mid) with proper clamping for any bit depth.
    """
    assert a.format.num_planes == 1 and b.format.num_planes == 1, \
        "_makediff requires GRAY inputs"
    return core.std.MakeDiff(a, b)

def _adddiff(base: vs.VideoNode, diff: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Inverse of MakeDiff: computes (base + diff - mid) with proper clamping.
    core.std.AddDiff does not exist in VapourSynth, so we use Expr.
    """
    assert base.format.num_planes == 1 and diff.format.num_planes == 1, \
        "_adddiff requires GRAY inputs"
    bits = base.format.bits_per_sample
    mid  = 1 << (bits - 1)
    peak = (1 << bits) - 1
    return _expr2(base, diff, f'x y + {mid} - 0 max {peak} min', tools=tools)


# ---------------------------------------------------------------------------
# Exaggerated-chroma diff
# ---------------------------------------------------------------------------

def _exaggerated_chroma_diff(source: vs.VideoNode,
                              filtered: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Diff clip where luma is a plain MakeDiff and chroma differences are
    amplified 3x, making colour artefacts clearly visible.
    """
    diff1 = core.std.MakeDiff(source, filtered)
    if source.format.sample_type == vs.FLOAT:
        # float differences are centred at 0; luma gets mid-grey as its neutral value, like the integer formats
        return _expr_fn(tools=tools)([diff1], ['x 0.5 + 0 max 1 min'] + ['x 3 * -0.5 max 0.5 min'] * 2)

    bits = source.format.bits_per_sample
    mid  = 1 << (bits - 1)
    peak = (1 << bits) - 1

    def _boost_chroma(base: vs.VideoNode, addend: vs.VideoNode) -> vs.VideoNode:
        """Add addend chroma onto base chroma (+mid offset); luma untouched."""
        exprs = [
            '',                                        # luma: unchanged
            f'x y + {mid} - 0 max {peak} min',        # U: accumulate
            f'x y + {mid} - 0 max {peak} min',        # V: accumulate
        ]
        return _expr_fn(tools=tools)([base, addend], exprs)

    diff2 = _boost_chroma(diff1, diff1)   # chroma x2
    diff3 = _boost_chroma(diff2, diff1)   # chroma x3

    # Recombine: luma from diff1 (plain), chroma from diff3 (3x amplified)
    return core.std.ShufflePlanes(
        [diff1, diff3, diff3], [0, 1, 2], source.format.color_family
    )


# ---------------------------------------------------------------------------
# Basic mask operations  (all GRAY in, GRAY out)
# ---------------------------------------------------------------------------

def _binarize(clip: vs.VideoNode, threshold: float, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    bits = clip.format.bits_per_sample
    peak = (1 << bits) - 1
    return _expr1(clip, f'x {threshold} > {peak} 0 ?', tools=tools)

def _logic_or(a: vs.VideoNode, b: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    return _expr2(a, b, 'x y max', tools=tools)

def _logic_and(a: vs.VideoNode, b: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    return _expr2(a, b, 'x y min', tools=tools)

def _suppress_with(mask: vs.VideoNode, suppression: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """mask = max(mask − suppression, 0)"""
    return _expr2(mask, suppression, 'x y - 0 max', tools=tools)

def _add_to(mask: vs.VideoNode, other: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    return _logic_or(mask, other, tools=tools)

def _must_not_overlap(mask: vs.VideoNode, other: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    expanded = _hysteresis_fn(tools=tools)(other, mask)
    return _expr2(mask, expanded, 'x y - 0 max', tools=tools)


# ---------------------------------------------------------------------------
# Morphological helpers  (use native Maximum / Minimum)
# ---------------------------------------------------------------------------

def _remove_small_spots(mask: vs.VideoNode, spot_size: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Erode spot_size times, then hysteresis-restore to original extent."""
    eroded = mask
    for _ in range(spot_size):
        eroded = core.std.Minimum(eroded)
    return _hysteresis_fn(tools=tools)(eroded, mask)

def _expand_mask(mask: vs.VideoNode, amount: int, blur: float = 0.0, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Dilate amount times, then optionally blur."""
    for _ in range(amount):
        mask = core.std.Maximum(mask)
    if blur > 0:
        r = max(1, int(blur * 2))
        mask = _boxblur_fn(tools=tools)(mask, hradius=r, vradius=r)
    return mask

def _must_be_near(mask: vs.VideoNode, other: vs.VideoNode,
                  max_distance: int, expanded: bool = False, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    ea         = max_distance // 2
    eb         = max_distance - ea
    mask_exp   = _expand_mask(mask,  ea, tools=tools)
    other_exp  = _expand_mask(other, eb, tools=tools)
    common     = _logic_or(mask_exp, other_exp, tools=tools)
    if expanded:
        return common
    other_near = _hysteresis_fn(tools=tools)(other, common)
    return _logic_and(mask, other_near, tools=tools)

def _z_padding(clip: vs.VideoNode,
               left: int, top: int, right: int, bottom: int) -> vs.VideoNode:
    """Crop edges then restore with neutral (black) border."""
    cropped = core.std.Crop(clip, left, right, top, bottom)
    return core.std.AddBorders(cropped, left, right, top, bottom)


# ---------------------------------------------------------------------------
# Edge detection  (Scharr, GRAY output)
# ---------------------------------------------------------------------------

def _scharr(clip: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Scharr edge magnitude – operates on luma, returns GRAY. Scaled like mt_edge: absolute value / 16 (sum of the positive weights)."""
    g  = GetPlane(clip,0)
    # saturate=False gives the absolute value, so edges of both directions count
    sx = core.std.Convolution(g, matrix=[3, 0, -3, 10, 0, -10, 3, 0, -3], divisor=16, saturate=False)
    sy = core.std.Convolution(g, matrix=[3, 10, 3, 0, 0, 0, -3, -10, -3], divisor=16, saturate=False)
    return _expr2(sx, sy, 'x x * y y * + sqrt', tools=tools)


# ---------------------------------------------------------------------------
# Luma delta mask  →  GRAY
# ---------------------------------------------------------------------------

def _luma_delta_mask(source: vs.VideoNode,
                     filtered: vs.VideoNode,
                     direction: str,
                     brightness: float = 0.9,
                     limit_brightness: Optional[float] = None,
                     limit_abs_brightness: float = 0.0,
                     spot_size: int = 2, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Returns a GRAY mask.
      direction '>' : pixels where source luma > filtered luma (by brightness ratio)
      direction '<' : pixels where source luma < filtered luma
    brightness / limit_brightness are ratios relative to the mid-grey value.
    """
    if limit_brightness is None:
        limit_brightness = brightness

    bits = source.format.bits_per_sample
    mid  = 1 << (bits - 1)
    peak = (1 << bits) - 1
    thr  = int(mid * brightness)
    op   = '>' if direction == '>' else '<'

    diff      = _makediff(GetPlane(source,0), GetPlane(filtered,0))
    mask      = _expr1(diff, f'x {thr} {op} {peak} 0 ?', tools=tools)
    mask_orig = mask

    if limit_brightness != brightness:
        lim  = int(mid * limit_brightness)
        sup  = _expr1(diff, f'x {lim} {op} {peak} 0 ?', tools=tools)
        mask = _suppress_with(mask, sup, tools=tools)

    if limit_abs_brightness > 0.0:
        abs_thr = int(peak * limit_abs_brightness)
        luma    = GetPlane(source,0)
        mask    = _expr2(mask, luma, f'y {abs_thr} < 0 x ?', tools=tools)

    mask = _remove_small_spots(mask, spot_size, tools=tools)

    if limit_brightness != brightness or limit_abs_brightness > 0.0:
        mask = _hysteresis_fn(tools=tools)(mask, mask_orig)

    return mask


# ---------------------------------------------------------------------------
# Chroma delta mask  →  GRAY
# ---------------------------------------------------------------------------

def _chroma_delta_mask(source: vs.VideoNode,
                       filtered: vs.VideoNode,
                       delta: int = 3,
                       spot_size: int = 2, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Returns a GRAY mask selecting pixels with large chroma difference
    (Euclidean distance sqrt(Δu² + Δv²)).
    """
    u_diff = _makediff(GetPlane(source, 1), GetPlane(filtered, 1))
    v_diff = _makediff(GetPlane(source, 2), GetPlane(filtered, 2))

    bits    = source.format.bits_per_sample
    mid     = 1 << (bits - 1)

    u_delta = _expr1(u_diff, f'x {mid} - abs', tools=tools)
    v_delta = _expr1(v_diff, f'x {mid} - abs', tools=tools)

    W, H = source.width, source.height
    if u_delta.width != W or u_delta.height != H:
        u_delta = core.resize.Bilinear(u_delta, W, H)
        v_delta = core.resize.Bilinear(v_delta, W, H)

    uv_delta = _expr2(u_delta, v_delta, 'x x * y y * + sqrt', tools=tools)
    mask     = _binarize(uv_delta, _scale8(delta, source), tools=tools)  # delta is an 8-bit value
    mask     = _remove_small_spots(mask, spot_size, tools=tools)

    return mask   # GRAY


# ---------------------------------------------------------------------------
# DeltaRestore  –  applies GRAY masks via MaskedMerge(first_plane=True)
# ---------------------------------------------------------------------------

def _delta_restore(filtered: vs.VideoNode,
                   source: vs.VideoNode,
                   luma:             Optional[vs.VideoNode] = None,
                   chroma:           Optional[vs.VideoNode] = None,
                   chroma_override:  Optional[vs.VideoNode] = None,
                   edges:            Optional[vs.VideoNode] = None,
                   dark:             Optional[vs.VideoNode] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    assert any(m is not None for m in [luma, chroma, chroma_override, dark]), \
        "DeltaRestore: need at least one mask"

    mask = luma if luma is not None else _blank_gray(filtered)

    if chroma          is not None: mask = _add_to(mask, chroma, tools=tools)
    if chroma_override is not None: mask = _add_to(mask, chroma_override, tools=tools)
    if edges           is not None: mask = _must_not_overlap(mask, edges, tools=tools)
    if dark            is not None: mask = _add_to(mask, dark, tools=tools)

    # first_plane=True: GRAY mask is broadcast to all planes of the YUV clips
    return core.std.MaskedMerge(filtered, source, mask, first_plane=True)


def _dark_delta_mask(mask: vs.VideoNode,
                     secondary: Optional[vs.VideoNode] = None,
                     edge_mask: Optional[vs.VideoNode] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    if secondary is not None: mask = _add_to(mask, secondary, tools=tools)
    if edge_mask is not None: mask = _must_not_overlap(mask, edge_mask, tools=tools)
    return mask


# ---------------------------------------------------------------------------
# UnsharpMask  –  luma sharpened via MakeDiff + Expr, chroma untouched
# ---------------------------------------------------------------------------

def _unsharp_mask(clip: vs.VideoNode,
                  strength: int = 80,
                  radius: int = 5,
                  threshold: int = 1, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Unsharp mask applied to luma only.
    Uses the spotless plugin if it is loaded, else BoxBlur and MakeDiff; inverse diff applied via Expr.
    """
    if hasattr(core, 'spotless'):
        return core.spotless.Sharpen(clip, strength=strength, radius=radius, threshold=threshold)

    luma    = GetPlane(clip,0)
    blurred = _boxblur_fn(tools=tools)(luma, hradius=radius, vradius=radius)

    bits = clip.format.bits_per_sample
    peak = (1 << bits) - 1
    s    = strength / 100.0
    threshold = _scale8(threshold, clip)  # threshold is an 8-bit value

    diff           = _makediff(luma, blurred)
    sharpened_diff = _expr1(diff,
        f'x {1 << (bits-1)} - dup abs {threshold} > swap {s} * 0 ? '
        f'{1 << (bits-1)} + 0 max {peak} min', tools=tools)  # mid + (|d| > threshold ? d * strength : 0)
    # Add sharpening back: base + diff - mid  (core.std.AddDiff does not exist in VS)
    result_luma    = _adddiff(luma, sharpened_diff, tools=tools)

    if clip.format.num_planes == 1:
        return result_luma

    return core.std.ShufflePlanes(
        [result_luma, clip, clip], [0, 1, 2], clip.format.color_family
    )


# ---------------------------------------------------------------------------
# RestoreGrain  –  uses MakeDiff + Expr (approximates mRD_RestoreGrain)
# ---------------------------------------------------------------------------

def _restore_grain(filtered: vs.VideoNode,
                   source: vs.VideoNode,
                   val1: int = 10,
                   val2: int = 20, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Blends original film grain from source back into the cleaned filtered clip.

    The algorithm:
      d = MakeDiff(source, filtered) - mid       # per-pixel difference
      weight = clamp((str2 - abs(d)) / (str2 - str1), 0, 1)
      result = AddDiff(filtered_luma, d * weight + mid)

    Small differences (grain) come back fully, large ones (removed spots) stay
    removed, with a linear fade in between.

    val1 (str1): differences up to this are fully restored.
                 Range 1–50, default 10.
    val2 (str2): differences from this on are not restored.
                 Range 1–50, default 20. If val2 <= val1, the cut is hard at val1.
    """
    bits = source.format.bits_per_sample
    mid  = 1 << (bits - 1)
    peak = (1 << bits) - 1

    # Scale str1/str2 from 8-bit units to the actual bit depth
    scale = peak / 255.0
    str1  = val1 * scale
    str2  = val2 * scale

    src_luma = GetPlane(source,0)
    flt_luma = GetPlane(filtered,0)

    # diff = source - filtered, stored with mid offset (MakeDiff convention)
    diff = _makediff(src_luma, flt_luma)

    if str2 > str1:
        weight = f'{str2} swap - {str2 - str1} / 0 max 1 min '  # fade from 1 at str1 to 0 at str2
    else:
        weight = f'{str1} <= 1 0 ? '                            # hard cut at str1
    expr = (
        f'x {mid} - '                              # d = diff - mid
        f'dup abs '                                # abs_d  (stack: d abs_d)
        f'{weight}'                                # weight (stack: d weight)
        f'* '                                      # d * weight
        f'{mid} + 0 max {peak} min'                # + mid, clamp to valid range
    )
    grain_diff  = _expr1(diff, expr, tools=tools)
    result_luma = _adddiff(flt_luma, grain_diff, tools=tools)

    if filtered.format.num_planes == 1:
        return result_luma

    # Luma restored, chroma copied from filtered
    return core.std.ShufflePlanes(
        [result_luma, filtered, filtered], [0, 1, 2], filtered.format.color_family
    )


# ---------------------------------------------------------------------------
# SpotLess
# ---------------------------------------------------------------------------

def _shift_clip(clip: vs.VideoNode, k: int) -> vs.VideoNode:
    """Frame n of the result is frame n+k of clip, clamped to the clip range."""
    n = clip.num_frames
    k = max(-(n - 1), min(n - 1, k))
    if k > 0:
        return clip[k:] + clip[-1] * k
    if k < 0:
        return clip[0] * (-k) + clip[:n + k]
    return clip


def _mirror_ends(clip: vs.VideoNode, count: int, start: bool, end: bool) -> vs.VideoNode:
    """Add count frames mirrored around the first and/or last frame, which is not repeated itself."""
    if (start or end) and clip.num_frames <= count:
        raise vs.Error(f'SpotLess: mStart and mEnd need more than radT ({count}) frames')
    n = clip.num_frames
    padded = clip
    if start:
        padded = core.std.Reverse(clip[1:count + 1]) + padded
    if end:
        padded = padded + core.std.Reverse(clip[n - 1 - count:n - 1])
    return padded


def _scene_distances(scenes: vs.VideoNode, radT: int, first: int, last: int) -> vs.VideoNode:
    """Store the distance (< radT) to the first/last frame of the scene in _SpotLessSceneP/Q, -1 = farther; frames outside first..last count as no cut."""
    back = [_shift_clip(scenes, -k) for k in range(radT)]
    fwd  = [_shift_clip(scenes, k) for k in range(1, radT)]

    def _props(n: int, f: Any) -> vs.VideoFrame:
        f = f if isinstance(f, list) else [f]
        p = q = -1
        for k in range(radT):
            m = n - k
            if m <= first:
                break
            if f[k].props.get('_SceneChangePrev', 0):
                p = k
                break
        for k in range(radT):
            m = n + k
            if m >= last:
                break
            if (f[0] if k == 0 else f[radT + k - 1]).props.get('_SceneChangeNext', 0):
                q = k
                break
        out = f[0].copy()
        out.props['_SpotLessSceneP'] = p
        out.props['_SpotLessSceneQ'] = q
        return out

    return core.std.ModifyFrame(scenes, back + fwd, _props)


def _outside_scene(o: int, p: int, q: int) -> bool:
    """True if temporal offset o lies outside the scene window [-p, q] (-1 = no limit)."""
    return (o < 0 and 0 <= p < -o) or (o > 0 and 0 <= q < o)


def _scene_limited(neighbour: vs.VideoNode, center: vs.VideoNode, o: int, dist: vs.VideoNode) -> vs.VideoNode:
    """Neighbour at offset o, replaced by the current frame when o crosses a scene change."""
    def _pick(n: int, f: vs.VideoFrame) -> vs.VideoNode:
        return center if _outside_scene(o, f.props['_SpotLessSceneP'], f.props['_SpotLessSceneQ']) else neighbour
    return core.std.FrameEval(neighbour, _pick, prop_src=dist)


def SpotLess(
    clip: vs.VideoNode,
    radT: int = 1,
    thsad: int = 10000,
    thsad2: int = None,
    pel: int = None,
    chroma: bool = True,
    ablksize: int = None,
    aoverlap: int = None,
    asearch: int = None,
    asearchparam: int = None,
    ssharp: int = None,
    pglobal: bool = True,
    rec: bool = False,
    rblksize: int = None,
    roverlap: int = None,
    rsearch: int = None,
    truemotion: bool = True,
    rfilter: int = None,
    blur: bool = False,
    smoother: str = 'zsmooth',
    ref: vs.VideoNode = None,
    mStart: bool = False,
    mEnd: bool = False,
    mScenes: bool = False,
    scThresh: float = 0.1,
    scd_thscd1: float = 400.0,
    scd_thscd2: float = 130.0,
    iterations: int = 1,
    fasthbd: bool = False,
    debugmask: bool = False,
tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    SpotLess – temporal denoising via motion-compensated median.

    Args:
        clip:       Input clip. Must be constant format and frame rate.
        radT:       Temporal radius (1–10).
        thsad:      SAD threshold at radius 1.
        thsad2:     SAD threshold at radius > 1 (defaults to thsad).
        pel:        Sub-pixel accuracy (1/2/4). Auto if None.
        chroma:     Use chroma in block matching.
        ablksize:   Block size for mv.Analyse. Auto if None.
        aoverlap:   Overlap. Default ablksize//2.
        asearch:    Search type. Default 5.
        asearchparam: Search radius for mv.Analyse. Default 2.
        ssharp:     mv.Super sharpness. Default 1.
        pglobal:    Global motion estimation.
        rec:        Enable recalculation pass.
        rblksize:   Block size for recalculation.
        roverlap:   Overlap for recalculation.
        rsearch:    Search type for recalculation.
        truemotion: mv truemotion flag.
        rfilter:    mv.Super rfilter. Default 2.
        blur:       Slight blur before vector analysis.
        smoother:   'tmedian' | 'ttsmooth' | 'zsmooth'.
        ref:        Optional reference clip for mv.Super.
        mStart:     Mirror-pad beginning of clip.
        mEnd:       Mirror-pad end of clip.
        mScenes:    Replace neighbours beyond a scene change with the current frame, so the first and last
                    frames of a scene are not filled from compensated frames of the other scene.
        scThresh:   Scene change threshold for misc.SCDetect (0.0–1.0); 0 = use the
                    _SceneChangePrev/_SceneChangeNext properties already on the clip.
        scd_thscd1, scd_thscd2: SCDetect thresholds when tools['scd'] is 'mv'.
        iterations: Repeat the denoising chain N times.
        fasthbd:    Run the motion search on an 8-bit copy (faster for high bit depth, compensation stays at full depth).
        debugmask:  Return [input | denoised | diff] vertical stack.
    """
    MV = get_mv(tools)
    if radT < 1 or radT > 10:
        raise ValueError("radT must be 1–10")
    if pel is None:
        pel = 1 if clip.width > 960 else 2
    if pel not in [1, 2, 4]:
        raise ValueError("pel must be 1, 2 or 4")

    isGRAY   = clip.format.color_family == vs.GRAY
    chroma   = False if isGRAY else chroma
    fpsnum, fpsden = clip.fps_num, clip.fps_den

    ablksize = ablksize or (32 if clip.width > 2400 else 16 if clip.width > 960 else 8)
    aoverlap = ablksize // 2 if aoverlap is None else aoverlap
    asearch  = 5 if asearch is None else asearch  # 0 (OneTime) is a valid search type
    ssharp   = 1 if ssharp is None else ssharp
    rfilter  = 2 if rfilter is None else rfilter

    if rec:
        rblksize = rblksize or ablksize
        rsearch  = asearch if rsearch is None else rsearch
        roverlap = rblksize // 2 if roverlap is None else roverlap
        kw2 = dict(blksize=rblksize, overlap=roverlap,
                   search=rsearch, truemotion=truemotion, chroma=chroma)
    # mvutensils pads every super for the refine grid too
    recalculate = [kw2] if rec else None

    thsad2 = thsad2 or thsad
    if radT >= 3:
        thsad2 = (thsad + thsad2) // 2

    compensate_args = {}
    if clip.format.sample_type == vs.FLOAT and is_limited_range(clip):
        # limited range float luma has 255 levels where integer has 219, so the same picture has higher SADs
        thsad, thsad2, thscd1 = (round(value * 255 / 219) for value in (thsad, thsad2, 400))
        compensate_args['thscd1'] = thscd1

    S, A, R, C = MV.Super, MV.Analyse, MV.Recalculate, MV.Compensate
    fasthbd = fasthbd and clip.format.sample_type == vs.INTEGER and clip.format.bits_per_sample > 8

    dist = None
    if mScenes and clip.num_frames > 1:
        if scThresh < 0 or scThresh > 1:
            raise ValueError("scThresh must be 0.0–1.0")
        scenes = SCDetect(clip, threshold=scThresh, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools) if scThresh > 0 else clip
        first = radT if mStart else 0
        last = first + clip.num_frames - 1
        dist = _scene_distances(_mirror_ends(scenes, radT, mStart, mEnd), radT, first, last)

    source = clip
    clip = _mirror_ends(clip, radT, mStart, mEnd)
    if ref is not None:
        ref = _mirror_ends(ref, radT, mStart, mEnd)

    denoised = clip
    for _ in range(iterations):
        supclip    = ref or (core.std.Convolution(denoised, [1,2,1,2,4,2,1,2,1])
                             if blur else denoised)
        if fasthbd:
            supclip = core.resize.Point(supclip, format=supclip.format.replace(bits_per_sample=8).id)

        sup        = S(supclip, hpad=ablksize, vpad=ablksize,
                     pel=pel, sharp=ssharp, rfilter=rfilter, blksize=ablksize, overlap=aoverlap, recalculate=recalculate)

        if blur or ref is not None or fasthbd:
            sup_render = S(denoised, hpad=ablksize, vpad=ablksize,
                          pel=pel, sharp=ssharp, rfilter=rfilter, levels=1, blksize=ablksize, overlap=aoverlap, recalculate=recalculate)
        else:
            sup_render = sup  # Safe: same source

        bv, fv = [], []

        kw = dict(search=asearch, blksize=ablksize, overlap=aoverlap,
                chroma=chroma, truemotion=truemotion, global_=pglobal)  # mvtools' own pglobal is a penalty
        if asearchparam is not None:
          kw['searchparam'] = asearchparam

        for d in range(1, radT + 1):
          bv.append(A(sup, isb=True,  delta=d, **kw))
          fv.append(A(sup, isb=False, delta=d, **kw))

        if rec:
          bv = [R(sup, b, **kw2) for b in bv]
          fv = [R(sup, f, **kw2) for f in fv]

        bc = []
        fc = []

        for d in range(radT):
          thresh = thsad if d == 0 else thsad2
          bc.append(C(denoised, sup_render, bv[d], thsad=thresh, **compensate_args))
          fc.append(C(denoised, sup_render, fv[d], thsad=thresh, **compensate_args))

        if dist is not None:
            # isb=True vectors compensate the following frames, isb=False the preceding ones
            bc = [_scene_limited(bc[d], denoised, d + 1, dist) for d in range(radT)]
            fc = [_scene_limited(fc[d], denoised, -(d + 1), dist) for d in range(radT)]

        # in temporal order, TTempSmooth weights by the distance to the middle frame
        ic = core.std.Interleave(bc[::-1] + [denoised] + fc)

        # tools['tmedian'] / tools['ttempsmooth'] pick the implementation, smoother only the order without them
        if   smoother == 'tmedian':  out = tool_function(tools, 'tmedian', 'TemporalMedian', ('tmedian', 'zsmooth'))(ic, radius=radT)
        elif smoother == 'ttsmooth':
            smooth_args = dict(maxr=min(7, radT))
            if zsmooth_namespace(tools, 'ttempsmooth', ('ttmpsm', 'zsmooth'), lambda name: hasattr(core, name)):
                # zsmooth's own scene detection (scthresh, 12 by default) needs MiscFilters; -1 reads the properties set here
                ic = SCDetect(ic, threshold=0.12, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)
                smooth_args['scthresh'] = -1
            out = tool_function(tools, 'ttempsmooth', 'TTempSmooth', ('ttmpsm', 'zsmooth'))(ic, **smooth_args)
        elif smoother == 'zsmooth':  out = tool_function(tools, 'tmedian', 'TemporalMedian', ('zsmooth', 'tmedian'))(ic, radius=radT)
        else: raise ValueError(f"Unknown smoother '{smoother}'")

        denoised = core.std.SelectEvery(out, 2 * radT + 1, radT)

    if mStart: denoised = core.std.Trim(denoised, radT, denoised.num_frames - 1)
    if mEnd:   denoised = core.std.Trim(denoised, 0,    denoised.num_frames - 1 - radT)

    if debugmask:
        diff = _expr_fn(tools=tools)([source, denoised], ['x y - abs'])
        return core.std.StackVertical([source, denoised, diff])

    return core.std.AssumeFPS(denoised, fpsnum=fpsnum, fpsden=fpsden)


# ---------------------------------------------------------------------------
# Masks and restoration without the spotless plugin
# ---------------------------------------------------------------------------

def _restore_removed(source: vs.VideoNode, source_shp: vs.VideoNode, source_shp_spt: vs.VideoNode, source_lvl_shp: vs.VideoNode,
                     source_lvl_shp_spt: vs.VideoNode, luma_brt: float, luma_expand: int, light_brt: float, dark2_brt: float,
                     dark2_brt_limit: float, rgr: bool, rgr1: int, rgr2: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Bring back what SpotLess() removed from source_shp although it is no spot; the masks come from the source_lvl pair."""
    # ── Masks (all GRAY throughout) ───────────────────────────────────────

    # Luma mask: where source is brighter than filtered (bright spots)
    # luma_brt / luma_expand are exposed as parameters so fast bright objects
    # (e.g. a white tennis ball) can be tuned without touching the source.
    luma_mask = _luma_delta_mask(source_lvl_shp, source_lvl_shp_spt,
                                 '>', brightness=luma_brt, spot_size=3, tools=tools)
    luma_mask = _expand_mask(luma_mask, luma_expand, blur=4, tools=tools)

    # Chroma mask: large colour difference
    chroma_mask = _chroma_delta_mask(source_lvl_shp, source_lvl_shp_spt,
                                     delta=3, spot_size=3, tools=tools)

    # Suppression mask: where source is darker than filtered
    suppression_mask = _luma_delta_mask(source_lvl_shp, source_lvl_shp_spt,
                                        '<', brightness=0.9, spot_size=2, tools=tools)

    # Remove chroma mask areas that are darker than filtered (likely dirt)
    suppressed_chroma_mask = _suppress_with(chroma_mask, suppression_mask, tools=tools)

    # Edge mask: Scharr detector – sharp edges are likely dirt, not objects
    edges     = _scharr(source_lvl_shp, tools=tools)
    edges     = _z_padding(edges, 60, 14, 14, 10)
    edge_mask = _binarize(edges, _scale8(52, edges), tools=tools)

    # Chroma override: larger delta / spot size, not suppressed
    chroma_override = _chroma_delta_mask(source_lvl_shp, source_lvl_shp_spt,
                                         delta=5, spot_size=6, tools=tools)
    chroma_override = _expand_mask(chroma_override, 3, blur=2, tools=tools)

    # Dark / light masks: restore dark blobs near light blobs (e.g. shadows)
    dark  = _luma_delta_mask(source_lvl_shp, source_lvl_shp_spt,
                             '<', brightness=0.97,
                             limit_brightness=0.66, spot_size=5, tools=tools)
    light = _luma_delta_mask(source_lvl_shp, source_lvl_shp_spt,
                             '>', brightness=light_brt, spot_size=5, tools=tools)
    light = _z_padding(light, 60, 14, 14, 10)

    dark_near_light = _must_be_near(dark, light, 28, tools=tools)
    dark_near_light = _expand_mask(dark_near_light, 3, blur=4, tools=tools)

    # Secondary dark mask: stricter thresholds, no proximity requirement
    dark2 = _luma_delta_mask(source_lvl_shp, source_lvl_shp_spt,
                             '<',
                             brightness           = dark2_brt,
                             limit_brightness     = dark2_brt_limit,
                             limit_abs_brightness = 0.12,
                             spot_size            = 5, tools=tools)
    dark2 = _expand_mask(dark2, 2, blur=2, tools=tools)

    dark_edge_mask = _binarize(edges, _scale8(54, edges), tools=tools)
    dark_final     = _dark_delta_mask(dark_near_light,
                                      secondary = dark2,
                                      edge_mask = dark_edge_mask, tools=tools)

    # ── DeltaRestore ──────────────────────────────────────────────────────
    delta_restored = _delta_restore(
        filtered        = source_shp_spt,
        source          = source_shp,
        luma            = luma_mask,
        chroma          = suppressed_chroma_mask,
        chroma_override = chroma_override,
        edges           = edge_mask,
        dark            = dark_final,
    tools=tools)

    # ── Optional grain restoration ────────────────────────────────────────
    if rgr:
        delta_restored = _restore_grain(delta_restored, source, rgr1, rgr2, tools=tools)

    return delta_restored


# ---------------------------------------------------------------------------
# SpotDelta
# ---------------------------------------------------------------------------

def SpotDelta(
    clip: vs.VideoNode,

    # SpotLess
    radT: int = 1,
    thsad: int = 10000,
    pel: Optional[int] = None,
    chroma: bool = True,
    ablksize: Optional[int] = None,
    aoverlap: Optional[int] = None,
    asearch: Optional[int] = None,
    asearchparam: Optional[int] = None,
    truemotion: bool = False,
    blur: bool = False,
    smoother: str = 'zsmooth',

    # SpotLess – advanced motion analysis
    thsad2: Optional[int] = None,      # SAD threshold at radius > 1 (None = same as thsad)
    ssharp: Optional[int] = None,      # mv.Super sharpness (None = auto → 1)
    pglobal: bool = True,              # global motion estimation
    rec: bool = False,                 # recalculation pass for refined vectors
    rblksize: Optional[int] = None,    # block size for recalculation (None = ablksize)
    roverlap: Optional[int] = None,    # overlap for recalculation (None = rblksize//2)
    rsearch: Optional[int] = None,     # search type for recalculation (None = asearch)
    rfilter: Optional[int] = None,     # mv.Super rfilter (None = auto → 2)
    ref: Optional[vs.VideoNode] = None,# reference clip for mv.Super
    mStart: bool = False,              # mirror-pad clip start to reduce border artefacts
    mEnd: bool = False,                # mirror-pad clip end
    mScenes: bool = False,             # no neighbours from beyond a scene change
    scThresh: float = 0.1,             # scene change threshold, 0 = existing frame properties
    scd_thscd1: float = 400.0,         # SCDetect with tools["scd"] = "mv": changed-block SAD
    scd_thscd2: float = 130.0,         # SCDetect with tools["scd"] = "mv": share of changed blocks
    iterations: int = 1,              # repeat denoising chain N times
    fasthbd: bool = False,             # motion search on an 8-bit copy

    # Sharpening
    sharpen_it: bool = True,
    usharp_strength: int = 80,
    usharp_radius: int = 5,
    usharp_th: int = 1,

    # DeltaRestore tuning
    dark2_brt: float = 0.85,
    dark2_brt_limit: float = 0.85,

    # S-Log / washed-out footage
    slog: bool = False,

    # Grain restoration
    rgr: bool = False,
    rgr1: int = 10,
    rgr2: int = 20,

    # DeltaRestore bright-object tuning (e.g. fast white ball)
    luma_brt: float = 1.1,        # brightness ratio for main luma restore mask
    luma_expand: int = 3,         # dilation amount for luma mask
    light_brt: float = 1.04,      # brightness ratio for light half of dark/light pair

    # Output mode
    output: str = 'restored',
tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    SpotDelta – Spotless + DeltaRestore for VapourSynth
    ====================================================
    Removes dirt/dust spots from digitised film via SpotLess (temporal
    motion-compensated median), then uses DeltaRestore to bring back any
    legitimate detail (moving objects, fast hands, balloons…) that SpotLess
    may have incorrectly removed.

    Parameters
    ----------
    clip            Input clip (YUV).
    radT            Temporal radius for SpotLess. Default 1.
    thsad           SAD threshold (default 10000 ≈ nearly off).
    pel             Sub-pixel precision (1/2/4). Auto if None.
    chroma          Use chroma in block matching.
    ablksize        MV block size. Auto-scaled to resolution if None.
    aoverlap        MV overlap. Default ablksize//2.
    asearch         MV search type. Default 5.
    asearchparam    MV search radius. Default aoverlap//2.
    truemotion      MV truemotion flag. Default False.
    blur            Blur before vector analysis. Default False.
    smoother        'tmedian' | 'ttsmooth' | 'zsmooth'. Default 'zsmooth'.
    thsad2          SAD threshold at temporal radius > 1. Default = thsad.
    ssharp          mv.Super sharpness (1–3). Default 1.
    pglobal         Use global motion estimation. Default True.
    rec             Enable recalculation pass for refined vectors. Default False.
    rblksize        Block size for recalculation. Default = ablksize.
    roverlap        Overlap for recalculation. Default = rblksize//2.
    rsearch         Search type for recalculation. Default = asearch.
    rfilter         mv.Super rfilter strength. Default 2.
    ref             Optional external reference clip for mv.Super.
    mStart          Mirror-pad clip start to reduce border artefacts. Default False.
    mEnd            Mirror-pad clip end. Default False.
    mScenes         Replace neighbours beyond a scene change with the current frame. Default False.
    scThresh        Scene change threshold (misc.SCDetect), 0 = use existing _SceneChangePrev/Next. Default 0.1.
    scd_thscd1      SCDetect thscd1 when tools['scd'] is 'mv'. Default 400.
    scd_thscd2      SCDetect thscd2 when tools['scd'] is 'mv'. Default 130.
    iterations      Repeat the SpotLess denoising chain N times. Default 1.
    fasthbd         Run the motion search on an 8-bit copy; faster for high bit depth. Default False.
    sharpen_it      Sharpen input before SpotLess (recommended). Default True.
                    When False, the original clip is passed to SpotLess and
                    DeltaRestore unmodified – no sharpening is applied anywhere.
    usharp_strength Unsharp strength (0–200). Default 80.
    usharp_radius   Unsharp radius in pixels (1–20). Default 5.
    usharp_th       Unsharp threshold (0–255, 8-bit scale). Default 1.
    dark2_brt       Secondary dark-mask brightness ratio (0.5–1.0). Default 0.85.
    dark2_brt_limit Secondary dark-mask brightness limit (0.3–dark2_brt). Default 0.85 (= dark2_brt, no limit step); above dark2_brt the secondary dark mask stays empty.
    slog            Auto-level for mask generation (S-Log / washed-out).
    rgr             Restore film grain after cleaning. Default False.
    rgr1            Grain restoration: differences up to this are fully restored (1–50, 8-bit scale). Default 10.
    rgr2            Grain restoration: differences from this on are not restored (1–50, 8-bit scale). Default 20.
    luma_brt        Brightness ratio for the main luma restore mask (1.01–1.5).
                    Default 1.1. Lower (e.g. 1.02) to restore bright fast-moving
                    objects like a white tennis ball that SpotLess removes.
    luma_expand     Dilation amount for the luma mask (0–20). Default 3.
                    Increase (e.g. 5) to cover a larger bright object.
    light_brt       Brightness ratio for the light half of the dark/light pair
                    (1.01–1.5). Default 1.04. Lower alongside luma_brt.
    output          What to return:
                      'restored'       – the cleaned clip (default)
                      'stacked'        – StackHorizontal([source, SpotLess, SpotDelta])
                      'interleaved'    – Interleave([source, SpotLess, SpotDelta])
                      'versus_stacked' – StackHorizontal([SpotLess, SpotDelta,
                                         Diff(chroma 3x)])
                      'full_stacked'   – StackHorizontal([source, SpotLess,
                                         SpotDelta, Diff(chroma 3x)])

    Example
    -------
    >>> SpotDelta(src, thsad=10000, rgr=True, rgr1=5, rgr2=10).set_output()
    >>> SpotDelta(src, output='stacked').set_output()
    """

    source = clip
    if source.format.sample_type == vs.FLOAT and not hasattr(core, 'spotless'):
        raise vs.Error('SpotDelta: float input needs the spotless plugin')

    # ── S-Log: auto-level luma for mask generation only ──────────────────
    if slog and source.format.sample_type == vs.FLOAT and is_limited_range(source):
        source_lvl = source  # limited range float already has black at 0.0 and white at 1.0
    elif slog:
        isFLOAT    = source.format.sample_type == vs.FLOAT
        peak       = 1.0 if isFLOAT else (1 << source.format.bits_per_sample) - 1
        level      = float if isFLOAT else int
        source_lvl = core.std.Levels(source,
                                     min_in  = level(peak * 0.063),
                                     max_in  = level(peak * 0.922),
                                     min_out = 0,
                                     max_out = peak,
                                     planes  = [0])
    else:
        source_lvl = source

    # ── Sharpen (luma only, via MakeDiff + Expr) ──────────────────────────
    # When sharpen_it=False the original clips pass through unchanged.
    # source_shp      → fed into SpotLess and used as the DeltaRestore source
    # source_lvl_shp  → used only for mask generation (levelled version)
    if sharpen_it:
        source_shp     = _unsharp_mask(source,     usharp_strength, usharp_radius, usharp_th, tools=tools)
        source_lvl_shp = _unsharp_mask(source_lvl, usharp_strength, usharp_radius, usharp_th, tools=tools)
    else:
        source_shp     = source
        source_lvl_shp = source_lvl

    # ── SpotLess ──────────────────────────────────────────────────────────
    _blksz    = ablksize or (32 if clip.width > 1920 else 16 if clip.width > 960 else 8)
    _olap     = _blksz // 2 if aoverlap is None else aoverlap  # 0 is a valid overlap
    _schparam = _olap // 2 if asearchparam is None else asearchparam

    sl_kw: Dict[str, Any] = dict(
        radT=radT, thsad=thsad, thsad2=thsad2, pel=pel, chroma=chroma,
        ablksize=_blksz, aoverlap=_olap, asearch=asearch, asearchparam=_schparam,
        ssharp=ssharp, pglobal=pglobal,
        rec=rec, rblksize=rblksize, roverlap=roverlap, rsearch=rsearch,
        truemotion=truemotion, rfilter=rfilter,
        blur=blur, smoother=smoother,
        ref=ref, mStart=mStart, mEnd=mEnd, mScenes=mScenes, scThresh=scThresh, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2,
        iterations=iterations, fasthbd=fasthbd,
        tools=tools,
    )

    source_shp_spt = SpotLess(source_shp, **sl_kw)

    if slog:
        source_lvl_shp_spt = SpotLess(source_lvl_shp, **sl_kw)
    else:
        source_lvl_shp_spt = source_shp_spt

    if hasattr(core, 'spotless'):
        # the plugin does the same in one filter
        pair = dict(mask_filtered=source_lvl_shp_spt, mask_source=source_lvl_shp) if slog else {}
        delta_restored = core.spotless.Restore(source_shp_spt, source_shp, grain=source, luma_brt=luma_brt, luma_expand=luma_expand, light_brt=light_brt,
                                               dark2_brt=dark2_brt, dark2_brt_limit=dark2_brt_limit, rgr=rgr, rgr1=rgr1, rgr2=rgr2, **pair)
    else:
        delta_restored = _restore_removed(source, source_shp, source_shp_spt, source_lvl_shp, source_lvl_shp_spt, luma_brt, luma_expand, light_brt,
                                          dark2_brt, dark2_brt_limit, rgr, rgr1, rgr2, tools)

    # ── Output ────────────────────────────────────────────────────────────
    if output == 'restored':
        return delta_restored

    # Label clips for comparison modes
    src_labeled      = core.text.Text(source,         'Source',    alignment=8)
    spotless_labeled = core.text.Text(source_shp_spt, 'SpotLess',  alignment=8)
    spotdel_labeled  = core.text.Text(delta_restored, 'SpotDelta', alignment=8)

    if output == 'stacked':
        return core.std.StackHorizontal([src_labeled, spotless_labeled, spotdel_labeled])
    elif output == 'interleaved':
        return core.std.Interleave([src_labeled, spotless_labeled, spotdel_labeled])
    elif output in ('versus_stacked', 'full_stacked'):
        # Exaggerated-chroma diff: luma = plain diff, chroma = 3x amplified
        exc_diff     = _exaggerated_chroma_diff(source_shp_spt, delta_restored, tools=tools)
        diff_labeled = core.text.Text(exc_diff, 'Diff (chroma 3x)', alignment=8)
        if output == 'versus_stacked':
            return core.std.StackHorizontal([spotless_labeled, spotdel_labeled,
                                             diff_labeled])
        else:  # full_stacked
            return core.std.StackHorizontal([src_labeled, spotless_labeled,
                                             spotdel_labeled, diff_labeled])
    else:
        raise ValueError(f"SpotDelta: unknown output mode '{output}'. "
                         f"Use 'restored', 'stacked', 'interleaved', "
                         f"'versus_stacked', or 'full_stacked'.")
