from __future__ import annotations
from typing import Mapping, Optional, Sequence, Tuple
from vapoursynth import core
import vapoursynth as vs

from misc import get_mv
from helpers import expr_backend, get_expr, neutral_chroma, pick_tool, tool_function

# Removes single-frame spots: median of the frame and its two motion-compensated neighbours.
# VS port of SpotRemover by Didée http://forum.doom9.net/showthread.php?p=1402690#post1402690
# lumaOnly: the chroma is neutral during the filtering and comes from the input afterwards.
def SpotRemover(clip: vs.VideoNode, lumaOnly: bool = False, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
  if clip.format is None or clip.format.color_family not in (vs.YUV, vs.GRAY):
    raise vs.Error('SpotRemover: YUV or GRAY input with constant format required')
  lumaOnly = lumaOnly and clip.format.color_family == vs.YUV
  MV = get_mv(tools)
  o = neutral_chroma(clip) if lumaOnly else clip
  osup = MV.Super(o, pel=2, sharp=2, blksize=8, overlap=4)
  bv1  = MV.Analyse(osup, isb=True, delta=1, blksize=8, overlap=4, search=4)
  fv1  = MV.Analyse(osup, isb=False, delta=1, blksize=8, overlap=4, search=4)
  bc1  = MV.Compensate(o, osup, bv1)
  fc1  = MV.Compensate(o, osup, fv1)
  o = core.std.Interleave([fc1, o, bc1])
  o = tool_function(tools, 'rg', 'Clense')(o)
  o = o.std.SelectEvery(cycle=3, offsets=1)
  return core.std.ShufflePlanes([o, clip], [0, 1, 2], vs.YUV) if lumaOnly else o


# SpotRemover on all planes. In my experience this filter works very good as a prefilter for SMDegrain().
# Filtering only luma seems to help to avoid ghost artefacts.
def DeSpot(o: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
  return SpotRemover(o, tools=tools)

import vapoursynth as vs
core = vs.core

# Requires
# zsmooth: https://github.com/adworacz/zsmooth
# RemoveDirt: https://github.com/pinterf/RemoveDirt
def RemoveSpots(clip: vs.VideoNode, grey: bool = False, limit: int = 16, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Temporal spot/dirt removal filter using zsmooth and RemoveDirt.
    
    Detects and removes transient spots, dirt, and impulse noise by comparing
    forward/backward temporal neighbours and applying motion-aware restoration.
    This is effective for film restoration and cleaning up analogue captures.
    
    Args:
        clip: Input clip. Should be 8-bit or higher.
        grey: If True, process luma only (planes=[0]). If False, process all planes.
        limit: Repair mode strength for zsmooth.Repair. Higher values = more aggressive
               replacement of detected spots. Default 16 is a balanced starting point.
               Lower values preserve more original detail but may miss spots.
    
    Returns:
        vs.VideoNode: Cleaned clip with spots and transient dirt removed.
    
    Dependencies:
        - zsmooth (Clense, ForwardClense, BackwardClense, Repair)
        - RemoveDirt (SCSelect, RestoreMotionBlocks) as 'removedirt' or 'rdvs'
        tools['rg'] and tools['removedirt'] pick the implementations.
    
    Notes:
        - Uses a 3-frame temporal window (prev, current, next) for detection.
        - SCSelect chooses the best candidate between forward/backward clensed
          frames and the temporal median (clensed).
        - RestoreMotionBlocks does the final motion-compensated restoration,
          using the original clip as a neighbour reference and repair-filtered
          versions as alternatives.
    """
    grey = grey or clip.format.color_family == vs.GRAY
    planes = [0] if grey else [0, 1, 2]

    # Temporal median of 3 frames: reduces spots that appear on single frames
    clensed = tool_function(tools, 'rg', 'Clense')(clip, planes=planes)

    # Forward clense: temporal filter looking ahead
    sbegin  = tool_function(tools, 'rg', 'ForwardClense')(clip, planes=planes)

    # Backward clense: temporal filter looking behind
    send    = tool_function(tools, 'rg', 'BackwardClense')(clip, planes=planes)

    # Scene change detection: pick the best of the three temporal candidates
    # SCSelect avoids blending across scene boundaries
    removedirt = core.removedirt if pick_tool(tools, 'removedirt', ('removedirt', 'rdvs')) == 'removedirt' else core.rdvs
    scenechange = removedirt.SCSelect(clip, sbegin, send, clensed)
    RESTORE     = removedirt.RestoreMotionBlocks

    # Repair mode: how aggressively to replace pixels. 0 = no repair for that plane
    rep_mode = [limit if p in planes else 0 for p in range(clip.format.num_planes)]
    
    # Alternative restoration path using scene-change-selected frame
    alt     = tool_function(tools, 'rg', 'Repair')(scenechange, clip, mode=rep_mode)

    # Another restoration path using the temporal median
    restore = tool_function(tools, 'rg', 'Repair')(clensed, clip, mode=rep_mode)

    # Final motion-aware restoration:
    # - clensed: temporal median as base
    # - restore: repaired temporal median
    # - neighbour=clip: original frame for motion reference
    # - alternative=alt: scenechange-repaired frame as fallback
    corrected = RESTORE(
        clensed, restore,
        neighbour=clip,
        alternative=alt,
        gmthreshold=70,   # Global motion threshold (higher = more tolerant of motion)
        dist=1,           # Spatial distance for block matching
        dmode=2,          # Degrain mode / restoration mode
        noise=10,         # Noise threshold for detection
        noisy=12,         # Noise threshold for restoration
        grey=grey,
    )
    return corrected


# Requires
# zsmooth: https://github.com/adworacz/zsmooth
# RemoveDirt: https://github.com/pinterf/RemoveDirt
# mvtools: https://github.com/Mr-Z-2697/vapoursynth-mvtools
def RemoveSpotsMCX(clip: vs.VideoNode, limit: int = 6, grey: bool = False, runs: int = 3, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Motion-compensated temporal spot removal using mvtools + RemoveSpots.

    Creates motion-compensated forward and backward references, interleaves them
    with the source, then applies RemoveSpots `runs` times for aggressive cleaning.
    This version is much stronger than plain RemoveSpots and handles motion better,
    but is significantly slower and may soften fine detail.

    Args:
        clip: Input clip.
        limit: Repair mode strength for RemoveSpots. Default 6 is lower than the
               standalone RemoveSpots default (16) because the multi-pass and
               motion compensation already provide significant cleaning.
        grey: If True, process luma only. Saves speed on YUV sources.
        runs: Number of RemoveSpots passes. Default 3.

    Returns:
        vs.VideoNode: Heavily cleaned clip with motion-compensated spot removal.

    Dependencies:
        - mvtools (Super, Analyse, Flow)
        - zsmooth (via RemoveSpots)
        - RemoveDirt (via RemoveSpots)

    Notes:
        - pel=2: Half-pixel precision motion vectors. Good balance of quality/speed.
        - blksize=8: Small block size for fine motion detail.
        - truemotion=True: Uses smoother, more realistic motion estimation.
        - The clip is interleaved as [backward, source, forward] so RemoveSpots
          sees motion-compensated neighbours instead of raw temporal neighbours.
        - RemoveSpots is applied `runs` times because the interleaved pattern means
          each frame is processed in context with its motion-compensated neighbours.
        - SelectEvery(cycle=3, offsets=[1]) extracts only the original source
          frames after processing, discarding the motion-compensated helpers.

    Performance:
        - Much slower than RemoveSpots due to mvtools motion estimation and
          multi-pass filtering. Best used for difficult sources where plain
          RemoveSpots leaves visible spots.
    """
    # Create superclip for motion estimation at half-pixel precision
    MV = get_mv(tools)
    sup  = MV.Super(clip, pel=2, blksize=8, overlap=4)

    # Analyse backward motion (next frame -> current)
    bvec = MV.Analyse(sup, isb=False, blksize=8, overlap=4, delta=1, truemotion=True)

    # Analyse forward motion (prev frame -> current)
    fvec = MV.Analyse(sup, isb=True,  blksize=8, overlap=4, delta=1, truemotion=True)

    # Motion-compensate: create frames warped to match current frame's motion
    backw = MV.Flow(clip, sup, bvec)  # Next frame compensated to current
    forw  = MV.Flow(clip, sup, fvec)  # Previous frame compensated to current

    # Interleave as [backward, source, forward] so RemoveSpots processes
    # a motion-compensated sequence
    clp = core.std.Interleave([backw, clip, forw])

    # Multi-pass spot removal on the motion-compensated interleaved clip
    for _ in range(runs):
        clp = RemoveSpots(clp, grey=grey, limit=limit, tools=tools)

    # Extract only the source frames (offset 1 in each 3-frame cycle)
    clp = core.std.SelectEvery(clp, cycle=3, offsets=[1])
    return clp

# Median of the motion-compensated frames n-tr..n+tr without n, in the format of luma; a block the compensation rejects shows frame n.
def _dshp_temporal_reference(luma: vs.VideoNode, tr: int, thsad: int, tools: Optional[Mapping[str, str]]) -> vs.VideoNode:
    MV = get_mv(tools)
    work = luma if luma.format.sample_type == vs.INTEGER and luma.format.bits_per_sample <= 16 else core.resize.Point(luma, format=vs.GRAY16)
    geometry = dict(blksize=16, overlap=8)
    search = MV.Super(work, pel=2, sharp=2, chroma=False, **geometry)
    render = MV.Super(work, pel=2, sharp=2, levels=1, chroma=False, **geometry)
    neighbours = []
    for d in range(1, tr + 1):
        for isb in (True, False):
            vectors = MV.Analyse(search, isb=isb, delta=d, search=4, dct=5, chroma=False, **geometry)
            neighbours.append(MV.Compensate(work, render, vectors, thsad=thsad))
    n = len(neighbours)
    # two neighbours: the median is their mean (std.Expr has no sort)
    expr = ' '.join('xyzabcdefghijklmnopqrstuvw'[:n]) + ('' if n == 2 else f' sort{n}')
    if n > 1:
        if tr > 1:
            expr += f' drop{tr - 1}'
        expr += ' + 2 /'
        if tr > 1:
            expr += f' swap{tr - 1} drop{tr - 1}'
    ref = get_expr(tools)(neighbours, expr)
    return ref if ref.format.id == luma.format.id else core.resize.Point(ref, format=luma.format.id)


# DeScratch on an amplified horizontal high-pass of the luma: finds faint vertical scratches below the grain; the repair is scaled back and added at full depth.
def DescratchHighPass(clip: vs.VideoNode, gain: float = 6.0, hradius: int = 8, passes: Sequence[Tuple[int, int, int]] = ((4, 3, 3), (4, 7, 3)),
                      limit: float = 4.0, blurlen: int = 100, minlen: int = 300, maxlen: Optional[int] = None, maxgap: Optional[int] = None,
                      maxangle: Optional[float] = None, asym: Optional[int] = None, keep: Optional[int] = None, border: Optional[int] = None,
                      minwidth: Optional[int] = None, mark: bool = False, tr: int = 0, tfactor: float = 2.0, thsad: int = 2000,
                      tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    # passes: (mindif, maxwidth, modey) per DeScratch call on the amplified copy, modey 1 dark, 2 light, 3 both; limit: largest correction in 8-bit levels; mark: luma shows the amplified copy with the detections drawn in, format unchanged
    # tr > 0: temporal check against the median of the motion-compensated neighbours n-tr..n+tr: a correction applies fully where the pixel differs from it in the same direction by at least 1/tfactor of the correction, less below, so structure present in those frames stays
    fmt = clip.format
    if fmt.color_family not in (vs.YUV, vs.GRAY):
        raise vs.Error('DescratchHighPass: YUV or GRAY input required')
    if gain <= 0 or hradius < 1 or not passes:
        raise vs.Error('DescratchHighPass: gain > 0, hradius >= 1 and at least one pass required')
    if not hasattr(core, 'descratch'):
        raise vs.Error('DescratchHighPass: needs the DeScratch plugin')
    if not 0 <= tr <= 12 or tfactor <= 0:
        raise vs.Error('DescratchHighPass: tr must be 0..12 and tfactor > 0')
    if tr > 1 and expr_backend(tools) not in ('akarin', 'cranexpr'):
        raise vs.Error('DescratchHighPass: tr > 1 needs akarin or cranexpr as tools["expr"] (sort)')
    expr = get_expr(tools)
    boxblur = tool_function(tools, 'boxblur', 'BoxBlur')
    # one 8-bit level in the units of the clip
    level = 1.0 / 255 if fmt.sample_type == vs.FLOAT else float(1 << (fmt.bits_per_sample - 8))
    luma = core.std.ShufflePlanes(clip, 0, vs.GRAY) if fmt.color_family == vs.YUV else clip
    low = boxblur(luma, hradius=hradius, hpasses=2, vradius=0)
    amp = expr([luma, low], f'x y - {gain} * {level} / 128 +', format=vs.GRAY8)
    fixed = core.std.ShufflePlanes([amp, amp, amp], [0, 0, 0], vs.YUV)
    optional = {'maxlen': maxlen, 'maxgap': maxgap, 'maxangle': maxangle, 'asym': asym, 'keep': keep, 'border': border, 'minwidth': minwidth}
    args = {k: v for k, v in optional.items() if v is not None}
    for mindif, maxwidth, modey in passes:
        fixed = core.descratch.DeScratch(fixed, mindif=mindif, maxwidth=maxwidth, modey=modey, modeu=0, modev=0, blurlen=blurlen,
                                         minlen=minlen, mark=int(mark), **args)
    fixed = core.std.ShufflePlanes(fixed, 0, vs.GRAY)
    if mark:
        out = core.resize.Point(fixed, format=luma.format.id, range_in=0, range=0)
    else:
        lim = limit * level
        corr = f'y z - {level} * {gain} / {-lim} max {lim} min'
        if tr > 0:
            # weight = tfactor * (distance to reference a in the correction's direction) / |correction|, 0..1; a == x means all neighbours were rejected (cut), so weight 1
            ref = _dshp_temporal_reference(luma, tr, thsad, tools)
            weight = f'a x = 1 a x - {tfactor} * {corr} 0 > 1 -1 ? * {corr} abs 0.000001 max / 0 max 1 min ?'
            out = expr([luma, fixed, amp, ref], f'{weight} {corr} * x +')
        else:
            out = expr([luma, fixed, amp], f'{corr} x +')
    if fmt.color_family == vs.GRAY:
        return out
    return core.std.ShufflePlanes([out, clip], [0, 1, 2], vs.YUV)


def _tear_repair_frames(clip: vs.VideoNode, th: float, hradius: int, vblur: int, thsad: int, mark: bool,
                        tools: Optional[Mapping[str, str]]) -> vs.VideoNode:
    fmt = clip.format
    MV = get_mv(tools)
    expr = get_expr(tools)
    boxblur = tool_function(tools, 'boxblur', 'BoxBlur')
    isfloat = fmt.sample_type == vs.FLOAT
    level = 1.0 / 255 if isfloat else float(1 << (fmt.bits_per_sample - 8))
    peak = 1.0 if isfloat else (1 << fmt.bits_per_sample) - 1
    chroma = fmt.color_family == vs.YUV
    geometry = dict(blksize=16, overlap=8)
    # vectors from a vertically blurred copy, so the search follows the scene and not the thin torn bands
    search = MV.Super(boxblur(clip, hradius=0, vradius=vblur, vpasses=2) if vblur > 0 else clip, pel=2, sharp=2, chroma=chroma, **geometry)
    render = MV.Super(clip, pel=2, sharp=2, levels=1, chroma=chroma, **geometry)
    neighbours = []
    for delta in (1, 2):
        for isb in (True, False):
            vectors = MV.Analyse(search, isb=isb, delta=delta, chroma=chroma, truemotion=True, **geometry)
            neighbours.append(MV.Compensate(clip, render, vectors, thsad=thsad))
    med = expr([clip] + neighbours, 'x y z a b sort5 drop2 swap2 drop2')
    luma = [core.std.ShufflePlanes(v, 0, vs.GRAY) if chroma else v for v in (clip, med)]
    run = boxblur(expr(luma, 'x y - abs'), hradius=hradius, hpasses=2, vradius=0)
    mask = expr(run, f'x {th * level} >= {peak} 0 ?')
    mask = core.std.Maximum(mask, coordinates=[0, 1, 0, 0, 0, 0, 1, 0])
    mask = core.std.Maximum(mask, coordinates=[0, 0, 0, 1, 1, 0, 0, 0])
    mask = boxblur(mask, hradius=4, vradius=1)
    if mark:
        if not chroma:
            return mask
        neutral = 0.0 if isfloat else float(1 << (fmt.bits_per_sample - 1))
        return core.std.ShufflePlanes([mask, core.std.BlankClip(clip, color=[0, neutral, neutral])], [0, 1, 2], vs.YUV)
    return core.std.MaskedMerge(clip, med, mask, planes=list(range(fmt.num_planes)), first_plane=True)


# Repairs tape tears: bands a few lines tall that are shifted sideways or dropped out in a single field/frame are replaced completely by the
# motion-compensated median of the frame and two neighbours on each side. th: mean deviation from that median along the row (hradius) in 8-bit
# levels from which a band counts as torn; vblur: vertical blur of the motion search copy; tff None processes frames, True/False separated fields
# with same-parity neighbours; mark returns the repair mask in the luma (chroma neutral) instead of the result.
def TearRepair(clip: vs.VideoNode, th: float = 12.0, hradius: int = 24, vblur: int = 2, thsad: int = 10000, tff: Optional[bool] = None,
               mark: bool = False, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    fmt = clip.format
    if fmt.color_family not in (vs.YUV, vs.GRAY):
        raise vs.Error('TearRepair: YUV or GRAY input required')
    if th <= 0 or hradius < 1 or vblur < 0:
        raise vs.Error('TearRepair: th > 0, hradius >= 1 and vblur >= 0 required')
    if expr_backend(tools) not in ('akarin', 'cranexpr'):
        raise vs.Error('TearRepair: needs akarin or cranexpr as tools["expr"] (sort)')
    if tff is None:
        return _tear_repair_frames(clip, th, hradius, vblur, thsad, mark, tools)
    fields = core.std.SeparateFields(clip, tff=tff)
    fixed = core.std.Interleave([_tear_repair_frames(fields[parity::2], th, hradius, vblur, thsad, mark, tools) for parity in (0, 1)])
    fixed = core.std.DoubleWeave(fixed, tff=tff)[::2]
    return core.std.SetFrameProps(fixed, _FieldBased=vs.FIELD_TOP if tff else vs.FIELD_BOTTOM)
