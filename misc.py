from __future__ import annotations
from vapoursynth import core
import vapoursynth as vs

import math
import warnings
from typing import Optional, Union, Sequence, List, Mapping, Any, Callable, Dict

from helpers import get_expr, pick_tool, pick_zsmooth, tool_namespace

def Overlay(
    base: vs.VideoNode,
    overlay: vs.VideoNode,
    x: int = 0,
    y: int = 0,
    mask: Optional[vs.VideoNode] = None,
    opacity: float = 1.0,
    mode: str = 'normal',
    planes: Optional[Union[int, Sequence[int]]] = None,
    mask_first_plane: bool = True,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    '''
    Puts clip overlay on top of clip base using different blend modes, and with optional x,y positioning, masking and opacity.

    Parameters:
        base: This clip will be the base, determining the size and all other video properties of the result.

        overlay: This is the image that will be placed on top of the base clip.

        x, y: Define the placement of the overlay image on the base clip, in pixels. Can be positive or negative.

        mask: Optional transparency mask. Must be the same size as overlay. Where mask is darker, overlay will be more transparent.

        opacity: Set overlay transparency. The value is from 0.0 to 1.0, where 0.0 is transparent and 1.0 is fully opaque.
            This value is multiplied by mask luminance to form the final opacity.

        mode: Defines how your overlay should be blended with your base image. Available blend modes are:
            addition, average, burn, darken, difference, divide, dodge, exclusion, extremity, freeze, glow, grainextract, grainmerge, hardlight, hardmix, heat,
            lighten, linearlight, multiply, negation, normal, overlay, phoenix, pinlight, reflect, screen, softlight, subtract, vividlight

        planes: Specifies which planes will be processed. Any unprocessed planes will be simply copied.

        mask_first_plane: If true, only the mask's first plane will be used for transparency.

        tools: tools['expr'] picks the Expr implementation.
    '''
    if not (isinstance(base, vs.VideoNode) and isinstance(overlay, vs.VideoNode)):
        raise vs.Error('Overlay: this is not a clip')

    if mask is not None:
        if not isinstance(mask, vs.VideoNode):
            raise vs.Error('Overlay: mask is not a clip')

        if mask.width != overlay.width or mask.height != overlay.height or mask.format.bits_per_sample != overlay.format.bits_per_sample :
            raise vs.Error('Overlay: mask must have the same dimensions and bit depth as overlay')

    if x >= base.width or y >= base.height or x + overlay.width <= 0 or y + overlay.height <= 0:
        warnings.warn(f'Overlay: the {overlay.width}x{overlay.height} overlay at {x},{y} lies outside the {base.width}x{base.height} base clip, returning base unchanged')
        return base

    if base.format.sample_type == vs.INTEGER:
        bits = base.format.bits_per_sample 
        neutral = 1 << (bits - 1)
        peak = (1 << bits) - 1
        factor = 1 << bits
    else:
        neutral = 0.5
        peak = factor = 1.0

    plane_range = range(base.format.num_planes)

    if planes is None:
        planes = list(plane_range)
    elif isinstance(planes, int):
        planes = [planes]

    if base.format.subsampling_w > 0 or base.format.subsampling_h > 0:
        base_orig = base
        base = base.resize.Point(format=base.format.replace(subsampling_w=0, subsampling_h=0))
    else:
        base_orig = None

    if overlay.format.id != base.format.id:
        overlay = overlay.resize.Point(format=base.format)

    if mask is None:
        mask = overlay.std.BlankClip(format=overlay.format.replace(color_family=vs.GRAY, subsampling_w=0, subsampling_h=0), color=peak)
    elif mask.format.id != overlay.format.id:
        if mask_first_plane and mask.format.color_family != vs.GRAY:
            mask = mask.std.ShufflePlanes(planes=0, colorfamily=vs.GRAY)
        mask_format = overlay.format if mask.format.color_family != vs.GRAY else mask.format.replace(
            sample_type=overlay.format.sample_type, bits_per_sample=overlay.format.bits_per_sample)
        if mask.format.id != mask_format.id:
            # A mask is full range whatever it is tagged with, the tag would win over range_in.
            mask = mask.std.RemoveFrameProps(props=['_Range', '_ColorRange']).resize.Point(
                format=mask_format, range_in_s='full', range_s='full')

    opacity = min(max(opacity, 0.0), 1.0)
    mode = mode.lower()

    # Calculate padding sizes
    l, r = x, base.width - overlay.width - x
    t, b = y, base.height - overlay.height - y

    # Split into crop and padding values
    cl, pl = min(l, 0) * -1, max(l, 0)
    cr, pr = min(r, 0) * -1, max(r, 0)
    ct, pt = min(t, 0) * -1, max(t, 0)
    cb, pb = min(b, 0) * -1, max(b, 0)

    # Crop and padding
    overlay = overlay.std.Crop(left=cl, right=cr, top=ct, bottom=cb)
    overlay = overlay.std.AddBorders(left=pl, right=pr, top=pt, bottom=pb)
    mask = mask.std.Crop(left=cl, right=cr, top=ct, bottom=cb)
    mask = mask.std.AddBorders(left=pl, right=pr, top=pt, bottom=pb, color=[0] * mask.format.num_planes)
    EXPR = get_expr(tools)
    if opacity < 1:
        mask = EXPR(mask, expr=f'x {opacity} *')

    if mode in ('addition', 'subtract'):
        last = _overlay_add_sub(base, overlay, mask, mode == 'addition', planes, mask_first_plane, plane_range, EXPR)
        return last.resize.Point(format=base_orig.format) if base_orig is not None else last

    if mode == 'normal':
        pass
    elif mode == 'addition':
        expr = f'x y +'
    elif mode == "linearadd":
        expr = f'x 2 pow y 2 pow + sqrt' # same as Gimp's 2.10 subtract blending mode    
    elif mode == 'average':
        expr = f'x y + 2 /'
    elif mode == 'burn':
        expr = f'x 0 <= x {peak} {peak} y - {factor} * x / - ?'
    elif mode == 'darken':
        expr = f'x y min'
    elif mode == 'difference':
        expr = f'x y - abs'
    elif mode == 'divide':
        expr = f'y 0 <= {peak} {peak} x * y / ?'
    elif mode == 'dodge':
        expr = f'x {peak} >= x y {factor} * {peak} x - / ?'
    elif mode == 'exclusion':
        expr = f'x y + 2 x * y * {peak} / -'
    elif mode == 'extremity':
        expr = f'{peak} x - y - abs'
    elif mode == 'freeze':
        expr = f'y 0 <= 0 {peak} {peak} x - dup * y / {peak} min - ?'
    elif mode == 'glow':
        expr = f'x {peak} >= x y y * {peak} x - / ?'
    elif mode == 'grainextract':
        expr = f'x y - {neutral} +'
    elif mode == 'grainmerge':
        expr = f'x y + {neutral} -'
    elif mode == 'hardlight':
        expr = f'y {neutral} < 2 y x * {peak} / * {peak} 2 {peak} y - {peak} x - * {peak} / * - ?'
    elif mode == 'hardmix':
        expr = f'x {peak} y - < 0 {peak} ?'
    elif mode == 'heat':
        expr = f'x 0 <= 0 {peak} {peak} y - dup * x / {peak} min - ?'
    elif mode == 'lighten':
        expr = f'x y max'
    elif mode == 'linearlight':
        expr = f'y {neutral} < y 2 x * + {peak} - y 2 x {neutral} - * + ?'
    elif mode == 'multiply':
        expr = f'x y * {peak} /'
    elif mode == 'negation':
        expr = f'{peak} {peak} x - y - abs -'
    elif mode == 'overlay':
        expr = f'x {neutral} < 2 x y * {peak} / * {peak} 2 {peak} x - {peak} y - * {peak} / * - ?'
    elif mode == 'phoenix':
        expr = f'x y min x y max - {peak} +'
    elif mode == 'pinlight':
        expr = f'y {neutral} < x 2 y * min x 2 y {neutral} - * max ?'
    elif mode == 'reflect':
        expr = f'y {peak} >= y x x * {peak} y - / ?'
    elif mode == 'screen':
        expr = f'{peak} {peak} x - {peak} y - * {peak} / -'
    elif mode == 'softlight':
        expr = f'x {neutral} > y {peak} y - x {neutral} - * {neutral} / 0.5 y {neutral} - abs {peak} / - * + y y {neutral} x - {neutral} / * 0.5 y {neutral} - abs {peak} / - * - ?'
    elif mode == 'subtract':
        expr = f'x y -'
    elif mode == "linearsubtract":
        expr = f'x 2 pow y 2 pow - sqrt' # same as Gimp's 2.10 subtract blending mode
    elif mode == 'vividlight':
        expr = f'x {neutral} < x 0 <= 2 x * {peak} {peak} y - {factor} * 2 x * / - ? 2 x {neutral} - * {peak} >= 2 x {neutral} - * y {factor} * {peak} 2 x {neutral} - * - / ? ?'
    else:
        raise vs.Error('Overlay: invalid mode specified')

    if mode != 'normal':
        chroma_expr = expr
        if base.format.color_family == vs.YUV and base.format.sample_type == vs.FLOAT and mode not in ('average', 'darken', 'lighten'):
            # The formulas are for 0-1, float chroma is centred on 0.
            chroma_expr = ' '.join(f'{token} 0.5 +' if token in ('x', 'y') else token for token in expr.split()) + ' 0.5 -'
        overlay = EXPR([overlay, base], expr=[(chroma_expr if i else expr) if i in planes else '' for i in plane_range])

    # Return padded clip
    last = core.std.MaskedMerge(base, overlay, mask, planes=planes, first_plane=mask_first_plane)
    if base_orig is not None:
        last = last.resize.Point(format=base_orig.format)
    return last

def _overlay_add_sub(base, overlay, mask, add, planes, mask_first_plane, plane_range, EXPR):
    '''AviSynth Overlay add/subtract: base +- eff*overlay, YUV chroma around neutral, chroma pulled to neutral where luma clips.'''
    fmt = base.format
    if fmt.sample_type == vs.INTEGER:
        peak = (1 << fmt.bits_per_sample) - 1
        rng = peak + 1
        neutral = 1 << (fmt.bits_per_sample - 1)
        over32 = 32 << (fmt.bits_per_sample - 8)
    else:
        peak = rng = 1.0
        neutral = 0.0  # VS float chroma is centred on 0
        over32 = 32 / 255
    family = fmt.color_family
    as3 = lambda c: core.std.ShufflePlanes(c, [0, 0, 0], family) if family != vs.GRAY else c
    m = as3(mask) if (mask_first_plane or mask.format.num_planes == 1) else mask
    op = '+' if add else '-'
    # x=base y=overlay z=mask a=base luma b=overlay luma
    luma = f'x y z * {peak} / {op}'
    if family == vs.RGB:
        return EXPR([base, overlay, m], expr=[luma if i in planes else '' for i in plane_range])
    luma += f' {peak} min' if add else ' 0 max'
    if family == vs.GRAY:
        return EXPR([base, overlay, m], expr=[luma if i in planes else '' for i in plane_range])
    raw_y = f'a b z * {peak} / {op}'
    chroma = f'x y {neutral} - z * {peak} / {op}'
    if add:
        s = f'{rng} {over32} + {raw_y} - 0 max {over32} /'
        chroma_expr = f'{raw_y} {peak} > {chroma} {s} * {neutral} 1 {s} - * + {chroma} ?'
    else:
        t = f'0 {raw_y} - {over32} min {over32} /'
        chroma_expr = f'{raw_y} 0 < {chroma} 1 {t} - * {neutral} {t} * + {chroma} ?'
    exprs = [luma, chroma_expr, chroma_expr]
    return EXPR([base, overlay, m, as3(base), as3(overlay)], expr=[exprs[i] if i in planes else '' for i in plane_range])

def ShiftLinesHorizontally(clip: vs.VideoNode, shift: int, ymin: int, ymax: int) -> vs.VideoNode:
    # Validate clip format and subsampling
    if clip.format.color_family != vs.YUV or clip.format.subsampling_w != 0 or clip.format.subsampling_h != 0:
        raise ValueError("ShiftLinesHorizontalRange: only YUV444 input is supported.")
    
    # Ensure ymin and ymax are within valid range
    if ymin < 0 or ymin >= clip.height:
        raise ValueError(f"ShiftLinesHorizontalRange: ymin ({ymin}) is out of range.")
    if ymax < ymin or ymax >= clip.height:
        raise ValueError(f"ShiftLinesHorizontalRange: ymax ({ymax}) is out of range.")
    
    # If no shift is needed, return original clip
    if shift == 0:
        return clip

    width = clip.width
    height = clip.height

    # Create shifted version of just the target lines
    mid = clip.std.CropAbs(width=width, height=ymax-ymin+1, left=0, top=ymin)
    neutral = 0.0 if clip.format.sample_type == vs.FLOAT else 1 << (clip.format.bits_per_sample - 1)
    black = core.std.BlankClip(mid, width=abs(shift), height=mid.height, color=[0, neutral, neutral])
    
    if shift > 0:
        shifted_mid = core.std.StackHorizontal([black, mid.std.CropRel(right=shift)])
    else:
        shifted_mid = core.std.StackHorizontal([mid.std.CropRel(left=-shift), black])
    
    shifted_mid = shifted_mid.resize.Point(width=width, height=mid.height)

    # Build the output clip by stacking:
    # 1. Lines above ymin (unchanged)
    # 2. Shifted lines (ymin to ymax)
    # 3. Lines below ymax (unchanged)
    parts = []
    
    if ymin > 0:
        parts.append(clip.std.CropAbs(width=width, height=ymin, left=0, top=0))
    
    parts.append(shifted_mid)
    
    if ymax < height - 1:
        parts.append(clip.std.CropAbs(width=width, height=height-ymax-1, left=0, top=ymax+1))
    
    return core.std.StackVertical(parts)

def _scd_thresh(threshold: float, bits: int) -> int:
    '''SCDetect's 0-1 threshold as scd.Detect's absolute luma difference (0-254 at 8 bit, times 2^(bits-8)).'''
    return max(1, round(threshold * 254 * (1 << max(bits - 8, 0))))

def _scd_mv(clip: vs.VideoNode, thscd1: float, thscd2: float, tools: Optional[Mapping[str, str]]) -> vs.VideoNode:
    '''SCDetect with motion vectors: Super, forward and backward Analyse, SCDetection per direction.

    Forward vectors give _SceneChangePrev, backward vectors _SceneChangeNext. The analysis runs on an integer clip
    (RGB as GRAY8, float as 16 bit); the first frame has no Prev and the last no Next scene change, like misc and std.
    '''
    sc = clip
    if clip.format.color_family == vs.RGB:
        sc = clip.resize.Point(format=vs.GRAY8, matrix_s='709')
    elif clip.format.sample_type == vs.FLOAT:
        sc = clip.resize.Point(format=clip.format.replace(sample_type=vs.INTEGER, bits_per_sample=16))
    mv_tools = dict(tools or {})
    if mv_tools.get('mv') == 'mvsf':
        mv_tools['mv'] = 'mv'  # mvsf serves float clips only, the analysis clip is integer
    mv = get_mv(tools=mv_tools)
    sup = mv.Super(sc, pel=2, blksize=8, overlap=0)
    forward = mv.Analyse(sup, isb=False, blksize=8, overlap=0)
    backward = mv.Analyse(sup, isb=True, blksize=8, overlap=0)
    sc = mv.SCDetection(sc, forward, thscd1=thscd1, thscd2=thscd2)
    sc = mv.SCDetection(sc, backward, thscd1=thscd1, thscd2=thscd2)
    last = clip.num_frames - 1

    def _copy_props(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        fout = f[0].copy()
        fout.props['_SceneChangePrev'] = 0 if n == 0 else int(f[1].props.get('_SceneChangePrev', 0))
        fout.props['_SceneChangeNext'] = 0 if n == last else int(f[1].props.get('_SceneChangeNext', 0))
        return fout

    return clip.std.ModifyFrame(clips=[clip, sc], selector=_copy_props)

def SCDetect(clip: vs.VideoNode, threshold: float = 0.1, plane: int = 0,
             scd_thscd1: float = 400.0, scd_thscd2: float = 130.0,
             tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Scene change detection with _SceneChangePrev/_SceneChangeNext frame properties.
    Uses core.scd.Detect (integer clips) or core.misc.SCDetect if available (plane=0 only), otherwise falls back to
    a std.PlaneStats-based reimplementation. Motion vectors (mv) only when tools['scd'] asks for them.

    Args:
        clip      : Input clip
        threshold : Scene change threshold (default: 0.1, must be 0.0–1.0); not used by mv
        plane     : Plane to analyze; only honoured in fallback path —
                    misc.SCDetect always uses plane 0
        scd_thscd1: mv only: SCDetection thscd1, SAD of a block (normalized to 8x8) above which it counts as changed
        scd_thscd2: mv only: SCDetection thscd2 (0-255), share of changed blocks for a scene change (130 = 51 %)
        tools     : tools['scd'] ('scd', 'misc', 'std' or 'mv') picks the implementation; scd and misc need plane 0,
                    scd an integer clip; mv uses tools['mv'] for the motion vectors

    Returns:
        Clip with _SceneChangePrev and _SceneChangeNext frame properties set.
    """
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error('SCDetect: this is not a clip')
    if not (0.0 <= threshold <= 1.0):
        raise vs.Error('SCDetect: threshold must be between 0.0 and 1.0')
    if clip.num_frames < 2:
        raise vs.Error('SCDetect: clip must have more than one frame')

    usable = {'scd': hasattr(core, 'scd') and plane == 0 and clip.format.sample_type == vs.INTEGER,
              'misc': hasattr(core, 'misc') and plane == 0, 'std': True,
              'mv': has_mvutensils() or hasattr(core, 'mv') or ((tools or {}).get('mv') == 'mvgpu' and has_mvgpu())}
    detector = pick_tool(tools, 'scd', ('scd', 'misc', 'std'), usable.get, candidates=('scd', 'misc', 'std', 'mv'))
    if detector == 'mv':
        return _scd_mv(clip, scd_thscd1, scd_thscd2, tools)
    if detector == 'scd':
      if clip.format.color_family == vs.RGB:
            sc = clip.resize.Point(format=vs.GRAY8, matrix_s='709')
            sc = core.scd.Detect(sc, thresh=_scd_thresh(threshold, 8))

            def _copy_props(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
                fout = f[0].copy()
                fout.props['_SceneChangePrev'] = f[1].props['_SceneChangePrev']
                fout.props['_SceneChangeNext'] = f[1].props['_SceneChangeNext']
                return fout

            return clip.std.ModifyFrame(clips=[clip, sc], selector=_copy_props)

      return core.scd.Detect(clip, thresh=_scd_thresh(threshold, clip.format.bits_per_sample))
    elif detector == 'misc':
      if clip.format.color_family == vs.RGB:
        sc = clip.resize.Point(format=vs.GRAY8, matrix_s='709')
        sc = core.misc.SCDetect(sc, threshold=threshold)

        def _copy_props(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
          fout = f[0].copy()
          fout.props['_SceneChangePrev'] = f[1].props['_SceneChangePrev']
          fout.props['_SceneChangeNext'] = f[1].props['_SceneChangeNext']
          return fout

        return clip.std.ModifyFrame(clips=[clip, sc], selector=_copy_props)

      return core.misc.SCDetect(clip, threshold=threshold)

    # prev_stats[n] = diff(frame_{n-1}, frame_n)  → SceneChangePrev
    # next_stats[n] = diff(frame_n,     frame_{n+1}) → SceneChangeNext
    prev_shifted = clip.std.DuplicateFrames(0).std.Trim(last=clip.num_frames - 1)
    prev_stats = core.std.PlaneStats(prev_shifted, clip, plane=plane)
    next_stats = core.std.PlaneStats(clip, clip.std.Trim(first=1), plane=plane)

    def _set_sc_props(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        fout = f[0].copy()
        fout.props['_SceneChangePrev'] = int(float(f[1].props.get('PlaneStatsDiff', 0.0)) > threshold)
        fout.props['_SceneChangeNext'] = int(float(f[2].props.get('PlaneStatsDiff', 0.0)) > threshold)
        return fout

    return clip.std.ModifyFrame(
        clips=[clip, prev_stats, next_stats],
        selector=_set_sc_props
    )

def _takes_tools(func: Callable[..., Any]) -> bool:
    '''True if func accepts a tools keyword (named or through **kwargs).'''
    import inspect
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == 'tools' or p.kind == p.VAR_KEYWORD for p in parameters)

def scene_aware(
    clip: vs.VideoNode,
    filter_func: Callable[..., vs.VideoNode],
    sc_threshold: float = 0.1,
    min_scene_len: int = 5,
    color_matrix: str = "709",
    scd_thscd1: float = 400.0,
    scd_thscd2: float = 130.0,
    tools: Optional[Mapping[str, str]] = None,
    **filter_kwargs: Any
) -> vs.VideoNode:
    """
    Automatically split a clip by scene changes and apply a filter separately per scene.

    tools is used for the scene detection and passed on to filter_func when that takes a tools argument;
    scd_thscd1/scd_thscd2 are the thresholds of the scene detection with tools['scd'] 'mv'.
    """
    if tools is not None and _takes_tools(filter_func):
        filter_kwargs['tools'] = tools

    if not isinstance(clip, vs.VideoNode):
        raise TypeError("scene_aware: 'clip' must be a VideoNode")
    if clip.num_frames < 2:
        return filter_func(clip, **filter_kwargs)

    # --- SCDetect: clip must be constant format and of integer 8-16 bit type or 32 bit float
    sc_src = clip
    if clip.format.color_family == vs.RGB:
        sc_src = core.resize.Bicubic(clip, format=vs.YUV420P8, matrix_s=color_matrix)  # convert to YUV8 for SCDetect
    elif clip.format.sample_type == vs.FLOAT and clip.format.bits_per_sample != 32:
        sc_src = core.resize.Bicubic(clip, format=vs.YUV420P8)

    sc = SCDetect(sc_src, threshold=sc_threshold, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)
    sc_frames = [i for i in range(clip.num_frames) if sc.get_frame(i).props._SceneChangePrev == 1]

    # --- Remove very short segments
    clean_frames = []
    prev = 0
    for f in sc_frames:
        if f - prev >= min_scene_len:
            clean_frames.append(f)
            prev = f
    sc_frames = clean_frames

    # --- Build scene ranges
    start = 0
    ranges = []
    for f in sc_frames:
        ranges.append((start, f - 1))
        start = f
    ranges.append((start, clip.num_frames - 1))

    # --- Apply filter per scene
    processed_segments = []
    for i, (s, e) in enumerate(ranges):
        sub = clip[s:e+1]
        out = filter_func(sub, **filter_kwargs)
        processed_segments.append(out)

    # --- Join them back
    result = core.std.Splice(processed_segments)
    return result

# define ShowFramesAround here (correct FrameEval usage)
def ShowFramesAround(src_clip: vs.VideoNode, count: int = 3) -> vs.VideoNode:
    """
    Return a clip that shows `count` consecutive frames horizontally,
    centered around each frame of the source. `count` must be odd.
    This implementation builds a stacked TEMPLATE clip and uses FrameEval
    on that template so returned frames match expected dimensions.
    """
    if count < 1 or (count % 2) == 0:
        raise ValueError("ShowFramesAround: count must be an odd integer >= 1")

    radius = count // 2
    last = src_clip.num_frames - 1

    # Build a template whose frames already have the stacked (wider) dimensions:
    # stack `count` copies of the source clip horizontally. The template has the same
    # number of frames as src_clip and the desired output dimensions.
    template = core.std.StackHorizontal([src_clip] * count)

    # callback for FrameEval: given frame index n, gather frames around n from src_clip
    def _select(n: int) -> vs.VideoNode:
        frames = []
        for offset in range(-radius, radius + 1):
            i = n + offset
            # clamp to first/last frame
            if i < 0:
                i = 0
            elif i > last:
                i = last
            # index into the original source clip to get the requested frame
            frames.append(src_clip[i])
        # stack the selected frames horizontally; dimensions match the template
        return core.std.StackHorizontal(frames)

    # Evaluate on the template so FrameEval sees matching dimensions
    return core.std.FrameEval(template, _select)


def AddVerticalLines(clip: vs.VideoNode, interval_ms: int = 10, color: float = 1.0) -> vs.VideoNode:
    """
    Draw vertical lines every `interval_ms` milliseconds.
    """
    width, height = clip.width, clip.height
    fps = clip.fps_num / clip.fps_den
    pixels_per_interval = max(1, int(width * interval_ms / (1000 / fps)))

    # start with a blank gray clip of the same size and depth as clip
    fmt = clip.format
    gray = fmt.replace(color_family=vs.GRAY, subsampling_w=0, subsampling_h=0)
    level = color if fmt.sample_type == vs.FLOAT else round(color * ((1 << fmt.bits_per_sample) - 1))
    lines_clip = core.std.BlankClip(clip=clip, format=gray, color=0)

    for x in range(0, width, pixels_per_interval):
        # create a single-pixel-wide vertical line
        line = core.std.BlankClip(clip=lines_clip, color=level, width=1, height=height)
        # shift it into position
        left = x
        right = width - x - 1
        line = core.std.AddBorders(line, left=left, right=right, top=0, bottom=0)
        # overlay this line on lines_clip
        lines_clip = core.std.Expr([lines_clip, line], 'x y +')

    # overlay the vertical lines on the original clip: luma, GRAY or every RGB plane
    planes = [core.std.Expr([core.std.ShufflePlanes(clip, p, vs.GRAY), lines_clip], 'x y +')
              for p in range(3 if fmt.color_family == vs.RGB else 1)]
    if fmt.color_family == vs.GRAY:
        return planes[0]
    if fmt.color_family == vs.YUV:
        return core.std.ShufflePlanes([planes[0], clip], [0, 1, 2], vs.YUV)
    return core.std.ShufflePlanes(planes, [0, 0, 0], vs.RGB)
    
def DelayAudio(audio_clip: vs.AudioNode, delay_ms: float) -> vs.AudioNode:
    """
    Delay an AudioNode by delay_ms milliseconds.
    Positive delay_ms prepends silence (audio plays later),
    Negative delay_ms trims the start (audio plays earlier).
    """
    if delay_ms == 0:
        return audio_clip

    sr = audio_clip.sample_rate  # sample rate of the audio
    delay_samples = abs(int(sr * (delay_ms / 1000)))

    if delay_ms > 0: # prepend silence
        silence = core.std.BlankAudio(clip=audio_clip, length=delay_samples)
        return core.std.AudioSplice([silence, audio_clip])
    else: # negative delay → trim start
        return core.std.AudioTrim(audio_clip, first=delay_samples)

def AverageFrames(
    clip: vs.VideoNode, weights: Union[float, Sequence[float]], scenechange: Optional[float] = None, planes: Optional[Union[int, Sequence[int]]] = None,
    scd_thscd1: float = 400.0, scd_thscd2: float = 130.0, tools: Optional[Mapping[str, str]] = None
) -> vs.VideoNode:
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error('AverageFrames: this is not a clip')

    if scenechange:
        clip = SCDetect(clip, threshold=scenechange, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)
    return clip.std.AverageFrames(weights=weights, scenechange=bool(scenechange), planes=planes)

# convert i.e. 1080p50 to 1080i25; prefilter: BBC WHP 315 vertical-temporal lowpass (interlace plugin only)
def Interlace(clip: vs.VideoNode, tff: bool=True, prefilter: bool=True,
              tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
  # an odd frame count repeats the last frame, so both implementations give ceil(n/2) frames
  if clip.num_frames % 2:
    clip = clip + clip[-1]
  if pick_tool(tools, 'interlace', ('interlace', 'std')) == 'interlace':
    return core.interlace.Interlace(clip=clip, tff=tff, filter=prefilter)
  if prefilter and not hasattr(core, 'interlace'):
    warnings.warn('Interlace: the prefilter needs the interlace plugin, weaving without it')
  # the input is progressive, a field order tag would win over tff
  clip = core.std.SeparateFields(clip=core.std.SetFieldBased(clip, 0), tff=tff)
  # first field from frame 2n, second field from frame 2n+1
  clip = core.std.SelectEvery(clip=clip, cycle=4, offsets=[0, 3])
  clip = core.std.DoubleWeave(clip=clip, tff=tff)
  return core.std.SelectEvery(clip=clip, cycle=2, offsets=[0])

def median_blur(
    clip: vs.VideoNode,
    radius: Union[int, Sequence[int]] = 2,
    planes: Optional[Union[int, Sequence[int]]] = None,
    tools: Optional[Mapping[str, str]] = None,
    **kwargs: Any
) -> vs.VideoNode:
    """
    Standalone median-blur replacement for the deprecated CTMF filter.
    Falls back to zsmooth.Median if CTMF is not installed.

    Parameters
    ----------
    clip : vs.VideoNode
        Input clip. Any bit-depth and subsampling are accepted.
    radius : int | Sequence[int], optional
        Spatial radius of the median kernel.
        1 = 3×3, 2 = 5×5, 3 = 7×7.
        Defaults to 2 to match CTMF's historical default.
        If a sequence is passed, one value per plane may be given.
    planes : int | Sequence[int] | None, optional
        Planes to process. None (default) processes all planes.
    tools : dict, optional
        tools['median'] ('ctmf' or 'zsmooth') picks the implementation.
    **kwargs
        Extra arguments forwarded to CTMF only (e.g. memsize).
        Silently ignored when the zsmooth fallback is used.

    Returns
    -------
    vs.VideoNode
        Median-blurred clip.

    Raises
    ------
    RuntimeError
        If neither vapoursynth-ctmf nor vapoursynth-zsmooth is available.
    """

    # Normalize planes to a list so we can iterate uniformly later
    if planes is None:
        planes = list(range(clip.format.num_planes))
    elif isinstance(planes, int):
        planes = [planes]
    median = pick_zsmooth(tools, 'median', ('ctmf', 'zsmooth'), lambda name: hasattr(core, name))

    # ------------------------------------------------------------------
    # 1. Prefer vapoursynth-ctmf (the original, now deprecated plugin)
    # ------------------------------------------------------------------
    if median == 'ctmf':
        # CTMF accepts radius as int or list[int] natively
        return core.ctmf.CTMF(clip, radius=radius, planes=planes, **kwargs)

    # ------------------------------------------------------------------
    # 2. Fallback: zsmooth.Median
    #    - Supports radius 0–3 only.
    #    - Does NOT accept the extra kwargs that CTMF understands.
    # ------------------------------------------------------------------
    if median in ('zsmooth', 'neo_smo'):
        # zsmooth.Median signature:
        #   Median(clip clip[, int[] radius, int[] planes])
        return getattr(core, median).Median(clip, radius=radius, planes=planes)

    # ------------------------------------------------------------------
    # 3. Nothing available – bail out with a helpful message
    # ------------------------------------------------------------------
    raise RuntimeError(
        "median_blur: Neither 'ctmf' nor 'zsmooth' is installed. "
        "Please install vapoursynth-ctmf or vapoursynth-zsmooth."
    )

def MinBlur(clp: vs.VideoNode, r: int = 1, planes: Optional[Union[int, Sequence[int]]] = None,
            tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''Nifty Gauss/Median combination – CTMF-free variant; tools['median'] picks ctmf or zsmooth, tools['expr'] reaches sbr.'''
    
    if not isinstance(clp, vs.VideoNode):
        raise vs.Error('MinBlur: this is not a clip')

    plane_range = range(clp.format.num_planes)

    if planes is None:
        planes = list(plane_range)
    elif isinstance(planes, int):
        planes = [planes]

    matrix1 = [1, 2, 1, 2, 4, 2, 1, 2, 1]
    matrix2 = [1, 1, 1, 1, 1, 1, 1, 1, 1]

    # --- Helper: median with a fallback instead of a hard ctmf call ---
    def _median(clip: vs.VideoNode, radius: int, planes: Optional[Union[int, Sequence[int]]]) -> vs.VideoNode:
        median = pick_zsmooth(tools, 'median', ('ctmf', 'zsmooth'), lambda name: hasattr(core, name))
        if median == 'ctmf':
            return core.ctmf.CTMF(clip, radius=radius, planes=planes)
        if median in ('zsmooth', 'neo_smo'):
            return getattr(core, median).Median(clip, radius=radius, planes=planes)
        raise RuntimeError("MinBlur: neither ctmf nor zsmooth available")

    if r <= 0:
        RG11 = sbr(clp, planes=planes, tools=tools)
        RG4 = clp.std.Median(planes=planes)
    elif r == 1:
        RG11 = clp.std.Convolution(matrix=matrix1, planes=planes)
        RG4 = clp.std.Median(planes=planes)
    elif r == 2:
        RG11 = clp.std.Convolution(matrix=matrix1, planes=planes).std.Convolution(matrix=matrix2, planes=planes)
        RG4 = _median(clp, radius=2, planes=planes)
    else:
        RG11 = clp.std.Convolution(matrix=matrix1, planes=planes).std.Convolution(matrix=matrix2, planes=planes).std.Convolution(matrix=matrix2, planes=planes)
        # Note: zsmooth.Median supports radius=3 at most
        if clp.format.bits_per_sample == 16 and pick_zsmooth(tools, 'median', ('ctmf', 'zsmooth'), lambda name: hasattr(core, name)) == 'ctmf':
            # Keep the original LimitFilter logic only when CTMF is available
            from helpers import Depth
            from color import LimitFilter
            s16 = clp
            RG4 = Depth(clp, 12, dither_type='none').ctmf.CTMF(radius=3, planes=planes)
            RG4 = LimitFilter(s16, Depth(RG4, 16), thr=0.0625, elast=2, planes=planes, tools=tools)
        else:
            RG4 = _median(clp, radius=3, planes=planes)

    return core.std.Expr(
        [clp, RG11, RG4],
        expr=['x y - x z - * 0 < x x y - abs x z - abs < y z ? ?' if i in planes else '' for i in plane_range]
    )

    
def sbr(c: vs.VideoNode, r: int = 1, planes: Optional[Union[int, Sequence[int]]] = None,
        tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''make a highpass on a blur's difference (well, kind of that); tools['expr'] picks the Expr implementation'''
    if not isinstance(c, vs.VideoNode):
        raise vs.Error('sbr: this is not a clip')

    neutral = 1 << (c.format.bits_per_sample - 1) if c.format.sample_type == vs.INTEGER else 0.0

    plane_range = range(c.format.num_planes)

    if planes is None:
        planes = list(plane_range)
    elif isinstance(planes, int):
        planes = [planes]

    matrix1 = [1, 2, 1, 2, 4, 2, 1, 2, 1]
    matrix2 = [1, 1, 1, 1, 1, 1, 1, 1, 1]

    RG11 = c.std.Convolution(matrix=matrix1, planes=planes)
    if r >= 2:
        RG11 = RG11.std.Convolution(matrix=matrix2, planes=planes)
    if r >= 3:
        RG11 = RG11.std.Convolution(matrix=matrix2, planes=planes)

    RG11D = core.std.MakeDiff(c, RG11, planes=planes)

    RG11DS = RG11D.std.Convolution(matrix=matrix1, planes=planes)
    if r >= 2:
        RG11DS = RG11DS.std.Convolution(matrix=matrix2, planes=planes)
    if r >= 3:
        RG11DS = RG11DS.std.Convolution(matrix=matrix2, planes=planes)
    EXPR = get_expr(tools)
    RG11DD = EXPR(
        [RG11D, RG11DS],
        expr=[f'x y - x {neutral} - * 0 < {neutral} x y - abs x {neutral} - abs < x y - {neutral} + x ? ?' if i in planes else '' for i in plane_range],
    )
    return core.std.MakeDiff(c, RG11DD, planes=planes)
    
def mt_clamp(
    clip: vs.VideoNode,
    bright_limit: vs.VideoNode,
    dark_limit: vs.VideoNode,
    overshoot: float = 0,
    undershoot: float = 0,
    planes: Optional[Union[int, Sequence[int]]] = None,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    if not (isinstance(clip, vs.VideoNode) and isinstance(bright_limit, vs.VideoNode) and isinstance(dark_limit, vs.VideoNode)):
        raise vs.Error('mt_clamp: this is not a clip')

    if bright_limit.format.id != clip.format.id or dark_limit.format.id != clip.format.id:
        raise vs.Error('mt_clamp: clips must have the same format')

    plane_range = range(clip.format.num_planes)

    if planes is None:
        planes = list(plane_range)
    elif isinstance(planes, int):
        planes = [planes]
    EXPR = get_expr(tools)
    return EXPR([clip, bright_limit, dark_limit], expr=[f'x y {overshoot} + min z {undershoot} - max' if i in planes else '' for i in plane_range])

def mt_expand_multi(src: vs.VideoNode, mode: str = 'rectangle', planes: Optional[Union[int, Sequence[int]]] = None, sw: int = 1, sh: int = 1) -> vs.VideoNode:
    '''
    Calls std.Maximum multiple times in order to grow the mask from the desired width and height.

    Parameters:
        src: Clip to process.

        mode: "rectangle", "ellipse" or "losange". Ellipses are actually combinations of rectangles and losanges and look more like octogons.
            Losanges are truncated (not scaled) when sw and sh are not equal.

        planes: Specifies which planes will be processed. Any unprocessed planes will be simply copied.

        sw: Growing shape width. 0 is allowed.

        sh: Growing shape height. 0 is allowed.
    '''
    if not isinstance(src, vs.VideoNode):
        raise vs.Error('mt_expand_multi: this is not a clip')

    if sw > 0 and sh > 0:
        mode_m = [0, 1, 0, 1, 1, 0, 1, 0] if mode == 'losange' or (mode == 'ellipse' and (sw % 3) != 1) else [1, 1, 1, 1, 1, 1, 1, 1]
    elif sw > 0:
        mode_m = [0, 0, 0, 1, 1, 0, 0, 0]
    elif sh > 0:
        mode_m = [0, 1, 0, 0, 0, 0, 1, 0]
    else:
        mode_m = None

    if mode_m is not None:
        src = mt_expand_multi(src.std.Maximum(planes=planes, coordinates=mode_m), mode=mode, planes=planes, sw=sw - 1, sh=sh - 1)
    return src
    
def mt_inflate_multi(src: vs.VideoNode, planes: Optional[Union[int, Sequence[int]]] = None, radius: int = 1) -> vs.VideoNode:
    if not isinstance(src, vs.VideoNode):
        raise vs.Error('mt_inflate_multi: this is not a clip')

    for _ in range(radius):
        src = src.std.Inflate(planes=planes)
    return src


def mt_inpand_multi(src: vs.VideoNode, mode: str = 'rectangle', planes: Optional[Union[int, Sequence[int]]] = None, sw: int = 1, sh: int = 1) -> vs.VideoNode:
    '''
    Calls std.Minimum multiple times in order to shrink the mask from the desired width and height.

    Parameters:
        src: Clip to process.

        mode: "rectangle", "ellipse" or "losange". Ellipses are actually combinations of rectangles and losanges and look more like octogons.
            Losanges are truncated (not scaled) when sw and sh are not equal.

        planes: Specifies which planes will be processed. Any unprocessed planes will be simply copied.

        sw: Shrinking shape width. 0 is allowed.

        sh: Shrinking shape height. 0 is allowed.
    '''
    if not isinstance(src, vs.VideoNode):
        raise vs.Error('mt_inpand_multi: this is not a clip')

    if sw > 0 and sh > 0:
        mode_m = [0, 1, 0, 1, 1, 0, 1, 0] if mode == 'losange' or (mode == 'ellipse' and (sw % 3) != 1) else [1, 1, 1, 1, 1, 1, 1, 1]
    elif sw > 0:
        mode_m = [0, 0, 0, 1, 1, 0, 0, 0]
    elif sh > 0:
        mode_m = [0, 1, 0, 0, 0, 0, 1, 0]
    else:
        mode_m = None

    if mode_m is not None:
        src = mt_inpand_multi(src.std.Minimum(planes=planes, coordinates=mode_m), mode=mode, planes=planes, sw=sw - 1, sh=sh - 1)
    return src

# =============================================================================
# Motion-vector plugin wrapper (mvtools / mvsf / mvutensils / mvutensilsvk)
# =============================================================================
#
# Every other script in this repository that needs motion estimation/compensation
# calls into this wrapper instead of `core.mv.*` / `core.mvsf.*` directly. That gives
# us one place to optionally route calls to mvutensils (https://github.com/myrsloik/mvutensils,
# namespace `core.mvu`) while keeping every call site written in the familiar
# mvtools/mvsf argument style (isb=, delta=, hpad=, lambda_=, dct=, thsadc=, ...).
#
# Behaviour:
#   - If core.mvu is NOT loaded: calls are forwarded to core.mv / core.mvsf unchanged
#     (core.mvsf is used for float clips when available, exactly like the old code did).
#   - If core.mvu IS loaded (and not explicitly disabled): arguments are translated
#     to mvutensils' conventions per https://github.com/myrsloik/mvutensils#porting-from-mvtools
#     and the call is forwarded to core.mvu.
#
# Known lossy/approximate translations (documented inline at each call site below):
#   - Analyse/Recalculate: `dct` (0-10) only maps cleanly to mvu's boolean `satd`
#     for dct in {0, 5}; other dct modes have no mvutensils equivalent and are
#     approximated as satd=True for dct>=5, satd=False otherwise.
#   - Analyse/Recalculate: mvu removed the `truemotion` preset. Arguments not given
#     explicitly get mvtools' preset values: truemotion=True -> lambda 1000 (per 8x8),
#     lsad 1200, plevel 1, global True, pnew/pzero 50; truemotion=False -> lambda 0,
#     lsad 400, plevel 0, global False, pnew/pzero 0.
#   - lambda_: mvtools takes it absolute (callers scale it by blksize*blksizev/64
#     themselves), mvu takes it per 8x8 block and scales internally, so it is divided
#     back to the 8x8 value.
#   - Degrain family: `limit`/`limitc` are always given on the 8-bit scale (0-255 int,
#     255 == "off") and converted to mvu's float `limit` (per-plane, inf == "off") or to
#     mvtools' native-bit-depth integer, both scaled to the clip's peak value.
#   - Degrain family: mvu takes the centre pixels from `super`, mvtools from `clip`; `centre_from_clip=True` restores mvtools' behaviour (mvutensils 10+, via centersuper).
#   - Mask: mvu splits `Mask(kind=0/1/2)` into three separate functions and drops the
#     `clip`/`ysc` arguments, returning a single grayscale plane instead of a
#     clip-shaped/UV-colored mask. Code relying on the old multi-plane mask shape
#     needs to be checked when switching a given call site over.
#   - thscd2: rescaled from the old 0-256 integer to mvu's 0-100 float percentage.
#
# tools['mv'] = 'mvgpu' (mvutensilsvk, R82+): mvutensils translation on core.mvgpu; results that meet CPU clips in std filters are downloaded.
#
# Usage in other files:
#   from misc import MV
#   sup   = MV.Super(clip, hpad=16, vpad=16, pel=2, blksize=8, overlap=2)
#   bvec  = MV.Analyse(sup, blksize=8, overlap=2, isb=True,  delta=1)
#   fvec  = MV.Analyse(sup, blksize=8, overlap=2, isb=False, delta=1)
#   den   = MV.Degrain1(clip, sup, bvec, fvec, thsad=400)
#
# `blksize`/`overlap` are new, *optional* keyword-only additions to `Super()` (mvtools'
# Super never took them). They are required only when mvutensils is actually in use
# (mvutensils pads the super clip itself and needs to know the block geometry up
# front) and should be passed the same values used in the matching Analyse() call.
#
# `recalculate` is a further optional keyword-only addition to `Super()`: the block
# geometries of the Recalculate() passes that will refine vectors analysed from (or
# consumed with) this super, as the kwarg dicts passed to Recalculate(). mvutensils pads
# the super to a multiple of the Super() grid only, and Recalculate() fails at frame
# time ("The chosen block size has no multiple that will process the entire frame
# without exceeding the super clip padding") when the refine grid needs more padding;
# mvtools silently ignored the uncovered edge. With `recalculate` the wrapper picks a
# Super() grid whose padding covers every pass. Every super a set of vectors is used
# with (search, refine, render) must be built with the same blksize/overlap/recalculate.


def has_mvutensils() -> bool:
    '''Returns True if the mvutensils plugin (core.mvu) is loaded.'''
    return hasattr(core, 'mvu')


def has_mvgpu() -> bool:
    '''Returns True if the mvutensilsvk plugin (core.mvgpu) is loaded.'''
    return hasattr(core, 'mvgpu')


def to_cpu(clip: vs.VideoNode) -> vs.VideoNode:
    '''The clip on the CPU: GPUDownload for a GPU resident clip (VapourSynth R80+), else unchanged.'''
    return core.std.GPUDownload(clip) if getattr(clip, 'gpu_resident', False) else clip


def mvu_namespace(tools: Optional[Mapping[str, str]] = None) -> vs.Plugin:
    '''core.mvgpu for tools['mv'] == 'mvgpu', else core.mvu; for scripts that call mvutensils with its own arguments.'''
    wanted = (tools or {}).get('mv')
    if wanted == 'mvgpu':
        if not has_mvgpu():
            raise vs.Error('tools: mv "mvgpu" is not loaded (mvutensilsvk, needs VapourSynth R82 and a Vulkan device)')
        return core.mvgpu
    if wanted not in (None, 'mvutensils'):
        raise vs.Error(f'tools: mv "{wanted}" cannot serve this call, it needs mvutensils arguments ("mvutensils" or "mvgpu")')
    if not has_mvutensils():
        raise vs.Error('tools: mv "mvutensils" is not loaded')
    return core.mvu


# The block shapes mvutensils accepts (its CheckBlkSize), as (horizontal, vertical).
_MVU_BLOCK_SHAPES = ((4, 4), (8, 4), (8, 8), (16, 2), (16, 8), (16, 16), (32, 16), (32, 32), (64, 32), (64, 64), (128, 64), (128, 128))


def _mvu_block_aligned(size: int, blksize: int, overlap: int) -> int:
    '''The width/height mvutensils pads a frame to so that whole blocks of this grid cover it (its BlockAlignedDimension).'''
    step = blksize - overlap
    aligned = step * ((size - overlap) // step) + overlap
    return aligned + step if aligned < size else size


def _mvu_super_grid(clip: vs.VideoNode, blksize: int, blksizev: int, overlap: int, overlapv: int,
                    recalculate: Optional[Sequence[Mapping[str, Any]]]) -> Dict[str, List[int]]:
    '''
    The blksize/overlap to build an mvutensils super with so that its padding covers the Analyse grid
    (blksize/overlap) and every Recalculate grid in `recalculate` (dicts with blksize/blksizev/overlap/
    overlapv, other keys ignored). Analyse/Recalculate are always given their own grid explicitly, so the
    super's grid only decides the padding; mvutensils raises at frame time when a grid doesn't fit.
    '''
    grids = [(blksize, blksizev, overlap, overlapv)]
    for params in recalculate or ():
        bx = params.get('blksize', 8)
        by = params.get('blksizev') or bx
        ox = params.get('overlap', 0)
        oy = params.get('overlapv')
        oy = ox if oy is None else oy
        grids.append((bx, by, ox, oy))
    need_w = max(_mvu_block_aligned(clip.width, bx, ox) for bx, by, ox, oy in grids)
    need_h = max(_mvu_block_aligned(clip.height, by, oy) for bx, by, ox, oy in grids)
    if _mvu_block_aligned(clip.width, blksize, overlap) == need_w and _mvu_block_aligned(clip.height, blksizev, overlapv) == need_h:
        return dict(blksize=[blksize, blksizev], overlap=[overlap, overlapv])
    # The Analyse grid pads too little for a refine pass: find a valid grid that pads enough for all of them.
    # Prefer one that keeps the level count (blocks no larger than the Analyse grid's), then the least extra padding.
    align_x = 1 << clip.format.subsampling_w
    align_y = 1 << clip.format.subsampling_h
    best = None
    for bx, by in _MVU_BLOCK_SHAPES:
        for ox in range(0, bx // 2 + 1, align_x):
            w = _mvu_block_aligned(clip.width, bx, ox)
            if w < need_w:
                continue
            for oy in range(0, by // 2 + 1, align_y):
                h = _mvu_block_aligned(clip.height, by, oy)
                if h < need_h:
                    continue
                key = (bx > blksize or by > blksizev, (w - need_w) + (h - need_h), abs(bx - blksize) + abs(by - blksizev), ox + oy)
                if best is None or key < best[0]:
                    best = (key, bx, by, ox, oy)
    if best is None:
        raise vs.Error(f'MV.Super: no mvutensils block size pads a {clip.width}x{clip.height} frame for the block sizes {grids}')
    _, bx, by, ox, oy = best
    return dict(blksize=[bx, by], overlap=[ox, oy])


def _mvu_takes_fields(ns: vs.Plugin) -> bool:
    '''mvutensils up to v9 takes fields/tff in Analyse, AnalyseMany, Recalculate, Compensate and Flow; v10 and mvgpu don't:
    on separated fields the search finds the half-line offset between fields of opposite parity itself, and the vectors carry it.'''
    return 'fields:' in ns.Analyse.signature


def _mvu_fields(ns: vs.Plugin, fields: bool, tff: Optional[bool]) -> Dict[str, bool]:
    '''fields/tff for an mvutensils/mvgpu call, or nothing where the loaded version no longer takes them.'''
    return dict(fields=fields, tff=bool(tff)) if _mvu_takes_fields(ns) else {}


def _mvu_pad(clip: vs.VideoNode, hpad: int, vpad: int) -> List[int]:
    '''mvutensils super padding: positive, and (since v10) a multiple of the chroma subsampling.'''
    align_x = 1 << clip.format.subsampling_w
    align_y = 1 << clip.format.subsampling_h
    return [-(-max(1, hpad) // align_x) * align_x, -(-max(1, vpad) // align_y) * align_y]


def _mvu_super_geometry(super: vs.VideoNode, prefix: str = 'MVUtensils') -> Dict[str, Any]:
    '''blksize/overlap/pad/pel of an mvutensils (prefix MVUtensils) or mvgpu (MVUtensilsVk) super, for a second Super that has to match it.'''
    sp = super.get_frame(0).props
    return dict(
        blksize=[sp[prefix + 'SuperBlkSizeX'], sp[prefix + 'SuperBlkSizeY']],
        overlap=[sp[prefix + 'SuperOverlapX'], sp[prefix + 'SuperOverlapY']],
        pad=[sp[prefix + 'SuperHPad'], sp[prefix + 'SuperVPad']],
        pel=sp[prefix + 'SuperPel'],
    )


def _mvu_scale_thscd2(thscd2: float) -> float:
    '''mvtools/mvsf thscd2 is a 0-256 int; mvutensils thscd2 is a 0-100 float percentage.'''
    return max(0.0, min(100.0, thscd2 * 100.0 / 256.0))


def _mvu_search_mode(search: int) -> int:
    '''mvtools search modes 0-7 -> mvutensils 0-5 (old modes 0/1 dropped, rest shifted by -2).'''
    if search in (0, 1):
        # No 1:1 equivalent (old logarithmic/one-time-search modes were dropped).
        # Fall back to mvutensils' closest remaining option (0 = logarithmic/diamond).
        return 0
    return max(0, min(5, search - 2))


def _mvu_rfilter(rfilter: int) -> int:
    '''mvtools rfilter 0-4 -> mvutensils rfilter 0-2 (old modes 1 and 3 dropped).'''
    return {0: 0, 1: 0, 2: 1, 3: 1, 4: 2}.get(rfilter, 1)


def _mvu_lambda(lambda_: Optional[int], truemotion: bool, blksize: int, blksizev: int) -> int:
    '''mvtools lambda (absolute, or the truemotion preset if None) -> mvutensils mvlambda (per 8x8 block).'''
    if lambda_ is None:
        return 1000 if truemotion else 0
    return int(lambda_ * 64 / (blksize * blksizev) + 0.5)


def _mvu_pnew(pnew: Optional[int], truemotion: bool) -> int:
    '''mvtools pnew (or the truemotion preset if None) -> mvutensils pnew.'''
    return pnew if pnew is not None else (50 if truemotion else 0)


def _mvu_dct_to_satd(dct: int) -> bool:
    '''mvtools dct (0-10) -> mvutensils boolean satd. Only dct in {0, 5} map cleanly.'''
    return dct >= 5


def _mvu_plane_to_planes(plane: int, clip: vs.VideoNode) -> List[int]:
    '''mvtools DegrainN `plane` (0=Y,1=U,2=V,3=UV,4=YUV) -> mvutensils `planes` list.'''
    if plane == 4:
        return list(range(clip.format.num_planes))
    if plane == 3:
        return [1, 2]
    if plane in (0, 1, 2):
        return [plane]
    raise vs.Error(f'MV: unsupported plane value {plane!r}')


def _mvu_limit_to_float(limit: Optional[float], clip: vs.VideoNode) -> float:
    '''mvtools DegrainN `limit`/`limitc` (0-255 int, 255 = off) -> mvutensils float limit (inf = off).'''
    if limit is None or limit >= 255:
        return float('inf')
    if clip.format.sample_type == vs.FLOAT:
        return limit / 255.0
    peak = (1 << clip.format.bits_per_sample) - 1
    return limit * peak / 255.0


def _legacy_limit(limit: float, clip: vs.VideoNode) -> float:
    '''DegrainN `limit`/`limitc` (0-255 int, 255 = off) -> mvtools' native-bit-depth integer limit.'''
    if clip.format.sample_type == vs.FLOAT:
        return limit
    peak = (1 << clip.format.bits_per_sample) - 1
    return int(limit * peak / 255 + 0.5)

class MotionVectors:
    '''
    mvtools/mvsf-style wrapper that optionally routes to mvutensils (core.mvu).

    See the module-level comment above `has_mvutensils()` for the full rationale and
    list of approximate/lossy argument translations. Instantiate once per preference
    (the default `MV` singleton below auto-detects mvutensils) and call the familiar
    mvtools method names/argument names on it; the correct backend is picked
    automatically per call based on clip format and availability.
    '''

    def __init__(self, prefer_mvutensils: Optional[bool] = None, legacy_ns: Optional[str] = None,
                 tools: Optional[Mapping[str, str]] = None, gpu: bool = False) -> None:
        '''
        prefer_mvutensils:
            None  -> use mvutensils automatically whenever core.mvu is available (default).
            True  -> require mvutensils; raises if core.mvu isn't loaded.
            False -> always use legacy core.mv / core.mvsf, even if core.mvu is available.
        legacy_ns:
            'mvsf' -> core.mvsf for float clips; integer clips warn and use core.mv.
            None   -> core.mvsf for float clips when loaded, core.mv otherwise.
        tools: passed on to the helpers the wrapper uses itself (Expr).
        gpu: True -> mvutensilsvk (core.mvgpu) with the mvutensils translation; raises if it isn't loaded.

        NOTE: availability is checked live on every call
        '''
        self._prefer_mvutensils = prefer_mvutensils
        self._legacy = legacy_ns
        self._tools = tools
        self._gpu = gpu

    @property
    def use_mvu(self) -> bool:
        '''True for mvutensils and mvgpu, which share the argument translation.'''
        if self._gpu:
            if not has_mvgpu():
                raise vs.Error('MotionVectors: mvgpu (mvutensilsvk) was requested but is not loaded')
            return True
        if self._prefer_mvutensils is True:
            if not has_mvutensils():
                raise vs.Error('MotionVectors: mvutensils (core.mvu) was requested but is not loaded')
            return True
        if self._prefer_mvutensils is False:
            return False
        return has_mvutensils()

    @property
    def _ns(self) -> vs.Plugin:
        '''The mvutensils-style namespace: core.mvgpu or core.mvu.'''
        return core.mvgpu if self._gpu else core.mvu

    def _out(self, clip: vs.VideoNode) -> vs.VideoNode:
        '''A result the scripts process further: on the CPU for mvgpu, unchanged otherwise.'''
        return to_cpu(clip) if self._gpu else clip

    def _no_depan(self, name: str) -> None:
        if self._gpu:
            raise vs.Error(f'MV.{name}: mvgpu (mvutensilsvk) has no Depan functions, use tools mv "mvutensils"')

    def max_degrain_radius(self, clip: vs.VideoNode) -> Optional[int]:
        '''Largest temporal radius Degrain() accepts for this clip; None = no limit (mvutensils), 25 for mvgpu.'''
        if self.use_mvu:
            return 25 if self._gpu else None
        ns = self._legacy_ns(clip)
        radius = 0
        while hasattr(ns, f'Degrain{radius + 1}'):
            radius += 1
        return radius
    # -- internal helpers ----------------------------------------------------

    def _legacy_ns(self, clip: vs.VideoNode) -> vs.Plugin:
        '''Picks core.mvsf for float clips (if available) or core.mv, exactly like the old code did.'''
        if self._legacy == 'mvsf':
            if clip.format.sample_type == vs.FLOAT:
                return core.mvsf
            warnings.warn('tools: mv "mvsf" cannot serve integer clips, using mv')
            return core.mv
        if clip.format.sample_type == vs.FLOAT and hasattr(core, 'mvsf'):
            return core.mvsf
        return core.mv

    def _legacy_analyse_func(self, ns: vs.Plugin) -> Callable[..., Any]:
        # Some mvsf builds expose "Analyze", others "Analyse"; mv always uses "Analyse".
        return getattr(ns, 'Analyse', None) or getattr(ns, 'Analyze')

    # -- Super -----------------------------------------------------------

    def Super(
        self,
        clip: vs.VideoNode,
        hpad: int = 8,
        vpad: int = 8,
        pel: int = 2,
        levels: int = 0,
        chroma: bool = True,
        sharp: int = 2,
        rfilter: int = 2,
        pelclip: Optional[vs.VideoNode] = None,
        *,
        blksize: Optional[int] = None,
        blksizev: Optional[int] = None,
        overlap: Optional[int] = None,
        overlapv: Optional[int] = None,
        recalculate: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> vs.VideoNode:
        '''
        blksize/overlap are only required when mvutensils is in use (it pads the super
        clip itself and needs the block geometry up front); pass the same values you
        use in the matching Analyse() call. They are ignored by the legacy backend.
        recalculate: the block geometries of the Recalculate() passes the vectors will go
        through, as the kwarg dicts given to Recalculate() (blksize/blksizev/overlap/overlapv
        are read, the rest ignored). mvutensils pads the super for the Analyse grid only, so
        a refine grid that needs more padding fails at frame time unless it is listed here.
        Build every super the vectors are used with (search, refine, render) with the same
        blksize/overlap/recalculate, their padding must match. Ignored by the legacy backend.
        '''
        if self.use_mvu:
            if blksize is None or overlap is None:
                raise vs.Error(
                    'MV.Super: mvutensils requires blksize and overlap to be passed '
                    '(use the same values as the matching Analyse() call)'
                )
            if self._gpu and pelclip is not None and pel == 4:
                raise vs.Error('MV.Super: mvgpu (mvutensilsvk) takes no pelclip at pel=4, use pel=2 with a pelclip or pel=4 without one')
            grid = _mvu_super_grid(clip, blksize, blksizev or blksize, overlap, (overlapv if overlapv is not None else overlap), recalculate)
            return self._ns.Super(
                clip,
                **grid,
                pad=_mvu_pad(clip, hpad, vpad),
                pel=pel,
                sharp=sharp,
                rfilter=_mvu_rfilter(rfilter),
                onelevel=(levels == 1),
                pelclip=pelclip,
            )
        ns = self._legacy_ns(clip)
        return ns.Super(clip, hpad=hpad, vpad=vpad, pel=pel, levels=levels, chroma=chroma, sharp=sharp, rfilter=rfilter, pelclip=pelclip)

    # -- Analyse / Analyze -------------------------------------------------

    def _mvu_analyse_kwargs(
        self, blksize: int, blksizev: Optional[int], levels: int, search: int, searchparam: int, pelsearch: int, lambda_: Optional[int], chroma: bool,
        truemotion: bool, lsad: Optional[int], plevel: Optional[int], global_: Optional[bool], pnew: Optional[int], pzero: Optional[int], pglobal: int, overlap: int, overlapv: Optional[int],
        badsad: int, badrange: int, meander: bool, trymany: bool, fields: bool, tff: Optional[bool], dct: int,
    ) -> dict:
        '''Shared mvutensils Analyse/AnalyseMany kwarg translation (everything except delta/isb/radius).'''
        kwargs = dict(
            blksize=[blksize, blksizev or blksize],
            overlap=[overlap, (overlapv if overlapv is not None else overlap)],
            levels=levels,
            search=_mvu_search_mode(search),
            searchparam=searchparam,
            mvlambda=_mvu_lambda(lambda_, truemotion, blksize, blksizev or blksize),
            chroma=chroma,
            lsad=(lsad if lsad is not None else (1200 if truemotion else 400)),
            plevel=(plevel if plevel is not None else (1 if truemotion else 0)),
            globalmv=(global_ if global_ is not None else bool(truemotion)),
            pnew=_mvu_pnew(pnew, truemotion),
            pglobal=pglobal,
            badsad=badsad,
            badrange=badrange,
            meander=meander,
            trymany=(2 if trymany else 0),
            satd=_mvu_dct_to_satd(dct),
            **_mvu_fields(self._ns, fields, tff),
        )
        kwargs['pzero'] = pzero if pzero is not None else kwargs['pnew']
        if pelsearch:
            kwargs['pelsearch'] = pelsearch
        return kwargs

    def _analyse(
        self,
        super: vs.VideoNode,
        blksize: int = 8,
        blksizev: Optional[int] = None,
        levels: int = 0,
        search: int = 4,
        searchparam: int = 2,
        pelsearch: int = 0,
        isb: bool = False,
        lambda_: Optional[int] = None,
        chroma: bool = True,
        delta: int = 1,
        truemotion: bool = True,
        lsad: Optional[int] = None,
        plevel: Optional[int] = None,
        global_: Optional[bool] = None,
        pnew: Optional[int] = None,
        pzero: Optional[int] = None,
        pglobal: int = 0,
        overlap: int = 0,
        overlapv: Optional[int] = None,
        divide: int = 0,
        badsad: int = 10000,
        badrange: int = 24,
        meander: bool = True,
        trymany: bool = False,
        fields: bool = False,
        tff: Optional[bool] = None,
        search_coarse: int = 3,
        dct: int = 0,
    ) -> vs.VideoNode:
        if self.use_mvu:
            kwargs = self._mvu_analyse_kwargs(
                blksize, blksizev, levels, search, searchparam, pelsearch, lambda_, chroma,
                truemotion, lsad, plevel, global_, pnew, pzero, pglobal, overlap, overlapv,
                badsad, badrange, meander, trymany, fields, tff, dct,
            )
            # isb=True (old "is backward") -> positive delta; isb=False (forward) -> negative delta.
            kwargs['delta'] = delta if isb else -delta
            return self._ns.Analyse(super, **kwargs)
        ns = self._legacy_ns(super)
        func = self._legacy_analyse_func(ns)
        return func(
            super, blksize=blksize, blksizev=blksizev, levels=levels, search=search, searchparam=searchparam,
            pelsearch=pelsearch, isb=isb, lambda_=lambda_, chroma=chroma, delta=delta, truemotion=truemotion,
            lsad=lsad, plevel=plevel, global_=global_, pnew=pnew, pzero=pzero, pglobal=pglobal, overlap=overlap,
            overlapv=overlapv, divide=divide, badsad=badsad, badrange=badrange, meander=meander, trymany=trymany,
            fields=fields, tff=tff, search_coarse=search_coarse, dct=dct,
        )

    def Analyse(self, *args: Any, **kwargs: Any) -> vs.VideoNode:
        return self._analyse(*args, **kwargs)

    def Analyze(self, *args: Any, **kwargs: Any) -> vs.VideoNode:
        return self._analyse(*args, **kwargs)

    # -- AnalyseMany ---------------------------------------------------------

    def AnalyseMany(
        self,
        super: vs.VideoNode,
        radius: int = 1,
        delta: int = 1,
        blksize: int = 8,
        blksizev: Optional[int] = None,
        levels: int = 0,
        search: int = 4,
        searchparam: int = 2,
        pelsearch: int = 0,
        lambda_: Optional[int] = None,
        chroma: bool = True,
        truemotion: bool = True,
        lsad: Optional[int] = None,
        plevel: Optional[int] = None,
        global_: Optional[bool] = None,
        pnew: Optional[int] = None,
        pzero: Optional[int] = None,
        pglobal: int = 0,
        overlap: int = 0,
        overlapv: Optional[int] = None,
        badsad: int = 10000,
        badrange: int = 24,
        meander: bool = True,
        trymany: bool = False,
        fields: bool = False,
        tff: Optional[bool] = None,
        dct: int = 0,
    ) -> List[vs.VideoNode]:
        '''
        Returns a flat [bv1, fv1, bv2, fv2, ..., bv<radius>, fv<radius>] vector list - the same
        order MV.Degrain()/MV.Compensate() expect - for delta steps delta, 2*delta, ..., radius*delta.

        On mvutensils this is a single core.mvu.AnalyseMany() call; on the legacy backend (core.mv /
        core.mvsf, which have no such helper) it's a loop over Analyse(isb=True/False, delta=step).
        '''
        if self.use_mvu:
            kwargs = self._mvu_analyse_kwargs(
                blksize, blksizev, levels, search, searchparam, pelsearch, lambda_, chroma,
                truemotion, lsad, plevel, global_, pnew, pzero, pglobal, overlap, overlapv,
                badsad, badrange, meander, trymany, fields, tff, dct,
            )
            return list(self._ns.AnalyseMany(super, radius=radius, delta=delta, **kwargs))
        vectors = []
        for step in range(delta, delta * radius + 1, delta):
            for isb in (True, False):
                vectors.append(self._analyse(
                    super, blksize=blksize, blksizev=blksizev, levels=levels, search=search,
                    searchparam=searchparam, pelsearch=pelsearch, isb=isb, lambda_=lambda_, chroma=chroma,
                    delta=step, truemotion=truemotion, lsad=lsad, plevel=plevel, global_=global_, pnew=pnew,
                    pzero=pzero, pglobal=pglobal, overlap=overlap, overlapv=overlapv, badsad=badsad,
                    badrange=badrange, meander=meander, trymany=trymany, fields=fields, tff=tff, dct=dct,
                ))
        return vectors

    # -- Recalculate -------------------------------------------------------

    def Recalculate(
        self,
        super: vs.VideoNode,
        vectors: Union[vs.VideoNode, Sequence[vs.VideoNode]],
        thsad: float = 200.0,
        smooth: int = 1,
        blksize: int = 8,
        blksizev: Optional[int] = None,
        search: int = 4,
        searchparam: int = 2,
        lambda_: Optional[int] = None,
        chroma: bool = True,
        truemotion: bool = True,
        pnew: Optional[int] = None,
        overlap: int = 0,
        overlapv: Optional[int] = None,
        divide: int = 0,
        meander: bool = True,
        fields: bool = False,
        tff: Optional[bool] = None,
        dct: int = 0,
    ) -> Any:  # a clip for one vector, a list for a list of vectors
        if isinstance(vectors, (list, tuple)):
            if self.use_mvu:
                # mvutensils takes/returns a whole vector list in one call (e.g. from AnalyseMany).
                return list(self._ns.Recalculate(
                    super, list(vectors),
                    thsad=thsad,
                    smooth=bool(smooth),
                    blksize=[blksize, blksizev or blksize],
                    search=_mvu_search_mode(search),
                    searchparam=searchparam,
                    mvlambda=_mvu_lambda(lambda_, truemotion, blksize, blksizev or blksize),
                    chroma=chroma,
                    pnew=_mvu_pnew(pnew, truemotion),
                    overlap=[overlap, (overlapv if overlapv is not None else overlap)],
                    meander=meander,
                    satd=_mvu_dct_to_satd(dct),
                    **_mvu_fields(self._ns, fields, tff),
                ))
            # Legacy mv/mvsf Recalculate only takes a single vector clip at a time.
            return [
                self.Recalculate(
                    super, v, thsad=thsad, smooth=smooth, blksize=blksize, blksizev=blksizev, search=search,
                    searchparam=searchparam, lambda_=lambda_, chroma=chroma, truemotion=truemotion, pnew=pnew,
                    overlap=overlap, overlapv=overlapv, divide=divide, meander=meander, fields=fields, tff=tff, dct=dct,
                )
                for v in vectors
            ]
        if self.use_mvu:
            return self._ns.Recalculate(
                super, vectors,
                thsad=thsad,
                smooth=bool(smooth),
                blksize=[blksize, blksizev or blksize],
                search=_mvu_search_mode(search),
                searchparam=searchparam,
                mvlambda=_mvu_lambda(lambda_, truemotion, blksize, blksizev or blksize),
                chroma=chroma,
                pnew=_mvu_pnew(pnew, truemotion),
                overlap=[overlap, (overlapv if overlapv is not None else overlap)],
                meander=meander,
                satd=_mvu_dct_to_satd(dct),
                **_mvu_fields(self._ns, fields, tff),
            )
        ns = self._legacy_ns(super)
        return ns.Recalculate(
            super, vectors, thsad=thsad, smooth=smooth, blksize=blksize, blksizev=blksizev, search=search,
            searchparam=searchparam, lambda_=lambda_, chroma=chroma, truemotion=truemotion, pnew=pnew,
            overlap=overlap, overlapv=overlapv, divide=divide, meander=meander, fields=fields, tff=tff, dct=dct,
        )

    # -- Compensate ----------------------------------------------------------

    def Compensate(
        self,
        clip: vs.VideoNode,
        super: vs.VideoNode,
        vectors: vs.VideoNode,
        scbehavior: int = 1,
        thsad: float = 10000.0,
        fields: bool = False,
        time: float = 100.0,
        thscd1: float = 400.0,
        thscd2: float = 130.0,
        tff: Optional[bool] = None,
    ) -> vs.VideoNode:
        if self.use_mvu:
            # mvutensils dropped `scbehavior`.
            return self._out(self._ns.Compensate(
                clip, super, vectors, thsad=thsad, time=time,
                thscd1=thscd1, thscd2=_mvu_scale_thscd2(thscd2), **_mvu_fields(self._ns, fields, tff),
            ))
        ns = self._legacy_ns(clip)
        return ns.Compensate(clip, super, vectors, scbehavior=scbehavior, thsad=thsad, fields=fields, time=time, thscd1=thscd1, thscd2=thscd2, tff=tff)

    # -- Degrain / Degrain1..N ----------------------------------------------

        # -- Degrain / Degrain1..N ----------------------------------------------

        # -- Degrain / Degrain1..N ----------------------------------------------

    def _degrain(
        self,
        clip: vs.VideoNode,
        super: vs.VideoNode,
        *vectors: Any,
        mvbw: Optional[vs.VideoNode] = None,
        mvfw: Optional[vs.VideoNode] = None,
        mvbw2: Optional[vs.VideoNode] = None,
        mvfw2: Optional[vs.VideoNode] = None,
        mvbw3: Optional[vs.VideoNode] = None,
        mvfw3: Optional[vs.VideoNode] = None,
        mvbw4: Optional[vs.VideoNode] = None,
        mvfw4: Optional[vs.VideoNode] = None,
        mvbw5: Optional[vs.VideoNode] = None,
        mvfw5: Optional[vs.VideoNode] = None,
        mvbw6: Optional[vs.VideoNode] = None,
        mvfw6: Optional[vs.VideoNode] = None,
        thsad: float = 400.0,
        thsadc: Optional[float] = None,
        plane: int = 4,
        limit: float = 255.0,
        limitc: Optional[float] = None,
        thscd1: float = 400.0,
        thscd2: float = 130.0,
        opt: bool = True,
        centre_from_clip: bool = False,
    ) -> vs.VideoNode:
        """
        Degrain wrapper supporting both positional and named vector arguments.

        centre_from_clip=True takes the centre pixels and the limit/limitc reference from `clip` on mvutensils too (mvu takes them from `super`).

        Positional (legacy):
            MV.Degrain2(clip, super, bw1, fw1, bw2, fw2)
        Named:
            MV.Degrain2(clip, super, mvbw=bw1, mvfw=fw1, mvbw2=bw2, mvfw2=fw2)
        Mixed:
            MV.Degrain2(clip, super, bw1, fw1, mvbw2=bw2, mvfw2=fw2)

        Named vectors override positional ones at the same index.
        For radii > 6, pass vectors positionally or use the generic Degrain().
        """
        vec_list = list(vectors)

        # Map named parameters to their slot index in the vector list.
        # Order: mvbw(0), mvfw(1), mvbw2(2), mvfw2(3), ...
        named_slots = [
            (mvbw, 0), (mvfw, 1),
            (mvbw2, 2), (mvfw2, 3),
            (mvbw3, 4), (mvfw3, 5),
            (mvbw4, 6), (mvfw4, 7),
            (mvbw5, 8), (mvfw5, 9),
            (mvbw6, 10), (mvfw6, 11),
        ]

        for vec, idx in named_slots:
            if vec is not None:
                while len(vec_list) <= idx:
                    vec_list.append(None)
                vec_list[idx] = vec

        # Detect gaps (e.g. user gave mvbw but forgot mvfw)
        for i, v in enumerate(vec_list):
            if v is None:
                raise vs.Error(
                    f'MV.Degrain: missing vector at position {i} '
                    f'(expected pairs: mvbw, mvfw, mvbw2, mvfw2, ...)'
                )

        if len(vec_list) % 2 != 0:
            raise vs.Error(
                'MV.Degrain: expected an even number of vector clips '
                '(bw1, fw1, bw2, fw2, ...).'
            )

        if self.use_mvu:
            weight_args = dict(
                thsad=[thsad, thsadc if thsadc is not None else thsad],
                planes=_mvu_plane_to_planes(plane, clip),
                thscd1=thscd1,
                thscd2=_mvu_scale_thscd2(thscd2),
            )
            mvu_limit = [
                _mvu_limit_to_float(limit, clip),
                _mvu_limit_to_float(limitc if limitc is not None else limit, clip),
            ]
            if centre_from_clip:
                if 'centersuper:' not in self._ns.Degrain.signature:
                    raise vs.Error('MV.Degrain: centre_from_clip needs mvutensils 10 or newer (Degrain without centersuper).')
                # A one-level super of clip supplies the centre pixels and the limit reference.
                prefix = 'MVUtensilsVk' if self._gpu else 'MVUtensils'
                centre_super = self._ns.Super(clip, onelevel=True, **_mvu_super_geometry(super, prefix))
                return self._out(self._ns.Degrain(clip, super, vec_list, limit=mvu_limit, centersuper=centre_super, **weight_args))
            return self._out(self._ns.Degrain(clip, super, vec_list, limit=mvu_limit, **weight_args))

        ns = self._legacy_ns(clip)
        radius = len(vec_list) // 2
        func = getattr(ns, f'Degrain{radius}')
        return func(
            clip, super, *vec_list,
            thsad=thsad,
            thsadc=thsadc if thsadc is not None else thsad,
            plane=plane,
            limit=_legacy_limit(limit, clip),
            limitc=_legacy_limit(limitc if limitc is not None else limit, clip),
            thscd1=thscd1,
            thscd2=thscd2,
            opt=opt,
        )

    def Degrain(self, clip: vs.VideoNode, super: vs.VideoNode, *vectors: Any, **kwargs: Any) -> vs.VideoNode:
        return self._degrain(clip, super, *vectors, **kwargs)

    def __getattr__(self, name: str) -> Callable[..., vs.VideoNode]:
        # Handles Degrain1..Degrain24 (and any future DegrainN) without hand-writing each one.
        if name.startswith('Degrain') and (name[len('Degrain'):] == '' or name[len('Degrain'):].isdigit()):
            return lambda clip, super, *vectors, **kwargs: self._degrain(clip, super, *vectors, **kwargs)
        raise AttributeError(f'MotionVectors has no attribute {name!r}')

    # -- Flow / FlowInter / FlowFPS / FlowBlur -------------------------------

    def Flow(
        self, clip: vs.VideoNode, super: vs.VideoNode, vectors: Union[vs.VideoNode, Sequence[vs.VideoNode]],
        time: float = 100.0, mode: int = 0, fields: bool = False,
        thscd1: float = 400.0, thscd2: float = 130.0, tff: Optional[bool] = None,
    ) -> vs.VideoNode:
        if self.use_mvu:
            # mvutensils dropped `mode` (only the old mode=0 behaviour remains).
            return self._out(self._ns.Flow(clip, super, vectors, time=time, thscd1=thscd1, thscd2=_mvu_scale_thscd2(thscd2), **_mvu_fields(self._ns, fields, tff)))
        ns = self._legacy_ns(clip)
        return ns.Flow(clip, super, vectors, time=time, mode=mode, fields=fields, thscd1=thscd1, thscd2=thscd2, tff=tff)

    def FlowInter(
        self, clip: vs.VideoNode, super: vs.VideoNode, mvbw: vs.VideoNode, mvfw: vs.VideoNode,
        time: float = 50.0, ml: float = 100.0, blend: bool = True,
        thscd1: float = 400.0, thscd2: float = 130.0,
    ) -> vs.VideoNode:
        if self.use_mvu:
            return self._out(self._ns.FlowInter(clip, super, [mvbw, mvfw], time=time, ml=ml, blend=blend, thscd1=thscd1, thscd2=_mvu_scale_thscd2(thscd2)))
        ns = self._legacy_ns(clip)
        return ns.FlowInter(clip, super, mvbw, mvfw, time=time, ml=ml, blend=blend, thscd1=thscd1, thscd2=thscd2)

    def FlowFPS(
        self, clip: vs.VideoNode, super: vs.VideoNode, mvbw: vs.VideoNode, mvfw: vs.VideoNode,
        num: int = 25, den: int = 1, mask: int = 2, ml: float = 100.0, blend: bool = True,
        thscd1: float = 400.0, thscd2: float = 130.0,
    ) -> vs.VideoNode:
        if self.use_mvu:
            # old mask=1 -> extramask=False, old mask=2 (default) -> extramask=True.
            return self._out(self._ns.FlowFPS(clip, super, [mvbw, mvfw], num=num, den=den, extramask=(mask != 1), ml=ml, blend=blend, thscd1=thscd1, thscd2=_mvu_scale_thscd2(thscd2)))
        ns = self._legacy_ns(clip)
        return ns.FlowFPS(clip, super, mvbw, mvfw, num=num, den=den, mask=mask, ml=ml, blend=blend, thscd1=thscd1, thscd2=thscd2)

    def FlowBlur(
        self, clip: vs.VideoNode, super: vs.VideoNode, mvbw: vs.VideoNode, mvfw: vs.VideoNode,
        blur: float = 50.0, prec: int = 1, thscd1: float = 400.0, thscd2: float = 130.0,
    ) -> vs.VideoNode:
        if self.use_mvu:
            return self._out(self._ns.FlowBlur(clip, super, [mvbw, mvfw], blur=blur, prec=prec, thscd1=thscd1, thscd2=_mvu_scale_thscd2(thscd2)))
        ns = self._legacy_ns(clip)
        return ns.FlowBlur(clip, super, mvbw, mvfw, blur=blur, prec=prec, thscd1=thscd1, thscd2=thscd2)

    # -- Mask ------------------------------------------------------------

    def Mask(
        self, clip: vs.VideoNode, vectors: vs.VideoNode,
        ml: float = 100.0, gamma: float = 1.0, kind: int = 0, time: float = 100.0, ysc: int = 0,
        thscd1: float = 400.0, thscd2: float = 130.0,
    ) -> vs.VideoNode:
        '''
        NOTE: mvutensils replaces Mask(kind=0/1/2) with three separate functions and drops
        `clip`/`ysc`, returning a single grayscale plane in the vector clip's format instead
        of a clip-shaped/UV-colored mask. If a call site relies on the old mask's exact shape
        (e.g. feeding it straight into MaskedMerge against `clip`), double check the result
        when porting that specific call.
        '''
        if self.use_mvu:
            func = {0: self._ns.VectorLengthMask, 1: self._ns.SADMask, 2: self._ns.OcclusionMask}.get(kind)
            if func is None:
                raise vs.Error(f'MV.Mask: unsupported kind {kind!r}')
            # ysc is on the 8-bit scale; scval is in the mask's format (the analysed clip's depth; mvgpu vectors are always Gray32).
            if self._gpu:
                bits = vectors.get_frame(0).props['MVUtensilsVkAnalysisBitsPerSample']
                peak = 1.0 if bits == 32 else (1 << bits) - 1
            else:
                fmt = vectors.format
                peak = 1.0 if fmt.sample_type == vs.FLOAT else (1 << fmt.bits_per_sample) - 1
            return self._out(func(vectors, ml=ml, gamma=gamma, time=time, scval=ysc * peak / 255.0, thscd1=thscd1,
                                  thscd2=_mvu_scale_thscd2(thscd2)))
        ns = self._legacy_ns(clip)
        return ns.Mask(clip, vectors, ml=ml, gamma=gamma, kind=kind, time=time, ysc=ysc, thscd1=thscd1, thscd2=thscd2)

    # -- SCDetection -------------------------------------------------------

    def SCDetection(self, clip: vs.VideoNode, vectors: vs.VideoNode, thscd1: float = 400.0, thscd2: float = 130.0) -> vs.VideoNode:
        if self.use_mvu:
            return self._ns.SCDetection(clip, vectors, thscd1=thscd1, thscd2=_mvu_scale_thscd2(thscd2))
        ns = self._legacy_ns(clip)
        return ns.SCDetection(clip, vectors, thscd1=thscd1, thscd2=thscd2)

    # -- Depan family (float only with mvutensils 11 or newer, mvtools takes integer clips; mvgpu has none) ---------

    def DepanEstimate(self, clip: vs.VideoNode, trust: float = 4.0, winx: int = 0, winy: int = 0, wleft: int = -1, wtop: int = -1,
                       dxmax: int = -1, dymax: int = -1, zoommax: float = 0.0, stab: float = 1.0, pixaspect: float = 1.0,
                       info: bool = False, show: bool = False, fields: bool = False, tff: Optional[bool] = None) -> vs.VideoNode:
        self._no_depan('DepanEstimate')
        ns = core.mvu if self.use_mvu else core.mv
        return ns.DepanEstimate(clip, trust=trust, winx=winx, winy=winy, wleft=wleft, wtop=wtop, dxmax=dxmax, dymax=dymax,
                                 zoommax=zoommax or 1.0, stab=stab, pixaspect=pixaspect,
                                 info=info, show=show, fields=fields, tff=bool(tff) if self.use_mvu else tff)

    def DepanAnalyse(self, clip: vs.VideoNode, vectors: vs.VideoNode, mask: Optional[vs.VideoNode] = None, zoom: bool = True, rot: bool = True,
                      pixaspect: float = 1.0, error: float = 15.0, info: bool = False, wrong: float = 10.0, zerow: float = 0.05,
                      thscd1: float = 400.0, thscd2: float = 130.0, fields: bool = False, tff: Optional[bool] = None) -> vs.VideoNode:
        self._no_depan('DepanAnalyse')
        ns = core.mvu if self.use_mvu else core.mv
        return ns.DepanAnalyse(clip, vectors, mask=mask, zoom=zoom, rot=rot, pixaspect=pixaspect, error=error, info=info,
                                wrong=wrong, zerow=zerow, thscd1=thscd1,
                                thscd2=(_mvu_scale_thscd2(thscd2) if self.use_mvu else thscd2),
                                fields=fields, tff=bool(tff) if self.use_mvu else tff)

    def DepanStabilise(self, clip: vs.VideoNode, data: vs.VideoNode, cutoff: float = 1.0, damping: float = 0.9, initzoom: float = 1.0,
                        addzoom: bool = False, prev: int = 0, next: int = 0, mirror: int = 0, blur: int = 0, dxmax: float = 60.0,
                        dymax: float = 30.0, zoommax: float = 0.0, rotmax: float = 1.0, subpixel: int = 2, pixaspect: float = 1.0,
                        fitlast: int = 0, tzoom: float = 3.0, info: bool = False, method: int = 0, fields: bool = False) -> vs.VideoNode:
        self._no_depan('DepanStabilise')
        ns = core.mvu if self.use_mvu else core.mv
        return ns.DepanStabilise(clip, data, cutoff=cutoff, damping=damping, initzoom=initzoom, addzoom=addzoom, prev=prev,
                                  next=next, mirror=mirror, blur=blur, dxmax=dxmax, dymax=dymax,
                                  zoommax=(zoommax or 1.05) if self.use_mvu else zoommax, rotmax=rotmax, subpixel=subpixel,
                                  pixaspect=pixaspect, fitlast=fitlast, tzoom=tzoom, info=info, method=method, fields=fields)

    def DepanCompensate(self, clip: vs.VideoNode, data: vs.VideoNode, offset: float = 0.0, subpixel: int = 2, pixaspect: float = 1.0,
                         matchfields: bool = True, mirror: int = 0, blur: int = 0, info: bool = False, fields: bool = False,
                         tff: Optional[bool] = None) -> vs.VideoNode:
        self._no_depan('DepanCompensate')
        ns = core.mvu if self.use_mvu else core.mv
        return ns.DepanCompensate(clip, data, offset=offset, subpixel=subpixel, pixaspect=pixaspect, matchfields=matchfields,
                                   mirror=mirror, blur=blur, info=info, fields=fields, tff=bool(tff) if self.use_mvu else tff)


# Ready-made singleton: auto-detects mvutensils. Import this from other files:
#   from misc import MV
MV = MotionVectors()

_MV_BY_TOOL = {}
# tools['mv'] -> MotionVectors arguments, and the check whether that choice can be used.
_MV_CHOICES = {
    'mvutensils': (dict(prefer_mvutensils=True), has_mvutensils),
    'mvgpu': (dict(gpu=True), has_mvgpu),
    'mv': (dict(prefer_mvutensils=False), lambda: hasattr(core, 'mv')),
    'mvsf': (dict(prefer_mvutensils=False, legacy_ns='mvsf'), lambda: hasattr(core, 'mvsf')),
}


def get_mv(tools: Optional[Mapping[str, str]] = None) -> MotionVectors:
    '''MotionVectors for tools['mv'] ('mvutensils', 'mvgpu', 'mv' or 'mvsf'); the default MV without it.

    A choice that is not loaded gives a warning and the default MV, except 'mvgpu', which raises. 'mv' still takes
    mvsf for float clips when it is loaded, 'mvsf' uses it for every clip.
    '''
    if (tools or {}).get('mv') == 'mvgpu' and not has_mvgpu():
        raise vs.Error('tools: mv "mvgpu" is not loaded (mvutensilsvk, needs VapourSynth R82 and a Vulkan device)')
    choice = pick_tool(tools, 'mv', (), lambda name: _MV_CHOICES[name][1](), candidates=tuple(_MV_CHOICES))
    expr = (tools or {}).get('expr')
    if choice is None and expr is None:
        return MV
    key = (choice, expr)
    if key not in _MV_BY_TOOL:
        kwargs = dict(_MV_CHOICES[choice][0]) if choice else {}
        _MV_BY_TOOL[key] = MotionVectors(**kwargs, tools={'expr': expr} if expr else None)
    return _MV_BY_TOOL[key]


def FramesBetween(clip: vs.VideoNode, engine: str = 'mvtools', pel: int = 2, blksize: int = 16, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''
    Frame n of the result lies half way between the frames n-1 and n+1 of the clip, interpolated along the motion; the frame n
    itself is not used. Meant for replacing single frames that are known to be bad, like blends.

    engine:  "mvtools" (MVUtensils, MVTools-sf, MVTools; mvgpu when tools name it), "mvtools-sf" (MVTools-sf first) or "svp".
    pel, blksize: motion search of the mvtools engines.
    '''
    if clip.num_frames < 2:
        return clip
    pairs = core.std.Interleave([clip[0] + clip[:-1], clip[1:] + clip[-1]])
    engine = engine.lower().strip()
    if engine == 'svp':
        return _frames_between_svp(pairs)[::2]
    return _frames_between_mv(pairs, pel=pel, blksize=blksize, prefer_sf=engine in ('mvtools-sf', 'mvtools_sf'), tools=tools)[::2]


def _frames_between_mv(
    clip:      vs.VideoNode,
    pel:       int  = 2,
    blksize:   int  = 16,
    prefer_sf: bool = False,
    tools: Optional[Mapping[str, str]]           = None,
) -> vs.VideoNode:
    """
    Build the clip whose frame n lies half way between the frames n and n+1 of the input.

    prefer_sf -- set for engine="mvtools-sf".  Moves
                 MVTools-sf to the front of the preference order:
                     core.mvsf -> core.mvu -> core.mv
                 With prefer_sf=False ("mvtools") the order is
                     core.mvu -> core.mvsf -> core.mv
                 Either way MVUtensils is only skipped when the plugin
                 that was explicitly asked for is actually installed.
    """
    fmt_orig = clip.format
    order = ('mvsf', 'mvutensils', 'mv') if prefer_sf else ('mvutensils', 'mvsf', 'mv')
    # mvgpu (mvutensilsvk) takes the arguments of mvutensils; only used when tools name it
    backend = pick_tool(tools, 'mv', order, lambda name: hasattr(core, tool_namespace('mv', name)), candidates=order + ('mvgpu',))

    if backend in ('mvutensils', 'mvgpu'):
        mv       = getattr(core, tool_namespace('mv', backend))
        overlap  = blksize // 2

        needs_conv = False
        if fmt_orig.sample_type == vs.FLOAT and fmt_orig.bits_per_sample != 32:
            target_fmt = fmt_orig.replace(bits_per_sample=32, sample_type=vs.FLOAT)
            needs_conv = True
        elif fmt_orig.sample_type == vs.INTEGER and fmt_orig.bits_per_sample > 16:
            target_fmt = fmt_orig.replace(bits_per_sample=16, sample_type=vs.INTEGER)
            needs_conv = True
        else:
            target_fmt = fmt_orig

        src_work = clip.resize.Bicubic(format=target_fmt.id) if needs_conv else clip

        sup_src = mv.Super(
            src_work, blksize=blksize, overlap=overlap,
            pad=[blksize, blksize], pel=pel,
        )
        bwd = mv.Analyse(sup_src, delta=1)    # positive delta = backward
        fwd = mv.Analyse(sup_src, delta=-1)   # negative delta = forward

        interp = to_cpu(mv.FlowInter(src_work, sup_src, [bwd, fwd], time=50))

    elif backend is not None:
        # --- MVTools-sf first, MVTools2 as fallback.
        # Reached either because MVUtensils is missing, or because
        # prefer_sf routed an explicit "mvtools-sf" request here.
        if backend == 'mvsf':
            mv = core.mvsf
            target_fmt = fmt_orig.replace(bits_per_sample=32, sample_type=vs.FLOAT)
            src_work   = clip.resize.Bicubic(format=target_fmt.id)
            needs_conv = True
        else:
            mv = core.mv
            if fmt_orig.bits_per_sample != 8 or fmt_orig.sample_type != vs.INTEGER:
                target_fmt = fmt_orig.replace(bits_per_sample=8, sample_type=vs.INTEGER)
                src_work   = clip.resize.Bicubic(format=target_fmt.id)
                needs_conv = True
            else:
                src_work   = clip
                needs_conv = False

        sup_src  = mv.Super(src_work, pel=pel, hpad=blksize, vpad=blksize)
        _analyse = mv.Analyze if hasattr(mv, 'Analyze') else mv.Analyse
        bwd      = _analyse(sup_src, isb=True,  blksize=blksize, overlap=blksize // 2)
        fwd      = _analyse(sup_src, isb=False, blksize=blksize, overlap=blksize // 2)

        interp = mv.FlowInter(src_work, sup_src, bwd, fwd, time=50)

    else:
        raise vs.Error(
            "FramesBetween: engine=mvtools requires MVUtensils (core.mvu), "
            "MVTools-sf (core.mvsf) or MVTools2 (core.mv) to be installed."
        )

    if needs_conv and fmt_orig.id != interp.format.id:
        interp = interp.resize.Bicubic(
            format=fmt_orig.id, dither_type="error_diffusion"
        )
    return interp

def _frames_between_svp(clip: vs.VideoNode) -> vs.VideoNode:
    if not hasattr(core, 'svp1') or not hasattr(core, 'svp2'):
        raise vs.Error(
            "FramesBetween: engine=svp requires the SVP plugin "
            "(core.svp1 and core.svp2) to be installed."
        )
    fmt_orig   = clip.format
    # SVP takes YUV420P8 and YUV444P8 only
    if fmt_orig.color_family == vs.RGB:
        raise vs.Error("FramesBetween: engine=svp takes YUV and GRAY only.")
    half       = (fmt_orig.subsampling_w, fmt_orig.subsampling_h) == (1, 1) or fmt_orig.color_family == vs.GRAY
    fmt_svp    = vs.YUV420P8 if half else vs.YUV444P8
    needs_conv = fmt_orig.id != fmt_svp
    if needs_conv:
        src8 = clip.resize.Bicubic(format=fmt_svp)
    else:
        src8 = clip

    blksize    = 32
    max_levels = max(1, int(math.log2(min(src8.width, src8.height) / blksize)))

    super_params   = '{"pel":2,"gpu":0}'
    analyse_params = (
        f'{{"block":{{"w":{blksize},"h":{blksize}}},'
        f'"main":{{"levels":{max_levels},"search":{{"type":4,"distance":-8}},'
        f'"penalty":{{"lambda":100,"plambda":100}}}},'
        f'"refine":[{{"search":{{"type":4,"distance":2}}}}]}}'
    )
    smooth_params  = '{"rate":{"num":2,"den":1,"abs":false},"algo":21,"mask":{"area":100}}'

    sup     = core.svp1.Super(src8, super_params)
    vecs    = core.svp1.Analyse(sup['clip'], sup['data'], src8, analyse_params)
    doubled = core.svp2.SmoothFps(
        src8, sup['clip'], sup['data'], vecs['clip'], vecs['data'], smooth_params
    )
    interp = doubled.std.SelectEvery(cycle=2, offsets=[1])
    if needs_conv:
        interp = interp.resize.Bicubic(
            format=fmt_orig.id, dither_type="error_diffusion"
        )
    return interp
