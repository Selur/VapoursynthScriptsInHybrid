from __future__ import annotations
import vapoursynth as vs
from vapoursynth import core

import math
from functools import partial
from typing import Optional, Union, Sequence, Any, Dict, Callable, Mapping

from helpers import GetPlane, BoxFilter, scale, expr_backend, get_expr, get_rg, pick_tool, f3kdb_usable, f3kdb_function, zsmooth_namespace, type_error, value_error
from misc import SCDetect

# taken from adjust
def Tweak(clip: vs.VideoNode, hue: Optional[float] = None, sat: Optional[float] = None, bright: Optional[float] = None, cont: Optional[float] = None, coring: bool = True, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    if clip.format is None:
        raise vs.Error("Tweak: only clips with constant format are accepted.")

    if clip.format.color_family == vs.RGB:
        raise vs.Error("Tweak: RGB clips are not accepted.")
    EXPR = get_expr(tools)
        
    if (hue is not None or sat is not None) and clip.format.color_family != vs.GRAY:
        hue = 0.0 if hue is None else hue
        sat = 1.0 if sat is None else sat

        hue = hue * math.pi / 180.0
        hue_sin = math.sin(hue)
        hue_cos = math.cos(hue)

        gray = 128 << (clip.format.bits_per_sample - 8)

        chroma_min = 0
        chroma_max = (2 ** clip.format.bits_per_sample) - 1
        if coring:
            chroma_min = 16 << (clip.format.bits_per_sample - 8)
            chroma_max = 240 << (clip.format.bits_per_sample - 8)

        expr_u = "x {} - {} * y {} - {} * + {} + {} max {} min".format(gray, hue_cos * sat, gray, hue_sin * sat, gray, chroma_min, chroma_max)
        expr_v = "y {} - {} * x {} - {} * - {} + {} max {} min".format(gray, hue_cos * sat, gray, hue_sin * sat, gray, chroma_min, chroma_max)

        if clip.format.sample_type == vs.FLOAT:
            expr_u = "x {} * y {} * + -0.5 max 0.5 min".format(hue_cos * sat, hue_sin * sat)
            expr_v = "y {} * x {} * - -0.5 max 0.5 min".format(hue_cos * sat, hue_sin * sat)

        src_u = clip.std.ShufflePlanes(planes=1, colorfamily=vs.GRAY)
        src_v = clip.std.ShufflePlanes(planes=2, colorfamily=vs.GRAY)
        dst_u = EXPR(clips=[src_u, src_v], expr=expr_u)
        dst_v = EXPR(clips=[src_u, src_v], expr=expr_v)

        clip = core.std.ShufflePlanes(clips=[clip, dst_u, dst_v], planes=[0, 0, 0], colorfamily=clip.format.color_family)

    if bright is not None or cont is not None:
        bright = 0.0 if bright is None else bright
        cont = 1.0 if cont is None else cont

        if clip.format.sample_type == vs.INTEGER:
            luma_lut = []

            luma_min = 0
            luma_max = (2 ** clip.format.bits_per_sample) - 1
            if coring:
                luma_min = 16 << (clip.format.bits_per_sample - 8)
                luma_max = 235 << (clip.format.bits_per_sample - 8)

            for i in range(2 ** clip.format.bits_per_sample):
                val = int((i - luma_min) * cont + bright + luma_min + 0.5)
                luma_lut.append(min(max(val, luma_min), luma_max))

            clip = clip.std.Lut(planes=0, lut=luma_lut)
        else:
            expression = "x {} * {} + 0.0 max 1.0 min".format(cont, bright)

            clip = EXPR(clip, expr=[expression] + [""] * (clip.format.num_planes - 1))

    return clip


# Taken from havsfunc
#########################################################################################
###                                                                                   ###
###                      function Smooth Levels : SmoothLevels()                      ###
###                                                                                   ###
###                                v1.02 by "LaTo INV."                               ###
###                                                                                   ###
###                                  28 January 2009                                  ###
###                                                                                   ###
#########################################################################################
###
###
### /!\ Needed filters : RGVS, f3kdb
### --------------------
###
###
###
### +---------+
### | GENERAL |
### +---------+
###
### Levels options:
### ---------------
### input_low, gamma, input_high, output_low, output_high [default: 0, 1.0, maximum value of input format, 0, maximum value of input format]
### /!\ The value is not internally normalized on an 8-bit scale, and must be scaled to the bit depth of input format manually by users
###
### chroma [default: 50]
### ---------------------
### 0   = no chroma processing     (similar as Ylevels)
### xx  = intermediary
### 100 = normal chroma processing (similar as Levels)
###
### limiter [default: 0]
### --------------------
### 0 = no limiter             (similar as Ylevels)
### 1 = input limiter
### 2 = output limiter         (similar as Levels: coring=false)
### 3 = input & output limiter (similar as Levels: coring=true)
###
###
###
### +----------+
### | LIMITING |
### +----------+
###
### Lmode [default: 0]
### ------------------
### 0 = no limit
### 1 = limit conversion on dark & bright areas (apply conversion @0%   at luma=0 & @100% at luma=Ecenter & @0% at luma=255)
### 2 = limit conversion on dark areas          (apply conversion @0%   at luma=0 & @100% at luma=255)
### 3 = limit conversion on bright areas        (apply conversion @100% at luma=0 & @0%   at luma=255)
###
### DarkSTR [default: 100]
### ----------------------
### Strength for limiting: the higher, the more conversion are reduced on dark areas (for Lmode=1&2)
###
### BrightSTR [default: 100]
### ------------------------
### Strength for limiting: the higher, the more conversion are reduced on bright areas (for Lmode=1&3)
###
### Ecenter [default: median value of input format]
### ----------------------
### Center of expression for Lmode=1
### /!\ The value is not internally normalized on an 8-bit scale, and must be scaled to the bit depth of input format manually by users
###
### protect [default: -1]
### ---------------------
### -1  = protect off
### >=0 = pure black protection
###       ---> don't apply conversion on pixels egal or below this value
###            (ex: with 16, the black areas like borders and generic are untouched so they don't look washed out)
### /!\ The value is not internally normalized on an 8-bit scale, and must be scaled to the bit depth of input format manually by users
###
### Ecurve [default: 0]
### -------------------
### Curve used for limit & protect:
### 0 = use sine curve
### 1 = use linear curve
###
###
###
### +-----------+
### | SMOOTHING |
### +-----------+
###
### Smode [default: -2]
### -------------------
### 2  = smooth on, maxdiff must be < to "255/Mfactor"
### 1  = smooth on, maxdiff must be < to "128/Mfactor"
### 0  = smooth off
### -1 = smooth on if maxdiff < "128/Mfactor", else off
### -2 = smooth on if maxdiff < "255/Mfactor", else off
###
### Mfactor [default: 2]
### --------------------
### The higher, the more precise but the less maxdiff allowed:
### maxdiff=128/Mfactor for Smode1&-1 and maxdiff=255/Mfactor for Smode2&-2
###
### RGmode [default: 12]
### --------------------
### In strength order: + 19 > 12 >> 20 > 11 -
###
### useDB [default: false]
### ---------------------
### Use f3kdb on top of removegrain: prevent posterize when doing levels conversion
###
###
#########################################################################################

def sine_expr(expr: str) -> str:
    # std.Expr has no pi constant
    return f'{expr} {math.pi} * 0.5 * sin'
    
def SmoothLevels(
    input: vs.VideoNode,
    input_low: Union[int, float] = 0,
    gamma: float = 1.0,
    input_high: Optional[Union[int, float]] = None,
    output_low: Union[int, float] = 0,
    output_high: Optional[Union[int, float]] = None,
    chroma: int = 50,
    limiter: int = 0,
    Lmode: int = 0,
    DarkSTR: int = 100,
    BrightSTR: int = 100,
    Ecenter: Optional[Union[int, float]] = None,
    protect: Union[int, float] = -1,
    Ecurve: int = 0,
    Smode: int = -2,
    Mfactor: Union[int, float] = 2,
    RGmode: int = 12,
    useDB: bool = False,
    tools: Optional[Mapping[str, str]] = None
) -> vs.VideoNode:
    """Optimized SmoothLevels function with performance improvements."""
    
    # Initial validation and format setup
    if not isinstance(input, vs.VideoNode):
        raise vs.Error('SmoothLevels: this is not a clip')
    
    if input.format.color_family == vs.RGB:
        raise vs.Error('SmoothLevels: RGB format is not supported')

    core = vs.core
    EXPR = get_expr(tools)
    
    # Precompute format-dependent values
    bits = input.format.bits_per_sample
    is_float = input.format.sample_type == vs.FLOAT
    is_gray = input.format.color_family == vs.GRAY
    neutral = [0.5, 0.0] if is_float else [1 << (bits - 1)] * 2
    peak = 1.0 if is_float else (1 << bits) - 1
    
    # Set default values
    input_high = peak if input_high is None else input_high
    output_high = peak if output_high is None else output_high
    Ecenter = neutral[0] if Ecenter is None else Ecenter
    
    # Parameter validation
    if gamma <= 0:
        raise vs.Error('SmoothLevels: gamma must be greater than 0.0')
    if Ecenter <= 0 or Ecenter >= peak:
        raise vs.Error('SmoothLevels: Ecenter must be within valid range')
    if Mfactor <= 0:
        raise vs.Error('SmoothLevels: Mfactor must be greater than 0')

    # Handle chroma processing
    if chroma <= 0 and not is_gray:
        input_orig = input
        input = core.std.ShufflePlanes(input, planes=0, colorfamily=vs.GRAY)
    else:
        input_orig = None

    # RemoveGrain mode selection
    RG_MAP = {
        11: partial(core.std.Convolution, matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1]),
        12: partial(core.std.Convolution, matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1]),
        19: partial(core.std.Convolution, matrix=[1, 1, 1, 1, 0, 1, 1, 1, 1]),
        20: partial(core.std.Convolution, matrix=[1, 1, 1, 1, 1, 1, 1, 1, 1])
    }
    
    RemoveGrain = RG_MAP.get(RGmode)
    if RGmode == 4:
        RemoveGrain = getattr(core, zsmooth_namespace(tools, 'median', ('zsmooth', 'std')) or 'std').Median
    elif RemoveGrain is None:
        RG = get_rg(tools=tools)
        RemoveGrain = partial(RG, mode=[RGmode])

    # Build expressions
    denom = input_high - input_low + (1 if input_high == input_low else 0)
    # a negative base has no real power for a fractional exponent
    base_guard = '' if (1/gamma).is_integer() else '0 max '
    exprY = f'x {input_low} - {denom} / {base_guard}{1/gamma} pow {output_high - output_low} * {output_low} +'
    
    if chroma > 0 and not is_gray:
        scaleC = ((output_high - output_low) / denom + 100/chroma - 1) / (100/chroma)
        exprC = f'x {neutral[1]} - {scaleC} * {neutral[1]} +'

    # Strength calculations
    Dstr = DarkSTR / 100
    Bstr = BrightSTR / 100

    # Luma expression
    if Lmode <= 0:
        exprL = '1'
    elif Ecurve <= 0:
        if Lmode == 1:
            var_d = f'x {Ecenter} /'
            var_b = f'{peak} x - {peak} {Ecenter} - /'
            exprL = f'x {Ecenter} < ' + sine_expr(var_d) + f' {Dstr} pow x {Ecenter} > ' + sine_expr(var_b) + f' {Bstr} pow 1 ? ?'
        elif Lmode == 2:
            exprL = sine_expr(f'x {peak} /') + f' {Dstr} pow'
        else:
            exprL = sine_expr(f'{peak} x - {peak} /') + f' {Bstr} pow'
    else:
        if Lmode == 1:
            exprL = f'x {Ecenter} < x {Ecenter} / abs {Dstr} pow x {Ecenter} > 1 x {Ecenter} - {peak-Ecenter} / abs - {Bstr} pow 1 ? ?'
        elif Lmode == 2:
            exprL = f'1 x {peak} - {peak} / abs - {Dstr} pow'
        else:
            exprL = f'x {peak} - {peak} / abs {Bstr} pow'

    # Protect expression
    if protect <= -1:
        exprP = '1'
    elif Ecurve <= 0:
        scale_val = scale(16, peak)
        var_p = f'x {protect} - {scale_val} /'
        exprP = f'x {protect} <= 0 x {protect+scale_val} >= 1 ' + sine_expr(var_p) + f' ? ?'
    else:
        scale_val = scale(16, peak)
        exprP = f'x {protect} <= 0 x {protect+scale_val} >= 1 x {protect} - {scale_val} / abs ? ?'

    # Processing pipeline
    # float chroma is centred on 0, the luma limits do not apply to it
    limit_chroma = [''] if is_float and input.format.num_planes > 1 else []
    limitI = EXPR(input, expr=[f'x {input_low} max {input_high} min'] + limit_chroma) if limiter in (1, 3) else input
    
    full_expr = exprL + ' ' + exprP + ' * ' + exprY + ' x - * x +'
    level = EXPR(limitI, expr=[full_expr] if chroma <= 0 or is_gray else [full_expr, exprC])
    
    diff_expr = f'x y - {Mfactor} * {neutral[1]} +'
    merge_expr = f'x y {neutral[1]} - {Mfactor} / -'
    
    diff = EXPR([limitI, level], expr=[diff_expr])
    process = RemoveGrain(diff)
    
    if useDB:
        deband_expr = [f'x {neutral[1]} - {Mfactor} / {neutral[1]} +']
        if is_float:
            # float luma is debanded within 0..1, so its difference is centred on 0.5 meanwhile
            deband_expr = [f'x {Mfactor} / 0.5 +'] + deband_expr * (input.format.num_planes > 1)
        deband = pick_tool(tools, 'f3kdb', ('vszip', 'neo_smo', 'neo_f3kdb', 'f3kdb'), f3kdb_usable) or 'f3kdb'
        use_vszip = deband == 'vszip'
        if not use_vszip:
            deband_func = f3kdb_function(deband)

        def _deband(clip: vs.VideoNode) -> vs.VideoNode:
            deband_in = EXPR(clip, expr=deband_expr)
            if use_vszip:
                out = core.vszip.DebandF3K(deband_in, grain=[0, 0])
                if is_float:
                    out = EXPR(out, expr=['x 0.5 -'] + [''] * (out.format.num_planes > 1))
                if out.format.bits_per_sample != bits:
                    fmt = core.query_video_format(
                        out.format.color_family, out.format.sample_type,
                        bits, out.format.subsampling_w, out.format.subsampling_h
                    )
                    out = core.resize.Point(out, format=fmt.id)
                return out
            else:
                return deband_func(deband_in, grainy=0, grainc=0, output_depth=bits)

        process = _deband(process)
        smth = core.std.MakeDiff(limitI, process)
    else:
        smth = EXPR([limitI, process], expr=[merge_expr])

    level2 = EXPR([limitI, diff], expr=[merge_expr])
    diff2 = EXPR([level2, level], expr=[diff_expr])
    process2 = RemoveGrain(diff2)

    if useDB:
        process2 = _deband(process2)
        smth2 = core.std.MakeDiff(smth, process2)
    else:
        smth2 = EXPR([smth, process2], expr=[merge_expr])

    # Mask creation
    mask1 = EXPR([limitI, level], expr=[f'x y - abs {neutral[0]/Mfactor} >= {peak} 0 ?'])
    mask2 = EXPR([limitI, level], expr=[f'x y - abs {peak/Mfactor} >= {peak} 0 ?'])

    # Final merge based on Smode
    smode_handlers = {
        -2: lambda: core.std.MaskedMerge(core.std.MaskedMerge(smth, smth2, mask1), level, mask2),
        -1: lambda: core.std.MaskedMerge(smth, level, mask1),
        1: lambda: smth,
        2: lambda: smth2
    }
    Slevel = smode_handlers.get(Smode, lambda: level)()

    # Output limiting
    limitO = EXPR(Slevel, expr=[f'x {output_low} max {output_high} min'] + limit_chroma) if limiter >= 2 else Slevel

    # Restore chroma if needed
    if input_orig is not None:
        limitO = core.std.ShufflePlanes([limitO, input_orig], planes=[0, 1, 2], colorfamily=input_orig.format.color_family)

    return limitO

####### HighBitDepthHistogram
#
# This function wraps VapourSynth's core.hist.<Method> filters to support high bit-depth clips.
# The histogram filters only support 8-bit input, so this function:
# 1. Clones the original clip.
# 2. Converts the clone to 8-bit while preserving the original chroma subsampling.
# 3. Applies the specified histogram method (Classic, Levels, Color, Color2, or Luma).
# 4. Crops the histogram overlay from the extended image.
# 5. Converts the histogram overlay back to the original format.
# 6. Stacks the original clip with the histogram (vertically for Classic, horizontally otherwise).
def HighBitDepthHistogram(clip: vs.VideoNode, method: str = "Classic") -> vs.VideoNode:
    method = method.capitalize()

    if method not in {"Classic", "Levels", "Color", "Color2", "Luma"}:
        raise ValueError(f"Unsupported histogram method: {method}")
    if method == "Color" and clip.format.color_family == vs.GRAY:
        raise ValueError("Histogram method 'Color' does not support GRAY clips.")

    original_format = clip.format

    # Determine 8-bit format matching the input
    target_format_map = {
        (vs.GRAY, 0): vs.GRAY8,
        (vs.YUV, 444): vs.YUV444P8,
        (vs.YUV, 422): vs.YUV422P8,
        (vs.YUV, 420): vs.YUV420P8,
        (vs.RGB, 0): vs.RGB24
    }

    subsampling_w = clip.format.subsampling_w
    subsampling_h = clip.format.subsampling_h
    chroma = 444 if (subsampling_w == 0 and subsampling_h == 0) else 422 if subsampling_w == 1 else 420

    target_key = (clip.format.color_family, chroma if clip.format.color_family == vs.YUV else 0)
    if target_key not in target_format_map:
        raise ValueError(f"No 8-bit format mapping found for {target_key}")

    target_format = target_format_map[target_key]

    # Step 1: Clone clip
    histClip = clip

    # Step 2: Convert histClip to 8-bit
    histClip = core.resize.Bicubic(histClip, format=target_format)

    # Step 3: Apply histogram
    try:
        histClip = getattr(core.hist, method)(clip=histClip)
    except AttributeError:
        raise ValueError(f"Histogram method '{method}' is not available in core.hist.")

    # Step 4: Crop to get just the histogram overlay
    if method == "Classic":
        histClip = core.std.Crop(histClip, bottom=clip.height)
    elif method != "Luma":
        histClip = core.std.Crop(histClip, left=clip.width)

    # Step 5: Convert histogram back to original format
    histClip = core.resize.Bicubic(histClip, format=original_format.id)

    # Step 6: Stack original + histogram
    if method == "Classic":
        stacked = core.std.StackVertical([histClip, clip])
    else:
        stacked = core.std.StackHorizontal([clip, histClip])

    return stacked


# based on: https://forum.videohelp.com/threads/396285-Converting-Blu-Ray-YUV-to-RGB-and-back-to-YUV#post2576719 by  _Al_
def RGBAdjust(rgb: vs.VideoNode, r: float=1.0, g: float=1.0, b: float=1.0, a: float=1.0, rb: float=0.0, gb: float=0.0, bb: float=0.0, ab: float=0.0, rg: float=1.0, gg: float=1.0, bg: float=1.0, ag: float=1.0, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
  funcName = 'RGBAdjust'
  if rgb.format.color_family != vs.RGB:
    raise ValueError(funcName + ': input clip needs to be RGB!')
  # bias values are given on the 8-bit scale
  for name, value in (('rb', rb), ('gb', gb), ('bb', bb)):
    if value > 255 or value < -255: raise ValueError(f'{funcName}: {name} is out of range [-255,255]!')
  for name, value in (('rg', rg), ('gg', gg), ('bg', bg)):
    if value <= 0: raise ValueError(f'{funcName}: {name} needs to be > 0!')

  # scale the 8-bit bias to the clip's sample range: 255 maps to the format maximum (1.0 for float)
  if rgb.format.sample_type == vs.INTEGER:
    factor = ((1 << rgb.format.bits_per_sample) - 1) / 255
  else:
    factor = 1 / 255
  rb, gb, bb = (value * factor for value in (rb, gb, bb))

  EXPR = get_expr(tools)
  #x*r + rb , x*g + gb , x*b + bb
  rgb_adjusted = EXPR(rgb, [f"x {r} * {rb} +", f"x {g} * {gb} +", f"x {b} * {bb} +"])

  #gamma per channel
  planes = [core.std.ShufflePlanes(rgb_adjusted, planes=p,  colorfamily=vs.GRAY)  for p in [0,1,2]]
  planes = [core.std.Levels(planes[p], gamma=g) if not g==1 else planes[p] for p, g in enumerate([rg, gg, bg])]
  rgb_adjusted = core.std.ShufflePlanes(planes, planes=[0,0,0], colorfamily = vs.RGB)
  return rgb_adjusted
  
def AutoGain(
    clip: vs.VideoNode,
    gain_limit: float = 1.0,
    strength: float = 0.5,
    darken: bool = False,
    sc_threshold: float = 0.4,
    ema_alpha: float = 0.15,
    scd_thscd1: float = 400.0,
    scd_thscd2: float = 130.0,
    sc_reset: bool = True,
    tools: Optional[Mapping[str, str]] = None
) -> vs.VideoNode:
    """
    AutoGain: Scene-aware automatic gain adjustment with EMA smoothing.
    
    Dynamically adjusts the brightness/contrast of a YUV clip's luma (Y) plane
    while avoiding flicker caused by frame-to-frame variations or scene changes.

    Features:
    - Scene-aware: resets EMA at scene boundaries using SCDetect, unless sc_reset is off.
    - EMA smoothing: smooths scale and offset within a scene for temporal consistency.
    - Dynamic EMA: automatically reduces smoothing speed if gain_limit is high.
    - Scale clamping: prevents extreme dynamic range swings.

    Parameters:
    - clip: vs.VideoNode
        Input YUV clip.
    - gain_limit: float [0–1]
        Maximum proportion of gain/stretching to apply.
    - strength: float [0–1]
        Overall adjustment strength. 0=no change, 1=full adjustment.
    - darken: bool
        If True, compress contrast; if False, expand contrast.
    - sc_threshold: float
        Threshold for scene detection (SCDetect). Lower = more sensitive.
    - ema_alpha: float [0–1]
        Base EMA smoothing coefficient. Smaller = slower, smoother adjustment.
    - sc_reset: bool
        If True, start over at every scene change; if False, the smoothing runs on across scene changes
        and sc_threshold has no effect.

    Returns:
    - vs.VideoNode: Processed clip with adjusted dynamic range, original planes preserved.
    """

    if not clip.format:
        raise ValueError("AutoGain: Variable-format clips not supported.")
    fmt = clip.format
    if fmt.color_family != vs.YUV:
        raise ValueError("AutoGain: Only YUV clips supported.")

    Y = core.std.ShufflePlanes(clip, 0, vs.GRAY)
    peak = 1.0 if fmt.sample_type == vs.FLOAT else (1 << fmt.bits_per_sample) - 1

    # Luma statistics: min/max in sample values, average normalized to 0..1 (both plugins)
    if pick_tool(tools, 'planestats', ('vszip', 'std'), lambda name: name == 'std' or hasattr(core, 'vszip')) == 'vszip':
        stats = core.vszip.PlaneMinMax(Y, prop="ag")
        stats = core.vszip.PlaneAverage(stats, exclude=[-1], prop="ag")
        keys = ("agMin", "agMax", "agAvg")
    else:
        stats = core.std.PlaneStats(Y)
        keys = ("PlaneStatsMin", "PlaneStatsMax", "PlaneStatsAverage")

    prop_src = stats
    if sc_reset:
        sc = SCDetect(Y, threshold=sc_threshold, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)
        prop_src = core.std.CopyFrameProps(stats, sc, props=["_SceneChangePrev"])

    # Slower EMA for higher gain limits to reduce flicker; above 1 it would overshoot
    effective_alpha = min(max(ema_alpha / max(gain_limit, 0.01), 0.0), 1.0)
    w = max(min(strength, 1.0), 0.0)
    EXPR = get_expr(tools)

    def target(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        """Scale and offset of one frame, weighted for the EMA, and the weight left for the frames before it."""
        mn, mx, avg = (f[1].props[k] for k in keys)
        avg *= peak  # average in sample values

        rng = mx - mn
        if rng <= 0:
            tgt_s, tgt_o = 1.0, 0.0
        elif darken:
            # compress around the average
            tgt_s = max(min(1.0 - gain_limit * strength, 3.0), 0.3)
            tgt_o = (1.0 - tgt_s) * avg
        else:
            # stretch [mn, mx] towards [0, peak]
            tgt_s = max(min(1.0 + (peak / rng - 1.0) * (gain_limit * strength), 3.0), 0.3)
            tgt_o = -tgt_s * mn

        # reset at scene changes, EMA within a scene
        weight = 1.0 if n == 0 or sc_reset and f[1].props.get("_SceneChangePrev", 0) > 0 else effective_alpha
        out = f[0].copy()
        out.props["scale"], out.props["offset"], out.props["rest"] = tgt_s * weight, tgt_o * weight, 1.0 - weight
        return out

    def join(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        """Adds the window before this one, weighted with what this one leaves for it."""
        out = f[0].copy()
        rest = f[0].props["rest"]
        for key in ("scale", "offset"):
            out.props[key] = f[0].props[key] + rest * f[1].props[key]
        out.props["rest"] = rest * f[1].props["rest"]
        return out

    # The EMA without a state kept between frames: every step doubles the window of preceding frames, up to the scene
    # change, the clip start or a negligible rest, so the result does not depend on the order of the requests.
    blank = core.std.BlankClip(Y, width=16, height=16, format=vs.GRAY8, keep=True)
    ema = core.std.ModifyFrame(blank, [blank, prop_src], target)
    window = 1
    while window < Y.num_frames and (1.0 - effective_alpha) ** window > 1e-8:
        before = (ema[0] * window + ema)[:Y.num_frames]
        ema = core.std.ModifyFrame(ema, [ema, before], join)
        window *= 2

    def apply_gain(n: int, f: vs.VideoFrame) -> vs.VideoNode:
        s, o = f.props["scale"], f.props["offset"]
        # y = x * s + o, mixed with the original by strength
        return EXPR([Y], expr=[f"x {s:.8f} * {o:.8f} + {w:.8f} * x {1.0 - w:.8f} * +"])

    Y_adj = core.std.FrameEval(Y, eval=apply_gain, prop_src=ema)

    if fmt.num_planes == 1:
        return Y_adj
    U = core.std.ShufflePlanes(clip, 1, vs.GRAY)
    V = core.std.ShufflePlanes(clip, 2, vs.GRAY)
    return core.std.ShufflePlanes([Y_adj, U, V], [0, 0, 0], vs.YUV)

def AutoGainZ(
    clip: vs.VideoNode,
    gain_limit: float = 1.0,
    strength: float = 0.5,
    darken: bool = False,
    sc_threshold: float = 0.4,
    ema_alpha: float = 0.15,
    scd_thscd1: float = 400.0,
    scd_thscd2: float = 130.0,
    sc_reset: bool = True,
    tools: Optional[Mapping[str, str]] = None
) -> vs.VideoNode:
    """
    AutoGain with vszip PlaneMinMax/PlaneAverage statistics.
    """
    tools = dict(tools or {})
    tools['planestats'] = 'vszip'
    return AutoGain(clip, gain_limit, strength, darken, sc_threshold, ema_alpha, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, sc_reset=sc_reset, tools=tools)




# auto white from https://www.vapoursynth.com/doc/functions/frameeval.html
def _auto_white_std(clip: vs.VideoNode, stats: vs.VideoNode, keys: Sequence[str]) -> vs.VideoNode:
    """Gains per frame in Python, for std.Expr, which cannot read frame properties."""
    small_number = 1e-9

    def adjust(n: int, f: vs.VideoFrame) -> vs.VideoNode:
        averages = [f.props[key] for key in keys]
        corrections = [max(averages) / max(average, small_number) for average in averages]
        norm = max(averages[2], math.sqrt(sum(c * c for c in corrections) / 3), small_number)
        return core.std.Expr(clip, expr=[f"x {c / norm} *" for c in corrections])

    return core.std.FrameEval(clip, adjust, prop_src=stats)


def AutoWhite(clip: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Automatic white balance of an RGB clip: every frame gets one gain per plane, calculated from the averages of its planes.
    """
    vszip = pick_tool(tools, 'planestats', ('vszip', 'std'), lambda name: name == 'std' or hasattr(core, 'vszip')) == 'vszip'
    stats = clip
    for plane in range(3):
        if vszip:
            stats = core.vszip.PlaneAverage(stats, exclude=[-1], planes=[plane], prop=f"AutoWhite{plane}")
        else:
            stats = core.std.PlaneStats(stats, plane=plane, prop=f"AutoWhite{plane}")
    keys = [f"AutoWhite{plane}{'Avg' if vszip else 'Average'}" for plane in range(3)]

    if expr_backend(tools) == 'std':
        return _auto_white_std(clip, stats, keys)

    # the averages are read from the second clip, so the output keeps the properties of the input
    red, green, blue = (f"y.{key}" for key in keys)
    corrections = [f"{red} {green} max {blue} max {average} 1e-9 max /" for average in (red, green, blue)]
    squares = ' '.join(f"{correction} dup *" for correction in corrections)
    norm = f"{blue} {squares} + + 3 / sqrt max 1e-9 max"
    return get_expr(tools)([clip, stats], expr=[f"x {correction} {norm} / *" for correction in corrections])


def AutoWhiteZ(clip: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    AutoWhite with vszip PlaneAverage statistics.
    """
    tools = dict(tools or {})
    tools['planestats'] = 'vszip'
    return AutoWhite(clip, tools=tools)


# ToneMapping Simple
def tm(clip: vs.VideoNode, source_peak: float, desat: int = 50,lin: bool = True,show_satmask: bool = False,show_clipped: bool = False, tools: Optional[Mapping[str, str]] = None)  -> vs.VideoNode:
    c=clip
    o=c
    a=c

    source_peak=source_peak 
    LDR_nits=100     
    exposure_bias=source_peak/LDR_nits

    if (desat <  0) :
        desat=0
    if (desat >  100) :
       desat=100
    desat=desat/100

    ldr_value=(1/exposure_bias)# for example in linear light compressed (0-1 range ) hdr 1000 nits, 100nits becomes 0.1 
    tm=((1*(0.15*1+0.10*0.50)+0.20*0.02) / (1*(0.15*1+0.50)+0.20*0.30)) - 0.02/0.30
    w=((exposure_bias*(0.15*exposure_bias+0.10*0.50)+0.20*0.02)/(exposure_bias*(0.15*exposure_bias+0.50)+0.20*0.30))-0.02/0.30
    tm_ldr_value=tm * (1 / w)#value of 100 nits after the tone mapping
    ldr_value_mult=tm_ldr_value/(1/exposure_bias)#0.1 (100nits) * ldr_value_mult=tm_ldr_value
    EXPR = get_expr(tools)
    tm = EXPR(c, expr="x  {exposure_bias} * 0.15 x  {exposure_bias} * * 0.05 + * 0.004 + x  {exposure_bias} * 0.15 x  {exposure_bias} * * 0.50 + * 0.06 + / 0.02 0.30 / -  ".format(exposure_bias=exposure_bias),format=vs.RGBS)
    w=((exposure_bias*(0.15*exposure_bias+0.10*0.50)+0.20*0.02)/(exposure_bias*(0.15*exposure_bias+0.50)+0.20*0.30))-0.02/0.30
    tm = EXPR(clips=[tm,c], expr="x  1 {w}  / * ".format(exposure_bias=exposure_bias,w=w),format=vs.RGBS)
    vszip = pick_tool(tools, 'limiter', ('vszip', 'std'), lambda name: name == 'std' or hasattr(core, 'vszip')) == 'vszip'
    tm = core.vszip.Limiter(tm, [0,0,0], [1,1,1]) if vszip else core.std.Limiter(tm, 0, 1)

    if lin == True :
        #linearize the tonemapper curve under 100nits
        tm=EXPR(clips=[tm,o], expr="x {tm_ldr_value} < y {ldr_value_mult} * x ? ".format(tm_ldr_value=tm_ldr_value,ldr_value_mult=ldr_value_mult))
    

    r=core.std.ShufflePlanes(clips=[a], planes=[0], colorfamily=vs.GRAY)
    g=core.std.ShufflePlanes(clips=[a], planes=[1], colorfamily=vs.GRAY)
    b=core.std.ShufflePlanes(clips=[a], planes=[2], colorfamily=vs.GRAY)
    #luminance
    l=EXPR(clips=[r,g,b], expr="x 0.2627 *  y 0.678 * + z 0.0593 * +    ",format=vs.GRAYS)


    #value under 100nits after the tone mapping(tm_ldr_value) becomes 0, even tm_ldr_value becomes 0 and then scale all in the 0-1 range fo the mask 
    mask=EXPR(clips=[l], expr="x {ldr_value_mult} * {tm_ldr_value}  - {ldr_value_mult} /".format(ldr_value_mult=ldr_value_mult,tm_ldr_value=tm_ldr_value))
    mask = core.vszip.Limiter(mask, 0, 1) if vszip else core.std.Limiter(mask, 0, 1)


    #reduce the saturation blending with grayscale
    lrgb=core.std.ShufflePlanes(clips=[l,l,l], planes=[0,0,0], colorfamily=vs.RGB)
    asat=EXPR(clips=[a,lrgb], expr=" y {desat} * x 1 {desat} - * + ".format(tm_ldr_value=tm_ldr_value,desat=desat))
    a=core.std.MaskedMerge(a, asat, mask)


    r=core.std.ShufflePlanes(clips=[a], planes=[0], colorfamily=vs.GRAY)
    g=core.std.ShufflePlanes(clips=[a], planes=[1], colorfamily=vs.GRAY)
    b=core.std.ShufflePlanes(clips=[a], planes=[2], colorfamily=vs.GRAY)

    rl=core.std.ShufflePlanes(clips=[tm], planes=[0], colorfamily=vs.GRAY)
    gl=core.std.ShufflePlanes(clips=[tm], planes=[1], colorfamily=vs.GRAY)
    bl=core.std.ShufflePlanes(clips=[tm], planes=[2], colorfamily=vs.GRAY)
    l2=EXPR(clips=[rl,gl,bl], expr="x 0.2627 *  y 0.678 * + z 0.0593 * +    ",format=vs.GRAYS)
    nl= l2
    scale=EXPR(clips=[nl,l], expr="x y / ")
    r1=EXPR(clips=[r,scale], expr="x  y *")
    g1=EXPR(clips=[g,scale], expr="x  y *")
    b1=EXPR(clips=[b,scale], expr="x  y *")

    c=core.std.ShufflePlanes(clips=[r1,g1,b1], planes=[0,0,0], colorfamily=vs.RGB)
    c = core.vszip.Limiter(c, [0,0,0], [1,1,1]) if vszip else core.std.Limiter(c, 0, 1)

    if show_satmask == True :
        #show mask
        c=core.std.ShufflePlanes(clips=[mask,mask,mask], planes=[0,0,0], colorfamily=vs.RGB)

    if show_clipped == True :
        #show clipped
        c=EXPR(clips=[o], expr="x {ldr_value_mult} * ".format(ldr_value_mult=ldr_value_mult))
 
    return c 

def hablehdr10tosdr(clip: vs.VideoNode, source_peak: int = 1000, desat: int = 50, tFormat: Union[int, vs.PresetVideoFormat] = vs.YUV420P8, tMatrix: str = "709", tRange: str = "limited", color_loc: str = "center", f_a: float = 0.0, f_b: float = 0.75, show_satmask: bool = False,lin: bool = True,show_clipped: bool = False, tools: Optional[Mapping[str, str]] = None)  -> vs.VideoNode:
  core = vs.core
  clip=core.resize.Bicubic(clip=clip, format=vs.RGBS, filter_param_a=f_a, filter_param_b=f_b, range_in_s="limited", matrix_in_s="2020ncl", primaries_in_s="2020", primaries_s="2020", transfer_in_s="st2084", transfer_s="linear",dither_type="none", nominal_luminance=source_peak)
  clip=tm(clip=clip,source_peak=source_peak,desat=desat,show_satmask=show_satmask,lin=lin,show_clipped=show_clipped,tools=tools) 
  return _hdr10tosdr_output(clip, tFormat, tMatrix, tRange, color_loc, f_a, f_b)

def _hdr10tosdr_output(clip: vs.VideoNode, tFormat: Union[int, vs.PresetVideoFormat], tMatrix: str, tRange: str, color_loc: str, f_a: float, f_b: float) -> vs.VideoNode:
  """Converts the tone mapped linear BT.2020 RGBS clip to the target format, matrix, range and chroma location"""
  if tFormat == vs.RGBS:
    return clip
  # primaries and transfer belonging to each target matrix
  primaries, transfer = {"709": ("709", "709"), "470bg": ("470bg", "601"), "170m": ("170m", "601"), "ycgco": ("709", "709")}.get(tMatrix, ("709", "709"))
  return core.resize.Bicubic(clip=clip, format=tFormat, filter_param_a=f_a, filter_param_b=f_b, matrix_s=tMatrix, primaries_in_s="2020", primaries_s=primaries,
                             transfer_in_s="linear", transfer_s=transfer, range_s=tRange, chromaloc_s=color_loc, dither_type="ordered")
  
def tm_simple(clip: vs.VideoNode, source_peak: float, tools: Optional[Mapping[str, str]] = None)  -> vs.VideoNode:
    core = vs.core
    c=clip
    o=c
    a=c
    s=0.5
    source_peak=source_peak 
    LDR_nits=100     
    exposure_bias=source_peak/LDR_nits

    if (s <  0) :
        s=0

    #tm=((x*exposure_bias*(0.15*x*exposure_bias+0.10*0.50)+0.20*0.02) / (x*exposure_bias*(0.15*x*exposure_bias+0.50)+0.20*0.30)) - 0.02/0.30
    #w=((exposure_bias*(0.15*exposure_bias+0.10*0.50)+0.20*0.02)/(exposure_bias*(0.15*exposure_bias+0.50)+0.20*0.30))-0.02/0.30
    #tm=tm * (1 / w)
    EXPR = get_expr(tools)
    tm = EXPR(c, expr="x  {exposure_bias} * 0.15 x  {exposure_bias} * * 0.05 + * 0.004 + x  {exposure_bias} * 0.15 x  {exposure_bias} * * 0.50 + * 0.06 + / 0.02 0.30 / -  ".format(exposure_bias=exposure_bias),format=vs.RGBS)
    w=((exposure_bias*(0.15*exposure_bias+0.10*0.50)+0.20*0.02)/(exposure_bias*(0.15*exposure_bias+0.50)+0.20*0.30))-0.02/0.30
    tm = EXPR(clips=[tm,c], expr="x  1 {w}  / * ".format(exposure_bias=exposure_bias,w=w),format=vs.RGBS)
    vszip = pick_tool(tools, 'limiter', ('vszip', 'std'), lambda name: name == 'std' or hasattr(core, 'vszip')) == 'vszip'
    tm = core.vszip.Limiter(tm, [0,0,0], [1,1,1]) if vszip else core.std.Limiter(tm, 0, 1)

    r=core.std.ShufflePlanes(clips=[a], planes=[0], colorfamily=vs.GRAY)
    g=core.std.ShufflePlanes(clips=[a], planes=[1], colorfamily=vs.GRAY)
    b=core.std.ShufflePlanes(clips=[a], planes=[2], colorfamily=vs.GRAY)
    l=EXPR(clips=[r,g,b], expr="x 0.2627 *  y 0.678 * + z 0.0593 * +    ",format=vs.GRAYS)
    #l=0.2627 * R + 0.678 * G + 0.0593 * B (formula for rec2020 luminance)
    l=EXPR(clips=[l], expr="x 0 =  0.00001 x  ? ",format=vs.GRAYS)#avoid dividing by 0

    rl=core.std.ShufflePlanes(clips=[tm], planes=[0], colorfamily=vs.GRAY)
    gl=core.std.ShufflePlanes(clips=[tm], planes=[1], colorfamily=vs.GRAY)
    bl=core.std.ShufflePlanes(clips=[tm], planes=[2], colorfamily=vs.GRAY)
    l2=EXPR(clips=[rl,gl,bl], expr="x 0.2627 *  y 0.678 * + z 0.0593 * +    ",format=vs.GRAYS)

    #r1=((r/l)^s)*l2
    #g1=((g/l)^s)*l2
    #b1=((b/l)^s)*l2
    r1=EXPR(clips=[r,l,l2], expr="x  y /  {s} pow  z * ".format(s=s))
    g1=EXPR(clips=[g,l,l2], expr="x  y /  {s} pow  z * ".format(s=s))
    b1=EXPR(clips=[b,l,l2], expr="x  y /  {s} pow z *  ".format(s=s))

    r2=EXPR(clips=[r,l,l2], expr="x  y /   z * ")
    g2=EXPR(clips=[g,l,l2], expr="x  y /   z * ")
    b2=EXPR(clips=[b,l,l2], expr="x  y /  z *  ")
    mask=l2
    mask = core.vszip.Limiter(mask, 0, 1) if vszip else core.std.Limiter(mask, 0, 1)

    csat=core.std.ShufflePlanes(clips=[r1,g1,b1], planes=[0,0,0], colorfamily=vs.RGB)

    c=core.std.ShufflePlanes(clips=[r2,g2,b2], planes=[0,0,0], colorfamily=vs.RGB)
    c2=core.std.MaskedMerge(c, csat, mask)
    c=core.std.Merge(c, c2, 0.5)
    c = core.vszip.Limiter(c, [0,0,0], [1,1,1]) if vszip else core.std.Limiter(c, 0, 1)

    return c 


   
def simplehdr10tosdr(clip: vs.VideoNode, source_peak: int = 1000, tFormat: Union[int, vs.PresetVideoFormat] = vs.YUV420P8, tMatrix: str = "709", tRange: str = "limited", color_loc: str = "center", f_a: float = 0.0, f_b: float = 0.75, tools: Optional[Mapping[str, str]] = None)  -> vs.VideoNode:
  core = vs.core
  clip=core.resize.Bicubic(clip=clip, format=vs.RGBS,filter_param_a=f_a,filter_param_b=f_b, range_in_s="limited", matrix_in_s="2020ncl", primaries_in_s="2020", primaries_s="2020", transfer_in_s="st2084", transfer_s="linear",dither_type="none", nominal_luminance=source_peak)
  clip=tm_simple(clip=clip,source_peak=source_peak,tools=tools)
  return _hdr10tosdr_output(clip, tFormat, tMatrix, tRange, color_loc, f_a, f_b)
  
  
  
# Taken from muvsfunc
# Type aliases
def SmoothGrad(input: vs.VideoNode, radius: int = 9, thr: float = 0.25,
               ref: Optional[vs.VideoNode] = None, elast: float = 3.0,
               planes: Optional[Union[int, Sequence[int]]] = None, tools: Optional[Mapping[str, str]] = None,
               **limit_filter_args: Any) -> vs.VideoNode:
    '''Avisynth's SmoothGrad

    SmoothGrad smooths the low gradients or flat areas of a 16-bit clip.
    It proceeds by applying a huge blur filter and comparing the result with the input data for each pixel.
    If the difference is below the specified threshold, the filtered version is taken into account,
        otherwise the input pixel remains unchanged.

    Args:
        input: Input clip to be filtered.

        radius: (int) Size of the averaged square. Its width is radius*2-1. Range is 2-9.

        thr: (float) Threshold between reference data and filtered data, on an 8-bit scale.

        ref: Reference clip for the filter output comparison. Specify here the input clip when you cascade several SmoothGrad calls.
            When undefined, the input clip is taken as reference.

        elast: (float) To avoid artifacts, the threshold has some kind of elasticity.
            Value differences falling over this threshold are gradually attenuated, up to thr * elast > 1.

        planes: (int []) Whether to process the corresponding plane. By default, every plane will be processed.
            The unprocessed planes will be copied from the source clip, "input".

        limit_filter_args: (dict) Additional arguments passed to LimitFilter in the form of keyword arguments.

    '''
    if planes is None:
        planes = list(range(input.format.num_planes))
    elif isinstance(planes, int):
        planes = [planes]

    # process
    smooth = BoxFilter(input, radius, planes=planes, tools=tools)

    return LimitFilter(smooth, input, ref, thr, elast, planes=planes, tools=tools, **limit_filter_args)
 
def ClipRGB(clip: vs.VideoNode, min8: int = 16, max8: int = 235, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Hard-clips all RGB channels of a clip to a specified limited-range interval,
    scaled to the clip's bit depth. Useful for enforcing broadcast-safe RGB levels.

    Args:
        clip (vs.VideoNode): Input RGB clip.
        min8 (int): Lower bound of the range (in 8-bit scale). Default is 16.
        max8 (int): Upper bound of the range (in 8-bit scale). Default is 235.

    Returns:
        vs.VideoNode: RGB clip with channels clipped to the specified range.
    """
    if not clip.format.color_family == vs.RGB:
        raise ValueError("ClipRGB: input must be RGB")

    # Scale user-defined 8-bit min/max to the sample range of the clip
    if clip.format.sample_type == vs.FLOAT:
        lo, hi = min8 / 255, max8 / 255
    else:
        peak = (1 << clip.format.bits_per_sample) - 1
        lo = int(round(min8 * peak / 255))
        hi = int(round(max8 * peak / 255))

    EXPR = get_expr(tools)
    expr = f'x {lo} max {hi} min'
    return EXPR(clip, [expr] * 3)

################################################################################################################################
## Utility function: LimitFilter()
################################################################################################################################
## Similar to the AviSynth function Dither_limit_dif16() and HQDeringmod_limit_dif16().
## It acts as a post-processor, and is very useful to limit the difference of filtering while avoiding artifacts.
## Commonly used cases:
##     de-banding
##     de-ringing
##     de-noising
##     sharpening
##     combining high precision source with low precision filtering: LimitFilter(src, flt, thr=1.0, elast=2.0)
################################################################################################################################
## There are 2 implementations, default one with std.Expr, the other with std.Lut.
## The Expr version supports all mode, while the Lut version doesn't support float input and ref clip.
## Also the Lut version will truncate the filtering diff if it exceeds half the value range(128 for 8-bit, 32768 for 16-bit).
## The Lut version might be faster than Expr version in some cases, for example 8-bit input and brighten_thr != thr.
################################################################################################################################
## Algorithm for Y/R/G/B plane (for chroma, replace "thr" and "brighten_thr" with "thrc")
##     dif = flt - src
##     dif_ref = flt - ref
##     dif_abs = abs(dif_ref)
##     thr_1 = brighten_thr if (dif > 0) else thr
##     thr_2 = thr_1 * elast
##
##     if dif_abs <= thr_1:
##         final = flt
##     elif dif_abs >= thr_2:
##         final = src
##     else:
##         final = src + dif * (thr_2 - dif_abs) / (thr_2 - thr_1)
################################################################################################################################
## Basic parameters
##     flt {clip}: filtered clip, to compute the filtering diff
##         can be of YUV/RGB/Gray color family, can be of 8-16 bit integer or 16/32 bit float
##     src {clip}: source clip, to apply the filtering diff
##         must be of the same format and dimension as "flt"
##     ref {clip} (optional): reference clip, to compute the weight to be applied on filtering diff
##         must be of the same format and dimension as "flt"
##         default: None (use "src")
##     thr {float}: threshold (8-bit scale) to limit filtering diff
##         default: 1.0
##     elast {float}: elasticity of the soft threshold
##         default: 2.0
##     planes {int[]}: specify which planes to process
##         unprocessed planes will be copied from "flt"
##         default: all planes will be processed, [0,1,2] for YUV/RGB input, [0] for Gray input
################################################################################################################################
## Advanced parameters
##     brighten_thr {float}: threshold (8-bit scale) for filtering diff that brightening the image (Y/R/G/B plane)
##         set a value different from "thr" is useful to limit the overshoot/undershoot/blurring introduced in sharpening/de-ringing
##         default is the same as "thr"
##     thrc {float}: threshold (8-bit scale) for chroma (U/V/Co/Cg plane)
##         default is the same as "thr"
##     force_expr {bool}
##         - True: force to use the std.Expr implementation
##         - False: use the std.Lut implementation if available
##         default: True
################################################################################################################################
def LimitFilter(flt: vs.VideoNode, src: vs.VideoNode, ref: Optional[vs.VideoNode] = None, thr: Optional[Union[float, Sequence[float]]] = None, elast: Optional[Union[float, Sequence[float]]] = None, brighten_thr: Optional[Union[float, Sequence[float]]] = None, thrc: Optional[Union[float, Sequence[float]]] = None, force_expr: Optional[bool] = None, planes: Optional[Union[int, Sequence[int]]] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    # input clip
    if not isinstance(flt, vs.VideoNode):
        raise type_error('"flt" must be a clip!')
    if not isinstance(src, vs.VideoNode):
        raise type_error('"src" must be a clip!')
    if ref is not None and not isinstance(ref, vs.VideoNode):
        raise type_error('"ref" must be a clip!')

    # Get properties of input clip
    sFormat = flt.format
    if sFormat.id != src.format.id:
        raise value_error('"flt" and "src" must be of the same format!')
    if flt.width != src.width or flt.height != src.height:
        raise value_error('"flt" and "src" must be of the same width and height!')

    if ref is not None:
        if sFormat.id != ref.format.id:
            raise value_error('"flt" and "ref" must be of the same format!')
        if flt.width != ref.width or flt.height != ref.height:
            raise value_error('"flt" and "ref" must be of the same width and height!')

    sColorFamily = sFormat.color_family
    CheckColorFamily(sColorFamily)
    sIsYUV = sColorFamily == vs.YUV

    sSType = sFormat.sample_type
    sbitPS = sFormat.bits_per_sample
    sNumPlanes = sFormat.num_planes

    # Parameters
    if thr is None:
        thr = 1.0
    elif isinstance(thr, int) or isinstance(thr, float):
        if thr < 0:
            raise value_error('valid range of "thr" is [0, +inf)')
    else:
        raise type_error('"thr" must be an int or a float!')

    if elast is None:
        elast = 2.0
    elif isinstance(elast, int) or isinstance(elast, float):
        if elast < 1:
            raise value_error('valid range of "elast" is [1, +inf)')
    else:
        raise type_error('"elast" must be an int or a float!')

    if brighten_thr is None:
        brighten_thr = thr
    elif isinstance(brighten_thr, int) or isinstance(brighten_thr, float):
        if brighten_thr < 0:
            raise value_error('valid range of "brighten_thr" is [0, +inf)')
    else:
        raise type_error('"brighten_thr" must be an int or a float!')

    if thrc is None:
        thrc = thr
    elif isinstance(thrc, int) or isinstance(thrc, float):
        if thrc < 0:
            raise value_error('valid range of "thrc" is [0, +inf)')
    else:
        raise type_error('"thrc" must be an int or a float!')

    if force_expr is None:
        force_expr = True
    elif not isinstance(force_expr, int):
        raise type_error('"force_expr" must be a bool!')
    if ref is not None or sSType != vs.INTEGER:
        force_expr = True

    VSMaxPlaneNum = 3
    # planes
    process = [0 for i in range(VSMaxPlaneNum)]

    if planes is None:
        process = [1 for i in range(VSMaxPlaneNum)]
    elif isinstance(planes, int):
        if planes < 0 or planes >= VSMaxPlaneNum:
            raise value_error(f'valid range of "planes" is [0, {VSMaxPlaneNum})!')
        process[planes] = 1
    elif isinstance(planes, Sequence):
        for p in planes:
            if not isinstance(p, int):
                raise type_error('"planes" must be a (sequence of) int!')
            elif p < 0 or p >= VSMaxPlaneNum:
                raise value_error(f'valid range of "planes" is [0, {VSMaxPlaneNum})!')
            process[p] = 1
    else:
        raise type_error('"planes" must be a (sequence of) int!')

    # Process
    if thr <= 0 and brighten_thr <= 0:
        if sIsYUV:
            if thrc <= 0:
                return src
        else:
            return src
    if thr >= 255 and brighten_thr >= 255:
        if sIsYUV:
            if thrc >= 255:
                return flt
        else:
            return flt
    if thr >= 128 or brighten_thr >= 128:
        force_expr = True

    if force_expr: # implementation with std.Expr
        valueRange = (1 << sbitPS) - 1 if sSType == vs.INTEGER else 1
        limitExprY = _limit_filter_expr(ref is not None, thr, elast, brighten_thr, valueRange)
        limitExprC = _limit_filter_expr(ref is not None, thrc, elast, thrc, valueRange)
        expr = []
        for i in range(sNumPlanes):
            if process[i]:
                if i > 0 and (sIsYUV):
                    expr.append(limitExprC)
                else:
                    expr.append(limitExprY)
            else:
                expr.append("")
        EXPR = get_expr(tools)
        if ref is None:
            clip = EXPR([flt, src], expr)
        else:
            clip = EXPR([flt, src, ref], expr)
    else: # implementation with std.MakeDiff, std.Lut and std.MergeDiff
        from deband import _limit_diff_lut
        diff = core.std.MakeDiff(flt, src, planes=planes)
        if sIsYUV:
            if process[0]:
                diff = _limit_diff_lut(diff, thr, elast, brighten_thr, [0])
            if process[1] or process[2]:
                _planes = []
                if process[1]:
                    _planes.append(1)
                if process[2]:
                    _planes.append(2)
                diff = _limit_diff_lut(diff, thrc, elast, thrc, _planes)
        else:
            diff = _limit_diff_lut(diff, thr, elast, brighten_thr, planes)
        clip = core.std.MakeDiff(flt, diff, planes=planes)

    # Output
    return clip
################################################################################################################################


################################################################################################################################
def _limit_filter_expr(defref: bool, thr: float, elast: float, largen_thr: float, value_range: float) -> str:
    flt = " x "
    src = " y "
    ref = " z " if defref else src

    dif = f" {flt} {src} - "
    dif_ref = f" {flt} {ref} - "
    dif_abs = dif_ref + " abs "

    thr = thr * value_range / 255
    largen_thr = largen_thr * value_range / 255

    if thr <= 0 and largen_thr <= 0:
        limitExpr = f" {src} "
    elif thr >= value_range and largen_thr >= value_range:
        limitExpr = ""
    else:
        if thr <= 0:
            limitExpr = f" {src} "
        elif thr >= value_range:
            limitExpr = f" {flt} "
        elif elast <= 1:
            limitExpr = f" {dif_abs} {thr} <= {flt} {src} ? "
        else:
            thr_1 = thr
            thr_2 = thr * elast
            thr_slope = 1 / (thr_2 - thr_1)
            # final = src + dif * (thr_2 - dif_abs) / (thr_2 - thr_1)
            limitExpr = f" {src} {dif} {thr_2} {dif_abs} - * {thr_slope} * + "
            limitExpr = f" {dif_abs} {thr_1} <= {flt} {dif_abs} {thr_2} >= {src} " + limitExpr + " ? ? "

        if largen_thr != thr:
            if largen_thr <= 0:
                limitExprLargen = f" {src} "
            elif largen_thr >= value_range:
                limitExprLargen = f" {flt} "
            elif elast <= 1:
                limitExprLargen = f" {dif_abs} {largen_thr} <= {flt} {src} ? "
            else:
                thr_1 = largen_thr
                thr_2 = largen_thr * elast
                thr_slope = 1 / (thr_2 - thr_1)
                # final = src + dif * (thr_2 - dif_abs) / (thr_2 - thr_1)
                limitExprLargen = f" {src} {dif} {thr_2} {dif_abs} - * {thr_slope} * + "
                limitExprLargen = f" {dif_abs} {thr_1} <= {flt} {dif_abs} {thr_2} >= {src} " + limitExprLargen + " ? ? "
            limitExpr = f" {flt} {ref} > " + limitExprLargen + " " + limitExpr + " ? "

    return limitExpr
################################################################################################################################
  

################################################################################################################################
## Helper function: CheckColorFamily()
################################################################################################################################
def CheckColorFamily(color_family: vs.ColorFamily, valid_list: Optional[Sequence[str]] = None, invalid_list: Optional[Sequence[str]] = None) -> None:
    if valid_list is None:
        valid_list = ('RGB', 'YUV', 'GRAY')
    if invalid_list is None:
        invalid_list = ('COMPAT', 'UNDEFINED')
    # check invalid list
    for cf in invalid_list:
        if color_family == getattr(vs, cf, None):
            raise value_error(f'color family *{cf}* is not supported!')
    # check valid list
    if valid_list:
        if color_family not in [getattr(vs, cf, None) for cf in valid_list]:
            raise value_error(f'color family not supported, only {valid_list} are accepted')
################################################################################################################################

################################################################################################################################
## Frame property function: SetColorSpace()
################################################################################################################################
## Modify the color space related frame properties in the given clip.
## Detailed descriptions of these properties: http://www.vapoursynth.com/doc/apireference.html
################################################################################################################################
## Parameters
##     %Any%: for the property named "_%Any%"
##         - None: do nothing
##         - True: do nothing
##         - False: delete corresponding frame properties if exist
##         - {int}: set to this value
################################################################################################################################
def SetColorSpace(clip: vs.VideoNode, ChromaLocation: Optional[Union[bool, int]] = None, ColorRange: Optional[Union[bool, int]] = None, Primaries: Optional[Union[bool, int]] = None, Matrix: Optional[Union[bool, int]] = None, Transfer: Optional[Union[bool, int]] = None) -> vs.VideoNode:
    # input clip
    if not isinstance(clip, vs.VideoNode):
        raise type_error('"clip" must be a clip!')

    # Modify frame properties
    if ChromaLocation is None:
        pass
    elif isinstance(ChromaLocation, bool):
        if ChromaLocation is False:
            clip = core.std.RemoveFrameProps(clip, props=['_ChromaLocation'])
    elif isinstance(ChromaLocation, int):
        if ChromaLocation >= 0 and ChromaLocation <=5:
            clip = core.std.SetFrameProps(clip, **{'_ChromaLocation': ChromaLocation})
        else:
            raise value_error('valid range of "ChromaLocation" is [0, 5]!')
    else:
        raise type_error('"ChromaLocation" must be an int or a bool!')

    prop_name = '_Range' if core.core_version.release_major >= 74 else '_ColorRange'
    if ColorRange is None:
        pass
    elif isinstance(ColorRange, bool):
        if ColorRange is False:
            clip = core.std.RemoveFrameProps(clip, props=[prop_name])
    elif isinstance(ColorRange, int):
        if ColorRange >= 0 and ColorRange <=1:
            clip = core.std.SetFrameProps(clip, **{prop_name: ColorRange})
        else:
            raise value_error('valid range of "ColorRange" is [0, 1]!')
    else:
        raise type_error('"ColorRange" must be an int or a bool!')

    if Primaries is None:
        pass
    elif isinstance(Primaries, bool):
        if Primaries is False:
            clip = core.std.RemoveFrameProps(clip, props=['_Primaries'])
    elif isinstance(Primaries, int):
        clip = core.std.SetFrameProps(clip, **{'_Primaries': Primaries})
    else:
        raise type_error('"Primaries" must be an int or a bool!')

    if Matrix is None:
        pass
    elif isinstance(Matrix, bool):
        if Matrix is False:
            clip = core.std.RemoveFrameProps(clip, props=['_Matrix'])
    elif isinstance(Matrix, int):
        clip = core.std.SetFrameProps(clip, **{'_Matrix': Matrix})
    else:
        raise type_error('"Matrix" must be an int or a bool!')

    if Transfer is None:
        pass
    elif isinstance(Transfer, bool):
        if Transfer is False:
            clip = core.std.RemoveFrameProps(clip, props=['_Transfer'])
    elif isinstance(Transfer, int):
        clip = core.std.SetFrameProps(clip, **{'_Transfer': Transfer})
    else:
        raise type_error('"Transfer" must be an int or a bool!')

    # Output
    return clip
################################################################################################################################


def FixChromaticAberration(clip: vs.VideoNode, red: float = 1.0, green: float = 1.0, blue: float = 1.0, x: Optional[float] = None, y: Optional[float] = None, resizer: Optional[Callable[..., vs.VideoNode]] = None) -> vs.VideoNode:
    """
    VapourSynth port of the Avisynth FixChromaticAberration function.

    Parameters
    ----------
    clip : vs.VideoNode
        Input clip.
    red, green, blue : float
        Per-channel scale factors.
        >1.0 expands the channel outward.
        <1.0 contracts the channel inward.
    x, y : float or None
        Center point for scaling.
        Defaults to image center.
    resizer : callable or None
        Resize function. Defaults to core.resize.Lanczos.

    Returns
    -------
    vs.VideoNode
    """

    if resizer is None:
        resizer = core.resize.Lanczos

    # Ensure RGB format
    if clip.format.color_family != vs.RGB:
        c = core.resize.Bicubic(clip, format=vs.RGBS)
    else:
        c = clip

    w = c.width
    h = c.height

    if x is None:
        x = w * 0.5
    if y is None:
        y = h * 0.5

    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))

    def process_channel(scale: float) -> vs.VideoNode:
        if scale == 1.0:
            return c

        sw = round(scale * w)
        sh = round(scale * h)

        sl = round((scale - 1.0) * x)
        st = round((scale - 1.0) * y)

        if scale > 1.0:
            # Enlarge then crop
            resized = resizer(c, width=sw, height=sh)
            return core.std.CropAbs(resized, width=w, height=h, left=sl, top=st)

        # Shrink then restore canvas and resize back
        bordered = core.std.AddBorders(c, left=-sl, top=-st, right=w - sw + sl, bottom=h - sh + st)
        return resizer(bordered, width=w,height=h)

    rc = process_channel(red)
    gc = process_channel(green)
    bc = process_channel(blue)

    # Extract planes
    r = core.std.ShufflePlanes(rc, planes=0, colorfamily=vs.GRAY)
    g = core.std.ShufflePlanes(gc, planes=1, colorfamily=vs.GRAY)
    b = core.std.ShufflePlanes(bc, planes=2, colorfamily=vs.GRAY)

    # Recombine
    return core.std.ShufflePlanes(
        [r, g, b],
        planes=[0, 0, 0],
        colorfamily=vs.RGB
    )