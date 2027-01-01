from __future__ import annotations
from vapoursynth import core
import vapoursynth as vs

import math
import importlib
from functools import partial
from typing import Optional, Union, Sequence, Dict, List, Mapping

from misc import MinBlur, mt_clamp, AverageFrames
from helpers import CAS, GetPlane, cround, scale, clamp, Padding, DFTTest, get_expr, get_rg, pick_tool, zsmooth_namespace, tool_function, tool_loaded, m4, relative_expr, expr_backend, shift_clip
from color import LimitFilter

################################################################################################
###                                                                                          ###
###                       LimitedSharpenFaster MOD : function LSFmod()                       ###
###                                                                                          ###
###                                Modded Version by LaTo INV.                               ###
###                                                                                          ###
###                                  v1.9 - 05 October 2009                                  ###
###                                                                                          ###
################################################################################################
###
### +--------------+
### | DEPENDENCIES |
### +--------------+
###
### -> RGVS
### -> CAS
###
###
###
### +---------+
### | GENERAL |
### +---------+
###
### strength [int]
### --------------
### Strength of the sharpening
###
### Smode [int: 1,2,3]
### ----------------------
### Sharpen mode:
###    =1 : Range sharpening
###    =2 : Nonlinear sharpening (corrected version)
###    =3 : Contrast Adaptive Sharpening
###
### Smethod [int: 1,2,3]
### --------------------
### Sharpen method: (only used in Smode=1,2)
###    =1 : 3x3 kernel
###    =2 : Min/Max
###    =3 : Min/Max + 3x3 kernel
###
### kernel [int: 11,12,19,20]
### -------------------------
### Kernel used in Smethod=1&3
### In strength order: + 19 > 12 >> 20 > 11 -
###
###
###
### +---------+
### | SPECIAL |
### +---------+
###
### preblur [int: 0,1,2,3]
### --------------------------------
### Mode to avoid noise sharpening & ringing:
###    =-1 : No preblur
###    = 0 : MinBlur(0)
###    = 1 : MinBlur(1)
###    = 2 : MinBlur(2)
###    = 3 : DFTTest
###
### secure [bool]
### -------------
### Mode to avoid banding & oil painting (or face wax) effect of sharpening
###
### source [clip]
### -------------
### If source is defined, LSFmod doesn't sharp more a denoised clip than this source clip
### In this mode, you can safely set Lmode=0 & PP=off
###    Usage:   denoised.LSFmod(source=source)
###    Example: last.FFT3DFilter().LSFmod(source=last,Lmode=0,soft=0)
###
###
###
### +----------------------+
### | NONLINEAR SHARPENING |
### +----------------------+
###
### Szrp [int]
### ----------
### Zero Point:
###    - differences below Szrp are amplified (overdrive sharpening)
###    - differences above Szrp are reduced   (reduced sharpening)
###
### Spwr [int]
### ----------
### Power: exponent for sharpener
###
### SdmpLo [int]
### ------------
### Damp Low: reduce sharpening for small changes [0:disable]
###
### SdmpHi [int]
### ------------
### Damp High: reduce sharpening for big changes [0:disable]
###
###
###
### +----------+
### | LIMITING |
### +----------+
###
### Lmode [int: ...,0,1,2,3,4]
### --------------------------
### Limit mode:
###    <0 : Limit with repair (ex: Lmode=-1 --> repair(1), Lmode=-5 --> repair(5)...)
###    =0 : No limit
###    =1 : Limit to over/undershoot
###    =2 : Limit to over/undershoot on edges and no limit on not-edges
###    =3 : Limit to zero on edges and to over/undershoot on not-edges
###    =4 : Limit to over/undershoot on edges and to over/undershoot2 on not-edges
###
### overshoot [int]
### ---------------
### Limit for pixels that get brighter during sharpening
###
### undershoot [int]
### ----------------
### Limit for pixels that get darker during sharpening
###
### overshoot2 [int]
### ----------------
### Same as overshoot, only for Lmode=4
###
### undershoot2 [int]
### -----------------
### Same as undershoot, only for Lmode=4
###
###
###
### +-----------------+
### | POST-PROCESSING |
### +-----------------+
###
### soft [int: -2,-1,0...100]
### -------------------------
### Soft the sharpening effect (-1 = old autocalculate, -2 = new autocalculate)
###
### soothe [bool]
### -------------
###    =True  : Enable soothe temporal stabilization
###    =False : Disable soothe temporal stabilization
###
### keep [int: 0...100]
### -------------------
### Minimum percent of the original sharpening to keep (only with soothe=True)
###
###
###
### +-------+
### | EDGES |
### +-------+
###
### edgemode [int: -1,0,1,2]
### ------------------------
###    =-1 : Show edgemask
###    = 0 : Sharpening all
###    = 1 : Sharpening only edges
###    = 2 : Sharpening only not-edges
###
### edgemaskHQ [bool]
### -----------------
###    =True  : Original edgemask
###    =False : Faster edgemask
###
###
###
### +------------+
### | UPSAMPLING |
### +------------+
###
### ss_x ; ss_y [float]
### -------------------
### Supersampling factor (reduce aliasing on edges)
###
### dest_x ; dest_y [int]
### ---------------------
### Output resolution after sharpening (avoid a resizing step)
###
###
###
### +----------+
### | SETTINGS |
### +----------+
###
### defaults [string: "old" or "slow" or "fast"]
### --------------------------------------------
###    = "old"  : Reset settings to original version (output will be THE SAME AS LSF)
###    = "slow" : Enable SLOW modded version settings
###    = "fast" : Enable FAST modded version settings
###  --> /!\ [default:"fast"]
###
###
### defaults="old" :  - strength    = 100
### ----------------  - Smode       = 1
###                   - Smethod     = Smode==1?2:1
###                   - kernel      = 11
###
###                   - preblur     = -1
###                   - secure      = false
###                   - source      = undefined
###
###                   - Szrp        = 16
###                   - Spwr        = 2
###                   - SdmpLo      = strength/25
###                   - SdmpHi      = 0
###
###                   - Lmode       = 1
###                   - overshoot   = 1
###                   - undershoot  = overshoot
###                   - overshoot2  = overshoot*2
###                   - undershoot2 = overshoot2
###
###                   - soft        = 0
###                   - soothe      = false
###                   - keep        = 25
###
###                   - edgemode    = 0
###                   - edgemaskHQ  = true
###
###                   - ss_x        = Smode==1?1.50:1.25
###                   - ss_y        = ss_x
###                   - dest_x      = ox
###                   - dest_y      = oy
###
###
### defaults="slow" : - strength    = 100
### ----------------- - Smode       = 2
###                   - Smethod     = 3
###                   - kernel      = 11
###
###                   - preblur     = -1
###                   - secure      = true
###                   - source      = undefined
###
###                   - Szrp        = 16
###                   - Spwr        = 4
###                   - SdmpLo      = 4
###                   - SdmpHi      = 48
###
###                   - Lmode       = 4
###                   - overshoot   = strength/100
###                   - undershoot  = overshoot
###                   - overshoot2  = overshoot*2
###                   - undershoot2 = overshoot2
###
###                   - soft        = -2
###                   - soothe      = true
###                   - keep        = 20
###
###                   - edgemode    = 0
###                   - edgemaskHQ  = true
###
###                   - ss_x        = Smode==3?1.00:1.50
###                   - ss_y        = ss_x
###                   - dest_x      = ox
###                   - dest_y      = oy
###
###
### defaults="fast" : - strength    = 80
### ----------------- - Smode       = 3
###                   - Smethod     = 2
###                   - kernel      = 11
###
###                   - preblur     = 0
###                   - secure      = true
###                   - source      = undefined
###
###                   - Szrp        = 16
###                   - Spwr        = 4
###                   - SdmpLo      = 4
###                   - SdmpHi      = 48
###
###                   - Lmode       = 0
###                   - overshoot   = strength/100
###                   - undershoot  = overshoot
###                   - overshoot2  = overshoot*2
###                   - undershoot2 = overshoot2
###
###                   - soft        = 0
###                   - soothe      = false
###                   - keep        = 20
###
###                   - edgemode    = 0
###                   - edgemaskHQ  = false
###
###                   - ss_x        = Smode==3?1.00:1.25
###                   - ss_y        = ss_x
###                   - dest_x      = ox
###                   - dest_y      = oy
###
################################################################################################
def LSFmod(input: vs.VideoNode, strength: Optional[float] = None, Smode: Optional[int] = None, Smethod: Optional[int] = None, kernel: int = 11, preblur: Optional[int] = None, secure: Optional[bool] = None, source: Optional[vs.VideoNode] = None, Szrp: int = 16, Spwr: Optional[float] = None, SdmpLo: Optional[float] = None, SdmpHi: Optional[float] = None, Lmode: Optional[int] = None, overshoot: Optional[float] = None, undershoot: Optional[float] = None,
           overshoot2: Optional[float] = None, undershoot2: Optional[float] = None, soft: Optional[float] = None, soothe: Optional[bool] = None, keep: Optional[float] = None, edgemode: int = 0, edgemaskHQ: Optional[bool] = None, ss_x: Optional[float] = None, ss_y: Optional[float] = None, dest_x: Optional[int] = None, dest_y: Optional[int] = None, defaults: str = 'fast', cuda: bool = False,
           scd_thscd1: float = 400.0, scd_thscd2: float = 130.0, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    # cuda: True looks for a GPU DFTTest implementation (vszipcu, then dfttest2), False stays on CPU.
    if not isinstance(input, vs.VideoNode):
        raise vs.Error('LSFmod: this is not a clip')

    if input.format.color_family == vs.RGB:
        raise vs.Error('LSFmod: RGB format is not supported')

    if source is not None and (not isinstance(source, vs.VideoNode) or source.format.id != input.format.id):
        raise vs.Error("LSFmod: 'source' must be the same format as input")

    isGray = (input.format.color_family == vs.GRAY)
    isInteger = (input.format.sample_type == vs.INTEGER)

    if isInteger:
        neutral = 1 << (input.format.bits_per_sample - 1)
        peak = (1 << input.format.bits_per_sample) - 1
        factor = 1 << (input.format.bits_per_sample - 8)
    else:
        neutral = 0.0
        peak = 1.0
        factor = 255.0

    ### DEFAULTS
    try:
        num = ['old', 'slow', 'fast'].index(defaults.lower())
    except:
        raise vs.Error('LSFmod: defaults must be "old" or "slow" or "fast"')

    ox = input.width
    oy = input.height

    if strength is None:
        strength = [100, 100, 80][num]
    if Smode is None:
        Smode = [1, 2, 3][num]
    if Smethod is None:
        Smethod = [2 if Smode == 1 else 1, 3, 2][num]
    if preblur is None:
        preblur = [-1, -1, 0][num]
    if secure is None:
        secure = [False, True, True][num]
    if Spwr is None:
        Spwr = [2, 4, 4][num]
    if SdmpLo is None:
        SdmpLo = [strength // 25, 4, 4][num]
    if SdmpHi is None:
        SdmpHi = [0, 48, 48][num]
    if Lmode is None:
        Lmode = [1, 4, 0][num]
    if overshoot is None:
        overshoot = [1, strength // 100, strength // 100][num]
    if undershoot is None:
        undershoot = overshoot
    if overshoot2 is None:
        overshoot2 = overshoot * 2
    if undershoot2 is None:
        undershoot2 = overshoot2
    if soft is None:
        soft = [0, -2, 0][num]
    if soothe is None:
        soothe = [False, True, False][num]
    if keep is None:
        keep = [25, 20, 20][num]
    if edgemaskHQ is None:
        edgemaskHQ = [True, True, False][num]
    if ss_x is None:
        ss_x = [1.5 if Smode == 1 else 1.25, 1.0 if Smode == 3 else 1.5, 1.0 if Smode == 3 else 1.25][num]
    if ss_y is None:
        ss_y = ss_x
    if dest_x is None:
        dest_x = ox
    if dest_y is None:
        dest_y = oy
    if kernel == 4:
        RemoveGrain = partial(getattr(core, zsmooth_namespace(tools, 'median', ('zsmooth', 'std')) or 'std').Median)
    elif kernel in [11, 12]:
        RemoveGrain = partial(core.std.Convolution, matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1])
    elif kernel == 19:
        RemoveGrain = partial(core.std.Convolution, matrix=[1, 1, 1, 1, 0, 1, 1, 1, 1])
    elif kernel == 20:
        RemoveGrain = partial(core.std.Convolution, matrix=[1, 1, 1, 1, 1, 1, 1, 1, 1])
    else:
        RG = get_rg(tools=tools)
        RemoveGrain = partial(RG, mode=[kernel])

    if soft == -1:
        soft = math.sqrt(max((ss_x + ss_y) / 2 - 1, 0) * 100) * 10
    elif soft <= -2:
        soft = int((1 + 2 / (ss_x + ss_y)) * math.sqrt(strength))
    soft = min(soft, 100)

    xxs = cround(ox * ss_x / 8) * 8
    yys = cround(oy * ss_y / 8) * 8

    Str = strength / 100

    ### SHARP
    if ss_x > 1 or ss_y > 1:
        tmp = input.resize.Spline36(xxs, yys)
    else:
        tmp = input

    if not isGray:
        tmp_orig = tmp
        tmp = GetPlane(tmp, 0)
    EXPR = get_expr(tools)
    if preblur <= -1:
        pre = tmp
    elif preblur >= 3:
        expr = 'x {i} < {peak} x {j} > 0 {peak} x {i} - {peak} {j} {i} - / * - ? ?'.format(i=scale(16, peak), j=scale(75, peak), peak=peak)
        
        smoothed = DFTTest(tmp, cuda=cuda, tbsize=1, slocation=[0.0,4.0, 0.2,9.0, 1.0,15.0], tools=tools)
        pre = core.std.MaskedMerge(smoothed, tmp, EXPR(tmp, expr=[expr]))
    else:
        pre = MinBlur(tmp, r=preblur, tools=tools)

    dark_limit = pre.std.Minimum()
    bright_limit = pre.std.Maximum()

    if Smode < 3:
        if Smethod <= 1:
            method = RemoveGrain(pre)
        elif Smethod == 2:
            method = core.std.Merge(dark_limit, bright_limit)
        else:
            method = RemoveGrain(core.std.Merge(dark_limit, bright_limit))

        if secure:
            method = EXPR([method, pre], expr=['x y < x {i} + x y > x {i} - x ? ?'.format(i=scale(1, peak))])

        if preblur > -1:
            method = core.std.MakeDiff(tmp, core.std.MakeDiff(pre, method))

        if Smode <= 1:
            normsharp = EXPR([tmp, method], expr=[f'x x y - {Str} * +'])
        else:
            tmpScaled = EXPR(tmp, expr=[f'x {1 / factor if isInteger else factor} *'], format=tmp.format.replace(sample_type=vs.FLOAT, bits_per_sample=32))
            methodScaled = EXPR(method, expr=[f'x {1 / factor if isInteger else factor} *'], format=method.format.replace(sample_type=vs.FLOAT, bits_per_sample=32))
            # SdmpHi 0 disables the damping of big changes
            damp_high = f'1 {(Szrp / SdmpHi) ** 4} + 1 x y - abs {SdmpHi} / 4 pow + / *' if SdmpHi != 0 else ''
            expr = f'x y = x x x y - abs {Szrp} / {1 / Spwr} pow {Szrp} * {Str} * x y - dup abs / * x y - dup * {Szrp * Szrp} {SdmpLo} + * x y - dup * {SdmpLo} + {Szrp * Szrp} * / * {damp_high} + ? {factor if isInteger else 1 / factor} *'
            normsharp = EXPR([tmpScaled, methodScaled], expr=[expr], format=tmp.format)
    else:
        normsharp = CAS(pre, sharpness=min(Str, 1))

        if secure:
            normsharp = EXPR([normsharp, pre], expr=['x y < x {i} + x y > x {i} - x ? ?'.format(i=scale(1, peak))])

        if preblur > -1:
            normsharp = core.std.MakeDiff(tmp, core.std.MakeDiff(pre, normsharp))

    ### LIMIT
    normal = mt_clamp(normsharp, bright_limit, dark_limit, scale(overshoot, peak), scale(undershoot, peak), tools=tools)
    second = mt_clamp(normsharp, bright_limit, dark_limit, scale(overshoot2, peak), scale(undershoot2, peak), tools=tools)
    zero = mt_clamp(normsharp, bright_limit, dark_limit, 0, 0, tools=tools)

    if edgemaskHQ:
        edge = tmp.std.Sobel(scale=2)
    else:
        edge = EXPR([tmp.std.Maximum(), tmp.std.Minimum()], expr=['x y -'])
    edge = EXPR(edge, expr=[f'x {1 / factor if isInteger else factor} * {128 if edgemaskHQ else 32} / 0.86 pow 255 * {factor if isInteger else 1 / factor} *'])

    if Lmode < 0:
      limit1 = tool_function(tools, 'rg', 'Repair')(normsharp, tmp, mode=[abs(Lmode)])
    elif Lmode == 0:
        limit1 = normsharp
    elif Lmode == 1:
        limit1 = normal
    elif Lmode == 2:
        limit1 = core.std.MaskedMerge(normsharp, normal, edge.std.Inflate())
    elif Lmode == 3:
        limit1 = core.std.MaskedMerge(normal, zero, edge.std.Inflate())
    else:
        limit1 = core.std.MaskedMerge(second, normal, edge.std.Inflate())

    if edgemode <= 0:
        limit2 = limit1
    elif edgemode == 1:
        limit2 = core.std.MaskedMerge(tmp, limit1, edge.std.Inflate().std.Inflate().std.Convolution(matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1]))
    else:
        limit2 = core.std.MaskedMerge(limit1, tmp, edge.std.Inflate().std.Inflate().std.Convolution(matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1]))

    ### SOFT
    if soft == 0:
        PP1 = limit2
    else:
        sharpdiff = core.std.MakeDiff(tmp, limit2)
        sharpdiff = EXPR([sharpdiff, sharpdiff.std.Convolution(matrix=[1, 1, 1, 1, 0, 1, 1, 1, 1])], expr=[f'x {neutral} - abs y {neutral} - abs > y {soft} * x {100 - soft} * + 100 / x ?'])
        PP1 = core.std.MakeDiff(tmp, sharpdiff)

    ### SOOTHE
    if soothe:
        diff = core.std.MakeDiff(tmp, PP1)
        diff = EXPR([diff, AverageFrames(diff, weights=[1] * 3, scenechange=32 / 255, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)],
                             expr=[f'x {neutral} - y {neutral} - * 0 < x {neutral} - 100 / {keep} * {neutral} + x {neutral} - abs y {neutral} - abs > x {keep} * y {100 - keep} * + 100 / x ? ?'])
        PP2 = core.std.MakeDiff(tmp, diff)
    else:
        PP2 = PP1

    ### OUTPUT
    if dest_x != ox or dest_y != oy:
        if not isGray:
            PP2 = core.std.ShufflePlanes([PP2, tmp_orig], planes=[0, 1, 2], colorfamily=input.format.color_family)
        out = PP2.resize.Spline36(dest_x, dest_y)
    elif ss_x > 1 or ss_y > 1:
        out = PP2.resize.Spline36(dest_x, dest_y)
        if not isGray:
            out = core.std.ShufflePlanes([out, input], planes=[0, 1, 2], colorfamily=input.format.color_family)
    elif not isGray:
        out = core.std.ShufflePlanes([PP2, input], planes=[0, 1, 2], colorfamily=input.format.color_family)
    else:
        out = PP2

    if edgemode <= -1:
        return edge.resize.Spline36(dest_x, dest_y, format=input.format)
    elif source is not None:
        if dest_x != ox or dest_y != oy:
            src = source.resize.Spline36(dest_x, dest_y)
            In = input.resize.Spline36(dest_x, dest_y)
        else:
            src = source
            In = input

        shrpD = core.std.MakeDiff(In, out, planes=[0])
        expr = f'x {neutral} - abs y {neutral} - abs < x y ?'
        shrpL = EXPR([tool_function(tools, 'rg', 'Repair')(shrpD, core.std.MakeDiff(In, src, planes=[0]), mode=[1] if isGray else [1, 0]), shrpD], expr=[expr] if isGray else [expr, ''])
        return core.std.MakeDiff(In, shrpL, planes=[0])
    else:
        return out


def FineSharp(clip: vs.VideoNode, mode: int = 1, sstr: float = 2.5, cstr: Optional[float] = None, xstr: int = 0, lstr: float = 1.5, pstr: float = 1.28, ldmp: Optional[float] = None, hdmp: float = 0.01, rep: int = 12, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Original author: Didée (https://forum.doom9.org/showthread.php?t=166082)
    Small and relatively fast realtime-sharpening function, for 1080p,
    or after scaling 720p → 1080p during playback.
    (to make 720p look more like being 1080p)
    It's a generic sharpener. Only for good quality sources!
    (If the source is crap, FineSharp will happily sharpen the crap) :)
    Noise/grain will be enhanced, too. The method is GENERIC.

    Modus operandi: A basic nonlinear sharpening method is performed,
    then the *blurred* sharp-difference gets subtracted again.
    
    Args:
        mode  (int)  - 1 to 3, weakest to strongest. When negative -1 to -3,
                       a broader kernel for equalisation is used. 0 skips the pre-blur,
                       so the non-linear sharpening does nothing and only XSharpen remains.
        sstr (float) - strength of sharpening.
        cstr (float) - strength of equalisation (recommended 0.5 to 1.25)
        xstr (float) - strength of XSharpen-style final sharpening, 0.0 to 1.0.
                       (but, better don't go beyond 0.25...)
        lstr (float) - modifier for non-linear sharpening.
        pstr (float) - exponent for non-linear sharpening.
        ldmp (float) - "low damp", to not over-enhance very small differences.
                       (noise coming out of flat areas)
        hdmp (float) - "high damp", this damping term has a larger effect than ldmp
                        when the sharp-difference is larger than 1, vice versa.
        rep   (int)  - repair mode used in final sharpening, recommended modes are 1/12/13.
    """

    color = clip.format.color_family
    bd = clip.format.bits_per_sample
    isFLOAT = clip.format.sample_type == vs.FLOAT
    mid = 0 if isFLOAT else 1 << (bd - 1)
    i = 0.00392 if isFLOAT else 1 << (bd - 8)
    xy = 'x y - {} /'.format(i) if bd != 8 else 'x y -'
    has_zsmooth = zsmooth_namespace(tools, 'median', ('zsmooth', 'std'))
    R = tool_function(tools, 'rg', 'Repair', ('zsmooth', 'rgsf', 'rgvs') if isFLOAT else ('zsmooth', 'rgvs'))
    mat1 = [1, 2, 1, 2, 4, 2, 1, 2, 1]
    mat2 = [1, 1, 1, 1, 1, 1, 1, 1, 1]
    
    if not isinstance(clip, vs.VideoNode):
        raise TypeError("FineSharp: This is not a clip!")

    if cstr is None:
        cstr = spline(min(max(sstr, 0), 255), {0: 0, 0.5: 0.1, 1: 0.6, 2: 0.9, 2.5: 1, 3: 1.1, 3.5: 1.15, 4: 1.2, 8: 1.25, 255: 1.5})
        if mode <= 0:
            cstr **= 0.8

    if ldmp is None:
        ldmp = sstr

    sstr = max(sstr, 0)
    cstr = max(cstr, 0)
    xstr = min(max(xstr, 0), 1)
    ldmp = max(ldmp, 0)
    hdmp = max(hdmp, 0)

    if sstr < 0.01 and cstr < 0.01 and xstr < 0.01:
        return clip

    tmp = core.std.ShufflePlanes(clip, [0], vs.GRAY) if color in [vs.YUV] else clip
    EXPR = get_expr(tools)
    if mode == 0:
        # like the AviSynth original: no pre-blur, so only the equalisation and XSharpen stages change the clip
        c2 = tmp
    elif abs(mode) == 1:
        c2 = getattr(core.std.Convolution(tmp, matrix=mat1), has_zsmooth).Median() if has_zsmooth else core.std.Convolution(tmp, matrix=mat1).std.Median()
    else:
        c2 = getattr(core, has_zsmooth).Median(tmp).std.Convolution(matrix=mat1) if has_zsmooth else core.std.Median(tmp).std.Convolution(matrix=mat1)
    if abs(mode) == 3:
        c2 = getattr(c2, has_zsmooth).Median() if has_zsmooth else c2.std.Median()
    
    shrp = tmp
    if sstr >= 0.01:
        expr = 'x y = x dup {} dup dup dup abs {} / {} pow swap3 abs {} + / swap dup * dup {} + / * * {} * + ?'
        shrp = EXPR([tmp, c2], [expr.format(xy, lstr, 1/pstr, hdmp, ldmp, sstr*i)])

        if cstr >= 0.01:
            diff = core.std.MakeDiff(shrp, tmp)
            if cstr != 1:
                expr = 'x {} *'.format(cstr) if isFLOAT else 'x {} - {} * {} +'.format(mid, cstr, mid)
                diff = EXPR([diff], [expr])
            diff = core.std.Convolution(diff, matrix=mat1) if mode > 0 else core.std.Convolution(diff, matrix=mat2)
            shrp = core.std.MakeDiff(shrp, diff)

    if xstr >= 0.01:
        xyshrp = EXPR([shrp, core.std.Convolution(shrp, matrix=mat2)], ['x dup y - 9.69 * +'])
        rpshrp = R(xyshrp, shrp, [rep])
        shrp = core.std.Merge(shrp, rpshrp, [xstr])

    return core.std.ShufflePlanes([shrp, clip], [0, 1, 2], color) if color in [vs.YUV] else shrp

def DetailSharpen(clip: vs.VideoNode, z: int = 4, sstr: float = 1.5, power: int = 4, ldmp: int = 1, mode: int = 1, med: bool = False, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    From: https://forum.doom9.org/showthread.php?t=163598
    Didée: Wanna some sharpening that causes no haloing, without any edge masking?
    
    Args:
        z     (float) - zero point.
        sstr  (float) - strength of non-linear sharpening.
        power (float) - exponent of non-linear sharpening.
        ldmp  (float) - "low damp", to not over-enhance very small differences.
        mode   (int)  - 0: gaussian kernel 1: box kernel
        med   (bool)  - When True, median is used to achieve stronger sharpening.
        
    Examples:
        DetailSharpen() # Original DetailSharpen by Didée.
        DetailSharpen(power=1.5, mode=0, med=True) # Mini-SeeSaw...just without See, and without Saw.
    """
    
    ldmp = max(ldmp, 0)
    bd = clip.format.bits_per_sample
    isFLOAT = clip.format.sample_type == vs.FLOAT
    i = 0.00392 if isFLOAT else 1 << (bd - 8)
    xy = 'x y - {} /'.format(i) if bd != 8 else 'x y -'
    color = clip.format.color_family
    
    if not isinstance(clip, vs.VideoNode):
        raise TypeError("DetailSharpen: This is not a clip!")

    tmp = core.std.ShufflePlanes(clip, [0], vs.GRAY) if color in [vs.YUV] else clip

    if mode == 1:
        blur = core.std.Convolution(tmp, matrix=[1, 1, 1, 1, 1, 1, 1, 1, 1])
    else:
        blur = core.std.Convolution(tmp, matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1])
    if med:
        blur = getattr(blur, zsmooth_namespace(tools, 'median', ('zsmooth', 'std')) or 'std').Median()

    expr = 'x y = x dup {} dup dup abs {} / {} pow swap2 abs {} + / * {} * + ?'
    EXPR = get_expr(tools)
    tmp = EXPR([tmp, blur], [expr.format(xy, z, 1/power, ldmp, sstr*z*i)])

    return core.std.ShufflePlanes([tmp, clip], [0, 1, 2], color) if color in [vs.YUV] else tmp

def psharpen(clip: vs.VideoNode, strength: int = 25, threshold: int = 75, ss_x: float = 1.0, ss_y: float = 1.0, dest_x: Optional[int] = None, dest_y: Optional[int] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """From http://forum.doom9.org/showpost.php?p=683344&postcount=28

    Sharpening function similar to LimitedSharpenFaster.

    Args:
        clip (clip): Input clip.
        strength (int): Strength of the sharpening.
        threshold (int): Controls "how much" to be sharpened.
        ss_x (float): Supersampling factor (reduce aliasing on edges).
        ss_y (float): Supersampling factor (reduce aliasing on edges).
        dest_x (int): Output resolution after sharpening.
        dest_y (int): Output resolution after sharpening.
    """

    src = clip

    if dest_x is None:
        dest_x = src.width
    if dest_y is None:
        dest_y = src.height

    strength = clamp(0, strength, 100) / 100.0
    threshold = clamp(0, threshold, 100) / 100.0

    if ss_x < 1.0:
        ss_x = 1.0
    if ss_y < 1.0:
        ss_y = 1.0

    if ss_x != 1.0 or ss_y != 1.0:
        clip = core.resize.Lanczos(clip, width=m4(src.width * ss_x), height=m4(src.height * ss_y))

    resz = clip

    # YUV: luma only, RGB: all planes
    if src.format.color_family == vs.YUV:
        clip = core.std.ShufflePlanes(clips=clip, planes=[0], colorfamily=vs.GRAY)

    max_ = core.std.Maximum(clip)
    min_ = core.std.Minimum(clip)
    EXPR = get_expr(tools)
    nmax = EXPR([max_, min_], ["x y -"])
    nval = EXPR([clip, min_], ["x y -"])

    denom = 1.0 - (1.0 - threshold) * (1.0 - strength)
    # strength 0 with threshold 0 uses the limit 1 of strength 0 (no sharpening)
    expr0 = threshold * (1.0 - strength) / denom if denom != 0 else 1.0
    epsilon = 0.000000000000001
    scl = (1 << clip.format.bits_per_sample) // 256
    x = f"x {scl} /" if scl != 1 else "x"
    y = f"y {scl} /" if scl != 1 else "y"

    expr = (
        f"{x} {y} {epsilon} + / 2 * 1 - abs {expr0} < {strength} 1 = {x} {y} 2 / = 0 {y} 2 / ? "
        f"{x} {y} {epsilon} + / 2 * 1 - abs 1 {strength} - / ? {x} {y} {epsilon} + / 2 * 1 - abs 1 {threshold} - "
        f"* {threshold} + ? {x} {y} 2 / > 1 -1 ? * 1 + {y} * 2 / {scl} *"
    )

    nval = EXPR([nval, nmax], [expr])

    clip = EXPR([nval, min_], ["x y +"])

    if src.format.color_family == vs.YUV:
        clip = core.std.ShufflePlanes(
            clips=[clip, resz], planes=[0, 1, 2], colorfamily=src.format.color_family
        )

    if ss_x != 1.0 or ss_y != 1.0 or dest_x != src.width or dest_y != src.height:
        clip = core.resize.Lanczos(clip, width=dest_x, height=dest_y)

    return clip



########################### HELPER

def spline(x: float, coordinates: Dict[float, float]) -> float:
    def get_matrix(px: Sequence[float], py: Sequence[float], l: int) -> List[List[float]]:
        matrix = []
        matrix.append([(i == 0) * 1.0 for i in range(l + 1)])
        for i in range(1, l - 1):
            p: List[float] = [0 for t in range(l + 1)]
            p[i - 1] = px[i] - px[i - 1]
            p[i] = 2 * (px[i + 1] - px[i - 1])
            p[i + 1] = px[i + 1] - px[i]
            p[l] = 6 * (((py[i + 1] - py[i]) / p[i + 1]) - (py[i] - py[i - 1]) / p[i - 1])
            matrix.append(p)
        matrix.append([(i == l - 1) * 1.0 for i in range(l + 1)])
        return matrix
    def equation(matrix: List[List[float]], dim: int) -> None:
        for i in range(dim):
            num = matrix[i][i]
            for j in range(dim + 1):
                matrix[i][j] /= num
            for j in range(dim):
                if i != j:
                    a = matrix[j][i]
                    for k in range(i, dim + 1):
                        matrix[j][k] -= a * matrix[i][k]
    if not isinstance(coordinates, dict):
        raise TypeError("coordinates must be a dict")
    length = len(coordinates)
    if length < 3:
        raise ValueError("coordinates require at least three pairs")
    px = [key for key in coordinates.keys()]
    py = [val for val in coordinates.values()]
    matrix = get_matrix(px, py, length)
    equation(matrix, length)
    for i in range(length + 1):
        if x >= px[i] and x <= px[i + 1]:
            break
    j = i + 1
    h = px[j] - px[i]
    s = matrix[j][length] * (x - px[i]) ** 3
    s -= matrix[i][length] * (x - px[j]) ** 3
    s /= 6 * h
    s += (py[j] / h - h * matrix[j][length] / 6) * (x - px[i])
    s -= (py[i] / h - h * matrix[i][length] / 6) * (x - px[j])
    
    return s
    
def ContraSharpening(
    denoised: vs.VideoNode, original: vs.VideoNode, radius: Optional[int] = None, rep: int = 1,
    planes: Optional[Union[int, Sequence[int]]] = None, tools: Optional[Mapping[str, str]] = None
) -> vs.VideoNode:
    '''
    contra-sharpening: sharpen the denoised clip, but don't add more to any pixel than what was removed previously.

    Parameters:
        denoised: Denoised clip to sharpen.

        original: Original clip before denoising.

        radius: Spatial radius for contra-sharpening. None means 1 -- degrain.TemporalDegrain2
            passes None whenever extraSharp is off, which is the default.

        rep: Mode of repair to limit the difference.

        planes: Specifies which planes will be processed. Any unprocessed planes will be simply copied.
            By default only luma plane will be processed for non-RGB formats.
    '''
    if not (isinstance(denoised, vs.VideoNode) and isinstance(original, vs.VideoNode)):
        raise vs.Error('ContraSharpening: this is not a clip')

    if denoised.format.id != original.format.id:
        raise vs.Error('ContraSharpening: clips must have the same format')

    if radius is None:
        radius = 1

    neutral = 1 << (denoised.format.bits_per_sample - 1) if denoised.format.sample_type == vs.INTEGER else 0

    plane_range = range(denoised.format.num_planes)

    if planes is None:
        planes = [0] if denoised.format.color_family != vs.RGB else [0, 1, 2]
    elif isinstance(planes, int):
        planes = [planes]

    pad = 2 if radius < 3 else 4
    denoised = Padding(denoised, pad, pad, pad, pad)
    original = Padding(original, pad, pad, pad, pad)

    matrix1 = [1, 2, 1, 2, 4, 2, 1, 2, 1]
    matrix2 = [1, 1, 1, 1, 1, 1, 1, 1, 1]

    # damp down remaining spots of the denoised clip
    s = MinBlur(denoised, radius, planes, tools=tools)
    # the difference achieved by the denoising
    allD = core.std.MakeDiff(original, denoised, planes=planes)

    RG11 = s.std.Convolution(matrix=matrix1, planes=planes)
    if radius >= 2:
        RG11 = RG11.std.Convolution(matrix=matrix2, planes=planes)
    if radius >= 3:
        RG11 = RG11.std.Convolution(matrix=matrix2, planes=planes)

    # the difference of a simple kernel blur
    ssD = core.std.MakeDiff(s, RG11, planes=planes)
    # limit the difference to the max of what the denoising removed locally
    ssDD = tool_function(tools, 'rg', 'Repair')(ssD, allD, mode=[rep if i in planes else 0 for i in plane_range])
    # abs(diff) after limiting may not be bigger than before
    EXPR = get_expr(tools)
    ssDD = EXPR([ssDD, ssD], expr=[f'x {neutral} - abs y {neutral} - abs < x y ?' if i in planes else '' for i in plane_range])
    # apply the limited difference (sharpening is just inverse blurring)
    last = core.std.MergeDiff(denoised, ssDD, planes=planes)
    return last.std.Crop(pad, pad, pad, pad)
   
    
def UnsharpMask(clip: vs.VideoNode, strength: int = 64, radius: int = 3, threshold: int = 8, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Unsharp masking for sharpening a clip.
    It's a sharpening method based on subtracting a blurred version of an image from the original and boosting the difference.

    Threshold is specified in 8-bit scale and automatically scaled to the clip's bit depth.
    
    Parameters:
    clip (vs.VideoNode): Input clip to be sharpened.
    strength (int): Sharpening strength (0–128), default 64.
    radius (int): Radius for the blur filter, default 3.
    threshold (int): Minimum difference to apply sharpening (8-bit scale), default 8.

    Returns:
    vs.VideoNode: Sharpened video clip.
    """

    # Choose Expr function: prefer akarin.Expr if available for faster execution
    expr_func = get_expr(tools)

    # Validate input parameters to avoid invalid or dangerous values
    if strength < 0 or strength > 128:
        raise ValueError("UnsharpMask: strength must be between 0 and 128.")
    if radius < 1:
        raise ValueError("UnsharpMask: radius must be at least 1.")
    if threshold < 0:
        raise ValueError("UnsharpMask: threshold must be non-negative.")
    
    # Calculate maximum pixel value for the clip's bit depth (e.g., 255 for 8-bit, 1023 for 10-bit)
    maxvalue = (1 << clip.format.bits_per_sample) - 1

    # Adjust threshold from 8-bit range to native bit depth (0-1 for float)
    threshold = threshold * maxvalue // 255 if clip.format.sample_type == vs.INTEGER else threshold / 255

    # RGB has no luma plane: every plane is sharpened
    num_sharpened = 3 if clip.format.color_family == vs.RGB else 1

    # Precompute strength factor for later use in the expression
    strength = strength / 128

    # Create a blurred version of the clip using a fast box blur
    
    blurclip = tool_function(tools, 'boxblur', 'BoxBlur')(clip, hradius=radius, vradius=radius, planes=list(range(num_sharpened)))

    # Define the sharpening expression:
    # - If the absolute difference between original and blurred pixel exceeds threshold,
    #   boost the difference scaled by strength and add to original.
    # - Otherwise, leave pixel unchanged.
    main_expr = f'x y - abs {threshold} > x y - {strength} * x + x ?'
    
    # Prepare expressions for each plane:
    # - Apply sharpening only on luma (Y plane), or on all planes of RGB
    # - Pass chroma (Cb and Cr) planes through unchanged
    expressions = [main_expr] * num_sharpened + [""] * (clip.format.num_planes - num_sharpened)
    
    # Apply the sharpening expression using the selected Expr function
    return expr_func(clips=[clip, blurclip], expr=expressions)


# RCAS from AMD FidelityFX FSR 1 (MIT, Copyright (C) 2023 Advanced Micro Devices, Inc.), following RdenBlaauwen/RCAS-for-ReShade
def _rpn_fold(op: str, terms: Sequence[str]) -> str:
    out = terms[0]
    for term in terms[1:]:
        out += f' {term} {op}'
    return out


def _rcas_expr(peak: float, sharpness: float, limit: float, denoise: bool) -> str:
    b, d, f, h, e = 'x[0,-1]', 'x[-1,0]', 'x[1,0]', 'x[0,1]', 'x'
    mn = _rpn_fold('min', (b, d, f, h))
    mx = _rpn_fold('max', (b, d, f, h))
    ring = f'{b} {d} + {f} + {h} +'
    # lobe weight that keeps the ring minimum above 0 and the ring maximum below peak
    hit_min = f'{mn} {mx} 4 * 1e-5 max /'
    hit_max = f'{peak!r} {mx} - {mn} 4 * {4.0 * peak!r} - -1e-5 min /'
    lobe = f'{hit_min} -1 * {hit_max} max 0 min {-limit!r} max {sharpness!r} *'
    if denoise:
        # 1 - 0.5 * |mean(ring) - centre| / range: less sharpening where the centre looks like noise
        rng = f'{mx} {e} max {mn} {e} min - 1e-6 max'
        lobe = f'{lobe} {ring} 0.25 * {e} - abs {rng} / 0 max 1 min -0.5 * 1 + *'
    return f'{ring} {lobe} * {e} + {lobe} 4 * 1 + /'


def RCAS(clip: vs.VideoNode, sharpness: float = 0.6, limit: float = 0.1875, denoise: bool = True,
         tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """RCAS (robust contrast adaptive sharpening, AMD FidelityFX FSR 1) on the luma plane.

    Cross-shaped 5-tap filter whose negative lobe is solved per pixel so that the ring does not clip, then scaled by sharpness.

    Parameters:
    clip (vs.VideoNode): YUV or GRAY, 8-16 bit integer or 32 bit float; chroma is copied.
    sharpness (float): Sharpening strength, 0.0 (off) to 1.0, default 0.6.
    limit (float): Largest negative lobe weight, 0.0 to 0.1875 (AMD's value), default 0.1875; lower values sharpen less at strong edges.
    denoise (bool): Reduce sharpening where the centre pixel stands out from its ring like noise (AMD's RCAS_DENOISE), default True.
    tools (Mapping[str, str]): Backend choice, family 'expr'.

    Returns:
    vs.VideoNode: Sharpened clip in the input format.
    """
    fmt = clip.format
    if fmt is None or fmt.color_family not in (vs.YUV, vs.GRAY):
        raise vs.Error('RCAS: only constant YUV or GRAY input is supported')
    if fmt.sample_type == vs.FLOAT and fmt.bits_per_sample != 32:
        raise vs.Error('RCAS: half float is not supported')
    if not 0.0 <= sharpness <= 1.0:
        raise vs.Error('RCAS: sharpness must be between 0.0 and 1.0')
    if not 0.0 <= limit <= 0.1875:
        raise vs.Error('RCAS: limit must be between 0.0 and 0.1875')
    peak = 1.0 if fmt.sample_type == vs.FLOAT else float((1 << fmt.bits_per_sample) - 1)
    expr = _rcas_expr(peak, float(sharpness), float(limit), denoise)
    return relative_expr(clip, [expr] + [''] * (fmt.num_planes - 1), tools=tools)

# aWarpSharp2 emulation on top of vapoursynth-awarp: ASobel and ABlur of the warp plugin rebuilt with Expr
class _MaskOps:
    """Warp plugin arithmetic as one relative-pixel expression (akarin, cranexpr) or, for std.Expr (no floor), as rounded shifted clips."""

    def __init__(self, clip: vs.VideoNode, tools: Optional[Mapping[str, str]]):
        self.clip = clip
        self.tools = tools
        self.std = expr_backend(tools) == 'std'

    def px(self, dx: int, dy: int) -> Union[str, vs.VideoNode]:
        if self.std:
            return self.clip if (dx, dy) == (0, 0) else shift_clip(self.clip, dx, dy)
        return f'x[{dx},{dy}]'

    def avg(self, a: Union[str, vs.VideoNode], b: Union[str, vs.VideoNode]) -> Union[str, vs.VideoNode]:
        if self.std:
            return core.std.Expr([a, b], 'x y + 2 / 0.25 +')
        return f'{a} {b} + 1 + 2 / floor'

    def op(self, template: str, a: Union[str, vs.VideoNode], b: Union[str, vs.VideoNode]) -> Union[str, vs.VideoNode]:
        if self.std:
            return core.std.Expr([a, b], template.format(a='x', b='y'))
        return template.format(a=a, b=b)

    def result(self, value: Union[str, vs.VideoNode]) -> vs.VideoNode:
        return value if self.std else relative_expr(self.clip, value, tools=self.tools)


def _asobel(clip: vs.VideoNode, thresh: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Edge mask like warp.ASobel: averaged Sobel differences, amplified and capped at thresh (8-bit scale)."""
    bits = clip.format.bits_per_sample
    peak = (1 << bits) - 1
    cap = min(thresh << (bits - 8), peak)
    o = _MaskOps(clip, tools)
    up = o.avg(o.px(0, -1), o.avg(o.px(-1, -1), o.px(1, -1)))
    down = o.avg(o.px(0, 1), o.avg(o.px(-1, 1), o.px(1, 1)))
    left = o.avg(o.px(-1, 0), o.avg(o.px(-1, 1), o.px(-1, -1)))
    right = o.avg(o.px(1, 0), o.avg(o.px(1, 1), o.px(1, -1)))
    v = o.op('{a} {b} - abs', up, down)
    h = o.op('{a} {b} - abs', left, right)
    # min(min(2a, peak) + a, peak) of the plugin equals min(3a, peak)
    amplify = '{a} {b} + P min {a} {b} max + P min 3 * P min 2 * P min C min'
    mask = o.result(o.op(amplify.replace('P', str(peak)).replace('C', str(cap)), v, h))
    if mask.width < 3 or mask.height < 3:
        return mask
    # the plugin copies the second row/column into the border instead of computing it
    inner = core.std.Crop(mask, 1, 1, 1, 1)
    rows = core.std.StackHorizontal([core.std.Crop(inner, right=inner.width - 1), inner, core.std.Crop(inner, left=inner.width - 1)])
    return core.std.StackVertical([core.std.Crop(rows, bottom=rows.height - 1), rows, core.std.Crop(rows, top=rows.height - 1)])


def _ablur_pass(clip: vs.VideoNode, type: int, horizontal: bool, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """One direction of warp.ABlur: the 13-tap (type 0) or 5-tap (type 1) cascade of rounded means."""
    o = _MaskOps(clip, tools)

    def px(k: int) -> Union[str, vs.VideoNode]:
        return o.px(k, 0) if horizontal else o.px(0, k)
    if type == 1:
        a = o.avg(o.avg(o.avg(px(-2), px(2)), px(0)), px(0))
        return o.result(o.avg(a, o.avg(px(-1), px(1))))
    pairs = {k: o.avg(px(-k), px(k)) for k in range(1, 7)}
    avg012 = o.avg(px(0), o.avg(pairs[1], pairs[2]))
    avg3456 = o.avg(o.avg(pairs[3], pairs[4]), o.avg(pairs[5], pairs[6]))
    return o.result(o.avg(avg012, o.avg(avg012, avg3456)))


def _ablur(clip: vs.VideoNode, passes: int, type: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Mask blur like warp.ABlur: passes of a horizontal and a vertical blur."""
    for _ in range(passes):
        clip = _ablur_pass(_ablur_pass(clip, type, True, tools), type, False, tools)
    return clip


def _awarpsharp2_mt(clip: vs.VideoNode, thresh: int, blur: int, type: int, depth: Union[int, list[int]], chroma: int,
                    planes: list[int] | None) -> vs.VideoNode:
    '''The arguments of warp.AWarpSharp2 on awarpsharpmt.aWarpSharp2 (same 8-bit output as the warp plugin).

    warp: depth per plane (a missing chroma depth is the luma depth / 2, rounded towards 0, the last one repeats),
    chroma 0 = warp U/V along the luma mask, 1 = with their own masks, planes = the processed planes.
    awarpsharpmt: one depthC for U and V, chroma 2 = copy U/V, 3/4 = own masks / luma mask, 5/6 = the same without luma.
    '''
    is_gray = clip.format.num_planes == 1
    if planes is None:
        planes = [0] if is_gray else [0, 1, 2]
    depth = [depth] if isinstance(depth, int) else list(depth)
    if len(depth) < 2:
        depth.append(int(depth[0] / 2))
    if len(depth) < 3:
        depth.append(depth[1])
    luma = 0 in planes
    uv = [] if is_gray else [p for p in (1, 2) if p in planes]
    if not luma and not uv:
        return clip
    if not uv:
        mode = 2
    elif chroma == 0:
        mode = 4 if luma else 6
    else:
        mode = 3 if luma else 5

    def run(depth_c: int) -> vs.VideoNode:
        return core.awarpsharpmt.aWarpSharp2(clip, thresh=thresh, blur=blur, type=type, depth=depth[0], chroma=mode,
                                             depthC=depth_c)

    out = run(depth[1])
    if is_gray:
        return out
    out_v = run(depth[2]) if 2 in uv and depth[2] != depth[1] else out
    if uv != [1, 2] or out_v is not out:
        out = core.std.ShufflePlanes([out, out if 1 in uv else clip, out_v if 2 in uv else clip], [0, 1, 2],
                                     clip.format.color_family)
    return out


def AWarpSharp2(
    clip: vs.VideoNode,
    thresh: int = 128,
    blur: int = 2,
    type: int = 0,
    depth: Union[int, list[int]] = [16, 8, 8],
    chroma: int = 0,
    planes: list[int] | None = None,
    tools: Optional[Mapping[str, str]] = None
) -> vs.VideoNode:
    impl = pick_tool(tools, 'warp', ('awarpsharpmt', 'warp', 'awarp'))
    if impl == 'awarpsharpmt':
        return _awarpsharp2_mt(clip, thresh, blur, type, depth, chroma, planes)
    if impl == 'warp':
        return core.warp.AWarpSharp2(clip, thresh, blur, type, depth, chroma, planes)

    if not tool_loaded('warp', 'awarp'):
        raise ValueError("AWarpSharp2: none of the awarpsharpmt (aWarpSharpMT), warp (vapoursynth-awarpsharp2) and awarp (vapoursynth-awarp) plugins is loaded")

    if clip.format.sample_type == vs.FLOAT:
        # awarp gives NaN pixels on float clips, so they run at 16 bit
        work = core.resize.Point(clip, format=clip.format.replace(sample_type=vs.INTEGER, bits_per_sample=16))
        work = AWarpSharp2(work, thresh, blur, type, depth, chroma, planes, tools)
        return core.std.CopyFrameProps(core.resize.Point(work, format=clip.format), clip)

    is_gray = clip.format.color_family == vs.GRAY
    if planes is None:
        planes = [0] if is_gray else [0, 1, 2]

    # a missing chroma depth is the luma depth / 2, rounded towards 0, like in the warp plugin
    depth = [depth] if isinstance(depth, int) else list(depth)
    if len(depth) < 2:
        depth.append(int(depth[0] / 2))
    if len(depth) < 3:
        depth.append(depth[1])
    # awarp.AWarp takes the depth on the same scale as warp.AWarpSharp2 (measured)
    depth = [max(-128, min(127, d)) for d in depth]

    # --- Luma mask: ASobel capped at thresh, then the blur passes
    luma = core.std.ShufflePlanes(clip, planes=0, colorfamily=vs.GRAY) if not is_gray else clip
    mask_y = _ablur(_asobel(luma, thresh, tools), blur, type, tools)
    if is_gray:
        return core.awarp.AWarp(clip, mask=mask_y, depth_h=depth[0], mask_first_plane=True, planes=planes)

    cw = clip.width >> clip.format.subsampling_w
    ch = clip.height >> clip.format.subsampling_h
    if chroma == 0:
        # chroma follows the luma mask, scaled down to the chroma size like the plugin's bilinear downscale
        mask_c = mask_y if (cw, ch) == (clip.width, clip.height) else core.resize.Bilinear(mask_y, cw, ch)
        mask_u = mask_v = mask_c
    else:
        # each chroma plane gets its own mask with half the blur passes, like the plugin
        cblur = (blur + 1) // 2
        mask_u = _ablur(_asobel(core.std.ShufflePlanes(clip, 1, vs.GRAY), thresh, tools), cblur, type, tools)
        mask_v = _ablur(_asobel(core.std.ShufflePlanes(clip, 2, vs.GRAY), thresh, tools), cblur, type, tools)
    mask = core.std.ShufflePlanes([mask_y, mask_u, mask_v], planes=[0, 0, 0], colorfamily=clip.format.color_family)

    return core.awarp.AWarp(
        clip,
        mask=mask,
        depth_h=depth,
        mask_first_plane=False,
        planes=planes,
    )