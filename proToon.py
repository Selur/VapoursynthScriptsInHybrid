from __future__ import annotations
# Port of proToon 0.7.5
# Author: TheProfileth
# see: http://avisynth.nl/index.php/ProToon
# ported by: Selur

##
# The proToon function
# Variables:
# clip   =
#   Input clip. 
# int  strength = 48
#   Line darkening amount, 0-255. 
# int  luma_cap = 191
#   Bright limit for line detection, 0-255 (255 = no limit). 
# int  threshold = 4
#   Threshold to disable slight darkening (of noise) 0-255. 
# int  thinning = 0
#   Line thinning amount, 0-255.
# bool  sharpen = true
#   Sharpening on/off. 
# bool  mask = true
#   Masking on/off. 
# int  ssw = 4
#   Supersample factor horizontally, 1-inf.
# int  ssh = 4
#   Supersample factor vertically, 1-inf.
# int  xstren = 255
#   xsharpening strength, 0-255. 
# int  xstresh = 255
#   xsharpening threshold, 0-255. 
# Dependencies:
#  RemoveGrain: https://github.com/vapoursynth/vs-removegrain
#  or zsmooth (https://github.com/adworacz/zsmooth)
#
##

import vapoursynth as vs
from typing import Optional, Mapping
from helpers import get_expr, tool_function, pick_tool

core = vs.core

# Define necessary helper functions
def mf_min(a: str, b: str) -> str:
    return f"{a} {b} min"

def mf_max(a: str, b: str) -> str:
    return f"{a} {b} max"

# AviSynth Levels with coring (8-bit units scaled to the bit depth): 16..235 stretched to full range, in_low..in_high mapped to out_low..out_high, result squeezed into 16..235
def mf_str_level(x: str, in_low: int, in_high: int, out_low: int, out_high: int, bits: int) -> str:
    factor = ((1 << bits) - 1) / 255
    lo, hi = 16 * factor, 235 * factor
    in_low = in_low * factor
    in_high = in_high * factor
    out_low = out_low * factor
    out_high = out_high * factor
    cored = f"{mf_max(mf_min(x, str(hi)), str(lo))} {lo} - {255 / 219} *"
    leveled = mf_max(mf_min(f"{cored} {in_low} - {in_high - in_low} / {out_high - out_low} * {out_low} +", f"{out_high}"), f"{out_low}")
    return f"{leveled} {219 / 255} * {lo} +"

# Xsharpen function based on WarpSharpSupport
def Xsharpen(clip: vs.VideoNode, strength: int = 128, threshold: int = 8, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    bits = clip.format.bits_per_sample
    threshold = threshold * ((1 << bits) - 1) / 255
    expr = f"y x - x z - min {threshold} < x z - y x - < z y ? {strength / 256} * x {(256 - strength) / 256} * + x ?"
    EXPR = get_expr(tools)
    return EXPR([clip, clip.std.Maximum(planes=0), clip.std.Minimum(planes=0)], [expr] + [""] * (clip.format.num_planes - 1))

def merge_chroma(luma: vs.VideoNode, chroma: vs.VideoNode) -> vs.VideoNode:
    return core.std.ShufflePlanes([luma, chroma], planes=[0, 1, 2], colorfamily=vs.YUV)

def proToon(input: vs.VideoNode, 
            strength: int = 48, luma_cap: int = 191, threshold: int = 4, thinning: int = 0, 
            sharpen: bool = True, mask: bool = True, 
            ssw: int = 4, ssh: int = 4, 
            xstren: int = 255, xthresh: int = 255, pcScale: bool = False, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:

    if input.format.color_family not in (vs.YUV, vs.GRAY) or input.format.sample_type != vs.INTEGER:
        raise vs.Error('proToon: YUV or GRAY integer input required')

    num_planes = input.format.num_planes
    bits = input.format.bits_per_sample
    scale = (1 << bits) - 1

    str_value = strength / 128.0  # line darkening amount, 0-255
    lum = luma_cap * scale // 255  # bright limit for line detection, 0-255 (255 = no limit)
    thr = threshold * scale // 255  # threshold to disable slight darkening (of noise) 0-255
    thn = thinning / 16.0  # line thinning amount, 0-255

    # Create the edgemask
    EXPR = get_expr(tools)
    RG = tool_function(tools, 'rg', 'RemoveGrain')
    edgemask = EXPR(RG(EXPR(
        [input, RG(input, 12)],
        expr=[mf_str_level(f"x y - abs {128 * scale / 255} +", 132, 145, 0, 255, bits)]
    ), 12), expr=[mf_str_level("x", 0, 64, 0, 255, bits)])

    exin = core.std.Maximum(input).std.Minimum()
    diff = EXPR(
        [input, exin], 
        expr=[f"y {lum} < y {lum} ? x {thr} + > x y {lum} < y {lum} ? - 0 ? {127 * scale // 255} +"]
    )
    thick = EXPR(
        [input, exin], 
        expr=[f"y {lum} < y {lum} ? x {thr} + > x y {lum} < y {lum} ? - 0 ? {str_value} * x +"]
    )

    darkened = (thinning == 0) and thick or core.std.MaskedMerge(
        EXPR(
            [core.std.Maximum(input), diff], 
            expr=[f"x y {127 * scale // 255} - {str_value} 1 + * +"]
        ), 
        thick, 
        EXPR(
            [core.std.Minimum(diff)], 
            expr=[f"x {127 * scale // 255} - {thn} * {scale} +"]
        ).std.Convolution(matrix=[1, 1, 1, 1, 1, 1, 1, 1, 1])
    )

    # the darkening applies to the luma only, the chroma comes from the input
    if mask:
        masked = core.std.MaskedMerge(input, darkened, edgemask, planes=[0])
    else:
        masked = darkened if num_planes == 1 else merge_chroma(darkened, input)

    if sharpen:
        upscaled = core.resize.Lanczos(masked, width=input.width * ssw, height=input.height * ssh)
        sharpened = Xsharpen(upscaled, xstren, xthresh, tools=tools)
        sharpened = core.resize.Lanczos(sharpened, width=input.width, height=input.height)
    else:
        sharpened = masked

    output = sharpened

    # Apply scaling limit based on pcScale
    if not pcScale:
        minV = 16 * scale // 255
        maxY = 235 * scale // 255
        maxC = 240 * scale // 255
        if pick_tool(tools, 'limiter', ('vszip', 'std'), lambda name: name == 'std' or hasattr(core, 'vszip')) == 'vszip':
          output = core.vszip.Limiter(output, min=[minV,minV,minV][:num_planes], max=[maxY,maxC,maxC][:num_planes])
        else:
          output = core.std.Limiter(output, min=[minV,minV,minV][:num_planes], max=[maxY,maxC,maxC][:num_planes])
    return output


