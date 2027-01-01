from __future__ import annotations
# Frame Rate Converter
# Version: 2.1 (2026-09-10)
# By Etienne Charland
# Based on Oleg Yushko's YFRC artifact masking,
# johnmeyer's frame interpolation code, and
# raffriff42's "weak mask" and output options.
# Pinterf is the one who spent the most time working on the core libraries, adding features and fixing bugs
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, write to the Free Software
# Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA, or visit
# http:#www.gnu.org/copyleft/gpl.html.

#######################################################################################
### Frame Rate Converter
### Increases the frame rate with interpolation and fine artifact removal.
##
## YV12/YV24/Y8/YUY2
## Requires: FrameRateConverter.dll, MvTools2
##
## @ newNum      - The new framerate numerator (if frameDouble = False, default = 60)
##
## @ newDen      - The new framerate denominator (if frameDouble = False, default = 1)
##
## @ preset      - The speed/quality preset [slowest|slower|slow|normal|fast|faster|anime|rife|rifeanime]. (default=normal)
##
## @ blkSize     - The block size. Latest MvTools2.dll version from Pinterf supports 6, 8, 12, 16, 24, 32, 48 and 64.
##                 Defaults for 4/3 video of height:
##                 0-749:  8
##                 750-1599: 16
##                 1600-2160: 32
## 
## @ blkSizeV    - The vertical block size. (default = blkSize)
## 
## @ frameDouble - Whether to double the frame rate and preserve original frames (default = True without newNum, else False)
##
## @ output      - output mode [auto|flow|over|none|raw|mask|skip|diff|stripe] (default = auto)
##                 auto=normal artifact masking; flow=interpolation only; over=mask as cyan overlay, stripes mask as yellow; none=ConvertFPS only; raw=raw mask; 
##                 mask=mask only; skip=mask used to Skip; diff=mask where alternate interpolation is better; stripe=mask used to cover stripes
##
## @ debug       - Whether to display AverageLuma values of Skip, Mask and Raw. (Default = False)
##
## @ prefilter   - Specifies a prefilter such as RgTools' RemoveGrain(21). Recommended only when not using a denoiser (Default=none)
##
## @ maskThr     - The threshold where a block is considered bad, between 0 and 255. Smaller = stronger.
##                 0 to disable artifact masking. (Default = 95)
##
## @ maskOcc     - Occlusion mask threshold, between 0 and 255. 0 to disable occlusion masking. (Default = 125)
##
## @ skipThr     - The threshold where a block is counted for the skip mask, between 0 and 255. Smaller = stronger.
##                 Must be smaller (stronger) than maskThr. (Default = 45)
##
## @ blendOver   - Try fallback block size when artifacts cover more than specified threshold, or 0 to disable.
##                 If it fails again, it will revert to frame blending. (default = 70)
##
## @ skipOver    - Skip interpolation of frames when artifacts cover more than specified threshold, 
##                 or 0 to disable. (Default = 210)
##                 
## @ stp         - Stripe detection threshold, or 0 to disable. Frame blending will be applied to detected stripes. (default=35)
##
## @ dct         - Overrides DCT parameter for MAnalyse (default: Normal=1, Slow=4, Slowest=1)
##                 
## @ dctRe       - Overrides DCT parameter for MRecalculate (default: Fast=0, Normal=4, Slowest=1)
##
## @ blendRatio  - Changes the blend ratio used to fill artifact zones. 0 = frame copy and 100 = full blend.
##                 Other values provide a result in-between to eliminate ghost effects. Default = 50.
##
## @ rife        - Uses RIFE to double the framerate of the frame blending clip used to mask artifacts, reducing the need for frame blending.
##                 0 disables RIFE and uses only frame blending. 1 runs RIFE once but you will still notice frame blending. 2 runs RIFE twice for better quality.
##                 
##
## Presets
## faster:  Basic interpolation
## fast:    MRecalculate
## normal:  MRecalculate with DCT=4
## slow:    MAnalyze + MRecalculate with DCT=4
## slower:  Calculate diff between DCT=4 and DCT=1 to take the best from both
## slowest: Calculate diff between DCT=1 and DCT=0 to take the best from both
## anime:   Slow with blendOver=40, skipOver=140
## rife:    Slow with rife=2, maskThr=80
## rifeanime: Both Anime and Rife presets
##

from typing import Any, Mapping, Optional, Sequence
import functools
import math
import misc
import vapoursynth as vs
import ChangeFPS
from vapoursynth import core
from misc import get_mv
from helpers import get_expr

def FrameRateConverter(C: vs.VideoNode, newNum: Optional[int] = None, newDen: Optional[int] = None, preset: str = "normal", blkSize: Optional[int] = None, blkSizeV: Optional[int] = None, frameDouble: Optional[bool] = None, output: str = "auto", debug: bool = False, \
    prefilter: Optional[vs.VideoNode] = None, maskThr: Optional[int] = None, maskOcc: Optional[int] = None, skipThr: int = 45, blendOver: Optional[int] = None, skipOver: Optional[int] = None, stp: int = 35, dct: Optional[int] = None, dctRe: Optional[int] = None, blendRatio: int = 50, rife: Optional[int] = None, rifeModel: Optional[int] = None, rifeTta: bool = False, rifeGpu: int = 0, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    MV = get_mv(tools)
    if not isinstance(C, vs.VideoNode):
        raise vs.Error('FrameRateConverter: This is not a clip')

    P_SLOWEST, P_SLOWER, P_SLOW, P_NORMAL, P_FAST, P_FASTER, P_ANIME, P_RIFE, P_RIFEANIME = 0, 1, 2, 3, 4, 5, 6, 7, 8
    pset = P_SLOWEST if preset == "slowest" else P_SLOWER if preset == "slower" else P_SLOW if preset == "slow" else P_NORMAL if preset == "normal" else P_FAST if preset == "fast" else P_FASTER if preset == "faster" else P_ANIME if preset == "anime" else P_RIFE if preset == "rife" else P_RIFEANIME if preset == "rifeanime" else -1
    if (pset < 0):
        raise vs.Error("FrameRateConverter: 'preset' must be slowest, slower, slow, normal, fast, faster, anime or rife {'" + preset + "'}")
    O_AUTO, O_FLOW, O_OVER, O_NONE, O_RAW, O_MASK, O_SKIP, O_DIFF, O_STRIPE = 0, 1, 2, 3, 4, 5, 6, 7, 8
    oput = O_AUTO if output == "auto" else O_FLOW if output == "flow" else O_OVER if output == "over" else O_NONE if output == "none" else O_RAW if output == "raw" else O_MASK if output == "mask" else O_SKIP if output == "skip" else O_DIFF if output == "diff" else O_STRIPE if output == "stripe" else -1
    if (oput < 0):
        raise vs.Error("FrameRateConverter: 'output' not one of (auto|flow|none|mask|skip|raw|diff|over) {'" + output + "'}")
    
    frameDouble = bool(frameDouble) if frameDouble is not None else not bool(newNum)
    newNum      = C.fps_num * 2 if frameDouble else (newNum or 60)
    newDen      = C.fps_den if frameDouble else (newDen or 1)
    if newNum == C.fps_num * 2 and newDen == C.fps_den:
        frameDouble = True
    defH        = max(C.height, C.width//4*3)
    blkSize     = blkSize or (8 if defH<750 else 16 if defH<1600 else 32) # 12 and 24 exist only in AviSynth's MVTools
    blkSizeV    = blkSizeV or blkSize
    maskThr     = maskThr if maskThr is not None else (80 if pset==P_RIFE or pset==P_RIFEANIME else 95)
    maskOcc     = (maskOcc if maskOcc is not None else 125) if maskThr > 0 else 0
    blendOver   = blendOver if blendOver is not None else (40 if pset==P_ANIME or pset==P_RIFEANIME else 70)
    skipOver    = skipOver if skipOver is not None else (140 if pset==P_ANIME or pset==P_RIFEANIME else 210)
    calcPrefilter = bool(prefilter)
    prefilter   = prefilter or C
    rife        = rife if rife is not None else (2 if pset==P_RIFE or pset==P_RIFEANIME else 0)
    # model numbers of the rife plugin: 3 = rife-anime, 6 = rife-v2.4
    rifeModel   = rifeModel if rifeModel is not None else (3 if pset==P_RIFEANIME else 6)
    artifactMask = maskThr > 0
    if rife>0 and frameDouble:
        rife = 1

    outFps      = oput!=O_MASK and oput!=O_SKIP and oput!=O_RAW and oput!=O_DIFF and oput!=O_STRIPE  # Whether output has altered frame rate
    if pset == P_ANIME or pset == P_RIFE or pset == P_RIFEANIME:
        pset = P_SLOW
    recalculate = pset <= P_FAST
    dctRe       = (dctRe if dctRe is not None else dct if dct is not None else (1 if pset<=P_SLOWEST else 4 if pset<=P_NORMAL else 0)) if recalculate else 0
    dct         = dct if dct is not None else (1 if pset<=P_SLOWEST else 4 if pset<=P_SLOW else 1)
    calcDiff    = pset <= P_SLOWER
    dctDiff     = 0 if pset<=P_SLOWEST else 1

    if maskThr < 0 or maskThr > 255:
        raise vs.Error(f"FrameRateConverter: maskThr must be between 0 and 255 {maskThr:n}")
    if maskOcc < 0 or maskOcc > 255:
        raise vs.Error(f"FrameRateConverter: maskOcc must be between 0 and 255 {maskOcc:n}")
    if artifactMask and skipThr >= maskThr:
        raise vs.Error("FrameRateConverter: skipThr must be lower (stronger) than maskThr")
    if blendOver < 0 or blendOver > 255:
        raise vs.Error(f"FrameRateConverter: blendOver must be between 0 and 255 {blendOver:n}")
    if skipOver < 0 or skipOver > 255:
        raise vs.Error(f"FrameRateConverter: skipOver must be between 0 and 255 {skipOver:n}")
    if blendOver and skipOver and (skipOver <= blendOver):
        raise vs.Error("FrameRateConverter: skipOver must be greater than blendOver")
    if oput == O_DIFF and not calcDiff:
        raise vs.Error("FrameRateConverter: You can only use output='Diff' when using preset=slower or slowest")

    ## BSoft = Blending, BHard = No blending, B = RIFE + Blending
    B = BSoft = C.frc.ConvertFpsLimit(newNum, newDen, ratio=blendRatio)
    if rife > 0:
        B = C.resize.Bicubic(format=vs.RGBS, matrix_in_s="709")
        i = 0
        while (i < rife):
            i += 1
            B = B.rife.RIFE(uhd=C.height>1300, model=rifeModel, tta=rifeTta, gpu_id=rifeGpu)
        B = B.resize.Bicubic(format=C.format, matrix_s="709")
        B = B.frc.ConvertFpsLimit(newNum, newDen, ratio=blendRatio)
    BHard = ChangeFPS.ChangeFPS(C, newNum, newDen)
    Blank = core.std.BlankClip(C.resize.Point(format=vs.GRAY8))

    ## Adjust parameters for different block sizes, causing stronger or weaker masks
    blk = max(blkSize, blkSizeV)
    maskThr += -40 if blk<=4 else -30 if blk<=6 else -20 if blk<=8 else -10 if blk<=12 else 0 if blk<=16 else 10 if blk<=24 else 20 if blk<=32 else 28 if blk<=48 else 35
    skipThr += -33 if blk<=4 else -26 if blk<=6 else -18 if blk<=8 else -9 if blk<=12 else 0 if blk<=16 else 8 if blk<=24 else 16 if blk<=32 else 23 if blk<=48 else 30
    maskThr = max(min(maskThr, 255), 0)
    skipThr = max(min(skipThr, 255), 0)
    
    gam = .60 if blk<=4 else .58 if blk<=6 else .56 if blk<=8 else .54 if blk<=12 else .50 if blk<=16 else .44 if blk<=24 else .36 if blk<=32 else .26 if blk<=48 else .14
    dct_mult = 1.2 if not recalculate else 1.7 if dctRe==2 else 1.6 if dctRe==3 else 1.75 if dctRe==4 else 2.0 if dctRe==1 else 1
    dct_pow = 1 if not recalculate else 1 if dctRe==2 else 1 if dctRe==3 else 1.073 if dctRe==4 else 1.16 if dctRe==1 else 1

    ## jm_fps interpolation
    ovl = lambda b: (b//4+1)//2*2 if b>4 else 0
    # block geometry of the vectors Recalculate and FlowFPS work with; mvutensils pads the super clip for it
    reBlk, reBlkV = (blkSize//2, blkSizeV//2) if recalculate else (blkSize, blkSizeV)
    superfilt = MV.Super(prefilter, hpad=16, vpad=16, sharp=1, rfilter=4, blksize=blkSize, blksizev=blkSizeV, overlap=ovl(blkSize), overlapv=ovl(blkSizeV)) # all levels for MAnalyse
    if calcPrefilter or (recalculate and MV.use_mvu):
        super = MV.Super(C, hpad=16, vpad=16, levels=1, sharp=1, rfilter=4, blksize=reBlk, blksizev=reBlkV, overlap=ovl(reBlk), overlapv=ovl(reBlkV)) # one level is enough for MRecalculate
    else:
        super = superfilt
    bak = bak2 = MV.Analyse(superfilt, isb=True, blksize=blkSize, blksizev=blkSizeV, overlap=ovl(blkSize), overlapv=ovl(blkSizeV), search=3, dct=dct)
    fwd = fwd2 = MV.Analyse(superfilt, isb=False, blksize=blkSize, blksizev=blkSizeV, overlap=ovl(blkSize), overlapv=ovl(blkSizeV), search=3, dct=dct)
    if recalculate:
        fwd = MV.Recalculate(super, fwd, blksize=reBlk, blksizev=reBlkV, overlap=ovl(reBlk), overlapv=ovl(reBlkV), thsad=100, dct=dctRe)
        bak = MV.Recalculate(super, bak, blksize=reBlk, blksizev=reBlkV, overlap=ovl(reBlk), overlapv=ovl(reBlkV), thsad=100, dct=dctRe)
    Flow = MV.FlowFPS(C, super, bak, fwd, num=newNum, den=newDen, blend=False, ml=200, mask=2, thscd2=255)

    # the masks are built at 8 bit, the scale all thresholds below are meant for
    C8 = C if C.format.sample_type == vs.INTEGER and C.format.bits_per_sample == 8 else \
        C.resize.Point(format=C.format.replace(sample_type=vs.INTEGER, bits_per_sample=8))
    maskFormat = core.query_video_format(vs.GRAY, C.format.sample_type, C.format.bits_per_sample, 0, 0)
    def lift(mask: vs.VideoNode) -> vs.VideoNode:
        return mask if mask.format.id == maskFormat.id else mask.resize.Point(format=maskFormat.id, range_in_s="full", range_s="full")

    ## "EM" - error or artifact mask
    EM = EMfwd = EMocc = EMstp = Blank
    # Mask: SAD
    if artifactMask:
        EM = Mask8(C, C8, bak, ml=255, kind=1, gamma=1/gam, ysc=255, thscd2=skipOver, tools=tools)
        # Mask: Temporal blending
        EMfwd = Mask8(C, C8, fwd, ml=255, kind=1, gamma=1/gam, thscd2=skipOver, tools=tools)
        EM = misc.Overlay(EM, EMfwd, opacity=.6, mode="lighten", tools=tools)
    EXPR = get_expr(tools)
    # Mask: Occlusion
    if maskOcc > 0:
        EMocc = Mask8(C, C8, bak, ml=maskOcc, kind=2, gamma=1/gam, ysc=255, thscd2=skipOver, tools=tools).std.Minimum()
        EM = misc.Overlay(EM, EMocc, opacity=.7, mode="lighten", tools=tools)
    if dct_mult!=1 or dct_pow!=1:
       EM = EXPR(EM, f"x {dct_mult} * {dct_pow} pow")

    ## For calcDiff, calculate a 2nd version and create mask to restore from 2nd version the areas that look better
    if calcDiff:
        EM2 = EMfwd2 = EMocc2 = EM2 = Blank
        bakA = MV.Analyse(superfilt, isb=True, blksize=blkSize, blksizev=blkSizeV, overlap=ovl(blkSize), overlapv=ovl(blkSizeV), search=3, dct=dctDiff)
        fwdA = MV.Analyse(superfilt, isb=False, blksize=blkSize, blksizev=blkSizeV, overlap=ovl(blkSize), overlapv=ovl(blkSizeV), search=3, dct=dctDiff)
        if recalculate:
            fwd2 = MV.Recalculate(super, fwdA, blksize=reBlk, blksizev=reBlkV, overlap=ovl(reBlk), overlapv=ovl(reBlkV), thsad=100, dct=dctDiff)
            bak2 = MV.Recalculate(super, bakA, blksize=reBlk, blksizev=reBlkV, overlap=ovl(reBlk), overlapv=ovl(reBlkV), thsad=100, dct=dctDiff)
        Flow2 = MV.FlowFPS(C, super, bak2, fwd2, num=newNum, den=newDen, blend=False, ml=200, mask=2, thscd2=255)

        # Get raw mask again
        if artifactMask:
            EM2 = Mask8(C, C8, bak2, ml=255, kind=1, gamma=1/gam, ysc=255, thscd2=skipOver, tools=tools)
            EMfwd2 = Mask8(C, C8, fwd2, ml=255, kind=1, gamma=1/gam, thscd2=skipOver, tools=tools)
            EM2 = misc.Overlay(EM2, EMfwd2, opacity=.6, mode="lighten", tools=tools)
        if maskOcc > 0:
            EMocc2 = Mask8(C, C8, bak2, ml=maskOcc, kind=2, gamma=1/gam, ysc=255, thscd2=skipOver, tools=tools).std.Minimum()
            EM2 = misc.Overlay(EM2, EMocc2, opacity=.7, mode="lighten", tools=tools)

        # Get difference mask between two versions
        EMdiff = EXPR([EM, EM2], "x y -") \
            .resize.Bicubic(round(C.width//blkSize)*4, round(C.height//blkSizeV)*4) \
            .std.Maximum() \
            .std.Maximum(coordinates=[0, 1, 0, 1, 1, 0, 1, 0]) \
            .std.Binarize(60)
            #.mt_expand(mode= mt_circle(zero=True, radius=2)) \
        EMdiff = GaussianBlur42(EMdiff, 1.2) \
            .resize.Bicubic(C.width, C.height)
        # Apply mask to Flow / EM
        if outFps:
            EMdiff = ChangeFPS.ChangeFPS(EMdiff, newNum, newDen)
        Flow = core.std.MaskedMerge(Flow, Flow2, lift(EMdiff))
        EM = core.std.MaskedMerge(EM, EM2, EMdiff)

    # Last mask frame is white. Replace with previous frame.
    EM = EM.std.DeleteFrames([EM.num_frames-1]).std.DuplicateFrames([EM.num_frames-2])

    # Create skip mask
    EMskip = EM.resize.Bicubic(round(C.width//blkSize//4.0)*4, round(C.height//blkSizeV//4.0)*4) \
            .std.Maximum(coordinates=[0, 1, 0, 1, 1, 0, 1, 0]) \
            .std.Binarize(skipThr)
    OutSkip = EMskip.resize.Bicubic(C.width, C.height)
    
    ## Create artifact correction mask
    OutRaw = EM
    EM = EM.resize.Bicubic(round(C.width/blkSize/4.0)*4, round(C.height/blkSizeV/4.0)*4) \
        .std.Maximum(coordinates=[0, 1, 0, 1, 1, 0, 1, 0]) \
        .std.Binarize(maskThr) \
        .std.Convolution(matrix=[8, 29, 8, 29, 110, 29, 8, 29, 8])
    if rife:
        EM = EM.std.Maximum()
    EM = EM.resize.Bicubic(C.width, C.height)
    
    # Mask: Stripes
    if stp:
        EMstp = StripeMask(C8, blksize=blkSize, blksizev=blkSizeV, str=min(skipThr*2+20, 255), strf=min(skipThr+10, 255), tools=tools)
        EMstp = EMstp.resize.Bicubic(round(C.width/blkSize)*4, round(C.height/blkSizeV)*4) \
            .frc.ContinuousMask(22)
        EMstp = EMstp.resize.Bicubic(EMstp.width//2, EMstp.height//2) \
            .std.Binarize(78) \
            .std.Minimum() \
            .std.Maximum() \
            .std.Maximum(coordinates=[0, 1, 0, 1, 1, 0, 1, 0]) \
            .std.Maximum() \
            .std.Maximum(coordinates=[0, 1, 0, 1, 1, 0, 1, 0]) \
            .std.Maximum() \
            .std.Maximum(coordinates=[0, 1, 0, 1, 1, 0, 1, 0]) \
            .std.Maximum() \
            .std.Maximum(coordinates=[0, 1, 0, 1, 1, 0, 1, 0])
        EMstp = GaussianBlur42(EMstp, 2.8)
        EMstp = EMstp.resize.Bicubic(C.width, C.height)
    
    ## "M" - Apply artifact removal
    if outFps:
        EM = ChangeFPS.ChangeFPS(EM, newNum, newDen)
        EMskip = ChangeFPS.ChangeFPS(EMskip, newNum, newDen)
        EMstp = ChangeFPS.ChangeFPS(EMstp, newNum, newDen)
        M = core.std.MaskedMerge(Flow, B, lift(EM)) if artifactMask else Flow
        if stp:
            M = core.std.MaskedMerge(M, B, lift(EMstp))
    else:
        M = Flow

    def thrSelect(n: int, f: vs.VideoFrame, thr: float, clipa: vs.VideoNode, clipb: vs.VideoNode, core: vs.Core) -> vs.VideoNode:
        luma = f.props["PlaneStatsAverage"]
        return clipa if luma < thr else clipb

    ## Apply blendOver and skipOver
    EMskip = EMskip.std.PlaneStats(plane=0)
    M2 = core.std.FrameEval(B, functools.partial(thrSelect, thr=skipOver/256, clipa=BSoft, clipb=BHard, core=core), prop_src=[EMskip]) if skipOver > 0 else B
    if blendOver > 0:
       M = core.std.FrameEval(M, functools.partial(thrSelect, thr=blendOver/256, clipa=M, clipb=M2, core=core), prop_src=[EMskip])

    # Prepare output=Over: Mask(cyan), Stripes(yellow)
    Overlays = core.std.ShufflePlanes(clips=[Blank, EM, EM], planes=[0, 0, 0], colorfamily=vs.RGB)
    FlowOver = misc.Overlay(Flow.resize.Point(format=vs.RGB24, matrix_in_s="709"), Overlays, mode="addition", opacity=0.6, tools=tools)
    if stp:
        Overlays = core.std.ShufflePlanes(clips=[EMstp, EMstp, Blank], planes=[0, 0, 0], colorfamily=vs.RGB)
        FlowOver = misc.Overlay(FlowOver, Overlays, mode="addition", opacity=0.5, tools=tools)

    # output modes
    if oput == O_AUTO:                              # auto: artifact masking
        if frameDouble:
            R = core.std.Interleave([C, M.std.SelectEvery(cycle=2, offsets=1)])
        else:
            R = M
    elif oput == O_FLOW:                            # flow: interpolation only
        R = Flow
    elif oput == O_OVER:                            # over: mask as cyan overlay
        # back to the format of the source; the values were read as 709 above, the properties stay those of the source
        R = FlowOver.resize.Bicubic(format=C.format, matrix_s="709").std.CopyFrameProps(Flow)
    elif oput == O_NONE:                            # none: ConvertFPS only
        R = B
    elif oput == O_RAW:                             # raw:  raw mask
        R = OutRaw.resize.Point(range=1)
    elif oput == O_MASK:                            # mask: mask only
        R = EM
    elif oput == O_SKIP:                            # skip: skip mask
        R = OutSkip
    elif oput == O_DIFF:                            # diff: diff mask
        R = EMdiff
    elif oput == O_STRIPE:                          # stripe: stripes mask
        R = EMstp
    else:
        raise vs.Error("FrameRateConverter: 'output' INTERNAL ERROR")
    if outFps:
        R = R.std.AssumeFPS(fpsnum=newNum, fpsden=newDen) # blended and repeated frames still carry the duration of the source

    def getLuma(f: vs.VideoFrame) -> float:
        return f.props["PlaneStatsAverage"] * 256
    def setDebugOutput(n: int, f: Sequence[vs.VideoFrame], R: vs.VideoNode) -> vs.VideoNode:
        Skip = getLuma(f[0])
        SkipSoft = blendOver > 0 and Skip >= blendOver and (Skip < skipOver or skipOver == 0)
        txt = f"blkSize: {blkSize}"
        if SkipSoft:
            txt += " - Blend"
        if skipOver > 0 and Skip >= skipOver:
            txt += " - Skip"
        txt += f"\nSkip: {Skip:.4f}"
        txt += f"\nRaw: {getLuma(f[1]):.4f}"
        txt += f"\nMask: {getLuma(f[2]):.4f}"
        if calcDiff:
            txt += f"\nDiff: {getLuma(f[3]):.4f}"
        if stp:
            txt += f"\nStripes: {getLuma(f[4]):.4f}"
        return R.text.Text(txt)
    
    # debug: display AverageLuma values of Skip, Mask and Raw
    if debug:
        ShowRaw = ChangeFPS.ChangeFPS(OutRaw, newNum, newDen) if outFps else OutRaw
        EMskipLuma = EMskip.std.PlaneStats(plane=0)
        RawLuma = ShowRaw.std.PlaneStats(plane=0)
        EMLuma = EM.std.PlaneStats(plane=0)
        EMdiffLuma = (EMdiff if calcDiff else EM).std.PlaneStats(plane=0)
        EMstpLuma = EMstp.std.PlaneStats(plane=0)
        R = R.std.FrameEval(functools.partial(setDebugOutput, R=R), prop_src=[EMskipLuma, RawLuma, EMLuma, EMdiffLuma, EMstpLuma])
    return R


def Mask8(C: vs.VideoNode, C8: vs.VideoNode, vectors: vs.VideoNode, kind: int, ml: float, tools: Optional[Mapping[str, str]] = None, **kwargs: Any) -> vs.VideoNode:
    '''MV.Mask as full range Gray8.'''
    MV = get_mv(tools)
    if MV.use_mvu or C.format.sample_type == vs.FLOAT:
        mask = MV.Mask(C, vectors, kind=kind, ml=ml, **kwargs)
    else:
        # mvtools' Mask takes 8-bit clips only and measures the SAD at the vectors' bit depth
        scale = 1 << (vectors.format.bits_per_sample - 8) if kind == 1 else 1
        mask = MV.Mask(C8, vectors, kind=kind, ml=ml * scale, **kwargs)
    mask = ToGray(mask)
    return mask if mask.format.id == vs.GRAY8 else mask.resize.Point(format=vs.GRAY8, range_in_s="full", range_s="full")


def ToGray(C: vs.VideoNode) -> vs.VideoNode:
    prop_name = '_Range' if core.core_version.release_major >= 74 else '_ColorRange'
    return core.std.ShufflePlanes(clips=C, planes=0, colorfamily=vs.GRAY) \
        .std.SetFrameProp(prop_name, intval=int(vs.RANGE_FULL))


#######################################################################
### Emulate [[VariableBlur/GaussianBlur]] 
##  For YUV, effective chroma blur varies depending on source 
##  color subsampling - YUV444 has *more* chroma blur, others less.
##
## @ var - works like GaussianBlur's varY
## @ rad - blur radius (<var> squared); overrides <var>
## @ vvar, vrad - vertical var & rad; default same as horizontal
## @ p  - final [[GaussResize]] sharpness. Default 19
##        (if > 25, blockiness; if < 15, loss of contrast)
##
## version 2013-10-23 raffriff42 
## version 2014-05-31 discrete hor. and vert. args
## version 2017-05-21 bugfix: blockiness
## version 2021-06-23 converted to VapourSynth
##
def GaussianBlur42(C: vs.VideoNode, var: Optional[float] = None, rad: Optional[float] = None, vvar: Optional[float] = None, vrad: Optional[float] = None, p: Optional[float] = None) -> vs.VideoNode:
    if not isinstance(C, vs.VideoNode):
        raise vs.Error('GaussianBlur42: This is not a clip')

    var = max(0.0, float(var or 1.0))
    rad = max(1.0, float(rad or pow(var, 0.5)))
    var = pow(min(max(0.0, rad), 60.0), 1.9)
	## arbitrary max radius = 60

    vvar = max(0.0, float(vvar or var))
    vrad = max(1.0, float(vrad or pow(vvar, 0.5)))
    vvar = pow(min(max(0.0, vrad), 60.0), 1.9)
    p    = p or 19

    w0 = C.width
    h0 = C.height
    w1 = round(w0/rad)
    h1 = round(h0/vrad) 

    B = C.resize.Bilinear( \
        min(max(4, w1 + (w1 % 2)), w0), \
        min(max(4, h1 + (h1 % 2)), h0))

    # Equivalent to Avisynth Blur(1.0)
    B = B.std.Convolution(matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1]).std.Convolution(matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1])
    
    if var < 0.01 and vvar < 0.01:
        return C
    elif B.width > 8 and B.height > 8:
        return B.fmtc.resample(w0, h0, kernel="gauss", a1=[p]).resize.Point(format=C.format)
    else:
        return B.resize.Bilinear(w0, h0)

#######################################################################################
### StripeMask
### Create a mask detecting horizontal and vertical stripes.
##
## Requires: FrameRateConverter.dll
##
## @ blkSize     - The processing block size.
## 
## @ blkSizeV    - The vertical block size. (default = blkSize)
##
## @ str         - The grey color of the masked areas.
##
## @ strf        - The grey color of the masked areas from the next frame.
##
def StripeMask(clip: vs.VideoNode, blksize: int = 16, blksizev: Optional[float] = None, str: int = 200, strf: int = 0, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error('StripeMask: This is not a clip')

    blksizev = blksizev or blksize
    mask1 = clip.frc.StripeMaskPass(blksize=blksize, blksizev=blksizev, overlap=blksize//2+1, overlapv=blksizev//2+1, thr=29, range=241, gamma=2.2, str=str)
    blksize *= 1.25
    blksizev *= 1.25
    mask2 = clip.frc.StripeMaskPass(blksize=blksize, blksizev=blksizev, overlap=blksize//2+1, overlapv=blksizev//2+1, thr=42, range=214, gamma=2.2, comp=5, str=str)
    EXPR = get_expr(tools)
    if strf > 0:
        mask1f = mask1.std.DeleteFrames(frames=[0]).std.DuplicateFrames(frames=[clip.num_frames-2])
        mask2f = mask2.std.DeleteFrames(frames=[0]).std.DuplicateFrames(frames=[clip.num_frames-2])
        return EXPR(clips=[mask1, mask2, mask1f, mask2f], expr=f"x {str} y {str} z {strf} a {strf} 0 ? ? ? ?")
    else:
        return EXPR(clips=[mask1, mask2], expr=f"x {str} y {str} 0 ? ?")
    
