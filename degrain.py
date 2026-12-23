from __future__ import annotations

import vapoursynth as vs
from vapoursynth import core

import math

from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union
from helpers import scale_value, cround, m4, DitherLumaRebuild, KNLMeansCL, NLMeans, DFTTest, get_expr, get_rg, pick_tool, zsmooth_namespace, tool_function, get_tcanny
from misc import get_mv, MinBlur
from color import LimitFilter
from sharpen import ContraSharpening

def _boxblur_fn(tools: Optional[Mapping[str, str]] = None) -> Callable[..., vs.VideoNode]:
    """Pick the BoxBlur: tools['boxblur'], else vszip, else std."""
    return tool_function(tools, 'boxblur', 'BoxBlur')
    

def STPresso(
    clp: vs.VideoNode,
    limit: int = 3,
    bias: int = 24,
    
    RGmode: Union[int, vs.VideoNode] = 4,
    tthr: int = 12,
    tlimit: int = 3,
    tbias: int = 49,
    back: int = 1,
    planes: Optional[Union[int, Sequence[int]]] = None,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    """
    Dampen the grain just a little, to keep the original look.

    Parameters:
        clp: Clip to process.

        limit: The spatial part won't change a pixel more than this.

        bias: The percentage of the spatial filter that will apply.

        RGmode: The spatial filter is RemoveGrain, this is its mode. It also accepts loading your personal prefiltered clip.

        tthr: Temporal threshold for fluxsmooth. Can be set "a good bit bigger" than usually.

        tlimit: The temporal filter won't change a pixel more than this.

        tbias: The percentage of the temporal filter that will apply.

        back: After all changes have been calculated, reduce all pixel changes by this value. (shift "back" towards original value)

        planes: Specifies which planes will be processed. Any unprocessed planes will be simply copied.
    """
    if not isinstance(clp, vs.VideoNode):
        raise vs.Error('STPresso: this is not a clip')

    plane_range = range(clp.format.num_planes)

    if planes is None:
        planes = list(plane_range)
    elif isinstance(planes, int):
        planes = [planes]

    bits = clp.format.bits_per_sample
    isFLOAT = clp.format.sample_type == vs.FLOAT
    limit = scale_value(limit, 8, bits)
    tthr = scale_value(tthr, 8, bits)
    tlimit = scale_value(tlimit, 8, bits)
    back = scale_value(back, 8, bits)

    # float samples: the steps are fractions, rounding to whole numbers would break them
    step = scale_value(1, 8, bits) if isFLOAT else 1
    whole = (lambda value: value) if isFLOAT else cround
    LIM = whole(limit * 100 / bias - step) if limit > 0 else whole(scale_value(100 / bias, 8, bits))
    TLIM = whole(tlimit * 100 / tbias - step) if tlimit > 0 else whole(scale_value(100 / tbias, 8, bits))

    if limit < 0:
        expr = f'x y - abs {LIM} < x x {step} x y - dup abs / * - ?'
    else:
        expr = f'x y - abs {scale_value(1, 8, bits)} < x x {LIM} + y < x {limit} + x {LIM} - y > x {limit} - x {100 - bias} * y {bias} * + 100 / ? ? ?'
    if tlimit < 0:
        texpr = f'x y - abs {TLIM} < x x {step} x y - dup abs / * - ?'
    else:
        texpr = f'x y - abs {scale_value(1, 8, bits)} < x x {TLIM} + y < x {tlimit} + x {TLIM} - y > x {tlimit} - x {100 - tbias} * y {tbias} * + 100 / ? ? ?'

    if isinstance(RGmode, vs.VideoNode):
        bzz = RGmode
    else:
        if RGmode == 4:
          median = zsmooth_namespace(tools, 'median', ('zsmooth', 'std'))
          if median:
            bzz = getattr(clp, median).Median(planes=planes)
          else:
            bzz = clp.std.Median(planes=planes)
        elif RGmode in [11, 12]:
            bzz = clp.std.Convolution(matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1], planes=planes)
        elif RGmode == 19:
            bzz = clp.std.Convolution(matrix=[1, 1, 1, 1, 0, 1, 1, 1, 1], planes=planes)
        elif RGmode == 20:
            bzz = clp.std.Convolution(matrix=[1, 1, 1, 1, 1, 1, 1, 1, 1], planes=planes)
        else:
            RG = get_rg(is_float=isFLOAT, tools=tools)
            bzz = RG(clp, mode=RGmode)
    EXPR = get_expr(tools)
    last = EXPR([clp, bzz], expr=[expr if i in planes else '' for i in plane_range])

    if tthr > 0:
        analyse_args = dict(truemotion=False, delta=1, blksize=16, overlap=8)

        MV = get_mv(tools)
        mvSuper = MV.Super(bzz, sharp=1, blksize=16, overlap=8)
        bv1 = MV.Analyse(mvSuper, isb=True, **analyse_args)
        fv1 = MV.Analyse(mvSuper, isb=False, **analyse_args)
        bc1 = MV.Compensate(bzz, mvSuper, bv1)
        fc1 = MV.Compensate(bzz, mvSuper, fv1)

        interleave = core.std.Interleave([fc1, bzz, bc1])
        FX = tool_function(tools, 'fluxsmooth', 'FluxSmoothT')
        smooth = FX(interleave, temporal_threshold=tthr, planes=planes)
        smooth = smooth.std.SelectEvery(cycle=3, offsets=1)

        diff = core.std.MakeDiff(bzz, smooth, planes=planes)
        diff = core.std.MakeDiff(last, diff, planes=planes)
        last = EXPR([last, diff], expr=[texpr if i in planes else '' for i in plane_range])

    if back > 0:
        expr = f'x {back} + y < x {back} + x {back} - y > x {back} - y ? ?'
        last = EXPR([last, clp], expr=[expr if i in planes else '' for i in plane_range])

    return last
    
########################
#
# Ported version of Temporal Degrain from avisynth
#
# Function by Sagekilla, idea + original script created by Didee
# ported by Hinterwaeldlers
#
# Works as a simple temporal degraining function that'll remove MOST grain
# from video sources, including dancing grain, like the grain found on 300.
# Also note, the parameters don't need to be tweaked much.
#
# Required vapoursynth plugins:
# * FFT3DFilter, if no pre calmed clip is given
# * MVTools
# * hqdn3d
#
# Note, the name of the parameters have been slightly changed from the avisynth
# variant, to hopefully clarify their meaning. In addition the GPU parameter is
# dropped, as there is no FFT3DFilter GPU variant.
#
# Usage:
# * inpClip:       The clip to process
# * denoiseClip:   An optional, pre calmed clip. This one should be "dead calm".
#                  If none is given, a clip is generated with FFT3DFilter
# * sigma:         FFT3DFilter filter strength
#                  Not used if a denoised clip is given
# * blockWidth:    FFT3DFilter block width
# * blockHeigth:   FFT3DFilter block width
# * sigma2:        FFT3DFilter sigma2 parameter
#                  Not used if a denoised clip is given
# * sigma3:        FFT3DFilter sigma3 parameter
#                  Not used if a denoised clip is given
# * sigma4:        FFT3DFilter sigma4 parameter
#                  Not used if a denoised clip is given
# * overlapWidth:  FFT3DFilter overlap width parameter
#                  Not used if a denoised clip is given
# * overlapHeight: FFT3DFilter overlap height parameter
#                  Not used if a denoised clip is given
# * blockSize:     MVTools Analyse block size
# * pel:           MVTools Analyse subpixel accurancy
# * overlapValue:  MVTools Analyse overlap parameter
# * degrain:       Amount of MVTools degrain vectors used.
#                  Valid values are: 1, 2 and 3
# * maxPxChange:   Limit the maximum allowed pixel change
# * thrDegrain1:   MVTools degrain SAD threshold in stage 1
# * thrDegrain2:   MVTools degrain SAD threshold in stage 2
# * HQ:            Adjust the filtering level:
#                  * 0: disable any prefiltering (not recommneded)
#                  * 1: extra prefiltering step
#                  * 2: extra pre- and postfiltering step

def TemporalDegrain(          \
      inpClip: vs.VideoNode                 \
    , denoiseClip: Optional[vs.VideoNode]   = None    \
    , sigma: int         = 16      \
    , blockWidth: int    = 16      \
    , blockHeight: int   = 16      \
    , sigma2: Optional[float]        = None    \
    , sigma3: Optional[float]        = None    \
    , sigma4: Optional[float]        = None    \
    , overlapWidth: Optional[int]  = None    \
    , overlapHeight: Optional[int] = None    \
    , blockSize: int     = 16      \
    , pel: int           = 2       \
    , overlapValue: Optional[int]  = None    \
    , degrain: int       = 2       \
    , maxPxChange: int   = 255     \
    , thrDegrain1: int   = 400     \
    , thrDegrain2: int   = 300     \
    , HQ: int            = 1       \
    , tools: Optional[Mapping[str, str]]         = None    \
)  -> vs.VideoNode:

    if int(degrain) != degrain or degrain < 1 or degrain > 3:
        raise SyntaxError(\
            "Invalid degrain paramter! Must be 1, 2 or 3 (given as int)")

    neutral = 1 << (inpClip.format.bits_per_sample - 1)

    # Set the default value of not given values
    if sigma2 is None:
        sigma2 = sigma * 0.625
    if sigma3 is None:
        sigma3 = sigma * 0.375
    if sigma4 is None:
        sigma4 = sigma * 0.250
    if overlapWidth is None:
        overlapWidth = blockWidth // 2
    if overlapHeight is None:
        overlapHeight = blockHeight // 2
    if overlapValue is None:
        overlapValue = blockSize // 2

    # Input adjustments
    sigma2 = math.floor(sigma2)
    sigma3 = math.floor(sigma3)
    sigma4 = math.floor(sigma4)
    if overlapValue * 2 > blockSize:
        overlapValue = blockSize // 2

    # Taking care of a missing denoising clip and use of fft3d to determine it
    if denoiseClip is None:
        denoiseClip = tool_function(tools, 'fft3d', 'FFT3D')(inpClip, sigma=sigma\
            , sigma2=sigma2, sigma3=sigma3, sigma4=sigma4, bw=blockWidth\
            , bh=blockHeight, ow=overlapWidth, oh=overlapHeight)

    # If HQ is activated, do an additional denoising
    if HQ > 0:
        filterClip = denoiseClip.hqdn3d.Hqdn3d(4,3,6,3)
    else:
        filterClip = denoiseClip

    # "spat" is a prefiltered clip which is used to limit the effect of the 1st
    # MV-denoise stage. For simplicity, we just use the same FFT3DFilter.
    # There's lots of other possibilities.
    spatD = core.std.MakeDiff(inpClip, filterClip)

    # Motion vector search (With very basic parameters. Add your own parameters
    # as needed.)
    MV = get_mv(tools)
    srchSuper = MV.Super(filterClip, pel=pel, blksize=blockSize, overlap=overlapValue)

    if degrain == 3:
        bvec3 = MV.Analyse(srchSuper, isb=True, delta=3, blksize=blockSize\
            , overlap=overlapValue)
        fvec3 = MV.Analyse(srchSuper, isb=False, delta=3, blksize=blockSize\
            , overlap=overlapValue)

    if degrain >= 2:
        bvec2 = MV.Analyse(srchSuper, isb=True, delta=2, blksize=blockSize\
            , overlap=overlapValue)
        fvec2 = MV.Analyse(srchSuper, isb=False, delta=2, blksize=blockSize\
            , overlap=overlapValue)

    bvec1 = MV.Analyse(srchSuper, isb=True, delta=1, blksize=blockSize\
        , overlap=overlapValue)
    fvec1 = MV.Analyse(srchSuper, isb=False, delta=1, blksize=blockSize\
        , overlap=overlapValue)

    # First MV-denoising stage. Usually here's some temporal-medianfiltering
    # going on. For simplicity, we just use MVDegrain.
    inpSuper = MV.Super(inpClip, pel=2, levels=1, blksize=blockSize, overlap=overlapValue)
    if degrain == 3:
        nr1 = MV.Degrain3(inpClip, inpSuper, bvec1, fvec1, bvec2, fvec2\
            , bvec3, fvec3, thsad=thrDegrain1, limit=maxPxChange)
    elif degrain == 2:
        nr1 = MV.Degrain2(inpClip, inpSuper, bvec1, fvec1, bvec2, fvec2\
            , thsad=thrDegrain1, limit=maxPxChange)
    else:
        nr1 = MV.Degrain1(inpClip, inpSuper, bvec1, fvec1\
            , thsad=thrDegrain1, limit=maxPxChange)
    nr1Diff = core.std.MakeDiff(inpClip, nr1)

    # Limit NR1 to not do more than what "spat" would do.
    EXPR = get_expr(tools)
    dd = EXPR([spatD, nr1Diff], expr=[f'x {neutral} - abs y {neutral} - abs < x y ?'])
    nr1X = core.std.MakeDiff(inpClip, dd, planes=0)

    # Second MV-denoising stage
    nr1x_super = MV.Super(nr1X, pel=2, levels=1, blksize=blockSize, overlap=overlapValue)

    if degrain == 3:
        nr2 = MV.Degrain3(nr1X, nr1x_super, bvec1, fvec1, bvec2, fvec2\
            , bvec3, fvec3, thsad=thrDegrain2, limit=maxPxChange)
    elif degrain == 2:
        nr2 = MV.Degrain2(nr1X, nr1x_super, bvec1, fvec1, bvec2, fvec2\
            , thsad=thrDegrain2, limit=maxPxChange)
    else:
        nr2 = MV.Degrain1(nr1X, nr1x_super, bvec1, fvec1\
            , thsad=thrDegrain2, limit=maxPxChange)

    # Temporal filter to remove the last bits of dancinc pixels, YMMV.
    if HQ >= 2:
        nr2 = nr2.hqdn3d.Hqdn3d(0,0,4,1)

    # Contra-sharpening: sharpen the denoised clip, but don't add more than
    # what was removed previously.
    # Here: A simple area-based version with relaxed restriction. The full
    # version is more complicated.
    return ContraSharpening(nr2, inpClip, tools=tools)

def MLDegrain(clip: vs.VideoNode, scale1: float = 1.5, scale2: int = 2, thSAD: int = 400, tr: int = 3, rec: bool = False, chroma: bool = True, soft: Sequence[float] = [0]*3, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Multi-Level MDegrain
    Multi level in the sense of using multiple scalings.
    The observation was that when downscaling the source to a smallish resolution, then a vanilla MDegrain can produce a very stable result. 
    Hence, it's an obvious approach to first make a small-but-stable-denoised clip, and then work the way upwards to the original resolution.
    From: https://forum.doom9.org/showthread.php?p=1512413 by Didée

    Args:
        scale1 (float) - Scaling factor between original and medium scale
        scale2 (float) - Scaling factor between medium and small scale
        tr     (int)   - Strength of the denoising (1-24).
        thSAD  (int)   - Soft threshold of block sum absolute differences.
                         Low value can result in staggered denoising,
                         High value can result in ghosting and artifacts.
        rec    (bool)  - Recalculate the motion vectors to obtain more precision.
        chroma (bool)  - Whether to process chroma.
        soft (float[]) - [small, medium, original] ranges from 0 to 1, 0 means disabled, 1 means 100% strength.
                         Do slight sharpening where motionmatch is good, do slight blurring where motionmatch is bad.
    """

    isFLOAT = clip.format.sample_type == vs.FLOAT

    if not isinstance(clip, vs.VideoNode) or clip.format.color_family not in [vs.GRAY, vs.YUV]:
        raise TypeError('MLDegrain: This is not a GRAY or YUV clip!')
    
    if tr > 3 and not isFLOAT:
        raise TypeError("MLDegrain: DegrainN is only available in float")

    w = clip.width
    h = clip.height
    w1 = m4(w / scale1)
    h1 = m4(h / scale1)
    w2 = m4(w1 / scale2)
    h2 = m4(h1 / scale2)
    sm1 = clip.resize.Bicubic(w1, h1) # medium scale
    sm2 = sm1.resize.Bicubic(w2, h2)  # small scale
    D12 = core.std.MakeDiff(sm2.resize.Bicubic(w1, h1), sm1) # residual of (small)<>(medium)
    D10 = core.std.MakeDiff(sm1.resize.Bicubic(w, h), clip)  # residual of (medium)<>(original)
    lev2 = MLD_helper(sm2, sm2, tr, thSAD, rec, chroma, soft[0], tools=tools) # Filter on smalle scale
    up1 = lev2.resize.Bicubic(w1, h1)
    up2 = up1.resize.Bicubic(w, h)
    M1 = MLD_helper(D12, up1, tr, thSAD, rec, chroma, soft[1], tools=tools)   # Filter on medium scale
    lev1 = core.std.MakeDiff(up1, M1)
    up3 = lev1.resize.Bicubic(w, h)
    M2 = MLD_helper(D10, up2, tr, thSAD, rec, chroma, soft[2], tools=tools)   # Filter on original scale

    return core.std.MakeDiff(up3, M2)


def MLD_helper(clip: vs.VideoNode, srch: vs.VideoNode, tr: int, thSAD: int, rec: bool, chroma: bool, soft: float, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """ Helper function used in Multi-Level MDegrain"""

    if not isinstance(clip, vs.VideoNode) or clip.format.color_family not in [vs.GRAY, vs.YUV]:
        raise TypeError('MLD_helper: This is not a GRAY or YUV clip!')
    
    isFLOAT = clip.format.sample_type == vs.FLOAT
    isGRAY = clip.format.color_family == vs.GRAY
    MV = get_mv(tools)
    S = MV.Super
    bs = 32 if clip.width > 2400 else 16 if clip.width > 960 else 8
    pel = 1 if clip.width > 960 else 2
    truemotion = False if clip.width > 960 else True
    chroma = False if isGRAY else chroma
    planes = [0, 1, 2] if chroma else [0]
    plane = 4 if chroma else 0

    analyse_args: Dict[str, Any] = dict(blksize=bs, overlap=bs//2, search=5, chroma=chroma, truemotion=truemotion)
    recalculate_args: Dict[str, Any] = dict(blksize=bs//2, overlap=bs//4, search=5, chroma=chroma, truemotion=truemotion)
    # Both supers share the grid (and, on mvutensils, the padding for the refine pass).
    super_args: Dict[str, Any] = dict(hpad=bs, vpad=bs, pel=pel, blksize=bs, overlap=bs//2, recalculate=[recalculate_args] if rec else None)
    sup1 = S(DitherLumaRebuild(srch, 1, tools=tools), sharp=1, rfilter=4, **super_args)

    if soft > 0:
        if clip.width > 1280:
            RG = core.std.Convolution(clip, matrix=[1, 1, 1, 1, 1, 1, 1, 1, 1], planes=planes)
        elif clip.width > 640:
            RG = core.std.Convolution(clip, matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1], planes=planes)
        else:
            RG = MinBlur(clip, 1, planes, tools=tools)
        RG = core.std.Merge(clip, RG, [soft] if chroma or isGRAY else [soft, 0]) if soft < 1 else RG
        EXPR = get_expr(tools)
        sup2 = S(EXPR([clip, RG], ['x dup y - +'] if chroma or isGRAY else ['x dup y - +', '']), levels=1, rfilter=1, **super_args)
    else:
        RG = clip
        sup2 = S(clip, levels=1, rfilter=1, **super_args)

    # AnalyseMany returns [bv1, fv1, bv2, fv2, ...] directly; MV.Degrain() picks Degrain1/2/3/N
    # (or mvu.Degrain for any radius) from how many vectors it's given.
    vecs = MV.AnalyseMany(sup1, radius=tr, **analyse_args)
    if rec:
        vecs = MV.Recalculate(sup1, vecs, **recalculate_args)

    return MV.Degrain(RG, sup2, *vecs, thsad=thSAD, plane=plane, centre_from_clip=soft > 0)


def TemporalDegrain2(clip: vs.VideoNode, degrainTR: int = 1, degrainPlane: int = 4, grainLevel: int = 2, grainLevelSetup: bool = False, meAlg: int = 4, meAlgPar: Optional[int] = None, meSubpel: Optional[int] = None, meBlksz: Optional[int] = None, meTM: bool = False,
    limitSigma: Optional[float] = None, limitBlksz: Optional[int] = None, fftThreads: Optional[int] = None, postFFT: int = 0, postTR: int = 1, postSigma: int = 1, postMix: int = 0, postBlkSize: Optional[int] = None, knlDevId: int = 0, ppSAD1: Optional[float] = None, ppSAD2: Optional[float] = None, 
    ppSCD1: Optional[float] = None, thSCD2: int = 128, DCT: int = 0, SubPelInterp: int = 2, SrchClipPP: Optional[int] = None, GlobalMotion: bool = True, ChromaMotion: bool = True, rec: bool = False, extraSharp: bool = False, outputStage: int = 2, neo: bool = True,
    tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Temporal Degrain Updated by ErazorTT                               
                                                                          
    Based on function by Sagekilla, idea + original script created by Didee
    Works as a simple temporal degraining function that'll remove             
    MOST or even ALL grain and noise from video sources,                      
    including dancing grain, like the grain found on 300.                     
    Also note, the parameters don't need to be tweaked much.                  
                                                                           
    Required plugins:                                                         
    FFT3DFilter: https://github.com/myrsloik/VapourSynth-FFT3DFilter   
    Motion estimation/compensation goes through MV, which uses mvutensils
    (https://github.com/myrsloik/mvutensils) automatically when it's loaded, and
    otherwise falls back to MVtools(sf): https://github.com/dubhater/vapoursynth-mvtools
    (https://github.com/IFeelBloated/vapoursynth-mvtools-sf)
                                                                           
    Optional plugins:                                                         
    dfttest: https://github.com/HomeOfVapourSynthEvolution/VapourSynth-DFTTest            
    KNLMeansCL: https://github.com/Khanattila/KNLMeansCL

    recommendations to be followed for each new movie:
      1. start with default settings
      2. if less denoising is needed set grainLevel to 0, if you need more degraining start over reading at next paragraph
      3. if you need even less denoising:
         - EITHER: set outputStage to 1 or even 0 (faster)
         - OR: use the postMix setting and increase the value from 0 to as much as 100 (slower)

    recommendations for strong degraining: 
      1. start with default settings
      2. search the noisiest* patch of the entire movie, enable grainLevelSetup (=true), zoom in as much as you can and prepare yourself for pixel peeping. (*it really MUST be the noisiest region where you want this filter to be effective)
      3. compare the output on this noisy* patch of your movie with different settings of grainLevel (0 to 3) and use the setting where the noise level is lowest (irrespectable of whether you find this to be too much filtering).
         If multiple grainLevel settings yield comparable results while grainLevelSetup=true and observing at maximal zoom be sure to use the lowest setting! If you're unsure leave it at the default (2), your result might no be optimal, but it will still be great.
      4. disable grainLevelSetup (=false), or just remove this argument from the function call. Now revert the zoom and look from a normal distance at different scenes of the movie and decide if you like what you see.
      5. if more denoising is needed try postFFT=1 with postSigma=1, then tune postSigma (obvious blocking and banding of regions in the sky are indications of a value which is at least a factor 2 too high)
      6. if you would need a postSigma of more than 2, try first to increase degrainTR to 2. The goal is to balance the numerical values of postSigma and degrainTR, some prefer more simga and others more TR, it's up to you. However, do not increase degrainTR above 1/8th of the fps (at 24fps up to 3).
      7. if you cranked up postSigma higher than 3 then try postFFT=3 instead. Also if there are any issues with banding then try postFFT=3.
      8. if the luma is clean but you still have visible chroma noise then you can adjust postSigmaC which will separately clean the chroma planes (at a considerable amount of processing speed).

    use only the following knobs (all other settings should already be where they need to be):
      - degrainTR (1), temporal radius of degrain, usefull range: min=default=1, max=fps/8. Higher values do clean the video more, but also increase probability of wrongly identified motion vectors which leads to washed out regions
      - grainLevel (2), if input noise level is relatively low set this to 0, if its unusually high you might need to increase it to 3. The right setting must be found using grainLevelSetup=true while all other settings are at default. Set this setting such that the noise level is lowest.
      - grainLevelSetup (false), only to be used while finding the right setting for grainLevel. This will skip all your other settings!
      - postFFT (0), if you want to remove absolutely all remaining noise suggestion is to use 1 or 2 (ff3dfilter) or for slightly higher quality at the expense of potentially worse speed 3 (dfttest). 4 is KNLMeansCL. 0 is simply RemoveGrain(1)
      - postSigma (1), increase it to remove all the remaining noise you want removed, but do not increase too much since unnecessary high values have severe negative impact on either banding and/or sharpness
      - degrainPlane (4), if you just want to denoise only the chroma use 3 (this helps with compressability while the clip is almost identical to the original)
      - outputStage (2), if the degraining is too strong, you can output earlier stages
      - postMix (0), if the degraining is too strong, increase the value going from 0 to 100
      - fftThreads (1), usefull if you have processor cores to spare, increasing to 2 will probably help a little with speed.
      - rec (false), enables use of Recalculate for refining motion analysis. Enable for higher quality motion estimation but lower performance.
    
    Changelog
    December 21, 2022 - based on v2.6.3 of Avisynth version (Adub/adworacz):
        Feature:
        - Add support for grainLevel and grainLevelSetup, with associated
          autotunning, in alignment with AVS version.
        - Add postMix support, for mixing in grain again, in alignment with AVS
          version.
        - Add outputStage support, which enables outputting a clip at different
          stages of the denoising process, in alignment with AVS version.
        - Update documentation based on AVS version.
        - Add support for postBlkSize, in alignment with AVS version.
        - all ppSAD* and ppSCD* variables are autotuned based on grain level.

        Changes:
        - Set meAlg default to 4 to match the AVS version, should be a nice
          speed improvement for a small drop in quality.
        - Set degrainTR default to 1 to match the AVS version. Better aligns
          with use of new grainLevel arg as well.
        - Tune meAlgPar to match Dogway's latest AVS SMDegrain settings.
        - Adjust MSuper settings to better align with AVS version. More work required.
        - Minor code cleanup.
        - Renamed internal 'i' variable to `bitDepthMultiplier`

        Bug Fixes:
        - Fix hpad/vpad bug, which wasn't taking blocksize into effect before.
        - Fix bug with postFFT 4, KNLMeansCL args.
        - Removed weird bitdepth scaling of sigma values using internal `i`
          variable, which caused crazy sigma values to be used. Sigma is
          bitdepth indepenent, so don't know why it was ever used.

    December 22, 2022 (Adub/adworacz): 
        - Removed internal LSAD and PLevel params, as they simply restated the existing MVtools defaults.
        - Fixed `rec` behavior with properly tuned recalculate args and a dedicated super clip with levels=1.

    TODO:
        - Add support for BM3D (CPU/CUDA), dfttest2 (CPU/CUDA)
        - Investigate usage of rfilter=4. AVS version doesn't have it. MCTemporalDenoise uses 4 if refine else 2, SMDegrain uses 3 or default (2).
    """

    if not isinstance(clip, vs.VideoNode) or clip.format.color_family not in [vs.GRAY, vs.YUV]:
        raise TypeError("TemporalDegrain2: This is not a GRAY or YUV clip!")
    
    w = clip.width
    h = clip.height
    bd = clip.format.bits_per_sample
    isFLOAT = clip.format.sample_type == vs.FLOAT
    isGRAY = clip.format.color_family == vs.GRAY
    # Seems to be used for some kind of bit depth scaling...
    bitDepthMultiplier = 0.00392 if isFLOAT else 1 << (bd - 8)
    mid = 0.5 if isFLOAT else 1 << (bd - 1)
    MV = get_mv(tools)
    S = MV.Super
    C = MV.Compensate

    RG = get_rg(is_float=isFLOAT, tools=tools)

    if meAlgPar is None:
        # radius/range parameter for the motion estimation algorithms
        # AVS version uses the following, but values seemed to be based on an
        # incorrect understanding of the MVTools motion seach algorithm, mistaking 
        # it for the exact x264 behavior.
        # meAlgPar = [2,2,2,2,16,24,2,2][meAlg] 
        # Using Dogway's SMDegrain options here instead of the TemporalDegrain2 AVSI versions, which seem wrong.
        meAlgPar = 5 if rec and meTM else 2

    longlat = max(w, h)
    shortlat = min(w, h)
    # Scale grainLevel from -2-3 -> 0-5
    grainLevel = grainLevel + 2

    if (longlat<=1050 and shortlat<=576):
        autoTune = 0
    elif (longlat<=1280 and shortlat<=720):
        autoTune = 1
    elif (longlat<=2048 and shortlat<=1152):
        autoTune = 2
    else:
        autoTune = 3

    ChromaNoise = (degrainPlane > 0)
    
    if meSubpel is None:
        meSubpel = [4, 2, 2, 1][autoTune]
    
    if meBlksz is None:
        meBlksz = [8, 8, 16, 32][autoTune]

    limitAT = [-1, -1, 0, 0, 0, 1][grainLevel] + autoTune + 1

    if limitSigma is None:
        limitSigma = [6,8,12,16,32,48][limitAT]
    
    if limitBlksz is None:
        limitBlksz = [12,16,24,32,64,96][limitAT]

    if SrchClipPP is None:
        SrchClipPP = [0,0,0,3,3,3][grainLevel]

    if isGRAY:
        ChromaMotion = False
        ChromaNoise = False
        degrainPlane = 0
    
    if degrainPlane == 0:
        fPlane = [0]
    elif degrainPlane == 1:
        fPlane = [1]
    elif degrainPlane == 2:
        fPlane = [2]
    elif degrainPlane == 3:
        fPlane = [1, 2]
    else:
        fPlane = [0, 1, 2]

    if postFFT <= 0:
        postTR = 0

    if postFFT == 3:
        postTR = min(postTR, 7)

    if postFFT in [1, 2]:
        postTR = min(postTR, 2)

    if postBlkSize is None:
        postBlkSize = [0,48,32,12,0,0][postFFT]

    if grainLevelSetup:
        outputStage = 0
        degrainTR = 3
        
    rad = 3 if extraSharp else None
    mat = [1, 2, 1, 2, 4, 2, 1, 2, 1]
    hpad = meBlksz
    vpad = meBlksz
    postTD  = postTR * 2 + 1
    maxTR = max(degrainTR, postTR)
    Overlap = meBlksz / 2
    Lambda = (1000 if meTM else 100) * (meBlksz ** 2) // 64
    PNew = 50 if meTM else 25

    ppSAD1 = ppSAD1 if ppSAD1 is not None else [3,5,7,9,11,13][grainLevel]
    ppSAD2 = ppSAD2 if ppSAD2 is not None else [2,4,5,6,7,8][grainLevel]
    ppSCD1 = ppSCD1 if ppSCD1 is not None else [3,3,3,4,5,6][grainLevel]

    if DCT == 5:
        #rescale threshold to match the SAD values when using SATD
        ppSAD1 *= 1.7
        ppSAD2 *= 1.7
        # ppSCD1 - this must not be scaled since scd is always based on SAD independently of the actual dct setting

    #here the per-pixel measure is converted to the per-8x8-Block (8*8 = 64) measure MVTools is using
    thSAD1 = int(ppSAD1 * 64)
    thSAD2 = int(ppSAD2 * 64)
    thSCD1 = int(ppSCD1 * 64)
    CMplanes = [0, 1, 2] if ChromaMotion else [0]
    
    if maxTR > 3 and not isFLOAT:
        raise ValueError("TemporalDegrain2: maxTR > 3 requires input of float sample type")

    EXPR = get_expr(tools)
    
    if SrchClipPP == 1:
        spatialBlur = core.resize.Bilinear(clip, m4(w/2), m4(h/2)).std.Convolution(matrix=mat, planes=CMplanes).resize.Bilinear(w, h)
    elif SrchClipPP > 1:
        if (TCANNY := get_tcanny(tools)) is not None:
          spatialBlur = TCANNY(clip, sigma=2, mode=-1, planes=CMplanes)
        else:
          spatialBlur = _boxblur_fn(tools)(clip, planes=CMplanes, hradius=2, hpasses=3, vradius=2, vpasses=3)
        spatialBlur = core.std.Merge(spatialBlur, clip, [0.1] if ChromaMotion or isGRAY else [0.1, 0])
    else:
        spatialBlur = clip
    if SrchClipPP < 3:
        srchClip = spatialBlur
    else:
        expr = 'x {a} + y < x {b} + x {a} - y > x {b} - x y + 2 / ? ?'.format(a=7*bitDepthMultiplier, b=2*bitDepthMultiplier)
        srchClip = EXPR([spatialBlur, clip], [expr] if ChromaMotion or isGRAY else [expr, ''])

    analyse_args: Dict[str, Any] = dict(blksize=meBlksz, overlap=Overlap, search=meAlg, searchparam=meAlgPar, pelsearch=meSubpel, truemotion=meTM, lambda_=Lambda, pnew=PNew, global_=GlobalMotion, dct=DCT, chroma=ChromaMotion)
    recalculate_args: Dict[str, Any] = dict(thsad=thSAD1 // 2, blksize=max(meBlksz // 2, 4), overlap=max(Overlap // 2, 2), search=meAlg, searchparam=meAlgPar, truemotion=meTM, lambda_=Lambda/4, pnew=PNew, dct=DCT, chroma=ChromaMotion)
    # On mvutensils the supers are padded for the refine grid too; every super below shares these args.
    super_args: Dict[str, Any] = dict(pel=meSubpel, hpad=hpad, vpad=vpad, sharp=SubPelInterp, chroma=ChromaMotion, blksize=meBlksz, overlap=Overlap, recalculate=[recalculate_args] if rec else None)

    lumaRebuild = DitherLumaRebuild(srchClip, s0=1, chroma=ChromaMotion, tools=tools)

    srchSuper = S(lumaRebuild, rfilter=4, **super_args)
    recSuper = S(lumaRebuild, levels=1, **super_args)
    
    # AnalyseMany gives [bv1, fv1, bv2, fv2, ...] in one shot (mvu.AnalyseMany on mvutensils,
    # a plain Analyse loop on the legacy backend) - one shared list covers both the degrain
    # stages (first degrainTR pairs) and the post-filter compensation window (first postTR pairs).
    if maxTR > 0:
        vecs = MV.AnalyseMany(srchSuper, radius=maxTR, **analyse_args)
        if rec:
            vecs = MV.Recalculate(recSuper, vecs, **recalculate_args)
        degrainVecs = vecs[:2 * degrainTR]
        postVecs = vecs[:2 * postTR]
    #---------------------------------------
    # Degrain
    # "spat" is a prefiltered clip which is used to limit the effect of the 1st MV-denoise stage.
    if degrainTR > 0:
        s2 = limitSigma * 0.625
        s3 = limitSigma * 0.375
        s4 = limitSigma * 0.250
        ovNum = [4, 4, 4, 3, 2, 2][grainLevel]
        ov = 2 * round(limitBlksz / ovNum * 0.5)

        # neo=False keeps the original FFT3DFilter where it is loaded
        fft3d = tool_function(tools, 'fft3d', 'FFT3D', None if neo else ('fft3dfilter', 'neo_fft'))
        spat =fft3d(clip, planes=fPlane, sigma=limitSigma, sigma2=s2, sigma3=s3, sigma4=s4, bt=3, bw=limitBlksz, bh=limitBlksz, ow=ov, oh=ov, ncpu=fftThreads)
        spatD  = core.std.MakeDiff(clip, spat)
  
    # Update super args for all other motion analysis
    super_args |= dict(levels=1)

    # First MV-denoising stage. Usually here's some temporal-medianfiltering going on.
    # For simplicity, we just use MDegrain.
    if degrainTR > 0:
        supero = S(clip, **super_args)
        NR1 = MV.Degrain(clip, supero, *degrainVecs, plane=degrainPlane, thsad=thSAD1, thscd1=thSCD1, thscd2=thSCD2)

    # Limit NR1 to not do more than what "spat" would do.
    if degrainTR > 0:
        NR1D = core.std.MakeDiff(clip, NR1)
        expr = 'x abs y abs < x y ?' if isFLOAT else f'x {mid} - abs y {mid} - abs < x y ?'
        DD   = EXPR([spatD, NR1D], [expr])
        NR1x = core.std.MakeDiff(clip, DD, [0])
    else:
        NR1x = clip
  
    # Second MV-denoising stage. We use MDegrain.
    if degrainTR > 0:
        NR1x_super = S(NR1x, **super_args)
        NR2 = MV.Degrain(NR1x, NR1x_super, *degrainVecs, plane=degrainPlane, thsad=thSAD2, thscd1=thSCD1, thscd2=thSCD2)
    else:
        NR2 = clip
    
    #---------------------------------------
    # post FFT
    if postTR > 0:
        fullSuper = S(NR2, **super_args)
        # postVecs is [bv1, fv1, ..., bv<postTR>, fv<postTR>]; interleave farthest-forward .. NR2 .. nearest..farthest-backward.
        fwdComp = [C(NR2, fullSuper, postVecs[2 * (d - 1) + 1], thsad=thSAD2, thscd1=thSCD1, thscd2=thSCD2) for d in range(postTR, 0, -1)]
        bwdComp = [C(NR2, fullSuper, postVecs[2 * (d - 1)], thsad=thSAD2, thscd1=thSCD1, thscd2=thSCD2) for d in range(1, postTR + 1)]
        noiseWindow = core.std.Interleave(fwdComp + [NR2] + bwdComp)
    else:
        noiseWindow = NR2
    
    if postFFT == 3:
        # The GPU implementations only cover sbsize == 16; DFTTest() falls back on its own.
        dnWindow = DFTTest(noiseWindow, sigma=postSigma*4, tbsize=postTD, planes=fPlane, sbsize=postBlkSize, sosize=int(postBlkSize*9/12), tools=tools)
    elif postFFT == 4:
      if ChromaNoise:
        dnWindow = KNLMeansCL(noiseWindow, d=postTR, a=2, h=postSigma/2, device_id=knlDevId, tools=tools)
      else:
        dnWindow = NLMeans(noiseWindow, d=postTR, a=2, h=postSigma/2, device_id=knlDevId, tools=tools)
    elif postFFT > 0:
        # postFFT 1 is FFT3D, anything else keeps the original FFT3DFilter where it is loaded
        fft3d = tool_function(tools, 'fft3d', 'FFT3D', None if postFFT == 1 else ('fft3dfilter', 'neo_fft'))
        dnWindow =fft3d(noiseWindow, sigma=postSigma, planes=fPlane, bt=postTD, ncpu=fftThreads, bw=postBlkSize, bh=postBlkSize)
    else:
        dnWindow = RG(noiseWindow, mode=1)
    
    if postTR > 0:
        dnWindow = dnWindow[postTR::postTD]

    sharpened = ContraSharpening(dnWindow, clip, rad, tools=tools)

    if postMix > 0:
        sharpened = EXPR([clip,sharpened],f"x {postMix} * y {100-postMix} * + 100 /")

    return [NR1x, NR2, sharpened][outputStage]



# Helpers    

""" From https://gist.github.com/4re/b5399b1801072458fc80#file-mcdegrainsharp-py 
"""

def _sharpen(clip: vs.VideoNode, strength: float, planes: Optional[Union[int, Sequence[int]]], tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    core = vs.core
    if (TCANNY := get_tcanny(tools)) is not None:
      blur = TCANNY(clip, sigma=strength, mode=-1, planes=planes)
    else:
      radius = max(1, round(strength * 1.5))
      blur = _boxblur_fn(tools)(clip, planes=planes, hradius=radius, hpasses=3, vradius=radius, vpasses=3)
    EXPR = get_expr(tools)
    return EXPR([clip, blur], "x x + y -")


def mcdegrainsharp(clip: vs.VideoNode, frames: int = 2, bblur: float = 0.3, csharp: float = 0.3, bsrch: bool = True, thsad: int = 400, plane: int = 4, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Based on MCDegrain By Didee:
    http://forum.doom9.org/showthread.php?t=161594
    Also based on DiDee observations in this thread:
    http://forum.doom9.org/showthread.php?t=161580
    "Denoise with MDegrainX, do slight sharpening where motionmatch is good,
    do slight blurring where motionmatch is bad"

    In areas where MAnalyse cannot find good matches,
    the blur() will be dominant.
    In areas where good matches are found,
    the sharpen()'ed pixels will overweight the blur()'ed pixels
    when the pixel averaging is performed.

    Args:
        frames (int): Strength of the denoising (1-3).
        bblur (float): Strength of the blurring for bad motion matching areas.
        csharp (float): Strength of the sharpening for god motion match areas.
        bsrch (bool): Blur the clip for the super clip for the motion search.
        thsad (int): Soft threshold of block sum absolute differences.
            Low values can result in staggered denoising,
            large values can result in ghosting and artefacts.
        plane (int): Sets processed color plane:
            0 - luma, 1 - chroma U, 2 - chroma V, 3 - both chromas, 4 - all.
    """

    core = vs.core

    if bblur > 1.58 or bblur < 0.0:
        raise ValueError('"bblur" must be between 0.0 and 1.58')
    if csharp > 1.0 or csharp < 0.0:
        raise ValueError('"csharp" must be between 0.0 and 1.0')

    blksize = 16 if clip.width > 960 else 8
    bblur = ((bblur * 2.83) / 1.58)
    csharp = ((csharp * 2.83) / 1.0)

    if clip.format.color_family == vs.GRAY:
        plane = 0

    if plane == 3:
        planes = [1, 2]
    elif plane == 4:
        planes = [0, 1, 2]
    else:
        planes = plane

    if (TCANNY := get_tcanny(tools)) is not None:
        c2 = TCANNY(clip, sigma=bblur, mode=-1, planes=planes)
    else:
        radius = max(1, round(bblur * 1.5))
        c2 = _boxblur_fn(tools)(clip, planes=planes, hradius=radius, hpasses=3, vradius=radius, vpasses=3)

    MV = get_mv(tools)
    if bsrch is True:
        super_a = MV.Super(c2, pel=2, sharp=1, overlap=blksize//2, blksize=blksize)
    else:
        super_a = MV.Super(clip, pel=2, sharp=1, overlap=blksize//2, blksize=blksize)

    super_rend = MV.Super(_sharpen(clip, csharp, planes=planes, tools=tools), pel=2, sharp=1, levels=1, overlap=blksize//2, blksize=blksize)

    # Motion analysis
    if hasattr(MV, "AnalyseMany"):

        if frames == 1:
            mvbw1, mvfw1 = MV.AnalyseMany(super_a, radius=1, delta=1, overlap=blksize//2, blksize=blksize)

        elif frames == 2:
            mvbw1, mvfw1, mvbw2, mvfw2 = MV.AnalyseMany(super_a, radius=2, delta=1, overlap=blksize//2, blksize=blksize)

        elif frames == 3:
            mvbw1, mvfw1, mvbw2, mvfw2, mvbw3, mvfw3 = MV.AnalyseMany(super_a, radius=3, delta=1, overlap=blksize//2, blksize=blksize)

        else:
            raise ValueError('"frames" must be 1, 2 or 3.')

    else:
        
        mvbw1 = MV.Analyse(super_a, isb=True, delta=1, overlap=blksize//2, blksize=blksize)
        mvfw1 = MV.Analyse(super_a, isb=False, delta=1, overlap=blksize//2, blksize=blksize)

        if frames >= 2:
            mvbw2 = MV.Analyse(super_a, isb=True, delta=2, overlap=blksize//2, blksize=blksize)
            mvfw2 = MV.Analyse(super_a, isb=False, delta=2, overlap=blksize//2, blksize=blksize)

        if frames == 3:
            mvbw3 = MV.Analyse(super_a, isb=True, delta=3, overlap=blksize//2, blksize=blksize)
            mvfw3 = MV.Analyse(super_a, isb=False, delta=3, overlap=blksize//2, blksize=blksize)

    if frames == 1:
        last = MV.Degrain1(clip=c2, super=super_rend, mvbw=mvbw1, mvfw=mvfw1, thsad=thsad, plane=plane, centre_from_clip=True)

    elif frames == 2:
        last = MV.Degrain2(clip=c2, super=super_rend, mvbw=mvbw1, mvfw=mvfw1, mvbw2=mvbw2, mvfw2=mvfw2, thsad=thsad, plane=plane, centre_from_clip=True)

    elif frames == 3:
        last = MV.Degrain3(clip=c2, super=super_rend, mvbw=mvbw1, mvfw=mvfw1, mvbw2=mvbw2, mvfw2=mvfw2, mvbw3=mvbw3, mvfw3=mvfw3, thsad=thsad, plane=plane, centre_from_clip=True)

    else:
        raise ValueError('"frames" must be 1, 2 or 3.')

    return last