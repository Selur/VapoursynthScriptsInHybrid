from __future__ import annotations
import vapoursynth as vs
from functools import partial
from typing import Optional, Union, Sequence

from misc import MV, mt_clamp
from helpers import NNEDI3, get_expr, get_rg

core = vs.core

def CQTGMC(clip: vs.VideoNode, Sharpness: float=0.25, thSAD1: int=192, thSAD2: int=320, thSAD3: int=128, thSAD4: int=320, tff: bool=True, openCL: bool=False, boxed: bool=False) -> vs.VideoNode:
    # the _FieldBased flag wins over tff, the interpolators read it, too
    field_based = clip.get_frame(0).props.get('_FieldBased')
    if field_based in (1, 2):
        tff = field_based == 2

    # pad to mod64
    pHeight = (clip.height + 63) & ~63
    pWidth = (clip.width + 63) & ~63
    padded = Padding(clip, right=pWidth - clip.width, bottom=pHeight - clip.height)
    
    # spatial deinterlace
    X = 3 if tff else 2
    # openCL only reorders the search - NNEDI3 takes whichever implementation is loaded.
    spatial = NNEDI3(clip=padded, field=X, qual=2, gpu=openCL)

    # temporal deint
    bobbed = core.bwdif.Bwdif(clip=padded, field=X, edeint=spatial)

    RG = get_rg()
    # denoise
    denoised = RG(clip=bobbed, mode=12)
    if boxed:
        if hasattr(core,'vszip'):
          denoised = core.vszip.BoxBlur(clip=denoised)
        else:
          denoised = core.std.BoxBlur(clip=denoised)
    else:
        # the slightly larger source window makes fmtconv filter although the size stays the same
        denoised = core.fmtc.resample(clip=denoised, kernel="gauss", w=denoised.width, h=denoised.height, sw=denoised.width+0.0001, sh=denoised.height+0.0001, interlaced=False)
        denoised = core.resize.Bicubic(clip=denoised, format=bobbed.format, dither_type="error_diffusion")
    denoised = core.std.Merge(clipa=denoised, clipb=bobbed, weight=0.25)
    
    srchClip = denoised
    csuper = MV.Super(clip=denoised, blksize=64, overlap=32)
    bvec = MV.Analyse(csuper, isb=True, blksize=64, overlap=32)
    fvec = MV.Analyse(csuper, isb=False, blksize=64, overlap=32)
    Comp1 = MV.Compensate(clip=denoised, super=csuper, vectors=bvec, thsad=thSAD2)
    Comp2 = MV.Compensate(clip=denoised, super=csuper, vectors=fvec, thsad=thSAD2)
    denoised = core.std.Interleave([Comp1, denoised, Comp2])
    csuper = MV.Super(clip=denoised, blksize=64, overlap=32)
    bvec = MV.Analyse(csuper, isb=True, blksize=64, overlap=32)
    fvec = MV.Analyse(csuper, isb=False, blksize=64, overlap=32)
    Inter = MV.FlowInter(denoised, csuper, bvec, fvec, blend=False)
    
    a = core.std.SelectEvery(clip=Inter, cycle=3, offsets=0)
    b = core.std.SelectEvery(clip=Inter, cycle=3, offsets=1)
    Y = core.std.ShufflePlanes([srchClip], [0], vs.GRAY)
    diffclip = core.std.PlaneStats(Y, Y[0]+Y[0:-1])
    Y_trimmed = Y[1:]+Y[-1:]
    diffclip_trimmed = core.std.PlaneStats(Y_trimmed, Y_trimmed[0]+Y_trimmed[0:-1])
    
    def selectQTGMC(n: int, f: Sequence[vs.VideoFrame], a: vs.VideoNode, b: vs.VideoNode) -> vs.VideoNode:
        P = f[0].props['PlaneStatsDiff']
        N = f[1].props['PlaneStatsDiff']
        if N < P:
            return a
        else:
            return b
    
    srchClip = core.std.FrameEval(clip=srchClip, eval=partial(selectQTGMC, a=a, b=b), prop_src=[diffclip, diffclip_trimmed])
    
    csuper = MV.Super(clip=srchClip, blksize=8, overlap=4)
    bVec1 = MV.Analyse(super=csuper, isb=True, overlap=4, delta=1)
    fVec1 = MV.Analyse(super=csuper, isb=False, overlap=4, delta=1)
    csuper = MV.Super(clip=bobbed, levels=1, blksize=8, overlap=4)
    bComp1 = MV.Compensate(clip=bobbed, super=csuper, vectors=bVec1, thsad=thSAD3)
    fComp1 = MV.Compensate(clip=bobbed, super=csuper, vectors=fVec1, thsad=thSAD3)
    
    Inter = core.std.Interleave([
        bobbed.std.SeparateFields(tff=tff).std.SelectEvery(4, 0),
        fComp1.std.SeparateFields(tff=tff).std.SelectEvery(4, 1),
        bComp1.std.SeparateFields(tff=tff).std.SelectEvery(4, 2),
        bobbed.std.SeparateFields(tff=tff).std.SelectEvery(4, 3)
    ]) 
    
    weaved = core.std.DoubleWeave(clip=Inter)[::2]
    csuper = MV.Super(clip=weaved, levels=1, blksize=8, overlap=4)
    
    bComp1 = MV.Compensate(clip=weaved, super=csuper, vectors=bVec1, thsad=thSAD4)
    fComp1 = MV.Compensate(clip=weaved, super=csuper, vectors=fVec1, thsad=thSAD4)
    EXPR = get_expr()
    tMax = EXPR(clips=[weaved, bComp1], expr=['x y max'])
    tMax = EXPR(clips=[tMax, fComp1], expr=['x y max'])
    tMin = EXPR(clips=[weaved, bComp1], expr=['x y min'])
    tMin = EXPR(clips=[tMin, fComp1], expr=['x y min'])
    
    degrained = MV.Degrain1(clip=weaved, super=csuper, mvbw=bVec1, mvfw=fVec1, thsad=thSAD1)
    sharpen = core.std.MergeDiff(degrained, core.std.MakeDiff(degrained, RG(degrained, mode=20)))
    sharpen = mt_clamp(sharpen, tMax, tMin, Sharpness, Sharpness, [0])
    
    csuper = MV.Super(sharpen, levels=1, blksize=8, overlap=4)
    degrained = MV.Degrain1(clip=degrained, super=csuper, mvbw=bVec1, mvfw=fVec1, thsad=thSAD1, centre_from_clip=True)
    
    # Crop back to the original dimensions
    degrained = core.std.Crop(degrained, left=0, top=0, right=pWidth - clip.width, bottom=pHeight - clip.height)
    
    return degrained.std.SetFieldBased(0)

def Padding(input: vs.VideoNode, top: int=0, bottom: int=0, left: int=0, right: int=0, color: Optional[Sequence[int]] = None) -> vs.VideoNode:
    return input.std.AddBorders(left=left, right=right, top=top, bottom=bottom, color=color or [0] * input.format.num_planes)
