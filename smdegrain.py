from __future__ import annotations
import vapoursynth as vs
from vapoursynth import core

from typing import Sequence, Union, Optional, Any, Dict, List, Mapping


import math
import warnings

from helpers import scale, cround, Padding, DitherLumaRebuild, DFTTest, GetPlane, KNLMeansCL, get_expr, is_limited_range, BM3D, bm3d_implementation, pick_tool
from misc import get_mv, MinBlur
from gaussblur import GaussBlur
from sharpen import LSFmod, ContraSharpening
from nnedi3_resample import nnedi3_resample


################################################################################################
###                                                                                          ###
###                           Simple MDegrain Mod - SMDegrain()                              ###
###                                                                                          ###
###                       Mod by Dogway - Original idea by Caroliano                         ###
###                                                                                          ###
###          Special Thanks: Sagekilla, Didée, cretindesalpes, Gavino and MVtools people     ###
###                                                                                          ###
###                       v3.1.2d (Dogway's mod) - 21 July 2015                              ###
###                                                                                          ###
################################################################################################
###
### General purpose simple degrain function. Pure temporal denoiser. Basically a wrapper(function)/frontend of mvtools2+mdegrain
### with some added common related options. Goal is accessibility and quality but not targeted to any specific kind of source.
### The reason behind is to keep it simple so aside masktools2 you will only need MVTools2.
###
### Check documentation for deep explanation on settings and defaults.
### VideoHelp thread: (http://forum.videohelp.com/threads/369142)
###
################################################################################################


def SMDegrain(input: vs.VideoNode, tr: int = 2, thSAD: int = 300, thSADC: Optional[int] = None, RefineMotion: bool = False, contrasharp: Optional[Union[bool, int]] = None, CClip: Optional[vs.VideoNode] = None, interlaced: bool = False, tff: Optional[bool] = None, plane: int = 4, Globals: int = 0, pel: Optional[int] = None, subpixel: int = 2, prefilter: Union[int, vs.VideoNode] = -1, mfilter: Optional[vs.VideoNode] = None,
              blksize: Optional[int] = None, overlap: Optional[int] = None, search: int = 4, truemotion: Optional[bool] = None, MVglobal: Optional[bool] = None, dct: int = 0, limit: int = 255, limitc: Optional[int] = None, thSCD1: Optional[int] = None, thSCD2: int = 130, chroma: bool = True, hpad: Optional[int] = None, vpad: Optional[int] = None, Str: float = 1.0, Amp: float = 0.0625, opencl: bool = False, device: Optional[int] = None,
              tv_range: Optional[bool] = None, v4formulas: bool = False, LFR: bool = False, DCTFlicker: bool = False, bm3d_backend: Optional[str] = None, scd_thscd1: float = 400.0, scd_thscd2: float = 130.0,
              tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    # RefineMotion: False/0 = off, True/1 = one Recalculate pass, N = N passes each halving the block size.
    # limit/limitc: maximum pixel change on the 8-bit scale (255 = off), scaled to the clip's bit depth by MV.
    # tv_range: range of the input for the luma rebuild of the motion search clip; None = read from the frame properties.
    # v4formulas: thSADC, thSCD1, the refine threshold and the motion search parameters follow Dogway's SMDegrain 4.x.
    # LFR: Dogway's Low Frequency Restore; True = 300 Hz cutoff at 1920 wide, a number = cutoff in Hz (at least 50), False/0 = off.
    # DCTFlicker: with LFR, calms the restored low frequencies with a second, temporal SMDegrain pass on them.
    # bm3d_backend: BM3D implementation for prefilter 5 ('bm3dcuda', 'bm3dhip', 'bm3dmetal', 'bm3dvk2', 'bm3dvk', 'vsfeel', 'bm3dcpu', 'bm3d', 'vszip'); None = first one loaded.
    # Float input (32 bit) needs mvutensils or mvsf; a limited range float clip has black at 0.0 and white at 1.0.
    if not isinstance(input, vs.VideoNode):
        raise vs.Error('SMDegrain: This is not a clip')

    if input.format.color_family == vs.GRAY:
        plane = 0
        chroma = False

    is_float = input.format.sample_type == vs.FLOAT
    if is_float and input.format.bits_per_sample != 32:
        raise vs.Error('SMDegrain: float input must be 32 bit')
    peak = 1.0 if is_float else (1 << input.format.bits_per_sample) - 1

    # Defaults & Conditionals
    GlobalR = (Globals == 1)
    GlobalO = (Globals >= 3)
    if1 = CClip is not None

    if contrasharp is None:
        contrasharp = not GlobalO and if1

    w = input.width
    h = input.height
    preclip = isinstance(prefilter, vs.VideoNode)
    ifC = isinstance(contrasharp, bool)
    if0 = contrasharp if ifC else contrasharp > 0
    is_large = w > 1024 or h > 576

    if pel is None:
        pel = 1 if is_large else 2
    if pel < 2:
        subpixel = min(subpixel, 2)
    pelclip = pel > 1 and subpixel >= 3

    if blksize is None:
        blksize = 16 if is_large else 8
    if overlap is None:
        overlap = blksize // 2
    if truemotion is None:
        truemotion = not is_large
    if MVglobal is None:
        MVglobal = truemotion

    is_hd = w > 1099 or h > 599
    is_uhd = w > 2599 or h > 1499
    if v4formulas:
        csad = _scale_csad(plane in (0, 4), chroma, input.format, is_hd)
        if thSADC is None:
            thSADC = cround(thSAD * 0.755 * 0.25 * math.exp(csad * 0.693))
        if thSCD1 is None:
            thSCD1 = cround(0.35 * thSAD + 260)
        thSAD_refine = cround(math.exp(-101 / (thSAD * 0.83)) * 360)
    else:
        if thSADC is None:
            thSADC = thSAD // 2
        if thSCD1 is None:
            thSCD1 = 400
        thSAD_refine = thSAD // 2

    if tv_range is None:
        tv_range = is_limited_range(input)

    planes = [0, 1, 2] if chroma else [0]
    plane0 = (plane != 0)

    if hpad is None:
        hpad = blksize
    if vpad is None:
        vpad = blksize
    if limitc is None:
        limitc = limit

    # Error Report
    if not (ifC or isinstance(contrasharp, int)):
        raise vs.Error("SMDegrain: 'contrasharp' only accepts bool and integer inputs")
    if if1 and (not isinstance(CClip, vs.VideoNode) or CClip.format.id != input.format.id):
        raise vs.Error("SMDegrain: 'CClip' must be the same format as input")
    if interlaced and h & 3:
        raise vs.Error('SMDegrain: Interlaced source requires mod 4 height sizes')
    if interlaced and not isinstance(tff, bool):
        raise vs.Error("SMDegrain: 'tff' must be set if source is interlaced. Setting tff to true means top field first and false means bottom field first")
    if not (isinstance(prefilter, int) or preclip):
        raise vs.Error("SMDegrain: 'prefilter' only accepts integer and clip inputs")
    if preclip and prefilter.format.id != input.format.id:
        raise vs.Error("SMDegrain: 'prefilter' must be the same format as input")
    if mfilter is not None and (not isinstance(mfilter, vs.VideoNode) or mfilter.format.id != input.format.id or (mfilter.width, mfilter.height) != (w, h)):
        raise vs.Error("SMDegrain: 'mfilter' must be the same format and size as input")
    if thSCD1 <= 0:
        raise vs.Error("SMDegrain: 'thSCD1' must be greater than 0 (0 marks every block as changed, so nothing gets filtered)")
    if not (isinstance(RefineMotion, int) and RefineMotion >= 0):
        raise vs.Error("SMDegrain: 'RefineMotion' must be a bool or a non-negative integer")
    if not (isinstance(tr, int) and tr >= 1):
        raise vs.Error("SMDegrain: 'tr' must be a positive integer")
    if not (isinstance(LFR, (bool, int, float)) and LFR >= 0):
        raise vs.Error("SMDegrain: 'LFR' must be a bool or a cutoff frequency in Hz")
    lfr_active = LFR is True or (not isinstance(LFR, bool) and LFR > 0)
    # not sure whether this is still true, so I disabled it
    #if not chroma and plane != 0:
    #    raise vs.Error('SMDegrain: Denoising chroma with luma only vectors is bugged in mvtools and thus unsupported')

    # Each RefineMotion pass halves the block size; 4x4 is the smallest block size.
    refine_passes = int(RefineMotion)
    max_passes = 0
    while (blksize >> (max_passes + 1)) >= 4:
        max_passes += 1
    if refine_passes > max_passes:
        warnings.warn(f'SMDegrain: RefineMotion={refine_passes} exceeds what blksize={blksize} allows, using {max_passes}', stacklevel=2)
        refine_passes = max_passes

    MV = get_mv(tools)
    if is_float and not MV.use_mvu and not hasattr(core, 'mvsf'):
        raise vs.Error('SMDegrain: float input needs mvutensils (or mvsf), mvtools takes integer clips only')
    max_tr = MV.max_degrain_radius(input)
    if max_tr is not None and tr > max_tr:
        warnings.warn(f'SMDegrain: tr={tr} exceeds the largest radius the motion vector plugin supports, using {max_tr}', stacklevel=2)
        tr = max_tr

    # Input preparation for Interlacing
    if not interlaced:
        inputP = input
    else:
        inputP = input.std.SeparateFields(tff=tff)
        h = h/2

    # Prefilter & Motion Filter
    # mfilter is the clip MDegrain denoises; the references come from the render super of the input.
    own_mfilter = mfilter is not None
    if mfilter is None:
        mfilter = inputP
    elif interlaced:
        mfilter = mfilter.std.SeparateFields(tff=tff)
    EXPR = get_expr(tools)
    if not GlobalR:
        if preclip:
            # A prefilter clip may come as full frames or as fields already.
            pref = prefilter.std.SeparateFields(tff=tff) if interlaced and prefilter.height == input.height else prefilter
        elif prefilter <= -1:
            pref = inputP
        elif prefilter == 3:
            # The 8-bit levels 16 and 75; a limited range float clip is stretched to 0..1, so they move with it.
            if is_float and tv_range:
                low, high = 0.0, (75 - 16) / 219
            else:
                low, high = scale(16, peak), scale(75, peak)
            expr = 'x {i} < {peak} x {j} > 0 {peak} x {i} - {peak} {j} {i} - / * - ? ?'.format(i=low, j=high, peak=peak)
            # Takes the first DFTTest implementation that is loaded, GPU ones first.
            filtered = DFTTest(inputP, tbsize=1, slocation=[0.0,4.0, 0.2,9.0, 1.0,15.0], planes=planes, tools=tools)
            pref = core.std.MaskedMerge(filtered, inputP, EXPR(GetPlane(inputP, 0), expr=[expr]), planes=planes)
        elif prefilter == 5:
            pref = _bm3d_prefilter(inputP, chroma, device, bm3d_backend, tools=tools)
        elif prefilter == 6:
            pref = _dgdenoise_prefilter(inputP, chroma, device)
        elif prefilter > 6:
            raise vs.Error("SMDegrain: 'prefilter' must be -1 to 6 or a clip")
        elif prefilter == 4:
            # Takes the first NLMeans implementation that is loaded: vszip (CPU), nlm_ispc (CPU),
            # nlm_cuda (CUDA), knlmvk (Vulkan), knlm (KNLMeansCL, OpenCL). Usually exactly one of
            # them is loaded for this filter - vszip or nlm_ispc when 'opencl' is off,
            # otherwise whichever GPU port was chosen.
            # device_type/device_id only reach knlm and nlm_cuda; 'device' is -1 or None
            # when no device was pinned, and neither plugin takes that as an index.
            pref = KNLMeansCL(inputP, d=1, a=1, h=7, device_type='gpu' if opencl else None,
                              device_id=device if isinstance(device, int) and device >= 0 else None, tools=tools)
        else:
            pref = MinBlur(inputP, r=prefilter, planes=planes, tools=tools)
    else:
        pref = inputP

    # Default Auto-Prefilter - Luma expansion TV->PC (up to 16% more values for motion estimation)
    if not GlobalR:
        pref = DitherLumaRebuild(pref, s0=Str, c=Amp, chroma=chroma, tv_range=tv_range, tools=tools)
        # LFR: low frequency expansion for the motion search, the higher thSAD the more protection.
        if lfr_active:
            pref = _lfr_unsharp(pref, thSAD / 1800.0, planes, tools=tools)

    search_params: Dict[str, Any] = dict(blksize=blksize, search=search, chroma=chroma, truemotion=truemotion, global_=MVglobal, overlap=overlap, dct=dct)
    refine_search = {}
    if v4formulas:
        searchparam = (2 if is_uhd else 5) if refine_passes and truemotion else (1 if is_uhd else 2)
        search_params.update(searchparam=searchparam, pelsearch=max(0, searchparam * 2 - 2), pglobal=11, plevel=0)
        refine_search = dict(searchparam=max(0, cround(math.exp(0.69 * searchparam - 1.79) - 0.67)))
    # Overlap of a refine pass: at most half its block size, a multiple of the chroma subsampling.
    overlap_align = (1 << max(input.format.subsampling_w, input.format.subsampling_h)) if chroma else 1
    refine_params = []
    for i in range(1, refine_passes + 1):
        refine_blksize = blksize >> i
        refine_overlap = min(overlap >> i, refine_blksize // 2)
        refine_overlap -= refine_overlap % overlap_align
        refine_params.append(dict(thsad=thSAD_refine, blksize=refine_blksize, search=search, chroma=chroma, truemotion=truemotion, overlap=refine_overlap, dct=dct, **refine_search))

    # Motion vectors search
    # The supers are padded for the refine grids too (mvutensils); every super below shares these args.
    super_args: Dict[str, Any] = dict(hpad=hpad, vpad=vpad, pel=pel, blksize=blksize, overlap=overlap, recalculate=refine_params)
    # Subpixel 3
    if pelclip:
      nnediMode = 'nnedi3cl' if opencl else 'znedi3'
      cshift = 0.25 if pel == 2 else 0.375
      # nnedi3 and resize follow _Field and _FieldBased, the pelclip has to match the clip as it is
      untag = lambda clip: clip.std.RemoveFrameProps(['_Field', '_FieldBased'])
      pclip = nnedi3_resample(untag(pref), w * pel, h * pel, src_left=cshift, src_top=cshift, nns=4, mode=nnediMode, device=device, tools=tools)
      if not GlobalR:
         pclip2 = nnedi3_resample(untag(inputP), w * pel, h * pel, src_left=cshift, src_top=cshift, nns=4, mode=nnediMode, device=device, tools=tools)
      super_search = MV.Super(pref, chroma=chroma, rfilter=4, pelclip=pclip, **super_args)
    else:
      super_search = MV.Super(pref, chroma=chroma, sharp=subpixel, rfilter=4, **super_args)

    refine_super = None
    if not GlobalR:
        if pelclip:
            super_render = MV.Super(inputP, levels=1, chroma=plane0, pelclip=pclip2, **super_args)
            if refine_passes:
                refine_super = MV.Super(pref, levels=1, chroma=chroma, pelclip=pclip, **super_args)
        else:
            super_render = MV.Super(inputP, levels=1, chroma=plane0, sharp=subpixel, **super_args)
            if refine_passes:
                refine_super = MV.Super(pref, levels=1, chroma=chroma, sharp=subpixel, **super_args)
    else:
        super_render = super_search
        if refine_passes:
            refine_super = super_render

    vectors = get_motion_vectors(super_search, refine_super, search_params, refine_params, tr, interlaced, tools=tools)

    # Finally, MDegrain
    if not GlobalO:
        output = MV.Degrain(mfilter, super_render, *vectors, thsad=thSAD, thsadc=thSADC, plane=plane, limit=limit, limitc=limitc, thscd1=thSCD1, thscd2=thSCD2,
                            centre_from_clip=own_mfilter)

    # Low Frequency Restore (luma only): puts the low frequencies of mfilter back where the vectors are unreliable.
    if lfr_active and not GlobalO:
        sigma = _lfr_sigma(LFR, input.width, input.height)
        luma = GetPlane(output, 0)
        mfilter_lp = GaussBlur(GetPlane(mfilter, 0), sigma, tools=tools)
        if DCTFlicker:
            flicker_pref = mfilter_lp if mfilter.format.color_family == vs.GRAY else core.std.ShufflePlanes([mfilter_lp, mfilter], [0, 1, 2], vs.YUV)
            flicker_pass = SMDegrain(mfilter, tr=math.ceil(tr / 3), thSAD=thSAD // 2, blksize=blksize, prefilter=flicker_pref, pel=1,
                                     Str=1.0, tv_range=False, plane=0, chroma=False, truemotion=False, v4formulas=v4formulas,
                                     scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)
            mfilter_lp = core.zsmooth.TemporalRepair(mfilter_lp, GaussBlur(GetPlane(flicker_pass, 0), sigma, tools=tools), mode=4)
        mask = _lfr_mask(vectors, GetPlane(mfilter, 0), 2.222 if DCTFlicker else 0.5, thSCD1, thSCD2, tools=tools)
        luma = EXPR([luma, GaussBlur(luma, sigma, tools=tools), mfilter_lp, mask], expr=[f'x y z - a * {peak} / -'])
        output = luma if output.format.color_family == vs.GRAY else core.std.ShufflePlanes([luma, output], [0, 1, 2], vs.YUV)

  # Contrasharp (only sharpens luma)
    if not GlobalO and if0:
        if if1:
            if interlaced:
                CClip = CClip.std.SeparateFields(tff=tff)
        else:
            CClip = inputP

    # Output
    if not GlobalO:
        if if0:
            if interlaced:
                if ifC:
                    return Weave(ContraSharpening(output, CClip, planes=planes, tools=tools), tff=tff)
                else:
                    return Weave(LSFmod(output, strength=contrasharp, source=CClip, Lmode=0, soothe=False, defaults='slow', scd_thscd1=scd_thscd1,
                                      scd_thscd2=scd_thscd2, tools=tools), tff=tff)
            elif ifC:
                return ContraSharpening(output, CClip, planes=planes, tools=tools)
            else:
                return LSFmod(output, strength=contrasharp, source=CClip, Lmode=0, soothe=False, defaults='slow', scd_thscd1=scd_thscd1,
                                      scd_thscd2=scd_thscd2, tools=tools)
        elif interlaced:
            return Weave(output, tff=tff)
        else:
            return output
    else:
        return input

# Helpers

def _lfr_sigma(LFR: Union[bool, float], width: int, height: int) -> float:
    '''Gaussian sigma of Dogway's Low Frequency Restore for a cutoff in Hz (-3 dB); True = 3.46 at 1920 wide (300 Hz).'''
    if LFR is True:
        return 3.46 * width / 1920.0
    hz = max(float(LFR), 50.0)
    return max(width, height) * 2.0 / (math.sqrt(math.log(2) / 2) * hz * 2 * math.pi)

def _lfr_unsharp(clip: vs.VideoNode, strength: float, planes: Sequence[int], tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''Dogway's ex_unsharp(strength, Fc=width/8, th=0): clip + strength * (clip - blur), blur = 0.8 * box(r) + 0.2 * box(r + 1), vertical then horizontal.'''
    radius = max(math.ceil(2 * max(clip.width, clip.height) / (clip.width / 8.0)) - 1, 1)
    EXPR = get_expr(tools)
    box = getattr(core, pick_tool(tools, 'boxblur', ('vszip', 'std'))).BoxBlur
    mix = ['x 0.8 * y 0.2 * +' if p in planes else '' for p in range(clip.format.num_planes)]
    blur = EXPR([box(clip, planes=planes, hradius=0, hpasses=0, vradius=radius, vpasses=1),
                 box(clip, planes=planes, hradius=0, hpasses=0, vradius=radius + 1, vpasses=1)], expr=mix)
    blur = EXPR([box(blur, planes=planes, hradius=radius, hpasses=1, vradius=0, vpasses=0),
                 box(blur, planes=planes, hradius=radius + 1, hpasses=1, vradius=0, vpasses=0)], expr=mix)
    if clip.format.sample_type == vs.INTEGER:
        return EXPR([clip, blur], expr=[f'x x y - {strength} * +' if p in planes else '' for p in range(clip.format.num_planes)])
    # An integer clip clips at its limits by itself; a float clip has to be told (chroma is centred at 0).
    limits = ['0 max 1 min'] + ['-0.5 max 0.5 min'] * 2
    return EXPR([clip, blur], expr=[f'x x y - {strength} * + {limits[p]}' if p in planes else '' for p in range(clip.format.num_planes)])

def _lfr_mask(vectors: Sequence[vs.VideoNode], luma: vs.VideoNode, gamma: float, thscd1: int, thscd2: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''Average SAD mask of all vectors (Dogway: ml=50, ysc=255) in the format of luma, full range.'''
    bits = luma.format.bits_per_sample
    MV = get_mv(tools)
    masks = []
    for vector in vectors:
        if MV.use_mvu:
            mask = MV.Mask(luma, vector, ml=50, gamma=gamma, kind=1, ysc=255, thscd1=thscd1, thscd2=thscd2)
        else:
            # mvtools' Mask takes 8-bit clips only and measures the SAD at the vectors' bit depth; mvutensils
            # normalizes it to 8 bit, which Dogway's ml=50 is meant for.
            mask = MV.Mask(core.resize.Point(luma, format=vs.GRAY8), vector, ml=50 * (1 << (bits - 8)), gamma=gamma,
                           kind=1, ysc=255, thscd1=thscd1, thscd2=thscd2)
        # A mask is full range whatever it is tagged with: the tag would win over range_in (mvtools' mask inherits
        # the limited tag of its 8-bit input, mvutensils < 9 tagged it limited by mistake), so drop it before converting.
        mask = core.std.RemoveFrameProps(GetPlane(mask, 0), props=['_Range', '_ColorRange'])
        masks.append(core.resize.Point(mask, format=luma.format.id, range_in=1, range=1))
    return _average(masks, tools)

def _average(clips: Sequence[vs.VideoNode], tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''Pixel mean of any number of clips; Expr takes at most 26 inputs, so larger lists are split.'''
    count = len(clips)
    if count == 1:
        return clips[0]
    if count > 26:
        half = count // 2
        return get_expr(tools)([_average(clips[:half], tools), _average(clips[half:], tools)],
                          expr=[f'x {half / count} * y {(count - half) / count} * +'])
    variables = 'xyzabcdefghijklmnopqrstuvw'
    return get_expr(tools)(clips, expr=[' '.join(variables[:count]) + ' +' * (count - 1) + f' {count} /'])

def _bm3d_prefilter(clip: vs.VideoNode, chroma: bool, device: Optional[int], backend: Optional[str] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''BM3D prefilter like Dogway's ex_BM3D preset "normal" (sigma 10, chroma 5, radius 1) on the chosen or first loaded BM3D plugin.'''
    fmt = clip.format
    params: Dict[str, Any] = dict(radius=1, block_step=4, bm_range=16, ps_range=5, device_id=device if isinstance(device, int) else None,
                  backend=backend, tools=tools)
    expr = get_expr(tools)
    if fmt.sample_type != vs.INTEGER:
        return _bm3d_prefilter_float(clip, chroma, params)
    if chroma and fmt.color_family != vs.GRAY and bm3d_implementation(backend, tools) == 'bm3dvk2':
        try:
            return _bm3dvk2_prefilter(clip, params)
        except vs.Error as error:
            warnings.warn(f'SMDegrain: bm3dvk2 cannot denoise chroma through RGB ({str(error).splitlines()[0]}), using the YUV path')
    if chroma and fmt.color_family != vs.GRAY:
        # Chroma is denoised together with luma (CBM3D), which needs 4:4:4; the float step is x / peak (zimg would stretch limited range to 0..1).
        bits = max(fmt.bits_per_sample, 16)
        work_fmt = core.query_video_format(vs.YUV, vs.INTEGER, bits, 0, 0)
        peak = (1 << bits) - 1
        work = clip if work_fmt.id == fmt.id else core.resize.Bicubic(clip, format=work_fmt.id)
        work = BM3D(expr(work, f'x {peak} /', format=vs.YUV444PS), sigma=[10.0, 5.0, 5.0], chroma=True, **params)
        work = expr(work, f'x {peak} *', format=work_fmt.id)
        return work if work_fmt.id == fmt.id else core.resize.Bicubic(work, format=fmt.id, chromaloc=_chroma_location(clip))
    luma = core.std.ShufflePlanes(clip, 0, vs.GRAY)
    peak = (1 << fmt.bits_per_sample) - 1
    work = BM3D(expr(luma, f'x {peak} /', format=vs.GRAYS), sigma=[10.0], **params)
    work = expr(work, f'x {peak} *', format=luma.format.id)
    return work if fmt.color_family == vs.GRAY else core.std.ShufflePlanes([work, clip], [0, 1, 2], vs.YUV)

def _bm3d_prefilter_float(clip: vs.VideoNode, chroma: bool, params: Dict[str, Any]) -> vs.VideoNode:
    '''The BM3D prefilter for a 32 bit float clip: no scaling, chroma together with luma at 4:4:4.'''
    fmt = clip.format
    if chroma and fmt.color_family != vs.GRAY:
        work = clip if fmt.id == vs.YUV444PS else core.resize.Bicubic(clip, format=vs.YUV444PS)
        work = BM3D(work, sigma=[10.0, 5.0, 5.0], chroma=True, **params)
        return work if fmt.id == vs.YUV444PS else core.resize.Bicubic(work, format=fmt.id, chromaloc=_chroma_location(clip))
    work = BM3D(core.std.ShufflePlanes(clip, 0, vs.GRAY), sigma=[10.0], **params)
    return work if fmt.color_family == vs.GRAY else core.std.ShufflePlanes([work, clip], [0, 1, 2], vs.YUV)

def _bm3dvk2_prefilter(clip: vs.VideoNode, params: Dict[str, Any]) -> vs.VideoNode:
    '''CBM3D on bm3dvk2 in the opponent colour space (denoises better than YCbCr): full-range RGBS and back, sigma scaled to full range (255/219 for limited input).'''
    with clip.get_frame(0) as f:
        matrix = f.props.get('_Matrix')
    limited = is_limited_range(clip)
    factor = 255 / 219 if limited else 1.0
    rgb = core.resize.Bicubic(clip, format=vs.RGBS, range_s='full')
    work = BM3D(rgb, sigma=[10.0 * factor, 5.0 * factor, 5.0 * factor], **params)
    return core.resize.Bicubic(work, format=clip.format.id, matrix=None if matrix is None else int(matrix), range_in_s='full',
                               range_s='limited' if limited else 'full', chromaloc=_chroma_location(clip))

def _chroma_location(clip: vs.VideoNode) -> Optional[int]:
    '''_ChromaLocation of frame 0 for the resize back from 4:4:4 (that clip carries none, zimg would site the chroma left).'''
    with clip.get_frame(0) as f:
        value = f.props.get('_ChromaLocation')
    return None if value is None else int(value)

def _dgdenoise_prefilter(clip: vs.VideoNode, chroma: bool, device: Optional[int]) -> vs.VideoNode:
    '''DGDenoise prefilter with Dogway's strengths (luma 0.10, chroma 0.05); DGDenoise takes YV12, YUV420P16 and YUV444P16 only.'''
    fmt = clip.format
    gray = fmt.color_family == vs.GRAY
    work = core.std.ShufflePlanes(clip, [0, 0, 0], vs.YUV) if gray else clip
    if gray or (fmt.subsampling_w, fmt.subsampling_h) == (0, 0):
        work_format = vs.YUV444P16
    elif fmt.id == vs.YUV420P8:
        work_format = vs.YUV420P8
    else:
        work_format = vs.YUV420P16
    # A float clip goes to 16 bit and back at full range: its values stay where they are, whatever the range tag says.
    full = dict(range_in=vs.RANGE_FULL, range=vs.RANGE_FULL) if fmt.sample_type == vs.FLOAT else {}
    if work.format.id != work_format:
        work = core.resize.Bicubic(work, format=work_format, **full)
    work = core.dgdenoise.DGDenoise(work, strength=0.10, cstrength=0.05 if chroma and not gray else 0.0,
                                    device=device if isinstance(device, int) and device >= 0 else 255)
    if gray:
        work = core.std.ShufflePlanes(work, 0, vs.GRAY)
    if work.format.id == fmt.id:
        return work
    work = core.resize.Bicubic(work, format=fmt.id, **full)
    # zimg tags the result with the range it was told; the clip keeps the tag it came with
    return core.std.CopyFrameProps(work, clip, props=['_Range']) if full else work

def _scale_csad(luma: bool, chroma: bool, fmt: vs.VideoFormat, is_hd: bool) -> int:
    '''Dogway's scaleCSAD exponent (MDegrain mode): how much chroma counts in the SAD relative to luma.'''
    if not luma:
        return 2
    if not chroma:
        return -2
    subsampling = (fmt.subsampling_w, fmt.subsampling_h)
    if subsampling == (0, 0):
        return 2 if is_hd else 1
    if subsampling == (2, 0):
        return 0 if is_hd else -1
    return 2 if is_hd else 0

def get_motion_vectors(super_search: vs.VideoNode, refine_super: Optional[vs.VideoNode], search_params: Dict[str, Any], refine_params: Sequence[Dict[str, Any]], tr: int, interlaced: bool, tools: Optional[Mapping[str, str]] = None) -> List[vs.VideoNode]:
    '''Returns [bv1, fv1, bv2, fv2, ...] up to radius tr; separated fields use every second field (same parity).'''
    MV = get_mv(tools)
    vectors = MV.AnalyseMany(super_search, radius=tr, delta=2 if interlaced else 1, **search_params)
    for params in refine_params:
        vectors = MV.Recalculate(refine_super, vectors, **params)
    return vectors

def Weave(clip: vs.VideoNode, tff: Optional[bool] = None) -> vs.VideoNode:
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error('Weave: this is not a clip')

    if tff is None:
        with clip.get_frame(0) as f:
            if f.props.get('_Field') not in [1, 2]:
                raise vs.Error('Weave: tff was not specified and field order could not be determined from frame properties')

    return clip.std.DoubleWeave(tff=tff)[::2]
