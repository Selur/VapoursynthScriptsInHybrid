from __future__ import annotations
import vapoursynth as vs
from vapoursynth import core

import math

from typing import Any, Callable, Dict, Mapping, Optional, TypeVar
from functools import partial
from helpers import GetPlane, m4, scale, NNEDI3 as _NNEDI3, EEDI3 as _EEDI3, get_expr, pick_tool, tool_function

# Taken from old havsfunc
def daa(
    c: vs.VideoNode,
    nsize: Optional[int] = None,
    nns: Optional[int] = None,
    qual: Optional[int] = None,
    pscrn: Optional[int] = None,
    int16_prescreener: Optional[bool] = None,
    int16_predictor: Optional[bool] = None,
    exp: Optional[int] = None,
    opencl: bool = False,
    device: Optional[int] = None,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    '''
    Anti-aliasing with contra-sharpening by Didée.

    It averages two independent interpolations, where each interpolation set works between odd-distanced pixels.
    This on its own provides sufficient amount of blurring. Enough blurring that the script uses a contra-sharpening step to counteract the blurring.
    '''
    if not isinstance(c, vs.VideoNode):
        raise vs.Error('daa: this is not a clip')

    # opencl only reorders the search - _NNEDI3 takes whichever implementation is loaded.
    nnedi3 = partial(_NNEDI3, gpu=opencl, device=device, nsize=nsize, nns=nns, qual=qual, pscrn=pscrn,
                     int16_prescreener=int16_prescreener, int16_predictor=int16_predictor, exp=exp, tools=tools)

    nn = nnedi3(c, field=3)
    dbl = core.std.Merge(nn[::2], nn[1::2])
    dblD = core.std.MakeDiff(c, dbl)
    shrpD = core.std.MakeDiff(dbl, dbl.std.Convolution(matrix=[1, 1, 1, 1, 1, 1, 1, 1, 1] if c.width > 1100 else [1, 2, 1, 2, 4, 2, 1, 2, 1]))
    DD = tool_function(tools, 'rg', 'Repair')(shrpD, dblD, mode=13)
    return core.std.MergeDiff(dbl, DD)

def daamod(c: vs.VideoNode, nsize: Optional[int] = None, nns: Optional[int] = None, qual: Optional[int] = None, pscrn: Optional[int] = None, exp: Optional[int] = None, opencl: bool = False, device: Optional[int] = None, rep: int = 9, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Anti-aliasing with contra-sharpening by Didée, modded by GMJCZP"""

    if not isinstance(c, vs.VideoNode):
        raise TypeError("daamod: This is not a clip")

    isFLOAT = c.format.sample_type == vs.FLOAT
    rg_order = ('zsmooth', 'rgsf', 'rgvs') if isFLOAT else ('zsmooth', 'rgvs')
    R = tool_function(tools, 'rg', 'Repair', rg_order)
    V = tool_function(tools, 'rg', 'VerticalCleaner', rg_order)

    NNEDI3 = _NNEDI3
    nnedi3_args: Dict[str, Any] = dict(gpu=opencl, device=device, nsize=nsize, nns=nns, qual=qual, pscrn=pscrn, exp=exp, tools=tools)

    nn = NNEDI3(c, field=3, **nnedi3_args)
    dbl = core.std.Merge(nn[::2], nn[1::2])
    dblD = core.std.MakeDiff(c, dbl)
    shrpD = dbl.std.MakeDiff(dbl.std.Convolution(matrix=[1]*9 if c.width > 1000 else [1, 2, 1, 2, 4, 2, 1, 2, 1]))
    shrpD = V(shrpD, mode=2)
    DD = R(shrpD, dblD, [rep])
    return core.std.MergeDiff(dbl, DD)

# from muvsfunc
def ediaa(a: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Suggested by Mystery Keeper in "Denoise of tv-anime" thread

    Read the document of Avisynth version for more details. tools['eedi2'] can switch to eedi2cuda.

    """
    EEDI2 = getattr(core, pick_tool(tools, 'eedi2', ('eedi2',), lambda name: True, candidates=('eedi2', 'eedi2cuda')) or 'eedi2').EEDI2
    last = EEDI2(a, field=1).std.Transpose()
    last = EEDI2(last, field=1).std.Transpose()
    last = core.resize.Spline36(last, a.width, a.height, src_left=-0.5, src_top=-0.5)

    return last

def ediaaCuda(a: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Suggested by Mystery Keeper in "Denoise of tv-anime" thread
    Read the document of Avisynth version for more details. tools['eedi2'] can switch to eedi2.
    requirement: https://github.com/AmusementClub/VapourSynth-EEDI2CUDA/releases
    """

    EEDI2 = getattr(core, pick_tool(tools, 'eedi2', ('eedi2cuda',), lambda name: True, candidates=('eedi2', 'eedi2cuda')) or 'eedi2cuda').EEDI2
    last = EEDI2(a, field=1).std.Transpose()
    last = EEDI2(last, field=1).std.Transpose()
    last = core.resize.Spline36(last, a.width, a.height, src_left=-0.5, src_top=-0.5)

    return last
    
def maa(input: vs.VideoNode) -> vs.VideoNode:
    """Anti-aliasing with edge masking by martino,
    mask using "sobel" taken from Kintaro's useless filterscripts and modded by thetoof for spline36

    Read the document of Avisynth version for more details.

    """

    w = input.width
    h = input.height
    isFloat = input.format.sample_type == vs.FLOAT
    peak = 1.0 if isFloat else (1 << input.format.bits_per_sample) - 1
    # Edge threshold "> 7" in 8-bit units
    threshold = scale(8, peak) if isFloat else scale(7, peak) + 1

    if input.format.color_family == vs.RGB:
        raise vs.Error('maa: RGB input is not supported, use YUV or GRAY')
    if input.format.color_family != vs.GRAY:
        input_src = input # type: Optional[vs.VideoNode]
        input = GetPlane(input, 0)
    else:
        input_src = None

    mask = core.std.Convolution(input, [0, -1, 0, -1, 0, 1, 0, 1, 0], divisor=2, saturate=False).std.Binarize(threshold)
    aa_clip = core.resize.Spline36(input, w * 2, h * 2)
    aa_clip = core.sangnom.SangNom(aa_clip).std.Transpose()
    aa_clip = core.sangnom.SangNom(aa_clip).std.Transpose()
    aa_clip = core.resize.Spline36(aa_clip, w, h)
    last = core.std.MaskedMerge(input, aa_clip, mask)

    if input_src is None:
        return last
    else:
        return core.std.ShufflePlanes([last, input_src], planes=list(range(input_src.format.num_planes)),
            colorfamily=input_src.format.color_family)
    
def nnedi3aa(a: vs.VideoNode, opencl: bool=False, device: Optional[int] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Using nnedi3 (Emulgator):
    Read the document of Avisynth version for more details.
    """

    last = _NNEDI3(a, field=1, dh=True, gpu=opencl, device=device, tools=tools).std.Transpose()
    last = _NNEDI3(last, field=1, dh=True, gpu=opencl, device=device, tools=tools).std.Transpose()
      
    last = vs.core.resize.Spline36(last, a.width, a.height, src_left=-0.5, src_top=-0.5)
    return last;
    
########################
# Ported version of aaf by MOmonster from avisynth
# Ported by Hinterwaeldlers
#
# aaf is one of the many aaa() modifications, so this is not my own basic idea
# the difference to aaa() is the repair postprocessing that allows also smaller sampling
# values without producing artefacts
# this makes aaf much faster (with small aas values)
#
# needed filters:
#	- MaskTools v2
#	- SangNom
#	- Repair (RemoveGrain pack)
#
# parameter description:
#	- mode
#			there are two modes you can use to reduce the side effects of sangnom
#			the default mode is "repair", it´s faster then the second mode="edge" and
#			avoid most artefacts also for smaller aas values
#			the mode "edge" filters only on edges and keep details sharper, read also estr/bstr
#			if you set another string than these two, no postprocessing will be done
#	- aas
#			this is the basic quality vs speed factor of aaf	->anti aliasing scaling
#			negative values process the horizontal and vertical direction without resizing
#			the complete source, this is much faster than with the absolut value, but will also
#			create more artefacts if you don´t use a repair mode
#			that higher the absolut value of aas that higher is the scaling factor, that better
#			is the quality, that slower the function and that lower the antialiasing effect
#			with aas=1.0 aaf performs like aa() and aaa()		[-2.0...2.0  -> -0.7]
#	- aay/aax
#			with aay and aax you can set the antialiasing strength in horizontal and vertical direction
#			if you set one of these parameter <=0 this direction won´t be processed
#			this give a nice speedup, but is only seldom useful	[0...64  ->28,aay]
#	- estr/bstr
#			these two parameters regulate the processing strength, they are only used with mode="edge"
#			estr is the strength on hard edges and bstr is the basic strength on flat areas
#			softer edges are calculated between these strength limits
#			estr has to be bigger than bstr		[0...255  ->255,40]

def aaf(                \
      inputClip: vs.VideoNode         \
    , mode: str = "repair"   \
    , aas: float  = -0.7       \
    , aar: Optional[float]  = None       \
    , aay: int  = 28         \
    , aax: Optional[int]  = None       \
    , estr: int = 255        \
    , bstr: int = 40         \
    , tools: Optional[Mapping[str, str]] = None      \
)  -> vs.VideoNode:
    mode = mode.lower()
    if aas < 0:
        aas = (aas-1)*0.25
    else:
        aas = (aas+1)*0.25
    # Determine the default parameters, which depend on other input
    if aar is None:
        aar = math.fabs(aas)
    if aax is None:
        aax = aay

    sx = inputClip.width
    sy = inputClip.height

    isGray = (inputClip.format.color_family == vs.GRAY)

    isRGB = (inputClip.format.color_family == vs.RGB)
    isFloat = (inputClip.format.sample_type == vs.FLOAT)
    planes = [0, 1, 2] if isRGB else [0]

    neutral = 0.0 if isFloat else 1 << (inputClip.format.bits_per_sample - 1)
    peak = 1.0 if isFloat else (1 << inputClip.format.bits_per_sample) - 1

    if aay > 0:
        # Do the upscaling
        if aas < 0:
            aa = inputClip.resize.Lanczos(sx, 4*int(sy*aar))
        elif aar == 0.5:
            aa = inputClip.resize.Point(2*sx, 2*sy)
        else:
            aa = inputClip.resize.Lanczos(4*int(sx*aar), 4*int(sy*aar))

        # y-Edges
        aa = aa.sangnom.SangNom(aa=aay)
    else:
        aa = inputClip

    if aax > 0:
        if aas < 0:
            aa = aa.resize.Lanczos(4*int(sx*aar), sy)
        aa = aa.std.Transpose()
        # x-Edges
        aa = aa.sangnom.SangNom(aa=aax)
        aa = aa.std.Transpose()

    # Restore original scaling
    aa = aa.resize.Lanczos(sx, sy)

    repMode = [18] if isGray or isRGB else [18, 0]

    if mode == "repair":
      return tool_function(tools, 'rg', 'Repair')(aa, inputClip, mode=repMode)

    if mode != "edge":
        return aa

    # u=1, v=1 is not directly so use the copy
    mask = core.std.MakeDiff(inputClip.std.Maximum(planes=planes)\
                             , inputClip.std.Minimum(planes=planes)\
                             , planes=planes)
    # 218 is the neutral 128 of MakeDiff plus 90
    expr = 'x {i} > {estr} x {neutral} - {j} 90 / * {bstr} + ?'.format(i=scale(90 if isFloat else 218, peak), estr=scale(estr, peak), neutral=neutral, j=estr - bstr, bstr=scale(bstr, peak))
    EXPR = get_expr(tools)
    mask = EXPR(mask, expr=[expr] if isGray or isRGB else [expr, ''])

    merged = core.std.MaskedMerge(inputClip, aa, mask, planes=planes)
    if aas > 0.84:
        return merged
    return tool_function(tools, 'rg', 'Repair')(merged, inputClip, mode=repMode)


# Taken from old havsfunc
def santiag(
    c: vs.VideoNode,
    strh: int = 1,
    strv: int = 1,
    type: str = 'nnedi3',
    nsize: Optional[int] = None,
    nns: Optional[int] = None,
    qual: Optional[int] = None,
    pscrn: Optional[int] = None,
    int16_prescreener: Optional[bool] = None,
    int16_predictor: Optional[bool] = None,
    exp: Optional[int] = None,
    aa: Optional[int] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    nrad: Optional[int] = None,
    mdis: Optional[int] = None,
    vcheck: Optional[int] = None,
    fw: Optional[int] = None,
    fh: Optional[int] = None,
    halfres: bool = False,
    typeh: Optional[str] = None,
    typev: Optional[str] = None,
    opencl: bool = False,
    device: Optional[int] = None,
    tools: Optional[Mapping[str, str]] = None,
    sclip_nsize: Optional[int] = None,
    sclip_nns: Optional[int] = None,
    sclip_qual: Optional[int] = None,
    sclip_pscrn: Optional[int] = None,
) -> vs.VideoNode:
    '''
    santiag v1.6
    Simple antialiasing

    type = "nnedi3", "eedi2", "eedi3" or "sangnom"
    sclip_nsize/sclip_nns/sclip_qual/sclip_pscrn: nnedi3 settings of the helper clip for type eedi3, independent of the
    nnedi3 type settings (None = the nnedi3 default)
    '''

    def santiag_dir(c: vs.VideoNode, strength: int, type: str, fw: Optional[int] = None, fh: Optional[int] = None) -> vs.VideoNode:
        fw = c.width if fw is None else fw
        fh = c.height if fh is None else fh

        c = santiag_stronger(c, strength, type)

        return c.resize.Spline36(fw, fh, src_top=0 if halfres else 0.5)

    def santiag_stronger(c: vs.VideoNode, strength: int, type: str) -> vs.VideoNode:
        nnedi3 = partial(_NNEDI3, gpu=opencl, device=device, nsize=nsize, nns=nns, qual=qual, pscrn=pscrn,
                         int16_prescreener=int16_prescreener, int16_predictor=int16_predictor, exp=exp, tools=tools)

        def get_eedi3() -> Callable[..., vs.VideoNode]:
            # opencl only reorders the search; _EEDI3 also picks the right device argument name.
            return partial(_EEDI3, gpu=opencl, device=device,
                           alpha=alpha, beta=beta, gamma=gamma, nrad=nrad, mdis=mdis, vcheck=vcheck, tools=tools)

        strength = max(strength, 0)
        field = strength % 2
        dh = strength <= 0 and not halfres

        if strength > 0:
            c = santiag_stronger(c, strength - 1, type)

        w = c.width
        h = c.height

        if type == 'nnedi3':
            return nnedi3(c, field=field, dh=dh)
        elif type == 'eedi2':
            if not dh:
                c = c.resize.Point(w, h // 2, src_top=1 - field)
            # Take whichever EEDI2 is loaded - with opencl that is usually eedi2cuda, not eedi2.
            eedi2 = pick_tool(tools, 'eedi2', ('eedi2cuda', 'eedi2') if opencl else ('eedi2', 'eedi2cuda'), lambda name: hasattr(core, name))
            if eedi2 is not None:
                return getattr(core, eedi2).EEDI2(c, field=field)
            raise vs.Error('santiag: type "eedi2" needs the eedi2 or eedi2cuda plugin')
        elif type == 'eedi3':
            sclip = _NNEDI3(c, field=field, dh=dh, gpu=opencl, device=device, nsize=sclip_nsize, nns=sclip_nns, qual=sclip_qual,
                            pscrn=sclip_pscrn, tools=tools)
            return get_eedi3()(c, field=field, dh=dh, sclip=sclip)
        elif type == 'sangnom':
            if dh:
                c = c.resize.Spline36(w, h * 2, src_top=-0.25)
            return c.sangnom.SangNom(order=field + 1, aa=aa)
        else:
            raise vs.Error('santiag: unexpected value for type')

    if not isinstance(c, vs.VideoNode):
        raise vs.Error('santiag: this is not a clip')

    type = type.lower()
    typeh = type if typeh is None else typeh.lower()
    typev = type if typev is None else typev.lower()

    w = c.width
    h = c.height
    fwh = fw if strv < 0 else w
    fhh = fh if strv < 0 else h

    if strh >= 0:
        c = santiag_dir(c, strh, typeh, fwh, fhh)
    if strv >= 0:
        c = santiag_dir(c.std.Transpose(), strv, typev, fh, fw).std.Transpose()

    fw = w if fw is None else fw
    fh = h if fh is None else fh
    if strh < 0 and strv < 0:
        c = c.resize.Spline36(fw, fh)
    return c