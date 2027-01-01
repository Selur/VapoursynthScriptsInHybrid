
from __future__ import annotations

import vapoursynth as vs
core = vs.core

import math
import struct
import builtins
import re
import warnings
from typing import Optional, Union, Sequence, Dict, Any, Mapping, Callable, Tuple, List

## Tool choice -----------------------------------------------------------------------------------
# Family -> {value: (namespace, function)}. The value is what a `tools` dict names; the function is
# only given where the namespace alone does not say whether the implementation is there.
TOOLS: Dict[str, Dict[str, tuple]] = {
    'mv':             {'mvutensils': ('mvu', None), 'mvgpu': ('mvgpu', None), 'mvsf': ('mvsf', None), 'mv': ('mv', None)},
    'expr':           {'akarin': ('akarin', None), 'cranexpr': ('cranexpr', None), 'std': ('std', None)},
    'rg':             {'zsmooth': ('zsmooth', None), 'neo_smo': ('neo_smo', None), 'rgsf': ('rgsf', None), 'rgvs': ('rgvs', None)},
    'median':         {'zsmooth': ('zsmooth', 'Median'), 'neo_smo': ('neo_smo', 'Median'), 'ctmf': ('ctmf', None), 'std': ('std', None)},
    'tmedian':        {'zsmooth': ('zsmooth', 'TemporalMedian'), 'neo_smo': ('neo_smo', 'TemporalMedian'), 'tmedian': ('tmedian', None)},
    'ttempsmooth':    {'zsmooth': ('zsmooth', 'TTempSmooth'), 'neo_smo': ('neo_smo', 'TTempSmooth'), 'ttmpsm': ('ttmpsm', None)},
    'fluxsmooth':     {'zsmooth': ('zsmooth', 'FluxSmoothT'), 'neo_smo': ('neo_smo', 'FluxSmoothT'), 'flux': ('flux', None)},
    'temporalsoften': {'zsmooth': ('zsmooth', 'TemporalSoften'), 'neo_smo': ('neo_smo', 'TemporalSoften'), 'focus2': ('focus2', None), 'focus': ('focus', None)},
    'boxblur':        {'vszip': ('vszip', 'BoxBlur'), 'std': ('std', 'BoxBlur')},
    'limiter':        {'vszip': ('vszip', 'Limiter'), 'std': ('std', None)},
    'planestats':     {'vszip': ('vszip', 'PlaneMinMax'), 'std': ('std', None)},
    'nnedi3':         {'sneedif': ('sneedif', None), 'nnedi3vk': ('nnedi3vk', None), 'vszipcu': ('vszipcu', 'NNEDI3'),
                       'nnedi3cl': ('nnedi3cl', None), 'znedi3': ('znedi3', None), 'nnedi3': ('nnedi3', None)},
    'eedi3':          {'eedi3vk2': ('eedi3vk2', 'EEDI3'), 'vszipcu': ('vszipcu', 'EEDI3'), 'vszipcl': ('vszipcl', 'EEDI3'),
                       'eedi3vk': ('eedi3vk', 'EEDI3'), 'eedi3cl': ('eedi3m', 'EEDI3CL'), 'vszip': ('vszip', 'EEDI3'),
                       'eedi3m': ('eedi3m', 'EEDI3'), 'vszipvk': ('vszip', 'EEDI3'),
                       'vsfeel': ('vsfeel', 'EEDI3')},
    'eedi2':          {'eedi2': ('eedi2', None), 'eedi2cuda': ('eedi2cuda', None)},
    'dfttest':        {'vszipcu': ('vszipcu', 'DFTTest'), 'dfttest2': ('dfttest2', None), 'dfttest2cpu': ('dfttest2_cpu', None),
                       'vsfeel': ('vsfeel', 'DFTTest'), 'neo_fft': ('neo_fft', 'DFTTest'), 'dfttest': ('dfttest', None)},
    'nlmeans':        {'vszip': ('vszip', 'NLMeans'), 'nlm_ispc': ('nlm_ispc', None), 'nlm_cuda': ('nlm_cuda', None),
                       'vszipcu': ('vszipcu', 'NLMeans'), 'vszipcl': ('vszipcl', 'NLMeans'), 'knlmvk': ('knlmvk', None),
                       'knlm': ('knlm', None), 'vszipvk': ('vszip', 'NLMeans'), 'vsfeel': ('vsfeel', 'NLMeans')},
    'bm3d':           {'bm3dcuda': ('bm3dcuda', None), 'bm3dhip': ('bm3dhip', None), 'bm3dmetal': ('bm3dmetal', None),
                       'bm3dvk2': ('bm3dvk2', None), 'bm3dvk': ('bm3dvk', None), 'vsfeel': ('vsfeel', 'BM3D'),
                       'bm3dcpu': ('bm3dcpu', None), 'bm3d': ('bm3d', None), 'vszip': ('vszip', 'BM3D')},
    'bilateral':      {'bilateralgpu_rtc': ('bilateralgpu_rtc', None), 'bilateralgpu': ('bilateralgpu', None),
                       'vszipcl': ('vszipcl', 'Bilateral'), 'vszipcu': ('vszipcu', 'Bilateral'),
                       'vsfeel': ('vsfeel', 'Bilateral'), 'vszip': ('vszip', 'BilateralRecursive'), 'bilateral': ('bilateral', None)},
    'dctfilter':      {'neo_smo': ('neo_smo', 'DCTFilter'), 'oxidctf': ('oxidctf', None), 'zsmooth': ('zsmooth', 'DCTFilter'), 'dctf': ('dctf', None)},
    'warp':           {'awarpsharpmt': ('awarpsharpmt', None), 'warp': ('warp', None), 'awarp': ('awarp', None)},
    'edgemasks':      {'edgemasks': ('edgemasks', None), 'std': ('std', None)},
    'tcanny':         {'tcanny': ('tcanny', None), 'tcannyx': ('tcannyx', None), 'std': ('std', None)},
    'fft3d':          {'neo_fft': ('neo_fft', 'FFT3D'), 'neo_fft3d': ('neo_fft3d', None), 'fft3dfilter': ('fft3dfilter', None)},
    'deen':           {'deen': ('deen', 'Deen'), 'neo_smo': ('neo_smo', 'Deen'), 'std': ('std', None)},
    'f3kdb':          {'neo_smo': ('neo_smo', 'F3kdb'), 'vszip': ('vszip', 'DebandF3K'), 'neo_f3kdb': ('neo_f3kdb', None), 'f3kdb': ('f3kdb', None)},
    'scd':            {'scd': ('scd', None), 'misc': ('misc', 'SCDetect'), 'std': ('std', None), 'mv': ('mv', 'SCDetection')},
    'hysteresis':     {'hysteresis': ('hysteresis', None), 'misc': ('misc', 'Hysteresis')},
    'grain':          {'noise': ('noise', None), 'grain': ('grain', None)},
    'removedirt':     {'removedirt': ('removedirt', 'SCSelect'), 'rdvs': ('rdvs', None)},
    'vinverse':       {'vinverse': ('vinverse', None), 'std': ('std', None)},
    'interlace':      {'interlace': ('interlace', None), 'std': ('std', None)},
    'motionmask':     {'motionmask': ('motionmask', None), 'std': ('std', None)},
    'msmooth':        {'msmoosh': ('msmoosh', None), 'std': ('std', None)},
    'text':           {'sub': ('sub', None), 'std': ('std', None)},
    'cnr':            {'neo_smo': ('neo_smo', 'Cnr4'), 'cnr2': ('cnr2', None), 'zsmooth': ('zsmooth', 'Cnr4')},
    'average':        {'artyfox': ('artyfox', None), 'average': ('average', None)},

    # New families from neo-smo
    'repair':         {'neo_smo': ('neo_smo', 'Repair')},
    'clense':         {'neo_smo': ('neo_smo', 'Clense'), 'neo_smo_fwd': ('neo_smo', 'ForwardClense'), 'neo_smo_bwd': ('neo_smo', 'BackwardClense')},
    'temporalrepair': {'neo_smo': ('neo_smo', 'TemporalRepair')},
    'ccd':            {'neo_smo': ('neo_smo', 'CCD'), 'zsmooth': ('zsmooth', 'CCD')},
}
# dfttest2 is a Python module over several namespaces.
_DFTTEST2_NAMESPACES = ('dfttest2_cuda', 'dfttest2_nvrtc', 'dfttest2_hip', 'dfttest2_hiprtc')
_unknown_tool_keys_warned = set()


def tool_namespace(family: str, name: str) -> str:
    '''Namespace of implementation `name` of `family`, e.g. ('mv', 'mvutensils') -> 'mvu'.'''
    return TOOLS[family][name][0]


def tool_loaded(family: str, name: str) -> bool:
    '''True if implementation `name` of `family` is loaded; the std ones always are.'''
    namespace, function = TOOLS[family][name]
    if namespace == 'std':
        return function is None or hasattr(core.std, function)
    if namespace == 'dfttest2':
        return any(hasattr(core, ns) for ns in _DFTTEST2_NAMESPACES)
    if family == 'scd' and name == 'mv':
        return any(hasattr(core, ns) and hasattr(getattr(core, ns), 'SCDetection') for ns in ('mvu', 'mvgpu', 'mv'))
    if name == 'vszipvk' and not hasattr(core.std, 'GPUUpload'):
        return False
    if not hasattr(core, namespace):
        return False
    return function is None or hasattr(getattr(core, namespace), function)


def _check_tool_keys(tools: Mapping[str, str]) -> None:
    for key in tools:
        if key not in TOOLS and key not in _unknown_tool_keys_warned:
            _unknown_tool_keys_warned.add(key)
            warnings.warn(f'tools: unknown key "{key}" is ignored (known: {", ".join(sorted(TOOLS))})')


def pick_tool(tools: Optional[Mapping[str, str]], family: str, order: Sequence[str],
              usable: Optional[Callable[[str], bool]] = None,
              candidates: Optional[Sequence[str]] = None) -> Optional[str]:
    '''Name of the implementation of `family` to use: tools[family] first, then `order`.

    `order` is the caller's own preference and `usable(name)` its check whether an implementation can serve the
    call (default: loaded); `candidates` are the implementations the call can use at all (default: `order`).
    A tools entry this call cannot use gives a warning and the normal order; an unknown value raises. Returns
    None when nothing in `order` is usable - the caller decides what that means.
    '''
    usable = usable or (lambda name: tool_loaded(family, name))
    candidates = order if candidates is None else candidates
    if tools:
        _check_tool_keys(tools)
        wanted = tools.get(family)
        if wanted is not None:
            if wanted not in TOOLS[family]:
                raise vs.Error(f'tools: "{wanted}" is no {family} implementation, use one of {", ".join(TOOLS[family])}')
            if wanted in candidates and usable(wanted):
                return wanted
            reason = 'is not loaded' if not tool_loaded(family, wanted) else 'cannot serve this call'
            warnings.warn(f'tools: {family} "{wanted}" {reason}, using the default order')
    for name in order:
        if usable(name):
            return name
    return None


def _with_neo_smo(family: str, order: Sequence[str]) -> Tuple[str, ...]:
    '''`order` with neo_smo right after zsmooth: neo_smo serves every zsmooth call, the default stays zsmooth.'''
    order = tuple(order)
    if 'zsmooth' in order and 'neo_smo' not in order and 'neo_smo' in TOOLS.get(family, {}):
        i = order.index('zsmooth') + 1
        return order[:i] + ('neo_smo',) + order[i:]
    return order


def pick_zsmooth(tools: Optional[Mapping[str, str]], family: str, order: Sequence[str],
                 usable: Optional[Callable[[str], bool]] = None) -> Optional[str]:
    '''pick_tool() for calls written for zsmooth: 'neo_smo' (same functions and arguments) when tools[family] asks for it.'''
    if tools and tools.get(family) == 'neo_smo' and 'zsmooth' in order and tool_loaded(family, 'neo_smo'):
        _check_tool_keys(tools)
        return 'neo_smo'
    return pick_tool(tools, family, order, usable)


def zsmooth_namespace(tools: Optional[Mapping[str, str]], family: str, order: Sequence[str],
                      usable: Optional[Callable[[str], bool]] = None) -> Optional[str]:
    '''Namespace for a call written for zsmooth ('zsmooth' or 'neo_smo'), None when the pick is another implementation.'''
    name = pick_zsmooth(tools, family, order, usable)
    return name if name in ('zsmooth', 'neo_smo') else None


def f3kdb_usable(name: str) -> bool:
    '''Whether f3kdb implementation `name` is loaded and has its function (neo_smo has F3kdb from 0.9.3 on).'''
    namespace, function = TOOLS['f3kdb'][name]
    return hasattr(core, namespace) and (function is None or hasattr(getattr(core, namespace), function))


def f3kdb_function(name: str) -> Callable[..., Any]:
    '''Deband function of a neo_f3kdb-compatible implementation (neo_smo, neo_f3kdb, f3kdb): same arguments and 14 bit scale.'''
    namespace, function = TOOLS['f3kdb'][name]
    return getattr(getattr(core, namespace), function or 'Deband')


def bilateral_function(name: str) -> Callable[..., Any]:
    '''Bilateral function of implementation `name` (vszip.BilateralRecursive, the others name it Bilateral).'''
    namespace, function = TOOLS['bilateral'][name]
    return getattr(getattr(core, namespace), function or 'Bilateral')


# Default order for tool_function() and the functions whose name differs between implementations.
_FUNCTION_ORDER = {
    'rg': ('zsmooth', 'rgvs'), 'fluxsmooth': ('zsmooth', 'flux'), 'tmedian': ('zsmooth', 'tmedian'),
    'dctfilter': ('dctf', 'zsmooth', 'oxidctf'), 'boxblur': ('vszip', 'std'), 'limiter': ('vszip', 'std'),
    'hysteresis': ('hysteresis', 'misc'), 'grain': ('noise', 'grain'), 'fft3d': ('neo_fft', 'neo_fft3d', 'fft3dfilter'),
    # New families from neo-smo
    'repair': ('neo_smo',),
    'clense': ('neo_smo', 'neo_smo_fwd', 'neo_smo_bwd'),
    'temporalrepair': ('neo_smo',),
    'ccd': ('zsmooth', 'neo_smo'),
}
_FUNCTION_NAMES = {
    ('flux', 'FluxSmoothT'): 'SmoothT', ('flux', 'FluxSmoothST'): 'SmoothST',
    ('fft3dfilter', 'FFT3D'): 'FFT3DFilter',
}


def tool_function(tools: Optional[Mapping[str, str]], family: str, function: str,
                  order: Optional[Sequence[str]] = None) -> Callable[..., Any]:
    '''`function` of the implementation of `family` to use, for families whose implementations take the same arguments.

    tool_function(tools, 'rg', 'Repair') is core.zsmooth.Repair or core.rgvs.Repair; the name is the one of the first
    implementation in the order (flux.SmoothT for 'FluxSmoothT', fft3dfilter.FFT3DFilter for 'FFT3D'). Without anything
    usable it is the last one in the order, so the error names the plugin the caller asked for last.
    '''
    order = _with_neo_smo(family, order or _FUNCTION_ORDER[family])

    def name_in(value: str) -> Tuple[str, str]:
        namespace = tool_namespace(family, value)
        return namespace, _FUNCTION_NAMES.get((namespace, function), function)

    def usable(value: str) -> bool:
        namespace, name = name_in(value)
        return hasattr(core, namespace) and hasattr(getattr(core, namespace), name) if namespace != 'std' \
            else hasattr(core.std, name)

    value = pick_tool(tools, family, order, usable) or order[-1]
    namespace, name = name_in(value)
    if (namespace, name) == ('neo_fft', 'FFT3D') and usable(value):
        return _neo_fft_fft3d
    return getattr(getattr(core, namespace), name)


def _neo_fft_fft3d(clip: vs.VideoNode, *args: Any, **kwargs: Any) -> vs.VideoNode:
    '''core.neo_fft.FFT3D, which limits float planes to 0..1: float chroma is moved there and back.'''
    if clip.format.color_family != vs.YUV or clip.format.sample_type != vs.FLOAT:
        return core.neo_fft.FFT3D(clip, *args, **kwargs)
    planes = kwargs.get('planes')
    planes = [planes] if isinstance(planes, int) else list(planes or range(3))
    moved = [p for p in (1, 2) if p in planes]
    shifted = core.std.Expr(clip, ['x 0.5 +' if p in moved else '' for p in range(3)])
    out = core.neo_fft.FFT3D(shifted, *args, **kwargs)
    return core.std.Expr(out, ['x 0.5 -' if p in moved else '' for p in range(3)])


# callers read the name of the plugin function
_neo_fft_fft3d.name = 'FFT3D'


class Range:
    LIMITED = vs.RANGE_LIMITED
    FULL = vs.RANGE_FULL

def resolve_range(value: Optional[Union[int, str]], name: str) -> int | None:
    if value is None:
        return None

    if value in (vs.RANGE_LIMITED, vs.RANGE_FULL):
        return value

    if isinstance(value, str):
        value = value.lower()
        if value == "limited":
            return vs.RANGE_LIMITED
        if value == "full":
            return vs.RANGE_FULL

    raise ValueError(f'"{name}" must be RANGE_LIMITED, RANGE_FULL, "limited", or "full".')

# The YUV clip with neutral chroma, like AviSynth's Greyscale(): the motion search on it finds more spots than on a GRAY clip.
def neutral_chroma(clip: vs.VideoNode) -> vs.VideoNode:
    neutral = 0.0 if clip.format.sample_type == vs.FLOAT else 1 << (clip.format.bits_per_sample - 1)
    return core.std.ShufflePlanes([clip, core.std.BlankClip(clip, color=[0, neutral, neutral], keep=True)], [0, 1, 2], vs.YUV)

def GetPlane(clip: vs.VideoNode, plane: int = 0) -> vs.VideoNode:
    """
    Extract a single plane from a clip as a GRAY clip.

    Parameters
    ----------
    clip
        Source clip.
    plane
        Plane index to extract. Defaults to ``0``.

    Returns
    -------
    vs.VideoNode
        A single-plane GRAY clip.

    Raises
    ------
    TypeError
        If ``clip`` is not a VideoNode or ``plane`` is not an integer.
    ValueError
        If the clip has no constant format or the plane index is invalid.
    """
    if not isinstance(clip, vs.VideoNode):
        raise TypeError('"clip" must be a vs.VideoNode.')

    if not isinstance(plane, int):
        raise TypeError('"plane" must be an int.')

    fmt = clip.format
    if fmt is None:
        raise ValueError('"clip" must have a constant format.')

    if not 0 <= plane < fmt.num_planes:
        raise ValueError(
            f'"plane" must be in the range [0, {fmt.num_planes}).'
        )

    # No-op for already single-plane clips.
    if fmt.num_planes == 1 and plane == 0:
        return clip

    return core.std.ShufflePlanes(clip, plane, vs.GRAY)
    
def cround(x: float) -> int:
    return math.floor(x + 0.5) if x > 0 else math.ceil(x - 0.5)

def m4(x: Union[float, int]) -> int:
    return 16 if x < 16 else cround(x / 4) * 4

def scale(value: float, peak: float) -> float:
    return cround(value * peak / 255) if peak != 1 else value / 255

def clamp(minimum: int, value: float, maximum: int) -> int:
    return int(max(minimum, min(round(value), maximum)))

def scale_value(value: Union[int, float],
                input_depth: int,
                output_depth: int,
                range_in: int = 0,
                range: Optional[int] = None,
                scale_offsets: bool = False,
                chroma: bool = False,
                ) -> Union[int, float]:
    """Scales a given numeric value between bit depths, sample types, and/or ranges.

    >>> scale_value(16, 8, 32, range_in=Range.LIMITED)
    0.0730593607305936
    >>> scale_value(16, 8, 32, range_in=Range.LIMITED, scale_offsets=True)
    0.0
    >>> scale_value(16, 8, 32, range_in=Range.LIMITED, scale_offsets=True, chroma=True)
    -0.5

    :param value:          Numeric value to be scaled.
    :param input_depth:    Bit depth of the `value` parameter. Use ``32`` for float sample type.
    :param output_depth:   Bit depth to scale the input `value` to.
    :param range_in:       Pixel range of the input `value`. No clamping is performed. See :class:`Range`.
    :param range:          Pixel range of the output `value`. No clamping is performed. See :class:`Range`.
    :param scale_offsets:  Whether or not to apply YUV offsets to float chroma and/or TV range integer values.
        (When scaling a TV range value of ``16`` to float, setting this to ``True`` will return ``0.0``
        rather than ``0.073059...``)
    :param chroma:        Whether or not to treat values as chroma instead of luma.

    :return:              Scaled numeric value.
    """
    range_in = resolve_range(range_in, "range_in")
    range = resolve_range(range, "range")
    range = range_in if range is None else range

    if input_depth == 32:
        range_in = 1

    if output_depth == 32:
        range = 1

    def peak_pixel_value(bits: int, range_: Union[int, types.Range], chroma_: bool) -> int:
        """
        _
        """
        if bits == 32:
            return 1
        if range_:
            return (1 << bits) - 1
        return (224 if chroma_ else 219) << (bits - 8)

    input_peak = peak_pixel_value(input_depth, range_in, chroma)

    output_peak = peak_pixel_value(output_depth, range, chroma)

    if input_depth == output_depth and range_in == range:
        return value

    if scale_offsets:
        if output_depth == 32 and chroma:
            value -= 128 << (input_depth - 8)
        elif range and not range_in:
            value -= 16 << (input_depth - 8)

    value *= output_peak / input_peak

    if scale_offsets:
        if input_depth == 32 and chroma:
            value += 128 << (output_depth - 8)
        elif range_in and not range:
            value += 16 << (output_depth - 8)

    return value

def Depth(
    src: vs.VideoNode,
    bits: int,
    dither_type: str = 'error_diffusion',
    range: int | str | None = None,
    range_in: int | str | None = None
) -> vs.VideoNode:
    """
    Change the bit depth of a VapourSynth clip.

    Args:
        src: Input clip.
        bits: Target bit depth.
        dither_type: Dithering algorithm used for conversion.
        range: Output range ('limited'/'full' or VapourSynth range constant).
        range_in: Input range ('limited'/'full' or VapourSynth range constant).

    Returns:
        Converted VapourSynth clip.
    """
    src_f = src.format
    src_cf = src_f.color_family
    src_bits = src_f.bits_per_sample
    src_sw = src_f.subsampling_w
    src_sh = src_f.subsampling_h

    dst_st = vs.INTEGER if bits < 32 else vs.FLOAT

    if range == 'limited':
        range = vs.RANGE_LIMITED
    elif range == 'full':
        range = vs.RANGE_FULL

    if range_in == 'limited':
        range_in = vs.RANGE_LIMITED
    elif range_in == 'full':
        range_in = vs.RANGE_FULL

    if (src_bits, range_in) == (bits, range):
        return src

    _is_api4 = hasattr(vs, "__api_version__") and vs.__api_version__.api_major == 4
    query_video_format = core.query_video_format if _is_api4 else core.register_format

    out_f = query_video_format(src_cf, dst_st, bits, src_sw, src_sh)

    return core.resize.Point(src, format=out_f.id, dither_type=dither_type, range=range, range_in=range_in)

def Padding(clip: vs.VideoNode, left: int = 0, right: int = 0, top: int = 0, bottom: int = 0) -> vs.VideoNode:
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error('Padding: this is not a clip')

    if left < 0 or right < 0 or top < 0 or bottom < 0:
        raise vs.Error('Padding: border size to pad must not be negative')

    width = clip.width + left + right
    height = clip.height + top + bottom

    return clip.resize.Point(width, height, src_left=-left, src_top=-top, src_width=width, src_height=height)

def DitherLumaRebuild(src: vs.VideoNode, s0: float = 2.0, c: float = 0.0625, chroma: bool = True, tv_range: bool = True,
                      tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''Converts luma (and chroma) to PC levels, and optionally allows tweaking for pumping up the darks. (for the clip to be fed to motion search only)'''
    # tv_range=False: the input is already full range, only the dark-boosting curve is applied and chroma is left alone.
    if not isinstance(src, vs.VideoNode):
        raise vs.Error('DitherLumaRebuild: this is not a clip')

    if src.format.color_family == vs.RGB:
        raise vs.Error('DitherLumaRebuild: RGB format is not supported')

    is_gray = src.format.color_family == vs.GRAY
    is_integer = src.format.sample_type == vs.INTEGER

    bits = src.format.bits_per_sample
    neutral = 1 << (bits - 1)
    peak = (1 << bits) - 1

    k = (s0 - 1) * c
    if not is_integer:
        t, out = 'x 0 max 1 min', ''
    elif tv_range:
        t, out = f'x {scale_value(16, 8, bits)} - {scale_value(219, 8, bits)} / 0 max 1 min', f'{scale_value(256, 8, bits)} *'
    else:
        t, out = f'x {peak} / 0 max 1 min', f'{peak} *'
    e = f'{k} {1 + c} {(1 + c) * c} {t} {c} + / - * {t} 1 {k} - * + ' + out
    EXPR = get_expr(tools)
    return EXPR(src, expr=e if is_gray else [e, f'x {neutral} - 128 * 112 / {neutral} +' if chroma and is_integer and tv_range else ''])

def _caller_name(num_stacks: int) -> str:
    import inspect
    stack = inspect.stack()
    return stack[num_stacks + 2].function if len(stack) > num_stacks + 2 else '?'


def type_error(message: str, num_stacks: int = 1) -> TypeError:
    '''TypeError naming the function num_stacks levels up, as mvsfunc's helper of the same name.'''
    return TypeError(f'[{_caller_name(num_stacks)}] {message}')


def value_error(message: str, num_stacks: int = 1) -> ValueError:
    '''ValueError naming the function num_stacks levels up, as mvsfunc's helper of the same name.'''
    return ValueError(f'[{_caller_name(num_stacks)}] {message}')


def is_limited_range(clip: vs.VideoNode, default: bool = True) -> bool:
    '''True if frame 0 is tagged as limited (TV) range; `default` if the clip carries no range property.'''
    prop_name = '_Range' if core.core_version.release_major >= 74 else '_ColorRange'
    with clip.get_frame(0) as frame:
        value = frame.props.get(prop_name)
    return default if value is None else value == vs.RANGE_LIMITED

def _pow_guard(expr: str) -> str:
    '''Rewrite pow/** so a base <= 0 with a non-integer exponent gives 0 like std.Expr (akarin 1.5.0 returns ~FLT_MAX).'''
    tokens = expr.split()
    if 'pow' not in tokens and '**' not in tokens:
        return expr
    out = []
    for tok in tokens:
        if tok not in ('pow', '**'):
            out.append(tok)
            continue
        try:
            exponent = float(out[-1])
        except (IndexError, ValueError):
            exponent = None
        if exponent is not None and exponent.is_integer():
            out.append(tok)
        elif exponent is not None:
            literal = out.pop()
            out += ['powb!', 'powb@', '0', '<=', '0', 'powb@', literal, 'pow', '?']
        else:
            out += ['powe!', 'powb!', 'powb@', '0', '<=', 'powe@', 'powe@', 'trunc', '=', 'not', 'and', '0', 'powb@', 'powe@', 'pow', '?']
    return ' '.join(out)

def _akarin_expr(clips: Union[vs.VideoNode, Sequence[vs.VideoNode]], expr: Union[str, List[str], Tuple[str, ...]], *args: Any, **kwargs: Any) -> vs.VideoNode:
    '''akarin.Expr with the pow workaround of _pow_guard.'''
    expr = [_pow_guard(e) for e in expr] if isinstance(expr, (list, tuple)) else _pow_guard(expr)
    return core.akarin.Expr(clips, expr, *args, **kwargs)

def _cranexpr_expr(clips: Union[vs.VideoNode, Sequence[vs.VideoNode]], expr: Union[str, List[str], Tuple[str, ...]], *args: Any, **kwargs: Any) -> vs.VideoNode:
    '''cranexpr.Expr with the results of akarin and std: pow and sqrt of a negative value give 0, 9-15 bit output ends at the peak of the format.'''
    target = kwargs.get('format', args[0] if args else None)
    fmt = (clips if isinstance(clips, vs.VideoNode) else clips[0]).format if target is None else core.get_video_format(int(target))
    limit = f' {(1 << fmt.bits_per_sample) - 1} min' if fmt.sample_type == vs.INTEGER and 8 < fmt.bits_per_sample < 16 else ''

    def guard(text: str) -> str:
        if not text.strip():
            return text
        return ' '.join('0 max sqrt' if token == 'sqrt' else token for token in _pow_guard(text).split()) + limit
    return core.cranexpr.Expr(clips, [guard(e) for e in expr] if isinstance(expr, (list, tuple)) else guard(expr), *args, **kwargs)

# Namespaces whose functions return GPU-resident frames (VapourSynth R80+); their results are downloaded by gpu_download().
_GPU_RESIDENT = ('vsfeel', 'bm3dvk', 'bm3dvk2', 'knlmvk')


def gpu_download(namespace: str, clip: vs.VideoNode) -> vs.VideoNode:
    '''The clip as CPU frames: std.GPUDownload behind a namespace that returns GPU-resident frames, unchanged otherwise.'''
    return core.std.GPUDownload(clip) if namespace in _GPU_RESIDENT else clip


def vszip_vk(function: str) -> Callable[..., vs.VideoNode]:
    '''core.vszip.<function> on the Vulkan GPU (vszip 25+, VapourSynth R82+), returning CPU frames in the input format.

    The clip and every clip argument are uploaded; the Vulkan backends take 8/16 bit integer, half and float only, so
    other integer depths run at 16 bit.
    '''
    def to_gpu(clip: vs.VideoNode) -> vs.VideoNode:
        if clip.format.sample_type == vs.INTEGER and clip.format.bits_per_sample not in (8, 16):
            clip = core.resize.Point(clip, format=clip.format.replace(bits_per_sample=16))
        return core.std.GPUUpload(clip)

    def run(clip: vs.VideoNode, *args: Any, **kwargs: Any) -> vs.VideoNode:
        kwargs = {key: to_gpu(value) if isinstance(value, vs.VideoNode) else value for key, value in kwargs.items()}
        out = core.std.GPUDownload(getattr(core.vszip, function)(to_gpu(clip), *args, **kwargs))
        return out if out.format.id == clip.format.id else core.resize.Point(out, format=clip.format.id)
    return run


def vsfeel_vk(function: str) -> Callable[..., vs.VideoNode]:
    '''core.vsfeel.<function> (Vulkan, VapourSynth R80+), returning CPU frames in the input format.

    vsfeel takes 16 bit integer, half and float only: other integer depths, also of clip arguments, run at 16 bit.
    '''
    def to_16(clip: vs.VideoNode) -> vs.VideoNode:
        if clip.format.sample_type == vs.INTEGER and clip.format.bits_per_sample != 16:
            return core.resize.Point(clip, format=clip.format.replace(bits_per_sample=16))
        return clip

    def run(clip: vs.VideoNode, *args: Any, **kwargs: Any) -> vs.VideoNode:
        kwargs = {key: to_16(value) if isinstance(value, vs.VideoNode) else value for key, value in kwargs.items()}
        out = core.std.GPUDownload(getattr(core.vsfeel, function)(to_16(clip), *args, **kwargs))
        return out if out.format.id == clip.format.id else core.resize.Point(out, format=clip.format.id)
    return run


def run_at_16(function: Callable[..., vs.VideoNode], clip: vs.VideoNode, **kwargs: Any) -> vs.VideoNode:
    '''function(clip, **kwargs) for a plugin without 9-15 bit input: such clips, also clip arguments, run at 16 bit.'''
    def to_16(value: Any) -> Any:
        if isinstance(value, vs.VideoNode) and value.format.sample_type == vs.INTEGER and 8 < value.format.bits_per_sample < 16:
            return core.resize.Point(value, format=value.format.replace(bits_per_sample=16))
        return value
    out = function(to_16(clip), **{key: to_16(value) for key, value in kwargs.items()})
    return out if out.format.id == clip.format.id else core.resize.Point(out, format=clip.format.id)


def CAS(clip: vs.VideoNode, sharpness: float = 0.5, planes: Optional[Union[int, Sequence[int]]] = None) -> vs.VideoNode:
    '''core.cas.CAS with a correct last column: the plugin reads beyond the right edge of planes whose width is no multiple of 16.

    planes: default as in the plugin, all for RGB, else the first.
    '''
    fmt = clip.format
    if planes is None:
        planes = range(3) if fmt.color_family == vs.RGB else [0]
    planes = [planes] if isinstance(planes, int) else list(planes)
    if all((clip.width >> (fmt.subsampling_w if p else 0)) % 16 == 0 for p in planes):
        return core.cas.CAS(clip, sharpness=sharpness, planes=planes)

    def sharpen(plane: vs.VideoNode) -> vs.VideoNode:
        width, missing = plane.width, -plane.width % 16
        if missing == 0:
            return core.cas.CAS(plane, sharpness=sharpness)
        if width <= missing:
            return core.cas.CAS(plane, sharpness=sharpness, opt=1)  # too narrow to mirror, the C code has no such problem
        # mirrored without repeating the last column, as the C code of the plugin does it
        mirrored = core.std.CropRel(plane, left=width - 1 - missing, right=1).std.FlipHorizontal()
        padded = core.std.StackHorizontal([plane, mirrored])
        return core.std.CropRel(core.cas.CAS(padded, sharpness=sharpness), right=missing)

    if fmt.num_planes == 1:
        return sharpen(clip)
    parts = [core.std.ShufflePlanes(clip, p, vs.GRAY) for p in range(fmt.num_planes)]
    parts = [sharpen(part) if p in planes else part for p, part in enumerate(parts)]
    return core.std.CopyFrameProps(core.std.ShufflePlanes(parts, [0, 0, 0], fmt.color_family), clip)


def bilateral_port_args(namespace: str, sigma_spatial: float) -> Dict[str, Any]:
    '''Extra arguments for a GPU bilateral port: bilateralgpu_rtc fails with shared memory above radius 49 (radius ~ 3 * sigma_spatial).'''
    return {'use_shared_memory': False} if namespace == 'bilateralgpu_rtc' and 3 * sigma_spatial >= 49 else {}

def expr_backend(tools: Optional[Mapping[str, str]] = None) -> str:
    '''Name of the Expr backend get_expr() returns: 'akarin', 'cranexpr' or 'std'.'''
    return pick_tool(tools, 'expr', ('akarin', 'cranexpr', 'std')) or 'std'


def get_expr(tools: Optional[Mapping[str, str]] = None) -> Callable[..., vs.VideoNode]:
    '''Return the Expr backend: tools['expr'], else the best available of akarin, cranexpr, std.'''
    name = expr_backend(tools)
    return {'akarin': _akarin_expr, 'cranexpr': _cranexpr_expr}.get(name) or core.std.Expr


_EXPR_VARIABLES = 'xyzabcdefghijklmnopqrstuvw'
_RELATIVE_PIXEL = re.compile(r'(?<![A-Za-z0-9_])([a-z])\[(-?\d+),(-?\d+)\]')


def _shift_plane(plane: vs.VideoNode, dx: int, dy: int) -> vs.VideoNode:
    # crop and repeat the edge pixel: akarin clamps out-of-range pixels, resize would mirror them
    if dx > 0:
        plane = core.std.StackHorizontal([core.std.Crop(plane, left=dx)] + [core.std.Crop(plane, left=plane.width - 1)] * dx)
    elif dx < 0:
        plane = core.std.StackHorizontal([core.std.Crop(plane, right=plane.width - 1)] * -dx + [core.std.Crop(plane, right=-dx)])
    if dy > 0:
        plane = core.std.StackVertical([core.std.Crop(plane, top=dy)] + [core.std.Crop(plane, top=plane.height - 1)] * dy)
    elif dy < 0:
        plane = core.std.StackVertical([core.std.Crop(plane, bottom=plane.height - 1)] * -dy + [core.std.Crop(plane, bottom=-dy)])
    return plane


def shift_clip(clip: vs.VideoNode, dx: int, dy: int) -> vs.VideoNode:
    '''Every plane moved by whole pixels of its own size: pixel (i, j) shows the input at (i + dx, j + dy), edges clamped like akarin's x[dx,dy].'''
    if clip.format.num_planes == 1:
        return _shift_plane(clip, dx, dy)
    planes = [_shift_plane(core.std.ShufflePlanes(clip, plane, vs.GRAY), dx, dy) for plane in range(clip.format.num_planes)]
    return core.std.CopyFrameProps(core.std.ShufflePlanes(planes, [0, 0, 0], clip.format.color_family), clip)


def relative_expr(clips: Union[vs.VideoNode, Sequence[vs.VideoNode]], expr: Union[str, Sequence[str]],
                  tools: Optional[Mapping[str, str]] = None, **kwargs: Any) -> vs.VideoNode:
    '''Expr with relative pixel access (x[dx,dy], edges clamped): akarin or cranexpr as is, std.Expr on shifted copies of the clips.'''
    clips = [clips] if isinstance(clips, vs.VideoNode) else list(clips)
    if expr_backend(tools) != 'std':
        return get_expr(tools)(clips, expr, **kwargs)
    exprs = [expr] if isinstance(expr, str) else list(expr)
    names: Dict[Tuple[str, int, int], str] = {}
    for text in exprs:
        for match in _RELATIVE_PIXEL.finditer(text):
            letter, dx, dy = match.group(1), int(match.group(2)), int(match.group(3))
            if (dx, dy) == (0, 0) or (letter, dx, dy) in names:
                continue
            if len(clips) >= len(_EXPR_VARIABLES):
                raise vs.Error('relative_expr: std.Expr takes at most %d clips' % len(_EXPR_VARIABLES))
            clips.append(shift_clip(clips[_EXPR_VARIABLES.index(letter)], dx, dy))
            names[(letter, dx, dy)] = _EXPR_VARIABLES[len(clips) - 1]

    def replace(match: re.Match) -> str:
        letter, dx, dy = match.group(1), int(match.group(2)), int(match.group(3))
        return letter if (dx, dy) == (0, 0) else names[(letter, dx, dy)]

    return core.std.Expr(clips, [_RELATIVE_PIXEL.sub(replace, text) for text in exprs], **kwargs)

def get_rg(is_float: bool = False, tools: Optional[Mapping[str, str]] = None) -> Callable[..., vs.VideoNode]:
    '''Return the RemoveGrain implementation: tools['rg'], else zsmooth, rgsf (float only), rgvs.'''
    name = pick_tool(tools, 'rg', _with_neo_smo('rg', ('zsmooth', 'rgsf', 'rgvs') if is_float else ('zsmooth', 'rgvs')))
    return getattr(core, tool_namespace('rg', name or 'rgvs')).RemoveGrain

def get_tcanny(tools: Optional[Mapping[str, str]] = None) -> Optional[Callable[..., vs.VideoNode]]:
    '''TCanny of tools['tcanny'], else tcannyx, tcanny (same arguments and output); None for the std fallback.'''
    name = pick_tool(tools, 'tcanny', ('tcannyx', 'tcanny', 'std'))
    return None if name in (None, 'std') else getattr(core, tool_namespace('tcanny', name)).TCanny

def tcanny_plugin(tools: Optional[Mapping[str, str]] = None) -> Callable[..., vs.VideoNode]:
    '''TCanny for calls without a std stand-in: tools['tcanny'] if it names a loaded plugin, else tcannyx, tcanny.'''
    wanted = (tools or {}).get('tcanny')
    if wanted in ('tcanny', 'tcannyx') and tool_loaded('tcanny', wanted):
        return getattr(core, wanted).TCanny
    return getattr(core, 'tcannyx' if tool_loaded('tcanny', 'tcannyx') else 'tcanny').TCanny

def BoxFilter(input: vs.VideoNode, radius: int = 16, radius_v: Optional[int] = None, planes: Optional[Union[int, Sequence[int]]] = None,
              fmtc_conv: int = 0, radius_thr: Optional[int] = None,
              resample_args: Optional[Dict[str, Any]] = None, keep_bits: bool = True,
              depth_args: Optional[Dict[str, Any]] = None, tools: Optional[Mapping[str, str]] = None
              ) -> vs.VideoNode:
    '''Box filter

    Performs a box filtering on the input clip.
    Box filtering consists in averaging all the pixels in a square area whose center is the output pixel.
    You can approximate a large gaussian filtering by cascading a few box filters.

    Args:
        input: Input clip to be filtered.

        radius, radius_v: (int) Size of the averaged square. The size is (radius*2-1) * (radius*2-1).
            If "radius_v" is None, it will be set to "radius".
            Default is 16.

        planes: (int []) Whether to process the corresponding plane. By default, every plane will be processed.
            The unprocessed planes will be copied from the source clip, "input".

        fmtc_conv: (0~2) Whether to use fmtc.resample for convolution.
            It's recommended to input clip without chroma subsampling when using fmtc.resample, otherwise the output may be incorrect.
            0: False. 1: True (except both "radius" and "radius_v" is strictly smaller than 4).
                2: Auto, determined by radius_thr (exclusive).
            Default is 0.

        radius_thr: (int) Threshold of wheter to use fmtc.resample when "fmtc_conv" is 2.
            Default is 11 for integer input and 21 for float input.
            Only works when "fmtc_conv" is enabled.

        resample_args: (dict) Additional parameters passed to core.fmtc.resample in the form of dict.
            It's recommended to set "flt" to True for higher precision, like:
                flt = muf.BoxFilter(src, resample_args=dict(flt=True))
            Only works when "fmtc_conv" is enabled.
            Default is {}.

        keep_bits: (bool) Whether to keep the bitdepth of the output the same as input.
            Only works when "fmtc_conv" is enabled and input is integer.

        depth_args: (dict) Additional parameters passed to Depth in the form of dict.
            Only works when "fmtc_conv" is enabled, input is integer and "keep_bits" is True.
            Keys should match helpers.Depth's signature (range, range_in, dither_type)"
            Default is {}.

        tools: (dict) tools['boxblur'] ('vszip' or 'std') picks the BoxBlur implementation.

    '''

    funcName = 'BoxFilter'

    if not isinstance(input, vs.VideoNode):
        raise TypeError(funcName + ': \"input\" must be a clip!')

    if planes is None:
        planes = list(range(input.format.num_planes))
    elif isinstance(planes, int):
        planes = [planes]

    if radius_v is None:
        radius_v = radius

    if radius == radius_v == 1:
        return input

    if radius_thr is None:
        radius_thr = 21 if input.format.sample_type == vs.FLOAT else 11 # Values are measured from my experiment

    if resample_args is None:
        resample_args = {}

    if depth_args is None:
        depth_args = {}

    boxblur = pick_tool(tools, 'boxblur', ('vszip', 'std'))
    planes2 = [(3 if i in planes else 2) for i in range(input.format.num_planes)]
    width = radius * 2 - 1
    width_v = radius_v * 2 - 1
    kernel = [1 / width] * width
    kernel_v = [1 / width_v] * width_v

    # process
    if input.format.sample_type == vs.FLOAT:
        if core.core_version.release_major < 33:
            raise NotImplementedError(funcName + (': Please update your VapourSynth.'
                'BoxBlur on float sample has not yet been implemented on current version.'))
        elif radius == radius_v == 2 or radius == radius_v == 3:
            return core.std.Convolution(input, [1] * ((radius * 2 - 1) * (radius * 2 - 1)), planes=planes, mode='s')

        else:
            if fmtc_conv == 1 or (fmtc_conv != 0 and radius > radius_thr): # Use fmtc.resample for convolution
                flt = core.fmtc.resample(input, kernel='impulse', impulseh=kernel, impulsev=kernel_v, planes=planes2,
                    cnorm=False, fh=-1, fv=-1, center=False, **resample_args)
                return flt # No bitdepth conversion is required since fmtc.resample outputs the same bitdepth as input

            elif boxblur == 'vszip':
                return core.vszip.BoxBlur(input, hradius=radius-1, vradius=radius_v-1, planes=planes)

            elif core.core_version.release_major >= 39:
                return core.std.BoxBlur(input, hradius=radius-1, vradius=radius_v-1, planes=planes)

            else: # BoxBlur on float sample has not been implemented
                if radius > 1:
                    input = core.std.Convolution(input, [1] * (radius * 2 - 1), planes=planes, mode='h')
                if radius_v > 1:
                    input = core.std.Convolution(input, [1] * (radius_v * 2 - 1), planes=planes, mode='v')
                return input

    else: # input.format.sample_type == vs.INTEGER
        if radius == radius_v == 2 or radius == radius_v == 3:
            return core.std.Convolution(input, [1] * ((radius * 2 - 1) * (radius * 2 - 1)), planes=planes, mode='s')

        else:
            if fmtc_conv == 1 or (fmtc_conv != 0 and radius > radius_thr): # Use fmtc.resample for convolution
                flt = core.fmtc.resample(input, kernel='impulse', impulseh=kernel, impulsev=kernel_v, planes=planes2,
                    cnorm=False, fh=-1, fv=-1, center=False, **resample_args)
                if keep_bits and input.format.bits_per_sample != flt.format.bits_per_sample:
                    flt = Depth(flt, bits=input.format.bits_per_sample, **depth_args)
                return flt

            elif boxblur == 'vszip':
                return core.vszip.BoxBlur(input, hradius=radius-1, vradius=radius_v-1, planes=planes)

            elif hasattr(core.std, 'BoxBlur'):
                return core.std.BoxBlur(input, hradius=radius-1, vradius=radius_v-1, planes=planes)

            else: # BoxBlur was not found
                if radius > 1:
                    input = core.std.Convolution(input, [1] * (radius * 2 - 1), planes=planes, mode='h')
                if radius_v > 1:
                    input = core.std.Convolution(input, [1] * (radius_v * 2 - 1), planes=planes, mode='v')
                return input
                
## NNEDI3 ----------------------------------------------------------------------------------------
# (namespace, function, name of its device argument, parameters only it understands)
_NNEDI3_IMPLS = (
    ('sneedif',  'NNEDI3',     'device',       ('dw', 'transpose_first')),
    ('nnedi3vk', 'NNEDI3',     'device_index', ('coopvec', 'num_streams')),
    ('vszipcu',  'NNEDI3',     'device_id',    ('num_streams',)),
    ('nnedi3cl', 'NNEDI3CL',   'device',       ('dw',)),
    ('znedi3',   'nnedi3',     None,           ('opt', 'int16_prescreener', 'int16_predictor', 'exp', 'show_mask')),
    ('nnedi3',   'nnedi3',     None,           ('opt', 'int16_prescreener', 'int16_predictor', 'exp')),
)
_NNEDI3_GPU = ('sneedif', 'nnedi3vk', 'vszipcu', 'nnedi3cl')
_NNEDI3_CPU = ('znedi3', 'nnedi3')
# Parameters every implementation understands; anything else is dropped unless it is listed as an
# extra of the chosen one.
_NNEDI3_COMMON = ('field', 'dh', 'planes', 'nsize', 'nns', 'qual', 'etype', 'pscrn')


def _nnedi3CanRun(namespace: str, kwargs: Dict[str, Any]) -> bool:
    if not hasattr(core, namespace):
        return False
    # sneedif is an OpenCL port whose prescreener only covers 1 and 2; anything else does not fail
    # cleanly but blows up while building the kernel.
    if namespace == 'sneedif' and kwargs.get('pscrn') not in (None, 1, 2):
        return False
    # Only sneedif (and nnedi3cl) can double the width in one call.
    if kwargs.get('dw') and namespace not in ('sneedif', 'nnedi3cl'):
        return False
    return True


def NNEDI3(clip: vs.VideoNode, gpu: Optional[bool] = None, device: Optional[int] = None,
           tools: Optional[Mapping[str, str]] = None, **kwargs: Any) -> vs.VideoNode:
    '''Calls the NNEDI3 implementation that is loaded.

    Looked for in this order, the first one that is loaded and can serve the call wins:
      gpu true/None : sneedif, nnedi3vk, vszipcu, nnedi3cl, znedi3, nnedi3
      gpu false     : znedi3, nnedi3, sneedif, nnedi3vk, vszipcu, nnedi3cl

    It is a preference, not a restriction - with `gpu=False` and only a GPU port loaded that port
    is still used. Which of them exist is decided by whoever loaded the plugins.

    Args:
        gpu: The caller's own opencl/gpu switch. Only reorders the search.
        device: Device number, passed on under whatever name the implementation uses.
        tools: tools['nnedi3'] names the implementation to use; `gpu` then has no effect.

    `pscrn` above 2 and `dw` are not available everywhere - a call using them skips the
    implementations that cannot serve it.
    '''
    order = (_NNEDI3_CPU + _NNEDI3_GPU) if gpu is False else (_NNEDI3_GPU + _NNEDI3_CPU)
    known = {ns: (fn, dev, extra) for ns, fn, dev, extra in _NNEDI3_IMPLS}
    namespace = pick_tool(tools, 'nnedi3', order, lambda name: _nnedi3CanRun(name, kwargs))
    if namespace is not None:
        function, deviceArg, extras = known[namespace]
        args = {k: v for k, v in kwargs.items() if k in _NNEDI3_COMMON or k in extras}
        # Callers use -1 for "let it choose"; nnedi3vk and vszipcu reject negative ids outright,
        # so that is expressed by leaving the argument out.
        if deviceArg is not None and device is not None and device >= 0:
            args[deviceArg] = device
        result = getattr(getattr(core, namespace), function)(clip, **args)
        # znedi3 clips 9 to 15 bit output at 65535 instead of the peak of the format
        if namespace == 'znedi3' and clip.format.sample_type == vs.INTEGER and 8 < clip.format.bits_per_sample < 16:
            result = result.std.Limiter(planes=args.get('planes'))
        return result
    raise vs.Error('NNEDI3: no usable implementation loaded '
                   '(looked for %s)' % ', '.join(order))


## EEDI3 -----------------------------------------------------------------------------------------
# Namespaces whose filters take 8/16 bit integer, half and float only.
_NO_9_TO_15_BIT = ('vszipcu', 'vszipcl')
# (namespace, function, name of its device argument, parameters beyond the common set)
# Older plugins stay in the list for compatibility, even where they are rarely offered.
_EEDI3_IMPLS = (
    ('eedi3vk2', 'EEDI3',   'device_index', ('planes', 'mclip', 'list_device', 'num_streams')),
    ('vszipcu',  'EEDI3',   'device_id',    ('num_streams',)),
    ('vszipcl',  'EEDI3',   'device_id',    ('num_streams', 'tune')),
    ('eedi3vk',  'EEDI3',   'device_index', ('planes', 'mclip')),
    ('eedi3m',   'EEDI3CL', 'device',       ('planes', 'mclip')),
    ('vsfeel',   'EEDI3',   None,           ('planes', 'mclip')),
    ('vszip',    'EEDI3',   None,           ('mclip',)),
    ('eedi3m',   'EEDI3',   None,           ('planes', 'mclip', 'ucubic', 'cost3', 'opt')),
)
_EEDI3_GPU = (('eedi3vk2', 'EEDI3'), ('vszipcu', 'EEDI3'), ('vszipcl', 'EEDI3'),
              ('eedi3vk', 'EEDI3'), ('eedi3m', 'EEDI3CL'))
_EEDI3_CPU = (('vszip', 'EEDI3'), ('eedi3m', 'EEDI3'))
_EEDI3_COMMON = ('field', 'dh', 'alpha', 'beta', 'gamma', 'nrad', 'mdis', 'hp',
                 'vcheck', 'vthresh0', 'vthresh1', 'vthresh2', 'sclip')
# What each implementation expects `mclip` to look like - and the two flavours are mutually
# exclusive: eedi3m/eedi3vk want the clip's own format ("mclip's format and dimensions don't
# match"), vszip wants Gray ("mclip must be Gray"). Switching implementations behind the caller's
# back would therefore turn a valid mask into an invalid one.
_EEDI3_MCLIP = {'vszip': 'gray', 'vsfeel': 'gray', 'eedi3m': 'same', 'eedi3vk2': 'same', 'eedi3vk': 'same'}


def _hasFunction(namespace: str, function: str) -> bool:
    return hasattr(core, namespace) and hasattr(getattr(core, namespace), function)


def _eedi3_args(namespace: str, function: str, clip: vs.VideoNode, kwargs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    '''The arguments namespace.function gets for this call, None if it cannot serve it.'''
    if not _hasFunction(namespace, function):
        return None
    known = {(ns, fn): (dev, extra) for ns, fn, dev, extra in _EEDI3_IMPLS}
    extras = known[(namespace, function)][1]
    allowed = _EEDI3_COMMON + extras
    args = dict(kwargs)
    if 'planes' not in extras and 'planes' in args:
        wanted = args['planes']
        if isinstance(wanted, int): wanted = [wanted]
        if sorted(wanted) != list(range(clip.format.num_planes)):
            return None           # a real restriction this implementation cannot express
        del args['planes']        # asks for every plane, which is what it does anyway
    if any(k not in allowed for k in args):
        return None
    if 'mclip' in args:
        wantsGray = _EEDI3_MCLIP.get(namespace) == 'gray'
        isGray = args['mclip'].format.color_family == vs.GRAY
        if wantsGray != isGray:
            return None           # this one would reject the mask the caller built
    return args


def EEDI3(clip: vs.VideoNode, gpu: Optional[bool] = None, device: Optional[int] = None,
          tools: Optional[Mapping[str, str]] = None, **kwargs: Any) -> vs.VideoNode:
    '''Calls the EEDI3 implementation that is loaded.

    Looked for in this order, the first one that is loaded and can serve the call wins:
      gpu true/None : eedi3vk2, vszipcu, vszipcl, eedi3vk, eedi3m.EEDI3CL, vszip, eedi3m
      gpu false     : vszip, eedi3m, then the GPU ones

    It is a preference, not a restriction. Which of them exist is decided by whoever loaded the
    plugins.

    Not every implementation takes every argument - vszip and its GPU siblings have no `planes`
    (they always process every plane), and the CUDA/OpenCL ones no `mclip`. A call that uses one of
    those skips the implementations that cannot serve it, so the picture stays the same. A `planes`
    that names *all* planes is dropped instead: it asks for what those implementations do anyway.
    tools['eedi3'] names the implementation to use ('eedi3cl' is eedi3m.EEDI3CL, 'vszipvk' vszip on the Vulkan GPU,
    'vsfeel' vapoursynth-feel on the Vulkan GPU); `gpu` then has no effect. The last two are only used by name.
    '''
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    order = (_EEDI3_CPU + _EEDI3_GPU) if gpu is False else (_EEDI3_GPU + _EEDI3_CPU)
    by_name = {name: nf for name, nf in TOOLS['eedi3'].items()}
    names = [next(name for name, nf in by_name.items() if nf == pair) for pair in order]
    name = pick_tool(tools, 'eedi3', names, lambda n: (n != 'vszipvk' or tool_loaded('eedi3', n))
                     and _eedi3_args(*by_name[n], clip, kwargs) is not None, candidates=names + ['vszipvk', 'vsfeel'])
    if name == 'vszipvk':
        return vszip_vk('EEDI3')(clip, **_eedi3_args('vszip', 'EEDI3', clip, kwargs))
    if name == 'vsfeel':
        return vsfeel_vk('EEDI3')(clip, **_eedi3_args('vsfeel', 'EEDI3', clip, kwargs))
    if name is not None:
        namespace, function = by_name[name]
        args = _eedi3_args(namespace, function, clip, kwargs)
        deviceArg = {(ns, fn): dev for ns, fn, dev, _ in _EEDI3_IMPLS}[(namespace, function)]
        if deviceArg is not None and device is not None and device >= 0:
            args[deviceArg] = device
        call = getattr(getattr(core, namespace), function)
        return run_at_16(call, clip, **args) if namespace in _NO_9_TO_15_BIT else call(clip, **args)
    raise vs.Error('EEDI3: no usable implementation loaded for this call '
                   '(looked for %s)' % ', '.join('%s.%s' % nf for nf in order))


## DFTTest ---------------------------------------------------------------------------------------
# Parameters core.dfttest.DFTTest and core.neo_fft.DFTTest know but the GPU implementations do not.
_DFTTEST_NOT_IN_VSZIPCU = ('smode', 'tmode', 'tosize', 'nlocation', 'alpha', 'opt')
_DFTTEST_NOT_IN_DFTTEST2 = ('tmode', 'tosize', 'nlocation', 'opt')
# GPU backends of dfttest2 that are fixed to sbsize=16 and tbsize in (1, 3, 5, 7); the CPU one ('dfttest2cpu') is too.
_DFTTEST2_FIXED_BLOCK = ('dfttest2_nvrtc', 'dfttest2_hiprtc')
# ... and the ones that take any block size.
_DFTTEST2_ANY_BLOCK = ('dfttest2_cuda', 'dfttest2_hip')


def _vszipcuCanRun(kwargs: Dict[str, Any]) -> bool:
    if not hasattr(core, 'vszipcu'):
        return False
    # An NVRTC port: 16x16 spatial window and a temporal window of 1, 3, 5 or 7 only.
    if not _dfttest2FixedBlock(kwargs):
        return False
    return not any(name in kwargs for name in _DFTTEST_NOT_IN_VSZIPCU)


def _vsfeelCanRun(kwargs: Dict[str, Any]) -> bool:
    # Vulkan port of the fixed-block kernels: 16x16 spatial window, temporal window 1, 3, 5 or 7; 16 bit integer, 16 or 32 bit float
    # input (vapoursynth-feel 1.2.0+), other integer depths are run at 16 bit by DFTTest().
    if not hasattr(core, 'vsfeel') or not _dfttest2FixedBlock(kwargs):
        return False
    return not any(name in kwargs for name in _DFTTEST_NOT_IN_VSZIPCU)


def _dfttest2FixedBlock(kwargs: Dict[str, Any]) -> bool:
    return kwargs.get('sbsize', 16) == 16 and kwargs.get('tbsize', 3) in (1, 3, 5, 7)


def _dfttest2Knows(kwargs: Dict[str, Any]) -> bool:
    return kwargs.get('smode', 1) == 1 and not any(name in kwargs for name in _DFTTEST_NOT_IN_DFTTEST2)


def _dfttest2CanRun(kwargs: Dict[str, Any]) -> bool:
    if not _dfttest2Knows(kwargs):
        return False
    if _dfttest2FixedBlock(kwargs):
        return any(hasattr(core, name) for name in _DFTTEST2_FIXED_BLOCK + _DFTTEST2_ANY_BLOCK)
    return any(hasattr(core, name) for name in _DFTTEST2_ANY_BLOCK)


def _dfttest2CpuCanRun(kwargs: Dict[str, Any]) -> bool:
    # dfttest2_cpu is only right with the rectangular temporal window (twin 7), the others darken the picture
    return hasattr(core, 'dfttest2_cpu') and _dfttest2FixedBlock(kwargs) and _dfttest2Knows(kwargs) \
        and (kwargs.get('twin', 7) == 7 or kwargs.get('tbsize', 3) == 1)


def _dfttest2GpuBackend(kwargs: Dict[str, Any], device_id: int) -> Any:
    '''The GPU backend of dfttest2 for this call: the fixed-block kernels where they fit, the FFT ones otherwise.'''
    import dfttest2
    if _dfttest2FixedBlock(kwargs):
        if hasattr(core, 'dfttest2_nvrtc'):
            return dfttest2.Backend.NVRTC(device_id=device_id)
        if hasattr(core, 'dfttest2_hiprtc'):
            return dfttest2.Backend.HIPRTC(device_id=device_id)
    if hasattr(core, 'dfttest2_cuda'):
        return dfttest2.Backend.cuFFT(device_id=device_id)
    return dfttest2.Backend.hipFFT(device_id=device_id)


def DFTTest(clip: vs.VideoNode, cuda: Optional[bool] = None, tools: Optional[Mapping[str, str]] = None,
            device_id: Optional[int] = None, **kwargs: Any) -> vs.VideoNode:
    '''Calls the first DFTTest implementation that is loaded, GPU ones first.

    Looked for in this order: core.vszipcu.DFTTest (CUDA), dfttest2.DFTTest on a GPU backend (CUDA/HIP), core.vsfeel.DFTTest
    (Vulkan, VapourSynth R80+, GPU-resident frames downloaded here) and core.neo_fft.DFTTest or core.dfttest.DFTTest (CPU). dfttest2's CPU backend is only used when tools['dfttest'] asks
    for 'dfttest2cpu'.
    Which of them is available is decided by whoever loaded the plugins.

    Args:
        cuda: False forces the CPU implementation, True and None look for a GPU one first.
            Kept for the callers that have their own cuda/opencl/gpu switch.
        tools: tools['dfttest'] ('vszipcu', 'dfttest2', 'dfttest2cpu', 'vsfeel', 'neo_fft' or 'dfttest') names the implementation;
            `cuda` then has no effect.
        device_id: GPU for the CUDA ports; None or a negative value leaves the choice to the plugin.
            dfttest2 takes it through its GPU backend.

    An implementation is only used when it can actually handle the call: neither GPU one takes
    every parameter, and most of their backends are fixed to a spatial block size of 16. Calls
    they cannot serve use the CPU version, which then has to be loaded as well.
    '''
    can_run = {'vszipcu': _vszipcuCanRun, 'dfttest2': _dfttest2CanRun, 'dfttest2cpu': _dfttest2CpuCanRun,
               'vsfeel': _vsfeelCanRun,
               'neo_fft': lambda _: hasattr(core, 'neo_fft') and hasattr(core.neo_fft, 'DFTTest'),
               'dfttest': lambda _: hasattr(core, 'dfttest')}
    order = ('neo_fft', 'dfttest') if cuda is False else ('vszipcu', 'dfttest2', 'vsfeel', 'neo_fft', 'dfttest')
    name = pick_tool(tools, 'dfttest', order, lambda n: can_run[n](kwargs), candidates=tuple(can_run))
    on_device = device_id is not None and device_id >= 0
    if name == 'vszipcu':
        if on_device:
            kwargs['device_id'] = device_id
        return core.vszipcu.DFTTest(clip, **kwargs)
    if name == 'vsfeel':
        # no device argument: vsfeel runs on the device of the core (device_id did nothing and is gone in 2.0)
        work = clip
        if clip.format.sample_type == vs.INTEGER and clip.format.bits_per_sample != 16:
            work = core.resize.Point(clip, format=clip.format.replace(bits_per_sample=16))
        out = core.std.GPUDownload(core.vsfeel.DFTTest(work, **kwargs))
        return out if work is clip else core.resize.Point(out, format=clip.format)
    if name in ('dfttest2', 'dfttest2cpu'):
        import dfttest2
        if 'backend' not in kwargs:
            kwargs['backend'] = dfttest2.Backend.CPU() if name == 'dfttest2cpu' \
                else _dfttest2GpuBackend(kwargs, device_id if on_device else 0)
        return dfttest2.DFTTest(clip, **kwargs)
    if name == 'neo_fft':
        return core.neo_fft.DFTTest(clip, **kwargs)
    return core.dfttest.DFTTest(clip, **kwargs)


# The BM3D implementations with the BM3DCUDA interface, in the order they are preferred when more than one is loaded.
_BM3D_IMPLEMENTATIONS = ('bm3dcuda', 'bm3dhip', 'bm3dmetal', 'bm3dvk2', 'bm3dvk', 'vsfeel', 'bm3dcpu')
_BM3D_VULKAN = ('bm3dvk', 'bm3dvk2', 'vsfeel')


def BM3D(clip: vs.VideoNode, sigma: Sequence[float], radius: int = 0, block_step: int = 8, bm_range: int = 9,
         ps_num: int = 2, ps_range: int = 4, chroma: bool = False, device_id: Optional[int] = None,
         backend: Optional[str] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''Basic BM3D estimate (aggregated when radius > 0) on the BM3D plugin that is loaded.

    The clip must be 32-bit float, chroma=True (CBM3D, block matching on luma) needs YUV444PS; the result is
    32-bit float. Looked for in this order: bm3dcuda, bm3dhip, bm3dmetal, bm3dvk2, bm3dvk, vsfeel, bm3dcpu, core.bm3d, then vszip
    (CPU, needs vszip 24 or newer). backend
    ('bm3dcuda', 'bm3dhip', 'bm3dmetal', 'bm3dvk2', 'bm3dvk', 'vsfeel', 'bm3dcpu', 'bm3d' or 'vszip') moves that implementation to the front, a GPU one
    followed by bm3dcpu (the Vulkan ports bm3dvk, bm3dvk2 and vsfeel by bm3d); bm3dvk2 takes Gray, YUV (blocks matched on luma) or RGBS (RGB is denoised in the
    opponent colour space, sigma per opponent plane), RGBS goes to bm3dvk2 only and raises vs.Error without it, and the
    default order skips the Vulkan ports when the core's Vulkan device is a CPU (llvmpipe); it matters where every plugin is autoloaded (Linux, macOS), with explicit loading only
    the chosen one is there anyway. A GPU plugin that cannot create its filter (no usable card, e.g. an AMD iGPU the bundled ROCm runtime does not support) is skipped with
    a warning, so a GPU choice should be loaded together with bm3dcpu. With the BM3DCUDA plugins, planes with
    sigma 0 are undefined unless chroma=True, with core.bm3d and radius > 0 they always are. tools['bm3d'] (when backend is not given) moves that implementation to
    the front if it is loaded, otherwise it warns; everything else keeps the default order.
    '''
    if clip.format.sample_type != vs.FLOAT or clip.format.bits_per_sample != 32:
        raise vs.Error('BM3D: the clip must be 32-bit float')

    def create(name: str) -> vs.VideoNode:
        if name == 'bm3dvk2':
            options = dict(ps_num=ps_num, ps_range=ps_range) if radius > 0 else {}
            planes = [sigma[0]] if clip.format.color_family == vs.GRAY else list(sigma)
            out = core.bm3dvk2.BM3D(clip, sigma=planes, radius=radius, block_step=block_step, bm_range=bm_range, **options)
            # GPU-resident result; the callers mix it with CPU clips (Expr, ShufflePlanes), which R81 does not download on its own.
            return core.std.GPUDownload(out)
        if name == 'bm3d':
            if radius == 0:
                return core.bm3d.Basic(clip, sigma=list(sigma), block_step=block_step, bm_range=bm_range)
            basic = core.bm3d.VBasic(clip, sigma=list(sigma), radius=radius, block_step=block_step,
                                     bm_range=bm_range, ps_num=ps_num, ps_range=ps_range)
            return core.bm3d.VAggregate(basic, radius=radius, sample=1)
        if name == 'vszip':
            if not hasattr(core.vszip, 'BM3D'):
                raise vs.Error('vszip has no BM3D, it needs vszip 24 or newer')
            # aggregates radius > 0 itself and leaves planes with sigma 0 untouched
            return core.vszip.BM3D(clip, sigma=list(sigma), radius=radius, block_step=[block_step], bm_range=[bm_range],
                                   ps_num=[ps_num], ps_range=[ps_range], chroma=int(chroma))
        kwargs = dict(sigma=list(sigma), radius=radius, block_step=block_step, bm_range=bm_range, ps_num=ps_num,
                      ps_range=ps_range, chroma=chroma)
        if name not in ('bm3dcpu', 'bm3dvk', 'vsfeel') and device_id is not None and device_id >= 0:
            kwargs['device_id'] = device_id
        # vsfeel registers BM3D, BM3Dv2 is only its alias
        out = getattr(core, name).BM3D(clip, **kwargs) if name == 'vsfeel' else getattr(core, name).BM3Dv2(clip, **kwargs)
        # bm3dvk and vsfeel take CPU clips but return GPU-resident frames (VapourSynth R80+); callers mix the result with CPU clips.
        return core.std.GPUDownload(out) if name in ('bm3dvk', 'vsfeel') else out

    order = _bm3d_order(backend, tools)
    if clip.format.color_family == vs.RGB:
        # The other implementations would filter RGB planes as if they were YUV.
        if not hasattr(core, 'bm3dvk2'):
            raise vs.Error('BM3D: RGB input needs bm3dvk2')
        order = ('bm3dvk2',)
    return _bm3d_first(order, create)[1]


def bm3d_implementation(backend: Optional[str] = None, tools: Optional[Mapping[str, str]] = None) -> Optional[str]:
    '''The loaded BM3D implementation BM3D() tries first for these arguments, None if none is loaded.'''
    with warnings.catch_warnings():
        # BM3D() itself reports a tools choice that is not loaded.
        warnings.simplefilter('ignore')
        order = _bm3d_order(backend, tools)
    return next((name for name in order if hasattr(core, name)), None)


def _bm3d_order(backend: Optional[str], tools: Optional[Mapping[str, str]]) -> Tuple[str, ...]:
    '''The BM3D implementations in the order to try them; backend, else tools['bm3d'], moves one to the front.'''
    every = order = _BM3D_IMPLEMENTATIONS + ('bm3d', 'vszip')
    if backend is None and _vulkan_on_cpu():
        order = tuple(name for name in order if name not in _BM3D_VULKAN)
    first = pick_tool(tools, 'bm3d', order, candidates=every) if backend is None and tools else None
    if first is not None:
        order = (first,) + tuple(name for name in order if name != first)
    if backend is not None:
        if backend not in order:
            raise vs.Error(f'BM3D: unknown backend "{backend}", use one of {", ".join(order)}')
        if not hasattr(core, backend):
            warnings.warn(f'BM3D: {backend} is not loaded, trying the next implementation')
        # A GPU choice falls back to bm3dcpu first, as where only the chosen port and bm3dcpu are loaded.
        first_names = (backend, 'bm3dcpu') if backend in ('bm3dcuda', 'bm3dhip', 'bm3dmetal') else (backend,)
        if backend in _BM3D_VULKAN:
            first_names = (backend, 'bm3d')
        order = first_names + tuple(name for name in order if name not in first_names)
    return order


def _vulkan_on_cpu() -> bool:
    '''True if the core's Vulkan device is a CPU implementation (llvmpipe), where a Vulkan port only emulates a GPU.'''
    try:
        uuid = core.vulkan_device_info.get('uuid')
        return any(device.get('uuid') == uuid and device.get('type') == 'cpu' for device in core.vulkan_devices)
    except (AttributeError, vs.Error):
        return False


def _bm3d_first(order: Sequence[str], create: Callable[[str], vs.VideoNode]) -> Tuple[str, vs.VideoNode]:
    '''(name, result) of create(name) for the first loaded implementation in order that can create its filter.'''
    for name in order:
        if not hasattr(core, name):
            continue
        if name == 'bm3d':
            return name, create(name)
        try:
            return name, create(name)
        except vs.Error as error:
            warnings.warn(f'BM3D: {name} cannot be used ({str(error).splitlines()[0]}), trying the next implementation')
    raise vs.Error('BM3D: no usable BM3D plugin is loaded')


# The NLMeans implementations, in the order they are preferred when more than one is loaded.
# The name of the call differs only for KNLMeansCL.
_NLMEANS_IMPLEMENTATIONS = (('vszip', 'NLMeans'), ('nlm_ispc', 'NLMeans'), ('nlm_cuda', 'NLMeans'),
                            ('vszipcu', 'NLMeans'), ('vszipcl', 'NLMeans'), ('knlmvk', 'KNLMeans'),
                            ('knlm', 'KNLMeansCL'))


def NLMeans(
    clip: vs.VideoNode,
    d: Optional[int] = None,
    a: Optional[int] = None,
    s: Optional[int] = None,
    h: Optional[float] = None,
    channels: Optional[str] = None,
    wmode: Optional[int] = None,
    wref: Optional[float] = None,
    rclip: Optional[vs.VideoNode] = None,
    device_type: Optional[str] = None,
    device_id: Optional[int] = None,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    """Calls the NLMeans implementation that is loaded, with the arguments it understands.

    d, a, s, h, channels, wmode, wref and rclip mean the same everywhere. device_type exists in
    knlm alone, device_id in everything but vszip, nlm_ispc, knlmvk and vsfeel; a negative device_id means "the plugin
    picks" and is left out. tools['nlmeans'] names the implementation to use. vszip (CPU) needs vszip 24 or
    newer, vszipvk (vszip on the Vulkan GPU) vszip 25 and VapourSynth R82. knlmvk (Vulkan, VapourSynth R80+)
    returns GPU-resident frames and is downloaded here. vszipvk and vsfeel (Vulkan, VapourSynth R80+) are only used by name.
    nlm_ispc is not used for wmode 0 (the default), where it returns wrong pixels.
    """
    functions = dict(_NLMEANS_IMPLEMENTATIONS)

    def usable(n: str) -> bool:
        if n in ('vszipvk', 'vsfeel'):
            return tool_loaded('nlmeans', n)
        return hasattr(core, n) and hasattr(getattr(core, n), functions[n]) and (n != 'nlm_ispc' or bool(wmode))

    namespace = pick_tool(tools, 'nlmeans', list(functions), usable,
                          candidates=list(functions) + ['vszipvk', 'vsfeel'])
    if namespace in ('vszipvk', 'vsfeel'):
        kwargs = {'d': d, 'a': a, 's': s, 'h': h, 'channels': channels, 'wmode': wmode, 'wref': wref, 'rclip': rclip}
        run = vszip_vk if namespace == 'vszipvk' else vsfeel_vk
        return run('NLMeans')(clip, **{key: value for key, value in kwargs.items() if value is not None})
    if namespace is not None:
        name = functions[namespace]
        kwargs = {'d': d, 'a': a, 's': s, 'h': h, 'channels': channels, 'wmode': wmode,
                  'wref': wref, 'rclip': rclip}
        kwargs = {key: value for key, value in kwargs.items() if value is not None}
        if device_id is not None and device_id >= 0 and namespace not in ('vszip', 'nlm_ispc', 'knlmvk'):
            kwargs['device_id'] = device_id
        if device_type is not None and namespace == 'knlm':
            kwargs['device_type'] = device_type
        call = getattr(getattr(core, namespace), name)
        if namespace in _NO_9_TO_15_BIT:
            return run_at_16(call, clip, **kwargs)
        out = call(clip, **kwargs)
        return core.std.GPUDownload(out) if namespace == 'knlmvk' else out
    raise vs.Error('NLMeans: none of %s is loaded and can serve this call (nlm_ispc needs wmode 1-3)'
                   % ', '.join(namespace for namespace, _ in _NLMEANS_IMPLEMENTATIONS))


# Taken from havsfunc
def KNLMeansCL(
    clip: vs.VideoNode,
    d: Optional[int] = None,
    a: Optional[int] = None,
    s: Optional[int] = None,
    h: Optional[float] = None,
    wmode: Optional[int] = None,
    wref: Optional[float] = None,
    device_type: Optional[str] = None,
    device_id: Optional[int] = None,
    tools: Optional[Mapping[str, str]] = None,
) -> vs.VideoNode:
    """Runs NLMeans over every plane, in the one or two passes the clip's sampling calls for."""
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error('KNLMeansCL: this is not a clip')

    if clip.format.color_family not in (vs.YUV, vs.GRAY):
        raise vs.Error('KNLMeansCL: this wrapper is intended to be used only for YUV and GRAY format')

    args = dict(d=d, a=a, s=s, h=h, wmode=wmode, wref=wref, device_type=device_type, device_id=device_id, tools=tools)
    # GRAY has no chroma to walk over, and every implementation only accepts channels='Y'
    # there - 'YUV' wants 4:4:4 and 'UV' wants a YUV clip.
    if clip.format.color_family == vs.GRAY:
        return NLMeans(clip, channels='Y', **args)

    # 'YUV' measures the patch distance over all three planes at once and therefore needs one
    # chroma pixel per luma pixel; subsampled clips get luma and chroma in two passes instead.
    if clip.format.subsampling_w > 0 or clip.format.subsampling_h > 0:
        return NLMeans(NLMeans(clip, channels='Y', **args), channels='UV', **args)
    return NLMeans(clip, channels='YUV', **args)


# neo-smo wrapper functions ----------------------------------------------------------------

def _given(**kwargs: Any) -> Dict[str, Any]:
    return {key: value for key, value in kwargs.items() if value is not None}


def Repair(clip: vs.VideoNode, repairclip: vs.VideoNode, mode: Union[int, Sequence[int]] = 1,
           tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''Repair using neo_smo, mode per plane.'''
    return tool_function(tools, 'repair', 'Repair')(clip, repairclip, mode=mode)


def Clense(clip: vs.VideoNode, previous: Optional[vs.VideoNode] = None, next: Optional[vs.VideoNode] = None,
           planes: Optional[Union[int, Sequence[int]]] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''Clense (temporal median of three frames) using neo_smo.'''
    return tool_function(tools, 'clense', 'Clense')(clip, **_given(previous=previous, next=next, planes=planes))


def ForwardClense(clip: vs.VideoNode, planes: Optional[Union[int, Sequence[int]]] = None,
                  tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''ForwardClense (Clense with the next two frames) using neo_smo.'''
    return tool_function(tools, 'clense', 'ForwardClense')(clip, **_given(planes=planes))


def BackwardClense(clip: vs.VideoNode, planes: Optional[Union[int, Sequence[int]]] = None,
                   tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''BackwardClense (Clense with the previous two frames) using neo_smo.'''
    return tool_function(tools, 'clense', 'BackwardClense')(clip, **_given(planes=planes))


def TemporalRepair(clip: vs.VideoNode, repairclip: vs.VideoNode, mode: Union[int, Sequence[int]] = 0,
                   planes: Optional[Union[int, Sequence[int]]] = None,
                   tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''TemporalRepair using neo_smo.'''
    return tool_function(tools, 'temporalrepair', 'TemporalRepair')(clip, repairclip, mode=mode, **_given(planes=planes))


def CCD(clip: vs.VideoNode, threshold: float = 8.0, temporal_radius: Optional[int] = None,
        points: Optional[Sequence[int]] = None, scale: Optional[float] = None, ref: Optional[vs.VideoNode] = None,
        tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    '''CCD (color denoising) using zsmooth or neo_smo. Does not support GRAY.'''
    return tool_function(tools, 'ccd', 'CCD')(clip, threshold=threshold,
                                              **_given(temporal_radius=temporal_radius, points=points, scale=scale, ref=ref))


def _deen_table(rad: int, thr: int, min_: float) -> Dict[Tuple[int, int], int]:
    '''Threshold per window offset: thr at the centre, falling linearly with distance to about thr*min at the corners.'''
    min_ = struct.unpack('f', struct.pack('f', min_))[0]  # min is a single precision float in Deen
    inv = 1.0 / math.sqrt(float(rad * rad) + float(rad * rad))
    table = {}
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            q = math.sqrt(float(dx * dx + dy * dy)) * inv
            table[(dx, dy)] = (thr - (int(((1.0 - min_) * thr) * q) & 0xFF)) & 0xFF
    return table


def _deen_plane(planes: Sequence[vs.VideoNode], tables: Sequence[Dict[Tuple[int, int], int]], shift: int,
                tools: Optional[Mapping[str, str]]) -> vs.VideoNode:
    '''Average of the window samples within their threshold of the centre (x); planes: current, previous, next frame.'''
    taps = [(letter, dx, dy, t << shift) for letter, table in zip('xyz', tables) for (dx, dy), t in table.items()]
    backend = expr_backend(tools)
    # std.Expr reads neighbours from shifted copies, at most 26 clips per Expr
    group = len(taps) if backend != 'std' else 26 - len(planes)
    gray = core.query_video_format(vs.GRAY, vs.FLOAT, 32, 0, 0).id
    sums, counts = [], []
    for start in range(0, len(taps), group):
        chunk = taps[start:start + group]
        cond = [f'{letter}[{dx},{dy}] x - abs {t} <=' for letter, dx, dy, t in chunk]
        count = ' '.join(c if i == 0 else c + ' +' for i, c in enumerate(cond))
        total = ' '.join(f'{c} {letter}[{dx},{dy}] 0 ?' + ('' if i == 0 else ' +')
                         for i, (c, (letter, dx, dy, _)) in enumerate(zip(cond, chunk)))
        sums.append(relative_expr(list(planes), total, tools, format=gray))
        counts.append(relative_expr(list(planes), count, tools, format=gray))
    letters = 'yzabcdefghijklmnopqrstuvw'  # clip 0 (x) is the plane, then the partial sums and counts
    s = ' '.join(v if i == 0 else v + ' +' for i, v in enumerate(letters[:len(sums)]))
    c = ' '.join(v if i == 0 else v + ' +' for i, v in enumerate(letters[len(sums):len(sums) + len(counts)]))
    if backend == 'std':
        expr = f'{s} {c} /'  # no floor in std.Expr: the store rounds to nearest
    else:
        numerator = f'{s} {c} 1 + 2 / floor +'  # sum + ceil(cnt/2)
        if shift == 0:
            # Deen's 8-bit division: numerator * floor(65536/cnt) >> 16, 65535 for cnt 1
            recip = f'{c} 1 = 65535 {_exact_floor_div("65536", c)} ?'
            expr = _exact_shift16(numerator, recip)
        else:
            expr = _exact_floor_div(numerator, c)
    return get_expr(tools)([planes[0]] + sums + counts, expr, format=planes[0].format.id)


def _exact_floor_div(a: str, b: str) -> str:
    '''floor(a / b) for integers below 2^24 in float Expr: the quotient corrected by one with exact products.'''
    q = f'{a} {b} / floor'
    return f'{q} 1 + {b} * {a} <= {q} 1 + {q} {b} * {a} > {q} 1 - {q} ? ?'


def _exact_shift16(a: str, r: str) -> str:
    '''floor(a * r / 65536) for a, r below 2^16 without a product above 2^24: r split into its high and low byte.'''
    high = f'{r} 256 / floor'
    low = f'{r} {high} 256 * -'
    q1 = f'{a} {high} * 256 / floor'
    rest = f'{a} {high} * {q1} 256 * -'
    return f'{q1} {rest} 256 * {a} {low} * + 65536 / floor +'


def _deen_expr(clip: vs.VideoNode, mode: str, rad: int, thrY: int, thrUV: int, tthY: int, tthUV: int, min: float,
               scd: float, tools: Optional[Mapping[str, str]]) -> vs.VideoNode:
    '''Deen's a2d/a3d with Expr: tools['expr'] akarin or cranexpr round exactly at 8 bit, std.Expr rounds.

    Edges use the nearest pixel (like borderfix=True), planes with threshold 0 stay untouched.
    '''
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error('Deen: this is not a clip')
    fmt = clip.format
    if fmt.sample_type != vs.INTEGER or fmt.bits_per_sample > 16 or fmt.color_family not in (vs.YUV, vs.GRAY):
        raise vs.Error('Deen: only 8-16 bit integer YUV or GRAY is supported')
    if mode not in ('a2d', 'a3d'):
        raise vs.Error('Deen: mode must be "a2d" or "a3d"')
    if not 1 <= rad <= (7 if mode == 'a2d' else 4):
        raise vs.Error(f'Deen: rad must be 1-{7 if mode == "a2d" else 4} for {mode}')
    shift = fmt.bits_per_sample - 8
    thr = [max(0, builtins.min(255, int(t))) for t in (thrY, thrUV, thrUV)]
    tth = [max(0, builtins.min(255, int(t))) for t in (tthY, tthUV, tthUV)]

    def filtered(three_d: bool) -> vs.VideoNode:
        planes = []
        for p in range(fmt.num_planes):
            plane = core.std.ShufflePlanes(clip, p, vs.GRAY)
            if thr[p] == 0 and (not three_d or tth[p] == 0):
                planes.append(plane)
                continue
            sources, tables = [plane], [_deen_table(rad, thr[p], min)]
            if three_d:
                previous = plane[0] + plane[:-1]
                following = plane[1:] + plane[-1]
                temporal = _deen_table(rad, tth[p], min)
                sources += [previous, following]
                tables += [temporal, temporal]
            planes.append(_deen_plane(sources, tables, shift, tools))
        if fmt.num_planes == 1:
            return planes[0]
        return core.std.CopyFrameProps(core.std.ShufflePlanes(planes, [0, 0, 0], fmt.color_family), clip)

    two_d = filtered(False)
    if mode == 'a2d' or clip.num_frames < 2:
        return two_d
    three_d = filtered(True)
    # mean absolute difference to the next frame, average of the planes; the last frame compares with itself
    following = clip[1:] + clip[-1]
    stats = clip
    for p in range(fmt.num_planes):
        stats = core.std.PlaneStats(stats, following, plane=p, prop=f'DeenP{p}')
    keys = [f'DeenP{p}Diff' for p in range(fmt.num_planes)]
    before = stats[0] + stats[:-1]

    def pick(n: int, f: List[vs.VideoFrame]) -> vs.VideoNode:
        if n == 0:
            return two_d
        cut_after = sum(f[0].props[k] for k in keys) * 255 / len(keys)
        cut_before = sum(f[1].props[k] for k in keys) * 255 / len(keys)
        return two_d if cut_after > scd or cut_before > scd else three_d

    return core.std.FrameEval(three_d, pick, prop_src=[stats, before])


def Deen(clip: vs.VideoNode, mode: str = 'c3d', rad: int = 1, thrY: float = 7, thrUV: float = 9, tthY: float = 4,
         tthUV: float = 6, min: float = 0.5, scd: float = 9.0, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Deen 1.0 beta 1 (Marc FD): averaging of the window samples within a threshold of the centre pixel.

    Arguments and defaults of the deen plugin (https://github.com/Selur/Deen); thresholds on the 8-bit scale, limited
    to 0-255, min to 0-1. tools['deen'] picks the implementation:
      'deen'     the deen plugin, computes like the original (every mode)
      'neo_smo'  neo_smo.Deen, a different algorithm (every mode; scd becomes its 1..254 scenechange)
      'std'      Deen with Expr (a2d and a3d only), see _deen_expr()
    Default order: deen, neo_smo, std.

    mode:        'c2d', 'c3d', 'a2d', 'a3d', 'w2d', 'w3d'
    rad:         window radius, 1-7 (2d) or 1-4 (3d)
    thrY, thrUV: spatial thresholds; tthY, tthUV: thresholds in the previous and next frame (3d)
    min:         a and w modes: threshold / weight at the window corners relative to the centre
    scd:         3d modes: mean absolute difference between neighbouring frames above which the frames at the cut run 2d
    """
    def limit(value: float) -> int:
        return max(0, builtins.min(255, int(value)))

    corner = max(0.0, builtins.min(1.0, float(min)))
    name = pick_tool(tools, 'deen', ('deen', 'neo_smo', 'std'),
                     lambda n: tool_loaded('deen', n) and (n != 'std' or mode in ('a2d', 'a3d')))
    if name is None:
        raise vs.Error(f'Deen: mode "{mode}" needs the deen or the neo_smo plugin')
    if name == 'std':
        return _deen_expr(clip, mode, rad, thrY, thrUV, tthY, tthUV, corner, scd, tools)
    if name == 'neo_smo':
        planes = clip.format.num_planes
        args = dict(mode=mode, radius=rad, threshold=[limit(thrY), limit(thrUV), limit(thrUV)][:planes], scalep=True)
        if mode.endswith('3d'):
            # neo_smo counts the scene change threshold 1..254 (0 = off)
            args.update(temporal_threshold=[limit(tthY), limit(tthUV), limit(tthUV)][:planes],
                        scenechange=max(1, builtins.min(254, round(scd * 2.54))))
        if mode[0] in 'aw':
            args['minimum'] = corner
        return core.neo_smo.Deen(clip, **args)
    return core.deen.Deen(clip, mode=mode, rad=rad, thrY=limit(thrY), thrUV=limit(thrUV), tthY=limit(tthY),
                          tthUV=limit(tthUV), min=corner, scd=scd)
