from __future__ import annotations
import vapoursynth as vs
from math import sqrt, cos, radians

from typing import Union, List, Mapping, Optional, Sequence
import misc
from helpers import GetPlane, Depth, get_expr, get_rg, pick_tool, tool_function, get_tcanny, tcanny_plugin
from gaussblur import GaussBlur

core = vs.core

# collection of Mask filters.

def _full_range(clip: vs.VideoNode) -> vs.VideoNode:
    '''The clip tagged as full range, as a mask is; the tag of its source would win over range_in in a conversion.'''
    prop_name = '_Range' if core.core_version.release_major >= 74 else '_ColorRange'
    return core.std.SetFrameProps(clip, **{prop_name: int(vs.RANGE_FULL)})

def _mask_end(clip: vs.VideoNode) -> str:
    '''Expr tail that limits a float mask to 1, as the format does for integer masks.'''
    return ' 1 min' if clip.format.sample_type == vs.FLOAT else ''

# Use retinex to greatly improve the accuracy of the edge detection in dark scenes.
# draft=True is a lot faster, albeit less accurate
# from https://blog.kageru.moe/legacy/edgemasks.html
def retinex_edgemask(src: vs.VideoNode, sigma: int = 1, draft: bool = False, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Use retinex to greatly improve edge detection in dark scenes.
    sigma is the sigma of tcanny.
    """

    luma = GetPlane(src, 0)
    EXPR = get_expr(tools)
    max_value = 1.0 if src.format.sample_type == vs.FLOAT else (1 << src.format.bits_per_sample) - 1
    if draft:
        ret = EXPR(luma, f'x {max_value} / sqrt {max_value} *')
    elif src.format.sample_type == vs.FLOAT:
        # MSRCP takes 8-16 bit integer only
        ret = core.retinex.MSRCP(Depth(_full_range(luma), 16, range=1), sigma=[50, 200, 350], upper_thr=0.005)
        ret = Depth(_full_range(ret), src.format.bits_per_sample, range=1)
    else:
        ret = core.retinex.MSRCP(luma, sigma=[50, 200, 350], upper_thr=0.005)
    k = kirsch(luma, tools=tools)
    if (TCANNY := get_tcanny(tools)) is not None:
        edges = TCANNY(ret, mode=1, sigma=sigma)
    else:
        # without TCanny: Gaussian-like box blur of about the same sigma, then a Sobel edge mask (edgemasks or std)
        radius = max(1, round(sigma * 1.5))
        blurred = tool_function(tools, 'boxblur', 'BoxBlur')(ret, hradius=radius, hpasses=3, vradius=radius, vpasses=3)
        edges = core.edgemasks.Sobel(blurred) if pick_tool(tools, 'edgemasks', ('edgemasks', 'std')) == 'edgemasks' else core.std.Sobel(blurred)
    tc = edges.std.Minimum(coordinates=[1, 0, 1, 0, 0, 1, 0, 1])
    return EXPR([k, tc], f"x y + {max_value} min")

# Like retinex_edgemask, but using CLAHE (contrast limited adaptive histogram equalization) to lift dark scenes.
# from https://github.com/dnjulek/jvsfunc/blob/master/jvsfunc/mask.py, ehist.CLAHE replaced by vszip.CLAHE
def clahe_edgemask(src: vs.VideoNode, tcanny_sigma: float = 1.0, clahe_limit: int = 2000,
                   clahe_tile: int = 5, brz: int = 8000, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Like retinex_edgemask, but using CLAHE.

    :param src: Input clip.
    :param tcanny_sigma: sigma of tcanny.
    :param clahe_limit: Threshold for contrast limiting (16-bit scale, the luma is always raised to 16 bit).
    :param clahe_tile: Tile count for the histogram equalization.
    :param brz: if brz > 0 output will be binarized (brz uses 16-bit scale).
    """
    EXPR = get_expr(tools)
    luma16 = Depth(GetPlane(src, 0), 16)
    clahe = core.vszip.CLAHE(luma16, limit=clahe_limit, tiles=clahe_tile)
    tc = tcanny_plugin(tools)(clahe, mode=1, sigma=tcanny_sigma).std.Minimum(coordinates=[1, 0, 1, 0, 0, 1, 0, 1])
    k1 = luma16.std.Convolution(matrix=[5, 5, 5, -3, 0, -3, -3, -3, -3], saturate=False)
    k2 = luma16.std.Convolution(matrix=[-3, 5, 5, -3, 0, 5, -3, -3, -3], saturate=False)
    k3 = luma16.std.Convolution(matrix=[-3, -3, 5, -3, 0, 5, -3, -3, 5], saturate=False)
    k4 = luma16.std.Convolution(matrix=[-3, -3, -3, -3, 0, 5, -3, 5, 5], saturate=False)
    expr = 'x y z a max max max b + 65535 min'
    expr_brz = f'x y z a max max max b + {brz} > 65535 0 ?'
    mask = EXPR([k1, k2, k3, k4, tc], expr_brz if brz > 0 else expr)
    return Depth(_full_range(mask), src.format.bits_per_sample, dither_type='none', range_in='full', range='full')

# Kirsch edge detection. This uses 8 directions, so it's slower but better than Sobel (4 directions).
# more information: https://ddl.kageru.moe/konOJ.pdf
# from https://blog.kageru.moe/legacy/edgemasks.html
def kirsch(src: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    w = [5]*3 + [-3]*5
    weights = [w[-i:] + w[:-i] for i in range(4)]
    c = [src.std.Convolution((w[:4]+[0]+w[4:]), saturate=False) for w in weights]
    EXPR = get_expr(tools)
    return EXPR(c, 'x y max z max a max' + _mask_end(src))


# should behave similar to std.Sobel() but faster since it has no additional high-/lowpass or gain.
# the internal filter is also a little brighter
# from https://blog.kageru.moe/legacy/edgemasks.html
def fast_sobel(src: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    sx = src.std.Convolution([-1, -2, -1, 0, 0, 0, 1, 2, 1], saturate=False)
    sy = src.std.Convolution([-1, 0, 1, -2, 0, 2, -1, 0, 1], saturate=False)
    EXPR = get_expr(tools)
    return EXPR([sx, sy], 'x y max' + _mask_end(src))


# a weird kind of edgemask that draws around the edges. probably needs more tweaking/testing
# maybe useful for edge cleaning?
# from https://blog.kageru.moe/legacy/edgemasks.html
def bloated_edgemask(src: vs.VideoNode) -> vs.VideoNode:
    mask = src.std.Convolution(matrix=[1,  2,  4,  2, 1,
                                       2, -3, -6, -3, 2,
                                       4, -6,  0, -6, 4,
                                       2, -3, -6, -3, 2,
                                       1,  2,  4,  2, 1], saturate=False)
    return core.std.Expr(mask, 'x' + _mask_end(src)) if src.format.sample_type == vs.FLOAT else mask

# https://github.com/DeadNews/dnfunc/blob/f5d22057e424fb3b8bd80d1aadd0c2ed2b7e71d5/dnfunc.py#L1212                                                                              
def kirsch2(clip_y: vs.VideoNode, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    n = core.std.Convolution(clip_y, [5, 5, 5, -3, 0, -3, -3, -3, -3], divisor=3, saturate=False)
    nw = core.std.Convolution(clip_y, [5, 5, -3, 5, 0, -3, -3, -3, -3], divisor=3, saturate=False)
    w = core.std.Convolution(clip_y, [5, -3, -3, 5, 0, -3, 5, -3, -3], divisor=3, saturate=False)
    sw = core.std.Convolution(clip_y, [-3, -3, -3, 5, 0, -3, 5, 5, -3], divisor=3, saturate=False)
    s = core.std.Convolution(clip_y, [-3, -3, -3, -3, 0, -3, 5, 5, 5], divisor=3, saturate=False)
    se = core.std.Convolution(clip_y, [-3, -3, -3, -3, 0, 5, -3, 5, 5], divisor=3, saturate=False)
    e = core.std.Convolution(clip_y, [-3, -3, 5, -3, 0, 5, -3, -3, 5], divisor=3, saturate=False)
    ne = core.std.Convolution(clip_y, [-3, 5, 5, -3, 0, 5, -3, -3, -3], divisor=3, saturate=False)
    EXPR = get_expr(tools)
    return EXPR(
        [n, nw, w, sw, s, se, e, ne],
        ["x y max z max a max b max c max d max e max" + _mask_end(clip_y)],
    )
# from https://github.com/theChaosCoder/lostfunc/blob/master/lostfunc.py -> mfToon2/MfTurd
def scale8(x: int, newmax: int) -> int:
        return x * newmax // 0xFF


def _edge_thresholds(edges: vs.VideoNode, low: int, high: int, tools: Optional[Mapping[str, str]]) -> vs.VideoNode:
    '''mt_edge's thresholds (8-bit scale) on the first plane; the others are copied.'''
    if edges.format.sample_type == vs.FLOAT:
        maxvalue, low, high = 1.0, low / 255, high / 255
    else:
        maxvalue = (1 << edges.format.bits_per_sample) - 1
        low, high = scale8(low, maxvalue), scale8(high, maxvalue)
    expr = f'x {high} >= {maxvalue} x {low} <= 0 x ? ?'
    return get_expr(tools)(edges, [expr, ''] if edges.format.num_planes > 1 else expr)


def CartoonEdges(clip: vs.VideoNode, low: int = 0, high: int = 255, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Should behave like mt_edge(mode="cartoon")"""
    edges = core.std.Convolution(clip, matrix=[0,-2,1,0,1,0,0,0,0], saturate=True)
    return _edge_thresholds(edges, low, high, tools)

def RobertsEdges(clip: vs.VideoNode, low: int = 0, high: int = 255, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """Should behave like mt_edge(mode="roberts")"""
    edges = core.std.Convolution(clip, matrix=[0,0,0,0,2,-1,0,-1,0], divisor=2, saturate=False)
    return _edge_thresholds(edges, low, high, tools)

# from https://github.com/dnjulek/jvsfunc/blob/main/jvsfunc/mask.py -> Tcanny
def dehalo_mask(src: vs.VideoNode, expand: float = 0.5, iterations: int = 2, brz: int = 255, shift: int = 8, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    if not 0 <= brz <= 255:
        raise ValueError("dehalo_mask: brz must be between 0 and 255.")

    src8 = Depth(src, 8)
    luma = GetPlane(src8, 0)

    EXPR = get_expr(tools)
    edge = EXPR([luma, luma.std.Maximum().std.Maximum()], [f"y x - {shift} - 128 *"])

    if (TCANNY := get_tcanny(tools)) is not None:
        mask1 = EXPR(TCANNY(edge, sigma=sqrt(expand * 2), mode=-1), ["x 16 *"])
    else:
        mask1 = EXPR(GaussBlur(edge, sqrt(expand * 2), tools=tools), ["x 16 *"])

    mask2 = edge
    for _ in range(iterations):
        mask2 = core.std.Maximum(mask2)
    for _ in range(iterations):
        mask2 = core.std.Minimum(mask2)

    mask2 = mask2.std.Invert().std.Binarize(80)

    mask3 = mask2.std.Inflate().std.Inflate().std.Binarize(brz)
    mask4 = mask3 if brz < 255 else mask2
    mask4 = mask4.std.Convolution(matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1])

    return Depth(_full_range(EXPR([mask1, mask4], ["x y min"])), src.format.bits_per_sample, range_in=1, range=1)


def hue_mask(clip: vs.VideoNode, min_hue: Union[float, int], max_hue: Union[float, int], tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Creates a mask based on a given hue range, supporting all RGB-based color spaces.
    
    Parameters:
        clip (vs.VideoNode): Input clip in any RGB-based format.
        min_hue (float | int): Minimum hue value (normalized, 0.0 to 1.0).
        max_hue (float | int): Maximum hue value (normalized, 0.0 to 1.0).
        
    Returns:
        vs.VideoNode: Mask clip with white (255) for pixels within the hue range, black (0) otherwise.
    """
    if clip.format.color_family != vs.RGB:
        raise ValueError("Input clip must be in an RGB-based format.")
    
    if clip.format.id != vs.RGBS:
        clip = core.resize.Bicubic(clip, format=vs.RGBS)

    EXPR = get_expr(tools)
    rgb = [core.std.ShufflePlanes(clip, i, vs.GRAY) for i in range(3)]
    largest = EXPR(rgb, "x y max z max")
    chroma = EXPR(rgb, "x y max z max x y min z min -")
    # hue of HSL/HSV (red 0, green 1/3, blue 2/3); grey has none and stays out of the mask
    hue = EXPR(rgb + [largest, chroma], "b 0 <= -1 a x = y z - b / y z < 6 0 ? + a y = z x - b / 2 + x y - b / 4 + ? ? 6 / ?")
    return _full_range(EXPR(hue, f"x 0 >= x {min_hue} >= and x {max_hue} <= and 255 0 ?", format=vs.GRAY8))


def FinegrainMask(clip: vs.VideoNode, mode: str="RemoveGrain", tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Create a fine detail mask: the absolute difference between the luma and a smoothed version of it.

    Parameters:
    clip      : Input clip (must be YUV or GRAY, int or float).
    mode      : Smoother to use: "RemoveGrain", "Bilinear" or "mClean".

    Returns:
    A gray mask, bright on fine detail and grain; flat areas are 0.
    """

    isFLOAT = clip.format.sample_type == vs.FLOAT
    EXPR = get_expr(tools)

    # Extract luma if needed
    luma = core.std.ShufflePlanes(clip, planes=0, colorfamily=vs.GRAY)

    if mode == "RemoveGrain":
      rgMode = 22
      # Smooth with RemoveGrain
      smoothed = get_rg(is_float=isFLOAT, tools=tools)(clip=luma, mode=rgMode)
    elif mode == "Bilinear":
      scale = 0.1
      smoothed = bilinear_denoise(clip=luma, scale=scale, rg=True, tools=tools)
    elif mode == "mClean":
      import denoise

      def processWithMClean(clip: vs.VideoNode) -> tuple[vs.VideoNode, int]:
          original_format = clip.format
          is_rgb = original_format.color_family == vs.RGB

          # Work out bit depth and sample type
          bits = original_format.bits_per_sample
          sample_type = original_format.sample_type

          # GRAY-Format-Tabelle
          gray_format_map = {
              (vs.INTEGER, 8): vs.GRAY8,
              (vs.INTEGER, 10): vs.GRAY10,
              (vs.INTEGER, 12): vs.GRAY12,
              (vs.INTEGER, 14): vs.GRAY14,
              (vs.INTEGER, 16): vs.GRAY16,
              (vs.FLOAT, 16): vs.GRAYH,
              (vs.FLOAT, 32): vs.GRAYS,
          }

          # YUV444-Format-Tabelle
          yuv444_format_map = {
              (vs.INTEGER, 8): vs.YUV444P8,
              (vs.INTEGER, 10): vs.YUV444P10,
              (vs.INTEGER, 12): vs.YUV444P12,
              (vs.INTEGER, 14): vs.YUV444P14,
              (vs.INTEGER, 16): vs.YUV444P16,
              (vs.FLOAT, 16): vs.YUV444PH,
              (vs.FLOAT, 32): vs.YUV444PS,
          }

          # Determine the target GRAY and YUV format
          target_gray_format = gray_format_map.get((sample_type, bits))
          target_yuv444_format = yuv444_format_map.get((sample_type, bits))
          if target_gray_format is None or target_yuv444_format is None:
              raise ValueError(f"Unsupported format: sample_type={sample_type}, bits={bits}")

          # Pick the matrix for RGB -> YUV
          matrix = 1 if clip.width < 1280 else 2

          if is_rgb:
              clip = core.resize.Bicubic(clip, format=target_yuv444_format, matrix_s=matrix)
          else:
              # Only convert when the format is not already YUV444 with the right bit depth
              if not (clip.format.color_family == vs.YUV and clip.format.subsampling_w == 0 and clip.format.subsampling_h == 0 and
                      clip.format.bits_per_sample == bits and clip.format.sample_type == sample_type):
                  clip = core.resize.Bicubic(clip, format=target_yuv444_format)

          # mClean anwenden
          thresh = 400
          strength = 20
          clip = denoise.mClean(clip=clip, thSAD=thresh, rn=0, strength=strength, tools=tools)

          if is_rgb:
              clip = core.resize.Bicubic(clip, format=original_format.id, matrix_in=matrix)

          return clip, target_gray_format

      smoothed, target_gray_format = processWithMClean(clip)
      smoothed = core.std.ShufflePlanes(smoothed, planes=0, colorfamily=vs.GRAY)
      smoothed = core.resize.Bicubic(smoothed, format=target_gray_format)

      luma = core.resize.Bicubic(luma, format=target_gray_format)

    else:
      raise ValueError(f"FinedetailMask: mode, unknown mode '{mode}'.")

    return EXPR([luma, smoothed], expr="x y - abs")
   
# experimental
def make_color_mask(clip: vs.VideoNode,
                    target_color: tuple,
                    tolerance: int = 30,
                    tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Generate a binary mask where pixels close to a given RGB color are white (255), others black.
    Works consistently across float and integer RGB formats.
    """
    if clip.format.id != vs.RGBS:
        clip = core.resize.Bicubic(clip, format=vs.RGBS)  # Always use float RGB internally

    # Extract float RGB channels (0–1.0)
    r, g, b = [core.std.ShufflePlanes(clip, i, vs.GRAY) for i in range(3)]

    # Convert 8-bit target color to float [0–1]
    target_f = [c / 255 for c in target_color]
    tol = tolerance

    # Compute squared color distance in float (but scaled as if in 8-bit space)
    EXPR = get_expr(tools)
    dr = EXPR([r], f"x {target_f[0]} - 255 * dup *")  # scale diff to 8-bit range
    dg = EXPR([g], f"x {target_f[1]} - 255 * dup *")
    db = EXPR([b], f"x {target_f[2]} - 255 * dup *")

    dist_sq = EXPR([dr, dg, db], "x y + z +")

    # Threshold in 8-bit distance²
    thresh_sq = tol ** 2
    mask = EXPR([dist_sq], f"x {thresh_sq} < 255 0 ?")

    # Output GRAY8
    return core.resize.Bicubic(mask, format=vs.GRAY8)


_COLOR_RANGE_KR_KB = {'709': (0.2126, 0.0722), '470bg': (0.299, 0.114), '170m': (0.299, 0.114), '2020ncl': (0.2627, 0.0593)}


def _parse_rgb_color(color: Union[str, Sequence[int]]) -> List[float]:
    if isinstance(color, str):
        value = color.strip().lstrip('#')
        if len(value) != 6:
            raise ValueError(f"color_range_mask: '{color}' is no '#RRGGBB' color.")
        rgb = [int(value[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        rgb = list(color)
        if len(rgb) != 3 or any(c < 0 or c > 255 for c in rgb):
            raise ValueError(f"color_range_mask: {color} is no (r, g, b) color with values 0-255.")
    return [c / 255.0 for c in rgb]


# Mask of all pixels near any of the given RGB colors ('#RRGGBB' or (r, g, b), 0-255).
# mode 'distance': Y'CbCr distance (0-255 scale) up to tolerance; mode 'hue': hue within hue_range degrees and saturation (0-255 scale) of at least min_saturation.
def color_range_mask(clip: vs.VideoNode, colors: Union[str, Sequence[int], Sequence[Union[str, Sequence[int]]]], tolerance: float = 30.0,
                     softness: float = 10.0, luma_weight: float = 0.5, expand: int = 0, blur: int = 0, matrix: Optional[str] = None,
                     mode: str = 'distance', hue_range: float = 30.0, min_saturation: float = 30.0,
                     tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    if isinstance(colors, str) or (len(colors) == 3 and all(isinstance(c, (int, float)) for c in colors)):
        colors = [colors]
    if not colors:
        raise ValueError("color_range_mask: colors must name at least one color.")
    if tolerance < 0 or softness < 0 or luma_weight < 0 or hue_range < 0 or min_saturation < 0:
        raise ValueError("color_range_mask: tolerance, softness, luma_weight, hue_range and min_saturation must not be negative.")
    if mode not in ('distance', 'hue'):
        raise ValueError(f"color_range_mask: unknown mode '{mode}', use 'distance' or 'hue'.")
    targets = [_parse_rgb_color(c) for c in colors]

    if clip.format.color_family == vs.RGB:
        rgb = core.resize.Bicubic(clip, format=vs.RGBS)
    elif clip.format.color_family == vs.YUV:
        rgb = core.resize.Bicubic(clip, format=vs.RGBS, matrix_in_s=matrix) if matrix else core.resize.Bicubic(clip, format=vs.RGBS)
    else:
        raise ValueError("color_range_mask: clip must be RGB or YUV.")

    kr, kb = _COLOR_RANGE_KR_KB.get(matrix or '709', _COLOR_RANGE_KR_KB['709'])
    kg = 1.0 - kr - kb
    # rows map R'G'B' (0-1) to Y', Cb, Cr, all scaled to 0-255
    rows = [[kr, kg, kb],
            [-kr / (2 * (1 - kb)), -kg / (2 * (1 - kb)), 0.5],
            [0.5, -kg / (2 * (1 - kr)), -kb / (2 * (1 - kr))]]
    rows = [[c * 255.0 for c in row] for row in rows]
    weights = [luma_weight * luma_weight, 1.0, 1.0]

    terms = []
    for target in targets if mode == 'hue' else []:
        cb = f"x {rows[1][0]:.8f} * y {rows[1][1]:.8f} * + z {rows[1][2]:.8f} * +"
        cr = f"x {rows[2][0]:.8f} * y {rows[2][1]:.8f} * + z {rows[2][2]:.8f} * +"
        tcb = sum(c * t for c, t in zip(rows[1], target))
        tcr = sum(c * t for c, t in zip(rows[2], target))
        tsat = sqrt(tcb * tcb + tcr * tcr)
        if tsat < 1.0:
            raise ValueError(f"color_range_mask: color {target} is grey and has no hue; use mode 'distance' for it.")
        sat = f"{cb} dup * {cr} dup * + sqrt"
        cosine = f"{cb} {tcb / tsat:.8f} * {cr} {tcr / tsat:.8f} * + {sat} 0.000001 max /"
        inner = cos(radians(min(hue_range, 180.0)))
        if softness > 0:
            outer = cos(radians(min(hue_range + softness, 180.0)))
            hue_weight = f"{cosine} {outer:.8f} - {max(inner - outer, 1e-6):.8f} / 0 max 1 min"
            sat_weight = f"{sat} {min_saturation - softness:.6f} - {softness:.6f} / 0 max 1 min"
        else:
            hue_weight = f"{cosine} {inner:.8f} >= 1 0 ?"
            sat_weight = f"{sat} {min_saturation:.6f} >= 1 0 ?"
        terms.append(f"{hue_weight} {sat_weight} min")
    for target in targets if mode == 'distance' else []:
        parts = []
        for row, weight in zip(rows, weights):
            offset = sum(c * t for c, t in zip(row, target))
            parts.append(f"x {row[0]:.8f} * y {row[1]:.8f} * + z {row[2]:.8f} * + {offset:.8f} - dup * {weight:.8f} *")
        dist = f"{parts[0]} {parts[1]} + {parts[2]} + sqrt"
        if softness > 0:
            terms.append(f"{tolerance + softness:.6f} {dist} - {softness:.6f} / 0 max 1 min")
        else:
            terms.append(f"{dist} {tolerance:.6f} <= 1 0 ?")
    expr = terms[0] + ''.join(f" {t} max" for t in terms[1:])

    bits = clip.format.bits_per_sample
    is_float = clip.format.sample_type == vs.FLOAT
    if not is_float:
        expr += f" {(1 << bits) - 1} *"
    out_format = core.query_video_format(vs.GRAY, vs.FLOAT if is_float else vs.INTEGER, bits, 0, 0)

    planes = [core.std.ShufflePlanes(rgb, i, vs.GRAY) for i in range(3)]
    EXPR = get_expr(tools)
    mask = EXPR(planes, expr=expr, format=out_format.id)
    for _ in range(max(0, expand)):
        mask = core.std.Maximum(mask)
    if blur > 0:
        mask = core.std.BoxBlur(mask, hradius=blur, vradius=blur)
    prop_name = '_Range' if core.core_version.release_major >= 74 else '_ColorRange'
    return core.std.SetFrameProps(mask, **{prop_name: int(vs.RANGE_FULL)})


def MotionMask(clip: vs.VideoNode, planes: Optional[Union[int, Sequence[int]]] = None, th1: Optional[Union[int, Sequence[int]]] = None, th2: Optional[Union[int, Sequence[int]]] = None, tht: int = 10, sc_value: int = 0, scd_thscd1: float = 400.0, scd_thscd2: float = 130.0, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:

    if pick_tool(tools, 'motionmask', ('motionmask', 'std')) == 'motionmask':
      return core.core.motionmask.MotionMask(clip=clip, planes=planes, th1=th1, th2=th2, tht=tht, sc_value=sc_value)
  
    fmt = clip.format
    if fmt.color_family == vs.RGB:
        raise vs.Error("MotionMask: RGB not supported")
    if fmt.sample_type != vs.INTEGER or fmt.bits_per_sample not in range(8, 17):
        raise vs.Error("MotionMask: clip must be 8..16 bit integer")

    num_planes = fmt.num_planes
    max_val = (1 << fmt.bits_per_sample) - 1

    if planes is None:
        planes = list(range(num_planes))
    elif isinstance(planes, int):
        planes = [planes]
    else:
        planes = list(planes)

    def _expand(th: Optional[Union[int, Sequence[int]]], default: int) -> List[int]:
        if th is None:
            th = [default] * num_planes
        elif isinstance(th, int):
            th = [th] * num_planes
        else:
            th = list(th)
        while len(th) < num_planes:
            th.append(th[-1])
        return th

    th1 = _expand(th1, 10)
    th2 = _expand(th2, 10)
    for name, values in (('th1', th1), ('th2', th2)):
        if any(t < 0 or t > 255 for t in values):
            raise vs.Error(f"MotionMask: {name} must be between 0 and 255 (inclusive).")
    # thresholds are 8-bit values, scaled to the clip's bit depth like the plugin
    th1 = [t * max_val // 255 for t in th1]
    th2 = [t * max_val // 255 for t in th2]

    prev = clip[0] + clip[:-1]

    EXPR = get_expr(tools)

    out_planes = []
    for p in range(num_planes):
        cur_p = core.std.ShufflePlanes(clip, p, vs.GRAY)
        if p not in planes:
            out_planes.append(cur_p)
            continue
        prev_p = core.std.ShufflePlanes(prev, p, vs.GRAY)
        # d <= th1 ? 0 : (d > th2 ? max_val : d)
        expr = (
            f"x y - abs {th1[p]} <= "
            f"0 "
            f"x y - abs {th2[p]} > {max_val} x y - abs ? "
            f"?"
        )
        out_planes.append(EXPR([cur_p, prev_p], expr))

    diff_clip = (
        out_planes[0] if num_planes == 1
        else core.std.ShufflePlanes(out_planes, [0] * num_planes, fmt.color_family)
    )
    diff_clip = core.std.CopyFrameProps(diff_clip, clip)

    sc_clip = misc.SCDetect(clip, threshold=tht / 255, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)
    sc_scaled = sc_value * max_val // 255
    blank = core.std.BlankClip(clip, color=[sc_scaled] * num_planes)
    if num_planes > 1 and len(set(planes)) < num_planes:
        # unprocessed planes are copied on a scene change, too
        blank = core.std.ShufflePlanes([blank if p in planes else clip for p in range(num_planes)], [0, 1, 2], fmt.color_family)

    def _select(n: int, f: vs.VideoFrame) -> vs.VideoNode:
        return blank if f.props.get("_SceneChangePrev", 0) == 1 else diff_clip

    return core.std.FrameEval(diff_clip, _select, prop_src=sc_clip)
   
def bilinear_denoise(clip: vs.VideoNode, scale: float = 0.5, rg: bool=False, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Perform simple bilinear denoising by downscaling and upscaling.
    
    Parameters:
        clip   (vs.VideoNode): Input clip.
        scale         (float): Downscale factor (0 < scale < 1).
        rg             (bool): Run RemoveGrain mode 17 on the result.
        
    Returns:
        vs.VideoNode: Denoised clip.
    """
    if not (0 < scale < 1):
        raise ValueError("Scale must be between 0 and 1 (non-inclusive)")

    fmt = clip.format
    if fmt is None:
        raise ValueError("Clip must have a defined format")

    is_rgb = fmt.color_family == vs.RGB

    # Determine modulo requirements
    mod_w = 1 if is_rgb else 2 ** fmt.subsampling_w
    mod_h = 1 if is_rgb else 2 ** fmt.subsampling_h

    # Original resolution
    w, h = clip.width, clip.height

    def safe_mod(value: int, mod: int) -> int:
        return max(mod, (value // mod) * mod)

    # Downscaled resolution with safety
    low_w = safe_mod(int(w * scale), mod_w)
    low_h = safe_mod(int(h * scale), mod_h)
    low_w = max(mod_w, low_w)
    low_h = max(mod_h, low_h)

    # Downscale and upscale
    down = core.resize.Bilinear(clip, low_w, low_h)
    up = core.resize.Bilinear(down, w, h)
    
    if rg:
      up = get_rg(is_float=fmt.sample_type == vs.FLOAT, tools=tools)(clip=up, mode=17)

    return up

