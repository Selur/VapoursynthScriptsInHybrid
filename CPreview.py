from __future__ import annotations
# ===============================================================================
# ===============================================================================
#            CPreview 2026-10-31
# ===============================================================================
# ===============================================================================

from typing import Mapping, Optional, Tuple, Union
import math as m
from functools import partial
import fractions as fr
import vapoursynth as vs
from helpers import pick_tool
core = vs.core

# ===============================================================================

def CPreview(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, Frame: bool = False, Time: bool = False, Type: int = 1, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:

    CPE = "\nCPreview:\n"
    if not isinstance(Source, vs.VideoNode): raise vs.Error(f'{CPE}Source must be a video')
    if (Source.format is None): raise vs.Error(f'{CPE}Only video with a constant format is supported')

    Source_Width = Source.width
    Source_Height = Source.height
    Source_Bits = Source.format.bits_per_sample
    Source_ID = Source.format.id
    IsSubPlugin = pick_tool(tools, 'text', ('sub', 'std')) == 'sub'
    CropLine = P_Line(Source_Width, Source_Height) if (1 <= Type <= 3) else Q_Line(Source_Width, Source_Height)
    IsHalfFloat = Source.format.name.endswith("H")
    IsFullFloat = Source.format.name.endswith("S")
    Scale = 1 if (Source_Bits == 8) else 2 ** (Source_Bits - 8) if not (IsFullFloat or IsHalfFloat) else 1 / 256
    IsRGBSource = (Source.format.color_family == vs.RGB)
    IsGraySource = (Source.format.color_family == vs.GRAY)
    IsChromaSS = \
      not ((Source.format.subsampling_w == 0 == Source.format.subsampling_h) or IsRGBSource or IsGraySource)

    if (Source_Width == 0) or (Source_Height == 0):
        raise vs.Error(f'{CPE}Only video with a constant width and height is supported')
    if not ((isinstance(CL, bool) is False) and isinstance(CL, int) and (CL >= 0)):
        raise vs.Error(f'{CPE}Left cropping must be zero or a positive integer')
    if not ((isinstance(CR, bool) is False) and isinstance(CR, int) and (CR >= 0)):
        raise vs.Error(f'{CPE}Right cropping must be zero or a positive integer')
    if not ((isinstance(CT, bool) is False) and isinstance(CT, int) and (CT >= 0)):
        raise vs.Error(f'{CPE}Top cropping must be zero or a positive integer')
    if not ((isinstance(CB, bool) is False) and isinstance(CB, int) and (CB >= 0)):
        raise vs.Error(f'{CPE}Bottom cropping must be zero or a positive integer')
    if not ((isinstance(CropLine, bool) is False) and isinstance(CropLine, int) and (CropLine >= 1)):
        raise vs.Error(f'{CPE}The LineThickness functions must return an integer greater than or equal to 1')

    PropNum = Source.get_frame(0).props.get('_SARNum', 0)
    PropDen = Source.get_frame(0).props.get('_SARDen', 0)
    prop_name = '_Range' if core.core_version.release_major >= 74 else '_ColorRange'
    PropRange = Source.get_frame(0).props.get(prop_name, -1)
    PropRange = PropRange if (-1 <= PropRange <= 1) else -1
    PropChroma = None if not IsChromaSS else Source.get_frame(0).props.get("_ChromaLocation", None)

    PropSAR = float(PropNum) / float(PropDen) if (PropNum > 0 < PropDen) else 0.0

    ChromaLoc = None if (PropChroma == -1) else "left" if (PropChroma == 0) else \
      "center" if (PropChroma == 1) else "top_left" if (PropChroma == 2) else \
      "top" if (PropChroma == 3) else "bottom_left" if (PropChroma == 4) else \
      "bottom" if (PropChroma == 5) else "dv" if (PropChroma == 6) else None

    Cropped_Width = Source_Width - CL - CR
    Cropped_Height = Source_Height - CT - CB

    Source_StorageAR = Source_Width / Source_Height
    Source_DAR = Source_Width * PropSAR / Source_Height if (PropSAR > 0) and (PropSAR != 1) else Source_StorageAR
    Cropped_StorageAR = Cropped_Width / Cropped_Height
    Cropped_DAR = Cropped_Width * PropSAR / Cropped_Height if (PropSAR > 0) else Cropped_StorageAR

    CLineL = min(CL, CropLine)
    CLineR = min(CR, CropLine)
    CLineT = min(CT, CropLine)
    CLineB = min(CB, CropLine)

    CropTest = core.std.Crop(Source, CL, CR, CT, CB)

    Source444 = Source if not (IsChromaSS or IsHalfFloat) else \
      core.resize.Bicubic(Source, format=vs.RGBS) if IsRGBSource and IsHalfFloat else \
      core.resize.Bicubic(Source, format=vs.GRAYS) if IsGraySource and IsHalfFloat else \
      core.resize.Bicubic(Source, format=vs.YUV444PS) if IsHalfFloat or IsFullFloat else \
      eval("core.resize.Bicubic(Source, format=vs.YUV444P" + str(Source_Bits) + ")")

    Cropped444 = core.std.Crop(Source444, CL, CR, CT, CB)

# -------------------------------------------------------------------------------

    LB = '' if not IsSubPlugin else \
      ('\n' if Frame or Time else '') + (' \n' * 2 if Frame and Time else ' \n' if Frame or Time else '')

    SubText = '' if not (1 <= Type <= 3) else \
      f'{LB}Frame Properties SAR   ' + \
      (f'{CP_FS(PropSAR, 5, True)}  ({PropNum}:{PropDen})' if (PropSAR > 0) else 'None') + \
      f'\n\nSource Resolution   {Source_Width} x {Source_Height}{CP_PicMod(Source_Width, Source_Height)}' + \
      (f'\nStorage Aspect Ratio   {CP_FS(Source_StorageAR, 5, True)}{CP_FTF(Source_StorageAR)}' \
      if (PropSAR > 0) and (PropSAR != 1) else '') + \
      f'\nDisplay Aspect Ratio   {CP_FS(Source_DAR, 5, True)}{CP_FTF(Source_DAR)}' + \
      f'\n\nCrop ({CL},  {CR},  {CT},  {CB})' + \
      f'\n\nCropped Resolution   {Cropped_Width} x {Cropped_Height}{CP_PicMod(Cropped_Width, Cropped_Height)}' + \
      (f'\nStorage Aspect Ratio   {CP_FS(Cropped_StorageAR, 5, True)}{CP_FTF(Cropped_StorageAR)}' \
      if (PropSAR > 0) and (PropSAR != 1) else '') + \
      f'\nDisplay Aspect Ratio   {CP_FS(Cropped_DAR, 5, True)}{CP_FTF(Cropped_DAR)}' + \
      '\n\nChroma Location   ' + (f'{ChromaLoc}  ({PropChroma})' if ChromaLoc is not None else 'None')

    if IsSubPlugin:

        Size = 0 if not (1 <= Type <= 3) else min(Source_Width * 0.0215, Source_Height * \
          (0.0345 if (Source_Height < 300) else 0.036 if (Source_Height < 400) else \
          0.0335 if (Source_Height < 500) else 0.0342 if (Source_Height < 600) else \
          0.0335 if (Source_Height < 1100) else 0.033 if (Source_Height < 1600) else \
          0.032 if (Source_Height < 1800) else 0.031 if (Source_Height < 2180) else 0.03))

        LSP = 1 if (Source_Height < 400) else 2 if (Source_Height < 600) else 3

        Style = "" if not (1 <= Type <= 3) else "Arial," + str(Size) + ",&H00E0FFFF" + \
          ",&H00E0FFFF" + ",&H00000000,&H00000000,1,0,0,0,100,100,0,0,0,1,0,5,0,0,1"

# -------------------------------------------------------------------------------

    Black = RGBColor(Source444)
    BlnkClip = core.std.BlankClip(Cropped444, color=Black)

    if (Type == 1) or (Type == 4):

        OlayClip = BlnkClip.std.AddBorders(CLineL, CLineR, CLineT, CLineB, color=RGBColor(Source444,'FFFF00'))
        OlayClip = OlayClip.std.AddBorders(CL-CLineL, CR-CLineR, CT-CLineT, CB-CLineB, color=Black)
        MaskClip = BlnkClip.std.AddBorders(CLineL, CLineR, CLineT, CLineB, color=RGBColor(Source444,'E4E4E4'))
        MaskClip = MaskClip.std.AddBorders(CL-CLineL, CR-CLineR, CT-CLineT, CB-CLineB, color=Black)

    elif (Type == 2) or (Type == 5):

        OlayClip = BlnkClip.std.AddBorders(CL, CR, CT, CB, color=RGBColor(Source444,'FFFF00'))
        MaskClip = BlnkClip.std.AddBorders(CL, CR, CT, CB, color=RGBColor(Source444,'4B4B4B'))

    else:

        OlayClip = Cropped444.std.AddBorders(CL, CR, CT, CB, color=Black)
        MaskClip = core.std.BlankClip(Cropped444, color=RGBColor(Source444,'FFFFFF'))
        MaskClip = MaskClip.std.AddBorders(CL, CR, CT, CB, color=Black)

    Planes = [0, 1, 2] if IsRGBSource else 0
    FirstPlane = not IsRGBSource

    MaskClip = MaskClip \
      if (PropRange == vs.RANGE_FULL) or ((PropRange == -1) and (IsRGBSource or IsFullFloat or IsHalfFloat)) else \
      MaskClip.std.Levels(min_in=16*Scale, max_in=235*Scale, min_out=0, max_out=255*Scale, planes=Planes)

    CPreviewVideo = core.std.MaskedMerge(Source444, OlayClip, mask=MaskClip, first_plane=FirstPlane) \
      if (1 <= Type <= 2) or (4 <= Type <= 5) else \
      core.std.MaskedMerge(core.std.Invert(Source444), OlayClip, mask=MaskClip, first_plane=FirstPlane)

# -------------------------------------------------------------------------------

    CPreviewVideo = (CPreviewVideo if not (1 <= Type <= 3) else \
      core.sub.Subtitle(CPreviewVideo, SubText, style=Style, linespacing=LSP)) if IsSubPlugin else \
      CPreviewVideo if (Frame or Time) or not (1 <= Type <= 3) else \
      core.text.Text(CPreviewVideo, SubText, alignment=5)

    CPreviewVideo = CPreviewVideo if not (Frame or Time) else \
      CP_Position(CPreviewVideo, Frame, Time, Type, PropSAR, SubText, tools=tools)

    HalfFloatID = Source_ID if (IsRGBSource or IsGraySource) else vs.YUV444PH

    return (CPreviewVideo if not IsHalfFloat else core.resize.Bicubic(CPreviewVideo, format=HalfFloatID)) \
      if (Type == 1) or (Type == 4) or not IsChromaSS else \
      core.resize.Bicubic(CPreviewVideo, format=Source_ID, chromaloc=PropChroma)

# ===============================================================================
# ===============================================================================
#            Wrapper Functions
# ===============================================================================
# ===============================================================================

# -------------------------------------------------------------------------------
#            pCrop / pCropf / pCropt / pCropp
# -------------------------------------------------------------------------------

def pCrop(Source: vs.VideoNode,  CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, False, 1, tools=tools)
def pCropf(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  False, 1, tools=tools)
def pCropt(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, True,  1, tools=tools)
def pCropp(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  True,  1, tools=tools)

# -------------------------------------------------------------------------------
#            ppCrop / ppCropf / ppCropt / ppCropp
# -------------------------------------------------------------------------------

def ppCrop(Source: vs.VideoNode,  CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, False, 2, tools=tools)
def ppCropf(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  False, 2, tools=tools)
def ppCropt(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, True,  2, tools=tools)
def ppCropp(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  True,  2, tools=tools)

# -------------------------------------------------------------------------------
#            pppCrop / pppCropf / pppCropt / pppCropp
# -------------------------------------------------------------------------------

def pppCrop(Source: vs.VideoNode,  CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, False, 3, tools=tools)
def pppCropf(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  False, 3, tools=tools)
def pppCropt(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, True,  3, tools=tools)
def pppCropp(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  True,  3, tools=tools)

# -------------------------------------------------------------------------------
#            qCrop / qCropf / qCropt / qCropp
# -------------------------------------------------------------------------------

def qCrop(Source: vs.VideoNode,  CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, False, 4, tools=tools)
def qCropf(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  False, 4, tools=tools)
def qCropt(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, True,  4, tools=tools)
def qCropp(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  True,  4, tools=tools)

# -------------------------------------------------------------------------------
#            qqCrop / qqCropf / qqCropt / qqCropp
# -------------------------------------------------------------------------------

def qqCrop(Source: vs.VideoNode,  CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, False, 5, tools=tools)
def qqCropf(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  False, 5, tools=tools)
def qqCropt(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, True,  5, tools=tools)
def qqCropp(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  True,  5, tools=tools)

# -------------------------------------------------------------------------------
#            qqqCrop / qqqCropf / qqqCropt / qqqCropp
# -------------------------------------------------------------------------------

def qqqCrop(Source: vs.VideoNode,  CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, False, 6, tools=tools)
def qqqCropf(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  False, 6, tools=tools)
def qqqCropt(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, False, True,  6, tools=tools)
def qqqCropp(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CPreview(Source, CL, CR, CT, CB, True,  True,  6, tools=tools)

# -------------------------------------------------------------------------------
#            Cropf / Cropt / Cropp
# -------------------------------------------------------------------------------

def Cropf(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CP_Position(core.std.Crop(Source, CL, CR, CT, CB), True, False, tools=tools)
def Cropt(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CP_Position(core.std.Crop(Source, CL, CR, CT, CB), False, True, tools=tools)
def Cropp(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode: return CP_Position(core.std.Crop(Source, CL, CR, CT, CB), True,  True, tools=tools)

# ===============================================================================
# ===============================================================================
#            VapourSynth's Crop
# ===============================================================================
# ===============================================================================

def Crop(Source: vs.VideoNode, CL: int, CR: int, CT: int, CB: int) -> vs.VideoNode: return core.std.Crop(Source, CL, CR, CT, CB)

# ===============================================================================
# ===============================================================================
#            RGBColor
# ===============================================================================
# ===============================================================================

def RGBColor(clip: vs.VideoNode, color: Optional[str] = None, matrix: Optional[Union[int, str]] = None, range: Optional[str] = None) -> Union[float, Tuple[float, float, float]]:

    CPE = "\nCPreview (RGBColor):\n"
    if not isinstance(clip, vs.VideoNode): raise vs.Error(f'{CPE}clip must be a video')

    PropMatrix = clip.get_frame(0).props.get("_Matrix", -1)
    prop_name = '_Range' if core.core_version.release_major >= 74 else '_ColorRange'
    PropRange = clip.get_frame(0).props.get(prop_name, -1)

# -------------------------------------------------------------------------------

    if not ((-1 <= PropMatrix <= 2) or (4 <= PropMatrix <= 10)):
        raise vs.Error(f'{CPE}Video has an unsupported value ({PropMatrix}) for "_Matrix" in frame properties')
    if not (-1 <= PropRange <= 1):
        raise vs.Error(f'{CPE}Video has an unsupported value ' + \
          f'({PropRange}) for "{prop_name}" in frame properties')
    if (clip.format.name).endswith("H"): raise vs.Error(f'{CPE}{clip.format.name} is not supported')
    if not ((color is None) or isinstance(color, str)):
        raise vs.Error(f'{CPE}color must be a string, for example "darkblue" or "00008B"')
    if not ((matrix is None) or isinstance(matrix, str) or \
      (isinstance(matrix, int) and (isinstance(matrix, bool) is False))):
        raise vs.Error(f'{CPE}matrix must be an integer or string')
    if (matrix is not None) and (clip.format.color_family == vs.RGB):
        raise vs.Error(f'{CPE}A matrix cannot be specified for an RGB source')
    if not ((range is None) or (isinstance(range, str) and \
      ((range.lower().strip() == 'full') or (range.lower().strip() == 'limited') or \
      (range.lower().strip() == 'f') or (range.lower().strip() == 'l')))):
        raise vs.Error(f'{CPE}range must be "full" or "f", or "limited" or "l" (not case sensitive)')

# -------------------------------------------------------------------------------
#            Color
# -------------------------------------------------------------------------------

    color = 'black' if (color is None) else color.lower().strip()

    Colors = {'aliceblue'            : 'F0F8FF',
              'antiquewhite'         : 'FAEBD7',
              'aqua'                 : '00FFFF',
              'aquamarine'           : '7FFFD4',
              'azure'                : 'F0FFFF',
              'beige'                : 'F5F5DC',
              'bisque'               : 'FFE4C4',
              'black'                : '000000',
              'blanchedalmond'       : 'FFEBCD',
              'blue'                 : '0000FF',
              'blueviolet'           : '8A2BE2',
              'brown'                : 'A52A2A',
              'burlywood'            : 'DEB887',
              'cadetblue'            : '5F9EA0',
              'chartreuse'           : '7FFF00',
              'chocolate'            : 'D2691E',
              'coral'                : 'FF7F50',
              'cornflowerblue'       : '6495ED',
              'cornsilk'             : 'FFF8DC',
              'crimson'              : 'DC143C',
              'cyan'                 : '00FFFF',
              'darkblue'             : '00008B',
              'darkcyan'             : '008B8B',
              'darkgoldenrod'        : 'B8860B',
              'darkgray'             : 'A9A9A9',
              'darkgrey'             : 'A9A9A9',
              'darkgreen'            : '006400',
              'darkkhaki'            : 'BDB76B',
              'darkmagenta'          : '8B008B',
              'darkolivegreen'       : '556B2F',
              'darkorange'           : 'FF8C00',
              'darkorchid'           : '9932CC',
              'darkred'              : '8B0000',
              'darksalmon'           : 'E9967A',
              'darkseagreen'         : '8FBC8F',
              'darkslateblue'        : '483D8B',
              'darkslategray'        : '2F4F4F',
              'darkslategrey'        : '2F4F4F',
              'darkturquoise'        : '00CED1',
              'darkviolet'           : '9400D3',
              'deeppink'             : 'FF1493',
              'deepskyblue'          : '00BFFF',
              'dimgray'              : '696969',
              'dimgrey'              : '696969',
              'dodgerblue'           : '1E90FF',
              'firebrick'            : 'B22222',
              'floralwhite'          : 'FFFAF0',
              'forestgreen'          : '228B22',
              'fuchsia'              : 'FF00FF',
              'gainsboro'            : 'DCDCDC',
              'ghostwhite'           : 'F8F8FF',
              'gold'                 : 'FFD700',
              'goldenrod'            : 'DAA520',
              'gray'                 : '808080',
              'grey'                 : '808080',
              'green'                : '008000',
              'greenyellow'          : 'ADFF2F',
              'honeydew'             : 'F0FFF0',
              'hotpink'              : 'FF69B4',
              'indianred'            : 'CD5C5C',
              'indigo'               : '4B0082',
              'ivory'                : 'FFFFF0',
              'khaki'                : 'F0E68C',
              'lavender'             : 'E6E6FA',
              'lavenderblush'        : 'FFF0F5',
              'lawngreen'            : '7CFC00',
              'lemonchiffon'         : 'FFFACD',
              'lightblue'            : 'ADD8E6',
              'lightcoral'           : 'F08080',
              'lightcyan'            : 'E0FFFF',
              'lightgoldenrodyellow' : 'FAFAD2',
              'lightgreen'           : '90EE90',
              'lightgray'            : 'D3D3D3',
              'lightgrey'            : 'D3D3D3',
              'lightpink'            : 'FFB6C1',
              'lightsalmon'          : 'FFA07A',
              'lightseagreen'        : '20B2AA',
              'lightskyblue'         : '87CEFA',
              'lightslategray'       : '778899',
              'lightslategrey'       : '778899',
              'lightsteelblue'       : 'B0C4DE',
              'lightyellow'          : 'FFFFE0',
              'lime'                 : '00FF00',
              'limegreen'            : '32CD32',
              'linen'                : 'FAF0E6',
              'magenta'              : 'FF00FF',
              'maroon'               : '800000',
              'mediumaquamarine'     : '66CDAA',
              'mediumblue'           : '0000CD',
              'mediumorchid'         : 'BA55D3',
              'mediumpurple'         : '9370DB',
              'mediumseagreen'       : '3CB371',
              'mediumslateblue'      : '7B68EE',
              'mediumspringgreen'    : '00FA9A',
              'mediumturquoise'      : '48D1CC',
              'mediumvioletred'      : 'C71585',
              'midnightblue'         : '191970',
              'mintcream'            : 'F5FFFA',
              'mistyrose'            : 'FFE4E1',
              'moccasin'             : 'FFE4B5',
              'navajowhite'          : 'FFDEAD',
              'navy'                 : '000080',
              'oldlace'              : 'FDF5E6',
              'olive'                : '808000',
              'olivedrab'            : '6B8E23',
              'orange'               : 'FFA500',
              'orangered'            : 'FF4500',
              'orchid'               : 'DA70D6',
              'palegoldenrod'        : 'EEE8AA',
              'palegreen'            : '98FB98',
              'paleturquoise'        : 'AFEEEE',
              'palevioletred'        : 'DB7093',
              'papayawhip'           : 'FFEFD5',
              'peachpuff'            : 'FFDAB9',
              'peru'                 : 'CD853F',
              'pink'                 : 'FFC0CB',
              'plum'                 : 'DDA0DD',
              'powderblue'           : 'B0E0E6',
              'purple'               : '800080',
              'red'                  : 'FF0000',
              'rosybrown'            : 'BC8F8F',
              'royalblue'            : '4169E1',
              'saddlebrown'          : '8B4513',
              'salmon'               : 'FA8072',
              'sandybrown'           : 'F4A460',
              'seagreen'             : '2E8B57',
              'seashell'             : 'FFF5EE',
              'sienna'               : 'A0522D',
              'silver'               : 'C0C0C0',
              'skyblue'              : '87CEEB',
              'slateblue'            : '6A5ACD',
              'slategray'            : '708090',
              'slategrey'            : '708090',
              'snow'                 : 'FFFAFA',
              'springgreen'          : '00FF7F',
              'steelblue'            : '4682B4',
              'tan'                  : 'D2B48C',
              'teal'                 : '008080',
              'thistle'              : 'D8BFD8',
              'tomato'               : 'FF6347',
              'turquoise'            : '40E0D0',
              'violet'               : 'EE82EE',
              'wheat'                : 'F5DEB3',
              'white'                : 'FFFFFF',
              'whitesmoke'           : 'F5F5F5',
              'yellow'               : 'FFFF00',
              'yellowgreen'          : '9ACD32',
              'gray10'               : '191919',
              'grey10'               : '191919',
              'gray20'               : '323232',
              'grey20'               : '323232',
              'gray30'               : '4B4B4B',
              'grey30'               : '4B4B4B',
              'gray40'               : '656565',
              'grey40'               : '656565',
              'gray50'               : '7F7F7F',
              'grey50'               : '7F7F7F',
              'gray60'               : '989898',
              'grey60'               : '989898',
              'gray70'               : 'B1B1B1',
              'grey70'               : 'B1B1B1',
              'gray80'               : 'CACACA',
              'grey80'               : 'CACACA',
              'gray90'               : 'E4E4E4',
              'grey90'               : 'E4E4E4'}

    if (Colors.get(color) is None) and (color.upper() not in Colors.values()):
        raise vs.Error(f'{CPE}Invalid color string specified')

    if (Colors.get(color) is not None):
        v0, v1, v2 = tuple(int(Colors.get(color)[i : i + 2], 16) for i in (0, 2, 4))

    else: v0, v1, v2 = tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))

# -------------------------------------------------------------------------------
#            Matrix For YUV
# -------------------------------------------------------------------------------

    MatrixNum = None

    if (clip.format.color_family != vs.RGB):

        matrix = matrix if (matrix is None) or isinstance(matrix, int) else matrix.lower().strip()

        MatrixNum = None if (matrix is None) else \
          (matrix if (0 <= matrix <= 1) or (4 <= matrix <= 10) else -1) \
          if isinstance(matrix, int) else \
          1 if (matrix == '709') else 4 if (matrix == 'fcc') else \
          5 if (matrix == '470bg') else 6 if (matrix == '170m') else \
          7 if (matrix == '240m') else 8 if (matrix == 'ycgco') else \
          9 if (matrix == '2020ncl') else 10 if (matrix == '2020cl') else -1

        if (matrix is not None) and (MatrixNum == -1): raise vs.Error(f'{CPE}Unsupported matrix specified')

        PropMatrix = None if (PropMatrix == -1) or (PropMatrix == 2) else PropMatrix

        if (matrix is not None) and (PropMatrix is not None) and (MatrixNum != PropMatrix):
            raise vs.Error(f'{CPE}The value for "_Matrix" ({PropMatrix}) ' + \
              'in frame properties doesn\'t match the specified matrix')

        MatrixNum = MatrixNum if (matrix is not None) else \
          PropMatrix if (PropMatrix is not None) else \
          5 if (clip.width <= 1056) and (clip.height < 600) else \
          9 if (clip.width > 1920) and (clip.height > 1080) else 1

# -------------------------------------------------------------------------------
#            Color Range
# -------------------------------------------------------------------------------

    range = None if (range is None) else range.lower().strip()

    range = None if (range is None) else \
      'limited' if (range == 'limited') or (range == 'l') else \
      'full' if (range == 'full') or (range == 'f') else None

    PropRangeStr = "limited" if (PropRange == vs.RANGE_LIMITED) else "full" if (PropRange == vs.RANGE_FULL) else None

    if (range is not None) and (PropRangeStr is not None) and (range != PropRangeStr):
        raise vs.Error(f'{CPE}The value for "{prop_name}" ({PropRange}) ' + \
          'in frame properties doesn\'t match the specified range')

    range = PropRangeStr if (PropRangeStr is not None) else range

# -------------------------------------------------------------------------------
#            RGBColor Output
# -------------------------------------------------------------------------------

    BlankRGB = core.std.BlankClip(color=(v0, v1, v2))
    ColorClip = BlankRGB.resize.Point(format=clip.format.id, matrix=MatrixNum, range_s=range)

    f = ColorClip.get_frame(0)
    p0 = f[0][0,0]

    return p0 if (clip.format.color_family == vs.GRAY) else (p0, f[1][0,0], f[2][0,0])

# ===============================================================================
# ===============================================================================
#            Picture Mod
# ===============================================================================
# ===============================================================================

def CP_PicMod(W: int, H: int) -> str:

    WMod = 16 if ((W % 16) == 0) else 8 if ((W % 8) == 0) else \
      4 if ((W % 4) == 0) else 2 if ((W % 2) == 0) else 1
    HMod = 16 if ((H % 16) == 0) else 8 if ((H % 8) == 0) else \
      4 if ((H % 4) == 0) else 2 if ((H % 2) == 0) else 1

    return f'  (Mod {WMod}x{HMod})'

# ===============================================================================
# ===============================================================================
#            Format String
# ===============================================================================
# ===============================================================================

def CP_FS(Num: float, Limit: int = 3, Keep: bool = False) -> str:
    S = ("{:z02." + str(Limit) + "f}").format(Num)
    if (Limit > 0): S = S.rstrip("0")
    if S.endswith("."): S = S.removesuffix(".") if not Keep else S + "0"
    return S

# ===============================================================================
# ===============================================================================
#            Float To Fraction
# ===============================================================================
# ===============================================================================

def CP_FTF(Num: float) -> str:
    Frac = "  (" + str(fr.Fraction(Num).limit_denominator(max_denominator=10000)) + ")"
    return Frac.replace(")", ":1)") if (Frac.find("/") == -1) else Frac.replace("/", ":")

# ===============================================================================
# ===============================================================================
#            Position
# ===============================================================================
# ===============================================================================

def CP_Position(Source: vs.VideoNode, Frame: bool, Time: bool, Type: int = 4, PropSAR: float = 0, SubText: str = "", tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:

    Source_Width = Source.width
    Source_Height = Source.height
    Source_ID = Source.format.id
    FRateNum = Source.fps.numerator
    FRateDen = Source.fps.denominator
    IsHalfFloat = Source.format.name.endswith("H")
    Time = Time and (FRateNum > 0 < FRateDen)
    IsSubPlugin = pick_tool(tools, 'text', ('sub', 'std')) == 'sub'

    Float32 = None if not IsHalfFloat else \
      core.query_video_format(Source.format.color_family, 1, 32, \
      Source.format.subsampling_w, Source.format.subsampling_h) \
      if (vs.__api_version__.api_major >= 4) else \
      core.register_format(Source.format.color_family, 1, 32, \
      Source.format.subsampling_w, Source.format.subsampling_h)

    Source = Source if not IsHalfFloat else core.resize.Bicubic(Source, format=Float32)

    LB = '' if not (1 <= Type <= 3) else '\n' + ('\n' if not IsSubPlugin else ' \n' * 10) + \
      (' \n' * 2 if (PropSAR > 0) and (PropSAR != 1) and IsSubPlugin else '')

    Size = 0 if not IsSubPlugin else min(Source_Width * 0.0215, Source_Height * \
      (0.0345 if (Source_Height < 300) else 0.036 if (Source_Height < 400) else \
      0.0335 if (Source_Height < 500) else 0.0342 if (Source_Height < 600) else \
      0.0335 if (Source_Height < 1100) else 0.033 if (Source_Height < 1600) else \
      0.032 if (Source_Height < 1800) else 0.031 if (Source_Height < 2180) else 0.03))

    Size = Size if (1 <= Type <= 3) and IsSubPlugin else max(16, Size)
    LSP = 1 if (Source_Height < 400) else 2 if (Source_Height < 600) else 3

    Style = "" if not IsSubPlugin else "Arial," + str(Size) + ",&H00FFFFF0" + \
      ",&H00FFFFF0" + ",&H00000000,&H00000000,1,0,0,0,100,100,0,0,0,1,0,5,0,0,1"

    Position = core.std.FrameEval(Source, partial(CP_Pos, Source=Source, \
      FRateNum=FRateNum, FRateDen=FRateDen, Frame=Frame, Time=Time, Type=Type, \
      PropSAR=PropSAR, LB=LB, SubText=SubText, Style=Style, LSP=LSP, IsSubPlugin=IsSubPlugin))

    return Position if not IsHalfFloat else core.resize.Bicubic(Position, format=Source_ID)

# -------------------------------------------------------------------------------

def CP_Pos(n: int, Source: vs.VideoNode, FRateNum: int, FRateDen: int, Frame: bool, Time: bool, Type: int, PropSAR: float, LB: str, SubText: str, Style: str, LSP: int, IsSubPlugin: bool) -> vs.VideoNode:

    Time = Time and (FRateNum > 0 < FRateDen)

    if Time:

        # whole milliseconds in integer math, a float falls below the exact value
        Seconds, MS = divmod(n * FRateDen * 1000 // FRateNum, 1000)
        HH = Seconds // 3600
        MM = Seconds // 60 % 60
        SS = Seconds % 60
        Pos = '{:02.0f}:{:02.0f}:{:02.0f}.{:03.0f}'.format(HH, MM, SS, MS)

    else: Pos = ''

    PosText = (str(n) if Frame else '') + ('\n' if Frame and Time else '') + Pos + LB

    return core.sub.Subtitle(Source, PosText, style=Style, linespacing=LSP) \
      if IsSubPlugin else core.text.Text(Source, PosText + SubText, alignment=5)

# ===============================================================================
# ===============================================================================
#             pCrop & qCrop Line Thickness
# ===============================================================================
# ===============================================================================
#
#  Modifying the return value of the functions below will change
#  the thickness of the lines in the pCrop & qCrop previews.
#  These funtions are required and cannot be commented out.
#
# -------------------------------------------------------------------------------

def P_Line(W: int, H: int) -> int: return 1 if (W <= 1920) and (H <= 1080) else 2
def Q_Line(W: int, H: int) -> int: return 1 if (W <= 1920) and (H <= 1080) else 2

# ===============================================================================
# ===============================================================================
