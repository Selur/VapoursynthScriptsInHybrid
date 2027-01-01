from __future__ import annotations
from typing import Mapping, Optional
import vapoursynth as vs
core = vs.core

from helpers import NNEDI3

# port of AviSynth TFMBobN(..) by jagabo, see: https://forum.videohelp.com/threads/409273-QTGMC-shimmer-when-deinterlacing-a-duplicate-frame#post2687062

def TFMBobN(clip: vs.VideoNode,
            pp: int = 6,
            cthresh: int = 9,
            MI: int = 80,
            chroma: bool=False,
            openCL: bool = False,
            scd_thscd1: float = 400.0,
            scd_thscd2: float = 130.0,
            tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
  # scd_thscd1 and scd_thscd2 only matter for TFMBobQ
  field = clip.get_frame(0).props.get('_FieldBased')
  if field not in (1, 2):
    raise vs.Error('TFMBobN: the clip needs _FieldBased 1 (bottom field first) or 2 (top field first)')
  # openCL only reorders the search - NNEDI3 takes whichever implementation is loaded.
  n = NNEDI3(clip, field=field + 1, nns=4, gpu=openCL, tools=tools)
  if field == 1:
    field = 0
  else:
   field = 1
  odd = core.tivtc.TFM(clip=clip, field=field, clip2=n[::2], PP=pp, cthresh=cthresh, MI=MI, chroma=chroma)
  even = core.tivtc.TFM(clip=clip, field=field, clip2=n[1::2], PP=pp, cthresh=cthresh, MI=MI, chroma=chroma)
  return core.std.Interleave([odd,even]).std.SetFieldBased(0)

def TFMBobQ(clip: vs.VideoNode,
            pp: int = 6,
            cthresh: int = 9,
            MI: int = 80,
            chroma: bool=False,
            openCL: bool = False,
            scd_thscd1: float = 400.0,
            scd_thscd2: float = 130.0,
            tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
  import qtgmc
  field = clip.get_frame(0).props.get('_FieldBased')
  if field is None:
    raise vs.Error('TFMBobQ: the clip needs the _FieldBased frame property')
  q = qtgmc.QTGMC(Input=clip, Preset="Fast", TFF=(field == 2), opencl=openCL, scd_thscd1=scd_thscd1, scd_thscd2=scd_thscd2, tools=tools)
  if field == 1:
    field = 0
  else:
   field = 1
  odd = core.tivtc.TFM(clip=clip, field=field, clip2=q[::2], PP=pp, cthresh=cthresh, MI=MI, chroma=chroma)
  even = core.tivtc.TFM(clip=clip, field=field, clip2=q[1::2], PP=pp, cthresh=cthresh, MI=MI, chroma=chroma)
  return core.std.Interleave([odd,even]).std.SetFieldBased(0)


