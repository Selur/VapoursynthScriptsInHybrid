from __future__ import annotations
from typing import Mapping, Optional, Sequence
import vapoursynth as vs
from vapoursynth import core
from misc import get_mv
from duplicate_aware import with_difference

'''
call using:

from FillDuplicateFrames import FillDuplicateFrames
fdf = FillDuplicateFrames(clip, debug=True, thresh=0.001, method='SVP')
//fdf = FillDuplicateFrames(clip, debug=True, thresh=0.001, method='MV')
//fdf = FillDuplicateFrames(clip, debug=True, thresh=0.001, method='RIFE')
clip = fdf.out

method: 'SVP' or 'svp_gpu' (SVP on the GPU), 'SVPCPU' or 'svp' (SVP on the CPU), 'RIFE', 'MV'

Replaces duplicate frames with interpolations.
mode:
 'FillDuplicate': replaces every run of duplicates (PlaneStatsDiff to the previous frame <= thresh) with frames interpolated
                  between the last unique frame before and the first unique frame after the run
 'FillDrops': replaces a single duplicate n (n-1 and n+1 unique) with a frame interpolated between n-1 and n+1;
              nothing is replaced when n+1 is a scene change (PlaneStatsDiff > sceneThr), so thresh must stay below sceneThr
 'Replace': replaces every frame listed in 'frames' (not the first or last frame) with a frame interpolated between its neighbours;
            thresh and sceneThr are not used
Replaced frames keep the frame properties of the frame they replace (_DurationNum/_DurationDen, ...).
0.0.4 removed and added back RGBH support or RIFE
0.0.3 allow to set device_index for RIFE and support RGBH input for RIFE
0.0.4 removed RGBH since RIFE ncnn does not support it
0.0.5 add general sceneThr
0.0.6 add rifeModel parameter
0.0.7 add mode: FillDuplicate|FillDrops|Replace, add: rifeTTA, rifeUHD
'''

class FillDuplicateFrames:
  # constructor
  def __init__(self, clip: vs.VideoNode, mode: str = 'FillDuplicate', thresh: float=0.001, method: str='SVP', sceneThr: float=0.15, rifeModel: int=22, rifeTTA: bool = False, rifeUHD: bool = False, frames: Sequence[int] = [], debug: bool=False, device_index: int=0, tools: Optional[Mapping[str, str]] = None) -> None:
      # calculte stats
      self.tools = tools
      self.thresh = thresh
      self.debug = debug
      self.method = method
      # 'SVP' and 'svp_gpu' run on the GPU, 'svp' and 'SVPCPU' on the CPU
      self.kind = 'svp_gpu' if method == 'SVP' else {'svpcpu': 'svp'}.get(method.lower(), method.lower())
      # (interpolated clip, start, end) of the last interpolation, replaced as a whole so FrameEval threads never see a mixed state
      self.cache = None
      self.sceneThr = sceneThr
      self.device_index = device_index
      self.rifeModel = rifeModel
      self.rifeTTA = rifeTTA
      self.rifeUHD = rifeUHD
      self.clip = with_difference(clip)
      self.mode = mode
      self.frames = frames

      if mode == 'Replace' and not frames:
        raise ValueError(f'FillDuplicateFrames: "frames" needs to be set when using mode \'{self.mode}\'!')

  def interpolate(self, n: int, f: vs.VideoFrame) -> vs.VideoNode:
    if self.mode == 'FillDuplicate':
      out = self.get_current_or_interpolate(n)
    elif self.mode == 'FillDrops':
      out = self.get_current_or_interpolate_for_fill(n)
    elif self.mode == 'Replace':
      out = self.replaceFrame(n)
    else:
      raise ValueError(f'FillDuplicateFrames: Unknown mode \'{self.mode}\'!')
      
    if self.debug:
      return out.text.Text(text="avg: "+str(f.props['PlaneStatsDiff']),alignment=8)            
    return out

  # frame n of an interpolated clip starting at start, with the frame properties of the frame it replaces
  def from_smooth(self, smooth: vs.VideoNode, n: int, start: int) -> vs.VideoNode:
    return core.std.CopyFrameProps(smooth[n-start], self.clip[n])

  # cached interpolated frame n if the cached clip covers start..end, else None
  def cached(self, n: int, start: int, end: int) -> Optional[vs.VideoNode]:
    cache = self.cache
    if cache is None or start < cache[1] or end > cache[2]:
      return None
    out = self.from_smooth(cache[0], n, cache[1])
    if self.debug:
      return out.text.Text(text=self.method, alignment=9)
    return out

  def interpolateWithRIFE(self, clip: vs.VideoNode, n: int, start: int, end: int) -> vs.VideoNode:
    if clip.format.id != vs.RGBS:
      raise ValueError(f'FillDuplicateFrames: "clip" needs to be RGBS when using \'{self.method}\'!')     
        
    num = end - start
    
    smooth = core.rife.RIFE(clip, model=self.rifeModel, factor_num=num, tta=self.rifeTTA,uhd=self.rifeUHD,gpu_id=self.device_index)
    self.cache = (smooth, start, end)
    return self.from_smooth(smooth, n, start)
   
  def interpolateWithMV(self, clip: vs.VideoNode, n: int, start: int, end: int) -> vs.VideoNode:   
    num = end - start
    MV = get_mv(self.tools)
    sup = MV.Super(clip, pel=2, hpad=0, vpad=0, blksize=16, overlap=0)
    bvec = MV.Analyse(sup, blksize=16, isb=True, chroma=True, search=3, searchparam=1)
    fvec = MV.Analyse(sup, blksize=16, isb=False, chroma=True, search=3, searchparam=1)
    smooth = MV.FlowFPS(clip, sup, bvec, fvec, num=num, den=1, mask=2, blend=False)
    self.cache = (smooth, start, end)
    out = self.from_smooth(smooth, n, start)
    if self.debug:
      return out.text.Text(text="MV",alignment=9)
    return out

  def interpolateWithSVP(self, clip: vs.VideoNode, n: int, start: int, end: int) -> vs.VideoNode:   
    if clip.format.id != vs.YUV420P8:
      raise ValueError(f'FillDuplicateFrames: "clip" needs to be YUV420P8 when using \'{self.method}\'!')
    if self.kind == 'svp_gpu':
      super = core.svp1.Super(clip,"{gpu:1}")
    else:
      super = core.svp1.Super(clip,"{gpu:0}")
    vectors = core.svp1.Analyse(super["clip"],super["data"],clip,"{}")
    num = end - start
    smooth = core.svp2.SmoothFps(clip,super["clip"],super["data"],vectors["clip"],vectors["data"],f"{{rate:{{num:{num},den:1,abs:true}}}}")
    self.cache = (smooth, start, end)
    out = self.from_smooth(smooth, n, start)
    if self.debug:
      return out.text.Text(text="SVP",alignment=9)
    return out
  
  def get_current_or_interpolate(self, n: int) -> vs.VideoNode:
    if self.is_not_duplicate(n):
      if self.potential_scene_change(n):
        if self.debug:
          return self.clip[n].text.Text(text="Input (scene change - 1)", alignment=9)
      elif self.debug:
        #current non dublicate selected
        return self.clip[n].text.Text(text="Input (unique)", alignment=9)
      return self.clip[n]

    #dublicate frame, frame is interpolated
    for start in reversed(range(n+1)):
      if self.is_not_duplicate(start):
        break
    else: #there are all duplicate frames preceding n, return current n frame // will be executed then for-look does not end with a break
      if self.debug:
        return self.clip[n].text.Text(text="Input(2)", alignment=9)
      return self.clip[n]
  
    for end in range(n, len(self.clip)):
      if self.potential_scene_change(end):
        #there are all duplicate frames to the end, return current n frame
        if self.debug:
          return self.clip[n].text.Text(text="Input(before scene change)", alignment=9)
        return self.clip[n]
      if self.is_not_duplicate(end):
        break
    else:
      #there are all duplicate frames to the end, return current n frame
      if self.debug:
        return self.clip[n].text.Text(text="Input(3)", alignment=9)
      return self.clip[n]

    #does interpolated smooth clip exist for requested n frame? Use n frame from it.
    out = self.cached(n, start, end)
    if out is not None:
      return out

    #interpolating two frame clip  into end-start+1 fps
    clip = self.clip[start] + self.clip[end]
    clip = clip.std.AssumeFPS(fpsnum=1, fpsden=1)
    if self.kind in ('svp', 'svp_gpu'):
      return self.interpolateWithSVP(clip, n, start, end)
    elif self.method.lower() == 'rife':
      return self.interpolateWithRIFE(clip, n, start, end)
    elif self.method.lower() == 'mv':
      return self.interpolateWithMV(clip, n, start, end)
    else:
      raise ValueError(f'FillDuplicateFrames: {self.mode} "method" \'{self.method}\' is not supported atm.')
      
  def get_current_or_interpolate_for_fill(self, n: int) -> vs.VideoNode:
    if n == 0 or n >= self.clip.num_frames -1:
      if self.debug:
          return self.clip[n].text.Text(text="Input (0)", alignment=9)
      return self.clip[n]
    if self.is_not_duplicate(n):
      if self.potential_scene_change(n):
        if self.debug:
          return self.clip[n].text.Text(text="Input (scene change - 1)", alignment=9)
      elif self.debug:
        #current non dublicate selected
        return self.clip[n].text.Text(text="Input (1)", alignment=9)
      return self.clip[n]
    
    start = n-1
    # previous frame is duplicate => nothing can be done
    if not self.is_not_duplicate(start):
      if self.debug:
        return self.clip[n].text.Text(text="Input (2)", alignment=9)
      return self.clip[n]
        
    end = n+1
    # next frame is duplicate => no single drop, nothing can be done
    if not self.is_not_duplicate(end):
      if self.debug:
        return self.clip[n].text.Text(text="Input (3)", alignment=9)
      return self.clip[n]
    # next frame is scene change => nothing can be done
    if self.potential_scene_change(end):
      if self.debug:
        return self.clip[n].text.Text(text="Input(before scene change)", alignment=9)
      return self.clip[n]

    #does interpolated smooth clip exist for requested n frame? Use n frame from it.
    out = self.cached(n, start, end)
    if out is not None:
      return out

    #interpolating two frame clip  into end-start+1 fps
    clip = self.clip[start] + self.clip[end]
    clip = clip.std.AssumeFPS(fpsnum=1, fpsden=1)
    if self.kind in ('svp', 'svp_gpu'):
      return self.interpolateWithSVP(clip, n, start, end)
    elif self.method.lower() == 'rife':
      return self.interpolateWithRIFE(clip, n, start, end)
    elif self.method.lower() == 'mv':
      return self.interpolateWithMV(clip, n, start, end)
    else:
      raise ValueError(f'FillDuplicateFrames: {self.mode} "method" \'{self.method}\' is not supported atm.')

  def replaceFrame(self, n: int) -> vs.VideoNode:
   
    if not n in self.frames or n == 0 or n >= self.clip.num_frames -1:
      if self.debug:
          return self.clip[n].text.Text(text="Input (0)", alignment=9)
      return self.clip[n]
      
    # listed frames are always replaced, whatever their neighbours look like
    start = n-1
    end = n+1

    #does interpolated smooth clip exist for requested n frame? Use n frame from it.
    out = self.cached(n, start, end)
    if out is not None:
      return out

    #interpolating two frame clip  into end-start+1 fps
    clip = self.clip[start] + self.clip[end]
    clip = clip.std.AssumeFPS(fpsnum=1, fpsden=1)
    if self.kind in ('svp', 'svp_gpu'):
      return self.interpolateWithSVP(clip, n, start, end)
    elif self.method.lower() == 'rife':
      return self.interpolateWithRIFE(clip, n, start, end)
    elif self.method.lower() == 'mv':
      return self.interpolateWithMV(clip, n, start, end)
    else:
      raise ValueError(f'FillDuplicateFrames: {self.mode} "method" \'{self.method}\' is not supported atm.')


  def is_not_duplicate(self, n: int) -> bool:
    return self.clip.get_frame(n).props['PlaneStatsDiff'] > self.thresh
  
  def potential_scene_change(self, n: int) -> bool:
    return self.sceneThr > 0 and self.clip.get_frame(n).props['PlaneStatsDiff'] > self.sceneThr
  
  @property
  def out(self) -> vs.VideoNode:
    return core.std.FrameEval(self.clip, self.interpolate, prop_src=self.clip)
    
    


