from __future__ import annotations
from typing import Mapping, Optional
import vapoursynth as vs
from vapoursynth import core
from misc import SCDetect

'''
call using:

from ReplaceBlackFrames import ReplaceBlackFrames
rbf = ReplaceBlackFrames(clip, debug=True, thresh=0.1, method='previous')
clip = rbf.out

thresh: a frame is black when its average luma (RGB: the average of every plane) is not above it
debug: whether to display the average luma (RGB: the highest plane average)
method: 
 'previous': replace black frames with the last non-black frame
 'interpolateSVP': replace black frames whit interpolatied frames using SVP (GPU)
 'interpolateSVPCPU': replace black frames whit interpolatied frames using SVP (CPU)
 'interpolateRIFE': replace black frames whit interpolatied frames using RIFE (https://github.com/styler00dollar/VapourSynth-RIFE-ncnn-Vulkan)

rifeSC: scene change threshold when RIFE is used for interpolation: when the last frame before and the first frame after the black
        frames differ by more than this (misc.SCDetect), RIFE repeats the frame before instead of interpolating; 0 = off
Replaced frames keep the frame properties of the frame they replace (_DurationNum/_DurationDen, ...).

When SVP is used input need to be YUV420P8.
When RIFE is used input need to be RGBS or RGBH.
 
v0.0.3 added RIFE interpolation
v0.0.4 RIFE RGBH
'''
class ReplaceBlackFrames:
  # constructor
  def __init__(self, clip: vs.VideoNode, thresh: float=0.1, debug: bool=False, method: str='previous', rifeSC: float=0.15, scd_thscd1: float=400.0, scd_thscd2: float=130.0, tools: Optional[Mapping[str, str]] = None) -> None:
      self.thresh = thresh
      self.debug = debug
      # both names mean SVP on the CPU
      if method == 'interpolateSVPCPU':
        method = 'interpolateCPU'
      self.method = method
      # (interpolated clip, start, end) of the last interpolation, replaced as a whole so FrameEval threads never see a mixed state
      self.cache = None
      self.rifeSC = rifeSC
      self.scd_thscd1 = scd_thscd1
      self.scd_thscd2 = scd_thscd2
      self.tools = tools
      if thresh <= 0.001 or thresh >= 1:
        raise ValueError(f'ReplaceBlackFrames: "tresh" needs to fullfill: 0.001 < tresh < 1')  
      if rifeSC <0 or rifeSC > 1:
        raise ValueError(f'ReplaceBlackFrames: "float" needs to fullfill: 0 <= rifeSC <= 1')  
      if (method == 'interpolateSVP' or method == 'interpolateCPU') and (clip.format.id != vs.YUV420P8):
        raise ValueError(f'ReplaceBlackFrames: "clip" color format need to be YUV420P8 when SVP is used!\n{clip.format}')
      if (method == 'interpolateRIFE') and clip.format.id not in (vs.RGBS, vs.RGBH):
        raise ValueError(f'ReplaceBlackFrames: "clip" color format need to be RGBS or RGBH when RIFE is used!\n{clip.format}')
      self.clip = core.std.PlaneStats(clip)
      # RGB is black only when all three planes are
      self.stats = self.clip
      self.averages = ['PlaneStatsAverage']
      if clip.format.color_family == vs.RGB:
        self.stats = self.clip.std.PlaneStats(plane=1, prop='Green').std.PlaneStats(plane=2, prop='Blue')
        self.averages += ['GreenAverage', 'BlueAverage']

  # average luma, the highest plane average for RGB
  def average(self, f: vs.VideoFrame) -> float:
    return max(f.props[name] for name in self.averages)

  def previous(self, n: int, f: vs.VideoFrame) -> vs.VideoNode:
    out = self.get_current_or_previous(n)
    if self.debug:
      return out.text.Text(text="Org, avg: "+str(self.average(f)),alignment=8)
    return out
  
  def interpolate(self, n: int, f: vs.VideoFrame) -> vs.VideoNode:
    out = self.get_current_or_interpolate(n)
    if self.debug:
      return out.text.Text(text="avg: "+str(self.average(f)),alignment=8)
    return out

  def get_current_or_previous(self, n: int) -> vs.VideoNode:
    for i in reversed(range(n+1)):
      if self.is_not_black(i):
        return self.clip[i] if i == n else core.std.CopyFrameProps(self.clip[i], self.clip[n])
    else:
      #all previous are black, return current n frame
      return self.clip[n]

  # frame n of an interpolated clip starting at start, with the frame properties of the frame it replaces
  def from_smooth(self, smooth: vs.VideoNode, n: int, start: int) -> vs.VideoNode:
    return core.std.CopyFrameProps(smooth[n-start], self.clip[n])

  # the scene change test runs on the two-frame clip, so it compares the frames left and right of the black frames
  def interpolateWithRIFE(self, clip: vs.VideoNode, n: int, start: int, end: int, rifeModel: int = 22, rifeTTA: bool = False, rifeUHD: bool = False, rifeThresh: float = 0) -> vs.VideoNode:
    
    num = end - start
    sc = rifeThresh > 0
    if sc:
      clip = SCDetect(clip=clip, threshold=rifeThresh, scd_thscd1=self.scd_thscd1, scd_thscd2=self.scd_thscd2, tools=self.tools)
    smooth = core.rife.RIFE(clip, model=rifeModel, factor_num=num, tta=rifeTTA, uhd=rifeUHD, sc=sc)
    self.cache = (smooth, start, end)
    return self.from_smooth(smooth, n, start)

  def interpolateWithSVP(self, clip: vs.VideoNode, n: int, start: int, end: int) -> vs.VideoNode:   
      if self.method == 'interpolateSVP':
        super = core.svp1.Super(clip,"{gpu:1}")
      else: # self.method == 'interpolateCPU':
        super = core.svp1.Super(clip,"{gpu:0}")
      vectors = core.svp1.Analyse(super["clip"],super["data"],clip,"{}")
      num = end - start
      smooth = core.svp2.SmoothFps(clip,super["clip"],super["data"],vectors["clip"],vectors["data"],f"{{rate:{{num:{num},den:1,abs:true}}}}")
      self.cache = (smooth, start, end)
      return self.from_smooth(smooth, n, start)
      
  def get_current_or_interpolate(self, n: int) -> vs.VideoNode:
    if self.is_not_black(n):
      #current non black selected
      return self.clip[n]

    #black frame, frame is interpolated
    for start in reversed(range(n+1)):
      if self.is_not_black(start):
        break
    else: #there are all black frames preceding n, return current n frame // will be executed then for-look does not end with a break
      return self.clip[n]
  
    for end in range(n, len(self.clip)):
      if self.is_not_black(end):
        break
    else:
      #there are all black frames to the end, return current n frame
      return self.clip[n]

    #does interpolated smooth clip exist for requested n frame? Use n frame from it.
    cache = self.cache
    if cache is not None and start >= cache[1] and end <= cache[2]:
      return self.from_smooth(cache[0], n, cache[1])

    #interpolating two frame clip  into end-start+1 fps
    if self.method == 'interpolateSVP' or self.method == 'interpolateCPU':
      clip = self.clip[start] + self.clip[end]
      clip = clip.std.AssumeFPS(fpsnum=1, fpsden=1)
      return self.interpolateWithSVP(clip, n, start, end)
    if self.method == 'interpolateRIFE':
      clip = self.clip[start] + self.clip[end]
      clip = clip.std.AssumeFPS(fpsnum=1, fpsden=1)
      return self.interpolateWithRIFE(clip, n, start, end, rifeThresh=self.rifeSC)
    else:
      raise ValueError(f'ReplaceBlackFrames: "method" \'{self.method}\' is not supported atm.')


  def is_not_black(self, n: int) -> bool:
    return self.average(self.stats.get_frame(n)) > self.thresh
  
  @property
  def out(self) -> vs.VideoNode:
    if self.method == 'previous':
      return core.std.FrameEval(self.clip, self.previous, prop_src=self.stats)
    return core.std.FrameEval(self.clip, self.interpolate, prop_src=self.stats)
