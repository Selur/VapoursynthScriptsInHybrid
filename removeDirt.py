from __future__ import annotations
from typing import Mapping, Optional
import vapoursynth as vs
from vapoursynth import core
from misc import get_mv
from helpers import pick_tool, tool_function

# dependencies:
# RemoveGrain (http://www.vapoursynth.com/doc/plugins/rgvs.html) or zsmooth (https://github.com/adworacz/zsmooth)
# MVTools (https://github.com/dubhater/vapoursynth-mvtools)
# RemoveDirt (https://github.com/pinterf/removedirtvs, https://github.com/Rational-Encoding-Thaumaturgy/vapoursynth-removedirt)
def RemoveDirt(input: vs.VideoNode, repmode: int=16, remgrainmode: int=17, limit: int=10, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:

  RG = lambda function: tool_function(tools, 'rg', function)
  num_planes = input.format.num_planes
  cleansed = RG('Clense')(input)
  sbegin = RG('ForwardClense')(input)
  send =  RG('BackwardClense')(input)
  removedirt = pick_tool(tools, 'removedirt', ('removedirt', 'rdvs')) == 'removedirt'
  if removedirt:
    # Use removedirt.SCSelect if available
    scenechange = core.removedirt.SCSelect(input, sbegin, send, cleansed)
  else:
    # Fallback to rdvs.SCSelect
    scenechange = core.rdvs.SCSelect(input, sbegin, send, cleansed)
  alt = RG('Repair')(scenechange, input, mode=[repmode] * num_planes)
  restore = RG('Repair')(cleansed, input, mode=[repmode] * num_planes)

  if removedirt:
    # Use removedirt.RestoreMotionBlocks if available
    corrected = core.removedirt.RestoreMotionBlocks(cleansed, restore, neighbour=input, alternative=alt, gmthreshold=70, dist=1, dmode=2, noise=limit, noisy=12)
  else:
    # Fallback to rdvs.RestoreMotionBlocks
    corrected = core.rdvs.RestoreMotionBlocks(cleansed, restore, neighbour=input, alternative=alt, gmthreshold=70, dist=1, dmode=2, noise=limit, noisy=12)
  return RG('RemoveGrain')(corrected, mode=[remgrainmode] * num_planes)
  
def RemoveDirtMC(input: vs.VideoNode, limit: int=6, repmode: int=16, remgrainmode: int=17, block_size: int=8, block_over: int=4, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
  quad = tool_function(tools, 'rg', 'RemoveGrain')(input, mode=[12,0,0][:input.format.num_planes])   # blurred luma only for the motion search, orig avs: mode=12, modeU=-1
  MV = get_mv(tools)
  #block size of MAnalyze, blksize 8 is much better for 720x576 noisy source than blksize=16 
  #block overlapping of MAnalyze 0! 2 or 4 is not good for my noisy b&w 8mm film source
  i = MV.Super(quad, pel=2, blksize=block_size,overlap=block_over)    #  avs: i=MSuper(clip,pel=2, isse=false)
  bvec = MV.Analyse(super=i,isb=True, blksize=block_size,overlap=block_over, delta=1, truemotion=True, chroma=True)  
  fvec = MV.Analyse(super=i,isb=False, blksize=block_size,overlap=block_over, delta=1, truemotion=True, chroma=True)
  render = MV.Super(input, pel=2, levels=1, blksize=block_size, overlap=block_over)  # compensate the untouched clip
  backw = MV.Flow(clip=input,super=render,vectors=[bvec])
  forw  = MV.Flow(clip=input,super=render,vectors=[fvec])

  clp = core.std.Interleave([backw,input,forw])
  clp = RemoveDirt(clp, repmode=repmode, remgrainmode=remgrainmode, limit=limit, tools=tools)
  clp = core.std.SelectEvery(clp,3,1)
  return clp
