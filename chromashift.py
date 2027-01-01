from __future__ import annotations
import vapoursynth as vs
from vapoursynth import core

def ChromaShift(clip: vs.VideoNode, shift_left: int = 0, shift_right: int = 0, shift_top: int = 0, shift_bottom: int = 0) -> vs.VideoNode:
  
  core = vs.core
  chroma_u = core.std.ShufflePlanes(clip, planes=[1], colorfamily=vs.GRAY)
  # the vacated area is filled with neutral chroma
  neutral = 0.0 if clip.format.sample_type == vs.FLOAT else 1 << (clip.format.bits_per_sample - 1)
  chroma_u = core.std.CropRel(chroma_u, left=shift_left)
  chroma_u = core.std.AddBorders(chroma_u, right=shift_left, color=neutral)
  chroma_u = core.std.CropRel(chroma_u, right=shift_right)
  chroma_u = core.std.AddBorders(chroma_u, left=shift_right, color=neutral)
  chroma_u = core.std.CropRel(chroma_u, top=shift_top)
  chroma_u = core.std.AddBorders(chroma_u, bottom=shift_top, color=neutral)
  chroma_u = core.std.CropRel(chroma_u, bottom=shift_bottom)
  chroma_u = core.std.AddBorders(chroma_u, top=shift_bottom, color=neutral)
  

  chroma_v = core.std.ShufflePlanes(clip, planes=[2], colorfamily=vs.GRAY)
  chroma_v = core.std.CropRel(chroma_v, left=shift_left)
  chroma_v = core.std.AddBorders(chroma_v, right=shift_left, color=neutral)
  chroma_v = core.std.CropRel(chroma_v, right=shift_right)
  chroma_v = core.std.AddBorders(chroma_v, left=shift_right, color=neutral)
  chroma_v = core.std.CropRel(chroma_v, top=shift_top)
  chroma_v = core.std.AddBorders(chroma_v, bottom=shift_top, color=neutral)
  chroma_v = core.std.CropRel(chroma_v, bottom=shift_bottom)
  chroma_v = core.std.AddBorders(chroma_v, top=shift_bottom, color=neutral)
  
  
  clip = core.std.ShufflePlanes(clips=[clip, chroma_u, chroma_v], planes=[0, 0, 0], colorfamily=vs.YUV)  
  return clip
  
# added ChromaShiftSP from https://forum.doom9.org/showthread.php?p=1951117#post1951117
def ChromaShiftSP (clip: vs.VideoNode, X: float = 0.0, Y: float = 0.0, shiftU: bool = True, shiftV: bool = True, jeh: bool = True) -> vs.VideoNode:
	#Vapoursynth version of Avisynth ChromaShiftSP
	#Original AVS ChromaShift_SP: Shift chroma with subpixel accuracy, basic function by IanB, made standalone by McCauley
	#X: positive values shift the chroma to left, negative values to right
  #Y: positive values shift the chroma upwards, negative values downwards
  #shifU: shift U plane
  #shifV: shift V plane
  Yplane = core.std.ShufflePlanes(clip, planes=0, colorfamily=vs.GRAY)
  
  #clp.MergeChroma(clp.Spline16Resize(w, h, X, Y, w+X, h+Y)) } # original
  #clp.MergeChroma(clp.Spline16Resize(w, h, X, Y, w, h)) } # JEH fix
  if jeh:
    shift = core.resize.Spline16(clip, width=clip.width, height=clip.height, src_left=X, src_top=Y, src_width=clip.width, src_height=clip.height)
  else:
    shift = core.resize.Spline16(clip, width=clip.width, height=clip.height, src_left=X, src_top=Y, src_width=clip.width + X, src_height=clip.height + Y)
  
  if not shiftU and  not shiftV:
    raise vs.Error('ChromaShiftSP: at least U or V needs to be shifted!')
  if shiftU and shiftV:
	  merge = core.std.ShufflePlanes(clips=[Yplane, shift], planes=[0, 1, 2], colorfamily=vs.YUV)
  elif shiftU:
    Vplane = core.std.ShufflePlanes(clip, planes=2, colorfamily=vs.GRAY)
    merge = core.std.ShufflePlanes(clips=[Yplane, shift, Vplane], planes=[0, 1, 0], colorfamily=vs.YUV)
  elif shiftV:
    Uplane = core.std.ShufflePlanes(clip, planes=1, colorfamily=vs.GRAY)
    merge = core.std.ShufflePlanes(clips=[Yplane, Uplane, shift], planes=[0, 0, 2], colorfamily=vs.YUV)
  return merge

def ChromaShiftF(clip: vs.VideoNode, interlaced: int = 0, frame_shift: int = 0) -> vs.VideoNode:
    """
    ChromaShiftF - Shift chroma frames in an interlaced or progressive video.

    Parameters:
        clip (vs.VideoNode): Input clip.
        interlaced (int): 
            0  = Progressive (default, no field separation).
            1  = Interlaced (Top Field First).
            -1 = Interlaced (Bottom Field First).
        frame_shift (int): Number of frames to shift chroma (-3 to 3, default: 0).

    Returns:
        vs.VideoNode: Processed clip with adjusted chroma alignment.
    """

    if not (-3 <= frame_shift <= 3):
        raise ValueError("frame_shift must be between -3 and 3.")
    if clip.format.color_family != vs.YUV:
        raise vs.Error('ChromaShiftF: YUV input required')

    # Interlaced clips are shifted by fields; vertically subsampled chroma needs a field height that keeps whole chroma rows
    by_fields = bool(interlaced) and clip.height % (2 << clip.format.subsampling_h) == 0
    if by_fields:
        clip = core.std.SeparateFields(clip, tff=(interlaced > 0))

    # Split Y, U, and V planes
    clip_y, clip_u, clip_v = clip.std.SplitPlanes()

    # Shift chroma frames forward or backward
    if abs(frame_shift) >= clip.num_frames:
        # the shift reaches beyond the clip: every frame takes the chroma of the last or first one
        edge = -1 if frame_shift > 0 else 0
        clip_u_shifted, clip_v_shifted = clip_u[edge] * clip.num_frames, clip_v[edge] * clip.num_frames
    elif frame_shift > 0:
        clip_u_shifted = clip_u.std.Trim(frame_shift, clip_u.num_frames - 1) + clip_u[-1] * frame_shift
        clip_v_shifted = clip_v.std.Trim(frame_shift, clip_v.num_frames - 1) + clip_v[-1] * frame_shift
    elif frame_shift < 0:
        clip_u_shifted = clip_u[0] * abs(frame_shift) + clip_u.std.Trim(0, clip_u.num_frames + frame_shift - 1)
        clip_v_shifted = clip_v[0] * abs(frame_shift) + clip_v.std.Trim(0, clip_v.num_frames + frame_shift - 1)
    else:
        clip_u_shifted, clip_v_shifted = clip_u, clip_v

    # Merge back Y, shifted U, and shifted V
    shifted_clip = core.std.ShufflePlanes([clip_y, clip_u_shifted, clip_v_shifted], planes=[0, 0, 0], colorfamily=vs.YUV)

    # Re-weave fields if interlaced and fields were separated
    if by_fields:
        shifted_clip = core.std.DoubleWeave(shifted_clip, tff=(interlaced > 0)).std.SelectEvery(2, 0)

    return shifted_clip
