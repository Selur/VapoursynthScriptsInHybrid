from __future__ import annotations
from typing import Sequence
import vapoursynth as vs
import math
import functools

core = vs.core

def ChangeFPS(clip: vs.VideoNode, target_fps_num: int, target_fps_den: int = 1) -> vs.VideoNode:
    """
    Convert the framerate of a clip, efficiently for very long clips.
    Uses a precomputed lookup table to avoid per-frame calculations.

    :param clip: Input clip
    :param target_fps_num: Numerator of target framerate
    :param target_fps_den: Denominator of target framerate
    :return: Clip with framerate converted
    """
    # Work out the factor
    factor = (target_fps_num / target_fps_den) * (clip.fps_den / clip.fps_num)
    new_length = round(len(clip) * factor)

    # Precompute a lookup table of the frame indices; rounded down like ChangeFPS in AviSynth, sRestore and DeblendS rely on it
    step_num, step_den = clip.fps_num * target_fps_den, clip.fps_den * target_fps_num
    lookup = [min(n * step_num // step_den, len(clip) - 1) for n in range(new_length)]

    # FrameEval function
    def frame_adjuster(n: int, clip: vs.VideoNode, lookup: Sequence[int]) -> vs.VideoNode:
        return clip[lookup[n]]

    # BlankClip for the new length
    attribute_clip = core.std.BlankClip(
        clip, length=new_length, fpsnum=target_fps_num, fpsden=target_fps_den
    )

    # FrameEval with the precomputed lookup
    converted = core.std.FrameEval(
        attribute_clip,
        functools.partial(frame_adjuster, clip=clip, lookup=lookup)
    )
    # the frames carry the duration of the source
    return core.std.AssumeFPS(converted, fpsnum=target_fps_num, fpsden=target_fps_den)
