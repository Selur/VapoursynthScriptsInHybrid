from __future__ import annotations
import vapoursynth as vs
core = vs.core

def addDup(clip: vs.VideoNode, thresh: float = 0.3, debug: bool = False) -> vs.VideoNode:
    """
    Detects frames with low temporal difference compared to their predecessor and replaces them with a copy of the
    previous frame if the difference is below the given threshold. Frame count stays the same. Optionally adds debug metadata.

    Parameters:
        clip (vs.VideoNode): Input video clip.
        thresh (float): PlaneStatsDiff threshold for duplication.
        debug (bool): If True, adds debug props to output frames.

    Returns:
        vs.VideoNode: Modified clip with frames replaced by copies of their predecessor when differences are below threshold.
    """
    if clip.format.color_family != vs.YUV and clip.format.color_family != vs.GRAY:
        raise ValueError("addDup: Only YUV or GRAY input clips are supported.")

    # Frame n of prev is frame n-1 of the clip
    prev = clip[0] + clip

    # Calculate framewise difference between consecutive frames
    diffclip = core.std.PlaneStats(clip, prev)

    def selectFunc(n: int, f: vs.VideoFrame) -> vs.VideoNode:
        # The first frame has no previous for comparison
        diff = f.props['PlaneStatsDiff'] if n > 0 else 1.0
        if n == 0 or diff > thresh:
            return clip.std.SetFrameProps(_DupApplied=False, _Diff=diff)
        return prev.std.SetFrameProps(_DupApplied=True, _Diff=diff)

    return core.std.FrameEval(clip, selectFunc, prop_src=diffclip)


def addingDups(clip: vs.VideoNode, insert_at: int) -> vs.VideoNode:
    """
    Replaces the frame at `insert_at` with a copy of the frame before it; frame count stays the same.

    Parameters:
        clip (vs.VideoNode): Input clip.
        insert_at (int): Index of the frame that is replaced by a copy of the previous frame.

    Returns:
        vs.VideoNode: Clip with that frame replaced.
    """
    if insert_at <= 0 or insert_at >= clip.num_frames:
        return clip

    pre = core.std.Trim(clip, 0, insert_at - 1)              # Frames before insertion
    dup = core.std.Trim(clip, insert_at - 1, insert_at - 1)  # Duplicate of previous frame
    parts = [pre, dup]
    if insert_at + 1 < clip.num_frames:
        parts.append(core.std.Trim(clip, insert_at + 1, None))  # Frames after the one being replaced

    return core.std.Splice(parts, mismatch=True)


def addingMultipleDups(clip: vs.VideoNode, positions: list[int]) -> vs.VideoNode:
    """
    Repeats the frames at the specified positions: frame pos+1 is replaced by a copy of frame pos.
    Frame count and frame rate stay the same.

    Parameters:
        clip (vs.VideoNode): Input clip.
        positions (list[int]): Frame indices whose following frame is replaced by a copy of them.

    Returns:
        vs.VideoNode: Modified clip with the following frames replaced.
    """
    # Sort descending so every copy is taken from an unchanged frame
    positions = sorted(set(positions), reverse=True)

    for pos in positions:
        if pos < 0 or pos >= clip.num_frames - 1:
            raise ValueError(f"Invalid duplicate insertion position: {pos}")
        clip = addingDups(clip, pos + 1)

    return clip
