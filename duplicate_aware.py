from __future__ import annotations
import vapoursynth as vs
from vapoursynth import core
from typing import Callable, Dict

def with_difference(clip: vs.VideoNode) -> vs.VideoNode:
    """
    The clip with PlaneStatsDiff to the previous frame: of the first plane, for RGB the average over all three planes.
    """
    if clip.format.color_family != vs.RGB:
        return core.std.PlaneStats(clip, clip[0] + clip)
    # PlaneStats takes no half float
    stats = core.resize.Bicubic(clip, format=vs.RGBS) if clip.format.id == vs.RGBH else clip
    stats = core.std.StackVertical([core.std.ShufflePlanes(stats, p, vs.GRAY) for p in range(3)])
    stats = core.std.PlaneStats(stats, stats[0] + stats)
    return core.std.CopyFrameProps(clip, stats, props=['PlaneStatsDiff'])


class DuplicateRuns:
    """
    First frame of the run of duplicates a frame belongs to, the same for every evaluation order.

    `stats` carries PlaneStatsDiff to the previous frame; a frame is a duplicate when it is <= thresh.
    """
    def __init__(self, stats: vs.VideoNode, thresh: float) -> None:
        self.stats = stats
        self.thresh = thresh
        self.starts: Dict[int, int] = {0: 0}

    def start(self, n: int, f: vs.VideoFrame) -> int:
        """Run start of frame n, `f` is frame n of `stats`."""
        visited = []
        k, diff = n, f.props['PlaneStatsDiff']
        while True:
            start = self.starts.get(k)
            visited.append(k)
            if start is None and diff > self.thresh:
                start = k
            if start is not None:
                break
            k -= 1
            if k not in self.starts:
                # the synchronous request gives the worker thread free, an asynchronous one would block with one thread
                with self.stats.get_frame(k) as frame:
                    diff = frame.props['PlaneStatsDiff']
        # entries never change once set, so threads can share them without a lock
        for k in visited:
            self.starts[k] = start
        return start


class _DuplicateAwareProcessor:
    """
    Internal helper class for the duplicate-aware process, created by `duplicateAware`.
    Every frame shows the processed first frame of its run of duplicates.
    """
    def __init__(self, processed: vs.VideoNode, stats: vs.VideoNode, thresh: float, debug: bool) -> None:
        self.processed = processed
        self.runs = DuplicateRuns(stats, thresh)
        self.thresh = thresh
        self.debug = debug

    def process(self, n: int, f: vs.VideoFrame) -> vs.VideoNode:
        """This is the callback function invoked by FrameEval for each frame, `f` carries PlaneStatsDiff."""
        out = self.processed[self.runs.start(n, f)]

        # If debugging is enabled, overlay the frame number and diff value.
        if self.debug:
            is_duplicate = n > 0 and f.props['PlaneStatsDiff'] <= self.thresh
            diff_text = (f"Frame: {n}\n"
                         f"Duplicate: {'Yes' if is_duplicate else 'No'}\n"
                         f"PlaneStatsDiff: {f.props.get('PlaneStatsDiff', 0):.6f}")
            
            original_format = out.format
            original_cf = original_format.color_family
            matrix = f.props.get('_Matrix', 1) if original_cf == vs.YUV else None
            # 2 = unspecified
            matrix = 1 if matrix == 2 else matrix
            
            if original_cf == vs.RGB and original_format.bits_per_sample > 8:
                 debug_clip = core.resize.Bicubic(out, format=vs.RGBS, dither_type='error_diffusion')
                 debug_clip = core.text.Text(clip=debug_clip, text=diff_text, alignment=7)
                 out = core.resize.Bicubic(debug_clip, format=original_format.id)
            elif original_cf == vs.YUV:
                 debug_clip = core.resize.Bicubic(out, format=vs.RGBS, matrix_in=matrix, dither_type='error_diffusion')
                 debug_clip = core.text.Text(clip=debug_clip, text=diff_text, alignment=7)
                 out = core.resize.Bicubic(debug_clip, format=original_format.id, matrix=matrix)
            else:
                 out = core.text.Text(clip=out, text=diff_text, alignment=7)
                 
        return out

def duplicateAware(
    clip: vs.VideoNode,
    func: Callable[[vs.VideoNode], vs.VideoNode],
    thresh: float = 0.0001,
    debug: bool = False
) -> vs.VideoNode:
    """
    Applies a VapourSynth filter function only to frames that are not duplicates
    of the preceding frame, significantly speeding up slow filters on content
    with repeated frames.

    `func` is called once with the whole clip and has to return as many frames.
    """
    if not isinstance(clip, vs.VideoNode):
        raise TypeError("duplicateAware: 'clip' must be a VapourSynth VideoNode.")
    if not callable(func):
        raise TypeError("duplicateAware: 'func' must be a callable function.")

    prop_clip = with_difference(clip)

    # 1. Build the filter once; only the requested frames are computed.
    processed = func(clip)
    if processed.num_frames != clip.num_frames:
        raise vs.Error("duplicateAware: 'func' must not change the number of frames.")
    # the cache has to be on: duplicates request the frame of their run start again
    core.std.SetVideoCache(processed, mode=1)

    # 2. A BlankClip with the output properties (format, resolution, etc.) is the template.
    template_clip = core.std.BlankClip(clip=processed)

    processor = _DuplicateAwareProcessor(processed, prop_clip, thresh, debug)

    return core.std.FrameEval(template_clip, processor.process, prop_src=prop_clip)
