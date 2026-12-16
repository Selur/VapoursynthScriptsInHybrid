from __future__ import annotations
from typing import List, Mapping, Optional, Sequence, Tuple
import vapoursynth as vs
from vapoursynth import core
from misc import get_mv

class ReplaceMultipleFrames:
    def __init__(self, clip: vs.VideoNode, intervals: list, method: str = 'SVP', rifeModel: int = 22, rifeTTA: bool = False, rifeUHD: bool = False, device_index: int = 0, debug: bool = False, tools: Optional[Mapping[str, str]] = None) -> None:
        """Initialize the frame replacement/interpolation class.
        
        Args:
            clip: Input video clip
            intervals: List of frame intervals to replace (each as [start, end])
            method: Interpolation method ('svp' (SVP on the CPU), 'svp_gpu' (SVP on the GPU), 'rife' or 'mv'; case-insensitive)
            rifeModel: Model to use for RIFE interpolation
            rifeTTA: Whether to use test-time augmentation for RIFE
            rifeUHD: Whether to use UHD mode for RIFE
            device_index: GPU device index to use
            debug: Whether to show debug information on frames
            tools: tools['mv'] picks the motion vector plugin for method 'MV'
        """
        self.tools = tools
        self.clip = clip
        self.method = method
        self.intervals = self.validate_intervals(intervals)
        self.device_index = device_index
        self.rifeModel = rifeModel
        self.rifeTTA = rifeTTA
        self.rifeUHD = rifeUHD
        # (interpolated clip, start, end) of the last interpolation, replaced as a whole so FrameEval threads never see a mixed state
        self.cache: Optional[Tuple[vs.VideoNode, int, int]] = None
        self.debug = debug

    def validate_intervals(self, intervals: Sequence[Sequence[int]]) -> List[Tuple[int, int]]:
        """Validate that intervals are properly formatted and within acceptable range.
        
        Args:
            intervals: List of frame intervals to validate
            
        Returns:
            List of validated intervals
            
        Raises:
            ValueError: If any interval is invalid
        """
        validated = []
        for interval in intervals:
            # Check interval format
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise ValueError(f"Invalid interval format: {interval}")
            start, end = interval
            # Check interval length
            if end - start + 1 < 1:
                raise ValueError(f"Interval too short: {interval}")
            if end - start + 1 > 10:
                raise ValueError(f"Interval too long: {interval}")
            validated.append((start, end))
        return validated

    def interpolate(self, n: int, f: vs.VideoFrame) -> vs.VideoNode:
        """Main interpolation function called for each frame.
        
        Args:
            n: Frame number being processed
            f: Frame properties (unused)
            
        Returns:
            Original frame if outside interval, interpolated frame if inside interval
        """
        for start, end in self.intervals:
            # If frame is within a replacement interval, interpolate it
            if start <= n and n <= end:
                before = start - 1  # Frame before interval
                after = end + 1  # Frame after interval
                # Validate surrounding frames exist
                if before < 0 or after >= self.clip.num_frames:
                    raise ValueError(f"Cannot interpolate: invalid surrounding frames for interval [{start}, {end}]")
                # Interpolate between the surrounding frames
                return self.interpolate_between_frames(before, after, n - before, end - start + 1)
        # Return original frame if not in any interval
        return self.clip[n]

    def interpolate_between_frames(self, start: int, end: int, index: int, num: int) -> vs.VideoNode:
        """Create interpolation between two frames and cache the result.
        
        Args:
            start: First frame number to interpolate from
            end: Second frame number to interpolate to
            index: Which interpolated frame to return
            num: Total number of frames to interpolate between start and end
            
        Returns:
            The requested interpolated frame, with the frame properties of the frame it replaces
        """
        cache = self.cache
        if cache is None or cache[1] != start or cache[2] != end:
            clip = self.clip[start] + self.clip[end]
            clip = clip.std.AssumeFPS(fpsnum=1, fpsden=1)
            if self.method.lower() in ('svp', 'svp_gpu'):
                smooth = self.interpolateWithSVP(clip, num+1)  # Note: num+1
            elif self.method.lower() == 'rife':
                smooth = self.interpolateWithRIFE(clip, num+1)  # Note: num+1
            elif self.method.lower() == 'mv':
                smooth = self.interpolateWithMV(clip, num+1)  # Note: num+1
            else:
                raise ValueError(f"Unsupported method: {self.method}")
            
            if self.debug:
                smooth = core.text.Text(smooth, f"{self.method} {start}", alignment=8)
            
            cache = (smooth, start, end)
            self.cache = cache
        
        # Return the correct interpolated frame
        return core.std.CopyFrameProps(cache[0][index], self.clip[start + index])

    def interpolateWithSVP(self, clip: vs.VideoNode, num: int) -> vs.VideoNode:
        """Interpolate frames using SVP (SmoothVideo Project) method.
        
        Args:
            clip: Input clip (should contain exactly 2 frames)
            num: Number of frames to interpolate between the input frames
            
        Returns:
            Clip with interpolated frames
        """
        if clip.format.id != vs.YUV420P8:
            raise ValueError("SVP requires YUV420P8 format")
        super = core.svp1.Super(clip, f"{{gpu:{1 if self.method.lower() == 'svp_gpu' else 0}}}")
        vectors = core.svp1.Analyse(super["clip"], super["data"], clip, "{}")
        return core.svp2.SmoothFps(
            clip, super["clip"], super["data"], vectors["clip"], vectors["data"],
            f"{{rate:{{num:{num},den:1,abs:true}}}}"
        )

    def interpolateWithRIFE(self, clip: vs.VideoNode, num: int) -> vs.VideoNode:
        """Interpolate frames using RIFE (Real-Time Intermediate Flow Estimation) method.
        
        Args:
            clip: Input clip (should contain exactly 2 frames)
            num: Number of frames to interpolate between the input frames
            
        Returns:
            Clip with interpolated frames
        """
        if clip.format.id != vs.RGBS:
            raise ValueError("RIFE requires RGBS format")
        return core.rife.RIFE(clip, model=self.rifeModel, factor_num=num, tta=self.rifeTTA, uhd=self.rifeUHD, gpu_id=self.device_index)

    def interpolateWithMV(self, clip: vs.VideoNode, num: int) -> vs.VideoNode:
        """Interpolate frames using motion vectors method.
        
        Args:
            clip: Input clip (should contain exactly 2 frames)
            num: Number of frames to interpolate between the input frames
            
        Returns:
            Clip with interpolated frames
        """
        MV = get_mv(self.tools)
        sup = MV.Super(clip, pel=2, hpad=0, vpad=0, blksize=16, overlap=0)
        bvec = MV.Analyse(sup, blksize=16, isb=True, chroma=True, search=3, searchparam=1)
        fvec = MV.Analyse(sup, blksize=16, isb=False, chroma=True, search=3, searchparam=1)
        return MV.FlowFPS(clip, sup, bvec, fvec, num=num, den=1, mask=2, blend=False)

    @property
    def out(self) -> vs.VideoNode:
        """Property that returns the processed clip with interpolated frames."""
        return core.std.FrameEval(self.clip, self.interpolate, prop_src=self.clip)
