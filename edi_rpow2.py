from __future__ import annotations
from typing import Callable, Mapping, Optional
import vapoursynth as vs
import math

core = vs.core

from helpers import NNEDI3


def edi_rpow2(clip: vs.VideoNode, rfactor: int, correct_shift: str = "fmtconv", edi: Optional[Callable[..., vs.VideoNode]] = None) -> vs.VideoNode:
    """
    Scales clip by rfactor (power of two) using an EDI function that doubles size.
    edi(clip, field, dh) must perform a 2x vertical upscale.
    """
    if edi is None:
        raise ValueError("edi function must be provided.")

    if not (rfactor != 0 and ((rfactor & (rfactor - 1)) == 0)):
        raise ValueError("rfactor must be a power of two")

    steps = int(math.log2(rfactor))

    if correct_shift not in [None, "fmtconv", "zimg"]:
        raise ValueError('correct_shift must be None, "fmtconv" or "zimg"')

    # Horizontal upscale via transpose
    clip = core.std.Transpose(clip)
    for _ in range(steps):
        clip = edi(clip, field=1, dh=1)
    clip = core.std.Transpose(clip)

    # Vertical upscale
    for _ in range(steps):
        clip = edi(clip, field=1, dh=1)

    if correct_shift in ("fmtconv", "zimg"):
        clip = correct_edi_shift(clip, rfactor=rfactor, plugin=correct_shift)

    return clip


def correct_edi_shift(clip: vs.VideoNode, rfactor: int, plugin: str) -> vs.VideoNode:
    """
    Corrects subpixel shift introduced by NNEDI upscaling, depending on plugin.
    """
    # Every doubling keeps the source lines on top, so the image moves by (rfactor - 1) / 2 pixels per direction.
    shift = -(rfactor - 1) / 2

    if plugin == "fmtconv":
        bits = clip.format.bits_per_sample
        if clip.format.subsampling_h == 0:
            clip = core.fmtc.resample(clip=clip, sx=shift, sy=shift)
        else:
            clip = core.fmtc.resample(clip=clip, sx=shift, sy=shift, planes=[3, 2, 2])
            clip = core.fmtc.resample(clip=clip, sx=shift, sy=shift * 2, planes=[2, 3, 3])
        if bits != 16:
            clip = core.fmtc.bitdepth(clip=clip, bits=bits)

    elif plugin == "zimg":
        if clip.format.subsampling_h == 0:
            clip = core.z.Subresize(
                clip=clip,
                resample_filter="spline36",
                width=clip.width,
                height=clip.height,
                shift_w=shift,
                shift_h=shift
            )
        else:
            Y = core.std.ShufflePlanes(clips=clip, planes=0, colorfamily=vs.GRAY)
            U = core.std.ShufflePlanes(clips=clip, planes=1, colorfamily=vs.GRAY)
            V = core.std.ShufflePlanes(clips=clip, planes=2, colorfamily=vs.GRAY)

            Y = core.z.Subresize(Y, "spline36", clip.width, clip.height, shift_w=shift,     shift_h=shift)
            U = core.z.Subresize(U, "spline36", clip.width, clip.height, shift_w=shift / 2, shift_h=shift)
            V = core.z.Subresize(V, "spline36", clip.width, clip.height, shift_w=shift / 2, shift_h=shift)

            clip = core.std.ShufflePlanes([Y, U, V], planes=[0, 0, 0], colorfamily=vs.YUV)

    return clip


def nnedi3_rpow2(clip: vs.VideoNode, rfactor: int, correct_shift: str = "fmtconv",
                 nsize: int = 0, nns: int = 3, qual: Optional[int] = None, etype: Optional[int] = None,
                 pscrn: Optional[int] = None, opt: Optional[bool] = None,
                 int16_prescreener: Optional[bool] = None, int16_predictor: Optional[bool] = None, exp: Optional[int] = None, device: Optional[int] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Scales using nnedi3 or znedi3 if available; tools['nnedi3'] picks the implementation.
    """

    def edi_func(c: vs.VideoNode, field: int, dh: bool) -> vs.VideoNode:
        return NNEDI3(
            c, field=field, dh=dh, gpu=False, device=device, nsize=nsize, nns=nns,
            qual=qual, etype=etype, pscrn=pscrn, opt=opt,
            int16_prescreener=int16_prescreener,
            int16_predictor=int16_predictor, exp=exp, tools=tools
        )

    return edi_rpow2(clip, rfactor, correct_shift, edi_func)


def nnedi3cl_rpow2(clip: vs.VideoNode, rfactor: int, correct_shift: str = "fmtconv",
                   nsize: int = 0, nns: int = 3, qual: Optional[int] = None, etype: Optional[int] = None, pscrn: Optional[int] = None, device: Optional[int] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """
    Kept for callers that ask for the GPU variant by name. Which implementation actually runs is
    decided by NNEDI3() from whatever is loaded; this only says that a GPU one is preferred.
    """

    def edi_func(c: vs.VideoNode, field: int, dh: bool) -> vs.VideoNode:
        return NNEDI3(
            c, field=field, dh=dh, gpu=True, device=device,
            nsize=nsize, nns=nns, qual=qual,
            etype=etype, pscrn=pscrn, tools=tools
        )

    return edi_rpow2(clip, rfactor, correct_shift, edi_func)
