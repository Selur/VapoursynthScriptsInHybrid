from __future__ import annotations
from typing import Mapping, Optional
import vapoursynth as vs

from helpers import NNEDI3
from edi_rpow2 import edi_rpow2


def nnedi3_rpow2(clip: vs.VideoNode, rfactor: int = 2, width: Optional[int] = None, height: Optional[int] = None, correct_shift: bool = True,
                 kernel: str = "spline36", nsize: int = 0, nns: int = 3, qual: Optional[int] = None, etype: Optional[int] = None, pscrn: Optional[int] = None,
                 opt: bool = True, int16_prescreener: Optional[bool] = None, int16_predictor: Optional[bool] = None, exp: Optional[int] = None, tools: Optional[Mapping[str, str]] = None) -> vs.VideoNode:
    """nnedi3_rpow2 is for enlarging images by powers of 2.

    Args:
        rfactor (int): Image enlargement factor.
            Must be a power of 2 in the range [2 to 1024].
        correct_shift (bool): If False, the shift is not corrected.
            The correction is accomplished by using the subpixel
            cropping capability of fmtc's resizers.
        width (int): If correcting the image center shift by using the
            "correct_shift" parameter, width/height allow you to set a
            new output resolution.
        kernel (string): Sets the resizer used for correcting the image
            center shift that nnedi3_rpow2 introduces. This can be any of
            fmtc kernels, such as "cubic", "spline36", etc.
            spline36 is the default one.
        nnedi3_args (mixed): For help with nnedi3 args
            refert to nnedi3 documentation.
        tools (mapping): tools['nnedi3'] picks the nnedi3 implementation.
    """
    core = vs.core

    if rfactor < 2 or rfactor > 1024:
        raise ValueError("nnedi3_rpow2: rfactor must be between 2 and 1024")
    if rfactor & (rfactor - 1):
        raise ValueError("nnedi3_rpow2: rfactor must be a power of 2")
    if correct_shift and not hasattr(core, 'fmtc'):
        raise RuntimeError("nnedi3_rpow2: fmtconv plugin is required")

    def edi(c: vs.VideoNode, field: int, dh: bool) -> vs.VideoNode:
        return NNEDI3(c, field=field, dh=dh, nsize=nsize, nns=nns, qual=qual, etype=etype,
                      pscrn=pscrn, opt=opt, int16_prescreener=int16_prescreener,
                      int16_predictor=int16_predictor, exp=exp, tools=tools)

    last = edi_rpow2(clip, rfactor, None, edi)

    if correct_shift:
        # Same shifts as edi_rpow2.correct_edi_shift, with the target size and kernel in one pass.
        shift = -(rfactor - 1) / 2
        cshift = shift * (1 << last.format.subsampling_h)
        vshift = [shift, cshift, cshift] if last.format.subsampling_h else shift
        last = core.fmtc.resample(last, w=width or last.width, h=height or last.height, kernel=kernel, sx=shift, sy=vshift)
        if last.format.id != clip.format.id:
            last = core.fmtc.bitdepth(last, bits=clip.format.bits_per_sample)

    return last
