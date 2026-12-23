# Filter flowcharts

How the filters in this repository work, step by step. The charts are drawn by hand and show the way the clip takes, not every default value and argument check.

| Page | Functions |
|---|---|
| [RemoveDirt](RemoveDirt.md) | `removeDirt.RemoveDirt`, `removeDirt.RemoveDirtMC` |
| [TemporalDegrain](TemporalDegrain.md) | `degrain.TemporalDegrain` |
| [TemporalDegrain2](TemporalDegrain2.md) | `degrain.TemporalDegrain2` |
| [SMDegrain](SMDegrain.md) | `smdegrain.SMDegrain` |
| [MCTemporalDenoise](MCTemporalDenoise.md) | `denoise.MCTemporalDenoise` |
| [LSFmod](LSFmod.md) | `sharpen.LSFmod` |
| [HybridFuPP](HybridFuPP.md) | `fupp.HybridFuPP` |
| [GradFun3](GradFun3.md) | `deband.GradFun3` |
| [InpaintDelogo](InpaintDelogo.md) | `inpaintdelogo.InpaintDelogo`, `inpaintdelogo.TrackLogo` |
| [FrameRateConverter](FrameRateConverter.md) | `FrameRateConverter.FrameRateConverter` |
| [sRestoreMUVs](sRestoreMUVs.md) | `srestore.sRestoreMUVs` |
| [SpotLess](SpotLess.md) | `SpotLess.SpotLess` |
| [mClean](mClean.md) | `denoise.mClean` |
| [BM3D](BM3D.md) | `denoise.BM3D` |
| [HQDeringmod](HQDeringmod.md) | `dering.HQDeringmod` |
| [Overlay](Overlay.md) | `misc.Overlay` |
| [FineDehalo](FineDehalo.md) | `dehalo.FineDehalo`, `dehalo.FineDehalo_contrasharp` |
| [SRFComb2](SRFComb2.md) | `derainbow.SRFComb2` |
| [InterFrameCustom](InterFrameCustom.md) | `interframe.InterFrameCustom`, `interframe.InterFrame` |
| [resample_hq](resample_hq.md) | `resamplehq.resample_hq` |
| [RGBColor](RGBColor.md) | `RGBColor.RGBColor` |
| [classic](classic.md) (temporalfix) | `vs_temporalfix_classic.classic` |
| [deblendS](deblendS.md) | `deblendS.deblendS` |
| [FineSharp](FineSharp.md) | `sharpen.FineSharp` |
| [SmoothLevels](SmoothLevels.md) | `color.SmoothLevels` |
| [Stab](Stab.md) | `stabilize.Stab` |
| [model](model.md) (temporalfix) | `vs_temporalfix_mlrt.model` |
| [undistort](undistort.md) | `vs_undistort_mlrt.undistort` |
| [santiag](santiag.md) | `antiAliasing.santiag` |
| [STPresso](STPresso.md) | `degrain.STPresso` |
| [mcdegrainsharp](mcdegrainsharp.md) | `degrain.mcdegrainsharp` |
| [BlindDeHalo3](BlindDeHalo3.md) | `dehalo.BlindDeHalo3` |
| [Deblock_QED](Deblock_QED.md) | `deblock.Deblock_QED` |
| [average](average.md) (colorfix) | `vs_colorfix.average` |
| [color_range_mask](color_range_mask.md) | `masked.color_range_mask` |
| [DFTTest](DFTTest.md) | `helpers.DFTTest`, `dfttest2.DFTTest` |
| [QTGMC](QTGMC.md) | `qtgmc.QTGMC` and its helper functions |

## Reading the charts

- Rounded boxes are the input and output, rectangles are steps, diamonds are decisions.
- A name in parentheses, such as `(mv)`, is a tool family: the `tools` argument decides which plugin does the work.
- "Tool families" at the top of a page lists every family the functions can reach, including those used by the helpers they call.

## Checking the charts

`python docs/flow/check_flow.py` needs no VapourSynth and changes nothing. It reports

- functions, parameters or tool families on a page that the code does not have, and families the page does not list,
- links to undefined boxes,
- pages missing in the table above,
- functions whose code changed since the chart was last reviewed.

After reviewing a chart against the changed code, run it with `--reviewed PAGE` (for example `--reviewed QTGMC`) to store the new state.
