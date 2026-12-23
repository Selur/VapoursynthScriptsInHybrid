# TemporalDegrain2

Covers: `degrain.TemporalDegrain2`

Tool families: `boxblur`, `dfttest`, `expr`, `fft3d`, `median`, `mv`, `nlmeans`, `rg`, `tcanny`

`grainLevel` and the frame size choose the defaults of the motion search, of `limitSigma` and of the thresholds. `grainLevelSetup` sets `outputStage` to 0 and `degrainTR` to 3.

## Denoising

```mermaid
flowchart TD
  IN(["clip"]) --> PP{"SrchClipPP"}
  PP -- "0" --> S0["Unchanged"]
  PP -- "1" --> S1["Blur at half size"]
  PP -- "2" --> S2["Gauss blur, else box blur (tcanny, boxblur)"]
  PP -- "3" --> S3["The same, limited around the clip (expr)"]
  S0 --> DL["DitherLumaRebuild (expr)"]
  S1 --> DL
  S2 --> DL
  S3 --> DL
  DL --> AN["AnalyseMany in both directions, up to the larger of degrainTR and postTR; Recalculate, if rec (mv)"]
  IN --> FF["FFT3D with limitSigma: spatD, what a mild denoiser removes (fft3d)"]
  AN --> N1["First pass: Degrain over degrainTR frames, thSAD1 (mv)"]
  IN --> N1
  N1 --> LI["Remove at most as much as spatD, per pixel, luma only (expr)"]
  FF --> LI
  LI --> X(["NR1x, output with outputStage 0"])
  X --> N2["Second pass: Degrain with the same vectors, thSAD2 (mv)"]
  AN --> N2
  N2 --> Y(["NR2, output with outputStage 1"])
```

With `degrainTR=0` both passes are skipped and the clip goes on unchanged.

## Post-processing

```mermaid
flowchart TD
  Y(["NR2"]) --> T{"postTR > 0?"}
  T -- yes --> C["Compensate postTR neighbours per side and interleave them (mv)"]
  T -- no --> F{"postFFT"}
  C --> F
  F -- "0" --> F0["RemoveGrain mode 1 (rg)"]
  F -- "1, 2" --> F1["FFT3D with postSigma; 2 prefers the original FFT3DFilter (fft3d)"]
  F -- "3" --> F3["DFTTest with postSigma (dfttest)"]
  F -- "4" --> F4["NLMeans with postSigma (nlmeans)"]
  F0 --> M["Keep the middle frame of each window"]
  F1 --> M
  F3 --> M
  F4 --> M
  M --> CS["ContraSharpening against the clip, radius 3 with extraSharp (median, rg, expr)"]
  IN(["clip"]) --> CS
  CS --> MX["Mix in postMix percent of the clip (expr)"]
  IN --> MX
  MX --> OUT(["output with outputStage 2, the default"])
```

With `postFFT=0` there is no window, `postTR` is 0 then.
