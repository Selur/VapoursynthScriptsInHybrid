# QTGMC

Covers: `qtgmc.QTGMC`, `qtgmc.QTGMC_Interpolate`, `qtgmc.QTGMC_KeepOnlyBobShimmerFixes`, `qtgmc.QTGMC_Generate2ndFieldNoise`, `qtgmc.QTGMC_MakeLossless`, `qtgmc.QTGMC_ApplySourceMatch`

Tool families: `dfttest`, `eedi3`, `expr`, `fft3d`, `grain`, `median`, `mv`, `nlmeans`, `nnedi3`, `rg`, `scd`

`Preset`, `NoisePreset`, `MatchPreset` and `Tuning` only choose defaults for the parameters named in the charts.

## Overview

```mermaid
flowchart TD
  IN(["Input"]) --> PAD["Border: pad 4 lines at top and bottom, each field on its own"]
  PAD --> MA["1. Motion analysis: search clip and vectors"]
  PAD --> NO["2. Noise processing, if NoiseProcess > 0"]
  MA --> NO
  NO -- "denoised or original clip" --> ED["3. Interpolation"]
  MA --> BA["4. Basic output: smoothing over TR1, repair, source match"]
  ED --> BA
  BA --> SH["5. Resharpening and limiting"]
  SH --> FI["6. Final smoothing over TR2, repair, limiting"]
  MA --> FI
  NO -- "extracted noise" --> FI
  FI --> PO["7. Post-processing: motion blur, frame rate, crop"]
  PO --> OUT(["output"])
```

## 1. Motion analysis

```mermaid
flowchart TD
  C(["padded clip"]) --> IT{"InputType"}
  IT -- "0" --> B0["Bob"]
  IT -- "1" --> B1["unchanged"]
  IT -- "2, 3" --> B2["vertical blur 1 2 1"]
  B0 --> BB["bobbed"]
  B1 --> BB
  B2 --> BB
  BB --> T0["Binomial smoothing over TR0 frames removes the bob shimmer, not across scene changes (scd)"]
  T0 --> R0{"Rep0 > 0?"}
  R0 -- yes --> K0["QTGMC_KeepOnlyBobShimmerFixes against bobbed"]
  R0 -- no --> PP{"SrchClipPP"}
  K0 --> PP
  PP -- "0" --> DL["DitherLumaRebuild: brighten dark areas, Str and Amp"]
  PP -- "1" --> P1["Blur at half size"]
  PP -- "2" --> P2["Gauss blur"]
  PP -- "3" --> P3["Gauss blur, limited around the unblurred clip (expr)"]
  P1 --> DL
  P2 --> DL
  P3 --> DL
  DL --> FM["8 bit, if FastMA and more than 8 bit"]
  FM --> SC(["srchClip"])
  SC --> SU["Super (mv)"]
  SU --> AN["Analyse in both directions, up to maxTR frames (mv)"]
  AN --> RM["Recalculate with half the block size, if RefineMotion (mv)"]
  RM --> VE(["vectors bVec1 to bVec3, fVec1 to fVec3"])
```

With `PrevGlobals="Reuse"` the search clip and vectors of an earlier call are used where they exist. `maxTR` is the largest radius any later step needs, at least `ForceTR`.

## 2. Noise processing

Skipped with `NoiseProcess=0`.

```mermaid
flowchart TD
  C(["padded clip"]) --> FU["Full frames: Bob for InputType 0, otherwise unchanged"]
  FU --> MC{"DenoiseMC and NoiseTR > 0?"}
  MC -- yes --> CO["Compensate the neighbours and interleave them (mv)"]
  MC -- no --> DE{"Denoiser"}
  CO --> DE
  DE -- bm3d --> D1["bm3d plugin, basic and final estimate"]
  DE -- dfttest --> D2["DFTTest (dfttest)"]
  DE -- "knlm, knlmeanscl, nlm_cuda, nlm_ispc" --> D3["NLMeans (nlmeans)"]
  DE -- "anything else" --> D4["FFT3D (fft3d)"]
  D1 --> DN["denoised: keep the current frame, weave fields again for InputType 0"]
  D2 --> DN
  D3 --> DN
  D4 --> DN
  DN --> NP{"NoiseProcess"}
  NP -- "1" --> I1(["innerClip: denoised"])
  NP -- "2" --> I2(["innerClip: original, the later smoothing denoises it"])
  DN --> RE{"GrainRestore + NoiseRestore > 0?"}
  C --> RE
  RE -- no --> NN(["no noise kept"])
  RE -- yes --> DI["Noise = clip minus denoised"]
  DI --> IP{"InputType 0?"}
  IP -- no --> ST{"StabilizeNoise?"}
  IP -- yes --> ND{"NoiseDeint"}
  ND -- bob --> N1["Bob"]
  ND -- generate --> N2["QTGMC_Generate2ndFieldNoise: new noise lines from local minimum, maximum and random grain (grain, expr)"]
  ND -- "anything else" --> N3["DoubleWeave"]
  N1 --> ST
  N2 --> ST
  N3 --> ST
  ST -- yes --> SM["Mix with the motion-compensated noise (mv, expr)"]
  ST -- no --> FN(["finalNoise"])
  SM --> FN
```

## 3. Interpolation

```mermaid
flowchart TD
  C(["innerClip"]) --> IT{"InputType 2 or 3?"}
  IT -- yes --> RW["Drop half of the fields and weave the rest"]
  IT -- no --> EX{"EdiExt given?"}
  RW --> EX
  EX -- yes --> E0["Use EdiExt"]
  EX -- no --> I1{"InputType 1?"}
  I1 -- yes --> PA["Clip passes unchanged"]
  I1 -- no --> EM{"EdiMode"}
  EM -- nnedi3 --> M1["NNEDI3 (nnedi3)"]
  EM -- "eedi3+nnedi3" --> M2["EEDI3 guided by NNEDI3 (eedi3, nnedi3)"]
  EM -- eedi3 --> M3["EEDI3 (eedi3)"]
  EM -- bwdif --> M4["Bwdif"]
  EM -- "anything else" --> M5["bobbed clip from the motion analysis"]
  M1 --> CE["Chroma from ChromaEdi, if set: nnedi3, bwdif or bob"]
  M2 --> CE
  M3 --> CE
  M4 --> CE
  M5 --> CE
  E0 --> BL{"InputType 2 or 3?"}
  PA --> BL
  CE --> BL
  BL -- no --> ED(["edi"])
  BL -- yes --> PS{"ProgSADMask > 0?"}
  PS -- yes --> MM["Interpolated luma only where the motion mask is high, the rest from innerClip (mv)"]
  PS -- no --> LU["Interpolated luma, chroma from innerClip"]
  MM --> ED
  LU --> ED
```

## 4. Basic output

```mermaid
flowchart TD
  ED(["edi"]) --> T1["Motion-compensated binomial smoothing over TR1 frames, ThSAD1 (mv)"]
  VE(["vectors"]) --> T1
  T1 --> R1{"Rep1 > 0?"}
  R1 -- yes --> K1["QTGMC_KeepOnlyBobShimmerFixes against edi"]
  R1 -- no --> SM{"SourceMatch > 0?"}
  K1 --> SM
  SM -- yes --> AS["QTGMC_ApplySourceMatch, see below"]
  SM -- no --> L2{"Lossless >= 2?"}
  AS --> L2
  L2 -- yes --> ML["QTGMC_MakeLossless: insert the source fields, clean the combing (rg, expr)"]
  L2 -- no --> OUT(["lossed1"])
  ML --> OUT
```

### Source match

```mermaid
flowchart TD
  D(["smoothed clip"]) --> E1["Shift the source by its difference to the smoothed clip (expr)"]
  S(["Source"]) --> E1
  E1 --> I1["QTGMC_Interpolate with MatchEdi, then smooth over MatchTR1 (mv)"]
  I1 --> Q1{"SourceMatch >= 2?"}
  Q1 -- no --> O1(["match1"])
  Q1 -- yes --> EN["Sharpen by MatchEnhance (expr)"]
  EN --> DI["Difference to the source"]
  S --> DI
  DI --> I2["QTGMC_Interpolate with MatchEdi2, then smooth over MatchTR2 (mv)"]
  I2 --> Q2{"SourceMatch >= 3?"}
  Q2 -- yes --> E3["Correct the error of that smoothing and smooth again (expr, mv)"]
  Q2 -- no --> AD["Add the difference to the sharpened clip"]
  E3 --> AD
  EN --> AD
  AD --> O2(["refined match"])
```

## 5. Resharpening and limiting

```mermaid
flowchart TD
  IN(["lossed1"]) --> SM{"SMode"}
  SM -- "0" --> TH["Thin widened horizontal lines, if SVThin > 0 (rg, expr)"]
  SM -- "1" --> S1["Add the difference to a 3x3 blur (expr)"]
  SM -- "2" --> S2["The same with the blurred average of vertical minimum and maximum (expr)"]
  S1 --> TH
  S2 --> TH
  TH --> B1["Subtract the blurred sharpening, if Sbb is 1 or 3"]
  B1 --> SL{"SLMode"}
  SL -- "1" --> L1["Spatial limit: Repair against edi (rg)"]
  SL -- "2" --> L2["Temporal limit: clamp to minimum and maximum of the compensated neighbours of edi, SOvs (mv, expr)"]
  SL -- "0, 3, 4" --> B2["Subtract the blurred sharpening, if Sbb is 2 or 3"]
  L1 --> B2
  L2 --> B2
  B2 --> OUT(["backBlend2"])
```

## 6. Final smoothing

```mermaid
flowchart TD
  IN(["backBlend2"]) --> G["Add finalNoise times GrainRestore (expr)"]
  N(["finalNoise"]) --> G
  G --> T2["Degrain over TR2 frames, ThSAD2 (mv)"]
  V(["vectors"]) --> T2
  T2 --> R2{"Rep2 > 0?"}
  R2 -- yes --> K2["QTGMC_KeepOnlyBobShimmerFixes against edi"]
  R2 -- no --> SL{"SLMode"}
  K2 --> SL
  SL -- "3" --> L3["Spatial limit: Repair against edi (rg)"]
  SL -- "4" --> L4["Temporal limit: clamp as in step 5 (expr)"]
  SL -- "0, 1, 2" --> LO{"Lossless = 1?"}
  L3 --> LO
  L4 --> LO
  LO -- yes --> ML["QTGMC_MakeLossless (rg, expr)"]
  LO -- no --> NR["Add finalNoise times NoiseRestore (expr)"]
  ML --> NR
  N --> NR
  NR --> OUT(["addNoise2"])
```

## 7. Post-processing

```mermaid
flowchart TD
  IN(["addNoise2"]) --> SB{"ShutterBlur > 0?"}
  SB -- yes --> RV["Finer vectors by Recalculate, if ShutterBlur > 1 (mv)"]
  RV --> FB["FlowBlur from ShutterAngleSrc to ShutterAngleOut (mv)"]
  FB --> LI["Only where the motion mask is high, if SBlurLimit > 0 (mv)"]
  SB -- no --> SN{"ShowNoise > 0?"}
  LI --> SN
  SN -- no --> FP["Keep every FPSDivisor-th frame"]
  SN -- yes --> NO["finalNoise with amplified contrast instead of the picture (expr)"]
  NO --> FP
  FP --> CR["Crop the padding, if Border"]
  CR --> PR["Mark as progressive"]
  PR --> TX["Print the parameters, if ShowSettings"]
  TX --> OUT(["output"])
```

## QTGMC_KeepOnlyBobShimmerFixes

Used by `Rep0`, `Rep1` and `Rep2`. Smoothing should only change thin horizontal lines, everything thicker is motion blur and goes back to the reference.

```mermaid
flowchart TD
  R(["Ref"]) --> D["Difference Ref minus Input"]
  I(["Input"]) --> D
  D --> P["Positive areas: shrink vertically, then grow again; the distance comes from Rep (median)"]
  D --> N["Negative areas: the same the other way round (median)"]
  P --> E["Only the differences that survived, the thick ones (expr)"]
  N --> E
  D --> E
  E --> M["Add them to Input"]
  I --> M
  M --> O(["output"])
```
