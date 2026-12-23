# SMDegrain

Covers: `smdegrain.SMDegrain`, `smdegrain.get_motion_vectors`

Tool families: `bm3d`, `boxblur`, `dfttest`, `expr`, `median`, `mv`, `nlmeans`, `nnedi3`, `rg`, `scd`

Temporal denoiser: motion vectors come from a prefiltered clip, the averaging works on the input itself.

## Overview

```mermaid
flowchart TD
  IN(["input"]) --> IL["SeparateFields, if interlaced"]
  IL --> PF["1. Prefilter: clip for the motion search"]
  PF --> VE["2. Motion vectors up to tr frames"]
  IL --> SR["Super of the input: source of the neighbour blocks (mv)"]
  IL --> MF["mfilter, if given, replaces the clip to denoise"]
  VE --> DG["Degrain: average along the vectors, thSAD, thSADC, limit, limitc (mv)"]
  SR --> DG
  MF --> DG
  DG --> LF["3. Low Frequency Restore, if LFR is on"]
  VE --> LF
  MF --> LF
  LF --> CO{"contrasharp"}
  CO -- "off" --> WE["Weave the fields, if interlaced"]
  CO -- "True" --> C1["ContraSharpening against CClip or the input (median, rg, expr)"]
  CO -- "number > 0" --> C2["LSFmod with this strength, limited by CClip or the input"]
  C1 --> WE
  C2 --> WE
  WE --> OUT(["output"])
```

Without a value, `contrasharp` is on exactly when `CClip` is given. `Globals=1` skips the prefilter and searches on the input. From `Globals=3` on the input is returned unchanged.

## 1. Prefilter

```mermaid
flowchart TD
  IN(["input or its fields"]) --> P{"prefilter"}
  P -- "a clip" --> P0["Use that clip, split into fields if interlaced"]
  P -- "-1" --> PN["No prefilter"]
  P -- "0 to 2" --> P1["MinBlur with this radius (median, rg, expr)"]
  P -- "3" --> P3["DFTTest, dark areas keep the input (dfttest, expr)"]
  P -- "4" --> P4["KNLMeansCL (nlmeans)"]
  P -- "5" --> P5["BM3D, radius 1 (bm3d)"]
  P -- "6" --> P6["DGDenoise"]
  P0 --> DL["DitherLumaRebuild: full range, dark areas brightened by Str and Amp (expr)"]
  PN --> DL
  P1 --> DL
  P3 --> DL
  P4 --> DL
  P5 --> DL
  P6 --> DL
  DL --> US["Sharpen broad structures by thSAD, if LFR is on (boxblur, expr)"]
  US --> OUT(["pref"])
```

## 2. Motion vectors

```mermaid
flowchart TD
  IN(["pref"]) --> PC{"pel > 1 and subpixel >= 3?"}
  PC -- yes --> NN["Subpixel clip from nnedi3_resample (nnedi3)"]
  PC -- no --> SU["Super (mv)"]
  NN --> SU
  SU --> AN["AnalyseMany: both directions, up to tr frames; with interlaced only fields of the same parity (mv)"]
  AN --> RE["Recalculate, RefineMotion times, each pass with half the block size, down to 4 (mv)"]
  RE --> OUT(["vectors"])
```

## 3. Low Frequency Restore

Puts the low frequencies of the luma back where the vectors are unreliable, against pumping and flicker.

```mermaid
flowchart TD
  DG(["denoised clip"]) --> B1["GaussBlur of the luma, LFR is the cutoff"]
  MF(["clip before denoising"]) --> B2["GaussBlur of the luma, same cutoff"]
  B2 --> DF{"DCTFlicker?"}
  DF -- yes --> TR["Second SMDegrain on the clip before denoising, then TemporalRepair of the low frequencies against it"]
  DF -- no --> RS["Replace the low frequencies, weighted by the mask (expr)"]
  TR --> RS
  VE(["vectors"]) --> MA["Mask: mean block difference over all vectors (mv, expr)"]
  MA --> RS
  B1 --> RS
  DG --> RS
  RS --> OUT(["output"])
```
