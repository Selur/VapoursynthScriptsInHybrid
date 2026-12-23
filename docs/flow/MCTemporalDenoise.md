# MCTemporalDenoise

Covers: `denoise.MCTemporalDenoise`

Tool families: `dctfilter`, `dfttest`, `edgemasks`, `expr`, `fft3d`, `limiter`, `median`, `mv`, `rg`, `scd`, `ttempsmooth`

`settings` ("very low" to "very high") only chooses defaults for the parameters named in the charts.

## Overview

```mermaid
flowchart TD
  IN(["i"]) --> PA["Pad the borders to whole blocks"]
  PA --> PF["1. Prefilter p"]
  PF --> PD["pD: what the prefilter removed"]
  PA --> PD
  PF --> DL["DitherLumaRebuild (expr)"]
  DL --> VE["Analyse in both directions, 1 to radius frames; Recalculate, if refine (mv)"]
  PA --> DB{"deblock?"}
  DB -- no --> S1["2. First pass: temporal smoothing with thSAD"]
  DB -- yes --> QE{"useQED?"}
  QE -- yes --> Q1["Deblock_QED with quant1 and quant2"]
  QE -- no --> Q2["Deblock with their mean"]
  Q1 --> S1
  Q2 --> S1
  VE --> S1
  S1 --> L1["3. Limit the change, limit"]
  PD --> L1
  L1 --> TP{"twopass?"}
  TP -- yes --> S2["2. Second pass: temporal smoothing with thSAD2"]
  VE --> S2
  S2 --> L2["3. Limit the change, limit2"]
  PD --> L2
  TP -- no --> PO["FFT3D with strength post, if post > 0 (fft3d)"]
  L2 --> PO
  PO --> CL["4. Edge cleaning and stabilizing"]
  CL --> CR["Crop the padding"]
  CR --> OUT(["output"])
```

## 1. Prefilter

```mermaid
flowchart TD
  IN(["padded clip"]) --> P{"p given?"}
  P -- yes --> P0["Use p, padded the same way"]
  P -- no --> M{"pfMode"}
  M -- "-1" --> M0["No prefilter"]
  M -- "0" --> M1["FFT3D with sigma (fft3d)"]
  M -- "1, 2" --> M2["MinBlur with this radius (median, rg, expr)"]
  M -- "3 (default)" --> M3["DFTTest (dfttest)"]
  P0 --> OUT(["p"])
  M0 --> OUT
  M1 --> OUT
  M2 --> OUT
  M3 --> OUT
```

## 2. Temporal smoothing

Both passes use the same vectors.

```mermaid
flowchart TD
  IN(["clip of this pass"]) --> T{"useTTmpSm?"}
  VE(["vectors"]) --> T
  T -- no --> D["Degrain over radius frames; from radius 4 on in two halves that are merged (mv)"]
  T -- yes --> C["Compensate all neighbours and interleave them (mv)"]
  C --> SC["SCDetect: mark scene changes (scd)"]
  SC --> TT["TTempSmooth over the window (ttempsmooth)"]
  TT --> SE["Keep the middle frame of each window"]
  D --> OUT(["sm"])
  SE --> OUT
```

## 3. Limiting the change

Always measured against the padded input, not against the result of the first pass.

```mermaid
flowchart TD
  SM(["sm"]) --> L{"limit, in the second pass limit2"}
  I(["padded clip"]) --> L
  L -- "-1" --> A["Per pixel at most what the prefilter removed, pD (expr)"]
  L -- "0" --> B["No limit"]
  L -- "> 0" --> C["At most this far from the input (expr)"]
  A --> OUT(["smL"])
  B --> OUT
  C --> OUT
```

## 4. Edge cleaning and stabilizing

```mermaid
flowchart TD
  IN(["smP"]) --> E{"edgeclean?"}
  E -- yes --> EM["Ring around the edges: Prewitt grown by ECrad minus the edges, only above ECthr (edgemasks, expr)"]
  EM --> DH["In the mask: DeHalo_alpha of a DFTTest result (dfttest)"]
  E -- no --> S{"stabilize?"}
  DH --> S
  S -- yes --> TT["TTempSmooth with maxr and TTstr (ttempsmooth, scd)"]
  TT --> EK["Edges keep the clip from before, mask from Prewitt (edgemasks, median)"]
  S -- no --> OUT(["output"])
  EK --> OUT
```
