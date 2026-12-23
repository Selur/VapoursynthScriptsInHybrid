# GradFun3

Covers: `deband.GradFun3`

Tool families: `bilateral`, `boxblur`, `dfttest`, `expr`, `rg`

Smooths flat gradients in 16 bit, keeps edges and details through a mask and dithers back.

## Overview

```mermaid
flowchart TD
  I(["src"]) --> B16["To 16 bit"]
  B16 --> CH{"thrc, radiusc or elastc differ from the luma values?"}
  CH -- no --> S1["1. Smooth all planes together"]
  CH -- yes --> S2["1. Smooth luma and chroma separately"]
  S1 --> MK{"mask > 0?"}
  S2 --> MK
  MK -- no --> DI["Dither to bits: mode, ampo, ampn, pat, dyn, staticnoise"]
  MK -- yes --> RM["Detail mask from the 8 bit luma: local range within radius mask, threshold thr_det (expr)"]
  RM --> CL["Clean and soften the mask (rg)"]
  CL --> MM["Details keep the 16 bit source"]
  B16 --> MM
  MM --> DI
  DI --> OUT(["output"])
  CL --> DB(["debug: the mask instead of the picture"])
```

With `bits=16` nothing is dithered.

## 1. Smoothing

```mermaid
flowchart TD
  I(["16 bit clip"]) --> S{"smode"}
  S -- "0" --> A0["SmoothGrad three times: two thirds of radius, then twice the full one, thr falls (boxblur, expr)"]
  S -- "1" --> A1["DFTTest, sigma grows with the square of thr (dfttest)"]
  S -- "2 (default)" --> A2["Bilateral (bilateral)"]
  S -- "3" --> A3["Two box blurs (boxblur)"]
  S -- "4" --> A4["DFTTest, sigma grows linearly with thr (dfttest)"]
  S -- "5" --> A5["Bilateral on the GPU (bilateral)"]
  A1 --> L["LimitFilter: small changes stay, from thr on they fade out, from thr times elast on the source stays (expr)"]
  A2 --> L
  A3 --> L
  A4 --> L
  A5 --> L
  A0 --> OUT(["smoothed"])
  L --> OUT
```

`SmoothGrad` contains the same limit for each of its passes. For `smode` 3 a lightly smoothed clip is the reference of the limit.
