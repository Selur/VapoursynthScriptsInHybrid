# SRFComb2

Covers: `derainbow.SRFComb2`

Tool families: `bilateral`, `boxblur`, `expr`, `fft3d`, `median`, `mv`, `rg`, `temporalsoften`, `warp`

Reduces dot crawl in the luma (`dedot`) and rainbows in the chroma (`derainbow`). The result is only used where a mask finds comb patterns. 8 bit YUV only.

## Overview

```mermaid
flowchart TD
  C(["clip"]) --> F["SeparateFields, unless progressive"]
  F --> SP["1. Spatially cleaned clip and comb mask"]
  F --> DG["Degrain over one frame per side, thsad and thsadc (mv)"]
  SP -- "for the motion search" --> DG
  DG --> MM["Motion mask, calmed over time and widened (mv, temporalsoften, expr)"]
  SP --> CS["ContraSharpening, if dedot and contrasharp (median, rg, expr)"]
  DG --> CS
  MM --> ME["Moving areas: cleaned clip; still areas: Degrain result"]
  CS --> ME
  DG --> ME
  ME --> FI["Replace the original only inside the comb mask"]
  F --> FI
  SP -- "comb mask" --> FI
  FI --> WE["Weave the fields, unless progressive"]
  WE --> OUT(["output"])
```

Interlaced clips are searched and averaged separately for even and odd fields. With only one of `dedot` and `derainbow`, the other planes keep the Degrain result in moving areas too.

## 1. Spatial cleaning

```mermaid
flowchart TD
  F(["frames or fields"]) --> LM["Luma mask: areas with colour and fine horizontal and vertical detail, except very bright ones (expr)"]
  F --> L1["Luma: FFT3D (fft3d)"]
  L1 --> PR{"progressive?"}
  PR -- yes --> P1["Add a quarter of the fine detail again (boxblur, expr)"]
  PR -- no --> P2["Mean with a blurred luma (warp)"]
  P1 --> RE["Checkmate, TemporalRepair and Repair against the original (rg)"]
  P2 --> RE
  RE --> M1["Use this luma inside the luma mask"]
  LM --> M1
  F --> M1
  F --> CM["Chroma mask: stronger fine detail in areas that are not bright (expr)"]
  M1 --> C1["Chroma: FFT3D inside the chroma mask (fft3d)"]
  CM --> C1
  C1 --> C2["Bilateral on both chroma planes (bilateral)"]
  C2 --> C3["Warp sharpening of the chroma (warp)"]
  C3 --> O1(["cleaned clip"])
  LM --> O2(["comb mask: luma and chroma mask"])
  CM --> O2
```

With `pal` the luma mask grows in all directions around coloured areas, otherwise only horizontally.
