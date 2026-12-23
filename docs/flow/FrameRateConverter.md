# FrameRateConverter

Covers: `FrameRateConverter.FrameRateConverter`

Tool families: `expr`, `mv`

Interpolates new frames along motion vectors. Where the vectors are unreliable, a blended (or RIFE) version takes over. `preset` only chooses defaults and which of the steps marked with it run.

## Overview

```mermaid
flowchart TD
  C(["C"]) --> BS["BSoft: ConvertFpsLimit, blended frames"]
  C --> BH["BHard: ChangeFPS, repeated frames"]
  C --> RI{"rife > 0?"}
  RI -- yes --> RB["B: RIFE, rife times, then ConvertFpsLimit"]
  RI -- no --> RC["B is BSoft"]
  C --> V["1. Vectors, interpolation Flow and artifact mask EM"]
  V --> M1["Merge: B instead of Flow where EM is above maskThr"]
  RB --> M1
  RC --> M1
  C --> ST["Stripe mask from the picture, if stp"]
  ST --> M2["Merge: B in stripe patterns"]
  RB --> M2
  RC --> M2
  M1 --> M2
  M2 --> SK["2. Replace whole frames: blendOver and skipOver"]
  V --> SK
  BS --> SK
  BH --> SK
  SK --> FD{"Frame rate exactly doubled?"}
  FD -- yes --> IL["Interleave with the original frames, only every second one is new"]
  FD -- no --> OUT(["output"])
  C --> IL
  IL --> OUT
```

This is `output="auto"`. The other values show an intermediate result: `flow`, `none` (B), `raw`, `mask`, `skip`, `diff`, `stripe`, and `over` with the masks drawn over Flow.

## 1. Vectors, interpolation and mask

```mermaid
flowchart TD
  P(["prefilter, else C"]) --> SU["Super (mv)"]
  SU --> AN["Analyse in both directions with dct (mv)"]
  AN --> RE["Recalculate with half the block size and dctRe, unless preset is faster (mv)"]
  RE --> FL["FlowFPS: Flow at the new frame rate (mv)"]
  RE --> SA["Mask of the block difference, both directions (mv)"]
  SA --> OC["Lighten with the occlusion mask, if maskOcc > 0 (mv)"]
  FL --> SL{"preset slower or slowest?"}
  OC --> SL
  SL -- yes --> S2["The same again with another dct: Flow2 and EM2 (mv)"]
  S2 --> DI["EMdiff: areas where the second mask is clearly darker (expr)"]
  DI --> ME["Take Flow2 and EM2 there"]
  SL -- no --> OUT(["Flow and EM"])
  ME --> OUT
```

Before merging, EM is reduced to blocks, compared with `maskThr` and softened. Both thresholds are adapted to the block size.

## 2. Whole frames

The skip mask is EM compared with `skipThr`, its mean says how much of the frame is unreliable.

```mermaid
flowchart TD
  F(["merged frame"]) --> A{"Mean of the skip mask"}
  A -- "below blendOver" --> K["Keep the merged frame"]
  A -- "from blendOver on" --> B["Blended frame, BSoft"]
  A -- "from skipOver on" --> D["Repeated frame, BHard"]
  K --> OUT(["output frame"])
  B --> OUT
  D --> OUT
```

With `blendOver=0` no frame is replaced. With `skipOver=0` B is used from `blendOver` on.
