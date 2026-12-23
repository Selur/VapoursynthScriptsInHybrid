# LSFmod

Covers: `sharpen.LSFmod`

Tool families: `dfttest`, `expr`, `median`, `mv`, `rg`, `scd`

Sharpens the luma and then limits the result. `defaults` ("old", "slow", "fast") only chooses defaults for the parameters named in the charts.

## Overview

```mermaid
flowchart TD
  IN(["input"]) --> SS["Supersampling by ss_x and ss_y, if above 1; luma only"]
  SS --> SH["1. Sharpening"]
  SH --> LI["2. Limiting"]
  SS --> LI
  LI --> SO["Soften: where a pixel changes more than its neighbourhood, mix in the mean change by soft percent (expr)"]
  SO --> ST["Soothe: pull the change towards its temporal mean, keep percent remain (scd, expr)"]
  ST --> RS["Resize to dest_x and dest_y, chroma from the input"]
  RS --> EM{"edgemode = -1?"}
  EM -- yes --> ED(["edge mask instead of the picture"])
  EM -- no --> SR{"source given?"}
  SR -- no --> OUT(["output"])
  SR -- yes --> CO["Allow at most the difference between input and source: contra-sharpening (rg, expr)"]
  CO --> OUT
```

`soft=0` and `soothe=False` skip their steps.

## 1. Sharpening

```mermaid
flowchart TD
  T(["tmp: supersampled luma"]) --> PB{"preblur"}
  PB -- "-1" --> P0["Unchanged"]
  PB -- "0 to 2" --> P1["MinBlur with this radius (median, rg, expr)"]
  PB -- "3" --> P2["DFTTest, dark areas stay unchanged (dfttest, expr)"]
  P0 --> PR["pre"]
  P1 --> PR
  P2 --> PR
  PR --> LM(["dark_limit and bright_limit: minimum and maximum of the 3 by 3 area"])
  PR --> SM{"Smode"}
  SM -- "1, 2" --> ME{"Smethod"}
  SM -- "3" --> CA["CAS with strength"]
  ME -- "1" --> M1["Blur with kernel"]
  ME -- "2" --> M2["Mean of dark_limit and bright_limit"]
  ME -- "3" --> M3["That mean, blurred with kernel"]
  M1 --> SE["secure: pull the blur 1 step back towards pre, if on (expr)"]
  M2 --> SE
  M3 --> SE
  SE --> R1["With preblur: carry the difference over to tmp"]
  R1 --> SK{"Smode"}
  SK -- "1" --> N1["Linear: tmp plus strength times the difference (expr)"]
  SK -- "2" --> N2["Nonlinear: strength shaped by Szrp, Spwr, SdmpLo, SdmpHi (expr)"]
  CA --> R2["secure and the difference to tmp, as for Smode 1 and 2 (expr)"]
  N1 --> OUT(["normsharp"])
  N2 --> OUT
  R2 --> OUT
```

## 2. Limiting

"Normal" clamps to `dark_limit` and `bright_limit` with `overshoot` and `undershoot`, "wide" with `overshoot2` and `undershoot2`, "strict" without any overshoot.

```mermaid
flowchart TD
  N(["normsharp"]) --> L{"Lmode"}
  L -- "below 0" --> L0["Repair against tmp with mode abs of Lmode (rg)"]
  L -- "0" --> L1["No limit"]
  L -- "1" --> L2["Normal everywhere (expr)"]
  L -- "2" --> L3["Normal on edges, no limit elsewhere (expr)"]
  L -- "3" --> L4["Strict on edges, normal elsewhere (expr)"]
  L -- "4" --> L5["Normal on edges, wide elsewhere (expr)"]
  L0 --> E{"edgemode"}
  L1 --> E
  L2 --> E
  L3 --> E
  L4 --> E
  L5 --> E
  E -- "0" --> OUT(["limit2"])
  E -- "1" --> E1["Sharpen edges only"]
  E -- "2" --> E2["Sharpen everything but edges"]
  E1 --> OUT
  E2 --> OUT
```

The edge mask is a Sobel mask with `edgemaskHQ`, otherwise the difference between local maximum and minimum.
