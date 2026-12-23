# HQDeringmod

Covers: `dering.HQDeringmod`

Tool families: `dfttest`, `edgemasks`, `expr`, `hysteresis`, `median`, `rg`

Smooths ringing, but only next to edges. The edges themselves stay as they are.

## Overview

```mermaid
flowchart TD
  I(["input"]) --> S{"smoothed given?"}
  S -- yes --> S0["Use that clip"]
  S -- no --> N{"nrmode"}
  N -- "0" --> S1["DFTTest: sigma for medium, sigma2 for low and high frequencies (dfttest)"]
  N -- "1 to 3" --> S2["MinBlur with this radius (median, rg, expr)"]
  S0 --> SH["Contra-sharpening with radius sharp, at most what the smoothing removed, if sharp > 0 (median, rg, expr)"]
  S1 --> SH
  S2 --> SH
  SH --> RP["Repair with mode drrep, if drrep > 0 (rg)"]
  I --> RP
  RP --> LI["LimitFilter: thr limits darkening, darkthr brightening, elast is the soft range (expr)"]
  I --> LI
  LI --> ME["Merge by the ringing mask"]
  I --> MA["Ringing mask: ringmask, or built as below"]
  MA --> ME
  I --> ME
  ME --> OUT(["output"])
  MA --> SW(["show: the mask instead of the picture"])
```

## Ringing mask

```mermaid
flowchart TD
  I(["luma"]) --> P["Prewitt, values below mthr become 0 (edgemasks, expr)"]
  P --> H["Keep only edges a median leaves over, with their full extent (median, hysteresis)"]
  H --> O["Outer mask: grown by mrad, softened by msmooth"]
  O --> IE{"incedge?"}
  IE -- yes --> OUT(["ringmask"])
  IE -- no --> IN["Inner mask: the edges, narrowed by minp"]
  H --> IN
  IN --> D["Outer mask without the inner one (expr)"]
  O --> D
  D --> OUT
```
