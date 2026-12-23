# FineDehalo

Covers: `dehalo.FineDehalo`, `dehalo.FineDehalo_contrasharp`

Tool families: `edgemasks`, `expr`, `limiter`, `median`, `rg`

Removes halos next to strong edges and leaves the edges and dense line areas alone. Only the luma is processed.

## Overview

```mermaid
flowchart TD
  S(["src, luma"]) --> D["DeHalo_alpha with rx, ry, darkstr and brightstr"]
  D --> CO["FineDehalo_contrasharp, if contra > 0"]
  S --> CO
  S --> M["Mask of the areas beside the edges, see below"]
  CO --> ME["Use the result inside the mask"]
  M --> ME
  S --> ME
  ME --> OUT(["output, chroma from src"])
  M --> SM(["showmask: a mask instead of the picture"])
```

## Mask

```mermaid
flowchart TD
  E(["edges: mask, else Prewitt (edgemasks)"]) --> ST["strong: main edges, thmi to thma (expr)"]
  E --> LI["light: more edges, thlimi to thlima (expr)"]
  ST --> LA["large: grown by rx and ry, covers the halos"]
  LI --> SH["shrink: grow, amplify and shrink again, so gaps between close edges stay filled (expr)"]
  ST --> EX["Excluded area: strong, with excl also shrink (expr)"]
  SH --> EX
  LA --> OU["large minus the excluded area (expr)"]
  EX --> OU
  OU --> EP["Add part of the edges again, if edgeproc > 0 (expr)"]
  ST --> EP
  EP --> SO["Soften and amplify, so the mask reaches the edges (expr)"]
  SO --> OUT(["outside"])
```

`showmask` 1 to 4 show outside, shrink, edges and strong.

## FineDehalo_contrasharp

```mermaid
flowchart TD
  D(["dehaloed"]) --> B["Blur; difference to its repaired median (median, rg)"]
  B --> A["Amplify by level (expr)"]
  A --> L["At most what the halo removal changed, and only in the same direction (expr)"]
  D --> L
  S(["src"]) --> L
  L --> OUT(["Add to dehaloed"])
  D --> OUT
```
