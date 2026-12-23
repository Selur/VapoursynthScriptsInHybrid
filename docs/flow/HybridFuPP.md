# HybridFuPP

Covers: `fupp.HybridFuPP`

Tool families: `boxblur`, `deen`, `expr`, `fft3d`, `grain`, `mv`, `text`

Resizes and treats every kind of area differently. `Preset` only chooses defaults for the parameters named in the charts. The chains `N1`, `N2`, `M`, `LP`, `DR`, `E1` and `E2` can be replaced by own functions or switched off with `False`.

## Overview

```mermaid
flowchart TD
  I(["input"]) --> DB["Deblock, if on; everywhere, or only in moving (DB_M_Only) or dark areas (DB_D_Only)"]
  DB --> N1["N1: own denoiser before resizing, off by default"]
  N1 --> RS["Resize with Resizer"]
  RS --> AR["Softer resizer in flat areas, if ARAdjust (expr)"]
  AR --> N2["1. N2: denoise"]
  N2 --> MA["2. Masks, from the denoised clip or with Fast off from the plainly resized one"]
  N2 --> ME["3. Merge the treated areas"]
  MA --> ME
  DB --> ME
  ME --> SH["Show masks, parameters or a comparison, if show (text)"]
  SH --> OUT(["output"])
```

## 1. Denoising

```mermaid
flowchart TD
  I(["resized clip"]) --> D{"D_Mode"}
  D -- "1" --> D1["Deen a3d with S_Str, T_Str, C_Str (deen)"]
  D -- "2" --> D2["Degrain over M_TRadius frames (mv)"]
  D -- "3" --> D3["FFT3D with S_Str (fft3d)"]
  D1 --> MC{"MP_Mode 1 and M_TRadius > 0?"}
  D3 --> MC
  MC -- yes --> C["Denoise a window of motion-compensated frames, keep the middle one (mv)"]
  MC -- no --> P["Denoise the clip directly"]
  D2 --> OUT(["denoised"])
  C --> OUT
  P --> OUT
```

An own `N2` takes the same way as `D_Mode` 1 and 3.

## 2. Masks

| Mask | Areas | Parameters |
|---|---|---|
| Edges | darker than their blur | `EM_Mode`, `E_Thr` |
| Ringing | edge mask, grown | `DR_Radius` |
| Dark, bright | luma below or above a threshold | `D_Thr`, `B_Thr` |
| Dark scene | dark band, only in dark frames | `DS_Enh_Thr` |
| Motion | long vectors in both directions | `M_Thr`, `M_SCD` |
| Skin | luma and chroma range around the frame mean | `Skin` |

## 3. Merging

Each step replaces the result in its area, so a later step wins where areas overlap.

```mermaid
flowchart TD
  I(["denoised"]) --> S1["Dark and bright areas: LP, Deen with LP_Str (deen)"]
  S1 --> S2["Dark scenes: sharpened source with grain, if DS_Enh (grain)"]
  S2 --> S3["Around edges: DR, Deen with DR_Str, if Dering (deen)"]
  S3 --> S4["Skin: sharpened source with grain, if Skin (grain)"]
  S4 --> S5["Edges: source through E1, which sharpens and adds grain, resized, then E2, which changes the brightness (grain, expr)"]
  S5 --> MP{"MP_Mode"}
  MP -- "0" --> OUT(["output"])
  MP -- "1" --> M1["Moving areas: back to the clip the masks came from"]
  MP -- "2" --> M2["Moving areas: M, Deen with M_Str (deen)"]
  M1 --> OUT
  M2 --> OUT
```

The edge step runs only if one of `E_Str_X`, `E_Str_Y`, `E_Str_B` or `E_Auto_Str` is set.
