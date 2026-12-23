# TemporalDegrain

Covers: `degrain.TemporalDegrain`

Tool families: `expr`, `fft3d`, `median`, `mv`, `rg`

Two motion-compensated denoising passes. The first one may not remove more than a spatial denoiser would, and the sharpening at the end may not add more than was removed.

```mermaid
flowchart TD
  IN(["inpClip"]) --> D1{"denoiseClip given?"}
  D1 -- no --> FFT["FFT3D with sigma to sigma4 (fft3d)"]
  D1 -- yes --> HQ1{"HQ > 0?"}
  FFT --> HQ1
  HQ1 -- "yes (default)" --> H1["Hqdn3d 4, 3, 6, 3"]
  HQ1 -- no --> FC["filterClip"]
  H1 --> FC
  FC --> VEC["Super, then Analyse: vectors for 1 to degrain frames in both directions (mv)"]
  FC --> SD["spatD: what the spatial denoiser removed"]
  IN --> SD
  IN --> NR1["First pass: Degrain1, Degrain2 or Degrain3, thrDegrain1 (mv)"]
  VEC --> NR1
  NR1 --> ND["nr1Diff: what the first pass removed"]
  IN --> ND
  SD --> LIM["Keep the smaller difference per pixel (expr)"]
  ND --> LIM
  LIM --> NX["nr1X: inpClip minus that difference, luma only"]
  IN --> NX
  NX --> NR2["Second pass: Degrain1, Degrain2 or Degrain3, thrDegrain2 (mv)"]
  VEC --> NR2
  NR2 --> HQ2{"HQ >= 2?"}
  HQ2 -- yes --> H2["Hqdn3d 0, 0, 4, 1: temporal only"]
  HQ2 -- no --> CS["ContraSharpening against inpClip, luma only (median, rg, expr)"]
  H2 --> CS
  IN --> CS
  CS --> OUT(["output"])
```
