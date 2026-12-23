# mClean

Covers: `denoise.mClean`

Tool families: `boxblur`, `expr`, `f3kdb`, `median`, `mv`, `rg`, `tcanny`, `tmedian`, `warp`

Temporal denoiser that gives detail and part of the noise back. Luma and chroma are treated differently.

```mermaid
flowchart TD
  C(["clip"]) --> CM["Median of the chroma, radius 2, if chroma (median)"]
  CM --> VE["Analyse and Recalculate in both directions, 3 frames, or 4 with icalc off or float (mv)"]
  VE --> DG["Degrain with thSAD (mv)"]
  CM --> DG
  DG --> UV["Chroma: add back what is stable over 3 frames (tmedian)"]
  DG --> LY["Luma: clean"]
  UV --> DB["Deband with a little grain, if deband; 2 also runs Veed (f3kdb)"]
  LY --> DB
  DB --> C2["clean2: spatial cleaning of the luma, rgmode (rg)"]
  C2 --> SH["clsharp: unsharp mask by sharp, limited by its temporal median (tmedian, rg)"]
  C2 --> RN["ReNoise by rn: temporally calmed noise, not in very dark and bright areas (tmedian, expr)"]
  SH --> MX["clsharp on edges and where denoising made the picture darker, the rest from the other branch (expr)"]
  RN --> MX
  MX --> CO["Join luma and chroma"]
  DB --> CO
  CO --> ST["Mix with the input by strength; 20 means only the result"]
  CM --> ST
  ST --> DE["Difference of two warp sharpenings on top, if depth (warp)"]
  DE --> OUT(["output"])
```

With `sharp=0` the luma before the spatial cleaning takes the place of clsharp. Block size, `pel` and the amount of sharpening follow the size of the frame. The work after Degrain runs at `outbits`.
