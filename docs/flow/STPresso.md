# STPresso

Covers: `degrain.STPresso`

Tool families: `expr`, `fluxsmooth`, `median`, `mv`, `rg`

Dampens grain a little, spatially and temporally, and limits every change.

```mermaid
flowchart TD
  C(["clp"]) --> B["bzz: RemoveGrain with RGmode, or the clip given as RGmode (median, rg)"]
  C --> S["Move towards bzz: bias percent, at most limit (expr)"]
  B --> S
  S --> Q{"tthr > 0?"}
  B --> MC["Compensate the previous and the next frame of bzz (mv)"]
  MC --> FX["FluxSmoothT over the three frames, tthr (fluxsmooth)"]
  FX --> D["What this changed in bzz"]
  Q -- yes --> T["Apply that change too: tbias percent, at most tlimit (expr)"]
  D --> T
  Q -- no --> BK["Move back towards clp by back, if back > 0 (expr)"]
  T --> BK
  C --> BK
  BK --> OUT(["output"])
```

A negative `limit` or `tlimit` changes pixels by one 8 bit step only, and only where the difference is large enough.
