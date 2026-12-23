# classic (temporalfix)

Covers: `vs_temporalfix_classic.classic`

Tool families: `boxblur`, `expr`, `median`, `mv`, `rg`, `tmedian`

Calms lines and details that flicker from frame to frame, for example after upscaling with an image model. Moving areas keep the original.

```mermaid
flowchart TD
  C(["clip"]) --> P["ref: 16 bit, full range"]
  P --> MM["Motion mask: areas that do not follow the global motion, and scene changes (mv, median, boxblur, expr)"]
  P --> PF["Prefilter: very stable copy for the motion search, moving areas unchanged, dark areas brightened (mv, tmedian, expr)"]
  MM --> PF
  PF --> DG["Degrain ref over tr frames, strength (mv)"]
  P --> DG
  DG --> CF["Correct the local brightness, then contrasharp against ref (boxblur, rg, expr)"]
  CF --> DN{"denoise?"}
  DN -- no --> FL["Flat areas: back to ref, they may have lost texture"]
  DN -- yes --> AR["Areas with more texture than before: back to ref, these are artefacts (expr)"]
  FL --> AR
  AR --> MO["Moving areas: back to ref, by the motion mask"]
  MM --> MO
  MO --> LF["Denoise the low frequencies, if denoise (mv, expr)"]
  LF --> DB["Mark untouched areas in pink, if debug"]
  DB --> BK["Back to the format and range of the clip"]
  BK --> EX["Frames in exclude: original clip"]
  C --> EX
  EX --> OUT(["output"])
```

The motion mask also covers neighbouring frames, so it fades in and out around fast motion.
