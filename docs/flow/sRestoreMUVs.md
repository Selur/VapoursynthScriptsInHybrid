# sRestoreMUVs

Covers: `srestore.sRestoreMUVs`

Tool families: `expr`

Removes blended frames after a bad frame rate conversion. It measures how blended each frame is, follows the rhythm of the blends and outputs the clear frames.

## Overview

```mermaid
flowchart TD
  S(["source"]) --> D["dclip, else the source: 8 bit, scaled down by speed, luma only or with chroma for mode below 0"]
  D --> DF["Difference between neighbouring frames"]
  DF --> B["Blend clip: compares two consecutive differences, 16 or 32 pixels wide (expr)"]
  DF --> C["Difference clip of the same size"]
  D --> M["Difference over two frames"]
  S --> P["Repaired clips for omode pp0 to pp3, or the merge clip mec for mode 2 and up"]
  B --> E["1. Decide frame by frame, strictly in order"]
  C --> E
  M --> E
  E --> O["2. Choose the output frame"]
  P --> O
  S --> O
  O --> CF["ChangeFPS to the target frame rate"]
  CF --> OUT(["output"])
```

The target is `frate`. Without it, a 50 fps source becomes 23.976 fps and a 59.94 fps source 25 fps, so the source is expected to be bobbed. `omode` 1 to 5 and pp0 to pp3 keep the frame rate.

## 1. Decision per frame

The values of the neighbouring frames move on by one with every frame. They travel in frame properties, so every frame depends on the one before it.

```mermaid
flowchart TD
  I(["blend, clear and difference values"]) --> SH["Shift the stored values by one frame; start over after a jump"]
  SH --> CY["Expected position in the output rhythm plus the offset found so far"]
  CY --> Q{"What does this position show?"}
  Q -- "blend" --> Q1["The offset should be as far from this frame as possible"]
  Q -- "clear" --> Q2["The offset should point at this frame"]
  Q -- "one large difference" --> Q3["Scene change or jump: matching offset"]
  Q -- "one small difference" --> Q4["Duplicate: matching offset"]
  Q -- "nothing certain" --> Q5["Keep the offset"]
  Q1 --> CL["Move the offset only as far as needed; whole cycles only in still parts"]
  Q2 --> CL
  Q3 --> CL
  Q4 --> CL
  Q5 --> CL
  CL --> OUT(["position of the output frame"])
```

`thresh` is the difference from which on two frames count as different.

## 2. Output frame

```mermaid
flowchart TD
  I(["position"]) --> OM{"omode"}
  OM -- "pp0 to pp3" --> PB{"Is the frame a blend?"}
  PB -- "yes, no clear neighbour" --> PF["Repaired frame: blend undone from the neighbours (expr)"]
  PB -- "yes, a neighbour is a duplicate" --> PN["Current or next source frame, whichever is clear"]
  PB -- no --> PN
  OM -- "1 to 4" --> R1["Replace a blend by the previous or next frame"]
  OM -- "5" --> R5["Choose the clearest of up to two frames before and after"]
  OM -- "6 (default)" --> MO{"abs of mode"}
  MO -- "2, 4" --> DU["Avoid a duplicate: shift by one frame"]
  MO -- "3, 4" --> MG["Mix two near-identical frames: mec"]
  MO -- "below 2" --> SR["Source frame at this position"]
  PF --> OUT(["frame"])
  PN --> OUT
  R1 --> OUT
  R5 --> OUT
  DU --> OUT
  MG --> OUT
  SR --> OUT
```

The steps of `mode` also run before `omode` 1 to 5, those only decide where `mode` has not shifted the frame.
