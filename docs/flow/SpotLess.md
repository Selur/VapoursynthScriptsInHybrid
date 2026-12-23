# SpotLess

Covers: `SpotLess.SpotLess`

Tool families: `expr`, `mv`, `scd`, `tmedian`, `ttempsmooth`

Removes spots that appear in single frames: the neighbours are moved onto the current frame and a temporal median drops what only one of them shows.

```mermaid
flowchart TD
  C(["clip"]) --> MI["Mirror radT frames at the start or end, if mStart or mEnd"]
  MI --> SR{"Motion search on"}
  SR -- "ref given" --> S1["ref"]
  SR -- "blur" --> S2["slightly blurred clip"]
  SR -- "otherwise" --> S3["the clip itself"]
  S1 --> HB["8 bit copy, if fasthbd"]
  S2 --> HB
  S3 --> HB
  HB --> AN["Super and Analyse in both directions, radT frames; Recalculate, if rec (mv)"]
  AN --> CO["Compensate the neighbours, thsad for the next frame, thsad2 beyond (mv)"]
  MI --> CO
  CO --> SC["Neighbours beyond a scene change become the current frame, if mScenes (scd)"]
  SC --> SM{"smoother"}
  SM -- "zsmooth, tmedian" --> TM["TemporalMedian over the window (tmedian)"]
  SM -- "ttsmooth" --> TT["TTempSmooth over the window (ttempsmooth, scd)"]
  TM --> MID["Keep the middle frame"]
  TT --> MID
  MID --> IT{"More iterations?"}
  IT -- yes --> SR
  IT -- no --> CU["Cut off the mirrored frames"]
  CU --> OUT(["output"])
```

From `radT=3` on `thsad2` is the mean of both thresholds. `debugmask` shows input, result and difference on top of each other.
