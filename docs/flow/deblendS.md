# deblendS

Covers: `deblendS.deblendS`

Tool families: `expr`, `mv`, `nlmeans`, `rg`

Removes blended frames like [sRestoreMUVs](sRestoreMUVs.md), with a separate decision engine and optional interpolation of the blends.

```mermaid
flowchart TD
  C(["clip"]) --> DC["dclip, else the clip; spatially cleaned, if denoise (rg, nlmeans)"]
  DC --> DT["Small detection clips from the differences between frames, bsize; with chroma for mode below 0 (expr)"]
  DT --> EN["Engine: decides for every output frame, by thresh and mode"]
  R["Ratio of true_fps to src_fps; 1 for omode 1 to 5 and pp0 to pp3"] --> EN
  EN --> Q1{"Rebuild the frame? Only with omode pp0 to pp3"}
  Q1 -- yes --> F1["Blend undone from the neighbouring frames (expr)"]
  Q1 -- no --> Q2{"Chosen frame is a blend, and optical_flow?"}
  Q2 -- yes --> F2["Interpolated from the frames before and after it: mvtools or svp (mv)"]
  Q2 -- no --> Q3{"Two near-identical frames to merge?"}
  Q3 -- yes --> F3["Mean of the frame and the next one"]
  Q3 -- no --> F4["Source frame"]
  F1 --> SD["Write the decision into the picture, if show_debug"]
  F2 --> SD
  F3 --> SD
  F4 --> SD
  SD --> CF["ChangeFPS to the target rate, unless the ratio is 1"]
  CF --> OUT(["output"])
```

Without `true_fps` the next lower standard rate is the target, for example 24 fps for 25 fps. A target above the source rate or below a fifth of it keeps the rate.
