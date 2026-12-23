# BM3D

Covers: `denoise.BM3D`

Tool families: `bm3d`

Denoises a 32 bit float clip in two kinds of steps: a basic estimate, then `refine` final estimates that use the previous result as reference. From radius 1 on neighbouring frames are included.

## Overview

```mermaid
flowchart TD
  C(["clip, 32 bit float"]) --> S0{"Any sigma above 0?"}
  S0 -- no --> SAME(["clip unchanged"])
  S0 -- yes --> F{"Colour family"}
  F -- RGB --> OPP["Convert to the opponent colour space with the bm3d plugin"]
  F -- "YUV, only luma has a sigma" --> LU["Take the luma plane alone"]
  F -- "Gray, YUV" --> AS["As it is; chroma=True needs 4:4:4"]
  OPP --> B["Basic estimate: sigma, radius1, profile1 and the parameters ending in 1 (bm3d)"]
  LU --> B
  AS --> B
  B --> R{"refine passes left?"}
  R -- yes --> FI["Final estimate: sigma2, radius2, profile2 and the parameters ending in 2, reference is the last estimate (bm3d)"]
  FI --> R
  R -- no --> BA["Back to the format of the clip, with its frame properties"]
  BA --> OUT(["output"])
```

After each estimate planes with sigma 0 are put back from the input. `sigma2`, `radius2` and `profile2` default to the values of the basic estimate.

## Choice of the plugin

```mermaid
flowchart TD
  T(["first estimate"]) --> G{"Plugin chosen by tools and loaded?"}
  G -- yes --> P["It comes first, then the default order"]
  G -- no --> D["Default order: GPU plugins, bm3dcpu, bm3d, vszip"]
  D --> V["Without the Vulkan plugins, if the Vulkan device in use is a CPU"]
  P --> N["Next loaded plugin"]
  V --> N
  N --> C{"Can it create the filter?"}
  C -- yes --> W["Warn about given parameters it does not know"]
  C -- no --> X["Warning"]
  X --> N
  W --> OUT(["Used for all estimates"])
```

If no plugin is left, the filter stops with an error. An error of the `bm3d` plugin itself is reported at once.
