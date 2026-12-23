# color_range_mask

Covers: `masked.color_range_mask`

Tool families: `expr`

Mask of all pixels close to one of the given colours.

```mermaid
flowchart TD
  C(["clip: RGB or YUV"]) --> R["To RGB float, with matrix or the matrix property of the clip"]
  R --> M{"mode"}
  M -- distance --> D["Distance to the colour in luma and chroma; luma counts with luma_weight"]
  M -- hue --> H["Angle to the hue of the colour, and at least min_saturation"]
  D --> DT["White up to tolerance, fading out over softness"]
  H --> HT["White up to hue_range, fading out over softness"]
  DT --> X["Brightest value over all colors (expr)"]
  HT --> X
  X --> E["Grow by expand, then blur"]
  E --> OUT(["Gray mask, full range, bit depth of the clip"])
```

A gray colour has no hue, with `mode="hue"` it is an error.
