# Overlay

Covers: `misc.Overlay`

Tool families: `expr`

Puts `overlay` on `base`, at `x`, `y`, with a mask, an opacity and a blend mode.

```mermaid
flowchart TD
  B(["base"]) --> IN{"Does the overlay touch the base?"}
  O(["overlay"]) --> IN
  IN -- no --> SAME(["base unchanged, with a warning"])
  IN -- yes --> F4["Base to 4:4:4; overlay to the format of the base"]
  M(["mask, else fully opaque"]) --> MD["Mask to the bit depth of the base"]
  F4 --> PA["Crop and pad overlay and mask to the size of the base; outside the mask is 0"]
  MD --> PA
  PA --> OP["Multiply the mask by opacity (expr)"]
  OP --> MO{"mode"}
  MO -- "addition, subtract" --> AD["Add or subtract the overlay times the mask; where luma clips, chroma fades to neutral (expr)"]
  MO -- "normal" --> MM["Merge into the base by the mask"]
  MO -- "all others" --> BL["Blend overlay and base by the formula of the mode (expr)"]
  BL --> MM
  AD --> BK["Back to the chroma subsampling of the base"]
  MM --> BK
  BK --> OUT(["output"])
```

Only `planes` are changed. With `mask_first_plane` the first plane of the mask counts for all planes. All conversions use point resizing.
