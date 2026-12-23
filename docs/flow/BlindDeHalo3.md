# BlindDeHalo3

Covers: `dehalo.BlindDeHalo3`

Tool families: `median`

Weakens bright and dark halos around edges. Only the luma is processed.

```mermaid
flowchart TD
  C(["clp, luma"]) --> F["SeparateFields, if interlaced"]
  F --> SM["Strongly blurred copy: scaled down by rx and ry and up again"]
  SM --> MK["Mask of the areas around strong edges"]
  F --> DI["Difference to the blurred copy, shaped by strength, tweaker, lodamp and hidamp"]
  SM --> DI
  DI --> BL["Blur the difference with sharpness, if set"]
  BL --> CL["clean: subtract it inside the mask"]
  F --> CL
  MK --> CL
  CL --> P{"PPmode"}
  P -- "0" --> W["Weave the fields, if interlaced"]
  P -- "1 to 3" --> H1["Second cleaning of clean"]
  P -- "-1 to -3" --> H2["Second cleaning of the input instead, without the first step"]
  H1 --> K["In areas around edges: 1 blur, 2 mean of the neighbours, 3 median (median)"]
  H2 --> K
  K --> L["Change no pixel by more than PPlimit, if above 0"]
  L --> W
  W --> OUT(["output, chroma from clp"])
```
