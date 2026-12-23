# Deblock_QED

Covers: `deblock.Deblock_QED`

Tool families: `dctfilter`, `expr`

Deblocks block borders with full detail and block interiors only with low frequencies, so textures inside the blocks survive.

```mermaid
flowchart TD
  C(["clp, padded to whole 8 x 8 blocks"]) --> N["normal: Deblock with quant1, aOff1 and bOff1"]
  C --> S["strong: Deblock with quant2, aOff2 and bOff2"]
  N --> ND["Its change, kept only on the block borders (expr)"]
  S --> SD["Its change, kept only on the block borders (expr)"]
  SD --> DC["Spread it over the whole block: only the lowest DCT frequencies (dctfilter)"]
  DC --> J["Borders take the change of normal instead (expr)"]
  ND --> J
  J --> A["Apply the change"]
  C --> A
  A --> U{"uv"}
  U -- "3" --> U3["Chroma went the same way"]
  U -- "2" --> U2["Chroma unchanged"]
  U -- "1" --> U1["Chroma of normal"]
  U -- "-1" --> U0["Chroma of strong"]
  U3 --> CR["Crop the padding"]
  U2 --> CR
  U1 --> CR
  U0 --> CR
  CR --> OUT(["output"])
```
