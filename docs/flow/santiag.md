# santiag

Covers: `antiAliasing.santiag`

Tool families: `eedi2`, `eedi3`, `nnedi3`

Antialiasing: lines are doubled by an edge-directed interpolator and scaled back, first vertically, then on the transposed picture horizontally.

```mermaid
flowchart TD
  C(["c"]) --> H{"strh >= 0?"}
  H -- yes --> P1["Pass for typeh, see below"]
  H -- no --> V{"strv >= 0?"}
  P1 --> V
  V -- yes --> T["Transpose, pass for typev, transpose back"]
  V -- no --> S["Size fw x fh, if given"]
  T --> S
  S --> OUT(["output"])
```

## One pass

```mermaid
flowchart TD
  I(["clip"]) --> A["strength + 1 rounds: 0 to strength, with alternating field"]
  A --> T{"type"}
  T -- nnedi3 --> N["NNEDI3 (nnedi3)"]
  T -- eedi3 --> E3["EEDI3 with an NNEDI3 helper clip, sclip settings (eedi3, nnedi3)"]
  T -- eedi2 --> E2["EEDI2 (eedi2)"]
  T -- sangnom --> SA["SangNom with aa"]
  N --> R["Scale to the target size with Spline36"]
  E3 --> R
  E2 --> R
  SA --> R
  R --> OUT(["output"])
```

The first round doubles the height, further rounds interpolate one field anew. With `halfres` no round doubles it, which is faster.
