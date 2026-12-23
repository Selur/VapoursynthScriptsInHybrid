# FineSharp

Covers: `sharpen.FineSharp`

Tool families: `expr`, `median`, `rg`

Sharpens the luma nonlinearly and takes a blurred copy of the change away again, so fine detail gains more than broad edges.

```mermaid
flowchart TD
  C(["clip, luma"]) --> M{"abs of mode"}
  M -- "0" --> B0["No blur, nothing to sharpen in the next step"]
  M -- "1" --> B1["Blur, then median (median)"]
  M -- "2" --> B2["Median, then blur (median)"]
  M -- "3" --> B3["Median, blur, median (median)"]
  B0 --> S["Add the difference to the blur: strength sstr, curve lstr and pstr, damped by ldmp and hdmp (expr)"]
  B1 --> S
  B2 --> S
  B3 --> S
  C --> S
  S --> E["Subtract the blurred change times cstr; negative modes use a broader blur (expr)"]
  E --> X["Mix in a stronger sharpening, limited by Repair with mode rep, if xstr > 0 (rg, expr)"]
  X --> OUT(["output, chroma unchanged"])
```

With `sstr=0` the first two steps are skipped. Without `cstr` its value follows from `sstr`.
