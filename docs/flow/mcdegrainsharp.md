# mcdegrainsharp

Covers: `degrain.mcdegrainsharp`

Tool families: `boxblur`, `expr`, `mv`, `tcanny`

Averages along motion vectors, with a blurred current frame and sharpened neighbours: where the vectors fit the result gets sharper, elsewhere softer.

```mermaid
flowchart TD
  C(["clip"]) --> B["Blur with bblur (tcanny, boxblur)"]
  C --> S["Sharpen with csharp (tcanny, boxblur, expr)"]
  B --> Q{"bsrch?"}
  C --> Q
  Q -- yes --> V1["Search on the blurred clip"]
  Q -- no --> V2["Search on the clip"]
  V1 --> V["AnalyseMany: vectors for frames in both directions (mv)"]
  V2 --> V
  V --> D["Degrain: blurred frame in the middle, sharpened neighbours, thsad (mv)"]
  B --> D
  S --> D
  D --> OUT(["output"])
```

`plane` selects the planes, others stay unchanged.
