# average (colorfix)

Covers: `vs_colorfix.average`

Tool families: `boxblur`

Gives `clip` the colours of `ref`: only the difference of the blurred clips is added, so the detail of `clip` stays.

```mermaid
flowchart TD
  C(["clip"]) --> F{"fast?"}
  R(["ref"]) --> F
  F -- no --> B["ref to the size of clip; blur both four times with radius (boxblur)"]
  F -- yes --> S["Scale both down by 2 x radius + 1"]
  B --> D1["Difference"]
  S --> D2["Difference, scaled up again"]
  D1 --> A["Add it to clip, only planes"]
  D2 --> A
  C --> A
  A --> OUT(["output"])
```

`fast` can leave faint block patterns. With 8 bit clips there is a warning, because the result can show banding.
