# model (temporalfix)

Covers: `vs_temporalfix_mlrt.model`

Tool families: `expr`

Calms flickering lines and details with a neural network through vs-mlrt. The version without a network is [classic](classic.md).

```mermaid
flowchart TD
  C(["clip: RGBH, even size, at least 4 frames"]) --> Z{"strength 0?"}
  Z -- yes --> SAME(["clip unchanged"])
  Z -- no --> SH["Seven clips: 3 frames before to 3 frames after (expr)"]
  SH --> W{"strength is a whole number?"}
  W -- yes --> M1["Model of this strength"]
  W -- no --> M2["Interpolate the weights of the two neighbouring models"]
  M1 --> B{"backend"}
  M2 --> B
  B -- tensorrt --> E["Engine for this strength, size and GPU: load it, or build it once with trtexec"]
  B -- "directml, coreml, cpu" --> O["Run the model with ONNX Runtime"]
  E --> R["Run it, in tiles if tiles > 1"]
  O --> T["In tiles, if tiles > 1"]
  R --> P["Frame properties of the clip"]
  T --> P
  P --> X["Frames in exclude: original clip"]
  X --> OUT(["output"])
```

An engine that no longer loads, for example after a driver update, is rebuilt once. For fractional strengths the Python module onnx is needed.
