# undistort

Covers: `vs_undistort_mlrt.undistort`

Tool families: `expr`

Removes wobble and distortions with a neural network through the TensorRT plugin of vs-mlrt. The network always works on `temp_window` frames at once.

```mermaid
flowchart TD
  C(["clip: RGBH"]) --> L["Limit to 0 to 1 (expr)"]
  L --> T["Choose the tile layout for tiles; pad a clip that is smaller than a tile"]
  T --> K{"temp_window x tile width x tile height below 4194304?"}
  K -- no --> ER(["Error: use more tiles or a shorter window"])
  K -- yes --> O["Repeat frames, so that windows overlap by window_overlap"]
  O --> W["Split into windows of temp_window frames, the last one filled with black"]
  W --> E["Engine for interpolation, window and size: load it, or build it once with trtexec"]
  E --> R["Run the network, all frames of a window in one go"]
  R --> S["Separate the frames again"]
  S --> D["Drop padding and repeated frames"]
  D --> OUT(["output, with the frame properties of clip"])
```

An engine that no longer loads, for example after a driver update, is rebuilt once.
