# InterFrameCustom

Covers: `interframe.InterFrameCustom`, `interframe.InterFrame`

Tool families: none

Raises the frame rate with the SVPflow plugins. `InterFrame` is the same without the three strings that replace the settings.

```mermaid
flowchart TD
  I(["Input"]) --> T{"InputType"}
  T -- "2D" --> P["One clip"]
  T -- "SBS, OU" --> E1["Split into both eyes"]
  T -- "HSBS, HOU" --> E2["Split into both eyes, stretch each to full size"]
  P --> A["8 bit copy for the analysis"]
  E1 --> A
  E2 --> A
  A --> SU["Super: overwriteSuper, else by Preset and GPU"]
  SU --> AN["Analyse: overwriteVectors, else block size and search by Preset, Tuning and GPU"]
  AN --> SM["SmoothFps on the clip in its own bit depth: overwriteSmooth, else rate, algorithm and masks"]
  SM --> J["Put the eyes together again, for HSBS and HOU at half size"]
  J --> OUT(["output"])
```

## Settings of SmoothFps

```mermaid
flowchart TD
  R{"NewNum given?"} -- yes --> R1["NewNum / NewDen"]
  R -- no --> R2{"15, 25 or 30 fps, or FrameDouble?"}
  R2 -- yes --> R3["Double the frame rate"]
  R2 -- no --> R4["59.94 fps"]
  R1 --> A{"OverrideAlgo given?"}
  R3 --> A
  R4 --> A
  A -- yes --> A1["OverrideAlgo"]
  A -- no --> A2["By Tuning: animation 2, smooth 23, film and weak 13"]
  A1 --> M["Mask for artefacts: OverrideArea, else 150 for smooth and 0 otherwise; AreaBlend, if given"]
  A2 --> M
  M --> S["Scene change: blend with SceneBlend, else repeat a frame"]
  S --> OUT(["SmoothFps"])
```
