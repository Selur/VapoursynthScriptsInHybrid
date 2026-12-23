# InpaintDelogo

Covers: `inpaintdelogo.InpaintDelogo`, `inpaintdelogo.TrackLogo`

Tool families: `expr`, `fft3d`, `grain`, `hysteresis`, `mv`, `rg`, `scd`

Removes a logo inside the area `Loc`. `Mode` decides how: "Inpaint" fills the logo from its surroundings, "Deblend" subtracts a transparent logo, "Both" deblends first and inpaints the opaque parts.

## Overview

```mermaid
flowchart TD
  I(["clp"]) --> TR["TrackLogo finds a moving logo in every frame and makes a mask clip, if Track"]
  TR --> CR["Cut out Loc, 8 bit 4:2:0"]
  CR --> AU{"Automask?"}
  AU -- yes --> AM(["Estimate the logo, write the mask image, show it"])
  AU -- no --> MA["1. Masks"]
  MA --> TE{"Temporal > 0?"}
  TE -- yes --> TF["Fill hidden pixels from up to Temporal neighbour frames on each side"]
  TF --> RE["InpaintDelogo again for the pixels no frame shows"]
  TE -- no --> MO{"Mode"}
  MO -- "Inpaint" --> M1["2. Inpaint"]
  MO -- "Deblend, Both" --> M2["3. Deblend"]
  M1 --> PP["4. Post-processing"]
  M2 --> PP
  PP --> PA["Put changed pixels back into the source, all others keep their value"]
  RE --> OUT(["output"])
  PA --> OUT
```

## 1. Masks

```mermaid
flowchart TD
  M(["mask: image or clip"]) --> IN["Fill the shape, if KillShape; grow by Inflate"]
  IN --> A{"Mode"}
  A -- "Inpaint" --> O1(["Whole mask is opaque"])
  A -- "Deblend, Both" --> FR["Choose frames for the analysis by Analyze and AnalyzeTh"]
  FR --> AL["AnalyzeLogo: colour and alpha of the logo, stored next to the mask or at LogoPath"]
  AL --> ED["Edit colour and alpha by the optional parameters"]
  ED --> TU["Alpha above a threshold: opaque part by oTune, interpolated part by iTune"]
  TU --> O2(["Logo and masks"])
```

A stored analysis is used again unless `ReAnalyze` is set. With `DynMask` the inpainting mask is found anew in every frame, for example for subtitles.

## 2. Inpaint

```mermaid
flowchart TD
  I(["Loc area"]) --> O{"Optimize1?"}
  O -- "yes (default without DynMask and positive Turbo)" --> R["Measure the range of the pixels on a ring around the logo, per frame"]
  R --> S["Choose one of six presets: the calmer the surroundings, the smaller the radius (expr)"]
  O -- no --> N["InpaintLogo with Radius, Sharpness, PreBlur and PostBlur; prePP smooths before"]
  S --> OUT(["delogo"])
  N --> OUT
```

## 3. Deblend

```mermaid
flowchart TD
  I(["Loc area"]) --> D["DeblendLogo: subtract colour and alpha of the logo"]
  I --> IP["Inpaint the interpolated part, strength by IntSpd, if Interp > 0"]
  D --> MX["Mix both by Interp; Optimize2 chooses the share per frame from the ring around the logo (expr)"]
  IP --> MX
  MX --> B{"Mode Both?"}
  B -- yes --> OP["Inpaint the opaque part"]
  B -- no --> E["Inpaint the edges of the logo, if EdgePP"]
  OP --> E
  E --> OUT(["delogo2"])
```

## 4. Post-processing

```mermaid
flowchart TD
  I(["delogo or delogo2"]) --> P["Smooth inside the soft masks: dPP deblended, diPP interpolated, oPP opaque part (fft3d, rg)"]
  P --> G["Add grain in the logo area, if GrainPP (grain)"]
  G --> S["Show a mask (mShow) or a grid of all steps (Show)"]
  S --> OUT(["result for the Loc area"])
```
