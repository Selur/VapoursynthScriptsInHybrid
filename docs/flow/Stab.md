# Stab

Covers: `stabilize.Stab`

Tool families: `expr`, `fft3d`, `grain`, `hysteresis`, `mv`, `planestats`, `rg`, `scd`, `temporalsoften`

Removes small shaking: each frame is moved onto the mean of its neighbours.

```mermaid
flowchart TD
  C(["clp"]) --> P["prefilter, else clp; scene changes marked (scd)"]
  P --> T["Mean over ts frames on each side, limited by the mean over 1 frame (temporalsoften, rg)"]
  T --> I["Interleave: mean, frame"]
  P --> I
  I --> LE["Expand the luma, if luma_exp: 1 to full range, 2 AutoAdjust"]
  LE --> DE["DepanEstimate: shift between frame and mean, at most dxmax and dymax, with zoom also scaling (mv)"]
  DE --> DC["DepanCompensate: move the frame by that shift, borders by mirror (mv)"]
  C --> DC
  DC --> FB["Fill the empty borders from clp and inpaint them, if fillborder (expr)"]
  FB --> FF["Take the frame of clp where a border is still empty, if fixfalpos (planestats)"]
  C --> FF
  FF --> OUT(["output"])
```

The estimate runs on the prefiltered clip, the picture that is moved is always `clp`. With `fillborder` the borders are not mirrored.
