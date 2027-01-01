# resample_hq

Covers: `resamplehq.resample_hq`

Tool families: none

Resizes in linear light, so that fine bright and dark detail keeps its brightness.

```mermaid
flowchart TD
  C(["clip"]) --> H{"hdr?"}
  H -- yes --> H1["Matrix 2020ncl and transfer st2084, for source and target"]
  H -- no --> H2["By height, source and target separately: 470bg and 601 up to 576 lines, 709 above"]
  H1 --> OV["matrix, transfer, matrix_dst and transfer_dst replace these values, if given"]
  H2 --> OV
  OV --> L["To linear RGB; precision: half or single float"]
  C --> L
  L --> D{"descale?"}
  D -- no --> R["Resize with kernel: point, bilinear, bicubic, lanczos, spline16 or spline36"]
  D -- yes --> DE["Inverse of this kernel with the descale plugin, always single float"]
  R --> B["Back to the format of the clip with the target matrix and transfer"]
  DE --> B
  B --> OUT(["output"])
```

`src_left`, `src_top`, `src_width` and `src_height` count in pixels of the clip, with `descale` in pixels of the target size; a negative width or height is an offset from the right or bottom. RGB clips need no matrix. A range property on the clip wins over `range_in`.
