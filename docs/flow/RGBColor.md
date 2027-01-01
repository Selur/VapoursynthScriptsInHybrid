# RGBColor

Covers: `RGBColor.RGBColor`

Tool families: none

Returns the values a colour has in the format of a clip, for example for borders. It does not change the clip.

```mermaid
flowchart TD
  C(["color: name or hex value"]) --> K{"In the colour list?"}
  K -- no --> ER(["Error"])
  K -- yes --> RGB["Red, green and blue, 8 bit"]
  CL(["clip"]) --> M["Matrix: matrix, else _Matrix of the clip, else by frame size; not for RGB"]
  CL --> R["Range: the range property of the clip, else range"]
  M --> X{"Does the argument contradict the property?"}
  R --> X
  X -- yes --> ER
  X -- no --> Z["Convert one pixel of that colour to the format of the clip"]
  RGB --> Z
  Z --> OUT(["One value for Gray, else three"])
```

The matrices 0 (RGB) and 10 (2020cl) are an error for YUV and Gray clips. A hex value is accepted only if it belongs to one of the named colours. By frame size the matrix is 470bg up to 1056 x 599, 2020ncl above 1920 x 1080 and 709 in between.
