# SmoothLevels

Covers: `color.SmoothLevels`

Tool families: `expr`, `f3kdb`, `median`, `rg`

Levels adjustment without banding: the change is amplified, smoothed and then applied, instead of applying the curve directly.

```mermaid
flowchart TD
  I(["input, only luma with chroma=0"]) --> L1["Clip to input_low and input_high, if limiter is 1 or 3 (expr)"]
  L1 --> LV["level: levels curve with gamma, weakened by Lmode and protect; chroma scaled by chroma (expr)"]
  L1 --> D["diff: the change, times Mfactor (expr)"]
  LV --> D
  D --> R["Smooth the change with RGmode; deband it, if useDB (rg, median, f3kdb)"]
  R --> S1["smth: input with the smoothed change"]
  L1 --> S1
  S1 --> S2["smth2: the same once more for what is still missing"]
  LV --> S2
  S2 --> M{"Smode"}
  M -- "-2 (default)" --> M1["smth, smth2 for large changes, level for very large ones"]
  M -- "-1" --> M2["smth, level for large changes"]
  M -- "1" --> M3["smth"]
  M -- "2" --> M4["smth2"]
  M -- "anything else" --> M5["level, not smoothed"]
  M1 --> LO["Clip to output_low and output_high, if limiter is 2 or 3 (expr)"]
  M2 --> LO
  M3 --> LO
  M4 --> LO
  M5 --> LO
  LO --> OUT(["output"])
```

With float clips `limiter` only clips the luma.

## Strength of the change

| Parameter | Effect |
|---|---|
| `Lmode=0` | full change everywhere |
| `Lmode=1` | full change at `Ecenter`, less towards black (`DarkSTR`) and white (`BrightSTR`) |
| `Lmode=2` | less change in dark areas (`DarkSTR`) |
| `Lmode=3` | less change in bright areas (`BrightSTR`) |
| `protect` | no change up to this luma, fading in above it |
| `Ecurve` | shape of these transitions: 0 sine, 1 linear |
