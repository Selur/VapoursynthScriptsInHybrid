# DFTTest

Covers: `helpers.DFTTest`, `dfttest2.DFTTest`

Tool families: `dfttest`

`helpers.DFTTest` is what the filters call: it picks an implementation. `dfttest2.DFTTest` prepares the call of the dfttest2 plugins.

## Choice of the implementation

```mermaid
flowchart TD
  C(["clip and parameters"]) --> T{"Chosen by tools, loaded, and able to do this call?"}
  T -- yes --> USE["Take it"]
  T -- no --> CU{"cuda is False?"}
  CU -- no --> G["First that can do the call: vszipcu, dfttest2, vsfeel, neo_fft, dfttest"]
  CU -- yes --> P["First that can do the call: neo_fft, dfttest"]
  USE --> R["Run it; vszipcu and dfttest2 on GPU device_id if given"]
  G --> R
  P --> R
  R --> OUT(["output"])
```

Most GPU implementations only take a spatial block size of 16 and not every parameter. The CPU backend of dfttest2 is used only when tools asks for it.

## dfttest2.DFTTest

```mermaid
flowchart TD
  P(["parameters"]) --> S{"slocation, or one of ssx, ssy, sst?"}
  S -- yes --> F["sigma as a function of the frequency"]
  S -- no --> K["One sigma"]
  F --> B{"backend given?"}
  K --> B
  B -- yes --> R["DFTTest2: filter each block in the frequency domain, by ftype"]
  B -- no --> Z{"sbsize 16 and tbsize 1, 3, 5 or 7?"}
  Z -- yes --> A1["First loaded: NVRTC, HIPRTC, cuFFT, hipFFT, CPU, GCC"]
  Z -- no --> A2["cuFFT, else hipFFT"]
  A1 --> R
  A2 --> R
  R --> OUT(["output"])
```
