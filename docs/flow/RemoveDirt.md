# RemoveDirt

Covers: `removeDirt.RemoveDirt`, `removeDirt.RemoveDirtMC`

Tool families: `mv`, `removedirt`, `rg`

## RemoveDirt

Replaces dirt with a temporally cleaned version, but only in blocks without motion.

```mermaid
flowchart TD
  IN(["input"]) --> CL["Clense: temporal median of previous, current and next frame (rg)"]
  IN --> FB["ForwardClense and BackwardClense (rg)"]
  CL --> SC["SCSelect: at a scene change the forward or backward version, otherwise the cleaned frame (removedirt)"]
  FB --> SC
  IN --> SC
  SC --> ALT["Repair against input, repmode: alternative (rg)"]
  CL --> RES["Repair against input, repmode: restore (rg)"]
  CL --> RMB["RestoreMotionBlocks: moving blocks come from restore or alternative, limit is the noise threshold (removedirt)"]
  RES --> RMB
  ALT --> RMB
  IN --> RMB
  RMB --> RG["RemoveGrain, remgrainmode (rg)"]
  RG --> OUT(["output"])
```

## RemoveDirtMC

Runs `RemoveDirt` on motion-compensated neighbours, so moving areas can be cleaned as well.

```mermaid
flowchart TD
  IN(["input"]) --> Q["RemoveGrain mode 12, luma only: blurred clip for the motion search (rg)"]
  Q --> V["Super, then Analyse: backward and forward vectors, block_size and block_over (mv)"]
  IN --> F["Super of the untouched input, then Flow along both vectors (mv)"]
  V --> F
  F --> IL["Interleave: backward, input, forward"]
  IN --> IL
  IL --> RD["RemoveDirt: repmode, remgrainmode, limit"]
  RD --> SE["SelectEvery 3, 1: keep the middle frame"]
  SE --> OUT(["output"])
```
