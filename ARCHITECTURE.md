# Architecture

```mermaid
flowchart LR
  MV[Read-only MV metadata and masks] --> Audit[Asset and mask audit]
  Audit --> Manifest[Source train only / DEV_ONLY]
  Manifest --> ROI[Proposed surface ROI]
  Manifest --> GT[64x64 GT counts and UNKNOWN]
  GT --> Sampler[Random / Frequency / Rare / Unseen / Boundary / Hybrid]
  ROI --> Sampler
  Sampler --> Mask[Whole-mask valid placement]
  Manifest --> Patches[Lazy unpaired normal and real defect patches]
  Mask --> G[HCGAN Generator]
  Patches --> G
  G --> QC[Measured change and quality review]
  QC --> Export[COCO / YOLO / provenance]
```

```mermaid
flowchart TD
  I[RGB + target mask + optional heat channels] --> E[U-Net 16/32/64/128/128]
  C[Category/view/defect/region + continuous + latent] --> CE[Condition encoder]
  CE --> B[1/16 bottleneck; optional attention]
  E --> B
  B --> D[Four decoder blocks with skip connections]
  H[Local registered heat features] --> D
  S[Mask + heat; optional SPADE] --> D
  D --> R[Tanh residual]
  D --> A[Sigmoid alpha or fixed one]
  R --> Compose[Clamp normal + mask * alpha * residual]
  A --> Compose
  Compose --> Disc[31px receptive-field conditional PatchGAN]
```

For 128px: encoder resolutions 128,64,32,16,8; decoder 16,32,64,128.
GroupNorm supports batch 1. Discriminator k3/s2 x3 + k3/s1 gives receptive field 31,
stride 8 and 8x8 scores for a 64px image. Class embedding conditions every discriminator.
Global discriminator is a separately configured image-pooled branch, default off.

Heat modes: none (external generation sampler), concat (5 raw local channels), encoder
(16 learned input channels), fusion (decoder additions), spade (raw spatial injection plus
selectable SPADE layers). Mask downsampling for SPADE uses adaptive max pooling so a one-pixel
condition survives. Full heatmaps are transformed through original image coordinates and
the exact patch crop; never treat an unrelated full-image heatmap as a local patch.

Continuous input: area fraction [0,1], sin orientation [-1,1], cos orientation [-1,1],
intensity [0,1]; latent standard Gaussian. Current dataset default angle=0 and intensity=.5
are development conditions; calibrated intensity and inferred morphology controls need review.
Hard mask composition structurally preserves all exterior pixels. Effective change is measured
from image difference, separately from the target. Small changes may vanish after PNG quantization.

The sampled position is enforced at generation time. Training uses matched crop/mask geometry
for real/fake condition parity. There are no exact normal/defective paired products.
A1 therefore changes generation policy; it has the same training graph as A0.
