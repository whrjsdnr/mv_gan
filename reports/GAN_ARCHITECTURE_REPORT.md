# Implemented model and loss contracts

See ARCHITECTURE.md for exact resolutions, channels and Mermaid. Baseline real-data runs use
1,236,612 G parameters and 26,585 local D parameters; custom A6 smoke G=1,299,412.
Configurable CPU16/max128 and GPU32/max256 share code. Optional heat concat/encoder/decoder
fusion, partial/full SPADE, condition embeddings, residual/alpha, bottleneck attention and
Global discriminator exist. GroupNorm supports batch1; local discriminator RF=31px.

| Loss | Inputs and gradient route | Activation |
|---|---|---|
| Non-saturating | D real/fake logits, softplus; D detached fake, G through frozen D | Default sole adversarial family |
| LSGAN | Same logits, squared label residual | Alternative family only |
| WGAN-GP | Critic logits + interpolated real/detached fake gradient norm | Alternative local critic family |
| Background | Generated-normal outside target mask -> G | Diagnostic zero under hard composition; default weight0 |
| Location | Differentiable squared measured RGB change vs target intensity support -> G | A6 option; no hard threshold |
| Boundary | RGB change on inner mask ring -> G | A6 option |
| Texture | Masked mean/variance vs detached real patch -> G | Unpaired pooled statistics |
| Feature matching | Spatially pooled D features vs detached real features -> G through frozen D | A6 option |
| Diversity | Two latents, masked image difference / latent distance -> G | A6 option, not realism proof |

Nonzero finite gradients tested for each active loss; background zero-gradient case is explicitly
tested instead of claimed useful. No pixel L1 target connects different normal/defective products.
Same category/view/original crop/mask representation reduces crop/boundary shortcuts, but real
and fake background distribution shortcuts remain a research risk needing evaluation.

| Ablation | Exact difference |
|---|---|
| A0 | Conditional residual U-Net; fixed alpha1; continuous morphology disabled |
| A1 | Same training graph, external frequency generation sampler instead of random |
| A2 | Learned heatmap encoder concatenated at input |
| A3 | Two decoder SPADE blocks added |
| A4 | Continuous morphology condition enabled |
| A5 | Learned sigmoid alpha enabled; baseline residual is NOT added twice |
| A6 | Location/boundary/pooled texture/feature matching/diversity weights enabled |
| A7 | Optional separate global image-pooled discriminator branch |

Only bounded A6 smoke was trained beyond the baseline; no full A0–A7 comparison or downstream
augmentation experiment was run. E0–E7 and 10/20/30/50% are experiment-design settings, with equal
synthetic counts and optimizer budgets to be enforced by the experimenter, not measured findings.
