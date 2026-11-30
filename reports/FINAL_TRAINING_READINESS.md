# Final readiness — BLOCKED_BY_MANIFEST

The independent ~/gan development project is implemented and actual CPU GAN training/generation
has been run. It is NOT ready for final benchmark training or deployment-quality augmentation.

1. Existing GT heatmap path: ~/MV/outputs/windows_preserved_20261111_v1/occupancy_known.npy,
   occupancy_positive.npy, presence_count.npy, observation_count.npy. Primary shape (560,64,64),
   float64 frequencies; NaNs=24,576 per frequency array. Separate spatial_v6/v7 arrays are
   (556,64,64), area diagnostics. PNGs are visualization only. Inventory covers 504 candidates,
   ten occupancy arrays and 2,240 per-array/per-group records for primary presence assets.
2. Generation code: ~/MV/mv_analysis/presence_heatmaps.py and legacy_bridge.py -> preserved
   legacy/windows_snapshot coursework.coarse_occupancy. Prior Train NG, not benchmark30K.
   No HVQ, RT-DETR or approximate GUI surface projection is used as GT.
3. No requested RealIAD-Benchmark30K-v1 master/product/train/validation/test suite was found.
   MV + related workspace/aip-private filename search and shallow home project inspection were
   read-only. Existing team release v2 is 151,050 images, not 30K. No final sample was invented.
4. Source metadata: 151050 images, 30 categories, 51329
   provided masks, 26881 unmasked NG. Full metadata and prior integrity evidence
   audited; all original pixels were NOT re-decoded. Dataset source SHA recorded.
5. Existing taxonomy found: ~/MV/inference/classes_141.json, 111 defect + 30 OK classes.
   SHA256 326574233571e66c5f21c1bd79586d77dc010612741856ed2b1f79cc6241f634. Existing IDs preserved.
6. Rebuilt one DEV_ONLY train-only base + three class heatmaps, not final 150. Observation
   exposure uses heuristic ROI and trusted metadata; registration and surface validity need review.
7. U-Net/condition encoder/heat encoder/SPADE/residual-alpha/optional attention/local and global
   discriminator implemented; independent losses and bounded training/checkpoints implemented.
8. Actual real-data CPU training and memory:

| Run | Patch | Steps | seconds/step | max observed RSS MiB | reload max error |
|---|---:|---:|---:|---:|---:|
| cpu_tiny | 64 | 100 | 0.3044 | 506.8 | 0.0 |
| cpu_pilot_validated | 128 | 500 | 0.1539 | 566.7 | 0.0 |
| custom_a6_smoke | 128 | 10 | 0.2128 | 590.4 | 0.0 |
| cpu_256_validation | 256 | 3 | 0.3777 | 740.7 | 0.0 |

9. 50→100-step checkpoint replay is exact for G/D; reloaded generation equals original output.
   64/128/256 resolution eligibility is 66/59/57 combinations. Source products: 32 normal, 13 NG.
   This is NOT 66 independent defective products; 49 unsupported train NG candidates excluded.
10. Generated outputs: Rare12, Unseen10, Hybrid4, novel4, Pilot8. One visually inspected Pilot
    sample rejected for obvious color artifacts. Remaining samples REVIEW_REQUIRED or novel
    evaluation only; no physical-quality approval. COCO/YOLO development export executed.
11. GPU unavailable. CUDA128/256 commands fail clearly (expected); no VRAM or GPU step-time
    measurements. Teammate must validate batch1/2/4, AMP and global D separately on 8GB hardware.
12. Verification: ....................................................                     [100%]
52 passed in 4.39s. Ruff check/format pass; 14 CLI subcommand help checks pass;
    8 notebook code-cell workflows executed on real saved artifacts. Expected GPU errors are
    recorded separately from test failures. No test was deleted or criteria weakened.
13. Reproducible local runs:
    `uv run hcgan train --config configs/cpu_tiny.yaml --run runs/new_tiny`
    `uv run hcgan train --config configs/cpu_pilot.yaml --run runs/new_pilot`
    `uv run hcgan generate --checkpoint runs/cpu_pilot_validated/checkpoint.pt --policy rare --count 8 --destination artifacts/new_review`
14. CPU128 same-config measured step work for 1,000 steps is ~154s plus overhead. This is only
    a local small-subset extrapolation. Full30K/GPU memory and time are UNMEASURED.
15. Git history preserved; local phase commits 2448200 and a47db40 plus final evidence commit.
    An origin remote already existed in the starting repository; it was neither created/changed
    nor pushed. Dataset, arrays, generated images, .venv and weights are ignored. No source
    project, operating system or WSL settings were modified; source roots were sandbox read-only.
16. Pending: final common manifest/hash suite, final 150 maps, manual ROI/physical rules,
    richer per-class/part coverage, calibrated morphology/intensity, improved texture realism,
    held-out quality/diversity/downstream evaluation, multi-category/extended runs and GPU memory.
    The proposed Pilot unique-patch target is not met; current 500-step test reuses a smaller set.
17. Next user decisions: provide the authoritative 30K manifest directory (do not independently
    sample it), nominate ROI/quality reviewers and teammate 8GB GPU validation environment.
    Full training/ablations remain unstarted and require explicit approval AFTER prerequisites.

Primary evidence: GAN_TRAINING_VALIDATION.md, GPU_MEMORY_REPORT.md, QUALITY_CONTROL_REPORT.md,
DATA_LEAKAGE_REPORT.md, cli_execution_results.json, notebook_validation.json and runs/*/summary.json.
