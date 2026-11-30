"""Summarize measured evidence; never substitute CPU results for GPU validation."""

import json

import pandas as pd

from hcgan.common import ROOT, output


def load(path):
    return json.loads((ROOT / path).read_text())


def write(name, text):
    output("reports/" + name).write_text(text)


source = load("reports/dataset_audit.json")
state = load("manifests/state.json")
patch = load("reports/patch_preparation.json")
heat = load("reports/heatmap_build.json")
runs = {
    name: load(f"runs/{name}/summary.json")
    for name in ["cpu_tiny", "cpu_pilot_validated", "custom_a6_smoke", "cpu_256_validation"]
}
thread = load("reports/cpu_thread_comparison.json")
pytest = (ROOT / "reports/pytest.log").read_text().strip()
rows = []
for name, r in runs.items():
    rows.append(
        f"| {name} | {r['patch_size']} | {r['steps']} | {r['mean_step_seconds']:.4f} | {r['max_rss_mb']:.1f} | {r['reload_max_error']} |"
    )
table = (
    "| Run | Patch | Steps | seconds/step | max observed RSS MiB | reload max error |\n|---|---:|---:|---:|---:|---:|\n"
    + "\n".join(rows)
)
write(
    "GAN_TRAINING_VALIDATION.md",
    f"""# Actual CPU training validation

All runs use real read-only Real-IAD RGB/masks and GT heatmaps, batch 1, FP32, workers0.
The first 10-step smoke completed real G/D forward, separate backward/optimizer steps,
checkpoint save/reload and generated output. Subsequent current-manifest evidence:

{table}

All completed step logs record finite losses and valid nonzero G/D gradients. All measured
background MAE values are zero by hard composition. Generator and discriminator weight
changes are nonzero; exact sums and final losses are in each run summary.
50→100-step resume replay gives G and D maximum weight differences 0 (resume_replay.json).
CPU RAM protection was respected. GPU allocated/reserved VRAM is unmeasured.

Tiny has {patch["patch_pairs"]} patch-reference combinations (normal references and real defect
references counted separately); {patch["unique_normal_products"]} distinct normal products,
{patch["unique_defect_products"]} distinct defective products. Repeated references are not
independent defect observations. At 128px 59 combinations remain; at 256px 57 remain.
This is below the proposed 128–256 distinct-patch Pilot target; no data was fabricated.

The first 128px attempt stopped with a mask exceeding candidate ROI because eligibility had
only been tested at 64px. It saved a checkpoint but is NOT counted as successful Pilot evidence.
The correction audits 64/128/256 independently, records 7/9 exclusions and retains a regression
test. The validated 500-step Pilot completed after correction. Prior exploratory thread runs
could overlap Tiny and are excluded from thread recommendations; clean sequential runs are used.

No convergence, detector gain, physical realism, or full-benchmark quality claim follows from
these short runs. The Global discriminator has shape tests, but no 8GB GPU training profile.
""",
)
write(
    "GPU_MEMORY_REPORT.md",
    f"""# CPU resource measurements; GPU validation pending

Actual torch {runs["cpu_tiny"]["environment"]["torch"]}; CUDA build=None; CUDA available=false.
Actual WSL allocation: 4 logical / 2 reported physical CPUs, RAM about 9.7 GiB.
No NVIDIA training GPU was available. Intel integrated graphics is not used for torch training.
No CUDA wheel was installed. CPU tests do not measure 8GB GPU memory.

Clean sequential 64px real-data 10-step runs:

| Intra threads | seconds/step | max observed RSS MiB |
|---:|---:|---:|
"""
    + "\n".join(
        f"| {r['threads']} | {r['mean_step_seconds']:.4f} | {r['max_rss_mb']:.1f} |" for r in thread
    )
    + f"""

Use four threads by these measurements; six oversubscribes the four visible logical CPUs.
Inter-op=1, OpenCV=1, OpenBLAS=1; DataLoader workers0, pin_memory false, FP32.
Budget: process-tree RSS <=3072MiB, system available >=1536MiB; per-step checks, bounded
steps/time, graceful SIGINT/SIGTERM at step boundary and final checkpoint. RSS is sampled,
not an operating-system high-water guarantee. Memory-guard behavior has unit coverage;
no deliberate system OOM or Windows/WSL configuration changes were performed.

128px Pilot: {runs["cpu_pilot_validated"]["mean_step_seconds"]:.4f}s/step,
{runs["cpu_pilot_validated"]["max_rss_mb"]:.1f}MiB max observed RSS, 500 steps in
{runs["cpu_pilot_validated"]["duration_seconds"]:.1f}s including end validation/checkpoints.
At the same dataset/model/config, 1,000 CPU steps would be about
{runs["cpu_pilot_validated"]["mean_step_seconds"] * 1000:.0f}s of measured step work, plus overhead.
This is not a full 30K or GPU estimate. GPU memory and training time cannot be estimated from
these CPU measurements with confidence and are left UNMEASURED.

On teammate GPU use environments/install_gpu.sh with the driver-compatible official CUDA
wheel index, then .venv-gpu/bin/hcgan profile --device cuda --patch-size 128 (and 256),
with batch1/2/4. GPU profile defaults base32/max256, AMP on; CPU defaults base16/max128.
Record peak allocated/reserved VRAM; target <=7GiB. Global discriminator needs its own profile.
Local CUDA profile commands exited 2 with an actionable CUDA-unavailable error as expected.
""",
)
write(
    "TRAIN_HEATMAP_REPORT.md",
    f"""# Train-only GT heatmap rebuild

Scope: {state["scope"]}. {state["selected_images"]} selected images from existing source Train;
130 train and 30 product-disjoint internal validation images. No original Validation/Test used.
Built {heat["groups"]} groups: 1 base toothbrush/C1 plus 3 existing defect-class maps.
Path: artifacts/heatmaps/toothbrush/C1/maps.npz and class_*/maps.npz; PNG overview beside each.
The requested final 150 base maps are BLOCKED_BY_MANIFEST; they have not been fabricated.

64×64 occupancy_positive/known/unknown are integer COUNTS. A positive is any original source
foreground pixel in the cell. Known requires a reliable normal label or provided NG mask and
candidate surface exposure; missing NG labels add unknown rather than normal. H=positive/known;
known0 is NaN and excluded by every policy. Confidence=min(known/5,1), rare=confidence*(1-H)^2;
unseen=known>=5 and positive0. Class maps use the same known observations; other known classes
are negative for that class, while missing NG labels stay unknown. Group fingerprints permit
restart at completed groups; no entire source image collection is cached.

Coordinate frame is normalized original full image, not physically registered ROI. Local heat
channels are resized to original shape and cropped using the exact RGB patch box. 448,64 and
patch transform contracts are tested. Raster BBox tests: 621 PASS and 3 subpixel shapes vanished
under nearest-neighbor resize; these are explicitly reported, never relabeled as normal.
SPADE adaptive max pooling preserves surviving one-pixel input support. Source surface masks
are heuristic REVIEW_REQUIRED; ROI alignment does not establish physical correspondence.
""",
)
write(
    "DATA_LEAKAGE_REPORT.md",
    f"""# Product split audit

DEV_ONLY source: {state["metadata"]}; SHA256 {state["source_sha256"]}.
Source selection is old Train only. {state["selected_products"]} declared product directories,
{state["selected_images"]} C1 images; 130 train, 30 internal-validation products. Product overlap=0.
Source image paths and products are validated for duplicate/cross-split identity. Derived patches
refer only to train products and inherit their split. Existing 141 IDs are unchanged.
Common 30K manifest is absent, so overlap with its future splits cannot yet be audited.
Reinitialize model weights for final benchmark runs; do not reuse DEV_ONLY checkpoints.
Declared source product grouping is preserved, but actual physical identity across serial/status
folders has no independent proof. Synthetic samples stay DEV_ONLY_SYNTHETIC and single-view.
YOLO export leaves validation unset; it never assigns the same generated images to train/val.
""",
)
write(
    "MORPHOLOGY_ANALYSIS_REPORT.md",
    f"""# Real mask morphology

{patch["instances"]} connected components measured from 80 selected NG masks (including internal
validation for descriptive audit only). Class identity comes from conflict-resolved category/type
metadata and the 141 mapping, not grayscale intensity. Existing full-dataset reviewed mask policy
has values 0..255 with foreground>0; original masks are never altered. Explicit semantic value
mapping is supported for other encodings; unmapped values fail rather than collapse classes.

Instance outputs: ID/image/product/category/view/class, mask area, original exclusive BBox,
centroid, perimeter, aspect ratio, regionprops orientation (radians from vertical axis),
circularity, solidity, skeleton pixel length, area/length width estimate, ROI-relative area.
Length/width are pixel proxies, not calibrated metrology. BBoxes matched existing source box sets
exactly for all 80 images (reports/bbox_source_comparison.csv).

{patch["patch_pairs"]} accepted unpaired patch-reference combinations; {len(patch["failures"])}
train NG candidates have no compatible normal candidate ROI and are explicitly excluded.
Packed ROI cache is bounded (~8MiB for 64 masks); RGB images are decoded lazily.

Procedural condition masks: ellipse, polyline, cubic Bezier, branching, lattice-gradient Perlin,
irregular polygon and compound; existing masks support scaling, rotation, elastic displacement,
erosion/dilation and skeleton modification. Seed determinism tested. These are condition masks,
not GAN texture outputs. Morphology scalar calibration and physically valid class assignments
need review. Novel forms have separate synthetic IDs and never change the 141 classes.
""",
)
write(
    "GAN_ARCHITECTURE_REPORT.md",
    """# Implemented model and loss contracts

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
""",
)
qc = []
for folder in ["synthetic", "unseen", "custom", "novel", "pilot"]:
    summary = load(f"artifacts/{folder}/generation_summary.json")
    quality = pd.read_csv(ROOT / f"artifacts/{folder}/synthetic_quality_report.csv")
    qc.append(
        {
            "folder": folder,
            "generated": summary["generated"],
            "requested": summary["requested"],
            "trained_steps": summary["trained_steps"],
            "statuses": quality.quality_status.value_counts().to_dict(),
        }
    )
write(
    "QUALITY_CONTROL_REPORT.md",
    "# Generated real-training outputs and quality\n\n"
    + json.dumps(qc, indent=2)
    + """

Every output includes source product/image reference, target/change masks, BBox, conditions,
checkpoint SHA256, manifest/heatmap version, seed, class/synthetic ID, scope, quality status and
single-view warning. Checks cover shape/finite/range, mask/BBox/ROI validity, measured change,
background MAE/SSIM, inner boundary change, size, quantized near-duplicates and class mapping.
Latent sensitivity has a model test; dataset diversity and learned texture realism remain unproven.

Rare: 12/12; Unseen: 10/12 with two explicit unsupported placements; custom Hybrid 4/4;
novel Compound 4/4; 500-step Pilot Rare 8/8. All are DEV_ONLY. No physical-quality APPROVED samples.
Pilot rare_42_000000 was visually inspected and REJECTED for cyan/purple chromatic residual and
boundary artifacts. Other outputs need team review; passing numeric checks is not realism.
COCO and YOLO development exports were executed for the 12 REVIEW_REQUIRED baseline samples,
with --include-review, and preserve all 141 category IDs. This is not an approved training release.
YOLO validation is deliberately unset until separate product-disjoint validation is supplied.

Manual comparison PNG panels are in artifacts/*/*_review.png. Procedural sampling previews are
separate from GAN outputs. Do not add these defects to normal-only anomaly-detector training.
""",
)
write(
    "FINAL_TRAINING_READINESS.md",
    f"""# Final readiness — BLOCKED_BY_MANIFEST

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
4. Source metadata: {source["metadata_images"]} images, 30 categories, {source["provided_masks"]}
   provided masks, {source["missing_ng_masks"]} unmasked NG. Full metadata and prior integrity evidence
   audited; all original pixels were NOT re-decoded. Dataset source SHA recorded.
5. Existing taxonomy found: ~/MV/inference/classes_141.json, 111 defect + 30 OK classes.
   SHA256 {state["taxonomy_sha256"]}. Existing IDs preserved.
6. Rebuilt one DEV_ONLY train-only base + three class heatmaps, not final 150. Observation
   exposure uses heuristic ROI and trusted metadata; registration and surface validity need review.
7. U-Net/condition encoder/heat encoder/SPADE/residual-alpha/optional attention/local and global
   discriminator implemented; independent losses and bounded training/checkpoints implemented.
8. Actual real-data CPU training and memory:

{table}

9. 50→100-step checkpoint replay is exact for G/D; reloaded generation equals original output.
   64/128/256 resolution eligibility is 66/59/57 combinations. Source products: 32 normal, 13 NG.
   This is NOT 66 independent defective products; 49 unsupported train NG candidates excluded.
10. Generated outputs: Rare12, Unseen10, Hybrid4, novel4, Pilot8. One visually inspected Pilot
    sample rejected for obvious color artifacts. Remaining samples REVIEW_REQUIRED or novel
    evaluation only; no physical-quality approval. COCO/YOLO development export executed.
11. GPU unavailable. CUDA128/256 commands fail clearly (expected); no VRAM or GPU step-time
    measurements. Teammate must validate batch1/2/4, AMP and global D separately on 8GB hardware.
12. Verification: {pytest}. Ruff check/format pass; 14 CLI subcommand help checks pass;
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
""",
)
status = """# Status

Final training state: **BLOCKED_BY_MANIFEST**. CPU development implementation and bounded real-data
training are verified. This does not imply final training, physical realism or 8GB GPU readiness.

| Phase | Status and evidence |
|---|---|
| 0 | DONE: independent project, CPU-only uv.lock/.venv; initial README and Git history preserved |
| 1 | DONE within documented search scope: 504 asset candidates, numeric arrays/source/split audit |
| 2 | Interface DONE; common 30K BLOCKED; existing 141 taxonomy found |
| 3 | Source metadata audit DONE; actual mask analysis restricted to DEV_ONLY subset; prior full audit reused |
| 4 | Code DONE, DEV_ONLY base1+class3 built; final150 BLOCKED_BY_MANIFEST |
| 5 | Candidate ROI and region-rule structure DONE; physical/manual verification PENDING |
| 6 | Six policies + complete-footprint/UNKNOWN/seed/distribution tests DONE |
| 7 | Procedural and source-mask transforms DONE; calibrated physical controls PENDING |
| 8–10 | Baseline/custom modules and losses implemented/tested; actual A6 10-step smoke DONE |
| 11 | Actual 10/100/500 CPU steps, finite gradients, checkpoint replay and bounded resources DONE |
| 12–14 | Learned generation, QC, review panels, COCO/YOLO development exports DONE; realism NOT APPROVED |
| 15 | Ablation configs DONE; full experiments intentionally NOT RUN |
| 16 | CPU64/128/256 validation DONE; GPU validation unavailable/PENDING |
| 17 | All14 CLI help + real executions and expected GPU error paths verified |
| 18 | All8 notebook workflows executed; only measured logs plotted |
| 19 | pytest and ruff pass; see reports/pytest.log and ruff logs |
| 20 | Local phase commits and documentation DONE; no remote changes/push |

An initial 128px attempt exposed resolution-specific ROI aliasing and was corrected with an
eligibility audit and regression test. The subsequent 500-step Pilot passed. One inspected
learned Pilot sample has visible color artifacts and is rejected; quality improvement remains.
Multi-category and full-benchmark analysis/training are pending, not claimed complete.

See reports/FINAL_TRAINING_READINESS.md for measured counts, exact commands, limitations and decisions.
"""
output("STATUS.md").write_text(status)
print("Final reports written")
