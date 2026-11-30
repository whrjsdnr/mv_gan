# Generated real-training outputs and quality

[
  {
    "folder": "synthetic",
    "generated": 12,
    "requested": 12,
    "trained_steps": 100,
    "statuses": {
      "REVIEW_REQUIRED": 12
    }
  },
  {
    "folder": "unseen",
    "generated": 10,
    "requested": 12,
    "trained_steps": 100,
    "statuses": {
      "REVIEW_REQUIRED": 10
    }
  },
  {
    "folder": "custom",
    "generated": 4,
    "requested": 4,
    "trained_steps": 10,
    "statuses": {
      "REVIEW_REQUIRED": 4
    }
  },
  {
    "folder": "novel",
    "generated": 4,
    "requested": 4,
    "trained_steps": 10,
    "statuses": {
      "NOVEL_EVAL_ONLY": 4
    }
  },
  {
    "folder": "pilot",
    "generated": 8,
    "requested": 8,
    "trained_steps": 500,
    "statuses": {
      "REVIEW_REQUIRED": 7,
      "REJECTED": 1
    }
  }
]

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
