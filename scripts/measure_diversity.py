"""Measure fixed-condition diversity of an actually trained generator."""

import json
from pathlib import Path

import torch

from hcgan.common import setup
from hcgan.data import PatchDataset
from hcgan.models import Generator

setup(42, 4)
cp = Path("runs/cpu_pilot_validated/checkpoint.pt")
ck = torch.load(cp, weights_only=False, map_location="cpu")
g = Generator(**ck["config"]["model"])
g.load_state_dict(ck["generator"])
g.eval()
b = PatchDataset(128)[0]
outputs = []
with torch.no_grad():
    for _ in range(8):
        outputs.append(
            g(
                b["normal"][None],
                b["mask"][None],
                b["heat"][None],
                b["ids"][None],
                b["continuous"][None],
                torch.randn(1, g.latent),
            )["image"]
        )
mask = b["mask"][None]
differences = []
for i in range(8):
    for j in range(i):
        differences.append(float(((outputs[i] - outputs[j]).abs() * mask).sum() / (mask.sum() * 3)))
r = {
    "checkpoint": str(cp),
    "trained_steps": ck["global_step"],
    "fixed_source_and_condition": True,
    "distinct_latents": 8,
    "mean_pairwise_masked_rgb_mae": sum(differences) / len(differences),
    "minimum_pairwise_masked_rgb_mae": min(differences),
    "maximum_pairwise_masked_rgb_mae": max(differences),
    "interpretation": "Numeric latent sensitivity only; semantic diversity and physical realism unverified",
}
Path("reports/trained_latent_diversity.json").write_text(json.dumps(r, indent=2))
print(r)
