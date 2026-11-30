# Acceptance criteria

- [ ] Frozen common 30K manifest confirmed; train-only final 150 base heatmaps rebuilt.
- [ ] Reviewed surface ROI and physically plausible class-region rules.
- [ ] Measured 8GB GPU training memory <=7GB on the selected configuration.
- [ ] Human-reviewed learned defects and held-out quality/diversity evaluation.
- [ ] Full-training approval.

Development acceptance (evidence recorded in reports/FINAL_TRAINING_READINESS.md):
- Independent uv/CPU-only environment and Git; preserve existing README and source data.
- Source inventory, array statistics, generation code and split semantics documented.
- Immutable class IDs, lazy real-image loading, product-level internal split and hashes.
- UNKNOWN excludes missing NG labels, source pixels >0 preserved as support.
- Full mask fits ROI, deterministic samplers, procedural morphology clearly labeled.
- G/D backwards and optimizer steps; independent loss gradients; no unpaired pixel L1.
- Bounded real training, nonzero weight updates, checkpoint replay and generated artifacts.
- Quality checks/export keep DEV_ONLY and REVIEW_REQUIRED semantics.
- pytest and ruff pass; no CUDA validation claims from CPU results.
