# Manifest contracts

Generated CSV files and personal state are ignored. Rebuild with prepare-data, build-heatmaps,
analyze-morphology. taxonomy.json preserves existing IDs and is safe to version.

Source schema: image_path, mask_path (relative to data root; empty = missing), product_id,
category, view (C1..C5), status (OK/NG), defect_type, split (train/validation/test).
Image labels are conflict-resolved metadata; no filename-only class override.
Common master additionally must meet the 30K/6000-product/30-category/complete-five-view contract.
The original master SHA256 and taxonomy SHA256 are recorded; only its train portion is used.
Internal GAN validation uses source train product IDs only, separately named internal_validation.

Derived gan_normal_train/gan_defect_train/gan_validation retain source IDs, original source_split,
scope, image_id, class_id. gan_patch_manifest stores two unpaired product references and original
XYXY-exclusive crop; no assertion of physical correspondence. gan_defect_instances stores pixel
morphometry with one row per connected component. gan_roi_manifest marks candidate ROIs REVIEW_REQUIRED.
patch_size_eligibility.json records valid 64/128/256 placements; discarded resolution-specific
candidates are counted in run summaries. gan_manifest_sha256.json identifies all derived CSVs.

No source Validation/Test is exposed to GAN optimization. DEV_ONLY weights remain ineligible for
final evaluation until common split overlap is audited; reset weights for final experiments.
