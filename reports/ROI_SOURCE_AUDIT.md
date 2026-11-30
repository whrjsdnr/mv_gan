# ROI source audit

Existing MV outputs/adaptive_crop_full_v1/final_crop_manifest.csv and
outputs/adaptive_crop_applied_20261117_v1 contain crop decisions; generation code
mv_analysis/crop_manifest.py, object_aware_crop.py, scripts/generate_full_crop_manifest.py.
XYXY_EXCLUSIVE_ORIGINAL_PIXELS is documented by the existing adapter.
A crop rectangle is not a surface mask. HCGAN currently uses border-Lab-distance,
Otsu + largest component as an independent PROPOSED surface mask; all require review.
No 30-category physical allowed/forbidden rules have been asserted.
Common 448 preprocessing and GAN patches use explicit crop/resize contracts; no physical
multiview correspondence or 3D GUI geometry is inferred.
