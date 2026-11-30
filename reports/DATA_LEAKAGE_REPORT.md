# Product split audit

DEV_ONLY source: /home/geonug/MV/outputs/filename_class_resolution_v1/image_metadata_with_split.csv; SHA256 54c17f59240ed917a8801afe6512faade98df5e7f3e26139d718b9eba20e1620.
Source selection is old Train only. 160 declared product directories,
160 C1 images; 130 train, 30 internal-validation products. Product overlap=0.
Source image paths and products are validated for duplicate/cross-split identity. Derived patches
refer only to train products and inherit their split. Existing 141 IDs are unchanged.
Common 30K manifest is absent, so overlap with its future splits cannot yet be audited.
Reinitialize model weights for final benchmark runs; do not reuse DEV_ONLY checkpoints.
Declared source product grouping is preserved, but actual physical identity across serial/status
folders has no independent proof. Synthetic samples stay DEV_ONLY_SYNTHETIC and single-view.
YOLO export leaves validation unset; it never assigns the same generated images to train/val.
