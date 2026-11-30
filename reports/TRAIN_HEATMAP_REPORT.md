# Train-only GT heatmap rebuild

Scope: DEV_ONLY. 160 selected images from existing source Train;
130 train and 30 product-disjoint internal validation images. No original Validation/Test used.
Built 4 groups: 1 base toothbrush/C1 plus 3 existing defect-class maps.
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
