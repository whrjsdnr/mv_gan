# Real mask morphology

156 connected components measured from 80 selected NG masks (including internal
validation for descriptive audit only). Class identity comes from conflict-resolved category/type
metadata and the 141 mapping, not grayscale intensity. Existing full-dataset reviewed mask policy
has values 0..255 with foreground>0; original masks are never altered. Explicit semantic value
mapping is supported for other encodings; unmapped values fail rather than collapse classes.

Instance outputs: ID/image/product/category/view/class, mask area, original exclusive BBox,
centroid, perimeter, aspect ratio, regionprops orientation (radians from vertical axis),
circularity, solidity, skeleton pixel length, area/length width estimate, ROI-relative area.
Length/width are pixel proxies, not calibrated metrology. BBoxes matched existing source box sets
exactly for all 80 images (reports/bbox_source_comparison.csv).

66 accepted unpaired patch-reference combinations; 49
train NG candidates have no compatible normal candidate ROI and are explicitly excluded.
Packed ROI cache is bounded (~8MiB for 64 masks); RGB images are decoded lazily.

Procedural condition masks: ellipse, polyline, cubic Bezier, branching, lattice-gradient Perlin,
irregular polygon and compound; existing masks support scaling, rotation, elastic displacement,
erosion/dilation and skeleton modification. Seed determinism tested. These are condition masks,
not GAN texture outputs. Morphology scalar calibration and physically valid class assignments
need review. Novel forms have separate synthetic IDs and never change the 141 classes.
