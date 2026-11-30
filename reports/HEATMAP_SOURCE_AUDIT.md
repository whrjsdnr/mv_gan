# Heatmap source audit

Primary reusable evidence: `/home/geonug/MV/outputs/windows_preserved_20261111_v1`.
Numerical arrays occupancy_known.npy, occupancy_positive.npy, presence_count.npy,
observation_count.npy; schema presence-v2, 64×64 grids by category/defect/view.
Generation: `/home/geonug/MV/mv_analysis/presence_heatmaps.py`; original coarse_occupancy via
`/home/geonug/MV/mv_analysis/legacy_bridge.py` and legacy/windows_snapshot coursework.
Split: prior windows-project Train NG ONLY, not the requested Benchmark30K split.
Coordinates: full image x/width,y/height; no crop or ROI registration.
occupancy_known = presence_count / n_known; occupancy_positive = presence_count / n_positive.
These are frequencies, not HCGAN count arrays. observation_count is a spatially constant
provided-mask count, not verified surface exposure. n_unknown excludes missing masks.
Known=0 is NaN. Empty provided masks count as known. No verified ROI or physical alignment.
Groups and denominators are in heatmap_groups.json and heatmap_summary.csv.
Reproduction possible with existing source metadata, policy and dataset; not rerun globally here.

Other spatial_*/occupancy_known.npy assets follow area-v1: inspect run metadata before use.
Model HVQ anomaly scores, RT-DETR boxes and GUI approximate surface projections are
separate categories. None is accepted as GT evidence. PNG colors are never inverted to counts.
See inventory for array dimensions/ranges and exact absolute paths.
