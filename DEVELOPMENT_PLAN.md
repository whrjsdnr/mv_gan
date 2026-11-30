# Development plan

1. Audit environment, source assets, taxonomy and benchmark manifest availability.
2. Create DEV_ONLY product-disjoint CPU subset if benchmark contract is unavailable.
3. Rebuild train-only GT grids; analyze masks; reject unsupported ROI placements.
4. Validate baseline and custom model gradients, then actual 10-step and 100-step CPU runs.
5. Compare 2/4/6 threads in separate processes. Run a bounded 128px pilot only after measurements.
6. Generate learned image samples, manual review panels, automated QC and development exports.
7. Validate tests/lint/checkpoint resume; record limits rather than inventing performance.
8. Receive final common manifest and review ROI/physical conditions. Repeat full train analysis.
9. Teammate validates 8GB GPU patch128/256, batch1/2/4 and measures peak allocated/reserved VRAM.
10. User authorizes full training and controlled ablations after prerequisite validation.

Architecture A0–A7 is in configs/experiments; no full ablation training here. CPU smoke/pilot
are development tests and do not establish model quality. Multi-category and extended training
require favorable measurements and richer reviewed ROI coverage; remain explicit follow-ups.
