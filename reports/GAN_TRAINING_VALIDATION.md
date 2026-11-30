# Actual CPU training validation

All runs use real read-only Real-IAD RGB/masks and GT heatmaps, batch 1, FP32, workers0.
The first 10-step smoke completed real G/D forward, separate backward/optimizer steps,
checkpoint save/reload and generated output. Subsequent current-manifest evidence:

| Run | Patch | Steps | seconds/step | max observed RSS MiB | reload max error |
|---|---:|---:|---:|---:|---:|
| cpu_tiny | 64 | 100 | 0.3044 | 506.8 | 0.0 |
| cpu_pilot_validated | 128 | 500 | 0.1539 | 566.7 | 0.0 |
| custom_a6_smoke | 128 | 10 | 0.2128 | 590.4 | 0.0 |
| cpu_256_validation | 256 | 3 | 0.3777 | 740.7 | 0.0 |

All completed step logs record finite losses and valid nonzero G/D gradients. All measured
background MAE values are zero by hard composition. Generator and discriminator weight
changes are nonzero; exact sums and final losses are in each run summary.
50→100-step resume replay gives G and D maximum weight differences 0 (resume_replay.json).
CPU RAM protection was respected. GPU allocated/reserved VRAM is unmeasured.

Tiny has 66 patch-reference combinations (normal references and real defect
references counted separately); 32 distinct normal products,
13 distinct defective products. Repeated references are not
independent defect observations. At 128px 59 combinations remain; at 256px 57 remain.
This is below the proposed 128–256 distinct-patch Pilot target; no data was fabricated.

The first 128px attempt stopped with a mask exceeding candidate ROI because eligibility had
only been tested at 64px. It saved a checkpoint but is NOT counted as successful Pilot evidence.
The correction audits 64/128/256 independently, records 7/9 exclusions and retains a regression
test. The validated 500-step Pilot completed after correction. Prior exploratory thread runs
could overlap Tiny and are excluded from thread recommendations; clean sequential runs are used.

No convergence, detector gain, physical realism, or full-benchmark quality claim follows from
these short runs. The Global discriminator has shape tests, but no 8GB GPU training profile.
