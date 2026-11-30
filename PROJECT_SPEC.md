# HCGAN specification

HCGAN is an internal research name. Local goal: actual Real-IAD CPU GAN optimization and
trained-generator output under bounded resources, with transfer to an 8GB GPU later.
Existing MV and agent projects and their datasets are read-only. Full training is not authorized.

Final benchmark contract: RealIAD-Benchmark30K-v1, 30 categories, 6,000 product groups,
30,000 images, five views/product, train/validation/test=21,000/4,500/4,500. Existing
141 IDs (111 defects + 30 OK) remain unchanged. No independent final 30K sampling.
Missing benchmark manifests block final readiness while DEV_ONLY work continues.

All lazy-loaded normal/defective patches are unpaired products. Real images are adversarial
examples, never pixel reconstruction targets. Internal validation comes from source train,
with product disjointness. DEV_ONLY checkpoints cannot be used for final benchmark claims.
