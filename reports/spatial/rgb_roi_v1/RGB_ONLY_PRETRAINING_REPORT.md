# 엄격한RGB 전용 사전학습 검증

Stage1은RGB 공간 특징, Stage2는Heatmap/형태/유형/공유latent 조건부 생성으로 분리한다. Stage1의새 실험은ROI와XY까지입력하지않는3채널이다. Category/Heatmap/Canonical/Morphology/DefectType/Latent모듈이없다. 기존Stage1P0~P6/D0~D6와별도이름이다.

기존D0~D3는ROI+XY입력이고D3의융합구조도달라수치재사용은불가하다. D4는HeatmapEncoder가포함돼Stage1필수실험이아니다. 기존Encoder/Decoder/Trainer코드는재사용했으나새3채널첫Conv가달라기존가중치를그대로이식하지않았다.

새P0: 실제PCB C3한이미지,160step,IoU0.815365/Recall1.0/TP1263·FP286·FN0. 최대RSS666.35MiB. 정답mask는loss에만사용하고나머지4시점은읽거나fusion하지않는다. 일반화성능이아니다.

|새실험|차이|실제step|내부Val IoU@0.5|AUPRC(exactfloat32)|
|---|---|---:|---:|---:|
|p1_shared5|공유Encoder/Decoder|30|0.003612|0.007225|
|p2_view|+ViewEmbedding|30|0.009539|0.006492|
|p3_fusion|+GatedConcatJoin|30|0.002189|0.007564|
|p4_highres|+448고해상도RefineSkip|30|0.002198|0.018012|
|p5_bce|gated / Loss비교|30|0.002615|0.024708|
|p5_weighted_bce|gated / Loss비교|30|0.002186|0.019443|
|p5_dice|gated / Loss비교|30|0.002222|0.006557|
|p5_focal|gated / Loss비교|30|0.002513|0.017076|
|p5_tversky|gated / Loss비교|30|0.002247|0.005197|
|p5_focal_tversky|gated / Loss비교|30|0.002504|0.018315|

P4의15step시간중단상태/가중치를별도보존한뒤optimizer/RNG재개로30step을완료했다. P5WBCE+Dice는동일P4결과를재사용했다. 모든결과는동일Train18/내부Val6/seed42/30step이며수렴한최종구조순위를뜻하지않는다. P0의경우만최대200step내목표달성시조기종료했다.
새8개회귀시험에서실제동일RGB의Heatmap/ROI메타데이터변경이출력에영향을주지않음(정확히동일)을검증했다. 새GenerationROI/prior는읽지않는다.
RGB-onlyStage1가중치와3채널Encoder를실제로내보냈다. 기존6채널MVSCN초기Conv와shape가맞지않아무단0padding/이식하지않는다. Stage2Adapter는별도검토가필요하며공동계약/팀원GAN은수정하지않았다.
근거: runs/spatial/rgb_only_v1, artifacts/spatial/rgb_roi_v1/rgb_study_final, encoder_export.
