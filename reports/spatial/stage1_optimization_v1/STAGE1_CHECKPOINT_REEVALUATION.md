# 기존 Stage1 checkpoint 재평가

기존9개실험의best/final총18개checkpoint를수정없이로드했다. 모든threshold진단은해당내부Validation또는Train과적합집합에서수행했으며독립Test성능이아니다. threshold0.01~0.99는99구간의정확TP/FP로평가하고AP/PR은65536확률구간근사다. 원시logit분포의count/mean/std/min/max/4096구간과양성/음성확률분포를보존했다.

|실험|checkpoint|step|IoU@0.5|Dice@0.5|AUPRC|최대IoU|threshold|GT양성비율|예측양성비율|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|stage1_p0_encoder_decoder|checkpoint_best.pt|100|0.004622|0.009201|0.003791|0.004622|0.50|0.002184|0.299020|
|stage1_p0_encoder_decoder|checkpoint.pt|150|0.006062|0.012051|0.005251|0.006126|0.51|0.002184|0.266105|
|stage1_p1_view_embedding|checkpoint_best.pt|100|0.003741|0.007453|0.008998|0.012360|0.58|0.002184|0.553305|
|stage1_p1_view_embedding|checkpoint.pt|150|0.004122|0.008210|0.009314|0.012736|0.60|0.002184|0.505406|
|stage1_p2_cross_view_fusion|checkpoint_best.pt|100|0.005001|0.009953|0.005456|0.007339|0.49|0.002184|0.115624|
|stage1_p2_cross_view_fusion|checkpoint.pt|150|0.007183|0.014264|0.006228|0.008039|0.49|0.002184|0.126674|
|stage1_p3_highres_skip|checkpoint_best.pt|100|0.007507|0.014902|0.005854|0.008099|0.49|0.002184|0.143662|
|stage1_p3_highres_skip|checkpoint.pt|150|0.009815|0.019438|0.007275|0.009895|0.51|0.002184|0.171752|
|stage1_gate_single_image|checkpoint_best.pt|200|0.471188|0.640555|0.996787|0.932844|0.94|0.004604|0.009771|
|stage1_gate_single_image|checkpoint.pt|200|0.471188|0.640555|0.996787|0.932844|0.94|0.004604|0.009771|
|stage1_gate_single_product|checkpoint_best.pt|200|0.465088|0.634895|0.994918|0.922728|0.93|0.005423|0.011660|
|stage1_gate_single_product|checkpoint.pt|200|0.465088|0.634895|0.994918|0.922728|0.93|0.005423|0.011660|
|stage1_scale_100|checkpoint_best.pt|100|0.001856|0.003705|0.001974|0.002974|0.61|0.000850|0.252521|
|stage1_scale_100|checkpoint.pt|150|0.001820|0.003634|0.001959|0.002448|0.57|0.000850|0.266199|
|stage1_scale_300|checkpoint_best.pt|100|0.001610|0.003215|0.002298|0.003315|0.68|0.000850|0.384932|
|stage1_scale_300|checkpoint.pt|150|0.001690|0.003374|0.002473|0.003538|0.61|0.000850|0.375446|
|stage1_scale_1000|checkpoint_best.pt|100|0.001816|0.003626|0.002257|0.003388|0.58|0.000850|0.308502|
|stage1_scale_1000|checkpoint.pt|150|0.001708|0.003410|0.002414|0.003555|0.61|0.000850|0.376227|

단일이미지는C1지도만따로집계했다. 기존전체5시점합산값도원시JSONoriginal_all_views에보존했다. 나머지일반모델은독립6제품, Scale은고정60제품, 단일제품과적합은해당Train1제품이다. 분모가다른집합을같은성능표로순위매기지않는다.
P1의best-thresholdIoU0.012736/AP0.009314는P3의0.009895/AP0.007275보다높다. 따라서P3를최종구조로확정할근거가없다. 150step은수렴조건이아니다.
Scale1000은실제양성비율약0.085%대예측양성37.62%,Threshold최적화후에도최대IoU약0.00356이다. 일반화실패를threshold문제만으로설명할수없다.
품목별·크기별·평가유효픽셀수·PR그림·확률분포는각checkpoint하위review_private.json/pr_threshold.png에있다. best선정/threshold선정이같은Validation을사용하므로선택편향을명시한다.
출처: artifacts/spatial/stage1_optimization_v1/checkpoints/. 기존checkpoint/로그/분할은변경하지않았다.
