# 단일 실제 이미지 과적합 검증

D0는 실제 Train 제품 `pcb/NG/HS/S0001`의 C3(448×448, GT양성1,263px)를 사용했다.
기존 ImageSpatialEncoder + SpatialConditionDecoder만 재사용하여64,746파라미터의
최소 모델을 만들었다. 입력은 실제 RGB와 이미지 기반 ROI·정규좌표뿐이며 GT mask·prior·view embedding·
품목 embedding·fusion·visibility는 입력/경로에 없다. 전체 제품 해상도를 낮추지 않았다.

| 실행 | Optimizer steps | IoU@0.5 | Recall | TP/FP/FN | 파라미터 변화L1 | 재로드logit 오차 |
|---|---:|---:|---:|---|---:|---:|
|D0|110|0.809097|1.000000|1263/298/0|1288.913235|0.0|
|D0 재개|110→111|0.846515|1.000000|1263/229/0|6.359887|0.0|

초기 목표IoU≥0.8/Recall≥0.9를 만족했다. RGB/GT/확률/이진예측 패널에서 실제 스크래치 위치와
예측이 일치함을 확인했다. 목표영역보다 두껍게 예측하는 FP는 남아 있다.

AdamW lr0.003, weight_decay0, Weighted BCE+Dice, seed42를 사용했다.
pos_weight=118.358067064830는 실제 Train70유효시점에서 산정했으며 Validation/Test를 사용하지 않았다.
원래 E0의 lr0.0002와 다르고, 데이터 수와 모델도 다르므로 이 성공만으로 원래 실패의 단일 원인을
Weighted BCE로 확정하지 않는다. 불균형을 다루는 손실과 단순화된 학습 조건에서 학습 가능함을 확인한 것이다.

D0 전체 측정 37.766초, sampled Peak RSS 647.441MiB였다.
시간은 체크포인트·그림 등 후처리를 포함하고 step 로그는10step마다 평가 비용도 포함한다.
총초/step을 순수 Forward+Backward benchmark라고 해석하지 않는다.
실제 재개는 optimizer/RNG/모델/데이터 버전 확인 후 추가1step을 수행했고
RSS 589.305MiB였다. 재로드 오차0은 같은 가중치 추론 복원이며,
이 검사만으로 서로 다른 스레드에서의 완전한 학습 궤적 동일성을 주장하지 않는다.

개발 실행은 최대600step/600초·RSS3GiB·최소가용RAM1.5GiB로 제한했다.
기준 통과에 따라110step에서 조기 종료했다. 전체 데이터/30품목 본 학습은 실행하지 않았다.

주의: 선택한 PCB의 Crop은 annotation-assisted 플래그가 있다. 일반화/독립Test/정상제품기반
불량위치생성/물리적 멀티뷰 대응 능력을 검증한 결과가 아니다.
근거: `artifacts/spatial/scn/rootcause_D0_v1` 및 `rootcause_D0_resume_v1`.

## 손실 가중치 대조군 (같은 step만 비교)

같은 실제C3/최소모델/seed42/CPU4threads/lr0.003에서 Weighted BCE+Dice를
BCE+Dice로만 바꾼 추가 대조군을 실행했다. 이 실행은180초 제한으로54step에 중단되어
110step 결과와 직접 비교하면 안 된다. 최종54step IoU0.591489/Recall0.990499,
재로드 오차0이며 gradient와 파라미터 업데이트가 유효했다.

동일한 **50step** 로그에서 Weighted BCE+Dice는IoU0.637879/Recall1.0,
BCE+Dice는IoU0.408883/Recall0.991291이었다. 해당 단일 영상 조건에서 가중치가 학습을
빠르게 한 근거지만, 비가중 손실도 학습하고 있었다. 따라서 기존 큰 모델/다제품/다른학습률의
실패를 '불균형 때문에 반드시 전부음성 최적해'라고 확정할 수 없다.
이 두 실행의 속도는 CPU부하가 달라 직접 비교하지 않는다.
근거: `rootcause_D0_bce_control_v1` (실제소스전체/uv.lock 스냅샷 포함).
