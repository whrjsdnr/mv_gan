# P6 대조 학습 붕괴 원인 분석

상태: PARTIALLY_VERIFIED. 기존 checkpoint 및 로그는 읽기만 했습니다. 정상 제품의 생성 능력이나 물리적 3D 대응을 검증한 실험이 아닙니다.

## 재현된 사실

P6 최종 Validation projection normalized STD=0.00025915로 기존 보고와 일치합니다. 동일 제품/다른 제품 cosine이 모두 거의1입니다. 실제 마지막 metrics.jsonl의 contrastive loss는 **4.17440319**이며 보고된 약4.170995와 다릅니다. 로그의 실제 제품 방문 순서와 FIFO64를 재구성한 최종 유효 negative64, 동일 제품 제외0, 중복0에서 ln65=4.17438727, 차이는+0.00001592입니다. historical_queue_counts.json에 전 step 값을 기록했습니다.

Encoder global pooled STD도 초기0.016052에서 최종0.000165로 줄었습니다. 따라서 projection만의 문제가 아닙니다. 그러나 bottleneck 공간 분산은 최종 약0.121897로0이 아니고 2×2 grid 특징은 global mean보다 다양성이 남아 있습니다. 'Encoder 전체 픽셀이 동일해졌다'고 판단하지 않습니다.

View Token과 decoder 입력의 STD는 상대적으로 크지만 cross-view 제품 retrieval은 무작위 수준입니다. 시점별 상수 차이가 분산을 크게 만들 수 있습니다. 시점 정보를 유지하는 공간 경로와 제품 대조 경로를 분리할 근거입니다. 초기 모델에서도 view token retrieval이 낮았으므로 View Embedding 하나만이 붕괴의 단독 원인이라는 인과 주장은 하지 않습니다.

## 아직 인과 확인이 필요한 가설

기존 queue는 detach한 예전 projection 평균을 사용하며 momentum encoder가 없습니다. 옛 checkpoint에는 queue가 저장되지 않았으므로 당시 벡터의 age별 drift/분포를 복원할 수 없습니다. checkpoint500과2000에서 같은 실제 제품을 다시 인코딩한 drift는 시간에 따른 표현 변화의 증거이며, 당시64step queue의 stale 정도와 동일하지 않습니다.

Leave-one-out 평균은 시점 고유 차이를 평균화하고, view embedding이 우세한 입력에서 쉬운 평균 해를 만들 가능성이 있습니다. pairwise/fresh 후보는 목적함수와 negative 수가 달라져 동일 loss 절댓값을 직접 비교하지 않습니다. 각 로그의 실제 negative 수 기준 ln(1+N)과 차이를 봅니다.

## 동일 ID bank 교체로 확인한 실패 메커니즘

신규300step 후보의 실제 저장 bank에서8개 제품을 고르고, 고정된 같은 checkpoint로 같은8개 제품을 다시 인코딩했습니다. anchor/positive·제품ID·Negative 수를 고정해 bank freshness만 바꾼 추론 진단입니다.

|후보|저장 bank loss|현재 재계산 loss|동일 logit 기준 ln9|저장 bank 분산손실|재계산 분산손실|
|---|---:|---:|---:|---:|---:|
|A1|0.561194|2.199757|2.197225|0.001013|0.061500|
|A2|0.452223|2.197222|2.197225|0.000532|0.061492|
|분산 규제|0.150536|2.197222|2.197225|0.000839|0.061493|

저장 bank의 일부 제품은 같은 현재 모델 표현과 cosine이 음수일 만큼 방향이 바뀌었습니다. 현재 모든 제품 표현이 비슷해도 과거 표현을 구별하면서 낮은 대조 손실과 낮은 bank 분산 손실을 얻을 수 있었습니다. 따라서 **낮은 queue InfoNCE와 detached bank variance loss를 정상 표현 학습의 증거로 쓸 수 없습니다.** 단순 norm 증가 문제와도 다릅니다. 분산 손실은 norm에 불변인데 stale 방향 차이 때문에 평가가 속았습니다.

이 실험은 A1/A2/분산 후보에서 재현한 실제 메커니즘입니다. 기존 P6 당시 Queue는 없어 원래 P6의 유일한 원인이라고 단정하지 않습니다. View Embedding 전후, GAP/grid, gradient 충돌 등 다른 요인은 별도 근거로 유지합니다. Fresh 후보는 실제 현재 두 제품을 계산해 이 stale 경로를 제거합니다. pairwise positive 변경과 negative 개수 차이도 있어 Fresh의 모든 효과를 freshness 하나에 귀속하지 않습니다.
