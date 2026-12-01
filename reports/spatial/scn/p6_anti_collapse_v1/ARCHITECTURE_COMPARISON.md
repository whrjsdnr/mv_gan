# 개선 후보와 비교 조건

- A1: 기존 시점 token → Linear(c,c) → LayerNorm → GELU → Linear(c,c/2). L2 정규화는 InfoNCE 내부에서 적용합니다. Linear legacy는 기존 Stage1MVSCN을 유지합니다.
- A2: 같은 MLP이지만 View Embedding 이전 Encoder pooled 특징을 대조 경로에만 사용합니다. Decoder/View/Fusion 경로는 그대로입니다.
- variance: A2 + 서로 다른 제품의 평균 벡터를 L2 정규화한 뒤 분산 하한 hinge. 제품1개만 있을 때는0입니다. 현재 제품은 gradient가 흐르고 과거 bank는 detach되어 흐르지 않습니다. 이는 정식 VICReg가 아니며 detached cross-product bank 제약입니다. 정규화 때문에 단순 norm 확대는 손실을 회피하지 못합니다.
- fresh: A2 + 현재 Encoder로 계산한 서로 다른 실제 Train 제품2개의 5시점 graph. 다른 시점 같은 제품만 positive, 다른 제품만 negative로 pairwise InfoNCE. same_category 설정도 지원합니다. 같은 품목의 매우 비슷한 제품은 false negative가 될 수 있으며 물리적 불량 종류 판별 정답은 아닙니다.

avg/avgmax/2×2 grid pooling 설정을 구현했습니다. 성능 screening의 pooling은 avg로 고정합니다. 기존 가중치에서 세 pooling의 통계만 비교했고 별도 학습 비교는 NOT_RUN입니다. fresh는 negative5개이고 queue 후보는 최대64개이므로 loss 절댓값으로 순위를 정하지 않습니다.

공통 Encoder/Decoder 초기 가중치는 seed42 기존 모델에서 복사하고 신규 projection만 다르게 구성했습니다. 제품 방문 순서 hash(seed:epoch:productID), Train100/Validation60, cosine T_max2000, lr0.001→0.00005, mask1/contrastive0.1을 유지합니다. Fresh는 추가 제품 노출/연산량이 달라 동일 총 이미지 학습량 비교는 아닙니다.

Momentum Encoder(P6-C)는 NOT_RUN입니다. 추가 encoder 복사와 현재/EMA 두 경로의 연산 비용을 실제 측정하지 않았으므로 적합성을 주장하지 않습니다. Fresh2제품의 측정 RSS를 참고하되 이를 EMA 측정으로 대체하지 않습니다.

기존 P6 validation.jsonl에서 AP@100=0.00380858, AP@300=0.00535090을 확인했습니다. 새300step 후보를 기존2000step AP와만 비교하지 않도록 같은300step 기준도 사용합니다. 기존 P6 300step의 추가 특징 audit는 학습 없이 별도 출력에 수행합니다.

후속 Fresh 연속 실행은300/1000step에서 normalized STD≥0.003337(기존 P6 epoch5에서 측정된 값), 양의 전체/동일품목 Gap, 무작위보다 높은 전체 retrieval을 요구합니다. 이는 재붕괴 후보의 계산 낭비를 막는 잠정 게이트이며 성능 인증 기준이 아닙니다. Mask AP는 같은 학습량 baseline과 함께 비교하며 초기 AP만으로 표현 후보를 탈락시키지 않습니다. 연속 실행이므로 checkpoint 복구를 사용하지 않고, 중간 가중치를100step마다 저장합니다.
