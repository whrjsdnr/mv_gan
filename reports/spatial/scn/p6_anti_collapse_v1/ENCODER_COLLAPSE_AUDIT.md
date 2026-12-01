# 특징 위치별 붕괴 범위

기존 P6 500/1000/1500/2000, seed42 초기 모델, P3/P5 최종 checkpoint를 동일 Validation60/300벡터로 평가했습니다. feature_metrics.csv와 각 audit의 metrics.json/pooled_features.npz가 수치 근거입니다. 원본 feature map 전체를 누적하지 않고 제품별 평균·2×2 grid·공간분산만 저장했습니다.

pooled는 Encoder 최종 map의 global mean, token은 View Embedding 이후, projection은 최종 head, fusion은 join 이후, decoder는 decoder에 전달되는 bottleneck입니다. fusion과 decoder 입력이 동일한 구조에서는 값이 같은 것이 정상입니다. skip feature 전체를 복원하거나 정렬한 지표가 아닙니다.

검색 후보에서 자기 자신과 동일 시점을 제외합니다. Validation60이면 각 query의 후보236개/정답4개로 무작위 top1=1/60입니다. top5 무작위 확률은 실제 후보 수의 조합으로 계산합니다. 같은 카테고리 내부에서도 실제 후보/정답 수를 재계산하며, 작은 후보 집합에서는 top5가 포화할 수 있습니다. 동률/float 정밀도가 작은 차이를 순위로 만들 수 있어 retrieval만으로 선택하지 않습니다.

cosine positive/negative gap은 모두 cross-view 후보에서 계산합니다. 기존 auxiliary_review는 negative에 동일 시점도 포함하므로 기존 gap 수치와 직접 같지 않습니다. raw STD/normalized STD/effective rank/singular values를 함께 기록합니다. PCA는 실제 최종 projection으로 계산하고 색은 시점입니다. 이것을 새로운 제품 군집의 정답으로 해석하지 않습니다.
