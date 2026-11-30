# Stage1 학습/검증 메모리 분리

기존 Scale100/300/1000 checkpoint/로그를 보존했다. 기존 RSS 약3.4GiB는3GiB목표를 넘었으며, 그값을GPU검증으로 해석하지 않는다.

## 실제 재측정

같은 Scale1000 최종checkpoint를 사용하고 별도 새 프로세스에서 측정했다. CPU2threads/FP32/448×448/C1~C5/실제데이터다.

|구간|실제작업|sampled Peak RSS MiB|경과초|
|---|---|---:|---:|
|Train graph|실제1제품 forward+loss+backward, optimizer step 없음|1483.39|1.643|
|Validation|기존 고정60제품, streaming AP|595.07|40.395|

cold 프로세스값이므로 학습 allocator가남은 warm 검증이595MiB일것이라고 보장하지 않는다. 새학습은 training/validation phase RSS를따로기록한다.

원래검증은모든확률/GT를리스트로모은후concatenate하고AP계산을위해float64정렬/누적배열을여러개생성했다. 고정60제품의유효51,781,632px에대해정렬용int64하나만약395MiB다. float64 score/cumulative/precision/recall과복사본을합치면학습그래프보다큰피크가생길수있다. 과거위험경로를재실행해OOM을일으키지는않았다.

수정후10제품을넘는Stage1검증은65536개확률구간의누적통계를사용한다. 픽셀배열/이미지를전체보관하지않고AP만근사하며이진TP/FP/FN은정확히계산한다. 작은6제품/단일제품은기존exactfloat32AP경로를유지한다. 각결과에auprc_method를명시한다.

DataLoader workers0/이미지캐시없음, RSS3072MiB/가용RAM1536MiB보호를유지한다. 학습/진단은이번단계에서직렬실행했고다른세션을중지하거나변경하지않았다. 시간비교는현재WSL2의2core/4thread환경이며GPU8GB적합성검증이아니다.
