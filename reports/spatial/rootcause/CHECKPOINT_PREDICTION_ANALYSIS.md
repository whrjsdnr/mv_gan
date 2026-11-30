# 기존 Checkpoint 예측 분석

E0~E3 실제 checkpoint를 현재 호환 모델에 strict load하여 재추론했다. 같은 내부Validation6제품30시점을 사용했고 UNKNOWN3시점을 픽셀 평가에서 제외했다. 유효 양성은11,835px이다. 사용자 기존 표는 앞2제품10시점의1,007px이므로 아래 전체6제품 표와 분모가 다르다. E0 앞2제품 TP0/FP0/FN1007은 별도 재현했다. 앞2제품은 모두 bottle_cap(NG AK/S0004, OK/NORMAL/S0003)이며, 기존 표는 Fixture3품목 전체 평가도 아니다.

| 실험 | 학습step | IoU@0.5 | TP/FP/FN | AP(AUPRC) | Sweep 최고IoU | 선택threshold | 양성 평균확률 | 음성 평균확률 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
|E0|500|0.000000|0/0/11835|0.005220|0.007977|0.35|0.293557|0.273245|
|E1|145|0.000000|0/366/11835|0.004272|0.004559|0.4|0.387164|0.356859|
|E2|202|0.000000|0/5242/11835|0.009904|0.015524|0.45|0.388669|0.338966|
|E3|198|0.000000|0/0/11835|0.003060|0.002372|0.2|0.214530|0.211742|

0.001~0.95의24개 임계값을 검사했다. 각 임계값의 Precision/Recall/IoU/Dice와 PR 곡선, 정상/불량 픽셀 분포의 count/mean/std/백분위를 JSON에 기록했다. AP는 float32 확률을 전체 정렬하고 동점을 묶어 계산한다. PR 그림용 점만1024개 이하로 줄이며 AP 계산은 전부 사용한다.

각 제품의 세로8행·가로5시점 PNG에 원본 전처리RGB, GT, ROI후보, Train prior, raw logit, sigmoid probability, prediction@0.5, TP/FP/FN overlay를 기록했다. UNKNOWN을 빈 음성 정답으로 해석하지 않도록 열 제목에 표시한다. Logit 범위는 원시 JSON을 함께 확인한다.

해석: threshold를 낮추면 일부 TP가 생기지만 FP도 크게 늘어난다. 고정0.5의 실패만으로 gradient가 전혀 없다고 할 수 없고, 낮춘 threshold의 TP만으로 위치 예측 성공이라고 할 수도 없다. 최적 threshold는 같은 내부Validation에 맞춘 진단값이며 독립 Test 성능이 아니다.

서로 다른 step 수, 손실, 채널 설정이므로 엄밀한 모델 순위는 매기지 않는다. E4는 이번에도 실행하지 않았다. 기존 모델의 정상 제품 기반 불량 생성 능력은 검증하지 않았다.

근거: `artifacts/spatial/scn/rootcause_checkpoints_v1`(E0~E2, E3 중단분 보존), `artifacts/spatial/scn/rootcause_E3_v2`(E3 완료).
