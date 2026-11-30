# 모듈별 단계적 과적합 검증

대상은 실제 Train PCB 제품1개(C1~C5, 총GT5,442px)다. 모든 시점 mask가 관측되어 있으며 본 연구의 동일 물리 불량 대응 정답이 확보됐다는 뜻은 아니다. D0 단일이미지 성공 후 D1부터 순서대로 검사하고, 게이트 미통과 시 추가를 중단했다. 원래 E0~E4 실험과 새 D0~D6 단계를 혼용하지 않는다. 원래 E4는 미실행 상태를 유지한다.

|단계|정확한 차이|steps|IoU@0.5|Recall|파라미터|Peak RSS MiB|경과초|판정|
|---|---|---:|---:|---:|---:|---:|---:|---|
|D1|공유 Image Encoder+Mask Decoder, 각 시점 독립 readout|150|0.808498|1.000000|64746|1535.25|166.94|게이트 통과|
|D2|D1 + View Embedding|160|0.829774|0.999632|65386|1577.80|160.61|게이트 통과|
|D3|D2 + Gated Cross-view Fusion|160|0.809701|1.000000|155755|1586.95|180.96|게이트 통과|
|D4|D3 + CNN Heatmap Encoder|180|0.842946|0.999081|178123|1628.66|378.65|게이트 통과|
|D5|D4 + 관측 존재 Visibility BCE(0.2)|126|0.656058|1.000000|178252|1703.38|484.83|TIME_LIMIT|
|D6|전체 baseline MV-SCN|—|—|—|—|—|—|D5 미통과로 실행 안 함|

D0는110step IoU0.809097/Recall1.0으로 통과했다. D1~D4는 목표IoU0.8/Recall0.9를 달성했다. D5는126step에서480초 제한으로 중단했다. 저장 가중치를 다시 읽은 **실제 최종 IoU0.656058/Recall1.0**이다. 마지막 학습 로그120step의IoU0.640461과 구분한다. 시간에는 마지막 optimizer 원자 작업/저장/그림까지 포함돼 약484.83초가 됐다.

## 통제와 제한

- seed42, 448px, AdamW lr0.003, weight_decay0, Weighted BCE+Dice, 실제Train에서 계산한pos_weight118.358을 유지했다. 각 단계는 처음부터 같은seed로 시작하며 이전 단계 가중치로 워밍업하지 않았다. CPU2threads, workers0, FP32, 제품batch1이다.
- D1~D5는 기존 Encoder/Decoder를 재사용한다. D3의 fusion은 시점 전역 벡터를 더하는 방식이다. 기존 전체 MVSCN의 join/품목/위치 embedding까지 모두 포함한 구조와 같다고 주장하지 않는다. D6에서 그 차이를 검사할 계획이었으나 실행하지 않았다.
- D4는 검토용 ROI가 만든 기존 prior를 그대로 사용했다. 과적합 통과가 prior의 물리 타당성·가치·희소 위치 제어 성공을 뜻하지 않는다. 새 mask448_pool 옵션은 이번 실행 도중 적용하지 않았다.
- D5의visibility는 같은 제품의 관측 불량 존재 라벨이다. 선택한5시점은 모두 양성이므로 실제 가시성의 음성/UNKNOWN/부분가시성 일반화 검증이 아니다. 같은 물리 인스턴스 지도도 아니다.
- 단계마다 최대300steps/480초, RSS3GiB, 최소가용RAM1.5GiB를 적용했다. Peak는100ms 간격 sampling이며 OS 절대 high-water 보장이 아니다. 단계별 실제 파라미터 변경은JSON의parameter_delta_l1에 기록됐으며 모두0보다 크다.
- D4/D5는 별도 진단/학습 프로세스와 겹쳐 CPU Pressure 및 step time이 증가했다. 시간 예산으로D5가 중단됐으므로 Visibility Head 자체가 학습 불가능하다는 결론은 낼 수 없다. 서로 다른step/부하/변경모듈을 엄밀한 성능 순위로 비교하지 않는다.
- D0만으로 원래 다제품/full-model 실패의 단일 원인을 확정하지 않는다. 신뢰할ROI와 동일448공간정답 정책을 결정한 뒤, 다른 CPU작업 없이 D4/D5를 같은step으로 비교하는 것이 다음 좁은 실험이다. D6 추가나 전체30품목 학습을 먼저 하지 않는다.

## 재로드 검증

D1~D5 모두 실제 checkpoint를 strict load하고 데이터/DB/taxonomy/crop/prior 해시를 대조했다. 다시 계산한 5시점 출력은 각각[1,1,448,448]이다. 시점별TP/FP/FN과IoU는 `rootcause_incremental_inspection_v1/inspection_private.json`에 있다. D5의재로드는추가학습이 아니며 최종상태확인이다.

이 결과는 같은 Train 제품의 구현/학습 가능성 검사다. 일반화·정상 제품 불량위치 생성·독립Test·GPU8GB 적합성을 검증하지 않는다. 모든 가중치는 DEV_ONLY로 유지한다.

근거: `artifacts/spatial/scn/rootcause_incremental_v1`, `rootcause_incremental_inspection_v1`.
