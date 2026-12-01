# 실제 후보 실험 결과

Seed42, Train100/Validation60, 448px, CPU 직렬 실행입니다. 단계별 완료 step이 다르면 엄밀한 동등 학습량 순위를 매기지 않습니다.

|run|steps|종료 이유|RSS MiB|sec/step|
|---|---:|---|---:|---:|
|screen_a1|300|STEP_LIMIT|2124.8|1.516|
|screen_a2|300|STEP_LIMIT|2082.0|1.515|
|screen_fresh|263|TIME_LIMIT|2810.2|2.084|
|screen_fresh_late|233|SIGNAL|2815.3|2.103|
|screen_variance|300|STEP_LIMIT|2088.7|1.494|
|smoke_a1|10|STEP_LIMIT|2167.5|1.623|
|smoke_a2|10|STEP_LIMIT|2181.9|1.643|
|smoke_fresh|1|MemoryError:Resource budget reached: {'rss_mb': 3254.01953125, 'available_mb': 5078.28125, 'swap_mb': 1.28125, 'cpu_percent': 100.0}|3254.5|2.795|
|smoke_fresh_4096|10|STEP_LIMIT|2752.5|2.177|
|smoke_variance|10|STEP_LIMIT|2144.4|1.589|

Fresh 최초 smoke는 데이터 로더의 기존3072MiB 제한에서1step 뒤 중단되었습니다. 새 연구 데이터 인스턴스에만4096MiB를 명시하고 과거 graph 참조를 해제했습니다. 원본 SQLite나 마스크는 수정하지 않았습니다.

## 최종 독립 Validation 표현

|후보|실제step|projection STD|Pos-Neg Gap|동일 카테고리 Gap|Top1|무작위Top1|
|---|---:|---:|---:|---:|---:|---:|
|screen_a1_audit|300|0.003182|0.000000|0.000000|0.0167|0.0167|
|screen_a2_audit|300|0.000125|0.000001|0.000000|0.1967|0.0167|
|screen_fresh_audit|263|0.094505|0.695649|0.000268|0.2833|0.0167|
|screen_variance_audit|300|0.000129|0.000001|0.000000|0.1600|0.0167|

Mask/AP는각 run validation_*.json, gradient/queue/logit과 loss는 metrics.jsonl을 참조하세요. A1은100step Representation 검증 훅 추가 전 실행하여 중간에는 Mask 지표만 있으며 최종 전체 표현 audit를 별도로 실행했습니다. 나머지 후보는 같은 validation forward에서 representation도 축소 수집합니다.

중기·후반 실제 완료 step은 screen_fresh_late의 summary와 validation JSON을 기준으로 판정합니다. 미완료 지점은 완료로 간주하지 않습니다. 복수Seed/bootstrap은 NOT_RUN이며 단일Seed 잠정 결과입니다.

## 사용자 요청에 따른 마무리

Fresh 연속 실행은 사용자의 마무리 요청으로233step에서 SIGNAL 종료했습니다. 최종 checkpoint 저장 및 strict load를 확인했습니다. 마지막 독립 Validation은200step입니다. 300step 게이트·1000·2000step은 이 연속 실행에서 완료하지 않았습니다. 초기 Fresh screening은263step TIME_LIMIT입니다. 붕괴 완화는 잠정 증거이며 후반 안정성·동일 품목 고유 제품 식별·Stage2/3 적합성은 미검증입니다.
