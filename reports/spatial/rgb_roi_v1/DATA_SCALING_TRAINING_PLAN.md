# 데이터 규모 확장 계획

이번에는 픽셀을 읽지 않고 기존30K 후보와 제품별 메타데이터만 검증했다. 새로운30K를 추출하거나 기존 CSV/분할을 변경하지 않았다.

- 파일: manifests/common30k_v1/master_manifest.csv
- SHA256: `97567bf57773df87a68980596eec539a03b054d1545532283c37ad64ac6c3c49`
- 승인 상태: **UNAPPROVED_LOCAL_CANDIDATE**. 파일 존재나 이전 보고서의 '공통' 명칭은 승인 증거가 아니다.
- 구조:30품목/6,000제품/30,000장, C1~C5 완전, 제품 단위 분할, 클래스 ID 불일치0.
- 공식 후보 분할: Train4,200제품21,000장/Validation900제품4,500장/Test900제품4,500장.
- 정상 Train은9,855장으로 기존목표10,500장과645장 차이. 승인 전 정책 검토가 필요하다.
- 준비 DB는 공통Train4,200개 내부에서 학습3,386/내부Validation814개로 나뉜다.
- 기존 내부Validation60개를 모든 규모에서 동일하게 재사용한다. 기존100/300/1000 선정도 제품 ID/누수 검사를 통과해 재사용했다.

|요청 학습 제품|실행 준비|고정 독립 Validation|이번 실행|
|---|---|---:|---|
|18|새 subset, 공통후보Train 내부; 현재3품목Fixture18과 다른 집합|60|미실행|
|100|기존선정 재사용|60|미실행|
|300|기존선정 재사용|60|미실행|
|1000|기존선정 재사용|60|미실행|
|4200|현재 내부 holdout과 충돌하여 차단|60|미실행|

4200개를 전부 학습에 넣으면서 같은 공통Train 내부 독립Validation을 유지할 수 없다.
현재 DB의 학습 상한은3386이며, 내부 분할을 재설계하더라도60개를 남기면 최대4140이다.
4200 학습에는 별도의 독립 평가 정책을 명시적으로 승인해야 한다. 공통Validation/Test를
조용히 학습에 넣거나 기존 split을 바꾸지 않았다. 이는 구현 누락이 아니라 집합 간 독립성 제약이다.

configs/spatial/rgb_only_v1/scale_{18,100,300,1000,4200}.yaml을 준비했다.
모든 규모는 같은 순수RGB P1 구조/고정Validation/seed를 사용한다. 승인된 manifest SHA,
제품수, subset, 평가제품 중복을 실행 전에 검사한다. 승인 문서는 자동 생성하지 않는다.
현재 명령을 실행하면 승인 기록 부재로 명시적 오류를 내며 학습을 시작하지 않는다.

사용자가 수동으로 실행할 초기 시간 제한은4시간, epoch5, max_steps100000이다. 본 학습을
자동 실행하지 않았다. pos_weight는 해당 Train subset의 실제 유효 mask 픽셀로 다시 계산하며
다른 규모/Validation의 값을 복사하지 않는다. DataLoader workers0/CPU2threads/FP32/448px,
제품batch1, 이미지 캐시 없음, RSS3GiB/최소가용RAM1.5GiB를 유지한다.

실험18/100/...의 이름은 독립 제품 수다. 이미지/patch 수로 바꿔 보고하지 않는다.
18개 제품으로30품목 전부를 포함할 수 없고, 24제품Fixture와도 다른 규모 실험이다.
현재Fixture의 개발 가중치는 공통후보 Validation/Test와 노출 중복 검사가 완료되지 않았으므로
공식 benchmark 비교에 재사용하지 않는다.

근거: artifacts/spatial/rgb_roi_v1/scaling/scaling_plan_private.json 및 각 subset JSON.
