# P6 표현 붕괴 개선 작업 마무리

최종 상태: **PARTIALLY_VERIFIED**. 사용자 요청으로 Fresh 연속 실행을233step에서 안전 중단했습니다. SIGNAL checkpoint 저장·strict load 확인. 학습 프로세스는 종료했습니다.

## 확인한 원인

기존 P6 projection STD0.000259를 재현했습니다. Encoder GAP도 축소됐지만 공간 map 전체가 상수라는 증거는 아닙니다. View Token의 큰 분산은 제품 구분과 다릅니다.

신규 실패 후보의 같은 Negative8개를 고정해 bank만 교체하면 A1 InfoNCE는0.561→2.200, 분산규제 후보는0.151→2.197로 올라갔습니다. 현재 특징으로 재계산하면 무작위 ln9 수준입니다. detached bank의 시간에 따른 표현 변화가 허위 discrimination/variance를 만들 수 있음을 직접 확인했습니다. 기존 P6 당시 bank는 없어 역사적 벡터 자체의 복원은 못했습니다.

## 실제 실험

|후보|실제 학습|판정|
|---|---|---|
|MLP Projection A1|10step smoke +300step|검색 무작위 수준, 해결 실패|
|View 독립 A2|10step smoke +300step|전체 분산 축소·동일품목 구분 미흡|
|Detached bank 분산 규제|10step smoke +300step|stale bank로 규제 회피, 해결 실패|
|Fresh Negative|첫 smoke1step 메모리 보호 중단, 수정 후10step 재검증 통과; screening263step 시간 제한|잠정 전역 붕괴 완화|
|Fresh 연속 검증|233step 사용자 요청 종료|300/1000/2000step 미완료|

Fresh263step의 독립 Validation60은 STD0.094505, Gap0.695649, 전체 retrieval Top1 0.2833(무작위0.0167)이지만 동일품목 Top1은0.5(무작위0.5)입니다. 동일품목 제품 식별이 개선됐다고 주장하지 않습니다. 연속 실행의 마지막 Validation은200step이며233step 최종 평가를 수행한 것으로 쓰지 않습니다.

## 구현과 검증

기존 Encoder/Decoder/Dataset/Mask Loss를 재사용하고 별도 MLP·pre-view 경로·분산 규제·현재2제품 InfoNCE·상태 저장·진단 CLI를 구현했습니다. 정확한 학습 재개는 미검증이므로 --resume을 차단합니다. 테스트99개와 전체 spatial/scn Ruff 통과. 기존 진단 대상 checkpoint8개 SHA 재확인 결과 모두 동일합니다. Stage2/3, 제품 수 확대, Momentum Encoder 및 P5-Control 학습은 NOT_RUN입니다.

세부 원인: ROOT_CAUSE_ANALYSIS.md. 실제 수치: EXPERIMENT_RESULTS.md와feature_metrics.csv. 모델 판단: MODEL_SELECTION.md. 재현 명령/제약: REPRODUCIBILITY.md. 각 실행의Seed·Git·데이터/가중치 해시: run_provenance.csv.

원본 데이터·가중치를 뺀 팀원 공유 ZIP은 share/p6_anti_collapse_v1_20261201.zip입니다. 기존 gan 프로젝트에 적용하는 추가 연구 패키지이며 독립 데이터셋 배포본이 아닙니다. 기존 공유 ZIP은 보존했습니다.
