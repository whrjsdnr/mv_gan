# CPU 성능 회귀 분석

측정일: 2026-11-30. CPU 전용, 448×448, 실제 동일 Train PCB 제품. 기존 E0~E3 파일은 수정하지 않았다.

## 결론

과거의 9~14배 평균 지연은 현재 동일 모델 설정에서 재현되지 않았다. 모델 변경만을 근본 원인으로 확정할 수 없다. 현재 프로세스의 CPU affinity/cpuset은 논리 CPU 4개(0~3)다. Windows CPU의 12스레드와 구분해야 한다.

E1은 중앙값 약1.39초, 최댓값389.46초로 긴 지연이 평균을 지배한다. E2/E3의 중앙값도 약18초로 높으므로 E1의 이상치만으로 모든 실험을 설명할 수 없다. 과거 CPU Pressure/프로세스별 실행 이력은 없어 특정 프로세스·WSL 중단·Swap을 단정하지 않는다.

## 보존된 실험의 출처와 로그

| 실험 | steps | 평균s | 중앙값s | 최대s | Swap MiB 최소~최대 | source_code_hash |
|---|---:|---:|---:|---:|---|---|
|E0|500|1.3077|1.2763|4.450|22.6~34.2|`4e284503530e55586aa19d6b3cff85ad2d70a3536392d36bddf1e4bce58e227c`|
|E1|145|11.8337|1.3942|389.456|43.2~316.1|`44d748d32d3e27c236a3688d6d50e51d555a979873bc7542ad1bb9f4b8502595`|
|E2|202|17.9011|18.1798|48.527|316.1~316.1|`44d748d32d3e27c236a3688d6d50e51d555a979873bc7542ad1bb9f4b8502595`|
|E3|198|18.1791|17.8470|62.425|316.1~316.1|`23c3b489ab7b20722777b182edece9ccb824935bdc25029a5d98279f2a77da27`|

모든 기록의 Git commit은 `3f1a099c5d1fae94ba07e1188d5c5b1dede060b5`이다. 서로 다른 소스 해시는 당시 미커밋 작업 트리가 달랐음을 나타낸다. 해시는 SCN 디렉터리의 모든 py 파일(사용하지 않은 진단 파일 포함)을 묶은 값이며 모델 연산 변화만의 지문이 아니다. 기존 지문에는 common/geometry 같은 외부 재사용 모듈도 포함되지 않는다. 체크포인트에 소스 파일 전체가 없어 그 작업 트리를 정확히 복원할 수 없다. 현재 baseline 모델에 실제 E0 가중치를 엄격 로드한 결과, 기준 커밋 모델과 5시점 logit 최대 오차는 0이었다. 이는 기본 구조 호환성 검사이며 누락된 과거 소스 복원은 아니다.

## 현재 단계별 측정

실제 동일 제품으로 각 조건 3번 수행했다. 첫 회는 워밍업으로 분리하고 아래는 뒤 2회의 평균이다. 캐시된 RGB 학습 데이터는 사용하지 않는다. 관측 횟수가 작으므로 정밀한 하드웨어 벤치마크가 아니다.

| 모델 | Threads | Checkpointing | Deep supervision | Load | Forward | Loss | Backward | Optimizer | CK save | Logging |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
|E0|2|False|False|0.2597|0.3158|0.0076|0.4709|0.0027|0.0107|0.0005|
|E0|4|False|False|0.2924|0.2839|0.0085|0.5190|0.0039|0.0133|0.0004|
|E0|6|False|False|0.2680|0.3577|0.0129|1.1381|0.0120|0.0125|0.0004|
|E0|4|True|False|0.2616|0.2289|0.0086|0.7862|0.0031|0.0141|0.0004|
|E1|4|True|False|0.2931|0.2905|0.0088|0.8129|0.0037|0.0123|0.0004|
|E2|4|True|False|0.2701|0.3235|0.0080|0.7622|0.0034|0.0120|0.0004|
|E3|4|True|False|0.2570|0.5258|0.0110|1.6846|0.0041|0.0153|0.0005|
|E0|4|False|True|0.2528|0.2916|0.0117|0.5493|0.0042|0.0121|0.0004|

- 로딩에서 이미지/마스크 decode는 약0.03초, ROI는 약0.17초, crop/resize는 약0.02~0.04초였다. 나머지는 prior 읽기·마스크 통계·Python 처리이며 Load에 포함된다.
- 4threads baseline에서 checkpointing은 backward 재계산 비용을 늘렸다. 6threads는 가용 CPU4개보다 많아 이번 측정에서 더 느렸다. 2threads와4threads의 차이는 작다.
- Deep supervision은 E0~E3 설정에서 모두 비활성이다. 별도 활성 비교는 작은 추가 비용을 보였으며 과거 9~14배 지연의 설명이 아니다.
- 채널16은8보다 연산량이 크지만 현재 로딩 포함 약2.5초였다. 과거18초와 구분한다.
- 별도 E0 내부검증2제품은 1.818초였다(다른 작업과 겹친 별도 기능 검사). 기존 `step_seconds`는 checkpoint·validation·logging 전에 끝나므로 이들의 비용을 과거 step 지연 원인으로 넣을 수 없다.
- 이후 예측 분석 중 다른 `overfit-cause` 프로세스와 진단이 겹치자 CPU Pressure가90% 이상이었다. 자체 좌표 감사는 잠시 정지한 뒤 재개했다. 이 사실은 현재 경쟁 영향을 보여주지만 과거 실행의 원인 확정 자료는 아니다.

WSL RAM은 약9.7GiB, 측정 당시 가용 약6~7GiB였다. 과거 각 실험의 available/Swap 범위와 현재 Pressure는 raw JSON에 보존한다. Swap 사용량이 존재한다는 사실만으로 해당 스텝에 swap-in/out이 일어났다고 단정하지 않는다.

근거: `artifacts/spatial/scn/rootcause_profile_v1/profile_private.json`, `rootcause_source_v1/source_check_private.json`. 첫 예측 분석은 E3 도중 SIGTERM(143)으로 중단되었고 E0~E2 저장분을 보존했다. E3는 새 폴더 `rootcause_E3_v2`에서 별도 완료했다. 원인은 확인되지 않았다.

장기 회귀 재현과 과거 CPU 경쟁 원인 확정은 미완료다. 향후 비교는 단일 프로세스·고정 affinity·동일 제품 순서로 자원/Pressure를 함께 기록해야 한다.

추가 관측: D4 단계의 실제 같은 실행 중, 별도 rgb-audit 프로세스와 좌표 감사가 겹친 구간에서
step140 약2.87초→step150 약10.28초, step160 약4.11초로 늘었다. CPU Pressure avg10이
약86%까지 높았다. 파라미터가 학습 중 변하므로 동일 가중치 통제 실험은 아니며, 자원 경쟁과
지연이 함께 나타난 현재 관측으로만 보고한다. WSL 가시 topology는2core/4thread이며 호스트의
6core/12thread와 다르다. Windows host paging/전력 상태는 조사하지 못했다.

설정 이력(실제 저장 YAML/Checkpoint 기준):

- E0: base=8, threads 설정=4, gradient_checkpointing=True, deep_supervision=False, loss_weights={'consistency': 0.0, 'coordinate': 0.0, 'dice': 1.0, 'mask': 1.0, 'morphology': 0.0, 'roi': 0.0, 'spatial': 0.2, 'visibility': 0.2}.
- E1: base=8, threads 설정=4, gradient_checkpointing=True, deep_supervision=False, loss_weights={'consistency': 0.0, 'coordinate': 0.0, 'dice': 5.0, 'mask': 1.0, 'morphology': 0.0, 'roi': 0.0, 'spatial': 0.2, 'visibility': 0.2}.
- E2: base=8, threads 설정=4, gradient_checkpointing=True, deep_supervision=False, loss_weights={'consistency': 0.0, 'coordinate': 0.0, 'dice': 5.0, 'mask': 1.0, 'morphology': 0.0, 'roi': 0.0, 'spatial': 0.0, 'visibility': 0.0}.
- E3: base=16, threads 설정=4, gradient_checkpointing=True, deep_supervision=False, loss_weights={'consistency': 0.0, 'coordinate': 0.0, 'dice': 1.0, 'mask': 1.0, 'morphology': 0.0, 'roi': 0.0, 'spatial': 0.2, 'visibility': 0.2}.

E1/E2는 같은 source_code_hash와 같은 파라미터 수이며 보조 손실 가중치가 다르다. 해시만으로 속도 변화가 모델 변경 때문이라고 볼 수 없다. 과거 실제 thread pool/CPU Pressure는 저장되지 않아 설정값과 runtime 실측을 구분한다.
