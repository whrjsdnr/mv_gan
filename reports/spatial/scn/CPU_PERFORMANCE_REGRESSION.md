# CPU_PERFORMANCE_REGRESSION — MV-SCN 448 학습 step 시간 회귀 분석

작성일: 2026-11-30. 목적: E0(patch64 단일시점 GAN) 대비 MV-SCN 448 5시점 학습의 step 시간
증가(약 9~14배)를 구간별로 실측해 원인을 규명합니다. 최적화 주장이 아니라 측정이 목적입니다.

## 기준 측정

| 실행 | 작업 | step 시간 | 비고 |
|---|---|---|---|
| E0 (cpu_thread_comparison) | patch64 단일시점 GAN, threads 2 | 0.124s | 기존 기준선 |
| MV-SCN 448 (pilot, solo) | 448×448 5시점, grad ckpt, threads 4 | 1.31s | 약 10.6배 |
| MV-SCN 448 (tiny, solo) | 동일, threads 4 | 1.61s | 약 13.0배 |

## 구간별 분해 (L1 설정, threads 2, gradient checkpointing on, 5 step 평균)

측정: `training.profile_step_breakdown`. 동시 실행 프로세스가 있어 절대값은 부하의 영향을
받습니다(아래 한계 참조). 비율이 핵심입니다.

| 구간 | 평균 시간 | 비중 | 해석 |
|---|---|---|---|
| data_load_decode | 3.12s | ~13% | 5시점 JPEG 읽기·448 변환·prior 정렬 |
| forward | 4.04s | ~17% | 5시점 encoder+decoder |
| loss | 0.06s | <1% | |
| **backward** | **16.70s** | **~70%** | gradient checkpointing 재계산 포함 |
| gradient_audit | 0.007s | <1% | 유한성·L1 집계(무시 가능) |
| optimizer | 0.015s | <1% | AdamW |
| checkpoint_save | 0.30s | (주기당) | 2.3MB 저장, 주기마다 1회 |
| validation(2제품) | 7.25s | (평가 주기당) | eval_interval마다 |

## 원인 분석

1. **backward 지배(~70%)**: 448×448 5시점의 encoder+decoder backward이며, gradient
   checkpointing이 forward를 재계산해 forward의 약 3~4배가 됩니다. 메모리(827MB RSS)를
   지키기 위한 의도된 트레이드오프입니다. 이것이 E0 대비 증가의 주원인입니다
   (E0는 patch64 단일시점·checkpointing 없음).
2. **데이터 로딩(~13%)**: 5시점 1024×1024 JPEG 디코딩 + 448 antialias 변환 + prior 국소화.
   Stage 1은 prior를 읽지 않아(`with_prior=False`) 이 구간이 줄어듭니다.
3. **무시 가능**: gradient 집계(0.007s), optimizer(0.015s), per-step JSON 기록은 회귀 원인이
   아닙니다. "학습 중 불필요한 반복 진단"은 관측되지 않았습니다(gradients()는 step당 1회·7ms).
4. **주기 비용**: checkpoint 0.3s/주기, validation 7.25s/eval주기. 2-step 저장 정책(기존)은
   step당 약 0.15s를 추가했으나, 새 정책(500step 주기)은 무시 가능합니다.

## E0 대비 증가의 정량적 설명

- 연산량: 448×448×5시점 vs 64×64×1시점 → 픽셀 수 약 245배. 모델은 separable conv로 줄였지만
  decoder가 448까지 복원하므로 실효 증가가 큽니다.
- gradient checkpointing: backward에서 forward 재계산으로 약 1.3~1.5배 추가.
- 결과적으로 0.124s → 1.3~1.6s(약 10~13배)는 작업 정의(해상도·시점·메모리 제약)의 결과이며,
  코드 회귀(불필요한 진단·누수)가 아닙니다.

## 권고(측정 기반)

- threads: 2 physical core에서 4 thread는 경합으로 오히려 느려질 수 있어, solo 측정 시 threads 2~4를
  비교하세요(현재 측정은 경합 하 threads 2).
- gradient checkpointing 해제는 메모리 여유 시 backward를 줄입니다(단, RSS 증가).
- Stage 1은 prior 로딩 제거로 data_load 구간을 줄입니다.
- 2-step checkpoint는 피하고 새 정책(주기·latest·best·보존)을 사용하세요.

## 한계

- 구간별 절대값은 동시 실행(다른 사용자 프로세스 포함)의 영향을 받습니다. 비율과 solo pilot
  1.31s를 기준으로 해석합니다. 무경합 재측정 시 `profile_step_breakdown`을 다시 실행하세요.
- GPU 8GB 적합성은 CPU 측정으로 판단하지 않습니다.
