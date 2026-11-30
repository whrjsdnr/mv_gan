# MV-SCN 실패 진단 종합

최종 상태: **PARTIALLY_READY**. 실제 데이터의 최소 모델 학습은 검증했습니다. 현재 ROI와 prior로 전체 학습을 시작할 준비는 아닙니다.

## 실제 확인한 문제

1. ROI 후보 밖에 Train 불량 픽셀의78.87%, 내부 Validation의84.11%가 있습니다. 대부분 toothbrush에서 발생했습니다. 전체30품목 전수가 아닌3품목24제품 Fixture 결과입니다.
2. 원본 Train GT에서 불량이 관측됐어도 prior positive=0인 위치가1,555cell입니다. 그중23cell은 known≥5여서 현재 Unseen 후보 조건까지 만족합니다. 누적 계산은 재현되지만 ROI가 불량 관측 근거를 제외하고 있습니다.
3. native→64 spatial target과448 mask→64 support는 Train44시점에서225cell이 달랐습니다. 기존 native_presence는 보존하고 mask448_pool을 명시적으로 선택할 수 있게 했습니다.
4. 기존 Validation이 설정된 손실 대신 기본 손실을 계산했습니다. 학습 중·최종 Validation과 A 전용 CLI가 설정을 전달하도록 수정했습니다. 픽셀 IoU 계산과는 별개 문제입니다.
5. 기존 AP는 동점 픽셀의 배열 순서에 영향을 받았습니다. 동점을 묶고 float32 확률을 사용하는 경로로 수정했습니다.

## 학습 검증 결과

D0 실제 PCB C3는110step에서 IoU0.809097/Recall1.0을 달성했습니다. Checkpoint 재개 후111step에서는 IoU0.846515였고 재로드 오차는0이었습니다.

D1~D4도 같은 Train 제품의5시점 과적합 게이트를 통과했습니다. D5는480초 제한으로126step에 종료됐습니다. 최종 가중치 재로드 결과는 IoU0.656058/Recall1.0입니다. **D6는 실행하지 않았습니다.** 원래 E4 실험도 미실행 상태입니다. 최대 sampled RSS는 약1.66GiB로 제한 이내였습니다.

추가 BCE+Dice 대조군은180초 제한으로54step에서 끝났으므로110step 결과와 직접 비교하지 않았습니다. 동일50step에서 Weighted BCE+Dice의 IoU는0.637879, BCE+Dice는0.408883이었습니다. 비가중 손실도 학습하고 있었습니다. 불균형만을 단독 근본 원인으로 확정하지 않습니다. 학습률, 모델 단순화, 제품 수, 보조 손실의 영향도 남아 있습니다.

## CPU 회귀 분석

동일 제품의 현재 프로파일에서는 E1/E2가 로딩 포함 약1.4초, E3가 약2.5초로 과거12~18초 지연이 재현되지 않았습니다. 이후 다른 CPU 작업과 겹친 D4/D5 실행에서는10~27초 step이 관측됐습니다.

현재 WSL에서 보이는 CPU는2core/4thread입니다. 호스트의6core/12thread와 구분해야 합니다. 자원 경쟁과 지연이 함께 나타난 현재 관측은 있지만, 과거 프로세스 이력이 없어 E1~E3의 원인을 특정 프로세스나 Swap으로 확정할 수 없습니다.

## 검증·보존·미완료

- 최종 pytest151개 통과, 실패0. 이번 진단 시험17개를 포함합니다.
- 이번 진단 소스·시험 Ruff는 통과했습니다. 전체 저장소 Ruff에는 기존 Notebook36건과 별도 작업 중인 test_stage1.py1건이 남아 있습니다.
- branch는 feature/multiview-spatial, HEAD는3f1a099입니다. 기존 미커밋 작업과 실험을 보존했습니다. remote 변경, push, reset은 하지 않았습니다.
- 팀원의 generative/contracts/common을 수정하지 않았고, MV/dataset/agent에 쓰기 작업을 하지 않았습니다.
- 전체30품목 본 학습과 GPU 실험은 실행하지 않았습니다. 모든 개발 가중치는 DEV_ONLY입니다. 정상 제품의 불량 생성 능력이나 독립 Test 성능을 검증한 결과가 아닙니다.

다음 순서는 독립적인 ROI 검수 → 새 버전 Train prior 재구축 → spatial target 정책 결정 → 다른 CPU 작업 없는 D4/D5 동일 step 검증입니다. 지금은 D6 추가나 전체 학습 명령을 제공하지 않습니다. 실행 방법은 루트 TRAINING_COMMANDS.md, 상세 근거는 이 폴더의 전문 보고서에 기록했습니다.

## 상세 보고서

- [CPU_PERFORMANCE_REGRESSION](CPU_PERFORMANCE_REGRESSION.md)
- [DATA_ALIGNMENT_AUDIT](DATA_ALIGNMENT_AUDIT.md)
- [CHECKPOINT_PREDICTION_ANALYSIS](CHECKPOINT_PREDICTION_ANALYSIS.md)
- [SINGLE_SAMPLE_OVERFIT_REPORT](SINGLE_SAMPLE_OVERFIT_REPORT.md)
- [MODULE_INCREMENTAL_ABLATION](MODULE_INCREMENTAL_ABLATION.md)
- [LOSS_IMPLEMENTATION_REPORT](LOSS_IMPLEMENTATION_REPORT.md)
- [TRAINING_COMMANDS](TRAINING_COMMANDS.md)
- [SHARE_PACKAGE_VALIDATION](SHARE_PACKAGE_VALIDATION.md)
