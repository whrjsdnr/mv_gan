# 실제 검증 결과 (2026-12-01)

변경 범위: Stage1 공간 모델/학습기, spatial 리뷰, 관련 설정/테스트/문서. 외부 의존성·공통 계약·팀원 GAN 변경 없음. 실행은 모두 `uv run --offline`을 사용했습니다. 전체 학습 및 두 비교 실험은 실행하지 않았습니다.

- 실제 PCB Train 제품 1개×5시점, 448px, 2epoch/2step 정규화 스모크 완료. run: `runs/spatial/stage1_smoke_regularized_20261201_v1`.
- weight_decay=0.0001, dropout=0.1, validation_interval=1, patience=1. 종료 경로 강제 검사용 min_delta=0.999.
- step1 AUPRC 0.00531197, step2 0.00620533. min_delta보다 개선이 작으므로 step2 `EARLY_STOP`. `checkpoint_best.pt`와 final checkpoint 생성. 이 값은 Train 단일 제품의 경로 검사이며 독립 검증 성능이 아닙니다.
- 옵션 생략 smoke_legacy와 dropout=0 명시 smoke_explicit_defaults는 모두 2step 종료, 모델 state_dict의 모든 tensor가 bitwise 동일했습니다. 과거 실행 전체를 재현했다는 주장이 아닌 현 코드 기본값 회귀 검사입니다.
- 관련 pytest 16개 통과. 변경 소스/신규 테스트 Ruff 통과.
- 기존 `p3_stable_ep20_review_v1`에서 checkpoints --skip-existing 완주. 20개 interval과 best/final alias를 건너뛰었습니다. 옵션 없는 재실행은 지정 영어 오류로 거부되었습니다.
- 첫 skip 검증에서는 final alias 처리가 부족해 기존 review 폴더 아래 새로운 `checkpoint/` 진단이 추가됐습니다. 기존 진단 파일은 덮지 않았습니다. 추가된 결과는 삭제하지 않고 보존했습니다. 이후 동일 global_step을 인식하도록 수정하여 재검증했습니다.
- --force는 이번에 새로 만든 `.cache/review_force_smoke_v1` visits 진단에서만 삭제/재작성 검증했습니다. 과거 결과 삭제에는 사용하지 않았습니다.

best/early-stop 재개 상태는 optional 필드로 구현했습니다. 옛 checkpoint에는 기본 상태를 적용합니다. 장시간 재개·일반화 개선·Val/Train AP 10% 달성은 아직 검증하지 않았습니다. 정규화 자체가 실패 원인을 모두 해결한다고 단정하지 않습니다.

실행 명령과 설정 의미: `docs/developer_a/STAGE1_REGULARIZATION.md`. 로그는 `.cache/regularized_smoke.log`, `legacy_smoke.log`, `defaults_smoke.log`, `reg_final.log`, `skip_review_final.log`, `refuse_review.log`, `force_second.log`에 보존했습니다.
