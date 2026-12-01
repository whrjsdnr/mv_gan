# 재현과 안전 정책

브랜치 feature/multiview-spatial, 기준 Git commit3968b554ade8c8233aeaea085aa23923c89255ce. 기존 사용자 변경은 보존하고 reset/rebase/push/commit을 하지 않았습니다. 실행은 uv run --offline, seed42, CPU4threads, worker0,448px,C1~C5입니다. 공통 데이터 SQLite/원본 데이터/기존 실험은 수정하지 않았습니다. Train100과 Validation60 ID 교집합을 검사합니다. GT는 label에만 사용하고 prior/ROI/좌표/defect condition은 입력하지 않습니다.

신규 checkpoint는 config/provenance(model/data/taxonomy/Git)/optimizer/scheduler/queue/torch·numpy·python RNG/step/stop_reason을 저장합니다. 실제 완전 재개 검증이 없으므로 **모든 신규 후보 --resume을 명시적으로 차단**합니다. generic Stage1 CLI로 이 checkpoint를 재개하지 마세요. 신규 가중치는 Improved adapter를 사용하는 anti_collapse audit로 읽습니다. 기존 P3/P5/P6 load 경로는 그대로입니다.

신규 screening 시작 source_snapshot과 config.yaml을 보존합니다. 시작 smoke 일부는 snapshot 추가 전 실행됐으므로 현 소스에서 그대로 재현되는 증거와 혼동하지 않습니다. 기존 결과를 덮지 않고 새 run 이름만 사용했습니다. 정상 RGB를 임의 생성해 학습하지 않았습니다. 벡터 단위 테스트만 숫자 tensor를 사용합니다.

실행 예:
```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --offline python -m hcgan.spatial.scn.anti_collapse audit --checkpoint runs/spatial/stage1_p6_stable_contrastive_train100_ep20_v2/checkpoint_002000.pt --output artifacts/spatial/scn/p6_audit_next
uv run --offline python -m hcgan.spatial.scn.anti_collapse train --config configs/spatial/p6_anti_collapse_v1/a2.yaml --output runs/spatial/p6_a2_next --steps 300 --seconds 600
uv run --offline python -m hcgan.spatial.scn.p6_gradient_audit --checkpoint runs/spatial/stage1_p6_stable_contrastive_train100_ep20_v2/checkpoint_002000.pt --output artifacts/spatial/scn/p6_gradient_next
uv run --offline ruff check src/hcgan/spatial/scn tests/spatial/scn
uv run --offline pytest tests/spatial/scn -q
```
같은 이름의 폴더는 재사용하지 않습니다. 1000/2000step은 resume 없이 같은 설정에서 새 경로로 시작합니다. 2000step scheduler를300step에 압축하지 않습니다. Stage2/3 및 제품 수 확대는 실행하지 않습니다.

## 이번 데이터 정합성 확인

기존 SQLite를 `mode=ro`로 열어 실제 subset을 확인했습니다. Train100의500시점, Validation60의300시점 모두 crop_policy=C이며 HUMAN_CROP은0개였습니다. SQLite 전체 crop 테이블에는 HUMAN_CROP이 존재하므로 전체 데이터의 무누출 검증으로 확대 해석하지 않습니다. 이번 실행은 기존 crop을 그대로 사용하며 마스크를 input tensor에 넣지 않습니다. 이 subset의 해시와 source_split은 checkpoint provenance로 추적합니다.

## 최종 검사

........................................................................ [ 72%]
...........................                                              [100%]
99 passed in 13.48s

Ruff 전체 출력:
```
All checks passed!

```
기존 test_stage1.py의 import 순서만 정리했으며 테스트 본문은 변경하지 않았습니다. 이전 파일은 .cache에 보존했습니다.
