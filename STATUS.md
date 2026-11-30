# Status

Final training state: **BLOCKED_BY_MANIFEST**. CPU development implementation and bounded real-data
training are verified. This does not imply final training, physical realism or 8GB GPU readiness.

| Phase | Status and evidence |
|---|---|
| 0 | DONE: independent project, CPU-only uv.lock/.venv; initial README and Git history preserved |
| 1 | DONE within documented search scope: 504 asset candidates, numeric arrays/source/split audit |
| 2 | Interface DONE; common 30K BLOCKED; existing 141 taxonomy found |
| 3 | Source metadata audit DONE; actual mask analysis restricted to DEV_ONLY subset; prior full audit reused |
| 4 | Code DONE, DEV_ONLY base1+class3 built; final150 BLOCKED_BY_MANIFEST |
| 5 | Candidate ROI and region-rule structure DONE; physical/manual verification PENDING |
| 6 | Six policies + complete-footprint/UNKNOWN/seed/distribution tests DONE |
| 7 | Procedural and source-mask transforms DONE; calibrated physical controls PENDING |
| 8–10 | Baseline/custom modules and losses implemented/tested; actual A6 10-step smoke DONE |
| 11 | Actual 10/100/500 CPU steps, finite gradients, checkpoint replay and bounded resources DONE |
| 12–14 | Learned generation, QC, review panels, COCO/YOLO development exports DONE; realism NOT APPROVED |
| 15 | Ablation configs DONE; full experiments intentionally NOT RUN |
| 16 | CPU64/128/256 validation DONE; GPU validation unavailable/PENDING |
| 17 | All14 CLI help + real executions and expected GPU error paths verified |
| 18 | All8 notebook workflows executed; only measured logs plotted |
| 19 | pytest and ruff pass; see reports/pytest.log and ruff logs |
| 20 | Local phase commits and documentation DONE; no remote changes/push |

An initial 128px attempt exposed resolution-specific ROI aliasing and was corrected with an
eligibility audit and regression test. The subsequent 500-step Pilot passed. One inspected
learned Pilot sample has visible color artifacts and is rejected; quality improvement remains.
Multi-category and full-benchmark analysis/training are pending, not claimed complete.

See reports/FINAL_TRAINING_READINESS.md for measured counts, exact commands, limitations and decisions.


## MV-HCGAN 팀 준비

- 팀 독립 개발 상태: **READY_FOR_PARALLEL_DEVELOPMENT**. 본 학습 상태는 기존 BLOCKED_BY_MANIFEST 유지.
- 전체30품목 보존; DEV_ONLY Fixture는3품목24제품120이미지. 실제 GT Fixture 히트맵15개 추가.
- 공통 계약/lazy 입력/실제 관측 Adapter/명시적 Overlay/독립 CLI·테스트·한글 문서·Codex 프롬프트 준비.
- 가상 정상 RGB·임의 불량 패치 학습은 일반 실행에서 제외. 숫자 Tensor는 단위시험만 사용.
- 실제 시점 대응/fusion/MV D/공동손실은 연구 과제로 남겼으며 미구현을 명시함.
- 상세 검증·역할·제약·공유 ZIP은 reports/TEAM_DEVELOPMENT_READINESS.md 참조.
