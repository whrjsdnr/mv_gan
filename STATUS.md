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

## MV-SCN 학습 실패 분석·개선 (2026-11-30)

- 10/100/500-step checkpoint 실패 원인을 실측으로 확정: 평균 축소 BCE가 극단 픽셀 불균형(118:1)에서
  전부-음성 붕괴를 유도하고, dice gradient(~1/10)와 visibility gradient 지배가 이를 고착.
  데이터 정합성·마스크 소실·UNKNOWN 오용·visibility 게이트·좌표 손실은 원인에서 배제.
  근거: reports/spatial/scn/SPATIAL_TRAINING_FAILURE_ANALYSIS.md.
- 단일 제품 과적합으로 학습 가능성 확인(L0 IoU 0.444, Weighted BCE 0.537·recall 100%). 모델 용량은
  충분하며 다제품 학습 동력이 문제였음.
- 손실 비교(L0~L5): Weighted BCE(pos_weight=실제 Train 118.358)만 붕괴 회피. Focal은 붕괴 유지.
  reports/spatial/scn/LOSS_COMPARISON_REPORT.md.
- 아키텍처 ablation: base16이 유일한 뚜렷한 개선(AUPRC 0.0086→0.0279). fusion은 기여, heatmap
  encoder는 DEV_ONLY 규모에서 중립. reports/spatial/scn/ARCHITECTURE_ABLATION_REPORT.md.
- 공통30K master manifest를 정책대로 생성·계약 검증(6000제품/30000장/141클스/제품 단위 70-15-15).
  reports/spatial/scn/COMMON_MANIFEST_READINESS.md. 본 학습·prior 구축은 사용자 실행.
- Checkpoint 정책(주기/latest/best/보존/공간 검증)과 Conditional MV-SCN 확장 골격 구현.
  pytest 124개(scn 42 포함) 통과. DEV_ONLY·CPU 결과이며 30품목 본 학습·GPU 검증은 미완료.

## MV-SCN 과적합 원인 규명 (2026-11-30 추가)

- Train 암기(500step Train AUPRC 0.125)와 Validation 실패(0.005)의 격차 원인을 `overfit-cause`로 실측.
- 핵심 발견: 학습된 모델은 **RGB 외형을 사실상 사용하지 않습니다**(rgb_zero 시 IoU 0.0327→0.0406으로
  오히려 상승). 좌표·품목·위치 통계에 의존하며, DEV_ONLY prior는 GT와 상관 ~0(무정보)입니다.
- 근본 원인: 적은 데이터(18제품)+극단 불균형 손실이 위치 통계 암기를 최적해로 만듦. L0는 붕괴,
  L1은 광범위 과잉 예측(FP 중앙 GT에서 81.5px)이라는 두 표현으로 나타남.
- 과적합은 소형 불량에 집중되고 대형 불량(toothbrush/CH)은 부분 일반화(IoU 0.070)됨.
- 상세: reports/spatial/scn/OVERFITTING_ROOT_CAUSE.md. 30품목 본 학습에서 동일 명령으로 재측정 필요.


## MV-SCN 근본 원인 재검증 (2026-11-30, 이번 진단)

- 상태: **PARTIALLY_READY**. 아래 실측으로 위의 "데이터/ROI 문제 배제·불균형 단독 원인 확정" 결론을 정정한다.
- 실제 Fixture3품목24제품120이미지 검사: Train ROI 밖 양성92,836/117,707px. Validation9,954/11,835px.
- prior를Train18제품으로독립재누적하면15그룹count는일치하지만, GT관측이제외된positive=0 cell1,555개,
  잘못된Unseen후보23cell확인. ROI검수및prior재구축전전체학습보류.
- native64 target과448 mask64 pooling의경계차이도발견. 기존경로보존+명시적mask448_pool옵션추가.
- D0실제448이미지110step IoU0.809097/Recall1.0, optimizer/RNG 재개111step IoU0.846515, 재로드오차0.
- D1~D4한제품5시점과적합통과. D5는126step/480초제한종료, 재로드최종IoU0.656058/Recall1.0.
  게이트미통과로D6미실행. 원래E4실험과새D4단계를혼동하지않는다.
- CPU회귀는동일제품프로파일에서12~18초를재현하지못함. 이후동시진단중10~27초step관측.
  WSL가시2core/4thread; 과거부하이력부족으로원인확정은보류.
- 새손실7종+기존BCE/Dice대조경로, UNKNOWN/유효픽셀, Validation설정전달, 동점AP처리검증.
- 최종pytest151통과/실패0. 이번소스/시험Ruff통과, 전체Ruff는기존Notebook36건+별도작업시험1건잔존.
- 근거: reports/spatial/rootcause/ROOT_CAUSE_SUMMARY.md 및전문보고서. 전체30품목본학습/GPU/정상제품기반생성능력은검증하지않음.

## 2026-12-01 Stage1 정규화 / 평가 개선
- Stage1 dropout(default0), 기존 weight_decay 호환 유지, AUPRC best 저장 및 독립 검증 주기/early-stop 상태 복구 구현.
- 기본0.5+최적threshold 동시 출력, review --force/--skip-existing 구현.
- 실제448px 5시점 2epoch 스모크 EARLY_STOP/best 저장 확인; 기본값 회귀 가중치 bitwise 동일. 관련 pytest16 통과.
- 두 비교 본 실험 미실행, 일반화 개선 미검증. 상세: reports/spatial/regularization_v1/VALIDATION.md.

## 2026-12-01 P6 anti-collapse 연구 마무리
- PARTIALLY_VERIFIED. 기존 P6 및 P3/P5/초기화 특징 진단, queue count 재구성, 동일ID stale/fresh bank 교체, gradient 충돌 검사 완료.
- A1/A2/detached-bank variance 각300step 완료했으나 붕괴 해결 실패. Fresh screening263step은 잠정 전역 붕괴 완화, 동일품목 식별 개선 미검증.
- Fresh 연속 실행은 사용자 마무리 요청으로233step SIGNAL 종료. checkpoint 저장/strict load 확인. 300/1000/2000step 연속 검증 미완료; 후반 안정성·GAN 적합성 미검증.
- 테스트99개/전체 spatial/scn Ruff 통과, 원본 checkpoint8개 SHA 동일 확인. 기존 실험·공유ZIP 보존, Stage2/3·제품수 확대·push 미실행.
- 상세: reports/spatial/scn/p6_anti_collapse_v1/START_HERE.md. 신규 공유ZIP: share/p6_anti_collapse_v1_20261201.zip.
