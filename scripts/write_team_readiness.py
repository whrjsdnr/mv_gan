"""실제 파일과 실행 로그를 읽어 2인 개발 준비 상태만 보고합니다."""

import json

from hcgan.common import ROOT

fixture = json.loads((ROOT / "tests/fixtures/multiview/fixture_expected_results.json").read_text())
tests = (ROOT / "reports/integration/team_pytest.log").read_text().strip()
cli = json.loads((ROOT / "reports/integration/team_cli_validation.json").read_text())
counts = {
    name: len(list((ROOT / f"src/hcgan/{name}").glob("*.py")))
    for name in ["spatial", "generative", "contracts", "adapters", "integration", "common"]
}
text = f"""# MV-HCGAN 팀 개발 준비 — READY_FOR_PARALLEL_DEVELOPMENT

이 상태는 두 개발자가 독립적으로 연구를 시작할 수 있다는 뜻입니다. 최종 멀티뷰 GAN이나 본 학습
준비가 완료되었다는 뜻이 아닙니다. 공통30K/GPU/실제 기하학 대응/생성 품질은 아직 미확보입니다.

1. **기존 CPU 실제 구현**: 보존 커밋 83775de. 52개 기존 단일 시점 회귀, 실제 Real-IAD 100step64px,
   500step128px(77.9s, 평균.154s/step, 최대 관측 RSS567MiB), custom10step,256px3step,
   정확한 checkpoint50→100 replay. reports/EXISTING_IMPLEMENTATION_AUDIT.md 및 CSV로 소스/증거 대조.
2. **재사용**: data/geometry/spatial/morphology/models/losses/training/quality. 새 진입점은 import 재사용이며
   기존 로직을 복제하지 않았습니다. common.py/spatial.py는 namespace 하위 경로만 확장했습니다.
3. **신규 연구**: 실제 시점 대응/가시성 예측/부위 규칙/투영(A), fusion/MV D/공동 일관성·가시성 손실/
   공동 gradient 및8GB 최적화(B). NOT_IMPLEMENTED로 남겼고 자동 Mock 대체가 없습니다.
4. **A 업무량**: 현재 spatial 진입 파일 {counts["spatial"]}개(일부 재사용·일부 미구현). 통계/특징점(ORB/SIFT)/
   부위/근사표면/평면 한정 변환/가시성/공통형태·투영의 연구와 데이터 검수 부담이 큽니다.
   기획상 14~22인일 + 생성 수치 QC/비교분석2인일 = 16~24인일 추정입니다.
5. **B 업무량**: generative 진입 파일 {counts["generative"]}개. 단일 시점 G/D/조건/loss/optimizer는 재사용하지만
   cross-view5방법, MV D, 공동손실·재계산/AMP/accumulation 비교는 신규입니다.
   기획상 16~24인일 중 수치 QC/비교분석2인일을 A로 분담하면 14~22인일 추정입니다.
6. **균형**: 파일 수만으로 균등하다고 판단하지 않습니다. B는 gradient/메모리 디버깅, A는 대응 정답 부재와
   수동 검수 위험이 큽니다. 위 분담은 비슷한 범위이며 공동 통합4~8인일(각자)의 추가 부담을 별도로 둡니다.
   이는 사람의 계획 추정이고 실측/일정 약속이 아닙니다. 초보자는 이론 학습과 첫 비교 구현에 더 시간이 필요합니다.
7. **의존성**: A→contracts→B, 양쪽은 common과 고정Fixture만 공유합니다. A는 annotation Overlay로,
   B는 실제 기존 baseline과 작은 계약 단위시험으로 상대 구현을 기다리지 않습니다. 공동계약 변경은 develop에서 합의합니다.
8. **인터페이스**: MultiViewProduct/SharedDefectCondition/ViewDefectCondition/MultiViewGANInput/Output
   실제 dataclass와 검증 코드. C1~C5, 141 의미/순서, ROI/좌표/NaN UNKNOWN, dense/lazy一致,
   제품ID/공통조건ID/manifest/checkpoint 추적을 검사합니다. K5 순서 H/conf/rare/unseen/ROI, Z8 공통설정.
   기존 모델의 H/rare/unseen/conf/ROI는 adapter가 재배열합니다.
9. **Adapter**: MockGenerator는 주석 Overlay 전용. 일반 Spatial existing/mock 실행은 실제 정상 RGB와
   실제 NG 마스크/GT 히트맵을 사용합니다. 데이터 없는 Mock 호출은 실패하며 가상 RGB를 만들지 않습니다.
   숫자 Tensor는 단위시험에만 한정하며 Mock 데이터 학습은 사용자 지시에 따라 비활성화했습니다.
   기존 학습모델 연결 시험은 Tensor/계약만 확인하고 합성 데이터셋을 export하지 않습니다.
10. **Fixture**: 전체 데이터는 **30품목**. 개발부분집합은 **{len(fixture["categories"])}품목,
    {fixture["products"]}제품, {fixture["views"]}이미지**, 각품목8제품·C1~C5입니다. 기존 Train에서만 선택했고
    공통30K가 없으므로 DEV_ONLY입니다. category_coverage.csv는 30품목 전체와 Fixture 포함 여부를 구분합니다.
    사례 수: {json.dumps(fixture["case_counts"], ensure_ascii=False)}.
    한 시점 양성 관측은 다른 시점 무결함을 뜻하지 않습니다. NG 마스크 누락은 UNKNOWN입니다.
    fixture_products/views/conditions/manifest_sha256/expected_results 5파일 및 상대 경로로 공유합니다.
11. **히트맵**: 기존 실제 위치 ~/MV/outputs/windows_preserved_20261111_v1/occupancy_*.npy,
    presence_count.npy,observation_count.npy; 생성 mv_analysis/presence_heatmaps.py.
    신규 Fixture는 실제 GT로3품목×5시점 **15개 DEV_ONLY 그룹**을 별도로 구축했습니다.
    이는 최종30품목×5시점150개를 대체하지 않습니다. 기존 단일 시점 base1+class3도 보존했습니다.
    원본 기존 배열의 경로/크기/SHA/재구축 방법은 supplemental/EXTERNAL_ASSETS.json입니다.
12. **공통 매니페스트**: 요청한 Benchmark30K master/product/train/val/test suite 미발견. 기존151050장
    metadata와 141 taxonomy만 확보했습니다. DEV_ONLY 인터페이스는 동작하나 최종 실험은 BLOCKED_BY_MANIFEST.
13. **독립 개발**: 가능. A/B별 테스트·CLI·문서·프롬프트 제공. existing 관측Adapter는 정상과 NG가 비대응이며
    동일 물리 instance를 보장하지 않으므로 APPROXIMATE입니다. 실제 마스크 전체 ROI 조건에 맞지 않으면 실패합니다.
    현재 bottle_cap 예제는 동작하고 toothbrush 전체5시점 조합은 거절됩니다. ROI를 임의 확대하지 않았습니다.
14. **검증**: {tests}. 담당자별 독립 pytest도 실행했습니다. CLI 실제/예상실패 검증
    {sum(r["passed"] for r in cli["executions"])}/{len(cli["executions"])}, 하위 명령 --help
    {len(cli["help"])}개 모두 성공. 미구현 대응/real+real은 종료3, 데이터 없는 Mock은 종료2가 정상 기대값입니다.
    Ruff check/format 통과. 실제 원본120경로 존재 검사, 실제 조건 Export→B 재로딩, 실측 기존모델 연결,
    실제 단일시점2step smoke와10step baseline을 추가 실행했습니다. 가상 데이터 학습 결과로 대체하지 않았습니다.
15. **Git**: CPU 보존 기준83775de. 준비 완료 커밋에서 main/develop/feature/multiview-spatial/
    feature/multiview-generative를 동일 시작점으로 준비합니다. 최종 실제 해시는 ZIP의 BRANCH_STATE.json에
    기록·검증합니다. 원격 추가/변경/push와 강제 reset은 수행하지 않습니다. 기존 origin은 보존합니다.
16. **시작 명령**: TEAM_QUICKSTART.md. A: `uv run pytest tests/spatial tests/contracts`,
    `uv run hcgan spatial analyze-multiview --data-root /실제/dataset`.
    B: `uv run pytest tests/generative tests/contracts`,
    `uv run hcgan generative validate-input --provider existing --data-root /실제/dataset`,
    supplemental bind 후 `uv run hcgan generative train --config configs/generative/cpu_baseline.yaml`.
17. **Codex 프롬프트**: docs/developer_a/CODEX_TASK_PROMPT.md, docs/developer_b/CODEX_TASK_PROMPT.md.
    새 코드/주석과 팀 문서는 초보자가 읽을 수 있도록 한글로 작성했습니다.
18. **통합 주의**: UNKNOWN은 정상 정답이 아닙니다. shared observation ID는 동일 물리 불량 정답이 아닙니다.
    Affine/Homography는 적용 가정 확인 후, GUI 근사좌표는 정답으로 금지. 독립 순차 backward는 공동 feature
    loss와 같지 않습니다. 합성은 Train만, Val/Test 불변, 정상-only AD에 불량 자동 편입 금지.
19. **미완료/차단**: 실제 투영·fusion/MV D/공동손실·기하학정답/카메라 보정·CAD·깊이·cross-view defect ID,
    공통30K, 물리 생성품질,8GB GPU 실측 및 downstream 증강효과. 이번 준비에서 연구 모듈을 미리 완성하지 않았습니다.

## 공유 ZIP과 보존

share/MV_HCGAN_TEAM_BUNDLE.zip은 소스/환경/계약/테스트/한글 문서/Fixture와 supplemental을 포함합니다.
share/MV_HCGAN_SUPPLEMENTAL.zip은 Git에서 제외된 실제 GT 배열·작은 파생 매니페스트·수치 조건만 담습니다.
원본 데이터셋, 모델 가중치, 가상 정상 이미지, 합성 RGB 예시, 가상환경, 인증정보는 제외합니다.
초기 Mock 기능시험 이력은 원래 프로젝트에 보존하되 실제 학습 근거나 공유 이미지로 사용하지 않습니다.
기존 가중치/학습 결과/원본프로젝트는 삭제·덮어쓰지 않았습니다. 바인딩 도구는 기존 state가 있으면 중단합니다.

깨끗한 다른 디렉터리의 ZIP 재로딩/파일목록·SHA 검사 결과는 share/PACKAGE_VALIDATION.json에 기록합니다.
이 준비 상태는 최종 멀티뷰 학습이나 30품목 전체 공간 대응 완성을 의미하지 않습니다.
"""
(ROOT / "reports/TEAM_DEVELOPMENT_READINESS.md").write_text(text)
with (ROOT / "STATUS.md").open("a") as f:
    f.write("""

## MV-HCGAN 팀 준비

- 팀 독립 개발 상태: **READY_FOR_PARALLEL_DEVELOPMENT**. 본 학습 상태는 기존 BLOCKED_BY_MANIFEST 유지.
- 전체30품목 보존; DEV_ONLY Fixture는3품목24제품120이미지. 실제 GT Fixture 히트맵15개 추가.
- 공통 계약/lazy 입력/실제 관측 Adapter/명시적 Overlay/독립 CLI·테스트·한글 문서·Codex 프롬프트 준비.
- 가상 정상 RGB·임의 불량 패치 학습은 일반 실행에서 제외. 숫자 Tensor는 단위시험만 사용.
- 실제 시점 대응/fusion/MV D/공동손실은 연구 과제로 남겼으며 미구현을 명시함.
- 상세 검증·역할·제약·공유 ZIP은 reports/TEAM_DEVELOPMENT_READINESS.md 참조.
""")
print("팀 개발 준비 보고서를 기록했습니다.")
