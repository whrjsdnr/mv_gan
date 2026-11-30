"""실제 데이터 우선이라는 사용자 지시를 문서와 시작 명령에 일관되게 반영합니다."""

from hcgan.common import ROOT

paths = list((ROOT / "docs").rglob("*.md")) + [
    ROOT / name
    for name in [
        "TEAM_QUICKSTART.md",
        "TEAM_DEVELOPMENT_GUIDE.md",
        "COMMON_INTERFACE_SPEC.md",
        "MULTIVIEW_ARCHITECTURE.md",
        "DEVELOPER_A_TASKS.md",
        "DEVELOPER_B_TASKS.md",
        "JOINT_INTEGRATION_PLAN.md",
        "EXPERIMENT_COMPARISON_PLAN.md",
    ]
]
for p in paths:
    s = p.read_text()
    for before, after in [
        (
            "uv run hcgan integration validate-contracts --provider mock",
            "uv run hcgan integration validate-contracts --provider existing --data-root /자신의/Real-IAD/dataset",
        ),
        (
            "uv run hcgan generative validate-input --provider mock",
            "uv run hcgan generative validate-input --provider existing --data-root /자신의/Real-IAD/dataset",
        ),
        (
            "uv run hcgan generative preview --provider mock --generator mock",
            "uv run hcgan generative preview --provider existing --generator mock --data-root /자신의/Real-IAD/dataset",
        ),
        (
            "uv run hcgan generative smoke-test --device cpu --provider mock",
            "uv run hcgan generative smoke-test --device cpu --provider existing",
        ),
        (
            "uv run hcgan spatial preview-projection --provider mock",
            "uv run hcgan spatial preview-projection --provider mock --data-root /자신의/Real-IAD/dataset",
        ),
        (
            "uv run hcgan spatial export-conditions --provider mock --data-root",
            "uv run hcgan spatial export-conditions --provider existing --data-root",
        ),
        (
            "--conditions artifacts/team/spatial_conditions.json --data-root /자신의/Real-IAD/dataset\n```\n위 Export가 실제 영상 + Mock 조건인 경우만 provider mock을 사용합니다. 실제 A 조건이면 real을 명시합니다.",
            "--conditions artifacts/team/spatial_conditions.json --data-root /자신의/Real-IAD/dataset\n```\nexisting은 실제 관측 마스크를 보존한 비정합 기준선입니다. 검증된 실제 A 대응 모듈이 완성되면 real로 구분합니다.",
        ),
        (
            "provider real/기존 멀티뷰 공간모듈은 아직 NOT_IMPLEMENTED(종료3)입니다.",
            "provider real은 아직 NOT_IMPLEMENTED(종료3)입니다. existing은 실제 영상/주석을 읽는 기준 Adapter입니다.",
        ),
    ]:
        s = s.replace(before, after)
    if p.name in ["CODEX_TASK_PROMPT.md", "START_HERE.md"]:
        s += "\n사용자 추가 지시: 가짜 데이터셋·가상 정상 RGB·임의 불량 정답을 만들지 않습니다. 기존 실제 Fixture/GT를 우선 사용하세요. Mock은 명시적 Overlay/계약 확인에만 제한합니다. 숫자 Tensor는 단위 테스트의 Shape/오류 검사에서만 쓰고 학습/평가 데이터로 저장하지 않습니다. 전체 데이터는 30품목이고 24는 3품목에서 선정한 개발용 제품 수입니다.\n"
    p.write_text(s)
policy = """

## 실제 데이터 우선 정책

전체 데이터셋은 **30품목**입니다. Fixture는 그중 3품목에서 **24제품(품목당8), 120이미지**만
선정한 DEV_ONLY 개발 부분집합입니다. 공통30K를 대체하지 않으며 클래스/품목 수를 줄인 것이 아닙니다.
일반 CLI는 가상 정상 RGB나 임의 불량 패치를 만들지 않습니다. 실제 정상5시점 + 실제 NG 관측 마스크 +
실제 Fixture GT 히트맵을 사용합니다. existing은 이 비대응 관측 묶음 기준 Adapter이며 물리 투영의 정답이 아닙니다.
shared ID의 DEV_OBSERVATION_SET는 시험 조건 묶음 ID이고 동일 물리 불량 instance가 확인되었다는 뜻이 아닙니다.
마스크 누락은 UNKNOWN, 공통 방향0/강도.5는 개발 설정값이며 측정 정답이 아닙니다.
실제 마스크 전체가 정상 ROI에 들어가는 조합만 허용하고 조건을 만족하지 않으면 다른 품목을 명시하도록 실패합니다.
예를 들어 현재 전체5시점 검사에서 toothbrush는 호환 조합이 없어 자동으로 ROI/마스크를 수정하지 않습니다.
기본 관측 연결 예시는 bottle_cap입니다. 일반 계약/모델 시험은 합성 데이터셋을 export하지 않습니다.

Mock Overlay는 원본에 실제 주석의 위치·BBox를 표시하는 시각화이며 GAN 합성 결과가 아닙니다.
가상 Tensor는 단위 테스트의 Shape/gradient 경계 확인만을 위해 메모리에서 사용합니다. 가상 데이터 학습 경로는
비활성화했습니다. 초기 준비 중 실행한 Mock 기능 시험 이력은 보존하되 실제 학습 근거/공유 파생 자산에서 제외합니다.
팀원용 공유 ZIP에는 원본 데이터셋/가중치/가상 정상 이미지/합성 RGB 예시는 넣지 않습니다.
"""
for name in [
    "TEAM_QUICKSTART.md",
    "TEAM_DEVELOPMENT_GUIDE.md",
    "COMMON_INTERFACE_SPEC.md",
    "MULTIVIEW_ARCHITECTURE.md",
]:
    p = ROOT / name
    p.write_text(p.read_text() + policy)
(ROOT / "docs/common/DATA_PROVENANCE_POLICY.md").write_text("# 데이터 출처와 수량 구분\n" + policy)
# 프롬프트와 기본 실행을 모두 같은 데이터 정책으로 맞춥니다.
p = ROOT / "TEAM_QUICKSTART.md"
s = p.read_text().replace(
    "uv run hcgan generative validate-input --provider existing --data-root /자신의/Real-IAD/dataset --conditions artifacts/team/spatial_conditions.json --data-root /자신의/Real-IAD/dataset",
    "uv run hcgan generative validate-input --provider existing --conditions artifacts/team/spatial_conditions.json --data-root /자신의/Real-IAD/dataset",
)
p.write_text(s)
print("실제 데이터 우선 정책과 품목/제품 수를 문서에 반영했습니다.")
