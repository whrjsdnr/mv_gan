# 파일 수정 책임

| 경로 | 소유자 | 수정 원칙 |
|---|---|---|
| src/hcgan/spatial/*.py | A | 그룹/관측/가시성/대응/샘플링/형태/투영/공간 QC |
| configs/spatial, tests/spatial, notebooks/spatial, reports/spatial | A | 동일 Fixture/seed와 실제 실행 근거 |
| src/hcgan/generative/*.py | B | G/D/fusion/손실/학습/모델 QC |
| configs/generative, tests/generative, notebooks/generative, reports/generative | B | 같은 공간 조건을 고정한 비교 |
| src/hcgan/contracts/*.py, common/*.py, configs/common, tests/contracts | 공동 승인 | 버전/마이그레이션/양쪽 테스트 |
| adapters/*.py, integration/*.py, team_cli.py, tests/integration | 공동 | Mock/real 출처를 유지 |
| docs/developer_a | A | 시작 문서·실험·보고서 |
| docs/developer_b | B | 시작 문서·실험·보고서 |
| pyproject.toml, uv.lock, cli.py, AGENTS.md, 공통 문서 | 공동 | 의존성과 CLI 회귀 검사 |
| 기존 data/geometry/models/losses/training/quality/morphology/common.py/spatial.py | 보호·공동 | 재사용 우선, 로직 변경 시 기존 회귀 테스트 |
| 기존 runs/artifacts 및 ~/MV, ~/agent | 수정 금지 | 신규 실행은 다른 출력 폴더 |

common.py/spatial.py의 namespace 확장은 하위 폴더 추가를 위한 호환 처리입니다. 기존 함수를 복제하지 않았습니다.
업무량 조정을 위해 A가 공간 QC 외에 생성 경계/근접중복의 수치 분석과 비교 그래프를 담당하고,
B가 differentiable loss·공동 Gradient·학습 안정성을 담당합니다. 모델의 gradient 코드를 A에게 떠넘기지 않습니다.
