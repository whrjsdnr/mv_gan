# 개발자 B: Multi-view Generative Architecture

먼저 TEAM_QUICKSTART.md → COMMON_INTERFACE_SPEC.md → MODULE_OWNERSHIP.md를 읽으세요.
자신의 브랜치: feature/multiview-generative. 소유 경로: src/hcgan/generative, configs/tests/notebooks/reports의 generative 하위입니다.
기존 단일 시점 구현을 복제하지 말고 재사용 진입점부터 따라가세요. 코드 한글 주석은 입력·처리 이유·출력 순서로 읽습니다.

```bash
uv sync --locked
uv run hcgan generative doctor
uv run pytest tests/generative tests/contracts
```

공간모듈 없이 명시적 MockSpatialProvider로 모델 Shape/Gradient를 확인합니다.
본인의 CODEX_TASK_PROMPT.md를 새 Codex 세션에 전달하면 시작할 수 있습니다.
공통30K가 없으므로 현재 Fixture는 DEV_ONLY입니다. 원본 MV/agent, 기존 runs, remote는 변경하지 않습니다.

사용자 추가 지시: 가짜 데이터셋·가상 정상 RGB·임의 불량 정답을 만들지 않습니다. 기존 실제 Fixture/GT를 우선 사용하세요. Mock은 명시적 Overlay/계약 확인에만 제한합니다. 숫자 Tensor는 단위 테스트의 Shape/오류 검사에서만 쓰고 학습/평가 데이터로 저장하지 않습니다. 전체 데이터는 30품목이고 24는 3품목에서 선정한 개발용 제품 수입니다.
