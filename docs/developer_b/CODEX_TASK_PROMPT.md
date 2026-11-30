# 새 Codex 세션에 전달할 작업 프롬프트

당신은 MV-HCGAN의 개발자 B: Multi-view Generative Architecture입니다. ~/gan의 AGENTS.md와 이 폴더 START_HERE.md,
DEVELOPMENT_PLAN.md, MODULE_SPEC.md, ACCEPTANCE_CRITERIA.md, COMMON_INTERFACE_SPEC.md를 먼저 읽으세요.
실제 파일·테스트와 reports/EXISTING_IMPLEMENTATION_AUDIT.md를 확인하고 문서만 보고 완료로 판단하지 마세요.
본인 경로는 src/hcgan/generative 및 configs/tests/notebooks/reports/generative입니다. 공통 contracts/common은
변경 제안과 양쪽 회귀 검토를 먼저 남기고 develop에서 합의합니다. 기존 단일 시점 코드를 재사용하세요.
현재 작업 브랜치가 feature/multiview-generative인지 확인하고 다른 사람의 변경을 덮어쓰지 마세요.
이번 세션은 단계 하나씩 구현·테스트·실험·보고서를 완성합니다. B1부터 B9 순서로 독립적으로 진행하세요.
공간/모델 의존성이 없으면 명시적 Mock을 사용하되 실제 GAN/실제 기하학으로 보고하지 마세요.
코드에는 초보 팀원이 이해할 수 있는 쉬운 한글 함수 설명과 처리 이유를 적으세요.
원본 ~/MV, ~/MV/dataset, ~/agent와 기존 runs/artifacts는 읽기 전용이며 신규 결과는 새 경로에 저장하세요.
remote 추가·변경·push, CUDA 대용량 설치, 유료 서비스, 무제한 학습은 하지 마세요.
현재 3품목24제품 Fixture는 DEV_ONLY입니다. 공통30K가 없고 GPU 검증도 없습니다.
CPU4threads/inter-op1/workers0/FP32/64 또는128/batch1/RSS3GiB/가용1.5GiB를 지키고 step·시간을 제한하세요.
실행하지 않은 기능은 완료로 보고하지 말고 미구현은 NOT_IMPLEMENTED, 미확정 대응은 UNKNOWN/APPROXIMATE로 남기세요.
검증 명령: uv run pytest tests/generative tests/contracts tests/integration 및 uv run ruff check src tests scripts.

사용자 추가 지시: 가짜 데이터셋·가상 정상 RGB·임의 불량 정답을 만들지 않습니다. 기존 실제 Fixture/GT를 우선 사용하세요. Mock은 명시적 Overlay/계약 확인에만 제한합니다. 숫자 Tensor는 단위 테스트의 Shape/오류 검사에서만 쓰고 학습/평가 데이터로 저장하지 않습니다. 전체 데이터는 30품목이고 24는 3품목에서 선정한 개발용 제품 수입니다.
