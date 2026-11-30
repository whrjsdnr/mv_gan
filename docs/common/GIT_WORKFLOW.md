# 로컬 Git 병렬 개발

CPU 보존 기준: 83775de. 이번 준비 완료 커밋을 main/develop/두 feature의 동일 시작점으로 사용합니다.
실제 해시/브랜치 일치 검증은 공유 ZIP의 BRANCH_STATE.json과 reports/TEAM_DEVELOPMENT_READINESS.md를 확인하세요.
기존 origin은 보존하며 remote 변경/push는 사용자가 직접 관리합니다. 강제 reset/push는 하지 않습니다.

```bash
git log -3 --oneline
git branch --list
# 담당자별 독립 디렉터리가 필요할 때 사용자가 실행합니다. 이번 작업에서는 만들지 않았습니다.
git worktree add worktrees/spatial feature/multiview-spatial
git worktree add worktrees/generative feature/multiview-generative
```

각 worktree에서 uv sync --locked를 실행합니다. 원본 dataset은 같은 read-only 경로를 공유합니다.
무시된 분석 배열·baseline manifest는 supplemental을 별도 연결합니다. .venv를 worktree 간 공유하지 않습니다.
A/B는 자기 소유 경로를 우선 수정하고 공통 변경은 develop에서 작게 합의합니다.
merge 전 두 feature가 같은 contract version을 쓰는지 검사합니다. 재학습 결과/데이터/weights는 커밋하지 않습니다.
Git 원격 작업은 이 문서의 자동 실행 범위가 아닙니다.
