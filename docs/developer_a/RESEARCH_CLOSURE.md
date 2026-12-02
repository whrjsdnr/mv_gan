# 자체 다중 시점 공간 조건 모델 연구 종료

팀 결정에 따라 자체 GAN 선행 공간 조건 모델의 추가 학습을 종료하고,
VGGT + MASt3R + AnomalyAny 조합의 통합 개발 방향으로 인계합니다.
이는 GAN 전체의 불가능성이나 전체 cGAN 학습 실패를 의미하지 않습니다.
주 연구 범위는 공간 표현과 공간 조건 생성의 선행 검증이었습니다.

## 보존한 자료

- 기존 P0~P13 및 Task-driven 코드·실험·체크포인트·Worktree를 보존합니다.
- 데이터 처리, 제품 단위 분할, 대응 캐시, 좌표 변환, Mask/UNKNOWN 계약을 인계합니다.
- 공유 표현의 활용과 물리적 다중 시점 일관성은 충분히 검증되지 않았습니다.
- 팀원 통합 Smoke 성공은 보고된 내용이며, 실행 자료의 직접 검증과 구분합니다.

## 로컬 종료 산출물

저장소 루트 기준 `reports/final_research_review/`에 다음 자료가 있습니다.
이 폴더는 로컬 산출물이며 Git에는 등록하지 않습니다.

- `START_HERE.md`: 전체 안내와 검증 제한
- `RealIAD_5View_GAN_Final_Research_Review.pptx`: 편집 가능한 발표자료 82장
- `RealIAD_5View_GAN_Final_Research_Review.pdf`: 동일 내용의 배포 PDF
- `FINAL_RESEARCH_REPORT.md`, `PRESENTATION_SCRIPT.md`: 보고서와 발표 대본
- `EXPERIMENT_MASTER_TABLE.csv`, `RESEARCH_EVIDENCE_INDEX.csv`: 실행 기록과 근거 색인
- `OPEN_REPORT.html`: 실제 그림을 포함한 독립 열람 보고서
- `qa/QUALITY_ASSURANCE.json`: 파일 구조·근거·레이아웃·보존 검증

PPT 본문과 도형은 편집 가능하고 실측 그래프는 삽입 이미지입니다.
PDF/PNG는 같은 SlideSpec에서 생성했으며 Office 자체 렌더링 검증은 미실시입니다.
82개 발표자 노트, 실험 이미지 도판 17종과 실측 그래프 23종을 포함합니다.

## 저장소 관리 원칙

- 원본 데이터, 가중치, 체크포인트, 생성 이미지, 전체 로그, 머신별 경로를 Git에 넣지 않습니다.
- 기존 미커밋 `stage1.py`의 Token/Attention 변경은 삭제하거나 자동으로 합치지 않습니다.
- P6-F2와 P8-MVC Worktree의 미커밋 작업도 보존합니다.
- 기존 실험 큐와 과거 추가 학습 제안은 자동 실행하지 않습니다.
- commit, push, merge, Worktree/브랜치 삭제는 별도 명시적 승인 없이 수행하지 않습니다.
