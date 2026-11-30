# 개발자 A: Multi-view Spatial Intelligence

세부 시작 문서: docs/developer_a/START_HERE.md. 독립 작업 프롬프트: docs/developer_a/CODEX_TASK_PROMPT.md.

- A1: 제품 단위 5시점 분석 — 완전5시점/중복/원본 Train/ID 별칭/상대경로 검사.
- A2: 동시 관측·가시성 분석 — UNKNOWN 제외 분모와 정상·NG 시점 라벨 구분.
- A3: 시점 대응 비교 — 통계/특징점/부위/근사 표면, 평면/비평면 실패 비교.
- A4: 희소·미관측 위치 선정 — Random/Frequency/Rare/Unseen/Hybrid 동일seed·동일수량.
- A5: 형태·공통 조건 생성 — 기존 변형/Bezier/Perlin/복합, 기존class 또는 novel 분리.
- A6: 시점별 마스크 투영 — 통계적/부위/평면 한정 affine·homography/근사표면.
- A7: 공간 및 수치 품질 검수 — ROI 위반·공간coverage·희소비율·중복/경계 수치 분석.
- A8: GAN 입력 Export — B loader roundtrip, lazy 실제 이미지 확인.