# 개발자 A: Multi-view Spatial Intelligence 단계별 계획

추정 일정은 보고서의 범위이며 실제 작업시간 측정값이 아닙니다. 매 단계는 다음 공통 보고서 형식을 사용합니다.
입력 SHA/제품·시점 수/분할/알고리즘 가정/비교 설정/실행명령/seed/측정 지표/실패사례/미확정 사항/다음 결정.

## A1 — 제품 단위 5시점 분석

- 목적: 제품 단위 5시점 분석
- 필요한 이론: 멀티뷰 주석/표본 선택/누수
- 재사용 코드: multiview_dataset.py, data.py
- 입력 → 출력/내부 연산: 제품·시점 CSV → MultiViewProduct
- 구현·비교: 완전5시점/중복/원본 Train/ID 별칭/상대경로 검사
- 테스트와 완료 기준: 누락 시점은 명시적 실패, 제품24개 Fixture 통과
- 보고서: reports/spatial/A1_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## A2 — 동시 관측·가시성 분석

- 목적: 동시 관측·가시성 분석
- 필요한 이론: 조건부 확률/결측 자료/표본 편향
- 재사용 코드: cooccurrence.py, visibility.py
- 입력 → 출력/내부 연산: KNOWN/MISSING 주석 → count/known/확률/가시성
- 구현·비교: UNKNOWN 제외 분모와 정상·NG 시점 라벨 구분
- 테스트와 완료 기준: 빈 분모 NaN, 동일 인스턴스 정답으로 오해하지 않음
- 보고서: reports/spatial/A2_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## A3 — 시점 대응 비교

- 목적: 시점 대응 비교
- 필요한 이론: ORB/SIFT, Affine/Homography 가정, epipolar 개념
- 재사용 코드: geometry.py, correspondence.py(미구현)
- 입력 → 출력/내부 연산: 제품5시점/검토 대응점 → 변환·신뢰도·상태
- 구현·비교: 통계/특징점/부위/근사 표면, 평면/비평면 실패 비교
- 테스트와 완료 기준: 보정/정답 없으면 오차 N/A, 추정 방법과 실패 원인 기록
- 보고서: reports/spatial/A3_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## A4 — 희소·미관측 위치 선정

- 목적: 희소·미관측 위치 선정
- 필요한 이론: 확률 가중치/관측 신뢰도/분포 검정
- 재사용 코드: sampling.py → 기존 spatial.py
- 입력 → 출력/내부 연산: GT H/count/ROI/부위 → 위치 정책
- 구현·비교: Random/Frequency/Rare/Unseen/Hybrid 동일seed·동일수량
- 테스트와 완료 기준: UNKNOWN0채택, 전체 마스크 포함, 목표 분포 검증
- 보고서: reports/spatial/A4_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## A5 — 형태·공통 조건 생성

- 목적: 형태·공통 조건 생성
- 필요한 이론: 형태학/스켈레톤/조건 정규화
- 재사용 코드: morphology.py → 기존 morphology
- 입력 → 출력/내부 연산: 실제 mask 통계 → SharedDefectCondition
- 구현·비교: 기존 변형/Bezier/Perlin/복합, 기존class 또는 novel 분리
- 테스트와 완료 기준: 면적/방향/강도 단위·원본141 ID 유지
- 보고서: reports/spatial/A5_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## A6 — 시점별 마스크 투영

- 목적: 시점별 마스크 투영
- 필요한 이론: 가시성/좌표 프레임/부분 가림
- 재사용 코드: projection.py(미구현), contracts
- 입력 → 출력/내부 연산: 공통 조건/대응 추정 → ViewDefectCondition×5
- 구현·비교: 통계적/부위/평면 한정 affine·homography/근사표면
- 테스트와 완료 기준: ROI/마스크 전체/가시성/transform 검증, MOCK과 real 분리
- 보고서: reports/spatial/A6_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## A7 — 공간 및 수치 품질 검수

- 목적: 공간 및 수치 품질 검수
- 필요한 이론: 측정오차/coverage/불확실성
- 재사용 코드: validation.py, 기존 quality.py
- 입력 → 출력/내부 연산: 5조건/수동검토 → 통과·실패·검토사유
- 구현·비교: ROI 위반·공간coverage·희소비율·중복/경계 수치 분석
- 테스트와 완료 기준: 정답 없는 위치오차를 만들지 않고 실패사례 패널 보존
- 보고서: reports/spatial/A7_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## A8 — GAN 입력 Export

- 목적: GAN 입력 Export
- 필요한 이론: 자료 계약/버전/재현성
- 재사용 코드: integration.export_conditions, adapters.condition_json
- 입력 → 출력/내부 연산: 검증 조건 → 숫자 JSON/manifest SHA
- 구현·비교: B loader roundtrip, lazy 실제 이미지 확인
- 테스트와 완료 기준: tests/contracts·spatial·integration 통과
- 보고서: reports/spatial/A8_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

