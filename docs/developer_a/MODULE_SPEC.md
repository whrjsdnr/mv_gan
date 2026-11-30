# A: Multi-view Spatial Intelligence 모듈 명세

공통 입력/출력의 필드는 COMMON_INTERFACE_SPEC.md와 실제 contracts/types.py가 기준입니다.
계약을 임의로 바꾸지 않고 각 모듈의 구현과 비교 결과를 아래 단계에 연결하세요.

- A1 제품 단위 5시점 분석: `multiview_dataset.py, data.py`; 제품·시점 CSV → MultiViewProduct; 완료=누락 시점은 명시적 실패, 제품24개 Fixture 통과.
- A2 동시 관측·가시성 분석: `cooccurrence.py, visibility.py`; KNOWN/MISSING 주석 → count/known/확률/가시성; 완료=빈 분모 NaN, 동일 인스턴스 정답으로 오해하지 않음.
- A3 시점 대응 비교: `geometry.py, correspondence.py(미구현)`; 제품5시점/검토 대응점 → 변환·신뢰도·상태; 완료=보정/정답 없으면 오차 N/A, 추정 방법과 실패 원인 기록.
- A4 희소·미관측 위치 선정: `sampling.py → 기존 spatial.py`; GT H/count/ROI/부위 → 위치 정책; 완료=UNKNOWN0채택, 전체 마스크 포함, 목표 분포 검증.
- A5 형태·공통 조건 생성: `morphology.py → 기존 morphology`; 실제 mask 통계 → SharedDefectCondition; 완료=면적/방향/강도 단위·원본141 ID 유지.
- A6 시점별 마스크 투영: `projection.py(미구현), contracts`; 공통 조건/대응 추정 → ViewDefectCondition×5; 완료=ROI/마스크 전체/가시성/transform 검증, MOCK과 real 분리.
- A7 공간 및 수치 품질 검수: `validation.py, 기존 quality.py`; 5조건/수동검토 → 통과·실패·검토사유; 완료=정답 없는 위치오차를 만들지 않고 실패사례 패널 보존.
- A8 GAN 입력 Export: `integration.export_conditions, adapters.condition_json`; 검증 조건 → 숫자 JSON/manifest SHA; 완료=tests/contracts·spatial·integration 통과.

CPU는 H/W64 또는128, 제품batch1, base8/16, workers0입니다. 기존 baseline tensor와 모델은
멀티뷰 물리 대응을 보장하지 않습니다. NOT_IMPLEMENTED 부분은 본인이 직접 구현·비교할 핵심 연구입니다.
