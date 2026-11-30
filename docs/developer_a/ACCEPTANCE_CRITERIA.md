# A: Multi-view Spatial Intelligence 완료 기준

- [ ] A1: 누락 시점은 명시적 실패, 제품24개 Fixture 통과.
- [ ] A2: 빈 분모 NaN, 동일 인스턴스 정답으로 오해하지 않음.
- [ ] A3: 보정/정답 없으면 오차 N/A, 추정 방법과 실패 원인 기록.
- [ ] A4: UNKNOWN0채택, 전체 마스크 포함, 목표 분포 검증.
- [ ] A5: 면적/방향/강도 단위·원본141 ID 유지.
- [ ] A6: ROI/마스크 전체/가시성/transform 검증, MOCK과 real 분리.
- [ ] A7: 정답 없는 위치오차를 만들지 않고 실패사례 패널 보존.
- [ ] A8: tests/contracts·spatial·integration 통과.

공통: tests/spatial, contracts, integration 및 기존 전체 회귀 통과. UNKNOWN과 Mock 출처 유지.
실제 정답·학습·GPU 측정이 없는 결과를 채우지 않습니다. 전체 본 학습과 최종 배포는 별도 승인입니다.
