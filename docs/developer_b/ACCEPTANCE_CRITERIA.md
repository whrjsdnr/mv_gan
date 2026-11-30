# B: Multi-view Generative Architecture 완료 기준

- [ ] B1: G/D update/정상영역보존/재개/hash 검증.
- [ ] B2: 같은 G 객체 사용, 시점순서·batch1 Shape 검증.
- [ ] B3: 시드재현·공통불량ID·UNKNOWN/불가시 보존.
- [ ] B4: 원본→patch 정합과 기존 채널 재배열 [0,2,3,1,4] 검증.
- [ ] B5: 의도한 공동 graph gradient와 peakRAM/VRAM 비교.
- [ ] B6: UNKNOWN mask 처리, 생성/실제crop shortcut 점검.
- [ ] B7: 각 손실 비영 gradient, 독립순차와 공동손실 gradient 비교.
- [ ] B8: RSS3GiB·가용1.5GiB·시간/step 제한, GPU8GB 실측만 인정.
- [ ] B9: 실제change/정상보존/시점일관성·수동검토, 가짜곡선 금지.

공통: tests/generative, contracts, integration 및 기존 전체 회귀 통과. UNKNOWN과 Mock 출처 유지.
실제 정답·학습·GPU 측정이 없는 결과를 채우지 않습니다. 전체 본 학습과 최종 배포는 별도 승인입니다.
