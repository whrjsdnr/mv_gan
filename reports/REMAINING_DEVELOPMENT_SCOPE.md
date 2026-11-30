# 실제 남겨둔 연구 범위

A: 가시성 추정(관측 집계와 구분), 통계/ORB/SIFT/부위/근사 표면 대응, 조건부 허용 영역,
공통 조건의 실제 5시점 마스크 투영과 공간 검수. Affine/Homography는 평면성과 공통 표면이
검증된 사례에만 비교합니다. 정답이 없으면 대응 오차는 N/A이고 검토/통계 근거만 기록합니다.
B: Shared G 기준선의 학습 비교, cross-view pooling/concat/gated/attention, 멀티뷰 D,
멀티뷰 일관성/가시성 손실, 공동 Gradient/재계산/메모리 최적화, 질감·안정성 개선.
공동: 실제 A→B 연결, 제품 합성/검수/export, downstream 검출 실험과 제품 F1/FNR/FPR.

이번 준비에서 모두 완성하지 않습니다. placeholder는 NOT_IMPLEMENTED이며 자동 Mock 대체가 없습니다.
공통30K 부재는 최종 학습 차단이지만 DEV_ONLY Fixture와 명시적 Mock 기반 독립 개발을 막지는 않습니다.
