# 공동 통합 순서

1. A 조건 Export와 fixture/contract/hash/geometry/UNKNOWN 검증.
2. B 입력계약 검사 후 실제 lazy RGB Shape/좌표 확인.
3. 실제 Spatial Provider 연결. 미완료 시 종료3이며 Mock을 자동 반환하지 않음.
4. 실제 MV Generator 연결. 기존 단일 시점 adapter 연결과 구분.
5. 단일 제품 C1~C5 합성 및 공통 ID/latent/가시성/실제change 검증.
6. 전체 mask ROI/부위/가시성 검수와 불가시·미확정 시점 보존.
7. CPU 실제 소규모 학습과 checkpoint/RNG/조건버전 추적.
8. GPU8GB 실제 allocated/reserved/시간 측정. CPU로 GPU 수치 확정 금지.
9. 수동 제품 단위 QC와 클래스/novel 분리.
10. 제품 provenance를 유지한 COCO/YOLO export.
11. 원래 Train에만 합성 증강을 넣어 같은 검출 모델/수량/학습량 비교.
12. 변경하지 않은 실제 Test에서 제품 F1/FNR/FPR. threshold는 원래 validation만 사용.

시점 간 동일 불량 instance 정답/보정정보가 없으면 해당 일관성 평가는 통계/근사임을 표시합니다.
기존 Val/Test 변경 및 정상-only 이상탐지 학습에 합성 불량 자동 편입은 금지합니다.
