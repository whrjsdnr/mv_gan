# 통합 전 확인

- 같은 contract version/K/Z/채널 순서/시점 순서인가?
- category/class/제품 ID와 source Train split이 보존되는가?
- UNKNOWN이 supervised negative로 들어가지 않는가?
- 전체 마스크가 실제 후보 ROI/허용 영역 안에 있는가?
- 단위·원본/patch/64² 변환·geometry status가 명확한가?
- Mock과 실제 데이터/모델 출처가 독립적으로 기록되는가?
- 불가시/UNKNOWN 시점이 보존되고 실제 change와 target이 구분되는가?
- 공동 특징 손실의 Gradient/재계산/메모리 정책을 검증했는가?
- pytest 전체, 담당자 테스트, ruff, 제한된 CPU 기능 시험이 통과하는가?
- GPU 수치를 CPU에서 추정 확정하지 않았는가?
- 신규 실행 폴더를 사용하고 기존 데이터/학습 결과/원격 설정을 보존했는가?
