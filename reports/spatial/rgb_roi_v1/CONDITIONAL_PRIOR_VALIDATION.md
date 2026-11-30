# Stage2 전용 Train prior 검증

기존15개 prior와 새 결과를 분리해 보존했다. 새 prior는 Train18제품만 읽어 다시 만들었다.
기존 잘못된 Unseen23cell은 GT 양성이 ROI 필터에서 누락됐는데 다른 이미지의 ROI 관측이
known≥5를 채운 경우다. 새 positive는 GT를 ROI로 자르지 않아 이23cell의 관측 근거가 보존된다.
새 Unseen 허용 지도에서 남은 잘못된23cell은0이다.

기존 관측 배열을 그대로 고쳐 덮어쓰지 않았다. 새 위치는
artifacts/spatial/rgb_roi_v1/conditional_prior/{category}/{view}/prior.npz 이다.
기본 해상도64, 좌표계는원본전체 정규화64이다.448 crop이나 물리적 표면 좌표와 혼용하지 않는다.

중요한 정의 변경: 현재 자료는 **신뢰 가능한 이미지 평면 라벨의 통계**다. known은 GT가 있는
NG 또는 신뢰된 OK 이미지의 전체 관측이며, NG 마스크 누락은 unknown이다.
실제 제품 표면 노출 횟수가 검증된 통계라고 주장하지 않는다. Product ROI support는 별도 저장한다.
이 때문에 기존 공통 GAN 입력에 자동 연결하지 않고 버전/known_definition을 명시했다.

|상태|판정|
|---|---|
|관측 빈번|known≥5, positive>0, 비율≥0.2|
|관측 희소|known≥5, positive>0, 비율<0.2|
|충분히 관측했으나 불량 없음|known≥5, positive=0; 이미지 평면 통계일 뿐 생성 허가 아님|
|관측 정보 부족|known<5; UNKNOWN과 적은 횟수는 별도 count/confidence로 확인|
|생성 불허|승인된 표면 ROI 없음; 현재 전 영역 정책 차단, 물리적으로 전부 불가능하다는 뜻은 아님|

Generation ROI 승인 자료가 없어 unseen_region_map과 generation_allowed_mask는 현재 전부0이다.
observed_no_defect_map은 따로 저장해 충분히 관측된 무불량과 생성 가능한 Unseen을 혼동하지 않는다.
미관측 영역을 생성 가능한 영역으로 승격하지 않았다. stage2_channels의 기본 호출은 검수된
생성 영역이 없으면 명시적 오류를 반환한다. require_generation=False는 분석 전용이다.

Stage1은 이 prior/encoder/형태/유형/latent를 사용하지 않는다. Stage2에서 실제 표면 검수와
공간 정렬 검증을 한 뒤 사용할 후보이며, 공동 계약 의미 변경이나 팀원 GAN 수정은 수행하지 않았다.
