# ROI 전후 실제 비교

분모는 관측된448 GT 불량 픽셀이다. GT 포함률 개선이며 실제 제품 표면 정확도가 아니다.

|분할/품목|GT px|기존 ROI 밖|새 후보 밖|학습에서 제외된 GT|
|---|---:|---:|---:|---:|
|train/bottle_cap|2672|708|527|0|
|train/pcb|10169|3188|321|0|
|train/toothbrush|104866|88940|7902|0|
|internal_validation/bottle_cap|1007|0|0|0|
|internal_validation/pcb|922|101|0|0|
|internal_validation/toothbrush|9906|9853|2|0|

Train 전체:92,836→8,750px(78.87%→7.43%). 내부Validation:9,954→2px(84.11%→0.017%).
시점별·크기별 원시 값은 roi_metrics.csv와 audit_private.json에 있다. size는448 이미지 기준 면적 비율로 small<0.1%, medium<1%, large≥1%이며 물리적 mm 크기가 아니다.
24개 제품별5시점 패널에 RGB/GT/이전ROI/새후보/이전 제외GT/새 제외GT를 저장했다. 빨강은 후보 밖 GT이며 UNKNOWN은 상단에 표시한다.
새 후보 밖 Train GT8,750px은 남아 있다. 이를 GT와 합쳐서 없애지 않았다. 해당 위치도 라벨이 유효하면 전체 픽셀 학습에서 보존한다.

근거: artifacts/spatial/rgb_roi_v1/roi_audit/ (120개 파생 영역 NPZ, 24개 제품 패널).
