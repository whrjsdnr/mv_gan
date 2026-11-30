# ROI 결함의 원인과 수정

기존 legacy 후보는 border Lab 색상 거리→Otsu→작은 closing→가장 큰 연결성분만 남긴다.
밝거나 반투명한 제품 부분, 내부 흰 영역, 분리된 부품을 배경/구멍으로 제외할 수 있다.
특히 toothbrush에서 Train GT104,866px 중88,940px이 후보 밖이었다.
기존 mask segmentation loss/evaluate는 ROI로 강제 clipping하지 않았다. 문제는 prior의
positive/known 누적, sampler 허용 영역, 그리고 조건 export의 (prediction & ROI) 경로였다.
따라서 학습 실패의 원인을 'ROI 때문에 mask loss에서79%가 삭제됐다'고 해석하면 안 된다.

수정은 세 영역을 분리했다.

|영역|정의|GT 사용|상태|
|---|---|---|---|
|Product ROI|RGB border noise 기준 분리, 근접 연결성분, 외곽 silhouette/내부 채움|없음|검토용 후보|
|Valid Learning Region|라벨이 신뢰되는448 이미지 전체, UNKNOWN이면0|라벨 유효성만 사용|제품 ROI와 독립|
|Generation ROI|독립 검수된 실제 생성 가능 표면|GT 합집합 금지|현재 승인 자료 없어 전부 차단|

새 후보는 GT를 인자로 받지 않는다. 낮은 대비 부분을 Otsu의 상대적 밝기 분리로 버리지 않도록
border noise 기반 문턱을 사용하고, 가장 큰 성분 주변의 실제 RGB 성분과 외곽 내부를 보존한다.
문턱/커널은 GT 포함률을 본 뒤 반복 최적화하지 않았다. 원본 crop/padding/nearest 정책은 그대로다.

외곽 내부를 채운다고 재질 표면의 정답이 되는 것은 아니다. 나사 구멍, 투명 부분, 그림자 등이
불확실한 내부로 표시된다. 별도 material evidence/generation candidate를 저장하되 승인 ROI로
간주하지 않는다. bbox 전체를 실제 표면으로 사용하지 않았고, GT를 ROI에 합치지 않았다.
새 Product ROI도 모든 품목/표면에서 해결됐다는 주장은 하지 않는다.

RGB-only 모델은 roi_policy=none으로 ROI 자체를 계산하거나 입력하지 않는다. 알려진 양성의
유효 학습 영역 제외는0px이고, NG 마스크 누락은 UNKNOWN이다. Stage1은 ROI hard clamp가 없다.
기존 MVSCN/legacy export 경로는 호환성을 위해 보존했으며 새 prior로 자동 교체하지 않는다.
그 경로의 검토 전 ROI를 승인된 생성 영역으로 사용하는 것은 금지해야 한다.

원본 RGB/GT/crop은 읽기 전용이었다. 실제 픽셀 감사는 DEV_ONLY3품목24제품120시점 범위다.
기존 정합성 검증을 재사용하고, 같은 transform으로 전후 후보만 비교했다. 독립 제품 표면 정답이
없어 Product ROI IoU나 물리 경계 정확도는 계산하지 않았다.
