# 단일 이미지 실패 원인 재검증

기존 단일 이미지 설정은 `pcb/NG/HS/S0001`의 **C1만 직접 지도**했지만, View Embedding과 Gated Fusion을 켜고5시점 모두 forward했다. 기존 최종평가도5시점을 모두 집계했다.

- 실제 C1 GT:924px / 평가200,704px.
- 기존 공개0.01905의 분모:5시점 GT5,442px / 평가1,003,520px. 학습하지 않은4시점이 포함됐다.
- 같은 checkpoint를C1만 평가: IoU0.471188, Dice0.640555, AUPRC0.996787.
- C1 Train에서 threshold0.94를 선택하면 IoU0.932844/Recall0.962121. 이는같은Train표본의디버깅값이며독립성능이아니다.

따라서 이 실험을 단순히 '단일 이미지 학습을 전혀 못했다'고 해석하면 잘못이다. 평가 범위와 threshold 문제가 있었다.

GT가 나머지4시점 손실에서 제외돼도 feature graph는 제외되지 않았다. 실제 C1 loss의 RGB gradient L1:

- Fusion 사용: `[0.6438395977020264, 0.0008876658394001424, 0.0005215286510065198, 0.0007921378128230572, 0.0009717773064039648]`
- 같은 저장 가중치를 읽고 Fusion 경로만 끈 진단: `[108.53070831298828, 0, 0, 0, 0]`

다른4시점 gradient가0이 아닌 것은 정보 개입의 직접 증거다. Fusion을 끄면 다른4시점은0이다. 다만 학습된join을 갑자기 제거하면 feature 분포도 달라지므로 C1 gradient 크기의 비율을 Fusion의 해로움/학습효과 크기로 해석하지 않는다. 이것은 구조 경로 진단이며 optimizer step을 수행하지 않았다.

## D0와 데이터 비교

기존D0(rootcause)은 C3/GT1,263px, RGB+ROI+XY, lr0.003, mask Decoder 기준이었다. 기존 Stage1 single image는 C1/GT924px, ROI+XY/View/Fusion, lr0.0002, weight_decay0.01이다. 같은 영상·최적화 설정이 아니었다.

이전 별도 엄격RGB P0는C3/3채널/NoROI·NoXY·NoView·NoFusion으로160step IoU0.815365를 달성했다. 기존 성과를 재학습하지 않았다.
새로운 **같은C1의3채널 최소Encoder-Decoder**를별도경로에서 검증했다. 나머지4시점은읽지않고, mask를입력하지않으며View/Fusion을없앴다. 실제최종step/IoU는이번최소C1추가표를참조한다. lr0.003의구현검사이므로원래lr0.0002와의엄밀한한요인성능비교가아니다.

Crop/resize/448 GT는동일source행과기존transform을사용했다. annotation-assistedCrop의한계는남는다. 정상제품에서불량위치를생성하는능력은검증하지않았다.
