# 데이터 정합성 감사

범위: 기존 DEV_ONLY Fixture 3품목24제품120이미지. 전체 대상30품목의 전수 결과가 아니다.

| 분할 | 제품 | 유효 mask 시점 | UNKNOWN | 관측된 빈 mask | 양성px | ROI 밖 양성px | ROI 밖 비율 |
|---|---:|---:|---:|---:|---:|---:|---:|
|train|18|70|20|15|117707|92836|78.87%|
|internal_validation|6|27|3|15|11835|9954|84.11%|

## 확인한 내용

- 원본 XYXY exclusive crop을 RGB/mask/ROI에 동일 적용한다. Padding은0이며 RGB bilinear+antialias, 이진 mask nearest이다. 마스크는 기존 정의대로 grayscale>0, 클래스는 명시적 taxonomy에서 읽는다. grayscale값을 클래스ID로 사용하지 않는다.
- 실제 원본 마스크에 독립적인 nearest 인덱스를 적용해 모든 출력 픽셀을 비교했다. Train/Validation 모두 불일치0. native crop에서 다시 계산한 coarse spatial target도 불일치0이다. 두 해상도의 support를 혼용하지 않는다.
- 이 Fixture에서 Crop 제거 양성0, nearest 변환에 의한 완전 소실0. 다른 품목·작은 불량에 대해 소실이 없다는 일반화는 하지 않는다.
- RGB 재변환 최대오차0은 변환의 반복 일관성 확인이다. 같은 함수를 다시 호출한 검사이므로 독립적인 카메라/물리 정합 증거가 아니다. 원본·정답·ROI 패널을 함께 제공한다.
- Train/내부Validation 제품 교집합0. prior manifest split=train, scope=DEV_ONLY, 제품18개만 사용. 학습 시 해당 view 자신의 관측을 빼는 LOO가 있다.
- 모델 입력은 RGB/ROI/prior이며, 정답 mask/spatial target/정답 중심·형태 수치는 별도 labels로만 전달한다. 정상영상 기반 반사실적 위치 예측을 학습한 결과가 아니다.

## 중요한 결함과 제한

**ROI 후보 품질 실패:** `geometry.roi_candidate`는 배경 색상 차이/Otsu/가장 큰 연결성분을 이용한 검토용 후보이다. 실제 제품 표면이 아니다. Train 양성의 약79%, 내부Validation 양성의 약84%가 후보 밖이다. 이전 보고서의 “ROI 외부 양성0” 결론을 철회한다.

현재 full-resolution mask loss는 ROI로 정답을 잘라내지 않으므로 D0에서 학습할 수 있었다. 하지만 prior는 `coarse(mask) & roi64`, known은 roi64로 누적한다. 따라서 실제 불량 근거가 누락되고 샘플러의 유효 영역도 잘못될 수 있다. ROI constraint weight는 기존0이며 이 데이터에서 켜면 안 된다. 원본 ROI나 prior를 임의로 팽창/전부1/GT 합집합으로 바꾸지 않았다. 이미지 기반 ROI의 독립 검수와 새 버전 prior 재구축이 필요하다.

기존 canonical crop에서 Fixture18/120 시점이 `manual_annotation_assisted=True`였다. D0 PCB 제품의5시점 모두 해당한다. 모델에 정답 Tensor를 직접 입력하지 않았더라도 annotation-assisted crop은 엄격한 정상 입력 평가에 누출 위험이 있다. 현재 결과는 고정 Crop에서의 관측 RGB 과적합 검사로만 해석한다.

작업 시작 시 로컬 `manifests/common30k_v1`과 준비 DB가 존재했다. 이번 진단에서 생성·변경하거나 공식 승인된 공통 benchmark로 간주하지 않았다. Fixture 밖 전체30품목 분석/전수 ROI 검증은 수행하지 않았다.

근거: `artifacts/spatial/scn/rootcause_alignment_v1/alignment_private.json`, canonical CSV의 annotation-assisted 플래그.

## 추가 공간 정답 일관성 검사

`rootcause_alignment_v2`에서 native crop→64 정답과448 nearest mask→64 max-pool을 직접 비교했다.
Train44시점225cell, 내부Validation10시점32cell이 달랐다. 전체 native positive support는
각각3,779/492cell,448 기반 support는3,670/460cell이다. 원본 작은 support 보존과 nearest
표본화/경계 양자화의 차이이며, 같은 숫자 배열이라고 보고하면 안 된다. 전체 crop 이동은 확인되지 않았으나
동시에 쓰는 두 손실의 경계 지도 신호는 완전히 일치하지 않는다.

기존 checkpoint와의 호환을 위해 `native_presence` 기본값은 유지한다. 새
`loss_options.spatial_target_policy: mask448_pool`은448 정답 mask와 같은 격자로64 정답을 만들고,
완전히 소실되어 mask_valid=False인 시점은 해당 손실에서도 제외한다. 원본 support를 유지하는
기존 방법과 별도로 비교해야 하며 이번 진행 중인 incremental 실행을 소급 변경하지 않았다.

Train-only prior를 독립 재누적한15그룹의 positive/known/unknown count는 모두 저장 배열과 일치했다.
하지만 native 전체64 양성cell2,298개 중1,655개(약72%)가 ROI 때문에 누락된다. count 재현성과
제품 표면 타당성은 별개이다. 근거: `rootcause_prior_v1/prior_check_private.json`.

Train 품목별 ROI 밖 양성픽셀(전체양성 대비):

|품목|전체양성|ROI 밖|비율|
|---|---:|---:|---:|
|bottle_cap|2672|708|26.50%|
|pcb|10169|3188|31.35%|
|toothbrush|104866|88940|84.81%|

## Unseen 판정의 실제 반례

원본 Train GT를 ROI 적용 없이 원본 전체64 좌표에 다시 집계했다. 실제 GT 관측이 있지만
저장 prior positive=0인 위치가15그룹 합계1,555cell이다. 이 중23cell은 known≥5로
현재 Unseen 후보 조건까지 만족한다. **실제 관측된 불량 근거가 ROI 필터에 누락되어
불량 미관측 영역으로 잘못 분류될 수 있음을 실측했다.**

이는64×64 지도 cell 수이며 원본 픽셀/제품/불량 인스턴스 수가 아니다. 정확한 물리 대응이
확보됐다는 의미도 아니다. ROI 검수 후 GT support/known 정의를 재정립하고 새 버전 prior를
재구축하기 전에는 현재 Unseen/희소 영역을 물리적으로 타당한 생성 위치로 사용하면 안 된다.
원본과 기존 prior는 보존했다. 근거: `rootcause_native_prior_v1/native_prior_check_private.json`.
