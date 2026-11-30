# 공통 인터페이스 v1

실행 가능한 정의: src/hcgan/contracts/types.py / validation.py. 설정: configs/common/contracts.yaml.

| 계약 | 의미 |
|---|---|
| MultiViewProduct | product/category/split/고정 C1~C5 상대 경로·shape·제품 라벨·시점 라벨·주석상태·manifest SHA |
| SharedDefectCondition | 공통 불량 ID, 기존 0..110 또는 별도 novel ID, 정책/부위/정규 위치/마스크/면적/라디안 방향/강도/seed/geometry/version |
| ViewDefectCondition | visibility/confidence, bool target/ROI, K×64² 수치 heatmap, 목표 bbox, 원본 patch bbox, 투영값/방법/신뢰도/3×3 변환 |
| MultiViewGANInput | 논리 [B,5,3,H,W], mask/ROI [B,5,1,H,W], heat [B,5,K,64,64], z[B,Z], ids/visibility/valid 및 lazy loader |
| MultiViewGANOutput | synthetic/source 제품 ID, 5개 image/residual/alpha/실제 change/target/bbox, 공통·시점 조건, checkpoint SHA/버전/seed/QC |

C1~C5 순서는 고정입니다. class111..140은 정상 품목이며 불량 ID로 쓰지 않습니다.
K=5 순서는 H, confidence, rare, unseen, ROI입니다. 기존 단일 시점은 H, rare, unseen, confidence, ROI이므로
ExistingGeneratorAdapter가 [0,2,3,1,4]로 명시적으로 재배열합니다. Z=8은 공통 설정에서 읽습니다.
채널 순서/가시성 정의 변경은 계약 버전 변경과 공동 승인이 필요합니다.

VISIBLE=1, PARTIALLY_VISIBLE=.5, NOT_VISIBLE=0(valid=True), UNKNOWN=0(valid=False).
UNKNOWN은 정상 정답이 아닙니다. 보수적 adapter는 생성을 보류하고 원본을 보존하며 상태는 UNKNOWN으로 유지합니다.
FULL_IMAGE_NORMALIZED 64² 히트맵과 PATCH 좌표 마스크를 혼용하지 않습니다. patch_bbox는 원본
XYXY exclusive이고 original_to_patch 3×3 행렬과 원본 shape를 함께 전달합니다.
현재 Generic Generator 입력은 정사각 Patch64/128 기준입니다. Adapter는 실제 공간 정합성을 증명하지 않습니다.

RGB가 동시에 다섯 장 메모리에 있을 필요는 없습니다. images=None과 load_view(j)로 전달하고
iter_views()가 한 장씩 Shape/finite/range를 검사합니다. dense 입력도 지원하되 시점 순서/shape가 같아야 합니다.
작은 마스크 소실·ROI 위반·가시성 모순·오염된 split·틀린 class/category는 예외로 처리합니다.

Export: integration.pipeline.export_conditions → adapters.condition_json.load_conditions.
JSON은 숫자 배열/좌표/원본 상대경로/버전/출처를 저장하고 원본 이미지는 포함하지 않습니다.
B는 구조 검사와 실제 lazy RGB 로딩 검사를 구분해야 합니다. 변환/geometry의 물리적 정당성은 A 검수 대상입니다.


## 실제 데이터 우선 정책

전체 데이터셋은 **30품목**입니다. Fixture는 그중 3품목에서 **24제품(품목당8), 120이미지**만
선정한 DEV_ONLY 개발 부분집합입니다. 공통30K를 대체하지 않으며 클래스/품목 수를 줄인 것이 아닙니다.
일반 CLI는 가상 정상 RGB나 임의 불량 패치를 만들지 않습니다. 실제 정상5시점 + 실제 NG 관측 마스크 +
실제 Fixture GT 히트맵을 사용합니다. existing은 이 비대응 관측 묶음 기준 Adapter이며 물리 투영의 정답이 아닙니다.
shared ID의 DEV_OBSERVATION_SET는 시험 조건 묶음 ID이고 동일 물리 불량 instance가 확인되었다는 뜻이 아닙니다.
마스크 누락은 UNKNOWN, 공통 방향0/강도.5는 개발 설정값이며 측정 정답이 아닙니다.
실제 마스크 전체가 정상 ROI에 들어가는 조합만 허용하고 조건을 만족하지 않으면 다른 품목을 명시하도록 실패합니다.
예를 들어 현재 전체5시점 검사에서 toothbrush는 호환 조합이 없어 자동으로 ROI/마스크를 수정하지 않습니다.
기본 관측 연결 예시는 bottle_cap입니다. 일반 계약/모델 시험은 합성 데이터셋을 export하지 않습니다.

Mock Overlay는 원본에 실제 주석의 위치·BBox를 표시하는 시각화이며 GAN 합성 결과가 아닙니다.
가상 Tensor는 단위 테스트의 Shape/gradient 경계 확인만을 위해 메모리에서 사용합니다. 가상 데이터 학습 경로는
비활성화했습니다. 초기 준비 중 실행한 Mock 기능 시험 이력은 보존하되 실제 학습 근거/공유 파생 자산에서 제외합니다.
팀원용 공유 ZIP에는 원본 데이터셋/가중치/가상 정상 이미지/합성 RGB 예시는 넣지 않습니다.
