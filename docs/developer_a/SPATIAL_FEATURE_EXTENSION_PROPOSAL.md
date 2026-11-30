# 448 GAN 연동 및 선택적 공간 특징 확장 제안

공통 contracts/common/CLI와 B의 generative 소스는 변경하지 않았습니다.
기존 계약은448 image/mask/ROI와 원본 전체64 heat를 이미 허용하므로 크기 변경을 적용할 스키마 수정이 없습니다.

## 현재 호환 Adapter

`hcgan.spatial.scn.export.load_gan_conditions`는 기존 B JSON reader가 이미 제공하는 load_view callback에
A의448 bilinear/antialias loader를 연결합니다. `iter_gan_views`는 같은 원본 Crop으로 정렬된 local448 prior를
기존 GAN용 H/rare/unseen/confidence/ROI 순서와 공통 계약 순서 모두로 제공합니다.

```python
# B가 검토한 뒤 연결할 수 있는 예제입니다. B Generator/Discriminator 자체를 수정하지 않습니다.
from hcgan.spatial.scn.export import load_gan_conditions, iter_gan_views
inputs, metadata = load_gan_conditions(
    "artifacts/spatial/scn/gan_export_448/gan_conditions.json",
    "artifacts/spatial/scn/fixture_448_v2",
)
for view in iter_gan_views(inputs):
    print(view["image"].shape)                      # [1,3,448,448]
    print(view["heatmap_existing_gan_order"].shape)  # [1,5,448,448]
    print(view["visibility_status"])              # 미확정이면 UNKNOWN 보존
```

기존 기본 B reader는 RGB INTER_AREA여서 A의448 정책과 동일하지 않고, 기존 GAN Adapter의 full-heat 직접 확대도
Crop이 있을 때 위치 정합성을 보장하지 않습니다. 실제 callback 사용 시 RGB max error0을 확인했습니다.
기본 reader와의 차이를 숨기지 않고 수치로 기록했습니다. 실제 B 모델448 forward/학습·품질·GPU 메모리는 미검증입니다.

## 공통 계약을 고치지 않는 sidecar v1

- gan_conditions.json: 기존 MultiViewGANInput/SharedDefectCondition/ViewDefectCondition 필드 그대로.
- spatial_features.npz: feature_vectors[5,1,C], probability_maps[5,448,448], target_masks, roi_masks.
- metadata.json: 모델 버전/checkpoint SHA256/feature SHA256/source task/scope/trained heads/좌표 감독 상태/
  미보정 가시성/기본 reader 차이/검수 상태.

현재 기본값은 미보정 예측 가시성을 UNKNOWN으로 보류합니다. 확률맵이 있어도 이를 주석 정답으로 승격하지 않습니다.
외부 실제 prototype은 요청의 canonical mask이며 시점별 정답으로 복사하지 않습니다. 정상 조건부 배치 능력은 미검증입니다.

향후 공통 계약에 `spatial_features`, `spatial_model_provenance`, `supervision_origin`, `calibration_status`를
정식 필드로 넣으려면 A/B 공동 제안과 사용자 승인이 필요합니다. 이 작업에서는 해당 변경을 적용하지 않았습니다.
새로운 novel ID를 기존111 불량 ID로 자동 매핑하지 않습니다. 현재 CLI Export는 기존111 class만 지원합니다.

## Conditional MV-SCN 확장 계획 (2026-11-30, 구현 `src/hcgan/spatial/scn/conditional.py`)

### 목적의 구분

현재 모델은 실제 NG RGB의 관측 불량 위치를 추정합니다. 최종 GAN 연구 목적은 **정상 제품에
불량 위치·형태를 생성하는 조건**을 만드는 것이며, 이 둘을 혼동하지 않습니다. 공간 특징 사전학습
모델(MV-SCN)의 encoder·특징을 재사용해 조건 생성으로 확장하는 경로입니다.

### 입력 조건 → 공간 조건

`ConditionalSpatialHead`는 다음을 결합해 시점별 448 mask logit과 64 spatial logit을 생성합니다.

1. 정상 제품의 시점별 encoder 특징 [B,5,C,h,w] (사전학습 MV-SCN에서 추출)
2. 시점별 5통계 heatmap prior [B,5,5,64,64] (Train-only, 빈도/신뢰/희소/미관측/관측)
3. 불량 유형 embedding (기존 0~110 + 미지정 111, 141 taxonomy 변경 없음)
4. 형태 수치 조건(10차원) — 외부 사용자 지정, 정답 마스크를 입력으로 쓰지 않음
5. latent z — 다양한 배치 가설을 위한 확률 조건

### 지도 신호가 없다는 전제

- 정상 제품의 "지정 불량이 어디에 생겨야 하는가"에 대한 픽셀 정답은 데이터에 없습니다.
  따라서 이 head의 학습 손실을 새로 만들지 않았고, 출력은 `supervision:
  NONE_NORMAL_PLACEMENT_GT_UNAVAILABLE`로 표시합니다.
- 검증되지 않은 시점 간 물리적 대응을 실제 정답으로 사용하지 않습니다. prior 빈도는
  `TRAIN_FREQUENCY_PRIOR_ONLY`일 뿐 물리 좌표가 아닙니다(`prior_proposal`도 동일 표기).
- 팀원 Generator와의 공통 계약(MultiViewGANInput 등)은 변경하지 않습니다. 확장은 A 측
  sidecar/adapter로만 연결합니다.

### 검증 계획(본 학습 이후)

1. 관측 모델(L1 손실+base16)을 30품목으로 사전학습해 특징을 확보합니다.
2. 정상 제품 특징 + prior + 유형/형태/latent 조건으로 생성한 공간 조건을 GAN 조건으로 Export합니다.
3. 생성 조건의 품질은 실제 NG 분포와의 비교가 아니라, 별도 승인된 평가(육안 검수·다양성·ROI
   적합성)로만 보고하며 물리 일관성을 주장하지 않습니다.
4. Shape/경계는 단위 시험으로 검증했습니다(`test_conditional_head_shapes_and_guards`).
