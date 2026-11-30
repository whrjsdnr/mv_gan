# MV-SCN 기존 구현·448 정책 감사

개발 브랜치: feature/multiview-spatial. 공통 계약/common/team_cli/generative는 변경하지 않습니다.
기존 single-view data/geometry/spatial/morphology의 GT 마스크 정책, ROI 후보, 공간 샘플러와 형태 변형을 재사용합니다.
새 A 전용 CLI는 `uv run python -m hcgan.spatial.scn`이며 공통 hcgan CLI를 바꾸지 않습니다.

기존 자료:
- 5시점 Fixture: 3품목24제품120이미지. 전체30품목을 대체하지 않는 DEV_ONLY입니다.
- 공통30K master suite: 여전히 미확보. 기존 원본 Train을 최종 공통 Train이라고 부르지 않습니다.
- 클래스: 원본111 불량 +30 정상, 기존141 ID 유지. 정상 class ID를 입력해 가시성 정답을 누설하지 않습니다.
- 기존 ROI는 후보이며 물리 표면 검수가 아닙니다. 대응/투영은 미구현이고 보정/CAD/깊이/동일 defect instance GT는 확보하지 못했습니다.
- 기존 CPU GAN checkpoint/8GB 이관 코드는 별도 기준선입니다. MV-SCN 검증으로 대체하지 않습니다.

448 전처리 근거:
- 기존 MV의 `mv_analysis/data/adapters.py`: RGB Tensor bilinear, align_corners=False, antialias=True(비-letterbox), mask nearest.
- `mv_analysis/crop_manifest.py`: 원본 XYXY exclusive Crop을 먼저 적용합니다. 추가 CenterCrop을 금지합니다.
- 기본 좌표 스냅샷: `~/MV/outputs/team_data_release_v2/MV_TEAM_DATA_RELEASE_v2/manifests/canonical.csv`.
  승인/검토된 Crop을 보존합니다. 일부 Crop은 annotation-assisted 개발 결과이므로 독립적 제품 평가 정답이 아닙니다.
- 모든 RGB/ROI/mask는 원본 Crop에서 직접448로 변환합니다. padding은 없음(0,0,0,0).
- nearest에서 사라진 양성은 별도로 기록하고 mask loss에서 제외합니다. 임의 팽창/가상 복구를 하지 않습니다.
- prior는 공통 계약처럼 원본 전체 좌표64를 유지하며, 모델 입력용으로만 동일 원본→Crop→local64 변환을 적용합니다.

누수/지도 범위:
- 제품 단위로 기존 source Train 안에서18 Train/6 내부검증을 분리했습니다.
- 기존 Fixture15 prior는24개 전체를 썼으므로 재사용하지 않고18 Train 제품만으로 다시 구축했습니다.
- Train 입력 prior는 자기 원본 마스크 관측 기여를 빼는 leave-one-out입니다. 검증 prior에는 검증 마스크가 없습니다.
- 모델에 per-view 정답 mask/좌표/shape 통계 또는 정상 class ID를 입력하지 않습니다.
- 현재 지도 과제는 실제 RGB의 관측 불량 분할 및 주석된 시점 불량 존재입니다. 정상→지정 불량 배치나 같은 instance의 시점별 가시성 성능이 아닙니다.
- coordinate branch는 구현했지만 동일 불량 대응 GT가 없어 production coordinate loss는0으로 차단합니다.
