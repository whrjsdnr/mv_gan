# MV-HCGAN 목표 구조와 현재 경계

```mermaid
flowchart LR
  Data[공유 Real-IAD / 고정 매니페스트] --> A[A: 5시점 그룹·관측·공간 대응]
  A --> Contract[공통 제품/불량/시점 조건 계약]
  Mock[명시적 Mock Spatial Provider] --> Contract
  Contract --> B[B: Shared G·공통 z·view embedding]
  B --> Research[미구현: Cross-view fusion·MV D·일관성 손실]
  B --> Output[5시점 제품 출력 계약]
  Contract --> Overlay[A용 Mock Overlay]
  Output --> Joint[공동 수동 검수·제품 export·검출 실험]
```

현재 기존 GeneratorAdapter는 같은 단일 시점 G와 z를 시점별로 호출하는 연결 기준선입니다.
Shared latent 사용만으로 시점 간 물리 일관성이 생기지는 않습니다. Real Spatial/Real MV G는 미구현입니다.
동일 불량 instance 대응 정답, 카메라 보정, CAD, 깊이는 확보하지 못했습니다.
5시점 공통 특징 손실을 시점별 독립 backward로 대체하면 Gradient가 달라집니다. B는 전체 graph 유지,
특징 재계산, checkpointing 또는 명시적 detached memory의 서로 다른 목적함수를 구분해야 합니다.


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
