# 팀 개발 안내

현재 준비 상태와 실제 검증은 reports/TEAM_DEVELOPMENT_READINESS.md를 보세요.
소스에는 입력·출력과 처리 이유를 한글 주석으로 설명했습니다. Python 타입의 B=제품 batch,
C=채널, H/W=픽셀 높이/너비, K=히트맵 채널, Z=공통 난수 벡터 길이입니다.

A는 spatial, B는 generative를 소유합니다. contracts/common 변경은 함께 합의하고 develop에 반영합니다.
adapters/integration/export는 공동 소유입니다. 기존 단일 시점 파일과 runs/artifacts는 보호합니다.
A는 MockGenerator, B는 MockSpatialProvider를 명시적으로 선택해 독립적으로 시작할 수 있습니다.
Mock 통과와 실제 모델 연결 통과를 구분하며 최종 real+real 통합은 아직 완료하지 않았습니다.

소규모 Fixture는 기존 Train의 3품목24제품120이미지이며 DEV_ONLY입니다. 실제 데이터 root만 팀원별로
설정합니다. 원본 데이터는 수정·복사·Git 포함하지 않습니다. 공통30K가 제공되면 중복/분할을 다시 검사하고
DEV_ONLY 학습 가중치를 최종 비교에 재사용하지 않습니다. 합성 불량은 Train에만 추가하며 기존 Val/Test와
정상-only 이상탐지 학습 데이터는 변경하지 않습니다.

CPU: threads4/inter-op1/OpenCV1/workers0/FP32/batch제품1/64 또는128. 기존 측정은
64px 4threads 약.112s/step, 128px500step 평균.154s/step, RSS약567MiB입니다. 이는 단일 시점 수치이며
5시점 공동 학습 시간/VRAM 보장이 아닙니다. GPU8GB는 별도 측정하고 full training은 승인 후 시작합니다.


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
