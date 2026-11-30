# 기존 구현 감사

CPU 기준 보존 커밋: 83775de. 소스와 테스트, 실제 runs 및 reports를 대조했습니다.
기존 reports/FINAL_CPU_READINESS.md와 CPU_TRAINING_RESULTS.md는 최초 조사 때 없었습니다.
실제 동등 보고서는 FINAL_TRAINING_READINESS.md와 GAN_TRAINING_VALIDATION.md이며, 새 별칭 문서는
이를 안내할 뿐 과거에 존재했다고 주장하지 않습니다. 구현 상태 표는 implementation_inventory.csv입니다.

실측: 52개 기존 회귀 테스트 통과. 실제 Real-IAD 100step64px와 500step128px, custom10step,
256px3step, checkpoint replay를 확인했습니다. 생성 품질은 미확보이고 1건 색 아티팩트로 거절했습니다.
문서만 보고 멀티뷰 GAN·150개 최종 히트맵·GPU 검증이 완료되었다고 분류하지 않았습니다.

제품 ID 주의: 기존 정상 product_id는 category/OK/NORMAL/S번호이고 실제 폴더는 category/OK/S번호입니다.
계약은 이 명시적인 기존 별칭을 지원하면서 원본 product_id와 split을 유지합니다. 실제 물리 제품 동일성은
아직 독립적으로 증명하지 못했습니다. 최초 계약 시험의 1건 실패는 이 차이를 드러냈으며 테스트를 삭제하지
않고 경로 어댑터를 수정했습니다.

보정 자료 조사: MV/mv_analysis, configs, docs, schemas에서 calibration/intrinsic/extrinsic/CAD/depth/
instance_id를 검색했습니다. 발견된 calibration은 모델 점수/threshold 보정이며 카메라 보정이 아닙니다.
카메라 내·외부 파라미터, CAD, 깊이, 동일 불량의 cross-view instance ID는 이 범위에서 확보하지 못했습니다.
Connected Component ID와 제품 ID를 시점 간 동일 불량 ID로 재해석하지 않습니다. GUI 근사 표면도 정답이 아닙니다.
