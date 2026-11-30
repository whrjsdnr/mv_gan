# 공유본 검증

공유 ZIP의 소스와 Fixture 파생 자산을 별도 새 폴더에 꺼내 실행했다. 원 작업공간 소스가 우연히 import되지 않도록 PYTHONPATH와 실제 모듈 경로를 확인했다.

- Train18제품 / 내부 Validation6제품, C1~C5 순서와 [1,3,448,448] RGB 로딩을 확인했다.
- SQLite, prior manifest, taxonomy 파일은 원본 파생 자산과 byte SHA256이 일치한다.
- 기존 D0 가중치를 원 작업공간에서 읽어 strict load하고, 데이터 해시를 검증했다.
- 실제 C3에서 TP1263/FP298/FN0, IoU0.809096732863549, Recall1.0이 재현됐다.
- 가중치는 검증에만 사용했고 ZIP에 포함하지 않았다. 원본 사진과 원본 GT 마스크 파일도 없다.
- ZIP에는24제품 연결표/Crop 좌표 DB와15개64 count 배열이 들어 있다. ROI 결함이 있는 DEV_ONLY 진단 자산이며 최종 학습용이 아니다.
- state.json은 공유본에서만 data_root를 ${REAL_IAD_DATA_ROOT}로 바꿨다. 팀원이 실제 경로를 설정해야 한다. 원 실험의 state/DB/prior는 변경하지 않았다.

검증한 실행 payload는 v1 기준이다. 최종 v2는 소스·DB·배열을 그대로 유지하고 최종 문서/검증 기록만 반영한다. 모든 파일의 크기와 SHA256은 bundle_manifest.json에 기록한다. 기존 v1도 보존한다.
