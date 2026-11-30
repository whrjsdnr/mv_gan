# 재사용할 구현

- data.py: lazy RGB/mask/heat loading, 제품 split, 141 mapping, patch-size eligibility.
- geometry.py: 원본 XYXY exclusive, mask>0, Connected Components, 후보 ROI, crop/resize.
- spatial.py: 관측 count/UNKNOWN/6정책. morphology.py: 절차적 조건 마스크/기존 마스크 변형.
- models.py: Generator/ConditionEncoder/HeatmapEncoder/SPADE/Local 및 optional Global D.
- losses.py, training.py: gradient 검증된 독립 손실, 제한된 CPU 학습, checkpoint/RNG replay.
- quality.py: 수치 QC, 실제 change, 검토 패널, 141 ID 유지 COCO/YOLO.

spatial/*.py와 generative/*.py의 재사용 진입점은 위 구현을 import하며 복제하지 않습니다.
common.py/spatial.py는 파일 본체를 유지하고 __path__ namespace만 확장하여 하위 모듈을 지원합니다.
기존 CLI/체크포인트를 변경하는 대규모 이동은 없습니다. 새 파일의 설명과 주석은 한글입니다.
