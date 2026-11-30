# COMMON_MANIFEST_READINESS — 공통30K 매니페스트 준비 보고서

작성일: 2026-11-30. 브랜치: feature/multiview-spatial. 모든 수치는 실제 파일에서 측정했습니다.

## 결론

기존 합의된 공통30K master manifest는 프로젝트 어디에도 없었습니다(`~/MV/outputs` 전수 검색,
`RealIAD-Benchmark30K-v1/master_manifest.csv` 부재). 이에 합의된 정책 그대로 재현 가능한
생성 기능을 구현하고(`src/hcgan/spatial/scn/common30k.py`), 실제 원본에서 30K를 생성해
기존 `prepare --scope common` 계약 검증을 통과했습니다.

## 생성 결과

- 경로: `manifests/common30k_v1/master_manifest.csv` (+ `summary.json`)
- 생성 명령: `uv run python -m hcgan.spatial.scn common30k --source ~/MV/outputs/filename_class_resolution_v1/image_metadata_with_split.csv --output manifests/common30k_v1 --seed 42`
- manifest SHA256: `97567bf57773df87a68980596eec539a03b054d1545532283c37ad64ac6c3c49`
- 원본 CSV SHA256: `54c17f59240ed917a8801afe6512faade98df5e7f3e26139d718b9eba20e1620`
- taxonomy SHA256: `b8d2b4a9dfc804296440afd3d7d3f1691c8ea1b2c3fc3ee0b1e37dd10fe49f8b`

## 정책 준수 확인

| 항목 | 합의 정책 | 생성 결과 |
|---|---|---|
| 품목 | 30 | 30 (품목당 200제품) |
| 제품 | 6,000 | 6,000 |
| 이미지 | 30,000 | 30,000 (제품당 C1~C5 완전) |
| Train | 70% | 4,200제품 / 21,000장 |
| Validation | 15% | 900제품 / 4,500장 |
| Test | 15% | 900제품 / 4,500장 |
| 분할 단위 | 제품 | 제품 단위 digest 순서 분할, 제품 중복 없음 |
| 클래스 정의 | 기존 111불량+30정상 유지 | 141개 전부 사용, 클래스 정의 변경 없음, 141개 전부 선택 집합에 존재 |

- 선택은 `digest("42:{category}:{product_id}")` 순서로 결정론적이며 seed만 같으면 동일 결과를 재생성합니다.
- 소수 결함 유형 커버리지를 위한 교체 규칙이 있으나 이번 선택에서는 발동하지 않았습니다(coverage_swaps: 0).
- 원본(source) split의 Train 풀(21,147제품)에서만 선택했습니다. 원본 Validation/Test 45,315장은
  다른 실험이 사용 중이므로 Benchmark로 재배정하지 않았습니다.
- `label_conflict=True` 제품(전체 원본에서 fire_hood 1개)과 5시점 불완전 제품은 후보에서 제외했습니다.

## prepare 계약 검증

`uv run python -m hcgan.spatial.scn prepare --scope common --manifest manifests/common30k_v1/master_manifest.csv ...`
실행 결과 계약 검사(`train 21000 / validation 4500 / test 4500`, 6,000제품, 30품목)를 통과하고
`artifacts/spatial/scn/common30k_train_448` 준비 DB가 생성됐습니다(manifest_hash
`a9b0c67167e250a8fa0e19fb3cb426f32b34bbf2506cc0ba3fded6a6af8b8a2b`). 남은 단계는
`build-priors`(실제 이미지 디코딩이 필요한 장시간 작업)로, 전체 학습과 함께 사용자가 실행합니다.

## 발견한 데이터 한계(보고 의무 사항)

1. NG 이미지의 마스크 제공률은 약 66%입니다(train 11,145장 중 7,352장). 마스크가 없는 NG
   시점은 기존 계약대로 UNKNOWN이며 mask/visibility 손실 분모에서 제외됩니다. 모델이 학습하는
   지도 신호는 전체 NG 시점의 2/3입니다.
2. 그러나 Train의 2,229개 NG 제품 전부가 최소 1개 이상의 마스크 시점을 가집니다(5시점 모두
   마스크 보유 845제품). 제품 단위로 마스크가 완전히 없는 NG 제품은 없습니다.
3. OK 이미지는 마스크가 없으며 기존 정책대로 빈 정답(음성)으로 지도합니다.
4. 클래스 정의 불일치는 발견되지 않았습니다(생성 CSV의 class_id는 taxonomy 141 정의와 일치).

## Test 사용 금지 정책

- 생성된 Test 4,500장은 `prepare`의 views 테이블에 들어가지 않습니다(source_split_counts로만 기록).
- 학습·히트맵 prior 구축·모델 선정(checkpoint_best 포함)에는 Train/남부 Validation만 사용합니다.
- `summary.json`에 `test_usage_policy: TEST_NEVER_USED_FOR_TRAINING_PRIORS_OR_MODEL_SELECTION`를 명시했습니다.

## 팀 공유물

- `manifests/common30k_v1/master_manifest.csv` (CSV 본문, Git 제외 대상 — `manifests/*.csv` ignore 규칙)
- `manifests/common30k_v1/summary.json` (해시·분할·정책 명세, 공유 가능)
- 재생성 명령(위)과 seed 42만 공유하면 동일 파일을 재현할 수 있습니다.
