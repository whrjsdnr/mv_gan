# 개발자 B: Multi-view Generative Architecture 단계별 계획

추정 일정은 보고서의 범위이며 실제 작업시간 측정값이 아닙니다. 매 단계는 다음 공통 보고서 형식을 사용합니다.
입력 SHA/제품·시점 수/분할/알고리즘 가정/비교 설정/실행명령/seed/측정 지표/실패사례/미확정 사항/다음 결정.

## B1 — 단일 시점 기준선 재검증

- 목적: 단일 시점 기준선 재검증
- 필요한 이론: conditional GAN/비대응 적대학습
- 재사용 코드: data/models/losses/training.py
- 입력 → 출력/내부 연산: Patch B×3×64/128 → loss/checkpoint
- 구현·비교: 기존 non-sat·RF31 재사용, 실제데이터10step와 Mock 시험 구분
- 테스트와 완료 기준: G/D update/정상영역보존/재개/hash 검증
- 보고서: reports/generative/B1_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## B2 — Shared G와 View Embedding

- 목적: Shared G와 View Embedding
- 필요한 이론: 공유 가중치/conditional embedding
- 재사용 코드: generator.py, view_embedding.py → models
- 입력 → 출력/내부 연산: 한 시점 [B,3,H,W]+view_id → residual/alpha
- 구현·비교: 분리G/공유G, view embedding 유무
- 테스트와 완료 기준: 같은 G 객체 사용, 시점순서·batch1 Shape 검증
- 보고서: reports/generative/B2_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## B3 — 공통 latent 제품 생성

- 목적: 공통 latent 제품 생성
- 필요한 이론: 잠재변수/조건 독립성
- 재사용 코드: shared_latent.py, ExistingGeneratorAdapter
- 입력 → 출력/내부 연산: z[B,Z]를5시점 재사용 → 출력 계약
- 구현·비교: 공유z/시점별z 동일 조건 비교
- 테스트와 완료 기준: 시드재현·공통불량ID·UNKNOWN/불가시 보존
- 보고서: reports/generative/B3_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## B4 — Heatmap/SPADE

- 목적: Heatmap/SPADE
- 필요한 이론: 공간조건 정규화/소불량 보존
- 재사용 코드: heatmap_encoder.py, spade.py
- 입력 → 출력/내부 연산: H/conf/rare/unseen/ROI [B,5,5,64,64] → 국소조건
- 구현·비교: concat/별도encoder/부분·전체SPADE
- 테스트와 완료 기준: 원본→patch 정합과 기존 채널 재배열 [0,2,3,1,4] 검증
- 보고서: reports/generative/B4_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## B5 — Cross-view fusion

- 목적: Cross-view fusion
- 필요한 이론: pooling/concat/gating/cross-attention
- 재사용 코드: feature_fusion.py(미구현)
- 입력 → 출력/내부 연산: 5개 bottleneck feature → 공동 feature
- 구현·비교: mean/max/concat/gated/저해상도 attention
- 테스트와 완료 기준: 의도한 공동 graph gradient와 peakRAM/VRAM 비교
- 보고서: reports/generative/B5_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## B6 — 멀티뷰 Discriminator

- 목적: 멀티뷰 Discriminator
- 필요한 이론: PatchGAN/제품 공동 판별/결측시점
- 재사용 코드: discriminator.py → 기존 Local D
- 입력 → 출력/내부 연산: 시점 feature+visibility_valid → 제품 score
- 구현·비교: Local-only/pooled/멀티뷰 D
- 테스트와 완료 기준: UNKNOWN mask 처리, 생성/실제crop shortcut 점검
- 보고서: reports/generative/B6_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## B7 — 일관성·가시성 손실

- 목적: 일관성·가시성 손실
- 필요한 이론: 공동 gradient/대응 신뢰도/texture statistics
- 재사용 코드: losses.py → 기존 독립 손실
- 입력 → 출력/내부 연산: real/fake/공간신뢰도/visibility → 스칼라 loss
- 구현·비교: non-sat/LSGAN/WGAN-GP 대안, matching/texture/visibility
- 테스트와 완료 기준: 각 손실 비영 gradient, 독립순차와 공동손실 gradient 비교
- 보고서: reports/generative/B7_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## B8 — CPU/GPU 메모리 최적화

- 목적: CPU/GPU 메모리 최적화
- 필요한 이론: AMP/accumulation/checkpointing/재계산
- 재사용 코드: trainer.py, 기존 training.py
- 입력 → 출력/내부 연산: 제품 batch1,64/128,base8/16 → 로그/checkpoint
- 구현·비교: 시점별독립/공동graph/재계산/gradient checkpoint
- 테스트와 완료 기준: RSS3GiB·가용1.5GiB·시간/step 제한, GPU8GB 실측만 인정
- 보고서: reports/generative/B8_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

## B9 — 생성 품질·안정성 검증

- 목적: 생성 품질·안정성 검증
- 필요한 이론: 과적합/모드붕괴/latent diversity
- 재사용 코드: quality.py, 기존 수치QC
- 입력 → 출력/내부 연산: 출력 계약/원본5시점 → QC/비교
- 구현·비교: 고정공간조건에서 B-E0..E8, seed·budget 동일
- 테스트와 완료 기준: 실제change/정상보존/시점일관성·수동검토, 가짜곡선 금지
- 보고서: reports/generative/B9_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.

