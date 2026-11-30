# 개발자 B: Multi-view Generative Architecture

세부 시작 문서: docs/developer_b/START_HERE.md. 독립 작업 프롬프트: docs/developer_b/CODEX_TASK_PROMPT.md.

- B1: 단일 시점 기준선 재검증 — 기존 non-sat·RF31 재사용, 실제데이터10step와 Mock 시험 구분.
- B2: Shared G와 View Embedding — 분리G/공유G, view embedding 유무.
- B3: 공통 latent 제품 생성 — 공유z/시점별z 동일 조건 비교.
- B4: Heatmap/SPADE — concat/별도encoder/부분·전체SPADE.
- B5: Cross-view fusion — mean/max/concat/gated/저해상도 attention.
- B6: 멀티뷰 Discriminator — Local-only/pooled/멀티뷰 D.
- B7: 일관성·가시성 손실 — non-sat/LSGAN/WGAN-GP 대안, matching/texture/visibility.
- B8: CPU/GPU 메모리 최적화 — 시점별독립/공동graph/재계산/gradient checkpoint.
- B9: 생성 품질·안정성 검증 — 고정공간조건에서 B-E0..E8, seed·budget 동일.