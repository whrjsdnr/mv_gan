# B: Multi-view Generative Architecture 모듈 명세

공통 입력/출력의 필드는 COMMON_INTERFACE_SPEC.md와 실제 contracts/types.py가 기준입니다.
계약을 임의로 바꾸지 않고 각 모듈의 구현과 비교 결과를 아래 단계에 연결하세요.

- B1 단일 시점 기준선 재검증: `data/models/losses/training.py`; Patch B×3×64/128 → loss/checkpoint; 완료=G/D update/정상영역보존/재개/hash 검증.
- B2 Shared G와 View Embedding: `generator.py, view_embedding.py → models`; 한 시점 [B,3,H,W]+view_id → residual/alpha; 완료=같은 G 객체 사용, 시점순서·batch1 Shape 검증.
- B3 공통 latent 제품 생성: `shared_latent.py, ExistingGeneratorAdapter`; z[B,Z]를5시점 재사용 → 출력 계약; 완료=시드재현·공통불량ID·UNKNOWN/불가시 보존.
- B4 Heatmap/SPADE: `heatmap_encoder.py, spade.py`; H/conf/rare/unseen/ROI [B,5,5,64,64] → 국소조건; 완료=원본→patch 정합과 기존 채널 재배열 [0,2,3,1,4] 검증.
- B5 Cross-view fusion: `feature_fusion.py(미구현)`; 5개 bottleneck feature → 공동 feature; 완료=의도한 공동 graph gradient와 peakRAM/VRAM 비교.
- B6 멀티뷰 Discriminator: `discriminator.py → 기존 Local D`; 시점 feature+visibility_valid → 제품 score; 완료=UNKNOWN mask 처리, 생성/실제crop shortcut 점검.
- B7 일관성·가시성 손실: `losses.py → 기존 독립 손실`; real/fake/공간신뢰도/visibility → 스칼라 loss; 완료=각 손실 비영 gradient, 독립순차와 공동손실 gradient 비교.
- B8 CPU/GPU 메모리 최적화: `trainer.py, 기존 training.py`; 제품 batch1,64/128,base8/16 → 로그/checkpoint; 완료=RSS3GiB·가용1.5GiB·시간/step 제한, GPU8GB 실측만 인정.
- B9 생성 품질·안정성 검증: `quality.py, 기존 수치QC`; 출력 계약/원본5시점 → QC/비교; 완료=실제change/정상보존/시점일관성·수동검토, 가짜곡선 금지.

CPU는 H/W64 또는128, 제품batch1, base8/16, workers0입니다. 기존 baseline tensor와 모델은
멀티뷰 물리 대응을 보장하지 않습니다. NOT_IMPLEMENTED 부분은 본인이 직접 구현·비교할 핵심 연구입니다.
