# 독립 연구 비교 계획

A는 동일한 GAN 입력 또는 Mock Overlay를 고정하고 공간 조건 생성 방법만 비교합니다.
A-E0 Random, E1 Frequency, E2 Rare, E3 Unseen, E4 Hybrid, E5 통계, E6 특징점,
E7 부위, E8 근사표면. 지표: 전체 마스크 ROI 위반률/유효율, rare/unseen 비율,
공간coverage, 가시성 정확도, 대응 오차, 조건 다양성, 처리시간. 정확도/오차는 독립 GT가 있을 때만 계산하고
없으면 N/A와 검토 근거를 남깁니다. 랜덤추정 위치를 정답으로 사용하지 않습니다.

B는 동일 Fixture·조건JSON·seed·합성수·최적화예산을 고정합니다. B-E0 단일시점, E1 shared G,
E2 shared z+view, E3 heat encoder, E4 SPADE, E5 fusion, E6 consistency, E7 MV D, E8 전체.
기준선에 이미 있는 residual/embedding을 중복 추가하지 말고 단계별 정확한 차이를 표로 기록합니다.
지표: 정상 MAE/SSIM, 실제change와 target 일치, texture similarity, latent diversity,
시점 조건 일관성, finite loss/gradient, 파라미터, CPU시간/RAM, GPU peak allocated/reserved.

재현 키: fixture SHA/contract version/config hash/git commit/seed/source train product IDs.
하나의 적대적 손실 family를 고정하고 non-sat/LSGAN/WGAN-GP는 별도 대안 실험으로 비교합니다.
성능 좋은 단일 이미지가 제품 단위 FNR/FPR 개선을 뜻하지 않습니다. 실험 설계만 준비했으며 본 실험은 미실행입니다.
