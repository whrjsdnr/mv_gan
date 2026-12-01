# Encoder gradient 충돌

개선 run의 metrics.jsonl은 동일 graph에서 mask만/가중치 적용 보조손실만 autograd.grad로 계산하고 전체 및 high/stem/down 블록별 norm/cosine을 기록합니다. 실제 optimizer는 두 손실 합으로 backward합니다. high-resolution skip은 대조 경로에 연결되지 않으므로 high 블록 보조 gradient0은 정상입니다.

Fresh 최초 실제 제품에서 stem cosine 약-0.685, down 약+0.101로 블록별 충돌 방향이 달랐습니다. 이것은 한 제품의 사례이며 전체 학습이 항상 충돌한다는 결론이 아닙니다. gradient_conflict.png는 실제 screening 로그의 step별 전체 cosine입니다. 양의 gradient norm만으로 유효한 표현 학습을 주장하지 않습니다.

기존 P6의 당시 stale queue가 없어 역사적 gradient를 정확히 재현할 수 없습니다. p6_gradient_audit CLI는 현재 모델에서 다른 Train 제품을 계산한 fresh detached negative로 별도 진단하며 역사적 queue 분석과 구분합니다.

신규 A2 이후 로그에는 projection head gradient, queue의 현재 특징 norm, 저장 벡터 age 범위, 재방문 동일 제품의 과거/현재 cosine도 기록합니다. A1은 이 추가 로그 필드 도입 전 실행했으므로 동일 필드가 없으며, 별도 stale bank 교체 진단으로 보완합니다. 과거 feature bank에는 gradient를 전달하지 않습니다. Fresh 후보의 추가 제품에는 실제 gradient가 흐릅니다.

기존 P6 checkpoint의 현재 두 실제 Train 제품 진단에서, 직접 계산한 합산 gradient와 mask_gradient+0.1×contrastive_gradient의 최대 오차는 약3.92×10^-7이었습니다. `legacy_gradient/gradient.json`에 블록별 norm/cosine을 기록했습니다. 이것은 현재 fresh detached negative를 이용한 수학적 gradient 경로 검사이며 과거 Queue 상태 재현은 아닙니다.
