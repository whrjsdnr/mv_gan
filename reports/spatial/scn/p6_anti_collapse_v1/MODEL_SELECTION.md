# 모델 선택

상태: PARTIALLY_VERIFIED. 정식 Encoder 선택은 보류합니다.

모든 후보의 loss는 실제 유효 negative 수에 따른 baseline과 함께 보아야 합니다. 같은 카테고리 gap/retrieval/전체 분산과 공간 분산, Mask AP를 함께 확인하며 단순 Mask AP 최고 모델은 선정하지 않습니다.
- screen_a1_audit: step300, gap=9.01939e-08, 같은 품목 gap=4.53128e-10, normalized STD=0.00318186, retrieval=0.0167.
- screen_a2_audit: step300, gap=1.03894e-06, 같은 품목 gap=3.54876e-09, normalized STD=0.000124827, retrieval=0.1967.
- screen_fresh_audit: step263, gap=0.695649, 같은 품목 gap=0.000267506, normalized STD=0.0945052, retrieval=0.2833.
- screen_variance_audit: step300, gap=1.00209e-06, 같은 품목 gap=4.88937e-09, normalized STD=0.000129355, retrieval=0.1600.

후반부 실제 실행 여부는 아래 late 검증 표를 참고하세요. 복수Seed·제품Bootstrap 및 downstream transfer 검증이 없어 최종 Encoder 선정과 GAN 활용성 인증은 보류합니다. 원래 P6의 AP 개선을 표현 붕괴의 해결로 간주하지 않습니다. 장기 검증은 다음 명령으로 새로운 run에서 시작하며 resume을 사용하지 마세요.

```bash
uv run --offline python -m hcgan.spatial.scn.anti_collapse train --config configs/spatial/p6_anti_collapse_v1/a2.yaml --output runs/spatial/p6_a2_1000_next --steps 1000 --seconds 3600
uv run --offline python -m hcgan.spatial.scn.anti_collapse train --config configs/spatial/p6_anti_collapse_v1/a2.yaml --output runs/spatial/p6_a2_2000_next --steps 2000 --seconds 7200
```

위 a2는 실행 문법 예이며 최종 우승 모델 지정이 아닙니다. screening 결과로 설정 파일을 선택하세요. Stage2/3 및 학습 제품 수 확대는 보류합니다.

## 실제 후반 검증

최종step 233, 종료 SIGNAL.
- step100: AP=0.0022379, STD=0.0963902, gap=0.778157, same-category gap=0.0030658, top1=0.3333, same-category top1=0.5300.
- step200: AP=0.00305725, STD=0.0603811, gap=0.303713, same-category gap=6.40359e-05, top1=0.3467, same-category top1=0.5200.

## 사용자 요청에 따른 마무리

Fresh 연속 실행은 사용자의 마무리 요청으로233step에서 SIGNAL 종료했습니다. 최종 checkpoint 저장 및 strict load를 확인했습니다. 마지막 독립 Validation은200step입니다. 300step 게이트·1000·2000step은 이 연속 실행에서 완료하지 않았습니다. 초기 Fresh screening은263step TIME_LIMIT입니다. 붕괴 완화는 잠정 증거이며 후반 안정성·동일 품목 고유 제품 식별·Stage2/3 적합성은 미검증입니다.
