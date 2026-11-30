# MV-SCN 진단 손실 구현

새 `debug_losses.segmentation_loss`는 BCE, Weighted BCE, Dice, Focal, Tversky,
Weighted BCE+Dice, Focal+Tversky를 지원한다. sigmoid 이전 logit과 이진 정답을 받고
유효 픽셀만 선택한다. UNKNOWN 전체는 연결된 0 loss/0 gradient, 관측된 빈 마스크는
음성 억제 loss를 제공한다. BCE/Focal은 안정적인 with-logits 연산을 사용한다.

기존 `spatial_losses`의 옵션이 없으면 원래 BCE+Dice 경로를 유지한다.
새 경로는 `loss_options.preset`과 `pos_weight`로 선택한다. 중복 영역 손실을 막기 위해
이 경우 `loss_weights.dice=0`을 요구한다. 예제는 `configs/spatial/diagnostic/d0_rootcause.yaml`이다.
기존 mask/region 옵션과 checkpoint의 파라미터 이름은 유지한다.

이번 Fixture Train의 유효 픽셀을 실제 순차 집계하여 음성/양성 비율
118.35806706483046을 얻었다. Validation/Test는 가중치 계산에 사용하지 않았다.
다른 Train 데이터에는 이 숫자를 그대로 적용하지 말고 다시 집계해야 한다.
Focal gamma=2, Tversky alpha=0.3/beta=0.7은 디버그 기본값이다.

손실별 성능 순위를 이번 D0 결과로 주장하지 않는다. 추가 BCE+Dice는 가중치 효과를 분리하는 대조군으로 지원한다. 단위 검사는 요청된 7개 손실과 대조군의
유한 gradient, UNKNOWN 제외, 관측된 빈 정답의 억제 gradient를 검사한다.
기존 PR 계산의 동점 처리도 수정했다. 동점 픽셀의 배열 순서가 AP를 바꾸지 않으며,
새 추론은 확률을 float32로 보관한다. 과거 float16 기반 수치와 정확히 같다고 가정하지 않는다.

추가로 기존 Validation이 checkpoint에서 고른 손실 대신 기본 BCE+Dice를 계산하던 경로를 수정했다.
학습 중/최종 Validation과 A 전용 validate CLI가 같은 loss_weights/loss_options를 전달한다.
기존 호출의 옵션 생략 동작과 픽셀 TP/FP/FN 계산은 유지한다. 과거 val loss의 손실별 비교는 재해석이 필요하다.

검증: 최종 전체 pytest151개 통과(실패0). 새 진단 시험17개 포함. 이번 진단 소스·테스트 Ruff 통과.
전체 저장소 Ruff는 기존 Notebook36건과 별도 작업 중인 test_stage1.py의 import 정렬1건이 남아 실패한다. 해당 파일은 수정하지 않았다.

새 spatial_target_policy는 native_presence 기본값을 보존하며, mask448_pool을 명시적으로 선택할 수 있다. 두 경로의 경계 차이와 UNKNOWN 제외를 단위 검사했다. 새 checkpoint 평가도 데이터/DB/taxonomy/crop/prior 해시 변경을 차단한다.
