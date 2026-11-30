# RGB 공간 특징 보조 학습: 독립 실험 설계

Stage1은 RGB 특징이며 Heatmap/Canonical/Morphology/DefectType/SharedLatent를 다시 넣지 않는다. 입력ROI/XY가없는3채널기준선을유지한다. 보조목적을한꺼번에합쳐성과를주장하지않는다.

|독립실험|정답/학습신호|주요누출·shortcut위험|계산량·검증|
|---|---|---|---|
|구조/제품외곽|독립검수한제품silhouette, RGB전용ROI예측head|현재색상후보를실제표면GT라고주장불가;GT불량mask합집합금지|얕은1채널head, 검수제품으로만지도하고다른제품에서평가|
|경계특징|RGB Sobel/Canny의약한자기지도와소량수동경계|모든text/노이즈edge를제품경계로오인, 입력edge복사|추가1채널head;ROI물리정확도로해석하지않고edge/seg각각평가|
|표면질감|실제RGB의masked patch복원|skip연결이bottleneck을우회, 위치/배경만암기|복원은가린영역에만, mask정보를불량GT로쓰지않음;RGB제거/교체와결함위치성능함께측정|
|Multi-scale 특징|같은실제RGB의해상도별teacher/EMA특징,stop-gradient|teacher/student동시상수붕괴,GTmaskteacher입력누출|teacher추론/재계산비용추가;variance제약과희소mask해상도보존검사|
|시점표현|같은제품ID의C1~C5, 다른제품negative/특정viewhead|제품ID와같은물리불량대응을혼동, 품목만분류|저해상도vector대비head;객체ID중복negative제외/독립제품검증|

현재제품표면/부위/같은불량인스턴스의멀티뷰정답은확보되지않았다. 물리적pixel일관성이나좌표오차를만들어보고하지않는다. 제품전체대비특징은근사제약이다.

기존ROI/recon/contrastivehead구현은재사용후보다. 다만현재ROI정답은검수되지않았고,masked RNG/contrastive queue/EMA를checkpoint에완전저장하는정책까지검증한것은아니다. 추가head를사용할때독립seed·동일제품방문·동일optimizer step·고정Validation60을유지한다.

출력mask의입력복사나조건부GAN생성을Stage1성능으로혼용하지않는다. 실제RGB자기지도만사용하며새불량유형/가짜정답을생성하지않는다. 제안표의보조학습본실험은아직실행하지않았다.
