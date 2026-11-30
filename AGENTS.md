# HCGAN workspace rules
- Write only inside ~/gan. ~/MV, its dataset, ~/agent and all prior experiments are read-only.
- Never copy the full dataset, alter source labels/splits, fabricate metrics, add remotes or push.
- No credentials, source data, generated images, arrays, checkpoints or machine-specific paths in Git.
- Use uv, Python 3.12 and CPU-only torch for local development. No CUDA downloads locally.
- Bound runs by steps, time, process-tree RSS and available system RAM. Workers=0; no image cache.
- Separate DEV_ONLY real-data experiments from benchmark experiments. No unpaired pixel L1 target.
- GT masks are primary location evidence; prediction/GUI heatmaps are separate research assets.
- Test geometry, UNKNOWN, split leakage, gradients, checkpoints and export. Record actual evidence.
- Full training requires user approval. CPU development smoke/tiny runs are authorized.
- Record seed, config/data/taxonomy hashes, Git commit, environment and stop reason per run.
- CPU results do not validate 8GB GPU fit or physical realism. Maintain STATUS.md honestly.

## MV-HCGAN 2인 개발 규칙
- 개발자 A는 spatial 및 관련 설정/테스트/노트북/보고서, B는 generative를 우선 수정합니다.
- contracts/common 및 공통 CLI/의존성 변경은 이후 두 담당자가 합의하고 develop에서 반영합니다.
- 기존 단일 시점 구현은 보호하고 alias/adapter로 재사용합니다. 기존 실험을 덮어쓰지 않습니다.
- 새 코드에는 초보 팀원이 이해할 수 있는 쉬운 한글 함수 설명·입력/출력·처리 이유를 기록합니다.
- C1~C5 순서, 141 ID, UNKNOWN, 좌표계, 조건/매니페스트 버전을 유지합니다.
- Mock은 명시적으로 선택해야 하며 real 실패 시 자동 대체를 금지합니다.
- 실제 시점 대응 정답 없이 위치 오차나 물리 일관성을 만들어 보고하지 않습니다.
- 시점별 독립 backward를 공동 특징 손실의 동일 gradient라고 가정하지 않습니다.
- share ZIP에는 원본 데이터셋/가중치/인증정보/가상환경을 넣지 않습니다. 필요한 파생 자산만 포함합니다.
- 추가 사용자 지시: 가짜 데이터 생성은 자제합니다. 일반 실행은 실제 이미지/마스크/GT 파생물을 우선 사용하고 가상 정상 RGB·임의 불량 정답·Mock 데이터 학습을 금지합니다. 숫자 Tensor는 단위 테스트의 경계/Shape 확인에만 사용합니다.
- 전체30품목과 개발 Fixture24제품(3품목×8제품)을 구분해 보고합니다.
