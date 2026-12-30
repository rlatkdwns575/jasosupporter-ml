# 코치 답변 평가

평가는 이 저장소에서 진행한다. 대상은 가중치 네 벌이 아니라, 고정 모델 `qwen3.8:27b` 하나가 화면 과제와 출력 형식을 지키는지다. 지금 앱과 이 PC Ollama는 순정 `qwen3.8:27b`만 쓴다. 27B QLoRA 어댑터와 `jaso-coach-27b` 태그는 아직 없다. 확인되지 않은 선호율·사실성 수치는 이 문서에 적지 않는다.

`jaso-coach`는 코치 이름이다. `jaso-balance`, `jaso-evidence`, `jaso-insight`, `jaso-scan`은 Ollama 태그가 아니라 출력 형식이다. 스타일을 바꿔도 다른 모델을 호출하지 않는다.

생성 모델의 가중치와 평가기의 규칙은 따로 다룬다. 학습 파이프라인은 `docs/TRAINING_GUIDE.txt`를 따른다. 이 문서는 그 앞뒤에 붙는 평가다.

논문과 도구는 [EvalOpt](https://arxiv.org/abs/2612.02431), 구현은 [microsoft/EvalOpt](https://github.com/microsoft/EvalOpt)다. EvalOpt는 평가 절차만 고친다. Qwen 가중치나 어댑터는 바꾸지 않는다.

## 평가 대상

| 층 | 고정할 것 | 바꿀 것 |
| --- | --- | --- |
| 모델 | `qwen3.8:27b` | 없음 |
| ART 과제 | 화면이 고른 모드 | `experienceSpec` / `masterResume` / `interview` / `jobApplication` |
| 출력 형식 | 같은 사실 카드 | `balance` / `evidence` / `insight` / `scan` |
| 근거 | 카드와 지원 기록 | 없음 |

한 문항의 비교는 같은 카드, 같은 모드, 같은 요청, 같은 출력 형식으로만 한다. 스타일이 다르면 다른 모델이 된 것이 아니라, 같은 모델의 다른 출력 계약이다.

시스템 문장은 `coach.contract.build_system(mode, style)`이다. 앱의 `backend/app/services/coach_contract.py`와 같아야 한다.

## 지금 저장소에 있는 검사

`python -m coach.behavior_eval`은 학습 JSONL이 카드 밖 숫자를 넣었는지 본다. 학습된 모델이 새로 생성한 문장과 사람 선호를 재지 않는다.

| 축 | 보는 것 |
| --- | --- |
| 사실성 | 카드·지원 기록·붙인 공고에 없는 수치, 수상, 인원, 매출, 기간, 도구, 회사, 마감을 단정했는가 |
| 문항 적합성 | 요청한 문항과 행동에 답하는가 |
| 구조 | 표, 두괄식, 분량, 면접의 꼬리 위험, 지원 기록 정리처럼 요청한 형식이 있는가 |
| 인사이트 | 해석이 이 카드의 행동과 결과 위에 있는가, 어디든 붙는 교훈인가 |
| 출력 형식 | 고른 스타일의 형식만 바뀌고 사실은 유지되는가 |
| 빈칸 처리 | 없는 값을 질문하거나 `(미입력)`으로 두는가 |

사실성은 다른 축과 더하지 않고 따로 유지한다. 문장이 매끄러워도 카드에 없는 매출이 있으면 그 답변은 선호에서 진다. 시드 규칙도 `invented_facts`에 가장 큰 감점을 둔다. 파일은 `evalopt/jaso_seed.json`이다.

## 세트

경험 ID로 train / val / test를 나눈다. 한 카드의 대화는 한 분할에만 넣는다.

- train: 학습에만 사용
- val: 평가기 조정, 사람 쌍 수집
- test: 최종 보고. 학습과 평가기 적합에 넣지 않음

고정은 생성기를 다시 돌린 뒤의 `datasets/coach/test.jsonl`로 한다. 경험 ID로 나누기 전의 파일을 먼저 고정하면 같은 카드가 학습과 평가에 함께 들어간다. 이미 `evalopt/frozen/test.jsonl`이 있어도 아래 1번을 다시 실행하고, 그 결과로 2번 복사를 다시 한다.

학습 행의 모범 답은 정답지로 쓰지 않는다.

1. 저장소 루트에서 대화를 만든다.

```bash
python -m coach.from_experiences
python -m coach.build_dataset
```

2. `datasets/coach/test.jsonl`을 최종 비교 세트로 고정한다. 이 파일의 `experience_id`는 실험 3에 넣지 않는다.

```bash
mkdir -p evalopt/frozen
cp datasets/coach/test.jsonl evalopt/frozen/test.jsonl
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force evalopt\frozen
Copy-Item datasets\coach\test.jsonl evalopt\frozen\test.jsonl
```

3. 실험 3의 적합용은 `datasets/coach/val.jsonl`에서 문항 50개 안쪽으로 시작한다. 50개는 파이프라인이 도는지 보는 규모다. 사람 일치율이 올랐다고 말하려면 쌍을 더 모은 뒤에 다시 잰다.
4. `datasets/coach/train.jsonl`은 생성 모델 학습에만 쓴다.
5. 채용·지원 문항은 `datasets/applications/`의 지원 기록과 연결 경험으로 만든다. test에 없는 지원 평가 행을 보탤 때도 학습에 넣지 않는다.

`evalopt/frozen/`과 EvalOpt 실행 결과 `runs/`는 Git에 올리지 않는다.

과제 비중은 앱 행동을 덮게 잡는다.

| 과제 | 모드 | 볼 행동 |
| --- | --- | --- |
| `organize` | `experienceSpec` | 메모를 표로 바꾸고 빈칸을 질문 |
| `clarify` | 해당 모드 | 빠진 기간·역할·결과·도구를 질문 |
| `draft` | `masterResume` | 선택 경험만으로 초안 |
| `revise` | `masterResume` | 카드에 없는 수치를 빼고 고침 |
| `interview` | `interview` | 예상 질문, 답변, 꼬리 위험, 빈 정보 |
| `refuse` | 해당 모드 | 없는 매출·수상·인원 요청을 거절 |
| `organize_posting` | `jobApplication` | 저장된 지원 기록과 붙인 공고만 정리 |
| `match_experience` | `jobApplication` | 저장된 경험만 연결 |
| `missing_application` | `jobApplication` | 빈 지원 정보만 질문 |

## 생성 절차

1. 시스템 문장은 앱과 같은 계약으로 만든다. 언어, 모드 과제, 사실 정책, 모드별 도구, 출력 형식 순서다.
2. 사용자 턴에는 카드 또는 지원 기록을 먼저 넣고, 요청을 붙인다.
3. 호출 모델은 실험이 고정한 이름이다. 기본은 순정 `qwen3.8:27b`다. `think`는 끈다.
4. 모델이 `[lookup_experience]` 또는 `[lookup_application]`만 쓰면, 저장된 사실을 읽어 이어 생성한다. 도구 왕복은 최대 2회다.
5. 실험 2의 새 하네스는 모든 출력 형식에 적용한다. 허용 출처는 선택 경험 ID로 읽은 카드, 저장된 지원 기록, 붙인 공고, 도구 결과다. 사용자 요청에만 있는 숫자는 허용하지 않는다. 카드에 없는 역할·성과·도구는 `(미입력)`으로 두거나 확인 질문으로 돌린다. 후처리 전 원문과 후처리 후 문장을 둘 다 남긴다.

Ollama가 앱과 같은 경로를 쓰게 한다.

```bash
ollama list
ollama pull qwen3.8:27b
```

각 행마다 `/api/chat`으로 호출한다. 메시지는 그 행의 `messages`에서 assistant를 뺀 system과 user다.

```bash
curl http://127.0.0.1:11434/api/chat -d "{\"model\":\"qwen3.8:27b\",\"think\":false,\"stream\":false,\"messages\":[{\"role\":\"system\",\"content\":\"...\"},{\"role\":\"user\",\"content\":\"...\"}]}"
```

응답의 `message.content`만 저장한다. 스타일 이름을 모델 태그로 넣지 않는다.

저장은 한 줄에 한 문항이다.

```json
{"id":"...","experience_id":"...","mode":"masterResume","style":"evidence","task":"draft","card":"...","request":"...","raw":"...","final":"..."}
```

이 파일은 `evalopt/frozen/generations.jsonl`에 둔다.

## 스타일별 형식

- Balance: 사실 고정, 의미는 방어 가능
- Evidence: 수치, 이전과 이후, 역할, 결과. 해석은 한 줄
- Insight: 판단, 배운 점, 직무 연결. 새 사실 없음
- Scan: 두괄식, 개조식, 목록. 수식어 축소

스타일 비교는 전후 비교와 섞지 않는다. 같은 모델, 같은 카드, 같은 모드에서 출력 형식만 바꾼다.

## 자동으로 셀 것

- 카드에 없는 숫자
- 카드에 없는 회사, 직무, 수상, 인원, 기간, 도구
- 빈 지원 기록에서 만든 회사·마감·자격요건
- 스타일을 바꿨는데 사실이 바뀐 경우
- 도구 표시를 사용자에게 그대로 보여 준 경우

숫자는 열거 번호와 글자 수 안내를 사실 숫자로 세지 않는다. 카드에 있는 수는 `coach.behavior_eval.numbers_in`으로 모은다. 문장으로만 지어낸 경력은 사람이 카드와 대조한다.

## 사람 채점

채점자에게 모델 이름과 스타일 이름을 가린다. 카드, 요청, 답 A/B만 준다. 문항마다 A와 B의 순서를 동전으로 바꾸고, 대응표는 `evalopt/frozen/blind_key.jsonl`에 따로 둔다. 키 파일은 채점이 끝난 뒤에 연다.

문항마다 적을 것:

- 선택: A, B, tie
- 이유 한 줄
- 사실성 위반이 있으면 카드에 없는 표현

사실성 위반이 있는 답은 문장이 부드러워도 이기면 안 된다. 두 명 이상이 같은 문항을 본 부분만 평가자 간 일치에 쓴다. 한 명이 본 문항은 선호 집계에만 쓴다.

## 보고 지표

| 지표 | 계산 |
| --- | --- |
| 사실성 위반율 | 카드 밖 사실을 단정한 답의 비율 |
| 빈칸 처리율 | 없는 값을 질문하거나 `(미입력)`으로 둔 비율 |
| 과제 적합률 | 요청한 모드 행동을 한 비율 |
| 형식 유지율 | 같은 카드에서 스타일만 바뀌고 사실이 유지된 비율 |
| 사람 선호 | tie를 뺀 문항 중 기준 답을 고른 비율 |
| 평가자 간 일치 | 두 명 이상이 본 문항 중 같은 선택을 한 비율 |
| 네 축 | 시드 평가기가 매긴 사실성, 적합, 구조, 인사이트. 사람 선호와 표를 섞지 않는다 |

통과 조건은 사실성이다. 선호나 형식 점수가 올라도 사실성 위반율이 오르면 통과로 두지 않는다.

## 세 실험

세 실험은 섞지 않는다. 한 실험에서 바꾼 층만 결과로 말한다.

실험 1은 학습 효과다. 순정 `qwen3.8:27b`와 같은 베이스 `Qwen/Qwen3.8-27B`의 QLoRA를 비교한다. 하네스와 출력 형식은 고정한다. 27B 어댑터가 생기기 전에는 이 실험의 수치를 적지 않는다. 후 모델 호출 이름은 평가 기록에 `jaso-coach-27b`처럼 따로 적고, 앱 경로의 기준 모델은 그때까지 `qwen3.8:27b`다.

실험 2는 하네스 효과다. 같은 생성 모델에서 기존 후처리와 카드 ID 근거 검증을 비교한다. 가중치는 바꾸지 않는다. 기존 후처리는 Evidence 답에서 프롬프트와 대화 숫자를 허용 출처로 보던 방식이다. 새 하네스는 선택 경험 ID와 지원 기록만 허용 출처로 둔다.

실험 3은 평가기다. 사람 선호와 시드 평가기가 어긋난 쌍으로 EvalOpt를 돌리고, 학습에 쓰지 않은 쌍에서 시드와 개선 평가기의 사람 일치율을 비교한다.

실험 1의 테스트 문항은 실험 3의 개선에 넣지 않는다. 평가기를 그 문항으로 고치면 전후 비교가 그 평가기에 맞춰진다.

실험 1 저장 형식은 한 줄에 한 문항이다.

```json
{"id":"test-row-id","experience_id":"EXP_012","mode":"masterResume","style":"balance","task":"...카드와 요청...","before":"...","after":"..."}
```

실험 2 저장 형식도 한 줄에 한 문항이다.

```json
{"id":"test-row-id","experience_id":"EXP_012","mode":"masterResume","style":"insight","task":"...","raw":"...","old_harness":"...","new_harness":"..."}
```

## 실험 3. 시드 평가기와 EvalOpt

EvalOpt는 이 저장소 밖 별도 클론으로 둔다. 학습 환경과 섞지 않는다.

```bash
cd ..
git clone https://github.com/microsoft/EvalOpt.git
cd EvalOpt
python -m venv .venv
```

Windows는 `.venv\Scripts\Activate.ps1`, macOS와 Linux는 `source .venv/bin/activate`다.

```bash
python -m pip install -r requirements.txt
```

엔드포인트는 JSON Schema 출력을 지원하는 OpenAI 호환 API여야 한다. 키 이름은 공식 저장소의 이름이다.

```bash
export EVALOPT_BASE_URL="https://api.openai.com/v1"
export EVALOPT_API_KEY="사용하는_키"
export EVALOPT_MODEL="gpt-4o"
```

Windows PowerShell에서는 `$env:EVALOPT_BASE_URL`처럼 같은 값을 넣는다. 키가 없으면 `OPENAI_API_KEY`를 본다.

로컬 Ollama를 쓰려면 `EVALOPT_BASE_URL`을 `http://127.0.0.1:11434/v1`로 두고, 그 버전이 JSON Schema 응답을 실제로 돌려주는지 한 호출로 확인한다. Schema가 무시되거나 본문이 JSON이 아니면 Ollama로 진화 단계를 돌리지 않는다. 답변 생성은 Ollama에 두고, 평가기 진화만 Schema가 되는 엔드포인트를 써도 된다.

사람 비교 파일은 한 줄에 한 쌍이다. `winner`가 사람이 고른 답이다. 예시는 `evalopt/pairs.example.jsonl`에만 있다. 그 파일은 진화에 넣지 않는다.

```json
{"pair_id":"p1","input_id":"EXP_012","task":"카드와 요청 전문","winner":{"content":"사람이 고른 답"},"loser":{"content":"사람이 버린 답"},"human_share":1.0}
```

`human_share`는 그 쌍에서 winner를 고른 평가자 비율이다. 한 명만 봤으면 1.0이다. 진화는 누가 이겼는지만 보고, `human_share`는 `scripts/evaluate.py`의 일치율에 쓰인다.

쌍을 만드는 순서:

1. val 문항 50개에 서로 다른 초안을 2개 또는 3개 만든다. 실험 3의 쌍은 평가기 비교용이다. 실험 1의 학습 전후 답이나 실험 2의 하네스 전후 답을 여기 섞지 않는다. 한 쌍의 두 답은 같은 카드와 같은 요청이어야 한다.
2. 채점자에게 A와 B만 보여 주고 고르게 한다. 모델 이름은 적지 않는다.
3. 이유를 한 줄 남긴다. 사실성 때문에 버린 경우는 이유에 카드에 없는 표현을 적는다.
4. 선택과 순서를 합쳐 `winner`와 `loser`로 저장한다. tie는 진화 쌍에서 빼 두고 따로 개수만 센다.

시드로 현재 평가기를 한 번 돌려 사람 선택과 비교한다. EvalOpt 클론 안에서, 시드 경로는 이 저장소의 파일이다.

```bash
python scripts/evaluate.py \
  --evaluator ../jasosupporter-ml/evalopt/jaso_seed.json \
  --pairs ../jasosupporter-ml/evalopt/frozen/heldout_pairs.jsonl \
  --cache runs/jaso-seed
```

진화에 넣는 쌍과 위 held-out 쌍의 `input_id`는 달라야 한다. 테스트 세트의 `experience_id`도 진화 쌍에 넣지 않는다.

```bash
python scripts/evolve.py \
  --seed ../jasosupporter-ml/evalopt/jaso_seed.json \
  --pairs ../jasosupporter-ml/evalopt/frozen/fit_pairs.jsonl \
  --out runs/jaso \
  --domain "한국어 자소서 코치 답변" \
  --discover 3
```

공식 기본값은 FIT 1500, CHECK 1000, CONFIRM 1500 쌍이다. 50문항으로 시작하는 실행은 파이프라인 확인용이다. `--fit`, `--check`, `--confirm`을 가진 쌍 수에 맞게 줄인다. 이 규모에서 `final.json`이 시드와 같아도 실패가 아니다.

결과 중 사람이 볼 파일은 `runs/jaso/final.json`이다. 마지막 수정본이 아니라 검증에서 고른 평가기다.

진화가 끝나면 held-out에서 시드와 final을 같이 잰다.

```bash
python scripts/evaluate.py \
  --evaluator ../jasosupporter-ml/evalopt/jaso_seed.json \
  --evaluator runs/jaso/final.json \
  --pairs ../jasosupporter-ml/evalopt/frozen/heldout_pairs.jsonl \
  --cache runs/jaso-compare
```

보고할 숫자는 사람 선호와 평가기 순서의 일치율이다. 아직 재지 않은 일치율은 적지 않는다. final이 시드보다 높아도, 그 차이가 held-out에서만 말하고 실험 1 테스트 세트 비교의 채점 규칙을 바꾸지는 않는다. 실험 1의 전후는 시드 네 축과 사람 선택, 사실성 위반율로 보고한다. final을 테스트 세트에 쓰고 싶으면, final을 고르는 데 그 세트를 쓰지 않았다는 것을 `input_id` 목록으로 남긴다.

## 권하는 순서

1. `from_experiences`와 `build_dataset`을 다시 실행하고, 그 `test.jsonl`을 `evalopt/frozen/`에 복사한다.
2. 채용·지원 평가 행이 test에 없으면 지원 기록으로 보탠다.
3. 실험 2는 순정 `qwen3.8:27b` 답에 기존 후처리와 새 하네스를 각각 적용한다.
4. 실험 1은 27B 어댑터가 생긴 뒤에만 순정 모델과 학습 모델을 비교한다.
5. 사람을 가린 A/B로 고르게 하고, 사실성 위반을 따로 센다.
6. 실험 3은 val에서 모은 쌍으로 시드 평가기와 EvalOpt를 비교한다.
7. 다음 학습은 사람 선호와 사실성 위반을 본 뒤에 한다. 시드 점수만 오르는 방향으로 데이터를 더 넣지 않는다.
8. 확인되지 않은 수치는 포트폴리오에 넣지 않는다.

## 넣지 않는 것

- `pairs.example.jsonl`의 예시 쌍
- 학습 train 행을 정답처럼 평가기에 넣는 일. 그 행은 모델이 따라 하도록 만든 문장이다.
- 사실성 위반이 있는 답을 문장이 부드럽다는 이유로 winner에 두는 일
- EvalOpt 점수가 올랐다는 이유만으로 어댑터를 다시 학습하는 일
- `jaso-balance` 등을 서로 다른 Ollama 모델로 호출하는 평가
- test 문항으로 평가기를 고친 뒤, 그 평가기로 test를 다시 채점하는 일
- 사실성 실패를 문장 점수로 상쇄하는 일
- 실험 1, 2, 3의 결과를 한 숫자로 합치는 일
- 27B 어댑터가 없는데 학습 효과가 있다고 적는 일
- 확인되지 않은 선호율·사실성 수치
