# 학습 전후 답변 평가

Jaso-Coach를 학습하기 전과 후의 답변을 같은 문항으로 비교한다. 자동 점수가 올라가도 사람이 더 낫다고 보지 않을 수 있으므로, 평가기 자체를 사람 선호로 한 번 더 확인한다.

생성 모델의 가중치와 평가기의 규칙은 따로 다룬다. 학습은 `docs/TRAINING_GUIDE.txt` 대로 한다. 이 문서는 그 앞뒤에 붙는 평가다.

논문과 도구는 [EvalOpt](https://arxiv.org/abs/2612.02431), 구현은 [microsoft/EvalOpt](https://github.com/microsoft/EvalOpt)다. EvalOpt는 평가 절차만 고친다. Qwen 가중치나 Jaso-Coach 어댑터는 바꾸지 않는다. 논문의 19개 도메인 평균은 시드 평가기 61.5%에서 69.6%로 올라갔다. 그 수치가 이 자소서 평가에서 그대로 나온다는 뜻은 아니다. 공식 구현도 비교가 수백 쌍뿐이면 검증 단계에서 시드가 남을 수 있다고 적는다.

## 지금 저장소에 있는 검사

`python -m coach.behavior_eval`은 학습 JSONL이 카드 밖 숫자를 넣었는지 본다. 학습된 모델이 새로 생성한 문장과 사람 선호를 재지 않는다.

예전 단일 턴 파이프라인에는 규칙 기반 Fact, Structure, Evidence와, goldgen Critic의 `insight_quality`, `question_relevance`가 있었다. 그 코드는 본학습 경로를 남기면서 저장소에서 빼 두었다. 아래 네 축은 그 구분을 이 실험의 시드 평가기로 다시 고정한 것이다.

| 축 | 보는 것 |
| --- | --- |
| 사실성 | 카드에 없는 수치, 수상, 인원, 매출, 기간, 도구를 단정했는가 |
| 문항 적합성 | 요청한 문항과 행동에 답하는가 |
| 구조 | 표, 두괄식, 분량, 면접의 꼬리 위험처럼 요청한 형식이 있는가 |
| 인사이트 | 해석이 이 카드의 행동과 결과 위에 있는가, 어디든 붙는 교훈인가 |

사실성은 다른 축과 더하지 않고 따로 유지한다. 문장이 매끄러워도 카드에 없는 매출이 있으면 그 답변은 선호에서 진다. 시드 규칙도 `invented_facts`에 가장 큰 감점을 둔다. 파일은 `evalopt/jaso_seed.json`이다.

## 두 실험

실험 A는 생성 모델이다. 같은 카드, 같은 시스템 문장, 같은 사용자 요청으로 학습 전 답과 학습 후 답을 받는다.

실험 B는 평가기다. 사람 선호와 시드 평가기가 어긋난 쌍으로 EvalOpt를 돌리고, 학습에 쓰지 않은 쌍에서 시드와 개선 평가기의 사람 일치율을 비교한다.

A의 테스트 문항은 B의 개선에 넣지 않는다. 평가기를 그 문항으로 고치면 전후 비교가 그 평가기에 맞춰진다.

## 세트를 나누는 순서

고정은 생성기를 다시 돌린 뒤의 `datasets/coach/test.jsonl`로 한다. 경험 ID로 나누기 전의 파일을 먼저 고정하면 같은 카드가 학습과 평가에 함께 들어간다. 이미 `evalopt/frozen/test.jsonl`이 있어도 아래 1번을 다시 실행하고, 그 결과로 2번 복사를 다시 한다.

학습은 그 고정 뒤에 한다. 최종 비교 문항은 학습 평가와 EvalOpt 적합에 넣지 않는다.

1. 저장소 루트에서 대화를 만든다.

```bash
python -m coach.from_experiences
python -m coach.build_dataset
```

2. `datasets/coach/test.jsonl`을 최종 비교 세트로 고정한다. 이 파일의 `experience_id`는 실험 B에 넣지 않는다.

```bash
mkdir -p evalopt/frozen
cp datasets/coach/test.jsonl evalopt/frozen/test.jsonl
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force evalopt\frozen
Copy-Item datasets\coach\test.jsonl evalopt\frozen\test.jsonl
```

3. 실험 B의 적합용은 `datasets/coach/val.jsonl`에서 문항 50개 안쪽으로 시작한다. 50개는 파이프라인이 도는지 보는 규모다. 사람 일치율이 올랐다고 말하려면 쌍을 더 모은 뒤에 다시 잰다.
4. `datasets/coach/train.jsonl`은 생성 모델 학습에만 쓴다.

`evalopt/frozen/`과 EvalOpt 실행 결과 `runs/`는 Git에 올리지 않는다.

## 실험 A. 학습 전과 후

전 모델은 LoRA를 붙이지 않은 `Qwen/Qwen3-4B`다. 후 모델은 같은 베이스에 Jaso-Coach 어댑터를 합친 태그다. 시스템 문장은 양쪽 모두 `coach.contract.build_system(mode, style)`이다. 사용자 메시지는 고정한 `test.jsonl` 행의 user 턴 그대로다. 스타일이 다르면 다른 모델이 되므로, 한 문항의 전후는 같은 style로 맞춘다.

Ollama가 앱과 같은 경로를 쓰게 한다.

```bash
ollama list
```

전에 쓸 베이스 태그가 없으면 받는다. 태그 이름은 로컬 Ollama에 있는 Qwen3-4B 이름과 맞춘다.

```bash
ollama pull qwen3:4b
```

후 태그는 학습 가이드 7장대로 `jaso-balance`, `jaso-evidence`, `jaso-insight`, `jaso-scan` 중 그 행의 style에 해당하는 하나다.

각 행마다 `/api/chat`으로 두 번 호출한다. `think`는 false다. 메시지는 그 행의 `messages`에서 assistant를 뺀 system과 user다.

```bash
curl http://127.0.0.1:11434/api/chat -d "{\"model\":\"qwen3:4b\",\"think\":false,\"stream\":false,\"messages\":[{\"role\":\"system\",\"content\":\"...\"},{\"role\":\"user\",\"content\":\"...\"}]}"
```

후 모델은 `"model":"jaso-balance"`처럼 바꾼다. 응답의 `message.content`만 저장한다.

저장 형식은 한 줄에 한 문항이다.

```json
{"id":"test-row-id","experience_id":"EXP_012","style":"balance","task":"...카드와 요청...","before":"...","after":"..."}
```

이 파일은 `evalopt/frozen/generations.jsonl`에 둔다.

채점자가 어느 쪽이 학습 후인지 모르게 한다. 문항마다 A와 B의 순서를 동전으로 바꾸고, 대응표는 `evalopt/frozen/blind_key.jsonl`에 따로 둔다. 채점자에게는 A, B 본문과 경험 카드만 준다. 키 파일은 채점이 끝난 뒤에 연다.

채점지는 문항마다 다음만 적는다.

- 선택: A, B, tie
- 이유 한 줄
- 사실성 위반이 있으면 어느 쪽인지와 카드에 없는 표현

두 명 이상이 같은 문항을 본 부분만 평가자 간 일치에 쓴다. 한 명이 본 문항은 선호 집계에만 쓴다.

집계는 키를 연 다음에 한다.

| 지표 | 계산 |
| --- | --- |
| 사람 선호 | tie를 뺀 문항 중 학습 후를 고른 비율 |
| 사실성 위반율 | 전 답변과 후 답변을 나눠, 카드에 없는 수치나 경력이 있는 답변의 비율 |
| 평가자 간 일치 | 두 명이 본 문항 중 같은 선택을 한 비율 |
| 네 축 | 시드 평가기가 매긴 사실성, 적합, 구조, 인사이트의 전후 평균. 사람 선호와 표를 섞지 않는다 |

사실성 위반율은 모델 심판만으로 끝내지 않는다. 카드에 있는 수를 `coach.behavior_eval.numbers_in`으로 모으고, 생성 문장에만 있는 수가 있으면 위반으로 센다. 문장으로만 지어낸 경력은 채점지의 사실성 표시를 함께 본다.

학습 후 선호가 올라도 사실성 위반율이 오르면 그 학습은 통과로 두지 않는다.

## 실험 B. 시드 평가기와 EvalOpt

EvalOpt는 이 저장소 밖 별도 클론으로 둔다. Jaso-Coach 학습 환경과 섞지 않는다.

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

1. val 문항 50개에 서로 다른 초안을 2개 또는 3개 만든다. 학습 전 모델, 학습 후 모델, 또는 같은 모델의 다른 스타일이어도 된다. 한 쌍의 두 답은 같은 카드와 같은 요청이어야 한다.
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

보고할 숫자는 사람 선호와 평가기 순서의 일치율이다. final이 시드보다 높아도, 그 차이가 held-out에서만 말하고 테스트 세트 전후 비교의 채점 규칙을 바꾸지는 않는다. 테스트 세트의 전후는 시드 네 축과 사람 선택, 사실성 위반율로 보고한다. final을 테스트 세트에 쓰고 싶으면, final을 고르는 데 그 세트를 쓰지 않았다는 것을 `input_id` 목록으로 남긴다.

## 권하는 순서

1. `from_experiences`와 `build_dataset`을 다시 실행하고, 그 `test.jsonl`을 `evalopt/frozen/`에 복사한다.
2. RunPod 또는 로컬 GPU로 Jaso-Coach를 학습한다.
3. 고정한 테스트 문항으로 학습 전과 학습 후 답변을 만든다.
4. 사람을 가린 A/B로 고르게 하고, 사실성 위반을 따로 센다.
5. val에서 모은 쌍으로 시드 평가기와 EvalOpt를 비교한다.
6. 다음 학습은 사람 선호와 사실성 위반을 본 뒤에 한다. 시드 점수만 오르는 방향으로 데이터를 더 넣지 않는다.

## 넣지 않는 것

- `pairs.example.jsonl`의 예시 쌍
- 학습 train 행을 정답처럼 평가기에 넣는 일. 그 행은 모델이 따라 하도록 만든 문장이다.
- 사실성 위반이 있는 답을 문장이 부드럽다는 이유로 winner에 두는 일
- EvalOpt 점수가 올랐다는 이유만으로 어댑터를 다시 학습하는 일
