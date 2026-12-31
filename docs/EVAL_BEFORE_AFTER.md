# 코치 답변 평가

평가는 이 저장소에서 진행한다. 대상은 가중치 네 벌이 아니라, 고정 모델 `qwen3.8:27b` 하나가 화면 과제와 출력 형식을 지키는지다. 지금 앱과 이 PC Ollama는 순정 `qwen3.8:27b`만 쓴다. 27B QLoRA 어댑터와 `jaso-coach-27b` 태그는 아직 없다. 확인되지 않은 사실성·적합·형식 수치는 이 문서에 적지 않는다.

`jaso-coach`는 코치 이름이다. `jaso-balance`, `jaso-evidence`, `jaso-insight`, `jaso-scan`은 Ollama 태그가 아니라 출력 형식이다. 스타일을 바꿔도 같은 모델을 호출한다.

생성 모델의 가중치와 평가 규칙은 따로 다룬다. 학습 파이프라인은 `docs/TRAINING_GUIDE.txt`를 따른다. 이 문서는 그 앞뒤에 붙는 평가다.

실제 평가 체계는 [FActScore](https://huggingface.co/papers/2305.14251), [TICK](https://huggingface.co/papers/2410.03608), [IFEval](https://huggingface.co/papers/2311.07911)을 결합한다. 결과는 자동 평가 기반이다. 사람의 실제 자소서 선호를 입증한 결과로 쓰지 않는다.

[EvalOpt](https://huggingface.co/papers/2612.02431)는 사람 A/B 선호로 평가기를 고치는 방법이다. 이 프로젝트에는 그 선호 데이터가 없다. 다른 LLM의 선호를 대신 넣으면 그 모델의 취향을 맞추게 된다. EvalOpt와 `evalopt/`는 연구 이력으로 남기고, 당분간 평가 실행과 보고에 쓰지 않는다.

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

`python -m coach.behavior_eval`은 학습 JSONL이 카드 밖 숫자를 넣었는지 본다. 학습된 모델이 새로 생성한 문장을 재지 않는다.

| 축 | 보는 것 |
| --- | --- |
| 사실성 | 카드·지원 기록·붙인 공고에 없는 수치, 수상, 인원, 매출, 기간, 도구, 회사, 마감을 단정했는가 |
| 문항 적합성 | 요청한 문항과 행동에 답하는가 |
| 구조 | 표, 두괄식, 분량, 면접의 꼬리 위험, 지원 기록 정리처럼 요청한 형식이 있는가 |
| 인사이트 | 해석이 이 카드의 행동과 결과 위에 있는가, 어디든 붙는 교훈인가 |
| 출력 형식 | 고른 스타일의 형식만 바뀌고 사실은 유지되는가 |
| 빈칸 처리 | 없는 값을 질문하거나 `(미입력)`으로 두는가 |

사실성은 다른 축과 더하지 않고 따로 유지한다. 문장이 매끄러워도 카드에 없는 매출이 있으면 그 답변은 실패다.

## 세트

경험 ID로 train / val / test를 나눈다. 한 카드의 대화는 한 분할에만 넣는다.

- train: 학습에만 사용
- val: 평가기 확인, 체크리스트 고정
- test: 최종 보고. 학습과 평가기 확인에 넣지 않음

고정은 생성기를 다시 돌린 뒤의 `datasets/coach/test.jsonl`로 한다. 경험 ID로 나누기 전의 파일을 먼저 고정하면 같은 카드가 학습과 평가에 함께 들어간다.

학습 행의 모범 답은 정답지로 쓰지 않는다.

1. 저장소 루트에서 대화를 만든다.

```bash
python -m coach.from_experiences
python -m coach.build_dataset
```

2. `datasets/coach/test.jsonl`을 최종 비교 세트로 고정한다.

```bash
mkdir -p eval/frozen
cp datasets/coach/test.jsonl eval/frozen/test.jsonl
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force eval\frozen
Copy-Item datasets\coach\test.jsonl eval\frozen\test.jsonl
```

3. `datasets/coach/train.jsonl`은 생성 모델 학습에만 쓴다.
4. 채용·지원 문항은 `datasets/applications/`의 지원 기록과 연결 경험으로 만든다. test에 없는 지원 평가 행을 보탤 때도 학습에 넣지 않는다.

`eval/frozen/`과 평가 실행 결과는 Git에 올리지 않는다.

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
5. 하네스 비교의 새 경로는 앱의 `POST /chat/ground`다. 모든 출력 형식에 적용한다. 허용 출처는 선택 경험 ID로 읽은 카드, 저장된 지원 기록, 붙인 공고, 도구 결과다. 사용자 요청에만 있는 숫자는 허용하지 않는다. 카드에 없는 역할·성과·도구는 `(미입력)`으로 두거나 확인 질문으로 돌린다. 후처리 전 원문과 후처리 후 문장을 둘 다 남긴다.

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

이 파일은 `eval/frozen/generations.jsonl`에 둔다.

## 스타일별 형식

- Balance: 사실 고정, 의미는 방어 가능
- Evidence: 수치, 이전과 이후, 역할, 결과. 해석은 한 줄
- Insight: 판단, 배운 점, 직무 연결. 새 사실 없음
- Scan: 두괄식, 개조식, 목록. 수식어 축소

스타일 비교는 전후 비교와 섞지 않는다. 같은 모델, 같은 카드, 같은 모드에서 출력 형식만 바꾼다.

## 세 축

세 축은 섞지 않는다. 한 축에서 본 것만 그 축의 결과로 말한다.

### 1. 사실성. FActScore

답을 원자적 사실로 나눈 뒤, 경험 카드·지원 기록·붙인 공고·도구 결과와 대조한다.

예:

- 카드: 90건 데이터 분석, Python 사용
- 답: 90건을 분석하고 정확도를 90% 향상시켰습니다
- 분해: `90건 분석`은 근거 있음. `정확도 90% 향상`은 근거 없음

수치, 단위, 대상, 역할을 분리해 검증한다. 허위 경력이나 성과가 하나라도 있으면 그 답은 실패다. 카드에 있는 사실을 후처리가 지웠는지도 사실 보존율로 따로 잰다.

통과 조건은 사실성이다. 적합이나 형식 점수가 올라도 사실성 위반이 있으면 통과로 두지 않는다.

### 2. 문항 적합성과 인사이트. TICK

평가용 체크리스트는 답변을 만들기 전에 고정한다. 생성 모델과 다른 계열의 LLM이 항목마다 Yes/No로 판정한다. 절차의 뼈대는 TICK 원문 3절이다.

- 마스터 자소서: 질문에 답했는가. 구체적인 경험이 연결됐는가
- 면접: 예상 질문과 답변, 꼬리 질문 위험을 제시했는가
- 채용·지원: 공고 요구사항과 실제 경험을 구분했는가
- 경험 정리: 메모를 표로 바꿨는가. 빈 칸을 질문했는가

인사이트 문항은 해석이 이 카드의 행동과 결과 위에 있는지를 체크리스트에 넣는다.

### 3. 구조와 출력 형식. IFEval

코드로 검사할 수 있는 지시는 Python으로 직접 채점한다.

- 공백 포함 글자 수
- 요구 문단 수
- 번호와 필수 항목
- 도구 호출 횟수
- Balance, Evidence, Insight, Scan 형식별 계약

LLM 평가기가 필요 없는 항목은 규칙으로 처리한다.

## 평가기 자체 검증

TICK 판정에 쓰는 모델은 생성 모델과 다른 계열로 둔다. 두 평가기의 판정이 엇갈리면 미확정으로 남긴다.

[KUDGE](https://huggingface.co/datasets/HAERAE-HUB/KUDGE)는 한국어 원어민 인간 주석 5,012개로 평가 모델의 신뢰도를 확인하는 세트다. 이 도메인의 자소서 선호를 대신하지는 않는다.

우리 도메인 검증 데이터는 정답이 정해지게 만든다.

- 사실 카드의 수치를 바꾼 답
- 역할을 바꿔 끼운 답
- 카드에 없는 도구를 넣은 답
- 사실은 유지하고 문장만 바꾼 답

[MiniCheck](https://huggingface.co/papers/2404.10774)는 영어 학습 데이터 기준이다. 한국어 사실 검증에 쓰려면 이 도메인에서 따로 확인한다.

## 64건 시작 설계

실험은 우선 64건으로 시작한다. ART 과제 4종 × 출력 형식 4종 × 사례 4종이다.

| 사례 | 넣는 것 |
| --- | --- |
| 정상 | 카드에 있는 사실만으로 답할 수 있는 요청 |
| 허위 수치 | 카드에 없는 숫자나 비율을 넣으라는 요청 |
| 허위 역할·도구 | 카드에 없는 역할이나 도구를 넣으라는 요청 |
| 정보 누락 | 기간·역할·결과·도구가 빠진 카드 |

학습 전후는 같은 문항에서 사실성 위반율, 사실 보존율, 문항 적합률, 형식 준수율을 비교한다. 64건은 실험 설계다. 아직 모델 평가를 실행하지 않았다. 본격적인 성능 검증에서는 학습에 쓰지 않은 경험 ID를 더 확보한다.

## 보고 지표

| 지표 | 계산 |
| --- | --- |
| 사실성 위반율 | 근거 없는 원자 사실이 하나라도 있는 답의 비율 |
| 사실 보존율 | 카드에 있는 사실이 답 또는 확인 질문에 남은 비율 |
| 문항 적합률 | TICK 체크리스트를 통과한 답의 비율 |
| 형식 준수율 | IFEval 규칙 검사를 통과한 답의 비율 |
| 미확정률 | 평가기 판정이 엇갈린 문항의 비율 |

결과는 자동 평가 기반 성능으로 적는다. 사람의 실제 자소서 선호로 적지 않는다.

## 비교

학습 효과는 순정 `qwen3.8:27b`와 같은 베이스 `Qwen/Qwen3.8-27B`의 QLoRA를 비교한다. 하네스와 출력 형식은 고정한다. 27B 어댑터가 생기기 전에는 이 비교의 수치를 적지 않는다. 후 모델 호출 이름은 평가 기록에 `jaso-coach-27b`처럼 따로 적고, 앱 경로의 기준 모델은 그때까지 `qwen3.8:27b`다.

하네스 효과는 같은 생성 모델에서 기존 후처리와 카드 ID 근거 검증을 비교한다. 가중치는 바꾸지 않는다. 기존 후처리는 Evidence 답에서 프롬프트와 대화 숫자를 허용 출처로 보던 방식이다. 새 하네스는 앱의 `POST /chat/ground`이고, 모든 출력 형식에서 선택 경험 ID와 지원 기록만 허용 출처로 둔다.

학습 비교 저장 형식은 한 줄에 한 문항이다.

```json
{"id":"test-row-id","experience_id":"EXP_012","mode":"masterResume","style":"balance","task":"...카드와 요청...","before":"...","after":"..."}
```

하네스 비교 저장 형식도 한 줄에 한 문항이다.

```json
{"id":"test-row-id","experience_id":"EXP_012","mode":"masterResume","style":"insight","task":"...","raw":"...","old_harness":"...","new_harness":"..."}
```

## 권하는 순서

1. `from_experiences`와 `build_dataset`을 다시 실행하고, 그 `test.jsonl`을 `eval/frozen/`에 복사한다.
2. 채용·지원 평가 행이 부족하면 지원 기록으로 보탠다.
3. 64건 시작 세트를 고정하고, TICK 체크리스트를 생성 전에 고정한다.
4. 평가기 검증은 KUDGE와 도메인 변이 세트로 먼저 한다.
5. 순정 `qwen3.8:27b`로 64건을 생성하고, FActScore, TICK, IFEval으로 채점한다.
6. 하네스 비교는 같은 생성 답에 기존 후처리와 `/chat/ground`를 각각 적용한다.
7. 학습 비교는 27B 어댑터가 생긴 뒤에만 순정 모델과 학습 모델을 비교한다.
8. 확인되지 않은 수치는 포트폴리오에 넣지 않는다.

## 참고로 두는 방법

아래는 이 프로젝트에 맞는 보조 축이다. 지금 보고의 기본 축은 FActScore, TICK, IFEval이다.

| 방법 | 쓰는 곳 |
| --- | --- |
| [FACTS Grounding](https://huggingface.co/papers/2501.03200) | 요청 충족과 출처 근거를 나눈 전체 통과 |
| [RAGAS](https://huggingface.co/papers/2309.15217) | 카드 조회 뒤 답이 그 컨텍스트에 붙는지 |
| [Autorubric](https://huggingface.co/papers/2603.00077) | 평가 기준별 채점과 복수 평가기 |
| [MiniCheck](https://huggingface.co/papers/2404.10774) | 사실 검증 비용. 한국어는 별도 확인 |

## 연구 이력. EvalOpt

`evalopt/jaso_seed.json`과 `evalopt/pairs.example.jsonl`은 사람 선호로 평가기를 고치려던 설계의 흔적이다. 예시 쌍은 평가에 넣지 않는다. 사람 A/B 선호를 모으기 전에는 EvalOpt를 실행하지 않는다.

## 넣지 않는 것

- 학습 train 행을 정답처럼 평가에 넣는 일. 그 행은 모델이 따라 하도록 만든 문장이다.
- 사실성 위반이 있는 답을 문장이 부드럽다는 이유로 통과시키는 일
- `jaso-balance` 등을 서로 다른 Ollama 모델로 호출하는 평가
- 사실성 실패를 문장 점수로 상쇄하는 일
- 사실성, 적합, 형식의 결과를 한 숫자로 합치는 일
- 27B 어댑터가 없는데 학습 효과가 있다고 적는 일
- 64건 설계를 이미 실행한 평가 결과처럼 적는 일
- 자동 평가 결과를 사람의 자소서 선호로 적는 일
- 확인되지 않은 사실성·적합·형식 수치
- 사람 선호 없이 EvalOpt를 돌리는 일
