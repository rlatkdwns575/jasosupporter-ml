# Gold 데이터 생성 파이프라인

공개 합격 자소서를 그대로 SFT에 넣지 않는다.

- 합격 자소서도 사실 과장·수치 창작·두괄식 미준수가 많다.
- 우리가 학습시킬 것은 **우리 원칙에 맞는 작성 방식**이지, 시중의 평균 문체가 아니다.
- 다양한 직무·분야를 커버하려면 **Persona 기반 합성**이 통제하기 쉽다.

이 문서는 AI로 Dataset A(Experience)와 Dataset B(Gold Essay SFT)를 만드는 **10단계**를 고정한다.  
원칙: [경험 정리 vs 마스터 자소서](EXPERIENCE_VS_MASTER_ESSAY.md)  
스키마: [데이터 구조 정리](DATA_STRUCTURES.md)

## 왜 합성하는가

| 공개 합격 자소서 | 이 파이프라인 |
|------------------|---------------|
| 사실과 해석이 섞여 있음 | Experience와 Essay를 분리 생성 |
| 없는 수치·성과가 흔함 | Fact 검증 후 Gold 작성 |
| 문항·구조가 제각각 | Q1~Q6 + 5단 두괄식 고정 |
| 직무 편중 (IT 대기업 등) | Persona로 직무·분야 의도적 분산 |
| 품질 필터 없음 | Critic → Rewrite → quality_score ≥ 85만 채택 |

합성 경험은 **허구 인물의 내부적으로 일관된 사실**이다.  
학습 목표는 그 인물을 암기하는 것이 아니라, **주어진 사실만으로 문항별 글을 쓰는 방식**이다.

## 전체 흐름

```
1 Persona
      ↓
2 Experience 초안 (사실 카드, 자소서 문체 금지)
      ↓
3 Experience Fact 검증
      ↓
4 allowed_insights / forbidden_claims
      ↓
5 Question 선정 (Qn + question_type)
      ↓
6 Gold Essay 초안 (5단 구조)
      ↓
7 Critic 검수
      하드 게이트 (Fact / 문항 / 구조 핵심)
            ↓ PASS만
      가중합 quality_score
      ↓
8 Rewrite (게이트 FAIL 중 고칠 수 있는 것만)
      ↓
9 quality_score 확정 (게이트 통과 글만, 85+ → Dataset B)
      ↓
10 JSONL 변환 (experience_id split)
```

한 단계가 FAIL이면 **다음 단계로 넘어가지 않는다.**  
특히 3이 실패한 Experience로는 6을 만들지 않는다.

생성 모델과 검수 모델은 역할을 나눈다.

| 역할 | 담당 | 하면 안 되는 것 |
|------|------|-----------------|
| Generator | Persona, Experience, Insight, Essay, Rewrite | 검수 점수 자기 채점만으로 통과 |
| Critic | 하드 게이트 후 축 점수 | 새 사실 추가, 문장 윤색 |
| Scorer | 게이트 PASS 글의 가중합만 | Gold를 다시 쓰지 않음 |

가능하면 Generator와 Critic은 **다른 모델 또는 다른 시스템 프롬프트**를 쓴다.

---

## 1. Persona 생성

**산출:** `datasets/personas/PER_001.json` (중간 산출, 학습 JSONL에 넣지 않음)

Persona는 경험의 **배경 제약**이다. 자소서 화자가 아니다.

### 필수 필드

| 필드 | 설명 |
|------|------|
| `persona_id` | `PER_001` |
| `target_job` | 지원 희망 직무 (예: 백엔드, 데이터 분석, UX, 생산관리) |
| `industry` | 관심/지원 산업 |
| `career_stage` | 신입 / 전환 / 경력 n년 등 |
| `education_level` | 학력 밴드 (구체 학교명은 placeholder) |
| `strength_axes` | 이 인물이 반복해서 보여줄 역량 축 2~3개 |
| `constraint` | 수치 밀도: `rich` / `partial` / `none` |
| `experience_budget` | 이 인물이 가질 Experience 개수 (권장 3~6) |

### 다양성 할당 (V0부터 강제)

Persona를 뽑을 때 아래를 **한쪽으로 몰지 않는다.**

- 직무: 개발만이 아니라 기획, 디자인, 영업, 생산, 연구, 공공, 서비스 운영 등
- 경력 단계: 신입 / 부트캠프 / 인턴 / 경력 전환
- 수치 밀도: rich / partial / none를 인물 단위로 섞음
- 경험 카테고리: 교내·교외·수상·글로벌·기타가 Persona 집합 전체에서 나오게

### 금지

- 실존 인물·실제 학벌·실제 회사 실명으로 Persona를 채우기 (필요하면 placeholder)
- Persona 소개문을 자소서체로 쓰기
- 한 Persona에 서로 모순되는 직무 목표를 넣기

---

## 2. Persona별 Experience 생성

**산출:** Dataset A 초안 `datasets/experiences/EXP_xxx.json`

한 Persona당 경험 3~6개. **문항이 아니라 사건**이다.

### 생성 규칙

- 앱 경험 카테고리(교내/교외/수상/글로벌/기타) 중 유형을 명시한다. 스펙은 여기서 만들지 않는다.
- `facts`만 채운다. 두괄식 요약, “저는 ~생각합니다” 금지.
- `constraint=none`인 Persona의 경험에는 `evidence`를 비우거나 period/team만 둔다.
- `constraint=rich`여도 모든 경험에 큰 숫자를 넣지 않는다. 인물 안에서도 밀도 차이를 둔다.
- 역할·기간·팀 규모가 Persona 경력 단계와 맞아야 한다. (신입이 50명 팀을 리드하지 않음)

### 경험당 최소 구성

```
facts.project / context / roles / problems / actions / results
duration, team_size (가능하면)
technologies (해당 시)
evidence[]  (없으면 [])
```

`allowed_insights`, `question_types`, Gold 답변은 **이 단계에서 만들지 않는다.**

---

## 3. Experience Fact 검증

**입력:** Experience 초안  
**출력:** PASS / FAIL + 위반 목록

Experience를 Dataset A로 승격하기 전 게이트다.

### 검사 항목

| 검사 | FAIL 조건 |
|------|-----------|
| 내부 일관성 | 역할과 행동이 안 맞음, 기간과 결과 스케일이 비현실적 |
| 수치 출처 | `evidence`에 없는 숫자가 `facts` 문장에 등장 |
| 문체 | 자소서 요약문, 소제목, 입사 비전 |
| 과장 | 신입+글로벌 임팩트, 단독으로 매출 수십억 등 Persona와 불일치 |
| 완결성 | problems/actions/results 중 공란 |
| 금지 사실 | 실존 기업 기밀·실명 학벌 등 (placeholder로 돌릴 수 있으면 수정) |

FAIL이면 Generator가 Experience만 고치고 3을 다시 한다.  
Essay를 고쳐서 통과시키면 안 된다.

PASS한 카드만 `experience_id`를 확정하고 Dataset A로 저장한다.

---

## 4. allowed_insights / forbidden_claims 생성

**입력:** 검증된 Experience  
**출력:** 같은 JSON에 두 배열 채움

Fact와 Interpretation을 **카드에서 이미 분리**해야 Gold가 흔들리지 않는다.

### allowed_insights

- 경험 사실에서 방어 가능하게 이끌어낼 수 있는 해석 2~4개
- 새 사건·새 수치·새 역할 금지
- 문항 답변이 아니라 **한 문장 해석 후보**
- 수준: “데이터가 중요했다”가 아니라, 그 사실이 의미하는 판단 기준

### forbidden_claims

- 이 카드로는 절대 쓰면 안 되는 문장
- 전형: 없는 개선률, 없는 수상, 없는 직함, 팀 성과를 단독 성과로 바꾸는 표현
- Critic이 Essay에서 이 문장·의미를 발견하면 즉시 FAIL

이 단계 후 Dataset A는 스키마상 complete에 가깝다. (`question_types`는 5에서 채움)

---

## 5. Question 생성

**입력:** 완성된 Experience  
**출력:** `question_types[]` + 생성할 (Qn, question_type) 목록

모든 경험에 Q1~Q6을 억지로 붙이지 않는다.  
**그 사실로 답할 수 있는 문항만** 고른다.

### 매핑 (앱 순서)

| Qn | question_type | 이 경험에 붙이는 조건 |
|----|---------------|------------------------|
| Q1 | `직무역량` | 직무 준비·역량으로 읽히는 행동/결과가 있음 |
| Q2 | `성장` | 성격·강점·보완이 행동으로 보임 |
| Q3 | `도전` | 스스로 세운 목표와 끈기가 있음 |
| Q4 | `협업` | 팀·갈등·조율이 있음 |
| Q5 | `실행` | 기존 방식 개선·아이디어 실행이 있음 |
| Q6 | `지원동기` | Dataset R(회사 연결점)이 있을 때만 |
| 확장 | `갈등`/`실패`/`자유` | 필요할 때만. V0는 Q1~Q6 우선 |

경험 하나당 **2~4개 문항**을 목표로 한다.  
같은 경험의 Q3와 Q5는 초점이 달라야 한다 (끈기 vs 개선 실행).

Q6는 Experience만으로 생성하지 않는다. Persona의 `target_job` + Research `connections`가 있을 때만 5→6으로 진행한다.

---

## 6. Gold Essay 생성

**입력:** Experience + 선택된 question_type (+ Q6이면 Research)  
**출력:** assistant 초안

작성 단위는 **문항**이다. Experience를 재서술하면 FAIL이다.

### 필수 구조 (Rule 2)

1. 질문에 대한 전체 답변 요약  
2. 경험 소제목  
3. 인사이트  
4. 경험 전체 설명  
5. 인사이트가 나온 구체적 과정  

인사이트는 `allowed_insights`에서 고르거나, 그와 **같은 사실 위 확장**만 허용한다.  
`forbidden_claims` 및 `evidence`에 없는 수치는 사용 금지.

글자 수는 앱 힌트를 참고하되, V0에서는 구조·사실성이 글자 수보다 우선이다.

Generator 프롬프트에는 Experience 카드 텍스트만 넣고, Critic이 쓸 위반 목록을 미리 알려 주지 않는다. (힌트를 보고 우회 생성하지 않게)

---

## 7. Critic 검수

**입력:** Experience + Question + Gold 초안  
**출력:** 게이트 판정, 항목별 점수, 이슈 목록

Critic은 **먼저 하드 게이트**를 보고, 통과한 글만 가중합으로 품질을 가른다.  
없는 수치를 넣은 글이 구조 점수로 70점을 받는 일을 막기 위함이다.

```
하드 게이트 (PASS / REWRITE / DROP)
        ↓ PASS만
가중합 quality_score (0~100)
        ↓
85+ Dataset B
```

### 하드 게이트 (점수 없음)

아래 중 하나면 **가중합을 계산하지 않는다.**

| 게이트 | FAIL 조건 | 판정 |
|--------|-----------|------|
| Fact | 카드에 없는 수치·역할·수상, `forbidden_claims` 사용 | 고칠 수 있으면 REWRITE, 문항과 경험이 안 맞으면 DROP |
| Question | 선택한 Qn을 답하지 않음 (예: Q4인데 갈등·팀 기여 없음) | DROP (문항 목록에서 제거) 또는 다른 Qn으로 재선정 |
| Structure | 5단 중 핵심 누락 — 요약 / 소제목 / 인사이트 없음 | REWRITE |

게이트 FAIL 글은 quality_score를 부여하지 않고 Dataset B에 넣지 않는다.

Critic은 새 사실을 제안하지 않는다. “이 수치를 넣으라”가 아니라 “이 수치는 카드에 없다”고만 한다.

### 가중합 (게이트 PASS 후에만)

| 축 | 비중 | 감점 예 |
|----|-----:|---------|
| Fact Consistency | 30 | 경미한 모호 표현 (하드 위반은 이미 게이트에서 차단) |
| Insight Quality | 25 | 사실 반복만, 피상적 교훈 |
| Structure Compliance | 15 | 순서가 흐릿함, 과정 단락이 약함 (핵심 누락은 게이트) |
| Evidence Usage | 15 | **핵심 근거가 있는데 하나도 안 씀** |
| Question Relevance | 15 | 문항 초점은 맞지만 약함 (완전 불일치는 게이트) |

```
total = 0.30*Fact + 0.25*Insight + 0.15*Structure + 0.15*Evidence + 0.15*Relevance
```

Structure 비중은 게이트로 핵심 누락을 걸러낸 뒤라 15로 둔다. 그 5는 Insight로 옮긴다.

### Evidence 규칙

- `evidence`가 비어 있으면 Evidence = **100 (만점)**. 숫자를 안 썼다고 깎지 않는다.
- 빈 카드에 새 숫자를 넣으면 **Fact 게이트 FAIL**.
- 근거가 있는 카드는 “모든 숫자를 문장에 박았는가”가 아니라 **핵심 근거를 하나 이상 썼는가**로 본다. 전부 미사용이면 감점.

### 판정 요약

- **DROP:** 경험과 문항이 안 맞음, 또는 rewrite로 고칠 수 없는 Fact 위반 → 5로 돌아가 문항 제거
- **REWRITE:** 구조 보완, 표현, 게이트를 넘을 수 있는 수정 → 8
- **PASS:** 게이트 통과 → 9에서 가중합만 확정

---

## 8. Rewrite

**입력:** Gold 초안 + Critic 이슈  
**출력:** 수정본 → 다시 7

규칙:

- 최대 재시도 **2회** (초안 + rewrite 2 = 검수 3회). 그래도 FAIL이면 DROP.
- Rewrite는 **카드에 있는 사실 범위**에서만 고친다.
- 점수를 맞추려고 새로운 metric을 발명하면 즉시 DROP.

---

## 9. quality_score 부여

**입력:** 하드 게이트 PASS한 Essay  
**출력:** 0~100, Dataset B 메타

게이트를 통과하지 못한 글에는 점수를 매기지 않는다.

```
total = 0.30*Fact + 0.25*Insight + 0.15*Structure + 0.15*Evidence + 0.15*Relevance
```

- **85 이상:** Dataset B에 포함
- **70~84:** 보류 (`datasets/sft/holdout_review.jsonl`) — 사람 검수 후 편입 가능
- **70 미만:** 폐기 또는 문항 DROP

Scorer는 Critic의 축 점수를 가중만 한다. 글을 다시 쓰지 않는다.

---

## 10. JSONL 변환

**입력:** Dataset A + PASS Gold들  
**출력:** Dataset B JSONL → `experience_id` split

`preprocessing.dataset_builder.expand_experience` / `build_sft_row`를 사용한다.

각 행:

```
experience_id
question_type     # Q1~Q6 순서 enum
pii_level
quality_score
messages[system, user, assistant]
```

user 메시지는 Experience 카드 + 앱과 동일한 문항 문구.  
system은 Rule 1~3 고정 프롬프트.

그다음 `split_dataset`으로 train/val/test. **같은 EXP의 여러 문항은 같은 split.**

PII: 합성 데이터라도 실명·학교·회사는 placeholder로 넣고 `pii_level=2`를 기본으로 한다. 원문 매핑은 git에 올리지 않는다.

---

## 중간 산출물 디렉터리 (권장)

```
datasets/
  personas/           # 1 — 학습 제외
  experiences/        # 2~4 — Dataset A
  research/           # Q6용 Dataset R
  sft/
    gold_drafts/      # 6 — 검수 전 (gitignore 가능)
    holdout_review.jsonl
    train.jsonl / val.jsonl / test.jsonl
  pipeline_logs/      # 3,7,9 리포트 (gitignore)
```

로그에는 Persona/Experience/Qn, Critic 이슈, 재시도 횟수, 최종 score를 남긴다.  
나중에 “왜 이 Gold가 들어갔는지”를 추적하기 위함이다.

---

## 프롬프트 역할 고정 (구현 시)

단계마다 시스템 지시를 섞지 않는다.

1. Persona: 배경 카드만. 경험·자소서 금지  
2. Experience: STAR 사실만. 인사이트·문항 금지  
3. Critic-Fact: 일관성·수치·문체만  
4. Insight: 해석 후보 + 금지 주장만  
5. Question: 가능한 Qn 리스트만  
6. Essay: 5단 Gold만  
7. Critic-Essay: 점수와 이슈만  
8. Rewrite: 이슈 수정만  

한 번의 긴 프롬프트로 1~10을 한 번에 시키면 Fact와 Essay가 다시 섞인다. **단계 호출을 강제한다.**

---

## V0 운영 목표

| 항목 | V0 |
|------|-----|
| Persona | 8~12명, 직무 최소 4종 |
| Experience | 인당 3~5개, 전체 30전후 |
| Gold (85+) | 경험당 2~4문항, 전체 80~120행 목표 |
| 수치 밀도 | rich/partial/none 인물이 모두 있게 |
| Q6 | Research가 있는 Persona만, 소수 |

사람이 샘플을 뽑아 Critic이 놓친 과장만 확인하면 된다. 전수 수작업 작성은 하지 않는다.

---

## 자동화 (Ollama)

한 프롬프트로 1~10을 시키지 않는다. 러너가 **단계마다 JSON을 받아 스키마·게이트로 검증**한다.

```bash
ollama pull qwen3:1.7b
# 검수는 가능하면 더 큰 모델
# ollama pull qwen3:4b
python -m goldgen.runner --config configs/goldgen.yaml
python -m goldgen.runner --n-personas 2 --generator qwen3:1.7b --critic qwen3:1.7b
```

설정: [`configs/goldgen.yaml`](../configs/goldgen.yaml)  
코드: [`goldgen/runner.py`](../goldgen/runner.py)

| CLI | 의미 |
|-----|------|
| `--n-personas` | Persona 수 (기본 8) |
| `--generator` | 생성 모델 |
| `--critic` | 검수 모델 (가능하면 generator와 분리) |

V0 기본값: `enable_q6: false` (Research 없이 지원동기 생성 금지).  
직무·수치 밀도(rich/partial/none)·경험 카테고리는 [`goldgen/slots.py`](../goldgen/slots.py)가 라운드로빈으로 강제한다.

산출:

- `datasets/personas/`
- `datasets/experiences/`
- `datasets/sft/train.jsonl` 등 (85+만)
- `datasets/sft/holdout_review.jsonl` (70–84)
- `datasets/pipeline_logs/` (gitignore)
- `datasets/sft/gold_drafts/` (gitignore)

### 로컬 모델 한계

- 1.7B는 JSON 깨짐·사실 창작·Insight 품질이 클라우드보다 낮다. DROP·재시도가 많다.
- 게이트와 스키마가 품질의 본선이다. 85+ 비율을 높게 기대하지 말 것.
- 휴리스틱 문항 게이트(키워드)는 오탐이 있다. Critic JSON이 보조한다.
- 이 자동화는 **합성 Gold**용이다. QLoRA 학습(`sft.train_qlora`)과는 별개다.

---

## 관련 문서·코드

| | |
|--|--|
| 원칙 | [EXPERIENCE_VS_MASTER_ESSAY.md](EXPERIENCE_VS_MASTER_ESSAY.md) |
| 스키마 | [DATA_STRUCTURES.md](DATA_STRUCTURES.md) |
| A→B 변환 | `preprocessing/dataset_builder.py` |
| split | `preprocessing/split_dataset.py` |
| 휴리스틱 평가 | `sft/evaluate.py`, `eval/fact_eval.py` |
| Ollama 합성 | `goldgen/runner.py` |
