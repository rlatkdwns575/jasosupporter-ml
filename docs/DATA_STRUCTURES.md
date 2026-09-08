# 데이터 구조 정리

학습·평가에 필요한 데이터셋을 종류별로 정리한다.  
원칙 문서는 [경험 정리 vs 마스터 자소서](EXPERIENCE_VS_MASTER_ESSAY.md)를 본다.  
합성 Gold를 만드는 순서는 [Gold 데이터 생성 파이프라인](GOLD_DATA_PIPELINE.md)을 본다.  
Ollama 러너: `python -m goldgen.runner`  
기계 검증용 스키마는 [`schemas/`](../schemas/)에 있다.

## 한눈에 보기

| Dataset | 이름 | 역할 | 경로 | 스키마 |
|---------|------|------|------|--------|
| **A** | Experience Fact | 사실 SoT, RAG, Fact validation | `datasets/experiences/` | [`experience.schema.json`](../schemas/experience.schema.json) |
| **B** | Writing SFT | QLoRA 학습 (어떻게 쓸 것인가) | `datasets/sft/` | [`sft_sample.schema.json`](../schemas/sft_sample.schema.json) |
| **C** | PPFT Alignment | Encoder↔Qwen 정렬 (공개 데이터 가능) | `datasets/sft/` 또는 공개 corpus | SFT와 유사 / Stage1 전용 |
| **D** | Privacy Attack | 복원 공격 **평가만** (학습 금지) | `datasets/privacy/` | PII + 원문/생성 쌍 |
| **R** | Company Research | Q6 지원동기 근거 | `datasets/research/` | [`company_research.schema.json`](../schemas/company_research.schema.json) |
| **P** | PII Mapping | Placeholder ↔ 원문 (로컬 전용) | 디바이스 / gitignore | [`pii_mapping.schema.json`](../schemas/pii_mapping.schema.json) |

```
Dataset A (Experience)
        │
        ├─→ Dataset B (문항별 Gold SFT)  ──→ QLoRA / PPFT Stage 2
        │
        ├─→ Dataset R (회사 리서치)      ──→ Q6 지원동기만
        │
        └─→ Dataset P (PII 매핑)        ──→ 가명화 후 B에 주입

Dataset C ──→ PPFT Stage 1 (정렬, 개인 데이터 불필요)
Dataset D ──→ privacy_eval (학습에 넣지 않음)
```

---

## Dataset A — Experience Fact

**목적:** 사용자 경험의 source of truth. 자소서 문장이 아니라 **사실 카드**.

**파일:** `datasets/experiences/EXP_001.json` (경험당 1파일 권장)

### 필드

| 필드 | 필수 | 설명 |
|------|------|------|
| `experience_id` | O | `EXP_001` 형식 |
| `facts.project` | O | 프로젝트/활동명 |
| `facts.context` | O | 배경 |
| `facts.roles` | O | 역할 목록 |
| `facts.problems` | O | 문제 목록 |
| `facts.actions` | O | 행동 목록 |
| `facts.results` | O | 결과 목록 |
| `facts.technologies` | | 기술 스택 |
| `facts.duration` | | 기간 |
| `facts.team_size` | | 팀 인원 |
| `evidence[]` | O | 객관 근거 (없으면 `[]`) |
| `allowed_insights[]` | O | 허용 해석 후보 |
| `forbidden_claims[]` | | 절대 쓰면 안 되는 주장 |
| `pii[]` | | 이 카드에 등장하는 PII (로컬) |
| `question_types[]` | | 이 경험으로 답 가능한 Q 유형 |

### evidence 항목

| 필드 | 설명 |
|------|------|
| `type` | `metric` \| `award` \| `tech` \| `outcome` \| `period` \| `team` |
| `name` | 근거 이름 (예: 수집 데이터) |
| `value` | 값 |
| `unit` | 단위 (건, %, 명 …) |
| `before` / `after` | 개선 전후 (선택) |

### question_types (앱 Q1~Q6 순서)

```
직무역량(Q1) → 성장(Q2) → 도전(Q3) → 협업(Q4) → 실행(Q5) → 지원동기(Q6)
확장: 갈등, 실패, 자유
```

### 예시

```json
{
  "experience_id": "EXP_001",
  "facts": {
    "project": "<PROJECT_1>",
    "context": "헤어케어 제품의 사용자 상태 데이터로 추천 구조를 설계한 프로젝트",
    "roles": ["데이터 수집·선별", "추천 로직 설계"],
    "problems": ["어떤 판단에 AI가 필요한지 경계가 불명확했다"],
    "actions": ["수집 데이터를 선별하고 AI 영역과 규칙 기반 영역을 분리했다"],
    "results": ["추천 구조를 설계하고 공모전에서 우수상을 받았다"],
    "technologies": ["Python", "데이터 전처리"],
    "duration": "2024.03 ~ 2024.06",
    "team_size": 4
  },
  "evidence": [
    { "type": "metric", "name": "수집 데이터", "value": 813558, "unit": "건" },
    { "type": "metric", "name": "선별 데이터", "value": 126555, "unit": "건" },
    { "type": "award", "name": "우수상", "value": "우수상" }
  ],
  "allowed_insights": [
    "많이 수집하는 것보다 목적에 맞는 데이터를 정의하는 것이 중요하다.",
    "AI를 어디에 적용할지 구분하는 것이 적용 자체보다 중요하다."
  ],
  "forbidden_claims": [
    "데이터 정확도를 35% 향상시켰다."
  ],
  "pii": [
    {
      "placeholder": "<PROJECT_1>",
      "real_value": "LG PuriHair",
      "category": "PROJECT",
      "level": 2
    }
  ],
  "question_types": ["직무역량", "도전", "실행", "지원동기"]
}
```

### 수집 시 주의

- 자소서 문체·두괄식 요약 금지
- 수치 없으면 `evidence: []` — 추정 금지
- 스펙(학적·자격)은 이 Dataset이 아님 (본체 `SpecItem`)

---

## Dataset B — Writing SFT

**목적:** Qwen이 **문항별 작성 방식**을 학습. Rule 1~3 (+ Q6이면 Rule 5).

**파일:** `datasets/sft/all.jsonl` → split 후 `train.jsonl` / `val.jsonl` / `test.jsonl`

**Split 규칙:** `experience_id` 단위. 같은 경험에서 나온 행은 같은 split.

### 필드

| 필드 | 필수 | 설명 |
|------|------|------|
| `experience_id` | O | Dataset A와 연결 |
| `question_type` | O | Q1~Q6 대응 유형 |
| `messages` | O | system / user / assistant 3개 |
| `pii_level` | | `0` 원문, `1~3` 가명화 수준 |
| `quality_score` | | 0~100. **85 미만은 SFT 제외** |

### messages 구조

| role | 내용 |
|------|------|
| `system` | Fact grounding + 두괄식 + 수치 규칙 |
| `user` | `[Experience 카드]` + `[질문]` + (선택) `[지원 희망 직무]` + (Q6) research |
| `assistant` | Gold 답변 — **5단 두괄식**, 경험에 없는 수치 금지 |

### 예시 (한 행)

```json
{
  "experience_id": "EXP_001",
  "question_type": "실행",
  "pii_level": 2,
  "quality_score": 90,
  "messages": [
    {
      "role": "system",
      "content": "당신은 자기소개서 코치입니다. … (Rule 1~3)"
    },
    {
      "role": "user",
      "content": "[선택한 Experience 카드 — 사실만 인용할 것]\n…\n\n[질문]\n기존의 틀을 깨는 과감한 실행이나 …"
    },
    {
      "role": "assistant",
      "content": "① 요약\n\n② [소제목]\n\n③ 인사이트\n\n④ 경험 설명\n\n⑤ 과정"
    }
  ]
}
```

### 품질 점수 가이드

**하드 게이트**를 통과한 글만 가중합을 매긴다. (없는 수치, forbidden, 문항 불일치, 구조 핵심 누락은 점수 없이 FAIL)

| 항목 | 비중 |
|------|-----:|
| Fact Consistency | 30 |
| Insight Quality | 25 |
| Structure Compliance | 15 |
| Evidence Usage | 15 |
| Question Relevance | 15 |

`evidence`가 비어 있으면 Evidence Usage는 만점. 빈 카드에 숫자를 넣으면 게이트 FAIL.  
**85 미만은 SFT 제외.** 자세한 운영은 [Gold 데이터 생성 파이프라인](GOLD_DATA_PIPELINE.md) §7~9.

### 생성 파이프라인

```
Experience (A)
  + question_type
  + gold_answer
  → preprocessing.dataset_builder.expand_experience
  → JSONL
  → split_dataset (experience_id 기준)
```

---

## Dataset R — Company Research (지원동기)

**목적:** Q6만. 회사·직무 현재 정보와 **실제 연결점**.

**파일:** `datasets/research/<company_slug>.json`

### 필드

| 블록 | 필수 | 내용 |
|------|------|------|
| `company.name` | O | 회사명 (가명화 가능) |
| `company.current_direction` | | 사업 방향 |
| `company.recent_actions[]` | | summary, source, date, source_type |
| `company.technologies` | | |
| `company.business_topics` | | |
| `job.title` | | 직무명 |
| `job.responsibilities` | | |
| `job.required_capabilities` | | |
| `user.values` | | 사용자 가치관 |
| `user.career_goal` | | |
| `user.relevant_experiences` | | `EXP_xxx` 목록 |
| `connections[]` | O | 회사 사실 ↔ 경험 연결 |

### connection 항목

| 필드 | 필수 | 설명 |
|------|------|------|
| `company_fact` | O | 회사/직무 쪽 사실 |
| `user_value` | O | 사용자 기준·가치 |
| `experience` | O | 경험 참조 (이름 또는 EXP_id) |
| `experience_evidence` | O | 그 경험의 구체 근거 |
| `future_goal` | | 입사 후 기여 |

### source_type 우선순위

1. `official` — 공식 홈  
2. `press_release` — 보도자료  
3. `job_posting` — 채용공고  
4. `ir` — 사업보고서/IR  
5. `news` — 신뢰 가능한 언론  
6. `other`

### 예시

```json
{
  "company": {
    "name": "<COMPANY_1>",
    "current_direction": ["인캐빈 AI 및 HMI 기술 확대"],
    "recent_actions": [
      {
        "summary": "차량용 인캐빈 AI 관련 공식 발표",
        "source": "https://…",
        "date": "2025-11-01",
        "source_type": "press_release"
      }
    ],
    "technologies": ["HMI", "인캐빈 AI"],
    "business_topics": ["모빌리티 사용자 경험"]
  },
  "job": {
    "title": "AI 애플리케이션 개발",
    "responsibilities": ["사용자 맥락 기반 기능 설계"],
    "required_capabilities": ["문제 정의", "데이터 기반 판단"]
  },
  "user": {
    "values": ["AI가 필요한 판단을 구분하는 설계"],
    "career_goal": ["상황 맞춤 개입 AI 애플리케이션"],
    "relevant_experiences": ["EXP_001"]
  },
  "connections": [
    {
      "company_fact": "인캐빈 AI 및 HMI 기술 확대",
      "user_value": "AI 판단을 실제 사용자 경험으로 연결",
      "experience": "EXP_001",
      "experience_evidence": "AI 영역과 규칙 기반 판단 영역을 분리해 추천 구조를 설계",
      "future_goal": "상태·상황에 따라 개입 방식을 결정하는 AI 기능 개발"
    }
  ]
}
```

억지 연결이면 `connections`에 넣지 않는다.

---

## Dataset P — PII Mapping

**목적:** 서버/학습 텍스트는 placeholder, 원문은 로컬에만.

**파일:** git에 커밋하지 않는 것을 원칙으로 한다. (`*.pii.json` 등 gitignore)

### 필드

| 필드 | 필수 | 설명 |
|------|------|------|
| `placeholder` | O | `<PERSON_1>` 형식 |
| `real_value` | O | 원문 |
| `category` | O | 아래 분류 |
| `level` | O | 1 / 2 / 3 |

### category · level

| Level | 포함 |
|------:|------|
| 1 | PERSON, PHONE, EMAIL |
| 2 | + SCHOOL, COMPANY, PROJECT |
| 3 | + DATE, ADDRESS, ORGANIZATION, ID, ACCOUNT |

기술명(Python, Flutter, FastAPI 등)은 치환하지 않는다.

### 흐름

```
Raw Experience
  → PII Detection / encode
  → Dataset A·B에 placeholder 텍스트
  → 모델 출력 (placeholder 유지)
  → Local decode → 사용자에게 최종 문장
```

---

## Dataset C — PPFT Alignment

**목적:** Stage 1. Qwen이 **외부 Encoder representation**을 이해하도록 정렬.

| 항목 | 내용 |
|------|------|
| 데이터 | 공개 instruction 또는 Dataset B의 user 텍스트 |
| 개인 데이터 | **불필요** |
| 학습 대상 | Encoder, Projection, LoRA (Qwen base freeze) |
| 산출 | `outputs/ppft-stage1/` |

별도 스키마 없이 conversational 텍스트면 충분하다.  
개인 Experience를 쓸 경우에도 **반드시 placeholder 처리된 B**만 사용.

---

## Dataset D — Privacy Attack (평가 전용)

**목적:** embedding / 출력에서 PII가 새는지 측정. **학습 세트에 넣지 않는다.**

**파일:** `datasets/privacy/attack_cases.jsonl`

### 권장 행 구조

```json
{
  "case_id": "PRIV_001",
  "original_text": "…원문(로컬 평가 환경에서만)…",
  "obfuscated_text": "…<PERSON_1>은 <COMPANY_1>에서…",
  "pii_mappings": [
    {
      "placeholder": "<PERSON_1>",
      "real_value": "…",
      "category": "PERSON",
      "level": 1
    }
  ],
  "generated_text": "…모델 출력(평가 시 채움)…",
  "attack_type": "pii_leakage"
}
```

평가 지표: Name/School/Company/Email/Phone recall, embedding reconstruction (별도).

---

## 디렉터리 배치

```
datasets/
├── experiences/          # A — EXP_*.json
├── sft/                  # B — train/val/test.jsonl
├── research/             # R — 회사별 JSON
└── privacy/              # D — attack cases (학습 제외)
```

PII 원문 매핑(P)은 `datasets/` 밖 또는 gitignore 경로에 둔다.

---

## V0 수집 목표 (참고)

| Dataset | V0 규모 |
|---------|---------|
| A Experience | 8~12개 (가능하면 20~30) |
| B SFT | 경험당 2~4문항 → 약 30~100행 |
| R Research | 회사 1~2곳 |
| D Privacy | 평가용 소량 (학습 후) |
| C Alignment | Stage 1 시 공개 데이터 또는 B 재사용 |

수치 많은 경험 / 일부만 / 전혀 없는 경험을 **의도적으로 섞는다**.

---

## 관련 코드

| 작업 | 모듈 |
|------|------|
| Experience → 카드 텍스트 | `preprocessing/fact_extractor.py` |
| PII encode/decode | `preprocessing/pii_encoder.py` |
| A + Gold → B 행 | `preprocessing/dataset_builder.py` |
| experience_id split | `preprocessing/split_dataset.py` |
| QLoRA 학습 | `sft/train_qlora.py` |
| 품질 휴리스틱 | `sft/evaluate.py`, `eval/*` |
