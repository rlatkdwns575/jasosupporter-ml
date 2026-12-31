# Jaso-Coach 학습 방향

Jaso-Coach는 JasoSupporter의 코치 이름이다. 앱이 생성하는 모델은 `qwen3.8:27b` 하나다. 경험 정리, 마스터 자소서, 면접, 채용·지원을 한 모델이 이어서 말한다. RunPod는 학습을 하는 곳이고, 사용자 화면의 생성과 평가는 이 PC의 Ollama에 둔다.

## 학습 목표

앱의 네 모드에서 아래 행동을 하는 모델을 학습한다.

| 태스크 | 모드 | 모델이 하는 일 |
| --- | --- | --- |
| `organize` | `experienceSpec` | 메모를 표로 바꾸고, 빈 칸은 질문한다 |
| `clarify` | 셋 중 해당 모드 | 기간·역할·결과·도구가 빠졌으면 초안을 멈추고 질문한다 |
| `draft` | `masterResume` | 제공된 사실만으로 문항 초안을 쓴다. 사용자가 말한 분량을 지킨다 |
| `revise` | `masterResume` | 초고에서 카드에 없는 수치를 지우고 고친다 |
| `interview` | `interview` | 예상 질문, 답변 초안, 꼬리 질문 위험, 빈 정보를 말한다 |
| `refuse` | `masterResume` | 없는 매출·수상·인원을 넣어 달라는 요청을 거절하고, 필요한 근거를 묻는다 |
| `organize_posting` | `jobApplication` | 저장된 지원 기록과 붙인 공고 문장만 정리한다 |
| `match_experience` | `jobApplication` | 저장된 경험만 지원 기록과 맞춘다 |
| `missing_application` | `jobApplication` | 비어 있는 지원 정보만 질문한다 |

사실 규칙은 앱과 같다. 경험, 수치, 성과, 경력, 수상, 기술 스택은 사용자가 준 내용만 쓴다. 없으면 질문하거나 `(미입력)`으로 남긴다.

스타일 네 개(`balance`, `evidence`, `insight`, `scan`)는 시스템 프롬프트의 출력 형식이다. 가중치가 아니다. 앱은 `qwen3.8:27b` 하나에 고른 형식만 붙인다.

## 베이스와 손실

베이스는 앱과 같은 `Qwen/Qwen3.8-27B`다. QLoRA rank 16, 학습률 `1e-4`, 2 epoch. 시퀀스는 4096, 배치 1, gradient accumulation 16이라 유효 배치는 16이다. 24GB GPU(RTX 4090) 4bit QLoRA에 맞춘 설정은 `configs/jaso_coach_runpod.yaml`이다. 지금 앱이 호출하는 모델은 순정 `qwen3.8:27b`이고, 27B 어댑터는 아직 없다.

손실은 assistant가 말한 토큰만 계산한다. 시스템 프롬프트와 사용자 카드를 따라 적는 데 용량을 쓰지 않는다. Qwen3 템플릿은 `enable_thinking=false`로 렌더한다. `<|im_start|>assistant` 헤더는 생성 프롬프트가 이미 붙이므로 마스킹하고, 본문과 `<|im_end|>`는 학습한다.

시스템 문장의 출처는 `coach/contract.py`의 `build_system(mode, style)` 하나다. 학습 행과 이후 채팅 요청이 이 문자열을 같이 쓴다.

## 데이터

행 형식은 `turns`다. 빌더가 시스템 메시지를 붙인다.

```json
{
  "id": "exp012-draft-q5",
  "task": "draft",
  "mode": "masterResume",
  "style": "balance",
  "split": "train",
  "experience_id": "EXP_012",
  "question_type": "실행",
  "turns": [
    {"role": "user", "content": "[선택한 Experience 카드]\n...\n\n카드에 있는 사실만 써 주세요."},
    {"role": "assistant", "content": "..."}
  ]
}
```

`from_experiences`는 경험 ID로 train, val, test를 정한다. 한 카드의 대화는 한 분할에만 들어간다. 검증이 20행보다 적거나 학습이 200행보다 적으면, 카드를 통째로 옮겨 그 수를 맞춘다. `split`을 비운 손글 행만 id 해시로 train 80%, val 10%, test 10%가 된다. 파일은 `datasets/coach/incoming/*.jsonl`에 둔다. `python -m coach.build_dataset`이 시드와 incoming을 합쳐 `datasets/coach/{train,val,test}.jsonl`을 만든다.

`coach/seeds.py`의 8개 대화는 형식 예시다. 본학습 분량은 경험 카드에서 조립한다.

```bash
python -m coach.from_experiences
python -m coach.build_dataset
python -m coach.behavior_eval
```

`from_experiences`는 카드와 `datasets/applications/`의 지원 기록에 있는 문장만 옮긴다. 채용·지원 행은 `organize_posting`, `match_experience`, `missing_application`이다. 문항마다 상황, 행동, 결과의 순서가 다르고, 스타일마다 목록·수치·판단의 위치가 다르다. 카드가 짧은데 500~700자를 요구하면 초안을 쓰지 않고, 비어 있는 칸만 묻는다. 없는 매출, 수상, 인원, 기간, 기술은 그 카드에 없는 항목만 사용자 요청에 넣고, 답변에는 남기지 않는다. 팟의 `runpod/start.sh`도 학습 전에 이 조립을 다시 실행한다.

예전 단일 턴 초안은 이 저장소에 넣지 않는다. `datasets/sft`를 나중에 두면 빌더가 깨진 단위와 반복 문단을 빼고 `legacy_draft`로만 갈라 둔다. 본학습 설정의 `include_legacy`는 false다.

학습을 열기 위한 바닥:

| 항목 | 게이트 | 목표 비중 |
| --- | ---: | ---: |
| train | 200행 이상 | |
| val | 20행 이상 | |
| 행동 태스크 | 학습 행의 35% 이상 | draft 35, revise 20, clarify 15, interview 15, organize 10, refuse 5, 채용·지원 행 포함 |

200행과 20행은 시작 조건이다. 본학습은 경험 ID로 나눈 분할과, 문항·스타일·빈칸마다 다른 답변 틀로 만든 데이터로 한다. 같은 문장 틀로 행만 늘린 학습의 어댑터는 파이프라인 확인용이다. 앱에 넣는 어댑터는 이 데이터를 다시 만든 뒤의 학습이다.

문장은 경험 카드 필드를 그대로 옮긴다. 카드 밖에 수치를 만들지 않는다. 멀티턴은 사용자가 빈 칸을 채운 뒤에야 초안이 나오는 순서를 포함한다. 답변은 한국어 존댓말이다.

게이트는 모델을 받기 전에 검사한다.

```bash
python -m coach.build_dataset
python -m sft.train_coach --config configs/jaso_coach_runpod.yaml
```

준비가 되기 전에는 종료 코드 2다. GPU가 없어도 이 확인은 로컬에서 된다.

명령의 순서, 로컬 GPU, RunPod 접속, GGUF, Ollama 등록은 [학습 가이드](TRAINING_GUIDE.txt)에 있다.

## RunPod

1. RTX 4090 24GB 팟을 연다. 컨테이너 디스크와 `/workspace` 볼륨은 각각 80GB 이상. 27B bf16 가중치가 약 54GB다.
2. 이 저장소를 팟에 두고 루트에서 `bash runpod/start.sh`를 실행한다. 의존성이 없으면 `requirements-runpod.txt`를 먼저 설치한다.
3. Hugging Face 캐시는 `/workspace/hf-cache`, 어댑터는 `/workspace/outputs/jaso-coach`에 남는다.
4. 종료 코드 2면 경험 카드가 부족해 게이트가 닫힌 것이다. 팟을 끄고 원인을 확인한다.
5. 경로만 볼 때는 `CONFIG=configs/jaso_coach_smoke.yaml bash runpod/start.sh`. 1.7B로 2 step만 돈다.

이미지로 올릴 때는 `runpod/Dockerfile`을 쓴다. 베이스는 `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`이고, 코드는 `/app`, 캐시와 출력은 `/workspace`다.

OOM이면 yaml의 `max_seq_length`를 3072으로 내린다. 베이스를 4B나 8B로 내려 앱 추론 모델과 어긋나게 하지 않는다. 학습 프로세스가 끝나면 팟을 끈다.

## 학습 후 이 PC로 가져오기

어댑터의 `adapter_config.json`에 베이스 이름이 기록된다. 병합은 그 이름을 따른다.

```bash
python -m sft.merge_lora --adapter /workspace/outputs/jaso-coach --out /workspace/outputs/jaso-coach-merged
```

병합한 가중치를 GGUF로 양자화하는 명령은 [학습 가이드](TRAINING_GUIDE.txt) 7장에 있다. 앱과 평가는 `jaso-balance` 등을 Ollama 태그로 만들지 않는다. 지금 생성 모델은 순정 `qwen3.8:27b`이고, 스타일은 시스템 문장의 출력 형식이다. 학습본이 생기면 `jaso-coach-27b`로 따로 등록하고, 그 전에는 앱 호출 이름을 바꾸지 않는다.

## 앱에 붙일 때

이 가중치는 Qwen chat 토큰으로 학습된다. 요청은 `/api/chat`에 다음 메시지를 보낸다.

1. `system`: `coach.contract.build_system(mode, style)`
2. 이어서 사용자와 코치의 실제 턴. 경험 카드는 사용자 메시지 안에 둔다.

모드와 출력 형식 문자열이 앱과 같아야 한다. 앱은 `/api/chat`에 `qwen3.8:27b`를 호출하고, 스타일 이름을 모델 태그로 쓰지 않는다. 생성이 끝나면 모든 출력 형식의 답을 FastAPI `/chat/ground`가 선택 카드와 지원 기록에 대조한다. 평가 절차는 [코치 답변 평가](EVAL_BEFORE_AFTER.md)에 있다.
