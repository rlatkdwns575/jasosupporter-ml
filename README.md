# jasosupporter-ml

[JasoSupporter](https://github.com/rlatkdwns575/JASOSUPPORTER)의 챗봇 가중치 **Jaso-Coach**를 학습하는 저장소입니다.

경험 카드에 있는 사실만으로 코치 대화를 만듭니다. 앱이 생성하는 모델은 `qwen3.8:27b` 하나입니다. `jaso-coach`는 코치 이름이고, `jaso-balance`, `jaso-evidence`, `jaso-insight`, `jaso-scan`은 출력 형식입니다. ART 과제는 경험 정리, 자소서, 면접, 채용·지원입니다.

```text
experienceSpec    masterResume    interview    jobApplication
jaso-balance      jaso-evidence   jaso-insight jaso-scan
```

서빙과 평가는 이 PC의 Ollama입니다. RunPod는 학습만 합니다.

```text
datasets/experiences  →  coach/from_experiences  →  datasets/coach
        ↓
QLoRA 설정, assistant 토큰만 (Qwen/Qwen3.8-27B)
        ↓
merge → GGUF → jaso-coach-27b  (어댑터가 생긴 뒤)

앱 경로
  순정 qwen3.8:27b
  → ART 과제·출력 형식 프롬프트
  → 조회 도구 최대 2회
  → /chat/ground  (모든 출력 형식)
```

앱 생성과 평가는 이 PC의 순정 `qwen3.8:27b`다. 이 저장소에는 아직 27B 어댑터가 없고, 앱도 학습 태그를 호출하지 않는다. 학습본이 생기면 `jaso-coach-27b`로 따로 등록한다. `jaso-balance` 등 네 이름은 출력 형식이고, Ollama 태그로 만들지 않는다. 생성이 끝나면 앱은 모든 출력 형식의 답을 FastAPI `/chat/ground`로 선택 카드와 지원 기록에 대조한다.

명령의 세부 순서, SSH, GGUF, 앱 연결, 실패했을 때의 조치는 [학습 가이드](docs/TRAINING_GUIDE.txt)에 있습니다.  
학습이 맞추는 행동과 손실은 [Jaso-Coach 학습 방향](docs/JASO_COACH.md)에 있습니다.  
경험 카드와 자소서 글의 차이는 [경험 정리 vs 마스터 자소서](docs/EXPERIENCE_VS_MASTER_ESSAY.md)에 있습니다.  
답변 평가 방식은 [코치 답변 평가](docs/EVAL_BEFORE_AFTER.md)에 있습니다.

## 저장소에 있는 것

| 포함 | 경로 |
| --- | --- |
| 경험 카드 | `datasets/experiences/` |
| 지원 기록 fixture | `datasets/applications/` |
| 대화 생성·계약·게이트 | `coach/` |
| 로컬 GPU 학습 설정 | `configs/jaso_coach_local.yaml` |
| RunPod 본학습 설정 | `configs/jaso_coach_runpod.yaml` |
| 팟 진입 | `runpod/start.sh` |

JSONL, Hugging Face 베이스, LoRA 어댑터, GGUF는 Git에 없습니다. 아래 명령으로 만듭니다.

본학습 베이스는 `Qwen/Qwen3.8-27B`이고, 24GB GPU 한 장(RTX 4090) 4bit QLoRA 기준입니다. 2 epoch, 시퀀스 4096, 배치 1, gradient accumulation 16입니다. Windows에는 `bitsandbytes`가 없어서 27B bf16 LoRA를 이 PC에서 학습하지 않습니다. GPU가 없거나 Windows이면 데이터 확인까지만 하고 RunPod에서 학습합니다.

## 받기

```bash
git clone https://github.com/rlatkdwns575/jasosupporter-ml.git
cd jasosupporter-ml
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

NVIDIA GPU가 있으면 [PyTorch](https://pytorch.org/get-started/locally/) 안내의 CUDA 빌드로 `torch`를 맞춘 뒤 확인합니다.

```bash
python -c "import torch; print(torch.__version__); print('cuda', torch.cuda.is_available())"
```

`cuda False`이면 아래 데이터 확인까지만 하고 RunPod로 갑니다.

## 데이터와 게이트

저장소 루트, 가상환경이 켜진 상태에서 실행합니다. 이 단계는 GPU가 없어도 됩니다.

```bash
python -m coach.from_experiences
python -m coach.build_dataset
python -m coach.behavior_eval
python -m coach.readiness --config configs/jaso_coach_runpod.yaml
```

기대하는 결과:

```text
runpod ready: True
checked 303 behavior rows, failures 0
ready: True
```

현재 카드와 지원 기록에서는 train 278, val 25, incoming 332입니다. 성공 기준은 `ready: True`와 행동 검사 실패 0입니다. train 200행과 val 20행은 시작 조건이고, 본학습은 경험 ID로 나눈 데이터로 합니다. `ready: False`이거나 행동 검사 실패가 있으면 학습을 시작하지 않습니다. `train_coach`도 게이트 전에는 모델을 받지 않고 종료 코드 2로 끝납니다.

## 로컬 GPU로 학습

27B 본학습은 Windows에서 하지 않습니다. `nvidia-smi`에서 VRAM이 24GB 근처이고 bitsandbytes 4bit QLoRA가 될 때만 로컬 설정을 씁니다. RunPod용 YAML의 출력 경로는 `/workspace`라서 이 PC에서는 쓰지 않습니다.

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force D:\hf-cache
$env:HF_HOME = "D:\hf-cache"
$env:TOKENIZERS_PARALLELISM = "false"
python -m sft.train_coach --config configs/jaso_coach_local.yaml
```

macOS / Linux:

```bash
mkdir -p "$HOME/hf-cache"
export HF_HOME="$HOME/hf-cache"
export TOKENIZERS_PARALLELISM=false
python -m sft.train_coach --config configs/jaso_coach_local.yaml
```

로그에 `CUDA 없음 — CPU float32`가 보이면 멈추고 RunPod로 갑니다. 끝나면 `outputs/jaso-coach/adapter_config.json`이 있어야 합니다.

## RunPod로 학습

1. [RunPod](https://www.runpod.io)에서 RTX 4090 24GB 팟을 엽니다.
2. 템플릿은 Runpod PyTorch, 또는 이미지 `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`을 고릅니다.
3. Container disk와 `/workspace` Volume disk를 각각 80GB 이상으로 두고, SSH를 켭니다. 시작 명령은 비웁니다. `Qwen/Qwen3.8-27B` bf16 가중치가 약 54GB입니다.
4. 팟 안에서 저장소를 받고 학습합니다.

```bash
apt-get update && apt-get install -y git
cd /workspace
git clone https://github.com/rlatkdwns575/jasosupporter-ml.git
cd jasosupporter-ml
export HF_HOME=/workspace/hf-cache
export TOKENIZERS_PARALLELISM=false
python -m pip install --upgrade pip
python -m pip install --no-cache-dir -r requirements-runpod.txt
bash runpod/start.sh
```

`start.sh`가 대화를 다시 만든 다음 `configs/jaso_coach_runpod.yaml`로 학습합니다. 어댑터는 `/workspace/outputs/jaso-coach`에 남습니다. 종료 코드 2면 게이트가 닫힌 것이므로 모델을 받지 않습니다.

경로만 볼 때는 본학습이 아닙니다. Qwen3-1.7B로 2 step만 돕니다.

```bash
CONFIG=configs/jaso_coach_smoke.yaml bash runpod/start.sh
```

학습이 끝나면 팟에서 병합합니다.

```bash
python -m sft.merge_lora \
  --adapter /workspace/outputs/jaso-coach \
  --out /workspace/outputs/jaso-coach-merged
```

병합 결과를 이 PC로 복사한 뒤에 팟을 끕니다. Volume disk는 Terminate하면 지워지므로, 복사 전에는 Stop만 합니다.

## 학습 후

병합한 가중치를 GGUF `Q4_K_M`으로 만드는 명령은 [학습 가이드](docs/TRAINING_GUIDE.txt) 7장에 있습니다. 앱과 평가는 스타일 이름을 모델로 등록하지 않습니다. 지금 생성 모델은 순정 `qwen3.8:27b`이고, 앱 `.env`는 8장에 있습니다. 학습본이 생기면 `jaso-coach-27b`로 따로 등록하고, 그 전에는 앱 호출 이름을 바꾸지 않습니다. 생성 후 근거 검증은 앱의 `/chat/ground`입니다.

```bash
ollama pull qwen3.8:27b
ollama list
```

## 평가

학습을 시작하기 전에 `datasets/coach/test.jsonl`을 최종 비교 세트로 복사해 둔다. 그 문항은 학습에 넣지 않는다. 생성 모델은 순정 `qwen3.8:27b`다. 스타일 이름은 모델 태그로 넣지 않는다.

평가는 FActScore로 사실성, TICK으로 문항 적합성과 인사이트, IFEval 방식의 코드 검사로 구조와 출력 형식을 본다. 세 축을 한 숫자로 합치지 않는다. 결과는 자동 평가 기반이다. 하네스 비교의 새 경로는 앱의 `/chat/ground`이고, 모든 출력 형식에 적용한다. 64건은 실험 설계이고, 아직 모델 평가를 실행하지 않았다. EvalOpt는 사람 선호 데이터가 없어 보류하며, `evalopt/`는 연구 이력으로 남긴다. 절차는 [코치 답변 평가](docs/EVAL_BEFORE_AFTER.md)에 있다. 아직 재지 않은 수치는 적지 않는다. `python -m coach.behavior_eval`은 학습 JSONL 검사이고, 모델 답변 성능이 아니다.

## 디렉터리

```text
coach/            시스템 프롬프트, 카드→대화, 게이트
sft/              QLoRA 학습, assistant 라벨 마스크, 병합
configs/          로컬 / RunPod / 스모크 YAML
datasets/
  experiences/    학습 사실의 원본 카드
  applications/   채용·지원 학습용 지원 기록 fixture
  coach/          생성된 JSONL. Git에는 incoming/.gitkeep 만 있다
runpod/           start.sh, Dockerfile
schemas/          경험 카드와 코치 샘플 스키마
docs/             학습 가이드, 방향, 코치 답변 평가
evalopt/          EvalOpt 연구 이력. 사람 선호 평가를 보류한 상태
outputs/          어댑터와 병합 결과. Git에 올리지 않는다
```
