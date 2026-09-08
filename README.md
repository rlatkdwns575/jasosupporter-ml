# jasosupporter-ml

[JasoSupporter](https://github.com/rlatkdwns575/JASOSUPPORTER)용 **로컬 학습 파이프라인**입니다.

합성 Gold 데이터 → QLoRA(SFT) → Ollama 모델 `jaso-coach`까지 만들고, 본체 앱은 그 모델만 호출합니다.  
가중치·GGUF는 이 레포에 넣지 않습니다. 용량과 환경별 경로 때문에 Hugging Face 등으로 따로 배포하면 됩니다.

## 파이프라인

```text
Persona / Experience (Ollama 합성)
        ↓
datasets/experiences + datasets/sft/*.jsonl
        ↓
QLoRA SFT  (Qwen/Qwen3-1.7B)
        ↓
merge → GGUF → ollama create jaso-coach
        ↓
JASOSUPPORTER  (LLM_PROVIDER=ollama)
```

| 산출물 | 레포 포함 |
|--------|-----------|
| Experience 카드 | `datasets/experiences/` |
| SFT Gold (~100 accepted) | `datasets/sft/{train,val,test,all}.jsonl` |
| 학습·병합 설정 | `configs/` |
| Ollama Modelfile | `ollama/` |
| Adapter / merged / GGUF | 로컬 `outputs/` 또는 기기별 경로 (gitignore) |

## 빠른 시작

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GPU가 있으면 [PyTorch](https://pytorch.org/get-started/locally/) 안내대로 CUDA 빌드를 맞추세요.  
Windows에서는 `bitsandbytes`가 requirements에서 빠져 있으므로, GPU면 fp16/bf16 LoRA로 학습합니다.

### 1. (선택) Gold 데이터 추가 생성

이미 `datasets/sft/`에 accepted 샘플 약 100개가 있습니다. 더 만들 때:

```bash
ollama pull qwen3:1.7b
python -m goldgen.runner --config configs/goldgen.yaml --continue --n-personas 4
```

### 2. QLoRA 학습

```bash
# CPU 스모크
python -m sft.train_qlora --config configs/qlora_cpu_smoke.yaml --max-steps 50

# Gold-100 베이스라인 (output_dir은 YAML에서 수정)
python -m sft.train_qlora --config configs/qlora_gold100.yaml
```

### 3. 병합 + Ollama 등록

```bash
python -m sft.merge_lora --adapter <adapter_dir> --out <merged_dir>
# llama.cpp 등으로 GGUF 변환 후:
ollama create jaso-coach -f ollama/Modelfile.merged
```

Qwen3 HF를 Ollama가 직접 import하지 못하는 경우가 있어, **GGUF 변환 후 create**가 기본 경로입니다.

### 4. 본체 연결

`JASOSUPPORTER/backend/.env`:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=jaso-coach
OLLAMA_ALLOWED_MODELS=jaso-coach,qwen3:1.7b
```

### 5. 벤치마크

```bash
python -m eval.benchmark --split test --models qwen3:1.7b,jaso-coach --limit 5 --skip-ppl --skip-bertscore
```

지표·옵션 설명: [docs/EVAL_BENCHMARK.md](docs/EVAL_BENCHMARK.md)

## 문서

- [경험 카드 vs 마스터 자소서](docs/EXPERIENCE_VS_MASTER_ESSAY.md)
- [데이터 구조](docs/DATA_STRUCTURES.md)
- [Gold 데이터 파이프라인](docs/GOLD_DATA_PIPELINE.md)
- [평가 벤치마크](docs/EVAL_BENCHMARK.md)

## 디렉터리 구조

```text
goldgen/         Ollama 기반 Gold 합성
preprocessing/   빌더·스플릿
sft/             QLoRA 학습·병합·평가 헬퍼
eval/            제품 지표 + 표준 메트릭 벤치마크
ppft/            privacy soft-prompt (실험용, 서빙 경로 아님)
schemas/         JSON Schema
configs/         YAML 설정
datasets/        personas, experiences, sft jsonl
ollama/          jaso-coach Modelfile 템플릿
docs/            설계 문서
outputs/         학습 산출물 (gitignore)
reports/         벤치마크 JSON (gitignore)
```

## 참고

- 서빙 경로는 **QLoRA → Ollama만** 사용합니다. `ppft/`는 실험용입니다.
- 대용량 바이너리(`*.gguf`, `*.safetensors`, adapter)는 git에 올리지 않습니다. `.gitignore` 참고.
- 본체 앱: [JASOSUPPORTER](https://github.com/rlatkdwns575/JASOSUPPORTER)
