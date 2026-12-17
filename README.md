# jasosupporter-ml

[JasoSupporter](https://github.com/rlatkdwns575/JASOSUPPORTER)의 챗봇 가중치 **Jaso-Coach**를 학습하는 저장소입니다.

순서대로 따라 하는 명령은 [학습 가이드](docs/TRAINING_GUIDE.txt)에 있습니다.  
학습이 맞추는 행동과 손실은 [Jaso-Coach 학습 방향](docs/JASO_COACH.md)에 있습니다.

```text
datasets/experiences  →  coach/from_experiences  →  datasets/coach
        ↓
QLoRA, assistant 토큰만 (Qwen/Qwen3-4B)
        ↓
merge → GGUF → 이 PC의 Ollama 태그 4개
```

경험 카드와 코드만 Git에 있습니다. 만든 JSONL, 어댑터, GGUF는 올리지 않습니다.

GPU 없이 데이터와 게이트만 확인할 때:

```bash
python -m coach.from_experiences
python -m coach.build_dataset
python -m coach.behavior_eval
python -m coach.readiness --config configs/jaso_coach_runpod.yaml
```

`ready: True` 이고 행동 검사 실패가 0이면 다음으로 갑니다. NVIDIA GPU가 있는 PC는 `configs/jaso_coach_local.yaml`, 없는 PC는 RunPod에서 `bash runpod/start.sh` 입니다.
