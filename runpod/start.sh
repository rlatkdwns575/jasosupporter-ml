#!/usr/bin/env bash
# RunPod 학습 진입점. 코드는 이 저장소 루트에 있고, 가중치와 HF 캐시는 /workspace 에 둔다.
set -euo pipefail

cd "$(dirname "$0")/.."

export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

mkdir -p "$HF_HOME" datasets/coach/incoming

if ! python -c "import peft, bitsandbytes, yaml" >/dev/null 2>&1; then
  python -m pip install --no-cache-dir -r requirements-runpod.txt
fi

python -m coach.from_experiences
python -m coach.build_dataset
CONFIG="${CONFIG:-configs/jaso_coach_runpod.yaml}"
echo "Jaso-Coach config: ${CONFIG}"
python -m sft.train_coach --config "$CONFIG" "$@"
