# jasosupporter-ml

JasoSupporter??**ë¡œì»¬** ?™ìŠµ ?Œì´?„ë¼?¸ì…?ˆë‹¤.  
ë³¸ì²´ [JASOSUPPORTER](https://github.com/rlatkdwns575/JASOSUPPORTER)?€ ë¶„ë¦¬???ˆí¬?´ë©°, ?°ì¶œë¬¼ì? Ollama ëª¨ë¸ **`jaso-coach`** ë¡?ë³¸ì²´???°ê²°?©ë‹ˆ??

## ?„ë¡œ?íŠ¸ ê°œìš”

```text
Persona/Experience Gold (Ollama ?©ì„±)
  ??Dataset A (experiences) + Dataset B (SFT JSONL)
  ??QLoRA SFT (Qwen3-1.7B)
  ??ollama create jaso-coach
  ??JASOSUPPORTER FastAPI (LLM_PROVIDER=ollama)
```

| ?°ì¶œ | ê²½ë¡œ |
|------|------|
| Experience ì¹´ë“œ | `datasets/experiences/` |
| SFT Gold | `datasets/sft/train.jsonl` ??|
| QLoRA adapter | `E:/jasosupporter-ml-outputs/qlora-baseline/` (?ëŠ” `outputs/`) |
| Merged HF | `E:/jasosupporter-ml-outputs/qlora-merged/` |
| GGUF (Ollama) | `E:/jasosupporter-ml-outputs/jaso-coach-q8_0.gguf` ??`ollama/Modelfile.merged` |

PPFT(privacy soft-prompt) ì½”ë“œ??`ppft/`???ˆìœ¼?? **?„ì¬ ?œë¹™ ê²½ë¡œ??QLoRA ??Ollama** ?…ë‹ˆ??

## ?¤ê³„ ë¬¸ì„œ

- [ê²½í—˜ ?•ë¦¬ vs ë§ˆìŠ¤???ì†Œ??(docs/EXPERIENCE_VS_MASTER_ESSAY.md)
- [?°ì´??êµ¬ì¡°](docs/DATA_STRUCTURES.md)
- [Gold ?°ì´???Œì´?„ë¼??(docs/GOLD_DATA_PIPELINE.md)

## ?¤ì¹˜

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

CUDA GPUê°€ ?ˆìœ¼ë©?[pytorch.org](https://pytorch.org/get-started/locally/) ?ˆë‚´?€ë¡?torchë¥?ë§ì¶”?¸ìš”.  
Windows?ì„œ??`bitsandbytes`ê°€ ê¸°ë³¸ requirements?ì„œ ?œì™¸?˜ë?ë¡? GPUê°€ ?ˆìœ¼ë©?fp16/bf16 LoRAë¡??™ìŠµ?©ë‹ˆ??

## 1) Gold ?©ì„± (? íƒ, ?°ì´??ì¶”ê?)

```bash
ollama pull qwen3:1.7b
python -m goldgen.runner --config configs/goldgen.yaml --continue --n-personas 4
```

## 2) QLoRA ?™ìŠµ

```bash
# GPU ê¶Œì¥. Windows CPU ?¤ëª¨??
python -m sft.train_qlora --config configs/qlora_cpu_smoke.yaml --max-steps 50
# ?•ì‹:
python -m sft.train_qlora --config configs/qlora_gold100.yaml
# ??E:/jasosupporter-ml-outputs/qlora-baseline/

python -m sft.merge_lora --adapter E:/jasosupporter-ml-outputs/qlora-baseline --out E:/jasosupporter-ml-outputs/qlora-merged

# HF safetensors??Ollamaê°€ Qwen3ë¥?ì§ì ‘ import ëª?????GGUF ë³€????create
# (llama.cpp convert_hf_to_gguf.py --outtype q8_0)
#   ollama create jaso-coach -f ollama/Modelfile.merged
```

## 3) ?´ëŒ‘??ë³‘í•© (? íƒ, Ollama ADAPTER ë¶ˆê? ??

?”ìŠ¤?¬ê? ì¶©ë¶„????(ë³‘í•©ë³?~3.5GB + Ollama ë³µì‚¬ ?¬ìœ ):

```bash
# TEMPë¥??¬ìœ  ?”ìŠ¤?¬ì— ?ëŠ” ê²ƒì„ ê¶Œì¥
python -m sft.merge_lora --out E:/jasosupporter-ml-outputs/qlora-merged
# OLLAMA_MODELS ???¬ìœ  ?”ìŠ¤?¬ì— ?ê³ 
#   ollama create jaso-coach -f ollama/Modelfile.merged
```

ê³µê°„??ë¶€ì¡±í•˜ë©?`ollama/Modelfile`(ë² ì´??+ SYSTEM)?¼ë¡œ create ???? ë³‘í•©ë³¸ì? ?˜ì¤‘??import ?˜ì„¸??

## 4) Ollama ëª¨ë¸ ?ì„±

```bash
ollama pull qwen3:1.7b
cd ollama
ollama create jaso-coach -f Modelfile
ollama run jaso-coach
```

## 5) ë³¸ì²´ ?°ë™

`JASOSUPPORTER/backend/.env`:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
# CUDA PTX ?¤ë¥˜ ?? OLLAMA_HOST=127.0.0.1:11435 ë¡?serve ??URL??11435ë¡?
OLLAMA_MODEL=jaso-coach
OLLAMA_ALLOWED_MODELS=jaso-coach,qwen3:1.7b
```

?´í›„ FastAPIÂ·Flutter??Google API ?†ì´ ë¡œì»¬ ì½”ì¹˜ë¥??¬ìš©?©ë‹ˆ??

## 6) ë²¤ì¹˜ë§ˆí¬

?œí’ˆ ì§€??Fact/Structure/ê²Œì´?? + ë³´ì¡°(PPL/BLEU/ROUGE/BERTScore):

```bash
python -m eval.benchmark --split test --models qwen3:1.7b,jaso-coach --limit 5 --skip-ppl
```

?ì„¸???´ì„Â·?µì…˜: [docs/EVAL_BENCHMARK.md](docs/EVAL_BENCHMARK.md)

## êµ¬ì¡°

```text
docs/             ?¤ê³„ ?ì¹™, ?°ì´??êµ¬ì¡°, Gold ?Œì´?„ë¼??
goldgen/          Ollama 10?¨ê³„ Gold ?©ì„±
schemas/          JSON Schema
preprocessing/    fact_extractor, dataset_builder, split
datasets/         experiences, sft, ??
sft/              QLoRA ?™ìŠµÂ·?´ë¦¬?¤í‹± ?‰ê?
ppft/             PPFT (?„ì†)
eval/             fact/structure/evidence/privacy + benchmark
configs/          YAML
ollama/           Modelfile ??jaso-coach
outputs/          ?™ìŠµ ?°ì¶œ (gitignore)
reports/          ë²¤ì¹˜ë§ˆí¬ JSON (gitignore ê¶Œì¥)
```
