# 벤치마크 / 평가

제품 지표를 메인으로, 일반 LM 지표를 보조로 둔다.

## 우선순위

| 순위 | 지표 | 설명 |
|------|------|------|
| 1 | `gate_pass_rate` | Fact/구조 하드 게이트 통과율 |
| 1 | `fact_score` | 카드에 없는 수치 등 |
| 1 | `structure_score` | 두괄식·소제목·문단 |
| 2 | `evidence_score` | 근거 사용 |
| 3 | BERTScore / ROUGE-L / BLEU | Gold assistant 대비 유사도 (참고) |
| 3 | Perplexity | held-out SFT에 대한 학습 수렴 (참고, 사실성과 무관) |

BLEU·ROUGE만으로 배포를 결정하지 않는다. Fact fail이 늘면 탈락이다.

## 실행

```powershell
cd jasosupporter-ml
pip install rouge-score sacrebleu bert-score

# 스모크 (샘플 소수 + Ollama)
python -m eval.benchmark --split test --models qwen3:1.7b,jaso-coach --limit 3 --skip-ppl

# GTX 1060 등 VRAM 부족 시 CPU 추론
python -m eval.benchmark --split test --models jaso-coach --limit 5 --num-gpu 0 --skip-ppl

# 전체 test + PPL (FT는 병합 HF 경로)
python -m eval.benchmark --split test --models qwen3:1.7b,jaso-coach `
  --ppl-base Qwen/Qwen3-1.7B `
  --ppl-ft E:/jasosupporter-ml-outputs/qlora-merged

# PPL만
python -m eval.benchmark --ppl-only --split test --ppl-max-samples 11
```

기본 Ollama URL: `http://127.0.0.1:11434`  
CUDA PTX 이슈면 `--ollama-url http://127.0.0.1:11435`

## 리포트

- `reports/benchmark_<timestamp>.json`
- `reports/benchmark_latest.json`

## 관련 코드

- `eval/benchmark.py` — 비교 러너
- `eval/metrics_standard.py` — PPL / BLEU / ROUGE / BERTScore
- `eval/fact_eval.py`, `structure_eval.py`, `evidence_eval.py`
- `sft/evaluate.py` — Critic 하드 게이트·가중합
- `backend/eval/` (앱 레포) — fixture·live eval
