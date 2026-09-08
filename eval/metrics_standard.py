"""표준 LM 지표 (보조).

제품 게이트(Fact/Structure)가 메인이다.
PPL / BLEU / ROUGE / BERTScore는 학습 수렴·참조 유사도 참고용.
"""

from __future__ import annotations

import math
import re
from typing import Any


def strip_think(text: str) -> str:
    """Qwen thinking 블록 제거."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    return text.strip()


def corpus_bleu(hypotheses: list[str], references: list[str]) -> float | None:
    try:
        import sacrebleu
    except ImportError:
        return None
    if not hypotheses:
        return None
    refs = [[r] for r in references]
    # sacrebleu expects refs as list of ref lists transposed: [[ref0_all], [ref1_all], ...]
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return float(bleu.score)


def corpus_rouge_l(hypotheses: list[str], references: list[str]) -> float | None:
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return None
    if not hypotheses:
        return None
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    scores = [
        scorer.score(ref, hyp)["rougeL"].fmeasure
        for hyp, ref in zip(hypotheses, references)
    ]
    return float(sum(scores) / max(len(scores), 1) * 100)


def corpus_bertscore(
    hypotheses: list[str],
    references: list[str],
    *,
    model_type: str = "bert-base-multilingual-cased",
    lang: str = "ko",
) -> dict[str, float] | None:
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        return None
    if not hypotheses:
        return None
    # lang ignored when model_type set; keep for API clarity
    _ = lang
    try:
        P, R, F1 = bert_score_fn(
            hypotheses,
            references,
            model_type=model_type,
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 — optional metric
        print(f"[warn] BERTScore skipped: {exc}")
        return None
    return {
        "precision": float(P.mean().item() * 100),
        "recall": float(R.mean().item() * 100),
        "f1": float(F1.mean().item() * 100),
    }


def perplexity_on_chat_jsonl(
    model_id_or_path: str,
    jsonl_path: str,
    *,
    max_samples: int | None = None,
    max_length: int = 2048,
    device: str | None = None,
) -> dict[str, Any]:
    """SFT chat JSONL에 대한 causal LM perplexity.

    messages 전체를 chat template로 펼친 뒤 NLL을 계산한다.
    """
    import json
    from pathlib import Path

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(jsonl_path)
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
        if max_samples is not None and len(rows) >= max_samples:
            break

    if not rows:
        return {"perplexity": None, "n_samples": 0, "error": "empty dataset"}

    tok = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_path,
        trust_remote_code=True,
        dtype=dtype if device == "cuda" else torch.float32,
    )
    model.to(device)
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for row in rows:
            messages = row.get("messages") or []
            text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            enc = tok(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(device)
            if input_ids.size(1) < 2:
                continue
            out = model(input_ids, labels=input_ids)
            # out.loss is mean NLL over tokens
            n_tok = int(input_ids.size(1)) - 1
            total_nll += float(out.loss.item()) * n_tok
            total_tokens += n_tok

    if total_tokens == 0:
        return {"perplexity": None, "n_samples": len(rows), "error": "no tokens"}

    mean_nll = total_nll / total_tokens
    return {
        "perplexity": float(math.exp(mean_nll)),
        "mean_nll": mean_nll,
        "n_tokens": total_tokens,
        "n_samples": len(rows),
        "model": model_id_or_path,
        "device": device,
    }
