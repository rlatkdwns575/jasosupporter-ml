"""Base vs fine-tuned coach 벤치마크.

제품 지표(Fact / Structure / Evidence / hard gate)를 메인으로 두고,
Gold 대비 BLEU·ROUGE-L·BERTScore와 (선택) Perplexity를 보조로 측정한다.

사용:
  cd jasosupporter-ml
  python -m eval.benchmark --split test --models qwen3:1.7b,jaso-coach --limit 5
  python -m eval.benchmark --split val,test --skip-ppl
  python -m eval.benchmark --split test --ppl-only --ppl-base Qwen/Qwen3-1.7B \\
      --ppl-ft E:/jasosupporter-ml-outputs/qlora-merged
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evidence_eval import evaluate_evidence
from eval.fact_eval import evaluate_facts
from eval.metrics_standard import (
    corpus_bertscore,
    corpus_bleu,
    corpus_rouge_l,
    perplexity_on_chat_jsonl,
    strip_think,
)
from eval.structure_eval import evaluate_structure
from goldgen.ollama_client import OllamaClient, OllamaError
from sft.evaluate import evaluate_response

EXPERIENCES_DIR = ROOT / "datasets" / "experiences"
SFT_DIR = ROOT / "datasets" / "sft"
REPORTS_DIR = ROOT / "reports"


@dataclass
class SampleResult:
    model: str
    sample_id: str
    experience_id: str
    question_type: str
    gate_passed: bool
    gate_reasons: list[str] = field(default_factory=list)
    fact_score: float = 0.0
    structure_score: float = 0.0
    evidence_score: float = 0.0
    critic_total: float | None = None
    response_length: int = 0
    error: str | None = None


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
        if limit is not None and len(rows) >= limit:
            break
    return rows


def _load_experience(experience_id: str) -> dict[str, Any] | None:
    path = EXPERIENCES_DIR / f"{experience_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _prompt_messages(row: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    messages = row.get("messages") or []
    prompt = [m for m in messages if m.get("role") in ("system", "user")]
    gold = ""
    for m in messages:
        if m.get("role") == "assistant":
            gold = str(m.get("content") or "")
            break
    return prompt, gold


def _gen_options(num_gpu: int | None) -> dict[str, Any]:
    opts: dict[str, Any] = {"temperature": 0.3, "num_ctx": 4096}
    if num_gpu is not None:
        opts["num_gpu"] = num_gpu
    return opts


def evaluate_generation(
    *,
    model: str,
    row: dict[str, Any],
    experience: dict[str, Any],
    response: str,
) -> SampleResult:
    qtype = str(row.get("question_type") or "")
    exp_id = str(row.get("experience_id") or "")
    sample_id = f"{exp_id}:{qtype}"
    cleaned = strip_think(response)

    fact = evaluate_facts(experience, cleaned)
    structure = evaluate_structure(cleaned)
    evidence = evaluate_evidence(experience, cleaned)
    critic = evaluate_response(experience, cleaned, question_type=qtype)

    return SampleResult(
        model=model,
        sample_id=sample_id,
        experience_id=exp_id,
        question_type=qtype,
        gate_passed=critic.gate_passed,
        gate_reasons=list(critic.gate_reasons),
        fact_score=fact.score,
        structure_score=structure.score,
        evidence_score=evidence.score,
        critic_total=critic.total,
        response_length=len(cleaned),
    )


def _mean(vals: list[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def aggregate_model(
    results: list[SampleResult],
    hypotheses: list[str],
    references: list[str],
    *,
    skip_bertscore: bool = False,
) -> dict[str, Any]:
    ok = [r for r in results if not r.error]
    n = len(ok)
    gate_pass = sum(1 for r in ok if r.gate_passed)
    out: dict[str, Any] = {
        "n_samples": n,
        "n_errors": sum(1 for r in results if r.error),
        "gate_pass_rate": (gate_pass / n) if n else None,
        "fact_score": _mean([r.fact_score for r in ok]),
        "structure_score": _mean([r.structure_score for r in ok]),
        "evidence_score": _mean([r.evidence_score for r in ok]),
        "critic_total": _mean([r.critic_total for r in ok if r.critic_total is not None]),
        "avg_length": _mean([float(r.response_length) for r in ok]),
    }
    if hypotheses and references and len(hypotheses) == len(references):
        out["bleu"] = corpus_bleu(hypotheses, references)
        out["rouge_l"] = corpus_rouge_l(hypotheses, references)
        out["bertscore"] = None if skip_bertscore else corpus_bertscore(hypotheses, references)
    else:
        out["bleu"] = None
        out["rouge_l"] = None
        out["bertscore"] = None
    return out


def run_generation_bench(
    *,
    splits: list[str],
    models: list[str],
    ollama_url: str,
    timeout_sec: int,
    limit: int | None,
    num_gpu: int | None,
    skip_bertscore: bool = False,
) -> tuple[list[SampleResult], dict[str, dict[str, Any]], dict[str, list[str]], dict[str, list[str]]]:
    client = OllamaClient(base_url=ollama_url, timeout_sec=timeout_sec)
    all_results: list[SampleResult] = []
    hyps: dict[str, list[str]] = defaultdict(list)
    refs: dict[str, list[str]] = defaultdict(list)

    rows: list[dict[str, Any]] = []
    for split in splits:
        path = SFT_DIR / f"{split}.jsonl"
        if not path.exists():
            print(f"[warn] missing {path}")
            continue
        split_rows = _load_jsonl(path, limit=limit)
        for r in split_rows:
            r["_split"] = split
        rows.extend(split_rows)

    print(f"Loaded {len(rows)} samples from {','.join(splits)}")
    opts = _gen_options(num_gpu)

    for model in models:
        print(f"\n=== generate model={model} ===")
        for i, row in enumerate(rows, 1):
            exp_id = str(row.get("experience_id") or "")
            qtype = str(row.get("question_type") or "")
            sample_id = f"{exp_id}:{qtype}"
            experience = _load_experience(exp_id)
            prompt, gold = _prompt_messages(row)
            if experience is None:
                all_results.append(
                    SampleResult(
                        model=model,
                        sample_id=sample_id,
                        experience_id=exp_id,
                        question_type=qtype,
                        gate_passed=False,
                        error=f"experience not found: {exp_id}",
                    )
                )
                continue
            if not prompt:
                all_results.append(
                    SampleResult(
                        model=model,
                        sample_id=sample_id,
                        experience_id=exp_id,
                        question_type=qtype,
                        gate_passed=False,
                        error="empty prompt messages",
                    )
                )
                continue
            try:
                print(f"  [{i}/{len(rows)}] {sample_id} …", flush=True)
                raw = client.chat_text(model, prompt, options=opts)
                cleaned = strip_think(raw)
                result = evaluate_generation(
                    model=model, row=row, experience=experience, response=cleaned
                )
                all_results.append(result)
                if gold.strip() and cleaned.strip():
                    hyps[model].append(cleaned)
                    refs[model].append(gold)
            except OllamaError as exc:
                all_results.append(
                    SampleResult(
                        model=model,
                        sample_id=sample_id,
                        experience_id=exp_id,
                        question_type=qtype,
                        gate_passed=False,
                        error=str(exc),
                    )
                )
                print(f"    error: {exc}")

    summary: dict[str, dict[str, Any]] = {}
    for model in models:
        model_results = [r for r in all_results if r.model == model]
        summary[model] = aggregate_model(
            model_results, hyps[model], refs[model], skip_bertscore=skip_bertscore
        )
    return all_results, summary, hyps, refs


def main() -> int:
    parser = argparse.ArgumentParser(description="JasoSupporter LLM benchmark")
    parser.add_argument(
        "--split",
        default="test",
        help="Comma-separated: train,val,test (default: test)",
    )
    parser.add_argument(
        "--models",
        default="qwen3:1.7b,jaso-coach",
        help="Comma-separated Ollama model names",
    )
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout-sec", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None, help="Max samples per split")
    parser.add_argument(
        "--num-gpu",
        type=int,
        default=None,
        help="Ollama num_gpu (0=CPU). Default: server default",
    )
    parser.add_argument("--skip-gen", action="store_true", help="Skip Ollama generation")
    parser.add_argument("--skip-ppl", action="store_true", help="Skip perplexity")
    parser.add_argument("--skip-bertscore", action="store_true", help="Skip BERTScore (heavy download)")
    parser.add_argument("--ppl-only", action="store_true", help="Only compute perplexity")
    parser.add_argument("--ppl-base", default="Qwen/Qwen3-1.7B")
    parser.add_argument(
        "--ppl-ft",
        default="E:/jasosupporter-ml-outputs/qlora-merged",
        help="HF merged FT path for PPL",
    )
    parser.add_argument("--ppl-max-samples", type=int, default=None)
    parser.add_argument(
        "--out",
        default=None,
        help="Report JSON path (default: reports/benchmark_<ts>.json)",
    )
    args = parser.parse_args()

    splits = [s.strip() for s in args.split.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = Path(args.out) if args.out else REPORTS_DIR / f"benchmark_{ts}.json"

    report: dict[str, Any] = {
        "created_at": ts,
        "splits": splits,
        "models": models,
        "ollama_url": args.ollama_url,
        "limit": args.limit,
        "summary": {},
        "perplexity": {},
        "details": [],
        "notes": [
            "Primary: gate_pass_rate, fact_score, structure_score, evidence_score",
            "Secondary: bleu, rouge_l, bertscore (vs Gold assistant)",
            "PPL: lower is better on held-out chat JSONL; not a fact metric",
        ],
    }

    if not args.ppl_only and not args.skip_gen:
        results, summary, _, _ = run_generation_bench(
            splits=splits,
            models=models,
            ollama_url=args.ollama_url,
            timeout_sec=args.timeout_sec,
            limit=args.limit,
            num_gpu=args.num_gpu,
            skip_bertscore=args.skip_bertscore,
        )
        report["summary"] = summary
        report["details"] = [asdict(r) for r in results]
        print("\n=== generation summary ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not args.skip_ppl:
        # Use first split file for PPL (prefer test)
        ppl_split = "test" if "test" in splits else splits[0]
        ppl_path = SFT_DIR / f"{ppl_split}.jsonl"
        ppl_limit = args.ppl_max_samples if args.ppl_max_samples is not None else args.limit
        print(f"\n=== perplexity on {ppl_path.name} ===")
        for label, model_path in (("base", args.ppl_base), ("ft", args.ppl_ft)):
            path = Path(model_path)
            if label == "ft" and not path.exists() and not str(model_path).startswith("Qwen"):
                print(f"[skip] PPL {label}: path missing {model_path}")
                report["perplexity"][label] = {"error": f"missing {model_path}"}
                continue
            try:
                print(f"  computing PPL ({label}) {model_path} …", flush=True)
                report["perplexity"][label] = perplexity_on_chat_jsonl(
                    model_path,
                    str(ppl_path),
                    max_samples=ppl_limit,
                )
                print(f"  {label}: {report['perplexity'][label]}")
            except Exception as exc:  # noqa: BLE001 — report and continue
                report["perplexity"][label] = {"error": str(exc)}
                print(f"  {label} error: {exc}")

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # also write latest pointer
    latest = REPORTS_DIR / "benchmark_latest.json"
    latest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport saved to {out_path}")
    print(f"Also wrote {latest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
