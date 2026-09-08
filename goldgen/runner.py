"""Run the 10-step Gold pipeline with local Ollama.

  python -m goldgen.runner --config configs/goldgen.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from goldgen.ollama_client import OllamaClient, OllamaError
from goldgen.slots import slot_for_index
from goldgen.steps import (
    StepError,
    critic_scores,
    generate_essay,
    generate_experience,
    generate_insights,
    generate_persona,
    rewrite_essay,
    select_questions,
)
from preprocessing.dataset_builder import QUESTION_TEMPLATES, build_sft_row
from preprocessing.split_dataset import split_by_experience, write_splits
from sft.evaluate import evaluate_response

EXPERIENCE_SCHEMA_PATH = ROOT / "schemas" / "experience.schema.json"


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _log_append(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def _validate_experience(experience: dict[str, Any]) -> list[str]:
    schema = json.loads(EXPERIENCE_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    return [e.message for e in validator.iter_errors(experience)]


def _max_numbered(dir_path: Path, prefix: str) -> int:
    best = 0
    if not dir_path.exists():
        return 0
    for path in dir_path.glob(f"{prefix}_*.json"):
        try:
            best = max(best, int(path.stem.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return best


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _row_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("experience_id") or ""), str(row.get("question_type") or ""))


def _merge_rows(existing: list[dict[str, Any]], new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {_row_key(r): r for r in existing}
    for row in new_rows:
        by_key[_row_key(row)] = row
    return list(by_key.values())


def _write_sft_outputs(
    sft_dir: Path,
    prev_accepted: list[dict[str, Any]],
    accepted: list[dict[str, Any]],
    prev_holdout: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int] | None]:
    sft_dir.mkdir(parents=True, exist_ok=True)
    merged_accepted = _merge_rows(prev_accepted, accepted)
    accepted_keys = {_row_key(r) for r in merged_accepted}
    merged_holdout = [
        r for r in _merge_rows(prev_holdout, holdout) if _row_key(r) not in accepted_keys
    ]
    holdout_path = sft_dir / "holdout_review.jsonl"
    with holdout_path.open("w", encoding="utf-8") as handle:
        for row in merged_holdout:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = None
    if merged_accepted:
        splits = split_by_experience(merged_accepted)
        counts = write_splits(splits, sft_dir)
        all_path = sft_dir / "all.jsonl"
        with all_path.open("w", encoding="utf-8") as handle:
            for row in merged_accepted:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return merged_accepted, merged_holdout, counts


def run(cfg: dict[str, Any]) -> int:
    out = cfg.get("output") or {}
    personas_dir = ROOT / out.get("personas", "datasets/personas")
    experiences_dir = ROOT / out.get("experiences", "datasets/experiences")
    sft_dir = ROOT / out.get("sft", "datasets/sft")
    logs_dir = ROOT / out.get("logs", "datasets/pipeline_logs")
    drafts_dir = sft_dir / "gold_drafts"

    n_personas = int(cfg.get("n_personas", 8))
    exp_n = int(cfg.get("experiences_per_persona", 3))
    q_n = int(cfg.get("questions_per_experience", 2))
    enable_q6 = bool(cfg.get("enable_q6", False))
    pii_level = int(cfg.get("pii_level", 2))
    accept = float(cfg.get("quality_accept", 85))
    holdout_cut = float(cfg.get("quality_holdout", 70))
    max_rewrites = int(cfg.get("max_rewrites", 2))
    continue_disk = bool(cfg.get("continue_from_disk"))
    if cfg.get("start_persona") is None:
        start_persona = _max_numbered(personas_dir, "PER") if continue_disk else 0
    else:
        start_persona = int(cfg.get("start_persona") or 0)

    client = OllamaClient(
        base_url=str(cfg.get("ollama_base_url", "http://127.0.0.1:11434")),
        timeout_sec=int(cfg.get("timeout_sec", 180)),
        json_retries=int(cfg.get("json_retries", 2)),
    )
    generator = str(cfg.get("generator_model", "qwen3:1.7b"))
    critic = str(cfg.get("critic_model", generator))

    log_path = logs_dir / f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    prev_accepted = _load_jsonl(sft_dir / "all.jsonl")
    prev_holdout = _load_jsonl(sft_dir / "holdout_review.jsonl")
    accepted: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []
    # Avoid overwriting existing EXP_*.json unless this is a fresh run from empty dirs.
    exp_counter = _max_numbered(experiences_dir, "EXP")

    jobs_preview = [slot_for_index(start_persona + i, exp_n).target_job for i in range(n_personas)]
    print(f"Ollama {client.base_url} generator={generator} critic={critic}")
    print(
        f"personas={n_personas} start=PER_{start_persona + 1:03d} "
        f"exp/persona={exp_n} q/exp={q_n} enable_q6={enable_q6}"
    )
    print(f"jobs: {', '.join(jobs_preview)}")
    if prev_accepted:
        print(f"merge existing accepted={len(prev_accepted)} holdout={len(prev_holdout)}")

    for p_i in range(start_persona, start_persona + n_personas):
        slot = slot_for_index(p_i, exp_n)
        persona_id = f"PER_{p_i + 1:03d}"
        try:
            persona = generate_persona(client, generator, persona_id, slot)
        except (StepError, OllamaError) as exc:
            _log_append(log_path, {"step": 1, "persona_id": persona_id, "error": str(exc)})
            print(f"[skip] persona {persona_id}: {exc}")
            continue
        _dump(personas_dir / f"{persona_id}.json", persona)
        _log_append(
            log_path,
            {
                "step": 1,
                "persona_id": persona_id,
                "ok": True,
                "slot": slot.constraint,
                "target_job": slot.target_job,
            },
        )
        print(f"[start] {persona_id} {slot.target_job} ({slot.industry}, {slot.constraint})")

        for e_i, category in enumerate(slot.categories):
            exp_counter += 1
            exp_id = f"EXP_{exp_counter:03d}"
            try:
                experience = generate_experience(
                    client, generator, exp_id, persona, category, slot.constraint
                )
            except (StepError, OllamaError) as exc:
                _log_append(log_path, {"step": 2, "experience_id": exp_id, "error": str(exc)})
                print(f"[skip] experience {exp_id}: {exc}")
                continue

            try:
                extra = generate_insights(client, generator, experience)
            except (StepError, OllamaError) as exc:
                _log_append(log_path, {"step": 4, "experience_id": exp_id, "error": str(exc)})
                print(f"[skip] insights {exp_id}: {exc}")
                continue
            experience["allowed_insights"] = extra["allowed_insights"]
            experience["forbidden_claims"] = extra.get("forbidden_claims") or []
            experience.setdefault("pii", [])

            qtypes = select_questions(
                client, generator, experience, enable_q6=enable_q6, limit=q_n
            )
            experience["question_types"] = qtypes
            schema_errors = _validate_experience(experience)
            if schema_errors:
                _log_append(
                    log_path,
                    {"step": 3, "experience_id": exp_id, "schema_errors": schema_errors[:5]},
                )
                print(f"[skip] schema {exp_id}: {schema_errors[0]}")
                continue
            _dump(experiences_dir / f"{exp_id}.json", experience)
            _log_append(log_path, {"step": "3-5", "experience_id": exp_id, "question_types": qtypes})

            gold_for_exp: dict[str, str] = {}
            scores_for_exp: dict[str, float] = {}

            for qtype in qtypes:
                qtext = QUESTION_TEMPLATES[qtype]
                try:
                    essay = generate_essay(
                        client, generator, experience, qtype, qtext, persona["target_job"]
                    )
                except (StepError, OllamaError) as exc:
                    _log_append(log_path, {"step": 6, "experience_id": exp_id, "q": qtype, "error": str(exc)})
                    print(f"[skip] essay {exp_id}/{qtype}: {exc}")
                    continue
                _dump(drafts_dir / f"{exp_id}_{qtype}.json", {"essay": essay})

                eval_result = None
                for attempt in range(max_rewrites + 1):
                    eval_result = evaluate_response(experience, essay, qtype)
                    if eval_result.gate_passed:
                        break
                    if attempt >= max_rewrites:
                        break
                    try:
                        essay = rewrite_essay(
                            client,
                            generator,
                            experience,
                            qtype,
                            essay,
                            eval_result.gate_reasons,
                        )
                    except (StepError, OllamaError) as exc:
                        _log_append(
                            log_path,
                            {"step": 8, "experience_id": exp_id, "q": qtype, "error": str(exc)},
                        )
                        break

                if eval_result is None or not eval_result.gate_passed:
                    reasons = eval_result.gate_reasons if eval_result else ["no eval"]
                    _log_append(
                        log_path,
                        {
                            "step": 7,
                            "experience_id": exp_id,
                            "q": qtype,
                            "gate": "FAIL",
                            "reasons": reasons,
                        },
                    )
                    print(f"[skip] gate {exp_id}/{qtype}: {reasons[0]}")
                    continue

                try:
                    critic = critic_scores(client, critic, experience, qtype, essay)
                    insight = float(critic["insight_quality"])
                    relevance = float(critic["question_relevance"])
                except (StepError, OllamaError, KeyError, TypeError, ValueError) as exc:
                    _log_append(log_path, {"step": 7, "experience_id": exp_id, "q": qtype, "critic_error": str(exc)})
                    insight, relevance = 70.0, 70.0

                scored = evaluate_response(
                    experience,
                    essay,
                    qtype,
                    insight_quality=insight,
                    question_relevance=relevance,
                )
                if not scored.gate_passed or scored.total is None:
                    _log_append(
                        log_path,
                        {"step": 9, "experience_id": exp_id, "q": qtype, "gate": "FAIL"},
                    )
                    continue

                total = float(scored.total)
                row = build_sft_row(
                    experience,
                    qtype,
                    essay,
                    job_title=str(persona.get("target_job") or ""),
                    quality_score=total,
                    pii_level=pii_level,
                )
                _log_append(
                    log_path,
                    {
                        "step": 9,
                        "experience_id": exp_id,
                        "q": qtype,
                        "score": total,
                        "insight": insight,
                        "relevance": relevance,
                    },
                )
                if total >= accept:
                    gold_for_exp[qtype] = essay
                    scores_for_exp[qtype] = total
                    accepted.append(row)
                elif total >= holdout_cut:
                    holdout.append(row)

            if gold_for_exp:
                # keep experience file with types that passed
                experience["question_types"] = list(gold_for_exp.keys())
                _dump(experiences_dir / f"{exp_id}.json", experience)

        print(
            f"[done] {persona_id} {slot.target_job} "
            f"+accepted={len(accepted)} +holdout={len(holdout)}"
        )
        # Crash-safe: flush after each persona so timeouts don't lose the batch.
        merged_now, _, _ = _write_sft_outputs(
            sft_dir, prev_accepted, accepted, prev_holdout, holdout
        )
        print(f"[flush] accepted total={len(merged_now)}")

    merged_accepted, merged_holdout, counts = _write_sft_outputs(
        sft_dir, prev_accepted, accepted, prev_holdout, holdout
    )
    print(f"holdout total: {len(merged_holdout)} (new {len(holdout)})")
    if not merged_accepted:
        print("accepted SFT rows: 0 (Ollama 모델·게이트를 확인하세요)")
        return 0
    print(
        f"accepted total: {len(merged_accepted)} (new {len(accepted)}) → {counts} log={log_path}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gold data generation via Ollama")
    parser.add_argument("--config", default=str(ROOT / "configs" / "goldgen.yaml"))
    parser.add_argument("--n-personas", type=int, default=None)
    parser.add_argument("--start-persona", type=int, default=None, help="0-based slot index")
    parser.add_argument(
        "--continue",
        dest="continue_from_disk",
        action="store_true",
        help="이어쓰기: 기존 PER/EXP 번호·SFT all.jsonl 병합",
    )
    parser.add_argument("--generator", default=None)
    parser.add_argument("--critic", default=None)
    args = parser.parse_args()
    cfg = _load_config(Path(args.config))
    if args.n_personas is not None:
        cfg["n_personas"] = args.n_personas
    if args.start_persona is not None:
        cfg["start_persona"] = args.start_persona
    if args.continue_from_disk:
        cfg["continue_from_disk"] = True
    if args.generator:
        cfg["generator_model"] = args.generator
    if args.critic:
        cfg["critic_model"] = args.critic
    try:
        return run(cfg)
    except OllamaError as exc:
        print(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
