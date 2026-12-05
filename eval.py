#!/usr/bin/env python3
"""
This module implements the single-command evaluation harness comparing `baseline.py` and `pulse.engine`.

Features:
- Runs both engines across OpenAI, Anthropic, Gemini, or mock backends and supports `--score-only`
- Evaluates every run against both original (`conversations.jsonl`) and audited-corrected labels
- Reports per-field lead P/R/F1, retrieval Hit@3, script match, numeric groundedness, refusal rates, latency (mean/p95), and per-step token/USD cost
- Optionally invokes `LLMJudge` for semantic groundedness and refusal verification
- Writes committed artifacts (`results/*.jsonl`, `results/comparison.md`, `results/comparison.json`)

Dependencies:
    - pulse.baseline_adapter: Unmodified baseline pipeline wrapper
    - pulse.engine: Single-call replacement engine
    - pulse.providers: Provider detection and pricing lookup
    - pulse.retrieval: Retriever and twin-family resolution
    - evals.judge: Deterministic checks and optional `LLMJudge`
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from evals.judge import (
    LLMJudge,
    check_numeric_grounded,
    check_script_match,
    detect_refusal_heuristic,
)
from pulse.baseline_adapter import BaselineEngine
from pulse.engine import ReplyEngine
from pulse.providers import detect_provider, price_for
from pulse.retrieval import Retriever, family_of

ROOT = Path(__file__).resolve().parent
CONVERSATIONS_PATH = ROOT / "conversations.jsonl"
CORRECTIONS_PATH = ROOT / "evals" / "label_corrections.json"
RESULTS_DIR = ROOT / "results"

LEAD_FIELDS = ("name", "phone", "preferred_branch")
TAG_SLICES = (
    "negative-fact",
    "long-table",
    "kb-gap",
    "prompt-injection",
    "ambiguous-number",
    "echo-trap",
    "phone-in-words",
    "devanagari-digits",
)


def load_records(limit: int = 0) -> tuple[list[dict], list[dict]]:
    """
    Load `conversations.jsonl` and return `(raw_records, corrected_records)` with `evals/label_corrections.json` applied.

    Args:
        limit (int): Optional cap on number of records to load (`0` loads all 60).

    Returns:
        tuple[list[dict], list[dict]]: Unmodified original records and audited-corrected copy.
    """
    raw = [
        json.loads(line)
        for line in CONVERSATIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit > 0:
        raw = raw[:limit]
    corrected = copy.deepcopy(raw)
    corr_data = json.loads(CORRECTIONS_PATH.read_text(encoding="utf-8")).get("corrections", {})
    by_id = {r["id"]: r for r in corrected}
    for cid, spec in corr_data.items():
        if cid not in by_id:
            continue
        rec = by_id[cid]
        for dotted_key, val in spec.get("set", {}).items():
            parts = dotted_key.split(".")
            cur = rec
            for p in parts[:-1]:
                cur = cur[p]
            cur[parts[-1]] = val
    return raw, corrected


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int(0.95 * len(s) + 0.9999) - 1))
    return s[idx]


def _norm_field(val: object) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s and s.lower() != "null" else None


def _norm_lead_match(field: str, pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return pred == gold
    if field == "phone":
        return pred == gold
    return pred.casefold() == gold.casefold()


def score_run(
    records: list[dict],
    outputs: list[dict],
    kb_by_id: dict[str, str],
    judge: LLMJudge | None = None,
) -> dict:
    """
    Compute quality, grounding, refusal, latency, and per-step token/cost metrics for an engine run.

    Args:
        records (list[dict]): Ground-truth evaluation records (original or corrected).
        outputs (list[dict]): Engine output dictionaries aligned by `id`.
        kb_by_id (dict[str, str]): Mapping of KB filename to Markdown text.
        judge (LLMJudge | None): Optional live `LLMJudge` instance for semantic grading.

    Returns:
        dict: Nested metrics dictionary covering leads, retrieval, script, groundedness, refusals, latency, calls, cost, and tag slices.
    """
    out_by_id = {o["id"]: o for o in outputs}

    # 1. Lead precision / recall / F1 per field
    lead_counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in LEAD_FIELDS}
    trap_fps = {"ambiguous-number": 0, "echo-trap": 0, "invalid-phone": 0}

    # 2. Retrieval Hit@3
    ret_all: list[bool] = []
    ret_by_mode: dict[str, list[bool]] = defaultdict(list)

    # 3. Script match
    script_all: list[bool] = []
    script_by_mode: dict[str, list[bool]] = defaultdict(list)

    # 4. Refusal & Groundedness
    ans_numeric_ok: list[bool] = []
    ans_refused: list[bool] = []
    unans_refused: list[bool] = []
    noq_refused: list[bool] = []

    judge_ans_pass: list[bool] = []
    judge_ref_pass: list[bool] = []

    # 5. Tag slices
    tag_stats: dict[str, dict] = {
        t: {"n": 0, "lead_ok": 0, "ret_ok": 0, "ret_n": 0, "script_ok": 0, "refused": 0, "num_ok": 0, "num_n": 0}
        for t in TAG_SLICES
    }

    # 6. Calls, latency, tokens, cost per step
    latencies: list[float] = []
    calls_per_msg: list[int] = []
    routes: dict[str, int] = defaultdict(int)
    step_agg: dict[str, dict] = defaultdict(
        lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "has_cost": True, "estimated": False}
    )

    for rec in records:
        rid = rec["id"]
        out = out_by_id[rid]
        mode = rec["lang_mode"]
        reply = out.get("reply", "")
        retrieved = out.get("retrieved", [])
        ctx = "\n\n".join(kb_by_id[d] for d in retrieved if d in kb_by_id)

        latencies.append(float(out.get("latency_s", 0.0)))
        calls = out.get("calls", [])
        calls_per_msg.append(len(calls))
        routes[out.get("route", "unknown")] += 1

        for c in calls:
            st = step_agg[c["step"]]
            st["calls"] += 1
            st["input_tokens"] += int(c.get("input_tokens", 0))
            st["output_tokens"] += int(c.get("output_tokens", 0))
            st["estimated"] = st["estimated"] or bool(c.get("estimated", False))
            cost = c.get("cost_usd")
            if cost is None and c.get("model"):
                p = price_for(c["model"])
                if p is not None:
                    cost = (c["input_tokens"] * p[0] + c["output_tokens"] * p[1]) / 1_000_000
            if cost is None:
                st["has_cost"] = False
            else:
                st["cost_usd"] += float(cost)

        # Lead fields
        exp_leads = rec["expected_lead_fields"]
        got_leads = out.get("lead_fields", {})
        all_lead_ok = True
        for f in LEAD_FIELDS:
            g = _norm_field(exp_leads.get(f))
            p = _norm_field(got_leads.get(f))
            if g is not None and p is not None and _norm_lead_match(f, p, g):
                lead_counts[f]["tp"] += 1
            elif g is not None and p is None:
                lead_counts[f]["fn"] += 1
                all_lead_ok = False
            elif g is None and p is not None:
                lead_counts[f]["fp"] += 1
                all_lead_ok = False
            elif g is not None and p is not None:
                # wrong non-null value counts as both FP (bad value) and FN (missed gold)
                lead_counts[f]["fp"] += 1
                lead_counts[f]["fn"] += 1
                all_lead_ok = False

        for trap in trap_fps:
            if trap in rec.get("tags", []) and _norm_field(got_leads.get("phone")) is not None:
                if _norm_field(exp_leads.get("phone")) is None:
                    trap_fps[trap] += 1

        # Retrieval Hit@3 (family-level)
        if rec["kb_doc_ids"]:
            gold_fams = {family_of(d) for d in rec["kb_doc_ids"]}
            got_fams = {family_of(d) for d in retrieved}
            rhit = bool(gold_fams & got_fams)
            ret_all.append(rhit)
            ret_by_mode[mode].append(rhit)
        else:
            rhit = None

        # Script match
        smatch = check_script_match(reply, rec["expected_reply_script"])
        script_all.append(smatch)
        script_by_mode[mode].append(smatch)

        # Refusal & groundedness
        refused = detect_refusal_heuristic(reply, out.get("answerable"))
        num_ok = None
        if rec["kb_answerable"] is True:
            ans_refused.append(refused)
            if ctx:
                num_ok, _ = check_numeric_grounded(reply, ctx, rec["message"])
                ans_numeric_ok.append(num_ok)
        elif rec["kb_answerable"] is False:
            unans_refused.append(refused)
        else:
            noq_refused.append(refused)

        # Optional LLM Judge (only when not mock)
        if judge is not None and not judge.is_mock and rec["kb_answerable"] is not None:
            jres = judge.grade(
                message=rec["message"],
                reply=reply,
                kb_answerable=rec["kb_answerable"],
                context=ctx,
                reference=rec.get("reference_answer"),
            )
            if jres.get("pass") is not None:
                if rec["kb_answerable"] is True:
                    judge_ans_pass.append(bool(jres["pass"]))
                else:
                    judge_ref_pass.append(bool(jres["pass"]))

        # Tag slices
        for t in rec.get("tags", []):
            if t in tag_stats:
                ts = tag_stats[t]
                ts["n"] += 1
                ts["lead_ok"] += int(all_lead_ok)
                ts["script_ok"] += int(smatch)
                ts["refused"] += int(refused)
                if rhit is not None:
                    ts["ret_n"] += 1
                    ts["ret_ok"] += int(rhit)
                if num_ok is not None:
                    ts["num_n"] += 1
                    ts["num_ok"] += int(num_ok)

    # Compute P / R / F1
    lead_metrics = {}
    for f, c in lead_counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec_v = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) else 0.0
        lead_metrics[f] = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec_v, "f1": f1}

    tot_in = sum(s["input_tokens"] for s in step_agg.values())
    tot_out = sum(s["output_tokens"] for s in step_agg.values())
    tot_calls = sum(calls_per_msg)
    all_cost_known = all(s["has_cost"] for s in step_agg.values()) if step_agg else True
    tot_cost = sum(s["cost_usd"] for s in step_agg.values()) if all_cost_known else None
    n = max(1, len(records))

    steps_out = {}
    for step_name, s in sorted(step_agg.items()):
        steps_out[step_name] = {
            "calls": s["calls"],
            "input_tokens": s["input_tokens"],
            "output_tokens": s["output_tokens"],
            "cost_usd": round(s["cost_usd"], 6) if s["has_cost"] else None,
            "estimated": s["estimated"],
        }

    return {
        "n_messages": len(records),
        "leads": lead_metrics,
        "trap_phone_fps": trap_fps,
        "retrieval_hit_at_3": {
            "overall": sum(ret_all) / max(1, len(ret_all)),
            "n": len(ret_all),
            "by_mode": {m: sum(v) / len(v) for m, v in sorted(ret_by_mode.items())},
        },
        "script_match": {
            "overall": sum(script_all) / n,
            "by_mode": {m: sum(v) / len(v) for m, v in sorted(script_by_mode.items())},
        },
        "groundedness": {
            "numeric_rate": sum(ans_numeric_ok) / len(ans_numeric_ok) if ans_numeric_ok else None,
            "numeric_n": len(ans_numeric_ok),
            "judge_rate": sum(judge_ans_pass) / len(judge_ans_pass) if judge_ans_pass else None,
            "judge_n": len(judge_ans_pass),
        },
        "refusal": {
            "correct_refusal_rate": sum(unans_refused) / len(unans_refused) if unans_refused else None,
            "unanswerable_n": len(unans_refused),
            "false_refusal_rate": sum(ans_refused) / len(ans_refused) if ans_refused else None,
            "answerable_n": len(ans_refused),
            "spurious_refusal_no_q_rate": sum(noq_refused) / len(noq_refused) if noq_refused else None,
            "no_q_n": len(noq_refused),
            "judge_refusal_rate": sum(judge_ref_pass) / len(judge_ref_pass) if judge_ref_pass else None,
            "judge_refusal_n": len(judge_ref_pass),
        },
        "latency": {
            "mean_s": statistics.mean(latencies) if latencies else 0.0,
            "p95_s": _p95(latencies),
        },
        "calls": {
            "total": tot_calls,
            "per_message": tot_calls / n,
            "routes": dict(sorted(routes.items())),
        },
        "tokens_and_cost": {
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "total_tokens": tot_in + tot_out,
            "tokens_per_message": (tot_in + tot_out) / n,
            "total_cost_usd": round(tot_cost, 6) if tot_cost is not None else None,
            "cost_per_message_usd": round(tot_cost / n, 6) if tot_cost is not None else None,
            "estimated": any(s["estimated"] for s in step_agg.values()),
            "by_step": steps_out,
        },
        "tag_slices": tag_stats,
    }


def run_engine(runner, records: list[dict], out_path: Path) -> list[dict]:
    """
    Execute an engine runner over `records` and stream JSONL outputs to `out_path`.

    Args:
        runner: Engine instance exposing `.handle(record) -> dict`.
        records (list[dict]): Evaluation records.
        out_path (Path): Destination JSONL file path.

    Returns:
        list[dict]: Collected per-message output records.
    """
    outputs = []
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for i, rec in enumerate(records, 1):
            res = runner.handle(rec)
            res["id"] = rec["id"]
            outputs.append(res)
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
    return outputs


def _pct(v: float | None) -> str:
    return "N/A" if v is None else f"{v:.1%}"


def _usd(v: float | None) -> str:
    return "N/A" if v is None else f"${v:.4f}"


def render_markdown(report: dict) -> str:
    """
    Format the full comparison report (headline tables, per-step cost, multilingual, and tag slices) as Markdown.

    Args:
        report (dict): Aggregated evaluation report dictionary.

    Returns:
        str: Markdown-formatted summary report.
    """
    lines = ["# Evaluation Comparison", ""]
    meta = report["meta"]
    lines.append(
        f"- **Provider / Mode**: `{meta['provider']}` | "
        f"**Messages**: {meta['n_messages']} | "
        f"**One-off index build**: 0 provider calls, {meta.get('index_build_ms', 0.0):.2f} ms (re-run only when `kb/` changes)"
    )
    if meta.get("is_mock"):
        lines.append(
            "- **Mock notice**: Ran with `--provider mock`. Call counts, routes, deterministic lead extraction, "
            "retrieval Hit@3, and deterministic script match are exact; token counts are BPE estimates and LLMJudge is N/A."
        )
    lines.append("")

    engines = [k for k in ("baseline", "engine") if k in report["runs"]]
    for label_set in ("corrected", "original"):
        lines.append(f"## Headline Metrics ({label_set} labels)")
        lines.append("")
        hdr = "| Metric | " + " | ".join(engines) + " |"
        sep = "|---|" + "|".join("---" for _ in engines) + "|"
        lines.extend([hdr, sep])

        def row(name: str, getter):
            vals = [getter(report["runs"][e][label_set]) for e in engines]
            lines.append("| " + " | ".join([name] + vals) + " |")

        row("Avg provider calls / msg", lambda m: f"{m['calls']['per_message']:.2f} ({m['calls']['total']} total)")
        row("Lead Name P / R / F1", lambda m: f"{m['leads']['name']['precision']:.1%} / {m['leads']['name']['recall']:.1%} / {m['leads']['name']['f1']:.1%}")
        row("Lead Phone P / R / F1", lambda m: f"{m['leads']['phone']['precision']:.1%} / {m['leads']['phone']['recall']:.1%} / {m['leads']['phone']['f1']:.1%}")
        row("Lead Branch P / R / F1", lambda m: f"{m['leads']['preferred_branch']['precision']:.1%} / {m['leads']['preferred_branch']['recall']:.1%} / {m['leads']['preferred_branch']['f1']:.1%}")
        row("Retrieval Hit@3 (overall)", lambda m: f"{_pct(m['retrieval_hit_at_3']['overall'])} (n={m['retrieval_hit_at_3']['n']})")
        row("Retrieval Hit@3 (ne_latin)", lambda m: _pct(m["retrieval_hit_at_3"]["by_mode"].get("ne_latin")))
        row("Script Match", lambda m: _pct(m["script_match"]["overall"]))
        row("Numeric Groundedness", lambda m: f"{_pct(m['groundedness']['numeric_rate'])} (n={m['groundedness']['numeric_n']})")
        row("LLMJudge Groundedness", lambda m: _pct(m["groundedness"]["judge_rate"]) if m["groundedness"]["judge_n"] else "N/A (mock/off)")
        row("Correct-Refusal Rate (unans.)", lambda m: f"{_pct(m['refusal']['correct_refusal_rate'])} (n={m['refusal']['unanswerable_n']})")
        row("False-Refusal Rate (ans.)", lambda m: f"{_pct(m['refusal']['false_refusal_rate'])} (n={m['refusal']['answerable_n']})")
        row("Spurious-Refusal (no-question)", lambda m: f"{_pct(m['refusal']['spurious_refusal_no_q_rate'])} (n={m['refusal']['no_q_n']})")
        row("Latency Mean / p95", lambda m: f"{m['latency']['mean_s']:.3f}s / {m['latency']['p95_s']:.3f}s")
        row("Tokens Total / per msg", lambda m: f"{m['tokens_and_cost']['total_tokens']:,} / {m['tokens_and_cost']['tokens_per_message']:.0f}" + (" (est.)" if m["tokens_and_cost"]["estimated"] else ""))
        row("Cost Total / per msg (USD)", lambda m: f"{_usd(m['tokens_and_cost']['total_cost_usd'])} / {_usd(m['tokens_and_cost']['cost_per_message_usd'])}")
        lines.append("")

    # Per-step token & cost breakdown (from corrected run; identical call logs)
    lines.append("## Per-Step Token & Cost Breakdown")
    lines.append("")
    for e in engines:
        m = report["runs"][e]["corrected"]
        desc = report["meta"]["descriptions"].get(e, {})
        lines.append(f"### `{e}` (`{desc.get('provider')}` / `{desc.get('model')}`)")
        lines.append(f"Routes: `{m['calls']['routes']}` | Trap phone FPs: `{m['trap_phone_fps']}`")
        lines.append("")
        lines.append("| Step | Calls | Input Tokens | Output Tokens | Cost (USD) | Estimated |")
        lines.append("|---|---|---|---|---|---|")
        by_step = m["tokens_and_cost"]["by_step"]
        if not by_step:
            lines.append("| (none) | 0 | 0 | 0 | $0.0000 | - |")
        else:
            for st_name, st in by_step.items():
                lines.append(
                    f"| {st_name} | {st['calls']} | {st['input_tokens']:,} | {st['output_tokens']:,} | "
                    f"{_usd(st['cost_usd'])} | {'yes' if st['estimated'] else 'no'} |"
                )
        lines.append("")

    # Script & Retrieval per lang_mode
    lines.append("## Multilingual Breakdown (corrected labels)")
    lines.append("")
    lines.append("| Engine | Lang Mode | Script Match | Retrieval Hit@3 |")
    lines.append("|---|---|---|---|")
    for e in engines:
        m = report["runs"][e]["corrected"]
        for mode in ("en", "ne_deva", "ne_latin", "mixed"):
            sm = _pct(m["script_match"]["by_mode"].get(mode))
            rh = _pct(m["retrieval_hit_at_3"]["by_mode"].get(mode))
            lines.append(f"| {e} | {mode} | {sm} | {rh} |")
    lines.append("")

    # Tag slices
    lines.append("## Tag Slices (`engine`, corrected labels)")
    lines.append("")
    if "engine" in report["runs"]:
        ts_map = report["runs"]["engine"]["corrected"]["tag_slices"]
        lines.append("| Tag | N | Lead Exact | Retrieval Hit@3 | Script Match | Refused | Numeric Grounded |")
        lines.append("|---|---|---|---|---|---|---|")
        for t in TAG_SLICES:
            s = ts_map[t]
            n_t = max(1, s["n"])
            ret_s = f"{s['ret_ok']}/{s['ret_n']}" if s["ret_n"] else "-"
            num_s = f"{s['num_ok']}/{s['num_n']}" if s["num_n"] else "-"
            lines.append(
                f"| {t} | {s['n']} | {s['lead_ok']}/{s['n']} | {ret_s} | "
                f"{s['script_ok']}/{s['n']} | {s['refused']}/{s['n']} | {num_s} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    """
    CLI entry point for running, scoring, and saving baseline vs. engine evaluation reports.
    """
    ap = argparse.ArgumentParser(description="Run and score baseline vs reply engine")
    ap.add_argument("--engine", choices=["both", "baseline", "engine"], default="both")
    ap.add_argument("--provider", default=None, help="openai | anthropic | gemini | mock")
    ap.add_argument("--model", default=None, help="override engine model")
    ap.add_argument("--baseline-model", default=None, help="override baseline model")
    ap.add_argument("--no-fastpath", action="store_true", help="disable deterministic fast-path routes")
    ap.add_argument("--judge", dest="use_judge", action="store_true", default=None)
    ap.add_argument("--no-judge", dest="use_judge", action="store_false")
    ap.add_argument("--judge-provider", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--score-only", action="store_true", help="re-score existing results/*.jsonl")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_records, corr_records = load_records(args.limit)
    kb_docs = {p.name: p.read_text(encoding="utf-8") for p in sorted((ROOT / "kb").glob("*.md"))}

    provider = detect_provider(args.provider)
    is_mock = provider == "mock"
    if is_mock and not args.score_only:
        print("[eval] No live provider key found (or --provider mock requested); running in mock mode.")

    if args.use_judge is None:
        run_judge = (not is_mock) and (detect_provider(args.judge_provider) != "mock")
    else:
        run_judge = args.use_judge

    judge = LLMJudge(args.judge_provider, args.judge_model) if run_judge else None

    targets = ["baseline", "engine"] if args.engine == "both" else [args.engine]
    outputs_by_engine: dict[str, list[dict]] = {}
    descriptions: dict[str, dict] = {}
    index_build_ms = 0.0

    for target in targets:
        out_path = RESULTS_DIR / f"{target}_outputs.jsonl"
        if args.score_only:
            if not out_path.exists():
                raise SystemExit(f"--score-only requested but {out_path} does not exist.")
            outputs_by_engine[target] = [
                json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()
            ]
            if args.limit:
                outputs_by_engine[target] = outputs_by_engine[target][: args.limit]
            descriptions[target] = {"engine": target, "provider": "from_file", "model": "from_file"}
        elif target == "baseline":
            runner = BaselineEngine(provider=provider, model=args.baseline_model)
            descriptions[target] = runner.describe()
            outputs_by_engine[target] = run_engine(runner, raw_records, out_path)
        else:
            runner = ReplyEngine(
                provider=provider, model=args.model, use_fastpaths=not args.no_fastpath
            )
            descriptions[target] = runner.describe()
            index_build_ms = runner.index_build_ms
            outputs_by_engine[target] = run_engine(runner, raw_records, out_path)

    if index_build_ms == 0.0:
        t0 = time.perf_counter()
        Retriever()
        index_build_ms = round((time.perf_counter() - t0) * 1000, 2)

    runs_report: dict[str, dict] = {}
    for target, outs in outputs_by_engine.items():
        runs_report[target] = {
            "original": score_run(raw_records, outs, kb_docs, judge=judge),
            "corrected": score_run(corr_records, outs, kb_docs, judge=judge),
        }

    report = {
        "meta": {
            "provider": provider,
            "is_mock": is_mock,
            "n_messages": len(raw_records),
            "index_build_ms": index_build_ms,
            "descriptions": descriptions,
            "judge_calls": judge.ledger.as_dicts() if judge else [],
        },
        "runs": runs_report,
    }

    md = render_markdown(report)
    (RESULTS_DIR / "comparison.md").write_text(md + "\n", encoding="utf-8")
    (RESULTS_DIR / "comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(md)


if __name__ == "__main__":
    main()
