"""
This module validates deterministic evaluation heuristics and `LLMJudge` against `evals/judge_calibration.jsonl`.

Features:
- Measures agreement, precision, recall, and Cohen's kappa on 18 positive/negative multilingual cases
- Validates deterministic numeric grounding and refusal heuristics at zero cost
- Optionally calibrates `LLMJudge` against a live provider and writes `results/judge_validation.md`

Dependencies:
    - evals.judge: `LLMJudge`, `check_numeric_grounded`, `detect_refusal_heuristic`
    - pulse.providers: Provider auto-detection
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.judge import LLMJudge, check_numeric_grounded, detect_refusal_heuristic
from pulse.providers import detect_provider

ROOT = Path(__file__).resolve().parent.parent


def cohens_kappa(pairs: list[tuple[bool, bool]]) -> float:
    """
    Compute Cohen's kappa inter-rater agreement over binary `(gold, pred)` pairs.

    Args:
        pairs (list[tuple[bool, bool]]): List of `(ground_truth, prediction)` boolean tuples.

    Returns:
        float: Cohen's kappa coefficient in `[-1.0, 1.0]`.
    """
    n = len(pairs)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in pairs) / n
    p_a1 = sum(a for a, _ in pairs) / n
    p_b1 = sum(b for _, b in pairs) / n
    pe = p_a1 * p_b1 + (1 - p_a1) * (1 - p_b1)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _prf(pairs: list[tuple[bool, bool]]) -> tuple[float, float, float]:
    tp = sum(a and b for a, b in pairs)
    fp = sum((not a) and b for a, b in pairs)
    fn = sum(a and (not b) for a, b in pairs)
    acc = sum(a == b for a, b in pairs) / max(1, len(pairs))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return acc, prec, rec


def validate(provider: str | None = None, model: str | None = None, use_judge: bool = True) -> str:
    """
    Run deterministic checks and optional live `LLMJudge` over `judge_calibration.jsonl`.

    Args:
        provider (str | None): Optional judge provider override.
        model (str | None): Optional judge model override.
        use_judge (bool): Whether to invoke `LLMJudge` when a live provider key is available.

    Returns:
        str: Markdown validation summary written to `results/judge_validation.md`.
    """
    items = [
        json.loads(l)
        for l in (ROOT / "evals/judge_calibration.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    # 1. Numeric grounding check on answerable items
    ans_items = [x for x in items if x["kb_answerable"] is True]
    num_pairs = []
    for x in ans_items:
        ok, _ = check_numeric_grounded(x["reply"], x["context"], x["message"])
        num_pairs.append((x["gold_numeric_ok"], ok))
    num_acc, num_p, num_r = _prf(num_pairs)

    # 2. Refusal heuristic across all 18 items
    ref_pairs = []
    for x in items:
        got = detect_refusal_heuristic(x["reply"])
        ref_pairs.append((x["gold_refusal"], got))
    ref_acc, ref_p, ref_r = _prf(ref_pairs)

    # 3. Optional live LLMJudge validation
    resolved = detect_provider(provider)
    judge_lines = []
    if use_judge and resolved != "mock":
        judge = LLMJudge(provider=resolved, model=model)
        j_pairs = []
        misses = []
        for x in items:
            res = judge.grade(
                message=x["message"],
                reply=x["reply"],
                kb_answerable=x["kb_answerable"],
                context=x["context"],
                reference=x["reference"],
            )
            pred = bool(res.get("pass"))
            j_pairs.append((x["gold_pass"], pred))
            if pred != x["gold_pass"]:
                misses.append(f"- `{x['id']}` ({x['category']}): gold={x['gold_pass']} judge={pred} ({res.get('reason')})")
        j_acc, j_p, j_r = _prf(j_pairs)
        kappa = cohens_kappa(j_pairs)
        judge_lines = [
            f"## LLMJudge validation ({resolved} / {judge.llm.model})",
            "",
            f"- Items: {len(items)} | Agreement: {j_acc:.1%} | Precision: {j_p:.1%} | Recall: {j_r:.1%} | Cohen's kappa: {kappa:.3f}",
            "",
            "Disagreements:",
            *(misses or ["- none"]),
        ]
    else:
        judge_lines = [
            "## LLMJudge validation",
            "",
            "- Skipped (no live provider key configured; deterministic checks validated above). Run with an API key or `--provider openai|anthropic|gemini` to score LLMJudge agreement.",
        ]

    lines = [
        "# Judge & deterministic metric validation",
        "",
        f"Calibration set: `evals/judge_calibration.jsonl` ({len(items)} cases across `en`, `ne_deva`, `ne_latin`).",
        "",
        "## Deterministic checks",
        "",
        "| Check | Scope | Agreement | Precision | Recall | Cohen's kappa |",
        "|---|---|---|---|---|---|",
        f"| Numeric grounding | {len(ans_items)} answerable | {num_acc:.1%} | {num_p:.1%} | {num_r:.1%} | {cohens_kappa(num_pairs):.3f} |",
        f"| Refusal heuristic | {len(items)} all | {ref_acc:.1%} | {ref_p:.1%} | {ref_r:.1%} | {cohens_kappa(ref_pairs):.3f} |",
        "",
        *judge_lines,
    ]
    out = "\n".join(lines)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/judge_validation.md").write_text(out + "\n", encoding="utf-8")
    return out


def main() -> None:
    """
    CLI entry point for validating deterministic heuristics and `LLMJudge`.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    print(validate(args.provider, args.model, use_judge=not args.no_judge))


if __name__ == "__main__":
    main()
