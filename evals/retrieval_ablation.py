"""
This module benchmarks zero-call retrieval configurations across the eval set and an independent held-out set.

Features:
- Compares 4 retrieval ablations (raw words -> +phonetic keys -> +concept lexicon -> +title boost)
- Measures family-level Hit@3 and MRR sliced by `en`, `ne_deva`, `ne_latin`, and `mixed`
- Evaluates on both `conversations.jsonl` (40 queries) and `evals/retrieval_heldout.jsonl` (32 queries)
- Writes ablation tables to `results/retrieval_ablation.md` at zero provider cost

Dependencies:
    - pulse.retrieval: `Retriever`, `RetrieverConfig`, and `family_of`
"""

from __future__ import annotations

import json
from pathlib import Path

from pulse.retrieval import Retriever, RetrieverConfig, family_of

ROOT = Path(__file__).resolve().parent.parent

CONFIGS = {
    "A. raw words (baseline-style)": RetrieverConfig(phonetic=False, concepts=False, title_boost=1),
    "B. + phonetic keys (cross-script)": RetrieverConfig(concepts=False, title_boost=1),
    "C. + concept lexicon": RetrieverConfig(title_boost=1),
    "D. + title boost (shipped)": RetrieverConfig(),
}


def load_sets() -> dict[str, list[dict]]:
    """
    Load gold-labelled retrieval queries from `conversations.jsonl` and `evals/retrieval_heldout.jsonl`.

    Returns:
        dict[str, list[dict]]: Mapping from dataset split name to list of query items.
    """
    ev = []
    for line in (ROOT / "conversations.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["kb_doc_ids"]:
            ev.append({"id": r["id"], "q": r["message"], "gold": r["kb_doc_ids"], "mode": r["lang_mode"]})
    ho = [json.loads(l) for l in (ROOT / "evals/retrieval_heldout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for i, r in enumerate(ho):
        r["id"] = f"h{i+1:02d}"
    return {"eval set": ev, "held-out": ho}


def evaluate(cfg: RetrieverConfig, items: list[dict], k: int = 3):
    """
    Evaluate a `RetrieverConfig` on `items` and return per-mode `(hit, reciprocal_rank)` pairs and misses.

    Args:
        cfg (RetrieverConfig): Retrieval feature configuration to test.
        items (list[dict]): Query records containing `q`, `gold`, and `mode`.
        k (int): Cutoff rank for Hit@k.

    Returns:
        tuple[dict[str, list[tuple[int, float]]], list[tuple]]: Per-mode scores and missed query details.
    """
    R = Retriever(cfg)
    per_mode: dict[str, list[tuple[int, float]]] = {}
    misses = []
    for it in items:
        gold = {family_of(d) for d in it["gold"]}
        ranked = [f for f, _ in R.rank_families(it["q"])]
        rank = next((i + 1 for i, f in enumerate(ranked) if f in gold), None)
        hit = int(rank is not None and rank <= k)
        per_mode.setdefault(it["mode"], []).append((hit, 1 / rank if rank else 0.0))
        if not hit:
            misses.append((it["id"], it["q"], sorted(gold), ranked[:k]))
    return per_mode, misses


def fmt(per_mode: dict[str, list[tuple[int, float]]]) -> list[str]:
    """
    Format per-language-mode Hit@3 fractions, overall Hit@3, and MRR as Markdown table cells.

    Args:
        per_mode (dict[str, list[tuple[int, float]]]): Per-mode `(hit, reciprocal_rank)` lists.

    Returns:
        list[str]: Formatted table cell strings.
    """
    cells = []
    allv = [v for vs in per_mode.values() for v in vs]
    for mode in ("en", "ne_deva", "ne_latin", "mixed"):
        vs = per_mode.get(mode, [])
        cells.append(f"{sum(h for h, _ in vs)}/{len(vs)}" if vs else "-")
    hit = sum(h for h, _ in allv) / len(allv)
    mrr = sum(r for _, r in allv) / len(allv)
    return cells + [f"{hit:.1%}", f"{mrr:.3f}"]


def main() -> None:
    """
    Run all 4 retrieval ablation configurations on both query sets and save `results/retrieval_ablation.md`.
    """
    sets = load_sets()
    lines = ["# Retrieval ablation (family-level Hit@3, zero provider calls)", ""]
    for set_name, items in sets.items():
        lines += [f"## {set_name} ({len(items)} queries)", "",
                  "| config | en | ne_deva | ne_latin | mixed | Hit@3 | MRR |", "|---|---|---|---|---|---|---|"]
        shipped_misses = []
        for name, cfg in CONFIGS.items():
            pm, misses = evaluate(cfg, items)
            lines.append("| " + " | ".join([name] + fmt(pm)) + " |")
            shipped_misses = misses
        lines += ["", "Misses with the shipped config:", ""]
        lines += [f"- `{i}` {q!r} gold={g} got={got}" for i, q, g, got in shipped_misses] or ["- none"]
        lines.append("")
    out = "\n".join(lines)
    print(out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/retrieval_ablation.md").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
