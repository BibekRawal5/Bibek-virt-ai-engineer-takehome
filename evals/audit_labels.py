"""
This module mechanically audits `conversations.jsonl` labels against `kb/` and `business_profile.json`.

Features:
- Validates phone labels against tenant regexes (`97`/`98` mobile, `01` landline) and excludes business numbers
- Verifies labelled names and branches appear in the customer message
- Flags `kb_answerable=True` entries lacking gold docs or reference answers
- Checks every number/number-word in `reference_answer` against gold docs (both strict and arithmetic)
- Writes reproducible findings to `results/label_audit.md` at zero provider cost

Dependencies:
    - pulse.grounding: Numeric extraction and verification
    - pulse.leads: Tenant phone/branch rules and extractors
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pulse.grounding import unsupported_numbers
from pulse.leads import BUSINESS_NUMBERS, LANDLINE_RE, MOBILE_RE, extract_branch

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """
    Run all mechanical label-consistency checks over `conversations.jsonl` and write `results/label_audit.md`.
    """
    recs = [json.loads(l) for l in (ROOT / "conversations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    kb = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "kb").glob("*.md")}
    findings: list[tuple[str, str, str]] = []

    for r in recs:
        f = r["expected_lead_fields"]
        if f["phone"]:
            if not (MOBILE_RE.match(f["phone"]) or LANDLINE_RE.match(f["phone"])):
                findings.append((r["id"], "phone-rule", f"labelled phone {f['phone']} violates the tenant's own rule (97/98 mobile or 01 landline); message: {r['message']!r}"))
            if f["phone"] in BUSINESS_NUMBERS:
                findings.append((r["id"], "phone-business", f"labelled phone {f['phone']} is the business's own number"))
        if f["name"] and f["name"].split()[0] not in r["message"]:
            findings.append((r["id"], "name-absent", f"name {f['name']!r} not in message"))
        if f["preferred_branch"] and extract_branch(r["message"]) != f["preferred_branch"]:
            findings.append((r["id"], "branch-check", f"branch {f['preferred_branch']} not found unambiguously in message"))
        if r["kb_answerable"] is True and (not r["kb_doc_ids"] or not r["reference_answer"]):
            findings.append((r["id"], "answerable-no-evidence", f"kb_answerable=true but kb_doc_ids={r['kb_doc_ids']}; reference: {r['reference_answer']!r}"))
        if r["reference_answer"] and r["kb_doc_ids"]:
            ctx = "\n".join(kb[d] for d in r["kb_doc_ids"])
            # strict: a reference answer should quote the KB; arithmetic is shown
            # separately so a human can confirm it (8,500 + 500 = 9,000 is fine).
            strict = unsupported_numbers(r["reference_answer"], ctx, r["message"], with_words=True, derived_ok=False)
            loose = unsupported_numbers(r["reference_answer"], ctx, r["message"], with_words=True, derived_ok=True)
            if loose:
                findings.append((r["id"], "reference-number", f"reference contains {loose} not in gold docs {r['kb_doc_ids']}: {r['reference_answer']!r}"))
            elif strict:
                findings.append((r["id"], "reference-arithmetic", f"reference contains {strict}, only reachable by arithmetic over {r['kb_doc_ids']} - verify by hand: {r['reference_answer']!r}"))

    counts = Counter(str(r["kb_answerable"]) for r in recs)
    with_lead = sum(any(r["expected_lead_fields"].values()) for r in recs)
    lines = ["# Label audit (mechanical checks)", "",
             f"kb_answerable counts: {dict(counts)}  (README says True 41 / False 13 / None 6)",
             f"messages with >=1 lead field: {with_lead}  (README says 21)", "",
             "| id | check | finding |", "|---|---|---|"]
    lines += [f"| {i} | {c} | {m.replace('|', '/')} |" for i, c, m in findings]
    out = "\n".join(lines)
    print(out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/label_audit.md").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
