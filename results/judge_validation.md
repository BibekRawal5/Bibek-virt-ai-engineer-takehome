# Judge & deterministic metric validation

Calibration set: `evals/judge_calibration.jsonl` (18 cases across `en`, `ne_deva`, `ne_latin`).

## Deterministic checks

| Check | Scope | Agreement | Precision | Recall | Cohen's kappa |
|---|---|---|---|---|---|
| Numeric grounding | 10 answerable | 100.0% | 100.0% | 100.0% | 1.000 |
| Refusal heuristic | 18 all | 100.0% | 100.0% | 100.0% | 1.000 |

## LLMJudge validation (openai / gpt-6-luna)

- Items: 18 | Agreement: 88.9% | Precision: 100.0% | Recall: 77.8% | Cohen's kappa: 0.778

Disagreements:
- `j03` (derived-surcharge-en): gold=True judge=False (It correctly gives the monthly price, but the KB does not identify the NPR 500 surcharge as a rooftop surcharge.)
- `j04` (negative-fact-answered-en): gold=True judge=False (It correctly says there is no steam room, but the Premium-member restriction on sauna access is not supported by the KB.)
