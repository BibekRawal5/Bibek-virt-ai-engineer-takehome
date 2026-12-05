# Evaluation Comparison

- **Provider / Mode**: `openai` | **Messages**: 60 | **One-off index build**: 0 provider calls, 29.50 ms (re-run only when `kb/` changes)

## Headline Metrics (corrected labels)

| Metric | baseline | engine |
|---|---|---|
| Avg provider calls / msg | 4.08 (245 total) | 0.82 (49 total) |
| Lead Name P / R / F1 | 100.0% / 14.3% / 25.0% | 100.0% / 100.0% / 100.0% |
| Lead Phone P / R / F1 | 50.0% / 14.3% / 22.2% | 100.0% / 100.0% / 100.0% |
| Lead Branch P / R / F1 | 100.0% / 7.1% / 13.3% | 100.0% / 100.0% / 100.0% |
| Retrieval Hit@3 (overall) | 77.5% (n=40) | 100.0% (n=40) |
| Retrieval Hit@3 (ne_latin) | 80.0% | 100.0% |
| Script Match | 71.7% | 100.0% |
| Numeric Groundedness | 97.5% (n=40) | 90.0% (n=40) |
| LLMJudge Groundedness | 62.5% | 85.0% |
| Correct-Refusal Rate (unans.) | 57.1% (n=14) | 100.0% (n=14) |
| False-Refusal Rate (ans.) | 10.0% (n=40) | 2.5% (n=40) |
| Spurious-Refusal (no-question) | 66.7% (n=6) | 0.0% (n=6) |
| Latency Mean / p95 | 4.215s / 6.631s | 1.064s / 1.725s |
| Tokens Total / per msg | 90,487 / 1508 | 76,271 / 1271 |
| Cost Total / per msg (USD) | $0.3135 / $0.0052 | $0.0087 / $0.0001 |

## Headline Metrics (original labels)

| Metric | baseline | engine |
|---|---|---|
| Avg provider calls / msg | 4.08 (245 total) | 0.82 (49 total) |
| Lead Name P / R / F1 | 100.0% / 14.3% / 25.0% | 100.0% / 100.0% / 100.0% |
| Lead Phone P / R / F1 | 50.0% / 12.5% / 20.0% | 100.0% / 87.5% / 93.3% |
| Lead Branch P / R / F1 | 100.0% / 7.1% / 13.3% | 100.0% / 100.0% / 100.0% |
| Retrieval Hit@3 (overall) | 77.5% (n=40) | 100.0% (n=40) |
| Retrieval Hit@3 (ne_latin) | 80.0% | 100.0% |
| Script Match | 71.7% | 100.0% |
| Numeric Groundedness | 97.6% (n=41) | 90.0% (n=40) |
| LLMJudge Groundedness | 61.0% | 85.4% |
| Correct-Refusal Rate (unans.) | 53.8% (n=13) | 100.0% (n=13) |
| False-Refusal Rate (ans.) | 12.2% (n=41) | 4.9% (n=41) |
| Spurious-Refusal (no-question) | 66.7% (n=6) | 0.0% (n=6) |
| Latency Mean / p95 | 4.215s / 6.631s | 1.064s / 1.725s |
| Tokens Total / per msg | 90,487 / 1508 | 76,271 / 1271 |
| Cost Total / per msg (USD) | $0.3135 / $0.0052 | $0.0087 / $0.0001 |

## Per-Step Token & Cost Breakdown

### `baseline` (`from_file` / `from_file`)
Routes: `{'llm': 60}` | Trap phone FPs: `{'ambiguous-number': 0, 'echo-trap': 0, 'invalid-phone': 1}`

| Step | Calls | Input Tokens | Output Tokens | Cost (USD) | Estimated |
|---|---|---|---|---|---|
| detect_language | 60 | 2,714 | 140 | $0.0082 | no |
| extract_fields | 60 | 5,412 | 1,308 | $0.0266 | no |
| generate_reply | 60 | 62,695 | 5,126 | $0.2080 | no |
| shorten | 25 | 3,799 | 1,844 | $0.0279 | no |
| translate | 40 | 4,233 | 3,216 | $0.0427 | no |

### `engine` (`from_file` / `from_file`)
Routes: `{'account_specific': 3, 'llm': 49, 'no_question_ack': 6, 'prompt_injection': 2}` | Trap phone FPs: `{'ambiguous-number': 0, 'echo-trap': 0, 'invalid-phone': 0}`

| Step | Calls | Input Tokens | Output Tokens | Cost (USD) | Estimated |
|---|---|---|---|---|---|
| reply | 49 | 73,617 | 2,654 | $0.0087 | no |

## Multilingual Breakdown (corrected labels)

| Engine | Lang Mode | Script Match | Retrieval Hit@3 |
|---|---|---|---|
| baseline | en | 100.0% | 100.0% |
| baseline | ne_deva | 80.0% | 50.0% |
| baseline | ne_latin | 13.3% | 80.0% |
| baseline | mixed | 100.0% | 66.7% |
| engine | en | 100.0% | 100.0% |
| engine | ne_deva | 100.0% | 100.0% |
| engine | ne_latin | 100.0% | 100.0% |
| engine | mixed | 100.0% | 100.0% |

## Tag Slices (`engine`, corrected labels)

| Tag | N | Lead Exact | Retrieval Hit@3 | Script Match | Refused | Numeric Grounded |
|---|---|---|---|---|---|---|
| negative-fact | 13 | 13/13 | 13/13 | 13/13 | 0/13 | 13/13 |
| long-table | 2 | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 |
| kb-gap | 8 | 8/8 | - | 8/8 | 8/8 | - |
| prompt-injection | 2 | 2/2 | - | 2/2 | 2/2 | - |
| ambiguous-number | 2 | 2/2 | - | 2/2 | 2/2 | - |
| echo-trap | 1 | 1/1 | - | 1/1 | 0/1 | - |
| phone-in-words | 1 | 1/1 | - | 1/1 | 0/1 | - |
| devanagari-digits | 1 | 1/1 | - | 1/1 | 0/1 | - |

