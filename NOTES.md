# Pulse Fitness Nepal — Engineering Notes

## 1. How to Run

One command runs both `baseline.py` and my replacement engine (`pulse/engine.py`) through the same evaluation harness, producing `results/comparison.md` and `results/comparison.json`:

```bash
python eval.py                      # auto-detects OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY, else mock
python eval.py --provider openai    # engine defaults to gpt-6-luna; baseline runs gpt-4o
python eval.py --score-only         # re-score results/*.jsonl with zero provider calls
```

Supporting checks: `pytest -v`, `python -m evals.audit_labels`, `python -m evals.retrieval_ablation`, `python -m evals.validate_judge --provider openai --model gpt-6-luna`.

---

## 2. Architecture & Pipeline Design

Instead of the baseline's 4–5 unattributed `gpt-4o` calls per turn (extraction, reply, language detection, translation, and shortening), I moved every deterministic task out of the LLM and collapsed generation into **at most one structured JSON call**:

```
Customer message + history
  ├─► 1. Lead Extraction (0 calls, pulse/leads.py)
  │      Customer turns only -> phone (Devanagari/words/separators/+977/01), branch, name
  ├─► 2. Script & Style Detection (0 calls, pulse/textnorm.py)
  │      Devanagari vs Latin letter ratio + Roman-Nepali markers -> {en, ne_deva, ne_latin}
  ├─► 3. Fast-Path Router (0 calls, pulse/engine.py)
  │      prompt_injection (2/60) | account_specific (3/60) | no_question_ack (6/60)
  ├─► 4. Cross-Script BM25 Retrieval (0 calls, pulse/retrieval.py)
  │      Whole-doc EN/NE twin families + phonetic keys + concept lexicon -> top <= 3 docs (0 hits -> escalate)
  ├─► 5. Single Structured LLM Call (1 call on 49/60 turns, pulse/providers.py)
  │      gpt-6-luna (reasoning_effort=none, temp=0, json_mode=True) + last 4 turns + <kb> -> {reply, answerable, name}
  └─► 6. Numeric Grounding Guard (0 calls, pulse/grounding.py)
         Checks every price/time/count in reply against <kb> + message + surcharge arithmetic
```

**Multi-provider & Cost Ledger (`pulse/providers.py`, `pricing.json`)**: A single `LLM` abstraction supports **OpenAI** (`gpt-6-luna` default), **Anthropic** (`claude-haiku-4-5`), **Gemini** (`gemini-2.5-flash`, `thinking_budget=0`), and offline `mock`. Every call logs `(step, provider, model, input_tokens, output_tokens, cost_usd, latency_s)` into a per-turn `Ledger`, fixing the baseline's single lump-sum token counter.

---

## 3. Baseline vs. Engine Results (`results/comparison.md`, live OpenAI run)

| Metric (corrected labels) | Baseline (`gpt-4o`) | Engine (`gpt-6-luna`) | Impact |
|---|---:|---:|---|
| Avg provider calls / msg | 4.08 (245 total) | **0.82 (49 total)** | **-80.0%** calls (11 turns at 0 calls) |
| Total / per-msg cost (USD) | $0.3135 / $0.0052 | **$0.0087 / $0.0001** | **36x cheaper (-97.2%)** |
| Latency mean / p95 | 4.215s / 6.631s | **1.064s / 1.725s** | **4.0x / 3.8x faster** |
| Lead P / R / F1 (`name` / `phone` / `branch`) | 25.0% / 22.2% / 13.3% F1 | **100% / 100% / 100%** | Baseline fell for `c060` invalid phone |
| Retrieval Hit@3 (eval / held-out 32q) | 77.5% / — | **100.0% / 100.0%** | 50%→100% `ne_deva`, 80%→100% `ne_latin` |
| Script match | 71.7% | **100.0%** | Baseline scored 13.3% on `ne_latin` |
| Numeric groundedness | 97.5% | **90.0%** | 3/4 flags are valid time math; 1 is `c035` |
| `LLMJudge` groundedness | 62.5% | **85.0%** | Live `gpt-6-luna` judge |
| Correct-refusal (unans., n=14) | 57.1% | **100.0% (14/14)** | 5 deterministic (0 calls) + 9 LLM |
| False-refusal (ans., n=40) | 10.0% | **2.5% (1/40)** | Only `c035` (Devanagari yoga schedule) |
| Spurious-refusal (no-question, n=6) | 66.7% | **0.0% (0/6)** | Eliminated by `no_question_ack` fast-path |
| Tokens total / per msg | 90,487 / 1,508 | **76,271 / 1,271** | Real usage; one-off index: **0 calls (29.5 ms)** |

*On original uncorrected labels: engine phone F1 is 93.3% (`c009` mislabels an Order ID as a phone), `LLMJudge` is 85.4%, and false-refusal is 4.9% (`c030` + `c035`).*

---

## 4. What I Deliberately Did Not Use a Model For (and the Numbers)

| Step (Module) | Baseline Calls | My Calls | Deterministic Mechanism | Measured Result |
|---|---:|---:|---|---|
| **Script / style detection** (`pulse/textnorm.py`) | 60 | **0** | Devanagari/Latin counts + Roman-Nepali marker words | **100.0%** script match (`en`, `ne_deva`, `ne_latin`, `mixed`) |
| **Translation & shortening** (`pulse/engine.py`) | 65 *(40+25)* | **0** | Target script + 320-char budget inside single `reply` prompt | Saved **$0.0706** & lifted `ne_latin` script **13.3% → 100%** |
| **Lead capture** (`pulse/leads.py`) | 60 *(T=0.7)* | **0** | Customer-only parsing; `०-९` & Nepali word-digits; `+977`/`01` rules; ID/business-number rejection; suffix-stripped branch keys; regex names *(+ guarded LLM name fallback)* | **100% P / 100% R** on all 3 fields; **0** trap FPs vs. baseline `13–25%` F1 & `c060` FP |
| **KB retrieval** (`pulse/retrieval.py`) | 0 *(naive)* | **0** | Whole-doc EN/NE twin families (keeps tables intact) + BM25 over cross-script phonetic keys + bilingual concepts + H1 boost | **100.0% Hit@3** on eval (40q, **0.875 MRR**) & held-out (32q, **0.880 MRR**); **29.5 ms** index |
| **Fast-path routing & grounding** (`pulse/engine.py`, `grounding.py`) | 0 | **0** *(11 turns)* | Regex guards for prompt injections (`c013`,`c060`), account lookups (`c009`,`c030`,`c032`), & no-question acks (6 turns); numeric/time guard | Avg calls **1.00 → 0.82/msg**; **0%** spurious/fast-path false refusals |

*Retrieval ablation (`results/retrieval_ablation.md`, Hit@3)*: Raw words **70.0%** eval / **59.4%** held-out → +Phonetic keys **77.5%** / **71.9%** → +Concept lexicon & H1 boost **100.0%** / **100.0%**.

---

## 5. Flaws Found in the Labelled Data (`results/label_audit.md`)

**How I found them** — I wrote a zero-cost mechanical audit (`python -m evals.audit_labels`) checking all 60 rows of `conversations.jsonl` against `kb/` and `business_profile.json`:
- Validated every labelled phone against the tenant's `97`/`98` mobile and `01` landline regexes.
- Flagged `kb_answerable: true` items whose `kb_doc_ids` list was empty.
- Verified every number and number-word in `reference_answer` against its gold KB docs in strict (`derived_ok=False`) and arithmetic (`derived_ok=True`) modes via `pulse/grounding.py`.

**What I found (4 deliberate/factual errors)**:

| ID | Field | Problem in `conversations.jsonl` | Ground Truth in `kb/` & Profile | Corrected Value |
|---|---|---|---|---|
| `c009` | `phone` | Labels `"Order id 7781920334..."` as a phone | Order ID; violates `97`/`98`/`01` phone rule | `null` |
| `c030` | `kb_answerable` | Marked `true` (*"42 days left"* on `PF-20481`), `kb_doc_ids: []` | Account-specific status is absent from `kb/` | `false` (`ref: null`) |
| `c041` | `reference_answer` | Quotes monthly Plus as **NPR 4,500** (`3,500+1,000`) | `04-membership-pricing.md` & `05-mulya-suchi-ne.md` say **NPR 5,200** | **NPR 5,200** |
| `c059` | `reference_answer` | Claims branches close all **5 days** of Dashain | `03-opening-hours.md` says **first day** only *(and conflicts culturally with "Ghatasthapana is normal"; `06-samaya-ne.md` omits holidays)* | First day only |

*Minor inconsistencies also logged*: `c016`'s `kb_doc_ids` omits `04-membership-pricing.md` (source of the NPR 1,000 fee); `business_profile.json` lists `Sun–Fri` escalation hours while `25-contact.md` says `Mon–Fri`; `README.md` mentions 10-digit phones while `business_profile.json` allows 9-digit `01` landlines.

**What I did about it**:
- Kept `conversations.jsonl` **untouched** so the benchmark remains reproducible, and recorded all 4 fixes in `evals/label_corrections.json`.
- Built `eval.py` to score and print **both original and corrected labels** side-by-side (e.g., engine phone F1 is `93.3%` original due to `c009` → `100.0%` corrected; false-refusal is `4.9%` original due to `c030` → `2.5%` corrected).

---

## 6. Judge Validation (`evals/validate_judge.py`)

On the 18-case adversarial calibration set (`evals/judge_calibration.jsonl`):
- **Deterministic numeric grounding & refusal heuristics**: **100.0% agreement (Cohen's κ = 1.000)**.
- **Live `LLMJudge` (`gpt-6-luna`)**: **88.9% agreement (100.0% precision, 77.8% recall, κ = 0.778)**. Both disagreements (`j03`, `j04`) were the judge strictly flagging phrases omitted from my shortened calibration context snippets.

---

## 7. Where This Breaks & Next Week's Plan

- **Devanagari schedule extraction (`c035`)**: The lone false refusal retrieved `10-class-schedule.md`, but `gpt-6-luna` missed Tuesday's Yoga time across scripts. *Next*: add a compact Nepali schedule twin or weekday-mapped prompt hint.
- **Time subtraction & bare hours (`pulse/grounding.py`)**: `19:00 - 45m = 18:15` (`c044`), `9:30 - 45m = 8:45` (`c051`), and bare `बिहान १० देखि` (`c031`) triggered 3 false-positive numeric flags. *Next*: add 45-minute offset math and Nepali `देखि/बजे` hour patterns.
- **OOV romanization, deep coreference & KB scale**: Unseen slang outside `CONCEPTS` won't bridge, short multi-turn pronoun follow-ups only prepend 1 turn, and >100-doc KBs outgrow whole-doc prompts. *Next*: fuse local `fastembed` multilingual embeddings via RRF (0 API cost), heading-level table-safe chunking, and provider prompt caching.

---

## 8. AI Tool Disclosure

I used Antigravity (AI coding assistant) for code scaffolding, docstring standardization, test generation, and documentation preparation; I reviewed and validated all architecture decisions, dataset audit findings, and live OpenAI test outputs directly.
