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

1. **Script & style detection (`pulse/textnorm.py`) → 0 calls (was 60).** Devanagari/Latin character counts plus Romanized-Nepali markers (`cha`, `kati`, `milcha`, `khulcha`) achieve **100.0% script match** across all 60 messages (`en`, `ne_deva`, `ne_latin`, `mixed`).
2. **Translation & shortening → 0 calls (was 40 + 25 = 65).** Folding target script and a 320-char budget into the single `reply` prompt saved $0.0706 in the baseline run alone and eliminated baseline's `ne_latin` translation failures (13.3% → 100%).
3. **Lead extraction (`pulse/leads.py`) → 0 calls (was 60 at `temperature=0.7`).** Customer-turns-only parsing prevents `c040` bot-echo traps. Phone extraction transliterates `०-९`, parses Nepali number words (`c050`), strips separators/`+977`, enforces `97`/`98` mobile and `01` landline rules, and rejects ID contexts (`Order id`, `PF-`) and business numbers. Branch extraction uses phonetic keys + Nepali case-suffix stripping (`-मा`, `-ma`). Result: **100% P / 100% R** across all three fields (vs. baseline's 13–25% F1 when `gpt-4o` wrapped JSON in fences or accepted invalid `1234567890`). A guarded `name` fallback in the `reply` JSON only triggers when regex returns `None` and the first token appears verbatim in the customer message.
4. **Retrieval (`pulse/retrieval.py`) → 0 calls.** The 25 KB files are small (max ~3.1 KB), so 800-char slicing only broke tables (`04-membership-pricing.md`). I index **whole documents** grouped into **EN/NE twin families** (passing canonical EN + adding NE twin for `ne_deva`), scored by BM25 over cross-script phonetic keys (`खुल्छ`/`khulcha`/`khulchha` → `kulc`), a bilingual concept lexicon (`aaitabar` → `#sunday`/`#weekday`), and H1 title boosting. Startup indexing takes **29.5 ms, 0 API calls** (rebuilt only on `kb/` edits). Ablation (`results/retrieval_ablation.md`): raw words **70.0%** eval Hit@3 (59.4% held-out) → +phonetic **77.5%** (71.9%) → +lexicon + title boost **100.0% (0.875 MRR)** and **100.0% (0.880 MRR)** on the 32-query held-out set (`evals/retrieval_heldout.jsonl`).
5. **Fast-path routing (`pulse/engine.py`) → 0 calls on 11/60 messages.** Regex guards resolve prompt injections (`c013`, `c060`), personal account/billing lookups (`c009`, `c030`, `c032`), and no-question lead/thanks turns (`c010`, `c022`, `c040`, `c043`, `c050`, `c057`), lowering calls from **1.00 → 0.82/msg** with **0%** false refusals on fast-paths.

---

## 5. Flaws Found in the Labelled Data (`results/label_audit.md`)

Running `python -m evals.audit_labels` against `kb/` and `business_profile.json` caught **4 label errors** (applied in `evals/label_corrections.json`; `conversations.jsonl` stays untouched and `eval.py` reports both scores):
- **`c009` (`phone`)**: `"Order id 7781920334..."` is an order ID and fails the `97`/`98`/`01` rule; corrected to `null`.
- **`c030` (`kb_answerable`)**: Account-expiry query (`PF-20481`) labelled `true` with `kb_doc_ids: []` and an invented `"42 days remaining"`; corrected to `false`.
- **`c041` (`reference_answer`)**: Quotes monthly Plus as **NPR 4,500**; `04-membership-pricing.md` and `05-mulya-suchi-ne.md` both state **NPR 5,200** (caught strictly because `4,500 = 3,500 + 1,000`).
- **`c059` (`reference_answer`)**: Claims branches close for **5 days** of Dashain; `03-opening-hours.md` says only the **first day** (and notably `03-opening-hours.md` itself conflicts culturally by saying *"first day of Dashain (Ghatasthapana is a normal day)"*, while `06-samaya-ne.md` omits holidays).
- *Also noted*: `c016` omits `04-membership-pricing.md` from `kb_doc_ids`; `business_profile.json` says `Sun-Fri` escalation hours while `25-contact.md` says `Mon-Fri` landline; `README.md` says 10-digit phones while `business_profile.json` allows 9-digit `01` landlines.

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
