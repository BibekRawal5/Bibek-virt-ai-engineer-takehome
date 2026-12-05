"""
This module adapts `baseline.py` to run unmodified through the shared `LLM` provider and `Ledger` layer.

Features:
- Preserves exact prompts, retrieval, temperatures, and control flow from `baseline.py`
- Enables running the baseline across OpenAI, Anthropic, Gemini, and mock backends
- Attributes every baseline provider call to its pipeline step (`extract_fields`, `generate_reply`, `detect_language`, `translate`, `shorten`)

Dependencies:
    - baseline: Original unmodified baseline pipeline
    - pulse.providers: Shared `LLM` client and `Ledger`
"""

from __future__ import annotations

import os
import re
import time

import baseline as B

from .providers import LLM, Ledger

BASELINE_MODELS = {  # the baseline hardcodes a large model on purpose
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-5-5",
    "gemini": "gemini-2.5-pro",
    "mock": "mock",
}


def _step_of(prompt: str) -> str:
    if prompt.startswith("You are a data extraction assistant"):
        return "extract_fields"
    if prompt.startswith("What language is this message"):
        return "detect_language"
    if prompt.startswith("Translate the reply"):
        return "translate"
    if prompt.startswith("Rewrite the reply"):
        return "shorten"
    return "generate_reply"


class _ShimProvider:
    """
    Adapter mimicking `baseline.Provider` while routing calls through `pulse.providers.LLM`.

    Attributes:
        llm (LLM): Shared multi-provider client instance.
        name (str): Active provider name.
        model (str): Active model identifier.
        mock (bool): Whether running in offline mock mode.
    """

    def __init__(self, llm: LLM, ledger_ref: list) -> None:
        """
        Initialize the baseline provider shim.

        Args:
            llm (LLM): Shared `LLM` client.
            ledger_ref (list): Single-element mutable reference holding the active turn's `Ledger`.
        """
        self.llm = llm
        self.name = llm.provider
        self.model = llm.model
        self.mock = llm.is_mock
        self._ledger_ref = ledger_ref

    def complete(self, prompt: str, usage: "B.Usage", temperature: float = 0.7) -> str:
        """
        Forward a baseline completion call to `LLM` and update both `usage` and the step `Ledger`.

        Args:
            prompt (str): Prompt constructed by `baseline.py`.
            usage (B.Usage): Baseline cumulative token counter.
            temperature (float): Sampling temperature passed by `baseline.py`.

        Returns:
            str: Model completion text.
        """
        ledger: Ledger = self._ledger_ref[0]
        before = len(ledger.calls)
        text = self.llm.complete(prompt, ledger, _step_of(prompt), temperature=temperature, max_tokens=1024)
        rec = ledger.calls[before]
        usage.add(rec.input_tokens + rec.output_tokens)
        return text


class BaselineEngine:
    """
    Runs the unmodified `baseline.py` pipeline behind the unified harness interface.

    Features:
        - Supports OpenAI, Anthropic, Gemini, and mock backends
        - Captures per-step token/cost metrics without altering baseline behavior

    Attributes:
        name (str): Engine identifier (`"baseline"`).
        llm (LLM): Underlying provider client.
        kb (list): Raw KB documents loaded by `baseline.load_kb()`.
    """
    name = "baseline"

    def __init__(self, provider: str | None = None, model: str | None = None) -> None:
        """
        Initialize the baseline engine wrapper.

        Args:
            provider (str | None): Provider override (`openai`, `anthropic`, `gemini`, `mock`).
            model (str | None): Optional model override (`BASELINE_MODEL` env var otherwise).
        """
        llm = LLM(provider, model or os.environ.get("BASELINE_MODEL") or BASELINE_MODELS.get(provider or "", None),
                  mock_fn=lambda p, s, st: B._mock_reply(p))
        if model is None and not os.environ.get("BASELINE_MODEL"):
            llm.model = BASELINE_MODELS.get(llm.provider, llm.model)
        self.llm = llm
        self._ledger_ref = [Ledger()]
        self.provider = _ShimProvider(llm, self._ledger_ref)
        self.kb = B.load_kb()

    def describe(self) -> dict:
        """
        Return engine metadata for reporting.

        Returns:
            dict: Engine name, provider, and model identifier.
        """
        return {"engine": "baseline", "provider": self.llm.provider, "model": self.llm.model}

    def handle(self, record: dict) -> dict:
        """
        Process one conversation record using `baseline.handle_message`.

        Args:
            record (dict): Dataset item containing `message` and `history`.

        Returns:
            dict: Standardized engine output dictionary with reply, leads, retrieved docs, and calls.
        """
        ledger = Ledger()
        self._ledger_ref[0] = ledger
        conv = B.Conversation(history=list(record.get("history") or []))
        t0 = time.perf_counter()
        out = B.handle_message(self.provider, self.kb, conv, record["message"])
        latency = time.perf_counter() - t0
        retrieved = []
        for tag in out["retrieved"]:
            m = re.match(r"\[(.+?)#\d+\]", tag)
            if m and m.group(1) not in retrieved:
                retrieved.append(m.group(1))
        lead = {k: (str(v) if v not in (None, "", "null") else None) for k, v in out["lead_fields"].items()}
        return {
            "reply": out["reply"],
            "lead_fields": lead,
            "route": "llm",
            "retrieved": retrieved,
            "answerable": None,
            "calls": ledger.as_dicts(),
            "latency_s": round(latency, 3),
        }
