"""
This module implements a unified multi-provider LLM client with per-step token and cost accounting.

Features:
- Uniform completion and embedding interface over OpenAI, Anthropic, Gemini, and offline mock
- Per-step usage ledger separating input tokens, output tokens, latency, and USD cost
- Automatic model-specific handling (e.g., `gpt-6-luna` reasoning_effort, Gemini thinking_budget)
- Exponential backoff retries on transient rate limits or 5xx errors
- Tolerant JSON object parsing from model responses

Dependencies:
    - openai: OpenAI chat completions and embeddings SDK
    - anthropic: Anthropic Messages API SDK
    - google-genai: Google Gemini GenAI SDK
    - python-dotenv: Optional `.env` loading
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover
    pass

# Cheap, fast defaults for the engine. Override with *_MODEL env vars or --model.
DEFAULT_MODELS = {
    "openai": "gpt-6-luna",
    "anthropic": "claude-haiku-4-5",
    "gemini": "gemini-2.5-flash",
    "mock": "mock",
}

# USD per 1M tokens (input, output). Edit pricing.json to update; unknown models
# report tokens but cost=None rather than a made-up number.
_PRICING_FILE = ROOT / "pricing.json"


def load_pricing() -> dict[str, tuple[float, float]]:
    """
    Load per-million-token USD pricing for supported models from `pricing.json`.

    Returns:
        dict[str, tuple[float, float]]: Mapping of model name to `(input_usd, output_usd)`.
    """
    data = json.loads(_PRICING_FILE.read_text(encoding="utf-8"))
    return {k: (v["input"], v["output"]) for k, v in data["usd_per_million_tokens"].items()}


PRICING = load_pricing()


def price_for(model: str) -> tuple[float, float] | None:
    """
    Look up `(input_usd, output_usd)` per 1M tokens for an exact or snapshot-prefixed model name.

    Args:
        model (str): Model identifier string.

    Returns:
        tuple[float, float] | None: Input/output USD rates, or None if the model is unpriced.
    """
    if model in PRICING:
        return PRICING[model]
    # allow dated snapshots, e.g. gpt-4o-mini-2024-07-18 -> gpt-4o-mini
    best = None
    for name in PRICING:
        if model.startswith(name) and (best is None or len(name) > len(best)):
            best = name
    return PRICING[best] if best else None


# --------------------------------------------------------------------------
# Usage ledger
# --------------------------------------------------------------------------

@dataclass
class CallRecord:
    """
    Records token usage, latency, and computed USD cost for a single provider call.

    Attributes:
        step (str): Pipeline step label (e.g., `reply`, `generate_reply`, `judge_answerable`).
        provider (str): Provider identifier (`openai`, `anthropic`, `gemini`, `mock`).
        model (str): Model identifier used for the call.
        input_tokens (int): Prompt/input token count.
        output_tokens (int): Completion/output token count (including reasoning tokens).
        latency_s (float): Wall-clock call duration in seconds.
        estimated (bool): True when token counts are BPE-approximated in mock mode.
    """
    step: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    estimated: bool = False  # True when tokens are approximated (mock)

    @property
    def cost_usd(self) -> float | None:
        """
        Compute USD cost for this call using `pricing.json`.

        Returns:
            float | None: Cost in USD, or None if `self.model` is not in `pricing.json`.
        """
        p = price_for(self.model)
        if p is None:
            return None
        return (self.input_tokens * p[0] + self.output_tokens * p[1]) / 1_000_000


@dataclass
class Ledger:
    """
    Collects `CallRecord` entries across a single message turn or evaluation run.

    Attributes:
        calls (list[CallRecord]): Ordered list of recorded provider calls.
    """
    calls: list[CallRecord] = field(default_factory=list)

    def add(self, rec: CallRecord) -> None:
        """
        Append a `CallRecord` to the ledger.

        Args:
            rec (CallRecord): Recorded provider call entry.
        """
        self.calls.append(rec)

    def as_dicts(self) -> list[dict]:
        """
        Serialize all recorded calls to JSON-ready dictionaries.

        Returns:
            list[dict]: List of call metadata dictionaries.
        """
        return [
            {
                "step": c.step,
                "provider": c.provider,
                "model": c.model,
                "input_tokens": c.input_tokens,
                "output_tokens": c.output_tokens,
                "cost_usd": c.cost_usd,
                "latency_s": round(c.latency_s, 3),
                "estimated": c.estimated,
            }
            for c in self.calls
        ]


def approx_tokens(text: str) -> int:
    """
    Estimate BPE token count for offline mock runs, accounting for denser Devanagari tokenization.

    Args:
        text (str): Input or output text string.

    Returns:
        int: Approximate token count (>= 1).
    """
    deva = len(re.findall(r"[\u0900-\u097F]", text))
    return max(1, (len(text) - deva) // 4 + deva // 1)


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------

def detect_provider(requested: str | None = None) -> str:
    """
    Resolve which LLM provider to use from explicit request, env var, or available API keys.

    Args:
        requested (str | None): Explicit provider override (`openai`, `anthropic`, `gemini`, `mock`).

    Returns:
        str: Resolved provider name, falling back to `mock` if no keys are configured.
    """
    requested = (requested or os.environ.get("PROVIDER", "")).strip().lower()
    if requested:
        return requested
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    return "mock"


class LLM:
    """
    Unified client wrapping OpenAI, Anthropic, Gemini, and an offline mock with step-level tracking.

    Features:
        - Auto-detects provider SDK from environment keys or explicit argument
        - Supports `gpt-6*` `reasoning_effort`, OpenAI/Gemini JSON mode, and Gemini thinking budget
        - Records every invocation into a caller-supplied `Ledger`

    Attributes:
        provider (str): Active provider name (`openai`, `anthropic`, `gemini`, `mock`).
        model (str): Resolved model identifier.
    """

    def __init__(self, provider: str | None = None, model: str | None = None, mock_fn=None) -> None:
        """
        Initialize the provider SDK client.

        Args:
            provider (str | None): Optional provider name override.
            model (str | None): Optional model identifier override.
            mock_fn (Callable | None): Optional `(prompt, system, step) -> str` mock callback.
        """
        self.provider = detect_provider(provider)
        env_model = os.environ.get(f"{self.provider.upper()}_MODEL")
        self.model = model or env_model or DEFAULT_MODELS.get(self.provider, "")
        self._mock_fn = mock_fn
        if self.provider == "openai":
            if not os.environ.get("OPENAI_API_KEY"):
                sys.exit("PROVIDER=openai but OPENAI_API_KEY is not set.")
            from openai import OpenAI

            self._client = OpenAI()
        elif self.provider == "anthropic":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                sys.exit("PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
            import anthropic

            self._client = anthropic.Anthropic()
        elif self.provider == "gemini":
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                sys.exit("PROVIDER=gemini but GEMINI_API_KEY is not set.")
            from google import genai

            self._client = genai.Client(api_key=key)
        elif self.provider == "mock":
            self.model = "mock"
        else:
            sys.exit(f"Unknown provider {self.provider!r}; use openai | anthropic | gemini | mock")

    @property
    def is_mock(self) -> bool:
        """
        Check whether this client is running in offline mock mode.

        Returns:
            bool: True if provider is `mock`.
        """
        return self.provider == "mock"

    def complete(
        self,
        prompt: str,
        ledger: Ledger,
        step: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> str:
        """
        Execute a text completion call with retries and record usage into `ledger`.

        Args:
            prompt (str): User prompt text.
            ledger (Ledger): Usage ledger for attributing this call.
            step (str): Logical step name (e.g., `reply`, `judge_answerable`).
            system (str | None): Optional system instruction.
            temperature (float): Sampling temperature when supported by the model.
            max_tokens (int): Maximum completion tokens.
            json_mode (bool): Request structured JSON output where supported.

        Returns:
            str: Trimmed text response from the model.
        """
        t0 = time.perf_counter()
        if self.is_mock:
            text = self._mock_fn(prompt, system or "", step) if self._mock_fn else "{}"
            ledger.add(CallRecord(step, "mock", "mock", approx_tokens((system or "") + prompt),
                                  approx_tokens(text), time.perf_counter() - t0, estimated=True))
            return text

        last_err = None
        for attempt in range(4):
            try:
                text, tin, tout = self._call(prompt, system, temperature, max_tokens, json_mode)
                ledger.add(CallRecord(step, self.provider, self.model, tin, tout, time.perf_counter() - t0))
                return text
            except Exception as e:  # rate limits, transient 5xx
                last_err = e
                if attempt == 3:
                    break
                time.sleep(1.5 * 2**attempt)
        raise RuntimeError(f"{self.provider} call failed after retries: {last_err}")

    # -- per-provider plumbing ---------------------------------------------
    def _call(self, prompt, system, temperature, max_tokens, json_mode):
        if self.provider == "openai":
            msgs = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": prompt}
            ]
            kwargs = dict(model=self.model, messages=msgs, max_completion_tokens=max_tokens)
            # gpt-6* models support reasoning_effort; custom temperature is rejected when reasoning is enabled
            if self.model.startswith("gpt-6"):
                effort = os.environ.get("OPENAI_REASONING_EFFORT", "none").strip().lower()
                kwargs["reasoning_effort"] = effort
                if effort == "none":
                    kwargs["temperature"] = temperature
            elif not re.match(r"^(o\d|gpt-5)", self.model):
                kwargs["temperature"] = temperature
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            r = self._client.chat.completions.create(**kwargs)
            u = r.usage
            return (r.choices[0].message.content or "").strip(), u.prompt_tokens, u.completion_tokens

        if self.provider == "anthropic":
            kwargs = dict(model=self.model, max_tokens=max_tokens, temperature=temperature,
                          messages=[{"role": "user", "content": prompt}])
            if system:
                kwargs["system"] = system
            r = self._client.messages.create(**kwargs)
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
            return text, r.usage.input_tokens, r.usage.output_tokens

        # gemini
        from google.genai import types

        cfg = dict(temperature=temperature, max_output_tokens=max_tokens)
        if system:
            cfg["system_instruction"] = system
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        budget = os.environ.get("GEMINI_THINKING_BUDGET", "0" if "flash" in self.model else "")
        if budget != "":
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=int(budget))
        r = self._client.models.generate_content(
            model=self.model, contents=prompt, config=types.GenerateContentConfig(**cfg)
        )
        um = r.usage_metadata
        tin = um.prompt_token_count or 0
        # thinking tokens are billed as output
        tout = (um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
        return (r.text or "").strip(), tin, tout

    # -- embeddings (optional retriever) -------------------------------------
    def embed(self, texts: list[str], ledger: Ledger | None, step: str) -> list[list[float]]:
        """
        Generate dense embedding vectors for a batch of texts using OpenAI or Gemini.

        Args:
            texts (list[str]): Input strings to embed.
            ledger (Ledger | None): Optional ledger for tracking embedding token usage.
            step (str): Logical step name for ledger attribution.

        Returns:
            list[list[float]]: Embedding vectors corresponding to `texts`.
        """
        t0 = time.perf_counter()
        if self.provider == "openai":
            m = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
            r = self._client.embeddings.create(model=m, input=texts)
            vecs = [d.embedding for d in r.data]
            tin = r.usage.prompt_tokens
        elif self.provider == "gemini":
            m = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")
            r = self._client.models.embed_content(model=m, contents=texts)
            vecs = [e.values for e in r.embeddings]
            tin = sum(approx_tokens(t) for t in texts)
        else:
            raise RuntimeError(f"No embedding endpoint wired for provider {self.provider!r}")
        if ledger is not None:
            ledger.add(CallRecord(step, self.provider, m, tin, 0, time.perf_counter() - t0,
                                  estimated=self.provider == "gemini"))
        return vecs


def parse_json_object(text: str) -> dict:
    """
    Extract and parse the first JSON object from model output, tolerating markdown fences or prose.

    Args:
        text (str): Raw completion text.

    Returns:
        dict: Parsed dictionary, or `{}` if no valid JSON object is found.
    """
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}
    return {}
