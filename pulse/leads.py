"""
This module implements deterministic, precision-first lead extraction for customer messages.

Features:
- Extracts phone numbers across ASCII digits, Devanagari digits, Nepali/English number words, separators, and `+977`
- Validates Nepali mobile (`97`/`98` + 8 digits) and Kathmandu landline (`01` + 7 digits) formats from `business_profile.json`
- Rejects business contact numbers, order/membership IDs, and ambiguous multi-number/multi-branch turns
- Extracts `preferred_branch` across scripts with Nepali case-suffix stripping and phonetic matching
- Extracts customer `name` across English, Romanized Nepali, and Devanagari patterns from customer turns only

Dependencies:
    - pulse.textnorm: Devanagari digit and phonetic normalization
    - Standard library (`json`, `re`, `dataclasses`, `pathlib`)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .textnorm import deva_digits_to_ascii, deva_to_latin, phonetic_key

ROOT = Path(__file__).resolve().parent.parent
PROFILE = json.loads((ROOT / "business_profile.json").read_text(encoding="utf-8"))

BRANCHES = next(f for f in PROFILE["lead_fields"] if f["key"] == "preferred_branch")["allowed_values"]
BUSINESS_NUMBERS = {re.sub(r"\D", "", n) for n in PROFILE["business_contact_numbers"]}

MOBILE_RE = re.compile(r"^9[78]\d{8}$")
LANDLINE_RE = re.compile(r"^01\d{7}$")


@dataclass
class Leads:
    """
    Holds extracted customer lead fields for a conversation.

    Attributes:
        name (str | None): Customer full name if stated.
        phone (str | None): Validated 10-digit Nepali mobile or 9-digit landline.
        preferred_branch (str | None): Normalized branch (`Thamel`, `Baluwatar`, or `Jhamsikhel`).
    """
    name: str | None = None
    phone: str | None = None
    preferred_branch: str | None = None

    def as_dict(self) -> dict:
        """
        Convert lead fields to a JSON-serializable dictionary.

        Returns:
            dict: Dictionary with `name`, `phone`, and `preferred_branch` keys.
        """
        return asdict(self)

    def merge(self, other: "Leads") -> None:
        """
        Merge newer non-null fields from `other` into this instance without erasing existing values.

        Args:
            other (Leads): Newly extracted lead fields from a later customer turn.
        """
        for k in ("name", "phone", "preferred_branch"):
            v = getattr(other, k)
            if v:
                setattr(self, k, v)


# --------------------------------------------------------------------------
# Phone
# --------------------------------------------------------------------------

_DIGIT_WORDS = {
    # romanized Nepali
    "sunya": "0", "shunya": "0", "sunna": "0", "suna": "0", "ek": "1", "euta": "1", "dui": "2",
    "do": "2", "tin": "3", "teen": "3", "char": "4", "chaar": "4", "panch": "5", "paanch": "5",
    "pach": "5", "chha": "6", "cha": "6", "chhah": "6", "sat": "7", "saat": "7", "aath": "8",
    "ath": "8", "nau": "9", "nou": "9",
    # English
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Devanagari
    "शून्य": "0", "सुन्य": "0", "एक": "1", "दुई": "2", "तीन": "3", "तिन": "3", "चार": "4",
    "पाँच": "5", "पाच": "5", "छ": "6", "सात": "7", "आठ": "8", "नौ": "9",
}

# Contexts where a long digit string is an identifier, not a phone number.
_ID_CONTEXT = re.compile(
    r"(order|invoice|txn|transaction|ref|reference|receipt|member(ship)?\s*(no|id|number)|"
    r"account|id\b|सदस्यता\s*नम्बर|अर्डर|बिल)",
    re.I,
)

# A run of digits that may be broken by spaces, dashes, dots, brackets or emoji.
# Letters end the run. `+977` / `977` country code is stripped later.
_DIGIT_RUN = re.compile(r"\+?\d(?:[^\w\n]{0,4}\d)+", re.U)


def _valid_phone(d: str) -> str | None:
    if d.startswith("977") and len(d) == 13:
        d = d[3:]
    if (MOBILE_RE.match(d) or LANDLINE_RE.match(d)) and d not in BUSINESS_NUMBERS:
        return d
    return None


def _candidates_from_digits(text: str):
    for m in _DIGIT_RUN.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        before = text[max(0, m.start() - 30) : m.start()]
        yield digits, before
        # a run that swallowed a neighbouring number: try 10-digit windows
        if len(digits) > 10 and not _valid_phone(digits):
            for i in range(len(digits) - 9):
                yield digits[i : i + 10], before


def _candidates_from_words(text: str):
    tokens = re.findall(r"[A-Za-z]+|[\u0900-\u097F]+|\d+", text)
    run: list[str] = []
    for tok in tokens + ["<end>"]:
        key = tok.lower()
        if key in _DIGIT_WORDS:
            run.append(_DIGIT_WORDS[key])
        elif tok.isdigit():
            run.append(tok)
        else:
            if run:
                yield "".join(run), ""
            run = []


def extract_phone(text: str) -> str | None:
    """
    Extract and validate a single customer phone number from `text`.

    Args:
        text (str): Customer message text.

    Returns:
        str | None: Normalized phone string if exactly one valid non-business number is found, else None.
    """
    text = deva_digits_to_ascii(text)
    found: list[str] = []
    for digits, before in list(_candidates_from_digits(text)) + list(_candidates_from_words(text)):
        if before and _ID_CONTEXT.search(before):
            continue
        p = _valid_phone(digits)
        if p and p not in found:
            found.append(p)
    # Two different valid numbers in one message is ambiguous: abstain.
    return found[0] if len(found) == 1 else None


# --------------------------------------------------------------------------
# Branch
# --------------------------------------------------------------------------

_BRANCH_KEYS = {b: {phonetic_key(b)} for b in BRANCHES}
_BRANCH_KEYS["Thamel"] |= {phonetic_key(deva_to_latin("थमेल")), "tamal"}
_BRANCH_KEYS["Baluwatar"] |= {phonetic_key(x) for x in ("baluatar", "baluwater", "baluwatar", "balwatar")}
_BRANCH_KEYS["Baluwatar"] |= {phonetic_key(deva_to_latin(x)) for x in ("बालुवाटार", "बालुवाटर", "बालुवटार")}
_BRANCH_KEYS["Jhamsikhel"] |= {phonetic_key(x) for x in ("jhamshikhel", "jhamsikel", "jhamsekhel", "jhamsikhe", "jhamsikhel")}
_BRANCH_KEYS["Jhamsikhel"] |= {phonetic_key(deva_to_latin(x)) for x in ("झम्सिखेल", "झमसिखेल", "झम्सीखेल")}

# Nepali case markers glued to the name: थमेलमा, बालुवाटारको, Thamel-ma
_SUFFIXES = ("मा", "को", "बाट", "सम्म", "ma", "ko", "bata", "samma")


def _strip_suffix(w: str) -> list[str]:
    out = [w]
    for s in _SUFFIXES:
        if w.endswith(s) and len(w) > len(s) + 2:
            out.append(w[: -len(s)])
    return out


def extract_branch(text: str) -> str | None:
    """
    Extract an unambiguous branch preference (`Thamel`, `Baluwatar`, or `Jhamsikhel`).

    Args:
        text (str): Customer message text in English, Devanagari, or Romanized Nepali.

    Returns:
        str | None: Canonical branch name if exactly one branch is referenced, else None.
    """
    hits: set[str] = set()
    for w in re.findall(r"[A-Za-z]+|[\u0900-\u097F]+", text):
        for v in _strip_suffix(w):
            latin = deva_to_latin(v) if re.match(r"[\u0900-\u097F]", v) else v
            k = phonetic_key(latin)
            for b, keys in _BRANCH_KEYS.items():
                if k in keys:
                    hits.add(b)
    # More than one branch named ("Thamel or Baluwatar?") -> no single preference.
    return hits.pop() if len(hits) == 1 else None


# --------------------------------------------------------------------------
# Name
# --------------------------------------------------------------------------

_NAME_STOP = {
    "looking", "moving", "interested", "a", "an", "the", "not", "here", "new", "planning",
    "trying", "going", "from", "calling", "student", "member", "pregnant", "fine", "ok",
    "okay", "sorry", "just", "also", "very", "so", "currently", "thinking",
}
_CAP = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"
_EN_PATTERNS = [
    re.compile(rf"\b(?i:my name is)\s+({_CAP})"),
    re.compile(rf"\b(?i:my name's)\s+({_CAP})"),
    re.compile(rf"\b(?:I'm|I am|(?i:this is)|(?i:it's))\s+({_CAP})"),
    re.compile(rf"\b(?i:name)\s*[:\-]\s*({_CAP})"),
]
# romanized: "mero naam Bikash Karki ho", "mero nam Rojina ho"
_ROMAN_PATTERN = re.compile(r"\bmero\s+naa?m\s+((?:[A-Za-z]+\s*){1,3}?)(?:\s+ho\b|[,.!?]|\s+(?:number|ra|and)\b|$)", re.I)
# Devanagari: "मेरो नाम सुमन थापा हो।", "मेरो नाम अनिता गुरुङ।"
_DEVA_PATTERN = re.compile(r"मेरो\s+नाम\s+((?:[\u0900-\u097F]+\s*){1,3}?)(?:\s*हो|[।,.!?]|$)")
_DEVA_STOP = {"हो", "छ", "र", "मेरो", "नम्बर"}


def _clean_en(name: str) -> str | None:
    parts = name.split()
    while parts and parts[-1].lower() in _NAME_STOP:
        parts.pop()
    if not parts or parts[0].lower() in _NAME_STOP:
        return None
    return " ".join(parts)


def extract_name(text: str) -> str | None:
    """
    Extract customer name from explicit self-introduction patterns across Devanagari, Romanized Nepali, and English.

    Args:
        text (str): Customer message text.

    Returns:
        str | None: Extracted customer name, or None if not stated.
    """
    m = _DEVA_PATTERN.search(text)
    if m:
        parts = [p for p in m.group(1).split() if p not in _DEVA_STOP]
        if parts:
            return " ".join(parts)
    m = _ROMAN_PATTERN.search(text)
    if m:
        parts = [p for p in m.group(1).split() if p.lower() not in {"ho", "ra", "number", "mero"}]
        if parts:
            return " ".join(p[:1].upper() + p[1:] for p in parts)
    for pat in _EN_PATTERNS:
        m = pat.search(text)
        if m:
            n = _clean_en(m.group(1))
            if n and n not in BRANCHES:
                return n
    return None


def extract_leads(text: str) -> Leads:
    """
    Extract all lead fields (`name`, `phone`, `preferred_branch`) from a single message.

    Args:
        text (str): Inbound customer message.

    Returns:
        Leads: Populated `Leads` object for this message.
    """
    return Leads(name=extract_name(text), phone=extract_phone(text), preferred_branch=extract_branch(text))


def leads_from_conversation(history: list[dict], message: str) -> Leads:
    """
    Aggregate lead fields across customer turns only (ignoring bot turns to prevent echo traps).

    Args:
        history (list[dict]): Prior conversation turns (`[{"role": ..., "text": ...}]`).
        message (str): Latest inbound customer message.

    Returns:
        Leads: Merged lead state across the conversation.
    """
    state = Leads()
    for turn in history or []:
        if turn.get("role") == "customer":
            state.merge(extract_leads(turn.get("text", "")))
    state.merge(extract_leads(message))
    return state
