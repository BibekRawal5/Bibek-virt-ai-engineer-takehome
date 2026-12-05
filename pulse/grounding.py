"""
This module implements deterministic numeric and time grounding checks for chatbot replies.

Features:
- Extracts times (`HH:MM`, 12h/24h equivalents, Nepali/English hour markers) and numeric values
- Supports simple derived arithmetic over KB prices (e.g., base plan + surcharge, percentage discounts)
- Flags unsupported prices, times, or counts both at runtime and during evaluation

Dependencies:
    - pulse.textnorm: Devanagari digit normalization
    - Standard library (`re`, `itertools`)
"""

from __future__ import annotations

import re
from itertools import combinations

from .textnorm import deva_digits_to_ascii

_TIME = re.compile(r"\b(\d{1,2})[:.](\d{2})\b")
_HOUR = re.compile(r"\b(\d{1,2})\s*(?:baje|बजे|am|pm|o'?clock)", re.I)
_NUM = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?")
_EMAIL_URL = re.compile(r"\S+@\S+|https?://\S+")

# Unambiguous number words (romanized Nepali, English, Devanagari). Ambiguous
# ones ("cha" = is / six, "do" = two / do) are deliberately left out.
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "dui": 2, "teen": 3, "tin": 3, "chaar": 4, "char": 4, "paanch": 5, "panch": 5, "saat": 7,
    "aath": 8, "nau": 9, "das": 10, "teenai": 3,
    "दुई": 2, "तीन": 3, "तिन": 3, "चार": 4, "पाँच": 5, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
}


def _clean(text: str) -> str:
    return _EMAIL_URL.sub(" ", deva_digits_to_ascii(text))


def extract_numbers(text: str, with_words: bool = False) -> tuple[set[str], set[float]]:
    """
    Extract normalized time expressions (`H:MM`) and numeric amounts from text.

    Args:
        text (str): Input string (digits may be Devanagari or comma-grouped).
        with_words (bool): If True, also parse unambiguous English/Nepali number words.

    Returns:
        tuple[set[str], set[float]]: `(times_set, numbers_set)`.
    """
    t = _clean(text)
    times = {f"{int(h)}:{m}" for h, m in _TIME.findall(t)}
    t = _TIME.sub(" ", t)
    times |= {f"{int(h)}:00" for h in _HOUR.findall(t)}
    t = _HOUR.sub(" ", t)
    nums = {float(n.replace(",", "")) for n in _NUM.findall(t)}
    if with_words:
        for w in re.findall(r"[A-Za-z]+|[\u0900-\u097F]+", t):
            if w.lower() in NUMBER_WORDS:
                nums.add(float(NUMBER_WORDS[w.lower()]))
    return times, nums


def _evidence(context: str, message: str = "", with_words: bool = False, derived_ok: bool = True) -> tuple[set[str], set[float]]:
    times, nums = extract_numbers(context, with_words)
    m_times, m_nums = extract_numbers(message, with_words)
    # 24h <-> 12h: the English KB says 19:00, a Nepali reply says beluka 7:00
    for t in list(times):
        h, m = t.split(":")
        h = int(h)
        times.add(f"{h % 12 or 12}:{m}")
    derived: set[float] = set()
    if not derived_ok:
        return times | m_times, nums | m_nums
    # Arithmetic only over money-sized amounts (>= 100): "8,500 + 500 surcharge"
    # is a legitimate derived claim, "6 - 1 = 5 days" is not.
    base = sorted(n for n in nums if n >= 100)
    for a, b in combinations(base, 2):
        derived.add(a + b)
        derived.add(abs(a - b))
    for p in (n for n in nums if 0 < n <= 100):
        for a in base:
            derived.add(round(a * p / 100, 2))
            derived.add(round(a * (100 - p) / 100, 2))
    return times | m_times, nums | derived | m_nums


def unsupported_numbers(reply: str, context: str, message: str = "", with_words: bool = False,
                        derived_ok: bool = True) -> list[str]:
    """
    Find times or numbers in `reply` not supported by `context`, `message`, or KB arithmetic.

    Args:
        reply (str): Candidate reply text.
        context (str): Retrieved knowledge-base context.
        message (str): Original customer message (numbers echoed from user are allowed).
        with_words (bool): Whether to parse number words alongside digits.
        derived_ok (bool): Whether sums/differences/percentages over KB amounts >= 100 are allowed.

    Returns:
        list[str]: Sorted list of unsupported times and numbers.
    """
    r_times, r_nums = extract_numbers(reply, with_words)
    e_times, e_nums = _evidence(context, message, with_words, derived_ok)
    bad = [t for t in sorted(r_times) if t not in e_times]
    bad += [f"{n:g}" for n in sorted(r_nums) if n not in e_nums]
    return bad
