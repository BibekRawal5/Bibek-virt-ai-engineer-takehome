"""
This module implements deterministic script detection, digit normalization, and cross-script phonetic keys.

Features:
- Devanagari vs. Latin script detection and counting
- Romanized-Nepali marker classification (`en`, `ne_deva`, `ne_latin`)
- Devanagari digit (`०-९`) to ASCII (`0-9`) conversion
- Loose Devanagari-to-Latin transliteration and shared phonetic key normalization

Dependencies:
    - Standard library only (`re`, `unicodedata`)
"""

from __future__ import annotations

import re
import unicodedata

DEVA_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def deva_digits_to_ascii(text: str) -> str:
    """
    Convert Devanagari digits (`०-९`) to ASCII digits (`0-9`).

    Args:
        text (str): Input string.

    Returns:
        str: String with Devanagari numerals translated to ASCII.
    """
    return text.translate(_DEVA_DIGITS)


def script_counts(text: str) -> tuple[int, int]:
    """
    Count Devanagari and Latin alphabetic characters in `text`.

    Args:
        text (str): Input string.

    Returns:
        tuple[int, int]: `(devanagari_count, latin_count)`.
    """
    return len(DEVA_RE.findall(text)), len(LATIN_RE.findall(text))


def dominant_script(text: str) -> str:
    """
    Determine the dominant writing script by character count.

    Args:
        text (str): Input string.

    Returns:
        str: `'devanagari'`, `'latin'`, or `'none'` if no alphabetic characters exist.
    """
    d, l = script_counts(text)
    if d == 0 and l == 0:
        return "none"
    return "devanagari" if d >= l else "latin"


# Function words that are near-certain markers of romanized Nepali. Kept short
# on purpose: each one is a word an English sentence will not contain.
_ROMAN_NE_MARKERS = {
    "cha", "chha", "chaa", "chhaina", "chaina", "ho", "hola", "ma", "mero", "naam", "nam",
    "kati", "kaha", "kahile", "kun", "ke", "garna", "garne", "garnu", "milcha", "milchha",
    "milne", "parcha", "parchha", "huncha", "hunchha", "hudaina", "khulcha", "khulchha",
    "tapai", "tapain", "hajur", "ra", "pani", "bata", "sanga", "lagi", "baje", "samma",
    "dinus", "dinuhos", "chahanchu", "chahancha", "ki", "ni", "aaune", "auna", "tirna",
    "baare", "bare", "liyeko", "chu", "chhu", "thiyo", "sakincha", "bhayo", "kasari",
    "chalauna", "sacho", "bhaneko", "malai", "hamro", "timro", "yo", "tyo",
}

_WORD_RE = re.compile(r"[A-Za-z]+|[\u0900-\u097F]+")


def reply_style(text: str) -> str:
    """
    Classify a customer message into target reply style (`en`, `ne_deva`, or `ne_latin`).

    Args:
        text (str): Inbound customer message.

    Returns:
        str: `'en'` (English), `'ne_deva'` (Devanagari), or `'ne_latin'` (Romanized Nepali).
    """
    if dominant_script(text) == "devanagari":
        return "ne_deva"
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    hits = sum(w in _ROMAN_NE_MARKERS for w in words)
    # one marker in a long English sentence ("ma" in "Ma'am") is not enough
    if hits >= 2 or (hits == 1 and len(words) <= 4):
        return "ne_latin"
    return "en"


def expected_script_for_style(style: str) -> str:
    """
    Map a reply style label to its expected output Unicode script.

    Args:
        style (str): Style (`'en'`, `'ne_deva'`, or `'ne_latin'`).

    Returns:
        str: `'devanagari'` or `'latin'`.
    """
    return "devanagari" if style == "ne_deva" else "latin"


# --------------------------------------------------------------------------
# Devanagari -> loose Latin, then a phonetic key shared by both scripts.
# Good enough to make "खुल्छ", "khulcha" and "khulchha" collide; not a
# general transliterator and not trying to be one.
# --------------------------------------------------------------------------

_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng", "च": "ch", "छ": "chh", "ज": "j",
    "झ": "jh", "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t",
    "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh",
    "म": "m", "य": "y", "र": "r", "ल": "l", "व": "w", "श": "sh", "ष": "sh", "स": "s",
    "ह": "h", "क़": "q", "ड़": "r", "ढ़": "rh", "फ़": "f", "ज़": "z",
}
_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e",
    "ऐ": "ai", "ओ": "o", "औ": "au", "ऍ": "e", "ऑ": "o",
}
_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai",
    "ो": "o", "ौ": "au", "ॅ": "e", "ॉ": "o",
}
_HALANT = "्"
_NASAL = {"ं": "n", "ँ": "n", "ः": "h"}


def deva_to_latin(word: str) -> str:
    """
    Loosely transliterate a Devanagari word into Latin characters for cross-script retrieval.

    Args:
        word (str): Single Devanagari word.

    Returns:
        str: Approximate Latin spelling with word-final schwa deletion.
    """
    word = unicodedata.normalize("NFC", word)
    out: list[str] = []
    chars = list(word)
    i = 0
    while i < len(chars):
        c = chars[i]
        if c in _CONS:
            out.append(_CONS[c])
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if nxt in _MATRAS:
                out.append(_MATRAS[nxt])
                i += 2
                continue
            if nxt == _HALANT:
                i += 2
                continue
            # inherent vowel, dropped word-finally (schwa deletion, Nepali style)
            if i + 1 < len(chars):
                out.append("a")
            i += 1
            continue
        if c in _VOWELS:
            out.append(_VOWELS[c])
        elif c in _NASAL:
            out.append(_NASAL[c])
        elif c in "०१२३४५६७८९":
            out.append(deva_digits_to_ascii(c))
        i += 1
    return "".join(out)


def phonetic_key(latin_word: str) -> str:
    """
    Normalize Romanized-Nepali spelling variations into a shared phonetic key.

    Features:
        - Collapses `chh`/`ch` -> `c`, `sh` -> `s`, `ph` -> `f`, and aspirates (`kh` -> `k`, etc.)
        - Normalizes long vowels (`aa` -> `a`, `ee` -> `i`, `oo` -> `u`) and `w`/`v` -> `b`
        - Deduplicates consecutive identical characters and drops trailing `'a'` on longer words

    Args:
        latin_word (str): Latin or transliterated word.

    Returns:
        str: Canonical phonetic key.
    """
    w = latin_word.lower()
    w = re.sub(r"[^a-z0-9]", "", w)
    if not w or w.isdigit():
        return w
    w = w.replace("chh", "c").replace("ch", "c")
    w = w.replace("sh", "s").replace("ph", "f")
    w = re.sub(r"([kgtdbjp])h", r"\1", w)
    w = w.replace("aa", "a").replace("ee", "i").replace("oo", "u").replace("ou", "au")
    w = w.replace("w", "b").replace("v", "b")
    w = re.sub(r"(.)\1+", r"\1", w)
    if len(w) > 3 and w.endswith("a"):
        w = w[:-1]
    return w


def word_keys(text: str) -> list[str]:
    """
    Generate cross-script phonetic keys for every word in `text`.

    Args:
        text (str): Input string in English, Devanagari, Romanized Nepali, or mixed script.

    Returns:
        list[str]: Ordered list of phonetic keys.
    """
    keys = []
    for w in _WORD_RE.findall(deva_digits_to_ascii(text)):
        latin = deva_to_latin(w) if DEVA_RE.match(w) else w
        k = phonetic_key(latin)
        if k:
            keys.append(k)
    return keys
