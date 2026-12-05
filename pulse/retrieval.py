"""
This module implements zero-call cross-script BM25 retrieval over twin-grouped KB documents.

Features:
- Indexes whole Markdown documents rather than fixed-size chunks to preserve pricing/policy tables
- Groups English and Nepali Devanagari twin documents into canonical policy families
- Maps English, Devanagari, and Romanized Nepali into a shared phonetic + concept token space
- Boosts H1 document titles and applies relative score cutoffs with zero provider calls

Dependencies:
    - pulse.textnorm: Cross-script phonetic keys and Devanagari transliteration
    - Standard library (`math`, `re`, `collections`, `dataclasses`, `pathlib`)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .textnorm import deva_digits_to_ascii, deva_to_latin, phonetic_key, word_keys

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "kb"

# English doc -> its Devanagari twin. Tenant metadata, maintained with the KB.
TWINS = {
    "03-opening-hours.md": "06-samaya-ne.md",
    "04-membership-pricing.md": "05-mulya-suchi-ne.md",
    "07-free-trial.md": "08-nishulka-parikshan-ne.md",
    "11-personal-training.md": "12-vyaktigat-prashikshan-ne.md",
    "13-payment-methods.md": "14-bhuktani-ne.md",
    "16-cancellation-refund.md": "17-rad-ra-firta-ne.md",
    "22-women-only-hours.md": "23-mahila-samaya-ne.md",
}

# Concept lexicon: surface forms in English, romanized Nepali and Devanagari
# that should match each other. Built from the KB's own vocabulary plus common
# romanized spellings; see NOTES.md for how it was checked against a held-out
# query set rather than only the eval set.
CONCEPTS: dict[str, list[str]] = {
    "price": ["price", "prices", "cost", "costs", "fee", "fees", "charge", "charges", "npr",
              "rupees", "rs", "much", "parcha", "parchha", "parxa", "lagcha", "lagchha",
              "shulka", "sulka", "mulya", "paisa", "rate", "expensive", "cheap", "sasto",
              "mahango", "पर्छ", "लाग्छ", "शुल्क", "मूल्य", "पैसा", "रुपैयाँ", "महँगो", "सस्तो"],
    "plan": ["membership", "plan", "plans", "package", "monthly", "month", "months", "year",
             "annual", "basic", "plus", "premium", "sadasyata", "yojana", "mahina", "mahinako",
             "masik", "barsa", "join", "bharna", "सदस्यता", "योजना", "महिना", "महिनाको",
             "मासिक", "वर्ष", "बेसिक", "प्लस", "प्रिमियम", "भर्ना"],
    "discount": ["discount", "discounts", "offer", "offers", "deal", "chhut", "chut", "student",
                 "college", "couple", "referral", "refer", "vidyarthi", "छुट", "विद्यार्थी",
                 "जोडी", "अफर"],
    "hours": ["hours", "open", "opening", "opens", "close", "closing", "closed", "time",
              "timing", "timings", "khulcha", "khulchha", "khulne", "khulla", "banda", "baje",
              "samaya", "खुल्छ", "खुल्ने", "बन्द", "बजे", "समय"],
    "holiday": ["holiday", "holidays", "dashain", "tihar", "festival", "laxmi", "puja",
                "ghatasthapana", "newyear", "chhutti", "bida", "दशैं", "दशैँ", "तिहार",
                "बिदा", "चाड"],
    "sunday": ["sunday", "aaitabar", "aitabar", "aitbar", "आइतबार"],
    "monday": ["monday", "sombar", "somabar", "सोमबार"],
    "tuesday": ["tuesday", "mangalbar", "mangalbaar", "मङ्गलबार", "मंगलबार"],
    "wednesday": ["wednesday", "budhabar", "budhbar", "बुधबार"],
    "thursday": ["thursday", "bihibar", "bihibaar", "बिहीबार", "बिहिबार"],
    "friday": ["friday", "sukrabar", "shukrabar", "शुक्रबार"],
    "saturday": ["saturday", "sanibar", "shanibar", "शनिबार"],
    "weekday": ["weekday", "weekdays", "weekend", "weekends", "karyadin", "कामकाजको", "कार्यदिन"],
    "trial": ["trial", "trials", "try", "parikshan", "nishulka", "free", "परीक्षण", "निःशुल्क",
              "नि:शुल्क"],
    "class": ["class", "classes", "kaksha", "group", "yoga", "hiit", "zumba", "spin", "cycling",
              "strength", "boxing", "mma", "crossfit", "pilates", "aerial", "online", "recorded",
              "mobility", "schedule", "क्लास", "कक्षा", "योग", "जुम्बा", "बक्सिङ"],
    "pt": ["personal", "trainer", "trainers", "training", "pt", "session", "sessions", "coach",
           "prashikshan", "prasikshan", "प्रशिक्षण", "ट्रेनर", "सत्र", "प्रशिक्षक"],
    "payment": ["pay", "payment", "payments", "paying", "paid", "tirna", "tirne", "bhuktani",
                "esewa", "khalti", "fonepay", "card", "cards", "visa", "mastercard", "cash",
                "nagad", "bank", "ime", "amex", "cheque", "instalment", "instalments",
                "installment", "emi", "kista", "kistama", "invoice", "vat", "तिर्न", "तिर्ने",
                "भुक्तानी", "इसेवा", "खल्ती", "नगद", "किस्ता", "किस्तामा", "किस्ताबन्दी", "कार्ड"],
    "freeze": ["freeze", "freezing", "pause", "hold", "travel", "sthagit", "स्थगित", "रोक्न"],
    "refund": ["refund", "refunds", "refundable", "cancel", "cancellation", "money", "back",
               "firta", "rad", "फिर्ता", "रद्द"],
    "transfer": ["transfer", "transferring", "hastantaran", "हस्तान्तरण"],
    "amenity": ["sauna", "steam", "shower", "showers", "locker", "lockers", "changing", "towel",
                "cafe", "protein", "supplement", "supplements", "facility", "facilities",
                "plunge", "water", "suvidha", "सौना", "लकर", "सुविधा", "प्रोटिन", "सप्लिमेन्ट"],
    "parking": ["parking", "park", "car", "cars", "bike", "scooter", "vehicle", "wheeler",
                "gadi", "motorcycle", "पार्किङ", "गाडी"],
    "age": ["age", "years", "old", "child", "children", "kid", "kids", "son", "daughter", "teen",
            "teenager", "chhora", "chhori", "umer", "उमेर", "छोरा", "छोरी", "बालबालिका"],
    "health": ["health", "medical", "doctor", "pregnant", "pregnancy", "injury", "injured",
               "knee", "back", "physiotherapy", "physio", "rehab", "parq", "heart", "pressure",
               "surgery", "garbhawati", "गर्भवती", "स्वास्थ्य", "चिकित्सक", "डाक्टर"],
    "women": ["women", "woman", "ladies", "lady", "female", "mahila", "keti", "महिला"],
    "corporate": ["corporate", "company", "staff", "employees", "employee", "office", "team",
                  "karmachari", "कर्पोरेट", "कर्मचारी", "कम्पनी"],
    "contact": ["contact", "phone", "call", "email", "whatsapp", "viber", "landline", "reach",
                "sampark", "सम्पर्क", "फोन", "इमेल"],
    # "branch"/"शाखा" deliberately excluded: every doc says it, so it carries no signal.
    "location": ["location", "locations", "address", "addresses", "where", "located",
                 "kaha", "kahan", "thegana", "pokhara", "chitwan",
                 "biratnagar", "valley", "शाखा", "ठेगाना", "कहाँ", "पोखरा"],
    "sport": ["pool", "swimming", "swim", "tennis", "cricket", "bootcamp", "outdoor", "pokhari",
              "पौडी", "स्विमिङ"],
}

_STOP_EN = set(
    "a an the is are am was were be been do does did have has had i you we they he she it my "
    "your our their me us them to of in on at for with and or but if so can could would should "
    "will what which who whom how when where why there here this that these those any some all "
    "please hi hello thanks thank sir madam ok okay yes no not just also about get gym".split()
)
_STOP_NE_LATIN = set(
    "ma ho cha chha chhaina chaina ko ki ra pani le lai ni ta nai kun ke kati yo tyo mero "
    "tapai tapain hajur hamro malai garna garne gar milcha milchha milne huncha hunchha ho "
    "samma dekhi bhanda".split()
)
_STOP_DEVA = set("म मेरो हो छ छन् को का की र पनि ले लाई मा कुन के कति यो त्यो हुन्छ गर्न मिल्छ".split())

STOP_KEYS = {phonetic_key(w) for w in _STOP_EN | _STOP_NE_LATIN} | {
    phonetic_key(deva_to_latin(w)) for w in _STOP_DEVA
}


def _key_of(surface: str) -> str:
    s = deva_digits_to_ascii(surface)
    return phonetic_key(deva_to_latin(s) if re.match(r"[\u0900-\u097F]", s) else s)


CONCEPT_OF_KEY: dict[str, set[str]] = {}
_DAYS = {"sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"}
for _c, _forms in CONCEPTS.items():
    for _f in _forms:
        # a named day is also evidence of the broader "which days" topic
        CONCEPT_OF_KEY.setdefault(_key_of(_f), set()).update({_c, "weekday"} if _c in _DAYS else {_c})

_SUFFIXES = ("मा", "को", "बाट", "सम्म", "लाई", "ma", "ko", "bata", "samma", "lai")


def _variants(raw: str) -> list[str]:
    out = [raw]
    for s in _SUFFIXES:
        if raw.endswith(s) and len(raw) > len(s) + 2:
            out.append(raw[: -len(s)])
    return out


@dataclass(frozen=True)
class RetrieverConfig:
    """
    Feature toggles and weights for retrieval tokenization and ablation experiments.

    Attributes:
        phonetic (bool): Map words to cross-script phonetic keys.
        concepts (bool): Emit shared bilingual `#concept` tokens from `CONCEPTS`.
        concept_weight (int): Repetition multiplier for emitted concept tokens.
        stopwords (bool): Filter English, Devanagari, and Romanized-Nepali stopwords.
        title_boost (int): Repetition multiplier for tokens in a document's H1 heading.
    """
    phonetic: bool = True     # map words to cross-script phonetic keys
    concepts: bool = True     # add concept tokens from the lexicon
    concept_weight: int = 2   # concept tokens are repeated this many times
    stopwords: bool = True
    title_boost: int = 3      # tokens of a doc's H1 title count this many times


def tokenize(text: str, cfg: RetrieverConfig = RetrieverConfig()) -> list[str]:
    """
    Tokenize text into cross-script phonetic keys and optional bilingual concept tags.

    Args:
        text (str): Input query or document text.
        cfg (RetrieverConfig): Tokenization configuration.

    Returns:
        list[str]: Normalized token stream for BM25 indexing or querying.
    """
    toks: list[str] = []
    raw_words = re.findall(r"[A-Za-z]+|[\u0900-\u097F]+|\d+", deva_digits_to_ascii(text))
    for raw in raw_words:
        if not cfg.phonetic:
            w = raw.lower()
            if not (cfg.stopwords and w in _STOP_EN):
                toks.append(w)
            continue
        keys = {_key_of(v) for v in _variants(raw)}
        main = _key_of(raw)
        if cfg.stopwords and main in STOP_KEYS:
            continue
        if main:
            toks.append(main)
        if cfg.concepts:
            concepts = set()
            for k in keys:
                concepts |= CONCEPT_OF_KEY.get(k, set())
            for c in concepts:
                toks.extend([f"#{c}"] * cfg.concept_weight)
    return toks


def query_concepts(text: str) -> set[str]:
    return {t[1:] for t in tokenize(text) if t.startswith("#")}


# --------------------------------------------------------------------------
# BM25 over documents
# --------------------------------------------------------------------------

@dataclass
class Doc:
    """
    Represents a single knowledge-base Markdown file and its canonical twin family.

    Attributes:
        doc_id (str): Filename inside `kb/` (e.g., `04-membership-pricing.md`).
        text (str): Full UTF-8 Markdown contents.
        family (str): Canonical English `doc_id` for the policy family.
    """
    doc_id: str
    text: str
    family: str  # English doc id of the twin family (or own id)


def load_docs() -> list[Doc]:
    """
    Load all Markdown documents from `kb/` and assign each to its EN/NE twin family.

    Returns:
        list[Doc]: Sorted list of loaded KB documents.
    """
    ne_to_en = {v: k for k, v in TWINS.items()}
    docs = []
    for p in sorted(KB_DIR.glob("*.md")):
        docs.append(Doc(p.name, p.read_text(encoding="utf-8"), ne_to_en.get(p.name, p.name)))
    return docs


class BM25:
    """
    Lightweight Okapi BM25 scorer over pre-tokenized documents.

    Attributes:
        k1 (float): Term-frequency saturation parameter.
        b (float): Document-length normalization parameter.
        tf (list[Counter]): Per-document term-frequency counters.
        len (list[int]): Per-document token lengths.
        avg (float): Mean document token length across the corpus.
        idf (dict[str, float]): Inverse document frequency table.
    """

    def __init__(self, corpus: list[list[str]], k1: float = 1.4, b: float = 0.6) -> None:
        """
        Build BM25 term-frequency and IDF tables for `corpus`.

        Args:
            corpus (list[list[str]]): Pre-tokenized document token lists.
            k1 (float): BM25 `k1` parameter.
            b (float): BM25 `b` parameter.
        """
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in corpus]
        self.len = [len(d) for d in corpus]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(t for d in corpus for t in set(d))
        n = len(corpus)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q: list[str]) -> list[float]:
        """
        Score all documents in the corpus against a tokenized query `q`.

        Args:
            q (list[str]): Query tokens.

        Returns:
            list[float]: BM25 relevance score per document.
        """
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out


@dataclass
class Retrieved:
    """
    Represents a retrieved KB policy family and the concrete document IDs selected for prompt context.

    Attributes:
        family (str): Canonical English document ID.
        score (float): Rounded BM25 family score.
        doc_ids (list[str]): Concrete `kb/` filenames to inject into the prompt.
    """
    family: str
    score: float
    doc_ids: list[str]


class Retriever:
    """
    Zero-call cross-script retriever ranking EN/NE KB twin families via BM25.

    Features:
        - Indexes whole KB documents with H1 title boosting in milliseconds at startup
        - Aggregates scores per twin family (max over EN and NE twin scores)
        - Appends the Devanagari twin alongside the canonical EN doc when `devanagari=True`

    Attributes:
        cfg (RetrieverConfig): Active tokenization and weighting configuration.
        docs (list[Doc]): Loaded KB documents.
        by_id (dict[str, Doc]): Lookup map from `doc_id` to `Doc`.
        bm25 (BM25): Underlying BM25 index.
    """

    def __init__(self, cfg: RetrieverConfig = RetrieverConfig(), docs: list[Doc] | None = None) -> None:
        """
        Initialize the retriever and build the in-memory BM25 index.

        Args:
            cfg (RetrieverConfig): Retrieval configuration.
            docs (list[Doc] | None): Optional pre-loaded document list.
        """
        self.cfg = cfg
        self.docs = docs or load_docs()
        self.by_id = {d.doc_id: d for d in self.docs}
        self.bm25 = BM25([self._doc_tokens(d) for d in self.docs])

    def _doc_tokens(self, d: Doc) -> list[str]:
        toks = tokenize(d.text, self.cfg)
        m = re.match(r"#\s*(.+)", d.text.strip())
        if m and self.cfg.title_boost > 1:
            toks += tokenize(m.group(1), self.cfg) * (self.cfg.title_boost - 1)
        return toks

    def rank_families(self, query: str) -> list[tuple[str, float]]:
        """
        Rank all matching KB policy families by descending BM25 score.

        Args:
            query (str): Raw customer query string.

        Returns:
            list[tuple[str, float]]: Sorted `(family_doc_id, score)` pairs with positive score.
        """
        scores = self.bm25.scores(tokenize(query, self.cfg))
        fam: dict[str, float] = {}
        for d, s in zip(self.docs, scores):
            fam[d.family] = max(fam.get(d.family, 0.0), s)
        return sorted(((f, s) for f, s in fam.items() if s > 0), key=lambda x: -x[1])

    def retrieve(self, query: str, k: int = 3, rel_cutoff: float = 0.35, devanagari: bool = False) -> list[Retrieved]:
        """
        Retrieve up to `k` relevant KB families above `rel_cutoff * top_score`.

        Args:
            query (str): Customer query string.
            k (int): Maximum number of families to return.
            rel_cutoff (float): Minimum score ratio relative to the top-ranked family.
            devanagari (bool): Whether to include the Devanagari twin document when available.

        Returns:
            list[Retrieved]: Selected `Retrieved` items with concrete `doc_ids`.
        """
        ranked = self.rank_families(query)
        if not ranked:
            return []
        top = ranked[0][1]
        out = []
        for fam, s in ranked[:k]:
            if s < rel_cutoff * top:
                break
            ids = [fam]
            twin = TWINS.get(fam)
            if twin and devanagari:
                ids.append(twin)
            out.append(Retrieved(fam, round(s, 3), ids))
        return out

    def context(self, hits: list[Retrieved]) -> str:
        """
        Format retrieved documents as `<doc id="...">` XML-delimited blocks for the LLM prompt.

        Args:
            hits (list[Retrieved]): Retrieved policy family hits.

        Returns:
            str: Concatenated context string.
        """
        parts = []
        for h in hits:
            for did in h.doc_ids:
                parts.append(f"<doc id=\"{did}\">\n{self.by_id[did].text.strip()}\n</doc>")
        return "\n\n".join(parts)


def family_of(doc_id: str) -> str:
    """
    Resolve any KB `doc_id` (English or Devanagari twin) to its canonical English family ID.

    Args:
        doc_id (str): Document filename.

    Returns:
        str: Canonical English family `doc_id`.
    """
    ne_to_en = {v: k for k, v in TWINS.items()}
    return ne_to_en.get(doc_id, doc_id)
