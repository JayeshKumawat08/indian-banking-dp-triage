import re
from typing import Dict, Tuple

import emoji

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
NEGATION_WORDS = {"not", "no", "never", "nahi", "nhi", "mat", "na"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.IGNORECASE)

UPI_HANDLES = (
    r"(?:okaxis|oksbi|okhdfcbank|okicici|ybl|ibl|axl|paytm|upi|"
    r"sbi|hdfcbank|icici|barodampay|fbl|indus|kotak|pnb|cnrb|"
    r"unionbank|indianbank|idfcfirst|apl|waaxis|wahdfcbank|wasbi|"
    r"waicici|jio|airtel|freecharge|postbank)"
)
UPI_VPA_RE = re.compile(
    rf"(?<![.\w])[A-Za-z0-9_%+-]+@{UPI_HANDLES}\b", re.IGNORECASE
)

UTR_PREFIX_RE = re.compile(
    r"\b(?:utr|rrn|ref\s*no|txn\s*id|transaction\s*id|ticket\s*no)\b\s*[:#\-]?\s*([A-Za-z0-9]{8,22})\b",
    re.IGNORECASE
)
UTR_STANDALONE_RE = re.compile(r"\b[2-6]\d{11}\b")

CARD_ACC_RE = re.compile(
    r"(?:\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b|(?<![.\d])\b\d{11,18}\b(?!\.\d))"
)

PHONE_RE = re.compile(
    r"(?<!\d)(?:\+91|0)?\s*[6-9]\d{2}[\s\-]?\d{3}[\s\-]?\d{4}(?!\d)"
)


def _looks_like_joke_number(token: str) -> bool:
    if not token.isdigit():
        return False
    if len(token) < 11:
        return False
    if re.fullmatch(r"0+", token) or re.fullmatch(r"1+", token):
        return True
    if re.fullmatch(r"10+", token) or re.fullmatch(r"[2-9]0{10,}", token):
        return True
    return False


def _is_percent_adjacent(text: str, start: int, end: int) -> bool:
    i = end
    while i < len(text) and text[i] in " \t":
        i += 1
    return i < len(text) and text[i] == "%"


def mask_pii(text: str) -> Tuple[str, Dict[str, int]]:
    if not isinstance(text, str):
        text = str(text)

    counts = {"EMAIL": 0, "UPI_VPA": 0, "UTR": 0, "CARD_OR_ACC": 0, "PHONE": 0}

    def repl_email(m):
        counts["EMAIL"] += 1
        return "<EMAIL>"

    text = EMAIL_RE.sub(repl_email, text)

    def repl_upi(m):
        counts["UPI_VPA"] += 1
        return "<UPI_VPA>"

    text = UPI_VPA_RE.sub(repl_upi, text)

    def repl_utr_prefix(m):
        counts["UTR"] += 1
        return "<UTR>"

    text = UTR_PREFIX_RE.sub(repl_utr_prefix, text)

    def repl_utr_standalone(m):
        token = m.group(0)
        if _looks_like_joke_number(token):
            return token
        counts["UTR"] += 1
        return "<UTR>"

    text = UTR_STANDALONE_RE.sub(repl_utr_standalone, text)

    def repl_card_acc(m):
        token = m.group(0)
        clean_token = re.sub(r"[- ]", "", token)
        if _looks_like_joke_number(clean_token):
            return token
        if _is_percent_adjacent(text, m.start(), m.end()):
            return token
        counts["CARD_OR_ACC"] += 1
        return "<CARD_OR_ACC>"

    text = CARD_ACC_RE.sub(repl_card_acc, text)

    def repl_phone(m):
        counts["PHONE"] += 1
        return "<PHONE>"

    text = PHONE_RE.sub(repl_phone, text)

    return text, counts


BANKING_EMOJI_OVERRIDES = {
    "enraged_face": "emoji_angry",
    "face_with_symbols_on_mouth": "emoji_cursing",
    "money_with_wings": "emoji_money_loss",
    "loudly_crying_face": "emoji_crying",
    "thumbs_up": "emoji_thumbs_up",
    "star": "emoji_star",
    "cross_mark": "emoji_cross",
    "warning": "emoji_warning",
    "locked": "emoji_locked",
    "credit_card": "emoji_card",
    "bank": "emoji_bank",
    "thumbs_down": "emoji_thumbs_down",
    "pile_of_poo": "emoji_poo",
    "broken_heart": "emoji_broken_heart",
    "folded_hands": "emoji_folded_hands",
}

SKIN_TONE_RE = re.compile(
    r"(?:light_skin_tone|medium_light_skin_tone|medium_skin_tone|"
    r"medium_dark_skin_tone|dark_skin_tone|skin_tone)",
    re.IGNORECASE
)
COMBINED_SKIN_TONE_RE = re.compile(
    r"_?(?:light_skin_tone|medium[-_]light_skin_tone|medium_skin_tone|"
    r"medium[-_]dark_skin_tone|dark_skin_tone|skin_tone)",
    re.IGNORECASE
)
EMOJI_TOKEN_RE = re.compile(r":([a-zA-Z0-9_+]+):")


def _demojize_with_overrides(text: str) -> Tuple[str, int]:
    emoji_count = emoji.emoji_count(text)

    text = emoji.demojize(text, delimiters=(":", ":"))

    text = COMBINED_SKIN_TONE_RE.sub("", text)
    text = SKIN_TONE_RE.sub("", text)

    for demojized_name, replacement in BANKING_EMOJI_OVERRIDES.items():
        pattern = r":" + re.escape(demojized_name) + r":"
        text = re.sub(pattern, f" {replacement} ", text)

    def repl_emoji(m):
        name = m.group(1)
        return f" emoji_{name} "

    text = EMOJI_TOKEN_RE.sub(repl_emoji, text)

    text = re.sub(r"\s+", " ", text).strip()

    return text, emoji_count


def normalize_text(text: str, acronyms: Dict) -> Tuple[str, int]:
    if not isinstance(text, str):
        text = str(text)

    text, emoji_count = _demojize_with_overrides(text)

    sorted_acronyms = sorted(
        [(k, v["expansion"], v.get("case_sensitive", False)) for k, v in acronyms.items()],
        key=lambda x: -len(x[0])
    )

    for abbr, expansion, case_sensitive in sorted_acronyms:
        if case_sensitive:
            pattern = r"\b" + re.escape(abbr) + r"\b"
            text = re.sub(pattern, expansion, text)
        else:
            pattern = r"(?i)\b" + re.escape(abbr) + r"\b"
            text = re.sub(pattern, expansion, text)

    text = re.sub(r"\s+", " ", text).strip()

    return text, emoji_count


HINGLISH_TOKENS = {
    "paisa", "paise", "nahi", "nhi", "gaya", "gya", "hai", "hain",
    "bakwas", "bekar", "ghatiya", "khata", "chalta", "raha", "rahi",
    "kabhi", "mera", "meri", "bahut", "bohot", "karo", "karna", "kya",
    "kyu", "kyon", "yeh", "sabse", "achcha", "accha", "acha", "bilkul",
    "wapas", "vapas", "hota", "hoti", "kaam", "theek", "thik", "sahi",
    "galat", "bhai", "yaar", "sirf", "phir", "abhi", "kuch", "koi",
    "apna", "kat", "rupaye", "bhej", "bheja"
}

STRONG_HINGLISH = {
    "paisa", "paise", "bakwas", "bekar", "ghatiya", "khata",
    "nahi", "nhi", "wapas", "vapas", "achcha", "accha", "acha",
    "bilkul", "bahut", "bohot"
}

HINGLISH_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(HINGLISH_TOKENS, key=len, reverse=True)) + r")\b", re.IGNORECASE)


def tag_language_slice(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)

    if DEVANAGARI_RE.search(text):
        return "devanagari_mixed"

    matches = HINGLISH_RE.findall(text.lower())
    distinct = set(matches)

    if len(distinct) >= 2 or any(w in distinct for w in STRONG_HINGLISH):
        return "romanized_hinglish"

    return "english_only"