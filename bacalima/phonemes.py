"""phoneme canonicalization, articulatory distance, invented spelling.

one canonical token set for matching across model vocab (espeak) and
lexicon conventions (EN cmudict-derived, DE wiktionary). length/tone/
aspiration marks are stripped for matching but reported by
`split_marks` so renderers can put them back.
"""
from __future__ import annotations

import unicodedata

# canonicalization map applied after mark stripping
_CANON = {
    "ɹ": "r", "ɾ": "r", "ʁ": "r", "ʀ": "r", "ɻ": "r",
    "oʊ": "o", "əʊ": "o", "eɪ": "e", "ɛɪ": "e",
    "ɚ": "ə", "ɝ": "ə", "ɐ": "ə",
    "ɡ": "g", "ɫ": "l", "ʔ": "ʔ",
    "tʃ": "tʃ", "dʒ": "dʒ", "ts": "ts", "dz": "dz", "pf": "pf",
    "aɪ": "aɪ", "aʊ": "aʊ", "ɔɪ": "ɔɪ", "ɔʏ": "ɔʏ",
    "iə": "iə", "eə": "eə", "ʊə": "ʊə",
}

_MARKS = "ːˑˈˌ.ʰʲʷˠˤʼ"


def split_marks(token: str) -> tuple[str, bool]:
    """return (base token, had_length_mark)."""
    t = unicodedata.normalize("NFC", token.strip())
    long_ = "ː" in t or t.endswith(":")
    # tone digits (espeak: a1, ai5) and stray punctuation
    t = t.rstrip("0123456789")
    t = "".join(c for c in t if c not in _MARKS and c != ":")
    # combining diacritics (syllabic, nasalization, dental...) drop for matching
    t = "".join(c for c in unicodedata.normalize("NFD", t)
                if unicodedata.category(c) != "Mn")
    t = unicodedata.normalize("NFC", t)
    return t, long_


def canonical(token: str) -> str:
    base, _ = split_marks(token)
    return _CANON.get(base, base)


def canonical_seq(tokens) -> tuple[str, ...]:
    out = []
    for tok in tokens:
        if isinstance(tok, str):
            parts = tok.split()
        else:
            parts = [tok]
        for p in parts:
            c = canonical(p)
            if c and c not in ("<pad>", "<s>", "</s>", "<unk>"):
                out.append(c)
    return tuple(out)


def parse_phonemes(text: str) -> tuple[str, ...]:
    """'b a k ə l i m ə' or 'bakəlima' (space form preferred)."""
    if " " in text.strip():
        return canonical_seq(text.split())
    # unspaced: greedy longest-match against known multi-char tokens
    multi = sorted([k for k in _CANON if len(k) > 1] +
                   ["tʃ", "dʒ", "aɪ", "aʊ", "ɔɪ"], key=len, reverse=True)
    out, i = [], 0
    s = text.strip()
    while i < len(s):
        for m in multi:
            if s.startswith(m, i):
                out.append(canonical(m)); i += len(m); break
        else:
            out.append(canonical(s[i])); i += 1
    return tuple(t for t in out if t)


# --- articulatory features -------------------------------------------------
# vowels: (height 0=close..3=open, backness 0=front..2=back, rounded)
_VOWELS = {
    "i": (0, 0, 0), "y": (0, 0, 1), "ɪ": (0.5, 0.3, 0), "ʏ": (0.5, 0.3, 1),
    "e": (1, 0, 0), "ø": (1, 0, 1), "ɛ": (1.6, 0.2, 0), "œ": (1.6, 0.2, 1),
    "æ": (2.5, 0.3, 0), "a": (3, 1, 0), "ɑ": (3, 2, 0), "ɒ": (2.5, 2, 1),
    "ɔ": (1.6, 2, 1), "o": (1, 2, 1), "ʊ": (0.5, 1.7, 1), "u": (0, 2, 1),
    "ʌ": (2, 1, 0), "ə": (1.5, 1, 0), "ɨ": (0.3, 1, 0), "ʉ": (0.3, 1, 1),
    "ɯ": (0, 2, 0), "ɤ": (1, 2, 0),
    "aɪ": (2.2, 0.8, 0), "aʊ": (2.2, 1.4, 0.5), "ɔɪ": (1.4, 1.2, 0.5),
    "ɔʏ": (1.4, 1.2, 0.5), "iə": (0.8, 0.6, 0), "eə": (1.5, 0.6, 0),
    "ʊə": (1, 1.4, 0.5),
}
# consonants: (place 0=bilabial..6=glottal, manner, voiced)
# manner: 0 stop, 1 fricative, 2 affricate, 3 nasal, 4 liquid/approx
_CONS = {
    "p": (0, 0, 0), "b": (0, 0, 1), "t": (2, 0, 0), "d": (2, 0, 1),
    "k": (5, 0, 0), "g": (5, 0, 1), "ʔ": (6, 0, 0), "c": (4, 0, 0),
    "ɟ": (4, 0, 1), "q": (5.5, 0, 0),
    "f": (0.5, 1, 0), "v": (0.5, 1, 1), "θ": (1.5, 1, 0), "ð": (1.5, 1, 1),
    "s": (2, 1, 0), "z": (2, 1, 1), "ʃ": (3, 1, 0), "ʒ": (3, 1, 1),
    "ç": (4, 1, 0), "x": (5, 1, 0), "ɣ": (5, 1, 1), "h": (6, 1, 0),
    "ɦ": (6, 1, 1), "ɸ": (0, 1, 0), "β": (0, 1, 1),
    "tʃ": (3, 2, 0), "dʒ": (3, 2, 1), "ts": (2, 2, 0), "dz": (2, 2, 1),
    "pf": (0.3, 2, 0),
    "m": (0, 3, 1), "n": (2, 3, 1), "ŋ": (5, 3, 1), "ɲ": (4, 3, 1),
    "l": (2, 4, 1), "r": (2.5, 4, 1), "w": (0.5, 4, 1), "j": (4, 4, 1),
    "ɥ": (4, 4, 1),
}

INDEL = 0.85


def is_vowel(tok: str) -> bool:
    return tok in _VOWELS


def sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    va, vb = _VOWELS.get(a), _VOWELS.get(b)
    if va and vb:
        d = ((va[0] - vb[0]) ** 2 + (va[1] - vb[1]) ** 2
             + (va[2] - vb[2]) ** 2) ** 0.5
        return min(1.0, 0.28 * d + 0.08)
    ca, cb = _CONS.get(a), _CONS.get(b)
    if ca and cb:
        cost = 0.10
        cost += 0.09 * abs(ca[0] - cb[0])          # place
        cost += 0.38 if ca[1] != cb[1] else 0.0     # manner
        cost += 0.14 if ca[2] != cb[2] else 0.0     # voicing
        return min(1.1, cost)
    return 1.2  # vowel <-> consonant, or unknown token


def edit_distance(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    prev = [j * INDEL for j in range(len(b) + 1)]
    for i, ta in enumerate(a, 1):
        cur = [i * INDEL] + [0.0] * len(b)
        for j, tb in enumerate(b, 1):
            cur[j] = min(prev[j] + INDEL,
                         cur[j - 1] + INDEL,
                         prev[j - 1] + sub_cost(ta, tb))
        prev = cur
    return prev[-1]


# --- invented spelling ------------------------------------------------------
_GRAPHEME = {
    "i": "ee", "ɪ": "i", "e": "ay", "ɛ": "e", "æ": "a", "a": "a",
    "ɑ": "a", "ɒ": "o", "ɔ": "aw", "o": "o", "ʊ": "u", "u": "oo",
    "ʌ": "uh", "ə": "a", "y": "ee", "ʏ": "i", "ø": "ur", "œ": "ur",
    "aɪ": "eye", "aʊ": "ow", "ɔɪ": "oy", "iə": "eer", "eə": "air",
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "g", "ʔ": "'",
    "f": "f", "v": "v", "θ": "th", "ð": "th", "s": "s", "z": "z",
    "ʃ": "sh", "ʒ": "zh", "ç": "sh", "x": "kh", "h": "h",
    "tʃ": "ch", "dʒ": "j", "ts": "ts", "dz": "dz", "pf": "pf",
    "m": "m", "n": "n", "ŋ": "ng", "l": "l", "r": "r", "w": "w", "j": "y",
}
_VOWEL_LETTER = {"i": "e", "ɪ": "i", "e": "a", "ɛ": "e", "æ": "a", "a": "a",
                 "ɑ": "a", "ɔ": "o", "o": "o", "u": "u", "ʊ": "u",
                 "ʌ": "u", "ə": "u"}


def invented_spelling(phonemes, durations_ms=None) -> str:
    """phoneme->grapheme, lengthened vowels render lengthened.

    durations_ms: optional per-phoneme duration; a vowel held long
    repeats its letter (she + 620ms i -> sheeeeee), monotonic in
    duration, capped at 9 repeats.
    """
    out = []
    for idx, tok in enumerate(phonemes):
        g = _GRAPHEME.get(tok, tok)
        if durations_ms and tok in _VOWEL_LETTER:
            dur = durations_ms[idx]
            if dur >= 260:
                reps = min(9, 2 + int((dur - 260) // 90))
                g = _VOWEL_LETTER[tok] * reps
                # keep a leading consonant feel: 'sheeeeee' not 'sheeeeeee'
                if tok == "i" and out and out[-1].endswith("sh"):
                    g = "e" * reps
        out.append(g)
    s = "".join(out)
    # tidy the commonest collisions
    return s.replace("uhuh", "uh").replace("ahah", "aha")
