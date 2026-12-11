"""Rule-based syllable and phoneme segmentation for Polish and English lyrics.

Separates each syllable into onset consonants, stretchable vowel nucleus, and
coda consonants so singing synthesis and duration modulation stretch vowels
while preserving crisp consonant attacks without external G2P dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

POLISH_VOWELS: frozenset[str] = frozenset("aąeęioóuy")
ENGLISH_VOWELS: frozenset[str] = frozenset("aeiouy")

# Digraphs ordered longest-first so multi-character Polish phonemes stay intact.
POLISH_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("dź", "dʑ"),
    ("dż", "dʐ"),
    ("dz", "dz"),
    ("sz", "ʂ"),
    ("cz", "tʂ"),
    ("rz", "ʐ"),
    ("ch", "x"),
)

POLISH_SINGLE_MAP: dict[str, str] = {
    "a": "a",
    "ą": "ɔ̃",
    "b": "b",
    "c": "ts",
    "ć": "tɕ",
    "d": "d",
    "e": "ɛ",
    "ę": "ɛ̃",
    "f": "f",
    "g": "ɡ",
    "h": "x",
    "i": "i",
    "j": "j",
    "k": "k",
    "l": "l",
    "ł": "w",
    "m": "m",
    "n": "n",
    "ń": "ɲ",
    "o": "ɔ",
    "ó": "u",
    "p": "p",
    "r": "r",
    "s": "s",
    "ś": "ɕ",
    "t": "t",
    "u": "u",
    "v": "v",
    "w": "v",
    "x": "ks",
    "y": "ɨ",
    "z": "z",
    "ź": "ʑ",
    "ż": "ʐ",
}

ENGLISH_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("sh", "ʃ"),
    ("ch", "tʃ"),
    ("th", "θ"),
    ("ng", "ŋ"),
    ("ph", "f"),
    ("ee", "iː"),
    ("oo", "uː"),
    ("ai", "eɪ"),
    ("ea", "iː"),
    ("ou", "aʊ"),
)

_WORD_RE = re.compile(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż']+")


@dataclass(frozen=True)
class SyllableUnit:
    """Single syllable split into structural phonetic parts."""

    text: str
    word_index: int
    syllable_index: int
    is_word_start: bool
    is_word_end: bool
    onset_consonants: tuple[str, ...]
    vowel_nucleus: tuple[str, ...]
    coda_consonants: tuple[str, ...]

    @property
    def phonemes(self) -> tuple[str, ...]:
        return self.onset_consonants + self.vowel_nucleus + self.coda_consonants


def _tokenize_word(word: str, language: str) -> list[tuple[str, str, bool]]:
    """Convert word characters into (grapheme, phoneme, is_vowel) triples."""
    lower = word.lower().replace("'", "")
    vowels = POLISH_VOWELS if language == "pl" else ENGLISH_VOWELS
    digraphs = POLISH_DIGRAPHS if language == "pl" else ENGLISH_DIGRAPHS

    units: list[tuple[str, str, bool]] = []
    idx = 0
    while idx < len(lower):
        matched = False
        for graph, phone in digraphs:
            if lower.startswith(graph, idx):
                is_v = all(ch in vowels for ch in graph)
                units.append((graph, phone, is_v))
                idx += len(graph)
                matched = True
                break
        if matched:
            continue

        ch = lower[idx]
        # In Polish, 'i' before another vowel softens the preceding consonant
        # within the same onset rather than acting as a separate consonant cluster.
        if (
            language == "pl"
            and ch == "i"
            and idx + 1 < len(lower)
            and lower[idx + 1] in POLISH_VOWELS
        ):
            if units and not units[-1][2]:
                prev_g, prev_p, _ = units[-1]
                units[-1] = (prev_g + "i", prev_p + "ʲ", False)
            else:
                units.append(("i", "j", False))
            idx += 1
            continue

        is_v = ch in vowels
        if language == "en" and ch == "y" and idx == 0:
            is_v = False
        phone = POLISH_SINGLE_MAP.get(ch, ch) if language == "pl" else ch
        units.append((ch, phone, is_v))
        idx += 1

    # Silent trailing 'e' in English multi-syllable words does not form a vowel peak.
    if (
        language == "en"
        and len(units) > 2
        and units[-1][0] == "e"
        and sum(1 for _, _, is_v in units if is_v) > 1
        and not units[-2][2]
    ):
        g, _, _ = units[-1]
        units[-1] = (g, "", False)

    return units


def syllabify_word(word: str, language: str = "pl", word_index: int = 0) -> list[SyllableUnit]:
    """Split a single word into syllables with onset/nucleus/coda separation."""
    if language not in ("pl", "en"):
        raise ValueError(f"Unsupported language {language!r}; expected 'pl' or 'en'.")
    units = _tokenize_word(word, language)
    if not units:
        return []

    # Group contiguous vowel nuclei so diphthongs stay inside a single syllable.
    nuclei_spans: list[tuple[int, int]] = []
    idx = 0
    while idx < len(units):
        if units[idx][2]:
            start = idx
            while idx < len(units) and units[idx][2]:
                idx += 1
            nuclei_spans.append((start, idx))
        else:
            idx += 1

    if not nuclei_spans:
        consonants = tuple(p for _, p, _ in units if p)
        return [
            SyllableUnit(
                text=word,
                word_index=word_index,
                syllable_index=0,
                is_word_start=True,
                is_word_end=True,
                onset_consonants=consonants,
                vowel_nucleus=(),
                coda_consonants=(),
            )
        ]

    # Maximal onset split: keep one consonant in the preceding coda when a
    # medial cluster has two or more consonants, otherwise attach to next onset.
    boundaries: list[int] = [0]
    for prev_span, next_span in zip(nuclei_spans, nuclei_spans[1:]):
        cluster_start = prev_span[1]
        cluster_end = next_span[0]
        cluster_len = cluster_end - cluster_start
        if cluster_len <= 1:
            boundaries.append(cluster_start)
        else:
            boundaries.append(cluster_start + 1)
    boundaries.append(len(units))

    syllables: list[SyllableUnit] = []
    count = len(nuclei_spans)
    for syl_idx in range(count):
        seg_start = boundaries[syl_idx]
        seg_end = boundaries[syl_idx + 1]
        nuc_start, nuc_end = nuclei_spans[syl_idx]
        seg = units[seg_start:seg_end]
        raw_text = "".join(g for g, _, _ in seg)

        onset = tuple(p for _, p, _ in units[seg_start:nuc_start] if p)
        nucleus = tuple(p for _, p, _ in units[nuc_start:nuc_end] if p)
        coda = tuple(p for _, p, _ in units[nuc_end:seg_end] if p)

        syllables.append(
            SyllableUnit(
                text=raw_text,
                word_index=word_index,
                syllable_index=syl_idx,
                is_word_start=(syl_idx == 0),
                is_word_end=(syl_idx == count - 1),
                onset_consonants=onset,
                vowel_nucleus=nucleus,
                coda_consonants=coda,
            )
        )
    return syllables


def syllabify_text(text: str, language: str = "pl") -> list[SyllableUnit]:
    """Split an utterance or lyric line into an ordered list of SyllableUnit items."""
    if language not in ("pl", "en"):
        raise ValueError(f"Unsupported language {language!r}; expected 'pl' or 'en'.")
    result: list[SyllableUnit] = []
    for word_idx, match in enumerate(_WORD_RE.finditer(text)):
        result.extend(syllabify_word(match.group(0), language=language, word_index=word_idx))
    return result
