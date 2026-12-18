"""Shared sentence citations for the weekly editor and AI Daily briefer."""

import re
from hashlib import sha256

from lastweekintech.quality import (
    analysis_claim_supported,
    article_evidence_sentences,
    check_contract,
    clean_sentence,
    factual_claim_supported,
    repeats,
    split_sentences,
    trailing_fragment,
)
from lastweekintech.text import normalize_url

MAX_ANALYSIS_CHARS = 650
EDITORIAL_CONTEXT_CHARS = 1200
MAX_EDITORIAL_ATTEMPTS = 2
MAX_EDITORIAL_TOKENS = 4000
NOTE_INSTRUCTIONS = (
    "Use one short sentence with text and evidence_id per note. For an impact, use a "
    "short subject copied exactly from the citation, followed immediately by could, "
    "may or might and a specific consequence. After the modal verb, reuse a concrete "
    "noun from that sentence. Example for a manufacturer cutting processor prices: "
    "'The manufacturer could attract new processor buyers.' Do not use commas. "
    "For a watch note, ask Will ...? or write Watch whether ... with an observable action. "
    "Use a specific term from the source in the consequence or action. Do not repeat the "
    "premise, add names, figures, deadlines, conjunctions or new factual assertions. "
    "Use varied subjects and verbs across stories. Name the practical decision, cost, "
    "deadline or test a reader can track. Vary watch questions with Watch for or "
    "Watch how when natural. Avoid stock phrases such as change the game or "
    "reshape the industry. Omit weak or redundant notes."
)


def source_citations(url: str, excerpt: str) -> dict[str, str]:
    """Key complete sentences to the source URL and the text shown to the model."""
    url = normalize_url(url)
    if not url:
        return {}
    return {
        f"{n}-{sha256(f'{url}\n{sentence}'.encode()).hexdigest()[:12]}": sentence
        for n, sentence in enumerate(article_evidence_sentences(excerpt), start=1)
    }


def parse_claims(value: object, limit: int) -> tuple[str, tuple[str, ...]]:
    if not isinstance(value, list) or not 1 <= len(value) <= limit:
        return "", ()
    texts = []
    references = []
    for item in value:
        if not isinstance(item, dict):
            continue
        text, reference = item.get("text"), item.get("evidence_id")
        if not isinstance(text, str) or not isinstance(reference, str) or not reference.strip():
            continue
        if len(split_sentences(text)) != 1 or trailing_fragment(text):
            continue
        texts.append(text.strip())
        references.append(reference.strip())
    return " ".join(texts), tuple(references)


_UNANCHORED_INTRO = re.compile(
    r"^(?:(?:he|she|(?-i:It|it)|they|its|their|the (?:AI )?company)\b"
    r"|in a (?:blog )?post [^,]{0,50}, the (?:AI )?company\b"
    r"|releases? \d+(?:\.\d+)+\b)|\b(?:fix|address)(?:es|ed)? the full set\b",
    re.I,
)


def supported_analysis(
    text: str,
    references: tuple[str, ...],
    citations: dict[str, str],
    *,
    limit: int,
    exclude: tuple[str, ...] = (),
    note: bool = False,
    watch: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Keep distinct sentences with valid references, preserving citation order."""
    sentences = split_sentences(text)
    if (
        len(text) > MAX_ANALYSIS_CHARS
        or not 1 <= len(sentences) <= limit
        or len(references) != len(sentences)
        or trailing_fragment(text)
    ):
        return "", ()
    kept: list[str] = []
    refs = []
    for sentence, ref in zip(sentences, references, strict=True):
        source = citations.get(ref)
        if not source or not check_contract(sentence).passed:
            continue
        if note:
            if not analysis_claim_supported(sentence, source, watch=watch):
                continue
        elif _UNANCHORED_INTRO.search(sentence) or not factual_claim_supported(sentence, source):
            continue
        if any(repeats(sentence, other) for other in (*exclude, *kept)):
            continue
        kept.append(sentence)
        refs.append(ref)
    return " ".join(kept), tuple(refs)


def select_sentences(
    value: object, citations: dict[str, str], limit: int
) -> tuple[str, tuple[str, ...]]:
    """Resolve IDs against only the sentences offered for this field."""
    if not isinstance(value, list) or not 1 <= len(value) <= limit:
        return "", ()
    refs = tuple(dict.fromkeys(ref for ref in value if isinstance(ref, str) and ref in citations))
    return " ".join(clean_sentence(citations[ref]) for ref in refs), refs


def supported_note(
    text: str,
    references: tuple[str, ...],
    citations: dict[str, str],
    *,
    limit: int,
    exclude: tuple[str, ...] = (),
    watch: bool = False,
) -> tuple[str, tuple[str, ...]]:
    return supported_analysis(
        text, references, citations, limit=limit, exclude=exclude, note=True, watch=watch
    )


def parse_note(value: object, limit: int) -> tuple[str, tuple[str, ...]]:
    return parse_claims([value] if isinstance(value, dict) else value, limit)
