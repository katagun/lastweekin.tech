"""Shared sentence citations for the weekly editor and AI Daily briefer."""

import re
from hashlib import sha256

from lastweekintech.quality import (
    analysis_claim_supported,
    article_evidence_sentences,
    factual_claim_supported,
    split_sentences,
    trailing_fragment,
)
from lastweekintech.text import normalize_url

MAX_ANALYSIS_CHARS = 650
EDITORIAL_CONTEXT_CHARS = 1200
MAX_EDITORIAL_ATTEMPTS = 2
MAX_EDITORIAL_TOKENS = 4000
NOTE_INSTRUCTIONS = (
    "Choose an evidence_id for a complete statement ending in a period. "
    "Use an exact short subject from that statement or 'this', 'it' or 'they'. "
    "Write a single possible consequence as a lowercase verb phrase following 'could'. "
    "Use no punctuation, conjunctions, names, numbers, deadlines or further factual claims. "
    "Explain who might be affected or what decision might change. Do not restate a fact. "
    "Omit the note if the evidence is insufficient."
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


def supported_analysis(
    text: str,
    references: tuple[str, ...],
    citations: dict[str, str],
    *,
    limit: int,
) -> tuple[str, tuple[str, ...]]:
    """Keep only sentences supported by their citations."""
    sentences = split_sentences(text)
    if (
        len(text) > MAX_ANALYSIS_CHARS
        or not 1 <= len(sentences) <= limit
        or len(references) != len(sentences)
        or trailing_fragment(text)
    ):
        return "", ()
    supported = [
        (sentence, reference)
        for sentence, reference in zip(sentences, references, strict=True)
        if reference in citations and analysis_claim_supported(sentence, citations[reference])
    ]
    if len(supported) == len(sentences):
        return text, references
    return " ".join(sentence for sentence, _ in supported), tuple(
        reference for _, reference in supported
    )


def select_sentences(
    value: object, citations: dict[str, str], limit: int
) -> tuple[str, tuple[str, ...]]:
    """Resolve IDs against only the sentences offered for this field."""
    if not isinstance(value, list) or not 1 <= len(value) <= limit:
        return "", ()
    refs = tuple(dict.fromkeys(ref for ref in value if isinstance(ref, str) and ref in citations))
    return " ".join(citations[ref] for ref in refs), refs


def supported_note(
    text: str, references: tuple[str, ...], citations: dict[str, str], *, limit: int
) -> tuple[str, tuple[str, ...]]:
    """Editorial notes must add an inference. Intros can report facts directly."""
    text, references = supported_analysis(text, references, citations, limit=limit)
    notes = [
        (sentence, ref)
        for sentence, ref in zip(split_sentences(text), references, strict=True)
        if not factual_claim_supported(sentence, citations[ref])
    ]
    return " ".join(sentence for sentence, _ in notes), tuple(ref for _, ref in notes)


def conditional_note(raw: object, citations: dict[str, str]) -> tuple[str, tuple[str, ...]]:
    if not isinstance(raw, dict):
        return "", ()
    ref, subject, outcome = raw.get("evidence_id"), raw.get("subject"), raw.get("outcome")
    if not isinstance(ref, str) or not isinstance(subject, str) or not isinstance(outcome, str):
        return "", ()
    premise = citations.get(ref, "")
    if not premise.endswith(".") or not subject.strip() or not outcome.strip():
        return "", ()
    premise = re.sub(r"^(The|An|This|These|It|They)\b", lambda match: match[0].lower(), premise)
    return f"Given that {premise[:-1]}, {subject.strip()} could {outcome.strip().rstrip('.')}.", (
        ref,
    )
