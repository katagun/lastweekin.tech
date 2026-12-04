"""Shared sentence citations for the weekly editor and AI Daily briefer."""

from hashlib import sha256

from lastweekintech.quality import (
    analysis_claim_supported,
    article_evidence_sentences,
    split_sentences,
    trailing_fragment,
)
from lastweekintech.text import normalize_url

MAX_ANALYSIS_CHARS = 650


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
