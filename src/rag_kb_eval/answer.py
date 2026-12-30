"""Extractive answering with citations and an abstention threshold.

No LLM is required: the answer is assembled from the most query-relevant
sentences of the retrieved chunks, each followed by its citation marker.
When retrieval confidence is too low the system abstains instead of
hallucinating — the behaviour the evaluation harness checks for.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .index import Hit, HybridIndex
from .tokenize import tokenize

_SENT = re.compile(r"(?<=[.!?。！？])\s+")


@dataclass
class Answer:
    text: str
    citations: list[str]
    abstained: bool
    hits: list[Hit]


def answer_question(
    index: HybridIndex,
    question: str,
    top_k: int = 4,
    min_score: float = 0.008,
    min_coverage: float = 0.34,
    max_sentences: int = 3,
) -> Answer:
    hits = index.search(question, top_k=top_k)
    # Require lexical evidence: a dense-only hit (hashing noise / semantic
    # drift with zero shared terms) is not enough to answer from.
    lexical = hits and any(
        "bm25" in h.ranks or "tfidf" in h.ranks for h in hits[:1]
    )
    # Coverage gate: a single shared common word ("results") must not turn an
    # out-of-scope question into a confident answer.
    coverage = 0.0
    if hits:
        qtokens = set(tokenize(question))
        top = hits[0].chunk
        chunk_tokens = set(tokenize(f"{top.title} {top.heading} {top.text}"))
        coverage = len(qtokens & chunk_tokens) / max(len(qtokens), 1)
    if not hits or not lexical or coverage < min_coverage or hits[0].score < min_score:
        return Answer(
            text="I don't have enough evidence in the knowledge base to answer that.",
            citations=[],
            abstained=True,
            hits=hits,
        )
    qtokens = set(tokenize(question))
    scored: list[tuple[float, str, str]] = []
    for hit in hits:
        for sent in _SENT.split(hit.chunk.text.replace("\n", " ")):
            sent = sent.strip()
            if len(sent) < 15:
                continue
            overlap = len(qtokens & set(tokenize(sent)))
            if overlap:
                scored.append((overlap / max(len(qtokens), 1), sent, hit.chunk.chunk_id))
    scored.sort(key=lambda x: -x[0])
    chosen, seen = [], set()
    for _, sent, cid in scored:
        if sent in seen:
            continue
        seen.add(sent)
        chosen.append((sent, cid))
        if len(chosen) >= max_sentences:
            break
    if not chosen:  # retrieved something, but no sentence matches: cite top chunk
        top = hits[0].chunk
        chosen = [(top.text.strip().split("\n")[0][:280], top.chunk_id)]
    text = " ".join(f"{sent} [{cid}]" for sent, cid in chosen)
    return Answer(
        text=text,
        citations=list(dict.fromkeys(cid for _, cid in chosen)),
        abstained=False,
        hits=hits,
    )
