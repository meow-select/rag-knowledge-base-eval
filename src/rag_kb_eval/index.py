"""Hybrid retrieval index: BM25 + TF-IDF cosine + hashing embeddings.

Three cheap, dependency-free signals are fused with Reciprocal Rank Fusion
(RRF). Each signal alone is weak; together they approximate the behaviour of
a production hybrid search stack and make ranking changes measurable with
the evaluation harness in :mod:`rag_kb_eval.evaluate`.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk
from .tokenize import tokenize

EMBED_DIM = 256


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int]


def _hash_embed(tokens: list[str], dim: int = EMBED_DIM) -> list[float]:
    """Signed feature hashing: a deterministic stand-in for a dense encoder.

    Swap this for a real embedding model behind the same interface; the
    fusion and evaluation code does not care where vectors come from.
    """
    vec = [0.0] * dim
    for tok in tokens:
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HybridIndex:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks: list[Chunk] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()
        self._emb: list[list[float]] = []
        if chunks:
            self.add(chunks)

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            tokens = tokenize(f"{chunk.title} {chunk.heading} {chunk.text}")
            tf = Counter(tokens)
            self.chunks.append(chunk)
            self._tf.append(tf)
            self._df.update(tf.keys())
            self._emb.append(_hash_embed(tokens))

    def __len__(self) -> int:
        return len(self.chunks)

    # -- individual signals -------------------------------------------------
    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        return math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))

    def _bm25(self, qtokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        if not self.chunks:
            return []
        avg_len = sum(sum(tf.values()) for tf in self._tf) / len(self._tf) or 1.0
        scores = []
        for tf in self._tf:
            length = sum(tf.values()) or 1
            s = 0.0
            for term in qtokens:
                f = tf.get(term, 0)
                if f:
                    s += self._idf(term) * f * (k1 + 1) / (
                        f + k1 * (1 - b + b * length / avg_len)
                    )
            scores.append(s)
        return scores

    def _tfidf(self, qtokens: list[str]) -> list[float]:
        qtf = Counter(qtokens)
        qvec = {t: (1 + math.log(c)) * self._idf(t) for t, c in qtf.items() if self._df[t]}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scores = []
        for tf in self._tf:
            dot, dnorm_sq = 0.0, 0.0
            for term, count in tf.items():
                w = (1 + math.log(count)) * self._idf(term)
                dnorm_sq += w * w
                if term in qvec:
                    dot += w * qvec[term]
            scores.append(dot / (qnorm * (math.sqrt(dnorm_sq) or 1.0)))
        return scores

    def _dense(self, qtokens: list[str]) -> list[float]:
        q = _hash_embed(qtokens)
        return [sum(a * b for a, b in zip(q, emb)) for emb in self._emb]

    # -- fusion -------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 5,
        weights: dict[str, float] | None = None,
        rrf_k: int = 60,
    ) -> list[Hit]:
        if not self.chunks or top_k <= 0:
            return []
        weights = weights or {"bm25": 1.0, "tfidf": 1.0, "dense": 0.5}
        qtokens = tokenize(query)
        signals = {
            "bm25": self._bm25(qtokens),
            "tfidf": self._tfidf(qtokens),
            "dense": self._dense(qtokens),
        }
        fused = [0.0] * len(self.chunks)
        ranks: list[dict[str, int]] = [dict() for _ in self.chunks]
        for name, scores in signals.items():
            w = weights.get(name, 0.0)
            if w == 0:
                continue
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            for rank, i in enumerate(order, start=1):
                if scores[i] <= 0:
                    break
                ranks[i][name] = rank
                fused[i] += w / (rrf_k + rank)
        best = sorted(range(len(fused)), key=lambda i: -fused[i])[:top_k]
        return [
            Hit(self.chunks[i], round(fused[i], 6), ranks[i])
            for i in best
            if fused[i] > 0
        ]

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {"chunks": [c.to_dict() for c in self.chunks]},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "HybridIndex":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Chunk.from_dict(c) for c in data["chunks"]])
