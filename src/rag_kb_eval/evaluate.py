"""Golden-set evaluation: retrieval metrics + answer-quality proxies.

Golden JSONL rows:
  {"question": "...", "relevant_doc_ids": ["doc-a"], "answer_contains": ["..."]}
``answer_contains`` is optional; when present it checks the extractive
answer mentions the expected facts. ``relevant_doc_ids: []`` marks a
question the system should abstain on.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .answer import answer_question
from .index import HybridIndex


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, doc in enumerate(retrieved[:k], start=1)
        if doc in relevant
    )
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 1.0


@dataclass
class EvalReport:
    n_questions: int
    metrics: dict[str, float]
    per_question: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"questions: {self.n_questions}"]
        lines += [f"{name}: {value:.4f}" for name, value in self.metrics.items()]
        return "\n".join(lines)


def load_golden(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate(index: HybridIndex, golden: list[dict], k: int = 5) -> EvalReport:
    rows, totals = [], {}
    answerable = [g for g in golden if g.get("relevant_doc_ids")]
    unanswerable = [g for g in golden if not g.get("relevant_doc_ids")]

    def add(name: str, value: float) -> None:
        totals[name] = totals.get(name, 0.0) + value

    fact_checks = fact_hits = 0
    for g in answerable:
        relevant = set(g["relevant_doc_ids"])
        hits = index.search(g["question"], top_k=max(k, 10))
        retrieved_docs = list(dict.fromkeys(h.chunk.doc_id for h in hits))
        row = {
            "question": g["question"],
            f"recall@{k}": recall_at_k(retrieved_docs, relevant, k),
            f"precision@{k}": precision_at_k(retrieved_docs, relevant, k),
            "mrr": reciprocal_rank(retrieved_docs, relevant),
            f"ndcg@{k}": ndcg_at_k(retrieved_docs, relevant, k),
            "hit": 1.0 if relevant & set(retrieved_docs[:k]) else 0.0,
        }
        for name, value in row.items():
            if name != "question":
                add(name, value)
        ans = answer_question(index, g["question"])
        row["abstained"] = ans.abstained
        row["citations"] = ans.citations
        for needle in g.get("answer_contains", []):
            fact_checks += 1
            fact_hits += needle.lower() in ans.text.lower()
        rows.append(row)

    correct_abstentions = 0
    for g in unanswerable:
        ans = answer_question(index, g["question"])
        correct_abstentions += ans.abstained
        rows.append({"question": g["question"], "abstained": ans.abstained})

    n = max(len(answerable), 1)
    metrics = {name: round(total / n, 4) for name, total in totals.items()}
    if fact_checks:
        metrics["answer_fact_coverage"] = round(fact_hits / fact_checks, 4)
    if unanswerable:
        metrics["abstention_accuracy"] = round(
            correct_abstentions / len(unanswerable), 4
        )
    return EvalReport(n_questions=len(golden), metrics=metrics, per_question=rows)
