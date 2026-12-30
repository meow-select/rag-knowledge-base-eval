import json

import pytest

from rag_kb_eval import HybridIndex, answer_question, chunk_document, evaluate, load_corpus
from rag_kb_eval.chunking import split_text
from rag_kb_eval.evaluate import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from rag_kb_eval.tokenize import tokenize


def make_index():
    chunks = []
    chunks += chunk_document("cats", "Cats", "# Cats\n\nCats sleep sixteen hours a day and groom themselves often.")
    chunks += chunk_document("dogs", "Dogs", "# Dogs\n\nDogs need daily walks and enjoy playing fetch in parks.")
    chunks += chunk_document("birds", "Birds", "# Birds\n\nBirds migrate thousands of kilometres following seasonal winds.")
    return HybridIndex(chunks)


# tokenize
def test_tokenize_english():
    assert tokenize("Hello, BM25 search!") == ["hello", "bm25", "search"]


def test_tokenize_cjk_bigrams():
    toks = tokenize("中文檢索")
    assert toks == ["中文", "文檢", "檢索"]


def test_tokenize_mixed():
    toks = tokenize("RAG 知識庫")
    assert "rag" in toks and "知識" in toks


# chunking
def test_split_text_respects_budget():
    pieces = split_text("\n\n".join(["word " * 40] * 6), max_chars=200, overlap=20)
    assert len(pieces) > 1
    assert all(len(p) <= 260 for p in pieces)  # budget + overlap tail


def test_split_text_rejects_bad_budget():
    with pytest.raises(ValueError):
        split_text("x", max_chars=0)


def test_chunk_document_tracks_heading():
    chunks = chunk_document("d", "Title", "# Intro\n\nhello world this is intro.\n\n## Details\n\nmore detail here now.")
    headings = {c.heading for c in chunks}
    assert headings == {"Intro", "Details"}
    assert all(c.chunk_id.startswith("d#") for c in chunks)


def test_load_corpus_jsonl(tmp_path):
    p = tmp_path / "docs.jsonl"
    p.write_text(json.dumps({"id": "a", "title": "A", "text": "# A\n\nalpha beta gamma."}) + "\n")
    chunks = load_corpus(p)
    assert chunks and chunks[0].doc_id == "a"


# retrieval
def test_search_finds_relevant_doc_first():
    hits = make_index().search("how long do cats sleep?", top_k=3)
    assert hits and hits[0].chunk.doc_id == "cats"
    assert "bm25" in hits[0].ranks


def test_search_empty_index():
    assert HybridIndex().search("anything") == []


def test_search_weights_can_disable_signal():
    hits = make_index().search("dogs fetch", weights={"bm25": 1.0, "tfidf": 0.0, "dense": 0.0})
    assert hits[0].chunk.doc_id == "dogs"
    assert set(hits[0].ranks) == {"bm25"}


def test_index_save_load_roundtrip(tmp_path):
    idx = make_index()
    path = tmp_path / "index.json"
    idx.save(path)
    loaded = HybridIndex.load(path)
    assert len(loaded) == len(idx)
    assert loaded.search("cats sleep")[0].chunk.doc_id == "cats"


# answering
def test_answer_has_citations():
    ans = answer_question(make_index(), "How many hours do cats sleep?")
    assert not ans.abstained
    assert ans.citations and ans.citations[0] in ans.text
    assert "sixteen" in ans.text


def test_answer_abstains_on_unknown():
    ans = answer_question(make_index(), "What is the boiling point of tungsten carbide?")
    assert ans.abstained
    assert ans.citations == []


# metrics
def test_recall_precision():
    retrieved = ["a", "b", "c", "d"]
    assert recall_at_k(retrieved, {"a", "c"}, 2) == 0.5
    assert precision_at_k(retrieved, {"a", "c"}, 2) == 0.5
    assert recall_at_k(retrieved, set(), 2) == 1.0


def test_mrr_and_ndcg():
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a"}, 2) < 1.0


def test_evaluate_report():
    golden = [
        {"question": "How long do cats sleep?", "relevant_doc_ids": ["cats"],
         "answer_contains": ["sixteen"]},
        {"question": "What is the boiling point of tungsten?", "relevant_doc_ids": []},
    ]
    report = evaluate(make_index(), golden, k=3)
    assert report.n_questions == 2
    assert report.metrics["recall@3"] == 1.0
    assert report.metrics["answer_fact_coverage"] == 1.0
    assert report.metrics["abstention_accuracy"] == 1.0
    assert "recall@3" in report.summary()
