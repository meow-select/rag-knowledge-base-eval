# rag-knowledge-base-eval

A dependency-free RAG (retrieval-augmented generation) knowledge base with
**hybrid retrieval** and a **golden-set evaluation harness** — built to show
the full loop: chunk → index → retrieve → answer with citations → measure.

No API keys, no vector database, no external packages. The dense signal is a
deterministic hashing embedding behind a small interface, so a real
embedding model can be swapped in without touching fusion or evaluation.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[Markdown / txt / JSONL] --> B[Heading-aware chunking<br/>overlap]
        B --> C[Tokeniser<br/>EN words + CJK bigrams]
    end
    subgraph Index
        C --> D[BM25]
        C --> E[TF-IDF cosine]
        C --> F[Hashing embeddings]
    end
    Q[Question] --> C2[Tokeniser]
    C2 --> D & E & F
    D & E & F --> G[Reciprocal Rank Fusion<br/>weighted RRF]
    G --> H{Confidence<br/>above threshold?}
    H -- yes --> I[Extractive answer<br/>+ citations]
    H -- no --> J[Abstain]
    G --> K[Golden-set evaluation<br/>Recall@k · Precision@k · MRR · nDCG<br/>fact coverage · abstention accuracy]
```

## Why hybrid + evaluation together

- **BM25** nails exact terms, names and error codes; **TF-IDF/dense** catch
  paraphrases. RRF fuses the three rankings without score normalisation.
- Ranking tweaks are only real if measured: the golden set turns chunk size,
  overlap and fusion weights into Recall@k / MRR numbers before shipping.
- The system **abstains** on low-confidence questions instead of inventing an
  answer, and the golden set includes unanswerable questions to score that.
- Every answer sentence carries a `[chunk-id]` citation for verification.
- Chinese/Japanese/Korean text is tokenised into character bigrams, so CJK
  queries work without a segmenter dependency.

## Quickstart

```bash
pip install -e .            # or just use PYTHONPATH=src
rag-kb demo                 # bundled corpus + golden set
```

```
demo corpus: 10 chunks

Q: How does hybrid search fuse BM25 and dense results?
A: Reciprocal Rank Fusion (RRF) merges ranked lists ... [hybrid-search#1-...]

golden-set evaluation
questions: 8
recall@5: 1.0000
precision@5: 0.2000
mrr: 1.0000
ndcg@5: 1.0000
hit: 1.0000
answer_fact_coverage: 1.0000
abstention_accuracy: 1.0000
```

## Usage

```bash
rag-kb index examples/corpus --out index.json     # or a .jsonl of documents
rag-kb query "how does RRF work?" --index index.json
rag-kb ask   "how does RRF work?" --index index.json
rag-kb eval  examples/golden.jsonl --index index.json        # add --json for detail
```

Golden-set format (one JSON object per line):

```json
{"question": "...", "relevant_doc_ids": ["hybrid-search"], "answer_contains": ["RRF"]}
{"question": "unanswerable ...", "relevant_doc_ids": []}
```

## Design notes / trade-offs

| Choice | Why | Swap-in for production |
|---|---|---|
| Hashing embeddings | zero deps, deterministic, testable | sentence-transformers / API embeddings behind `_hash_embed` |
| Extractive answers | citations are exact, no hallucination | LLM generation constrained to retrieved chunks |
| JSON index file | inspectable, diffable, versionable | FAISS / pgvector / OpenSearch |
| RRF fusion | no score calibration needed | learned reranker (cross-encoder) on top-k |

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Covers tokenisation (EN + CJK), chunking budgets/headings, hybrid ranking,
signal weighting, index persistence, cited answers, abstention, every
evaluation metric, and the full CLI flow.

## License

MIT
