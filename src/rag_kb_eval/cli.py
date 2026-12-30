"""CLI: index / query / ask / eval / demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .answer import answer_question
from .chunking import load_corpus
from .evaluate import evaluate, load_golden
from .index import HybridIndex

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _demo_index() -> HybridIndex:
    return HybridIndex(load_corpus(EXAMPLES / "corpus"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-kb", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="build an index from a corpus dir or JSONL")
    p.add_argument("corpus")
    p.add_argument("--out", default="index.json")
    p.add_argument("--max-chars", type=int, default=800)
    p.add_argument("--overlap", type=int, default=120)

    for name in ("query", "ask"):
        p = sub.add_parser(name)
        p.add_argument("question")
        p.add_argument("--index", default="index.json")
        p.add_argument("--top-k", type=int, default=5)

    p = sub.add_parser("eval", help="run a golden-set evaluation")
    p.add_argument("golden")
    p.add_argument("--index", default="index.json")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--json", action="store_true")

    sub.add_parser("demo", help="run the bundled corpus + golden set")

    args = parser.parse_args(argv)

    if args.cmd == "index":
        chunks = load_corpus(args.corpus, args.max_chars, args.overlap)
        HybridIndex(chunks).save(args.out)
        docs = len({c.doc_id for c in chunks})
        print(f"indexed {len(chunks)} chunks from {docs} documents -> {args.out}")
        return 0

    if args.cmd == "demo":
        index = _demo_index()
        print(f"demo corpus: {len(index)} chunks")
        ans = answer_question(index, "How does hybrid search fuse BM25 and dense results?")
        print("\nQ: How does hybrid search fuse BM25 and dense results?")
        print("A:", ans.text)
        report = evaluate(index, load_golden(EXAMPLES / "golden.jsonl"))
        print("\ngolden-set evaluation")
        print(report.summary())
        return 0

    index = HybridIndex.load(args.index)
    if args.cmd == "query":
        for hit in index.search(args.question, top_k=args.top_k):
            print(f"{hit.score:.5f}  {hit.chunk.chunk_id}  ranks={hit.ranks}")
            print("   ", hit.chunk.text.replace("\n", " ")[:160])
        return 0
    if args.cmd == "ask":
        ans = answer_question(index, args.question, top_k=args.top_k)
        print(ans.text)
        if ans.citations:
            print("\ncitations:", ", ".join(ans.citations))
        return 0
    if args.cmd == "eval":
        report = evaluate(index, load_golden(args.golden), k=args.k)
        if args.json:
            print(json.dumps(
                {"metrics": report.metrics, "per_question": report.per_question},
                ensure_ascii=False, indent=2))
        else:
            print(report.summary())
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
