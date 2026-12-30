from rag_kb_eval.cli import main


def test_demo_runs(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "golden-set evaluation" in out
    assert "recall@5" in out


def test_index_query_ask_eval(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "guide.md").write_text(
        "# Guide\n\nThe deploy pipeline runs tests before every release.\n"
    )
    index_path = str(tmp_path / "index.json")
    assert main(["index", str(corpus), "--out", index_path]) == 0

    assert main(["query", "deploy pipeline tests", "--index", index_path]) == 0
    assert "guide#" in capsys.readouterr().out

    assert main(["ask", "What runs before every release?", "--index", index_path]) == 0
    assert "citations:" in capsys.readouterr().out

    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        '{"question": "deploy pipeline tests", "relevant_doc_ids": ["guide"]}\n'
    )
    assert main(["eval", str(golden), "--index", index_path]) == 0
    assert "recall@5: 1.0000" in capsys.readouterr().out
