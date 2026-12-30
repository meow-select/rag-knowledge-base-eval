"""Tokenisation that works for English and CJK text without external models.

English/numbers -> word tokens. Runs of CJK characters -> character
bigrams (plus unigrams for single chars), which gives usable recall for
Chinese/Japanese/Korean queries without a segmenter dependency.
"""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i in is it of on or "
    "its that the this to what when where which who why with".split()
)

_WORD = re.compile(r"[a-z0-9][a-z0-9_\-]*")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens: list[str] = [t for t in _WORD.findall(text) if t not in STOPWORDS]
    for run in _CJK.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens
