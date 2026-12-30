"""RAG knowledge base with hybrid retrieval and golden-set evaluation."""
from .answer import Answer, answer_question
from .chunking import Chunk, chunk_document, load_corpus
from .evaluate import EvalReport, evaluate, load_golden
from .index import Hit, HybridIndex

__all__ = [
    "Answer", "Chunk", "EvalReport", "Hit", "HybridIndex",
    "answer_question", "chunk_document", "evaluate", "load_corpus", "load_golden",
]
__version__ = "0.1.0"
