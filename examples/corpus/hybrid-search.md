# Hybrid Search

## Why hybrid
Keyword search (BM25) is precise for exact terms, names and error codes, but
misses paraphrases. Dense vector search captures meaning but can drift on
rare tokens. Hybrid search runs both and fuses the rankings so a document
that either signal loves still surfaces.

## Reciprocal Rank Fusion
Reciprocal Rank Fusion (RRF) merges ranked lists without needing comparable
scores: each document earns weight / (k + rank) from every list it appears
in, with k typically 60. Documents ranked highly by several signals rise to
the top, and no score normalisation is required.

## Chunking
Chunking splits documents into overlapping passages before indexing. Overlap
keeps sentences that straddle a boundary retrievable, and heading-aware
chunking attaches section context so a chunk still makes sense on its own.
