# Evaluating RAG Systems

## Retrieval metrics
Recall@k measures how many of the relevant documents appear in the top k
results. Precision@k measures how much of the top k is relevant. MRR rewards
putting the first relevant document as high as possible, and nDCG rewards
relevant documents near the top with a logarithmic discount.

## Golden sets
A golden set is a fixed list of questions with known relevant documents. It
turns ranking changes into numbers: change the chunk size or the fusion
weights, re-run the golden set, and compare recall and MRR before shipping.

## Abstention
A trustworthy RAG system abstains when retrieval confidence is low instead
of inventing an answer. Golden sets should include unanswerable questions to
measure abstention accuracy alongside retrieval quality.

## Citations
Every claim in an answer should carry a citation to the chunk it came from,
so a reader can verify it. Citation coverage is a cheap proxy for
faithfulness before investing in model-graded evaluation.
