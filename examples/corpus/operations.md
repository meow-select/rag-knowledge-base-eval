# Operating a Knowledge Base

## Index freshness
Re-index documents when they change, and version the index so a bad build
can be rolled back. Incremental indexing avoids rebuilding the whole corpus
for a single edited page.

## Latency budget
Retrieval should stay well under the generation latency. BM25 over an
inverted index and cosine similarity over a few thousand vectors both run
in milliseconds, so hybrid fusion is rarely the bottleneck.

## 中文檢索
中文沒有空白分詞，常見做法是切成字元 bigram 再做 BM25，或使用專門的中文
embedding 模型。Bigram 不需要額外相依套件，對專有名詞的召回效果通常不錯。
