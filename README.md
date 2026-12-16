# Late chunking demo

Local demo and reproduction of [Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models](https://arxiv.org/abs/2409.04701) (Jina AI).

- Naive chunking: split the text, then embed each chunk on its own.
- Late chunking: embed the whole document once, then mean-pool the token embeddings inside each chunk's span. Each chunk vector carries context from the rest of the document.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`transformers` is pinned below 4.48 because `jinaai/jina-embeddings-v2-small-en` loads its own model code.

## Scripts

- `demo.py`: compares naive and late chunk similarity to a query on a short paragraph about Berlin. Run `python demo.py --query "Berlin"`.
- `reproduce.py`: reproduces the paper's Table 2 (BEIR, nDCG@10) for jina-embeddings-v2-small-en with fixed 256-token chunks and 5-sentence chunks. Run `python reproduce.py --datasets scifact nfcorpus`.

## Results (SciFact, CPU, about 53 min)

| Chunking | Naive | Late | Paper naive | Paper late |
|---|---|---|---|---|
| No chunking | 63.9 | | | |
| Fixed 256 tokens | 64.2 | 66.1 | 64.2 | 66.1 |
| 5 sentences | 64.7 | 65.2 | 64.7 | 65.2 |

Raw output: `scifact_run.log`.
