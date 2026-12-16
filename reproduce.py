"""
Reproduce Table 2 of "Late Chunking" (arXiv 2409.04701) for jina-embeddings-v2-small-en.

For each BEIR dataset and chunking strategy:
  - chunk every document (character spans, shared by both methods)
  - naive: embed each chunk's text on its own
  - late:  embed the whole document once, mean-pool token embeddings per chunk span
           ([CLS] goes into the first chunk, [SEP] into the last, as in the paper)
  - score a document by its best chunk (max cosine), report nDCG@10
Also reports the no-chunking baseline (whole-document mean pooling).

Usage:
    python reproduce.py                                  # scifact, fixed + sentence
    python reproduce.py --datasets scifact nfcorpus --strategies fixed sentence
    python reproduce.py --max-docs 500                   # quick smoke test (scores not comparable)
"""

import argparse
import math
import re
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

MODEL = "jinaai/jina-embeddings-v2-small-en"
MAX_LEN = 8192

# Paper, Table 2, J2s column (nDCG@10 %): (naive, late)
PAPER = {
    ("scifact", "fixed"): (64.2, 66.1), ("scifact", "sentence"): (64.7, 65.2),
    ("nfcorpus", "fixed"): (23.5, 30.0), ("nfcorpus", "sentence"): (28.3, 30.0),
    ("fiqa", "fixed"): (33.3, 33.8), ("fiqa", "sentence"): (30.4, 33.9),
    ("trec-covid", "fixed"): (63.4, 64.7), ("trec-covid", "sentence"): (66.5, 66.6),
}


# ---------------------------------------------------------------- data

def load_beir(name, max_docs=None):
    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels_ds = load_dataset(f"BeIR/{name}-qrels", split="test")

    qrels = defaultdict(dict)
    for r in qrels_ds:
        qrels[str(r["query-id"])][str(r["corpus-id"])] = int(r["score"])

    docs = [(str(d["_id"]), f'{d["title"]} {d["text"]}'.strip()) for d in corpus]
    if max_docs:
        relevant = {d for q in qrels.values() for d in q}
        docs = [d for d in docs if d[0] in relevant][:max_docs] + \
               [d for d in docs if d[0] not in relevant][: max(0, max_docs // 2)]
    qs = [(str(q["_id"]), q["text"]) for q in queries if str(q["_id"]) in qrels]
    return docs, qs, qrels


# ---------------------------------------------------------------- chunkers (return char spans)

def chunk_fixed(text, tok, size=256):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True,
              truncation=True, max_length=MAX_LEN - 2)
    offs = enc["offset_mapping"]
    if not offs:
        return [(0, len(text))]
    return [(offs[i][0], offs[min(i + size, len(offs)) - 1][1]) for i in range(0, len(offs), size)]


SENT_RE = re.compile(r".+?(?:[.!?](?=\s|$)|$)", re.S)


def chunk_sentences(text, tok=None, per_chunk=5):
    sents = [(m.start(), m.end()) for m in SENT_RE.finditer(text) if text[m.start():m.end()].strip()]
    if not sents:
        return [(0, len(text))]
    return [(sents[i][0], sents[min(i + per_chunk, len(sents)) - 1][1]) for i in range(0, len(sents), per_chunk)]


CHUNKERS = {"fixed": chunk_fixed, "sentence": chunk_sentences}


# ---------------------------------------------------------------- embedding

def batches_by_length(items, lengths, max_tokens):
    """Group indices (sorted by length) so each batch has <= max_tokens padded tokens."""
    order = np.argsort(lengths)[::-1]
    batch, longest = [], 0
    for i in order:
        longest_new = max(longest, lengths[i])
        if batch and longest_new * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest_new = [], lengths[i]
        batch.append(i)
        longest = longest_new
    if batch:
        yield batch


@torch.no_grad()
def embed_texts(model, tok, texts, max_tokens):
    """Plain mean-pooled embeddings (what model.encode does for jina v2). Returns normalized np array."""
    lengths = [len(t) // 3 + 2 for t in texts]  # cheap length estimate for batching
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for idx in batches_by_length(texts, lengths, max_tokens):
        enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                  max_length=MAX_LEN, return_tensors="pt")
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        emb = (h * m).sum(1) / m.sum(1)
        out[idx] = torch.nn.functional.normalize(emb, dim=-1).numpy()
    return out


@torch.no_grad()
def embed_late(model, tok, texts, spans_per_doc, max_tokens):
    """Late chunking. Returns (chunk_embs list-of-arrays per doc, whole-doc embeddings)."""
    lengths = [len(t) // 3 + 2 for t in texts]
    chunk_out = [None] * len(texts)
    doc_out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for idx in batches_by_length(texts, lengths, max_tokens):
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LEN,
                  return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")
        h = model(**enc).last_hidden_state
        for b, i in enumerate(idx):
            n = int(enc["attention_mask"][b].sum())
            tokens = h[b, :n]                              # includes [CLS] ... [SEP]
            starts = offsets[b, :n, 0].numpy()
            span_starts = np.array([s for s, _ in spans_per_doc[i]])
            # chunk index of each token = last chunk whose start <= token start
            assign = np.clip(np.searchsorted(span_starts, starts, side="right") - 1, 0, len(span_starts) - 1)
            assign[0] = 0                                  # [CLS] -> first chunk
            assign[n - 1] = len(span_starts) - 1           # [SEP] -> last chunk
            assign_t = torch.from_numpy(assign)
            embs = []
            for c in range(len(span_starts)):
                sel = tokens[assign_t == c]
                if len(sel) == 0:                           # chunk fell past truncation
                    sel = tokens[n - 1 : n]
                embs.append(sel.mean(0))
            embs = torch.nn.functional.normalize(torch.stack(embs), dim=-1)
            chunk_out[i] = embs.numpy()
            doc_out[i] = torch.nn.functional.normalize(tokens.mean(0), dim=-1).numpy()
    return chunk_out, doc_out


# ---------------------------------------------------------------- evaluation

def ndcg_at_10(scores, doc_ids, q_ids, qrels):
    """scores: (Q, D) document scores. Linear gains, as trec_eval / pytrec_eval (BEIR)."""
    total = 0.0
    top = np.argsort(-scores, axis=1)[:, :10]
    for qi, qid in enumerate(q_ids):
        rel = qrels[qid]
        dcg = sum(rel.get(doc_ids[d], 0) / math.log2(r + 2) for r, d in enumerate(top[qi]))
        ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:10]
        idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
        total += dcg / idcg if idcg > 0 else 0.0
    return 100 * total / len(q_ids)


def doc_scores_from_chunks(q_emb, chunk_embs):
    """Max cosine over each document's chunks."""
    flat = np.concatenate(chunk_embs)
    starts = np.cumsum([0] + [len(c) for c in chunk_embs[:-1]])
    sims = q_emb @ flat.T
    return np.maximum.reduceat(sims, starts, axis=1)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["scifact"])
    ap.add_argument("--strategies", nargs="+", default=["fixed", "sentence"], choices=list(CHUNKERS))
    ap.add_argument("--max-docs", type=int, help="subsample corpus for a quick run")
    ap.add_argument("--max-tokens", type=int, default=16384, help="padded tokens per batch")
    args = ap.parse_args()

    sys.stdout.reconfigure(line_buffering=True)  # show progress even when output goes to a file
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).eval()

    rows = []
    for ds in args.datasets:
        docs, qs, qrels = load_beir(ds, args.max_docs)
        doc_ids, texts = [d[0] for d in docs], [d[1] for d in docs]
        q_ids = [q[0] for q in qs]
        print(f"\n[{ds}] {len(docs)} docs, {len(qs)} queries")

        t = time.time()
        q_emb = embed_texts(model, tok, [q[1] for q in qs], args.max_tokens)
        print(f"  queries embedded in {time.time() - t:.0f}s")

        nochunk_done = False
        for strat in args.strategies:
            spans = [CHUNKERS[strat](tx, tok) for tx in texts]
            n_chunks = sum(len(s) for s in spans)

            t = time.time()
            chunk_texts = [tx[s:e] for tx, sp in zip(texts, spans) for s, e in sp]
            naive_flat = embed_texts(model, tok, chunk_texts, args.max_tokens)
            bounds = np.cumsum([0] + [len(s) for s in spans])
            naive = [naive_flat[bounds[i]:bounds[i + 1]] for i in range(len(spans))]
            t_naive = time.time() - t

            t = time.time()
            late, whole = embed_late(model, tok, texts, spans, args.max_tokens)
            t_late = time.time() - t

            if not nochunk_done:
                rows.append((ds, "no chunking", ndcg_at_10(q_emb @ whole.T, doc_ids, q_ids, qrels), None, None))
                nochunk_done = True

            n = ndcg_at_10(doc_scores_from_chunks(q_emb, naive), doc_ids, q_ids, qrels)
            l = ndcg_at_10(doc_scores_from_chunks(q_emb, late), doc_ids, q_ids, qrels)
            rows.append((ds, strat, n, l, PAPER.get((ds, strat))))
            print(f"  {strat:<9} {n_chunks} chunks | naive {n:.1f} ({t_naive:.0f}s) | late {l:.1f} ({t_late:.0f}s)")

    print("\nnDCG@10 (%)        ours: naive   late  | paper: naive   late")
    for ds, strat, n, l, p in rows:
        if l is None:
            print(f"{ds:<10} {strat:<12}  {n:6.1f}          |")
        else:
            ps = f"{p[0]:6.1f} {p[1]:6.1f}" if p else "     -      -"
            print(f"{ds:<10} {strat:<12}  {n:6.1f} {l:6.1f}  |  {ps}")
    if args.max_docs:
        print("\n(--max-docs set: corpus subsampled, numbers are NOT comparable to the paper)")


if __name__ == "__main__":
    main()
