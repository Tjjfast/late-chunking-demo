"""
Late chunking vs naive chunking: a small local demo (arXiv 2409.04701).

Naive:  split text -> embed each chunk on its own -> chunk vectors know only their own words.
Late:   embed the WHOLE text once -> keep the token vectors -> mean-pool them per chunk span.
        Each chunk vector has "seen" the rest of the document through attention.

Run:
    pip install -r requirements.txt
    python demo.py
    python demo.py --query "population of Berlin"
"""

import argparse
import re

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

# Late chunking needs a long-context model that uses MEAN pooling.
# jina-embeddings-v2-small-en: 8192-token context, 512-dim, ~33M params, runs fine on CPU.
MODEL = "jinaai/jina-embeddings-v2-small-en"

DOC = (
    "Berlin is the capital and largest city of Germany, both by area and by population. "
    "Its more than 3.85 million inhabitants make it the European Union's most populous city, "
    "as measured by population within city limits. "
    "The city is also one of the states of Germany, and is the third smallest state in the country in terms of area."
)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences. Swap in any chunker (fixed tokens, semantic, ...)."""
    return [(m.start(), m.end()) for m in re.finditer(r"[^.!?]+[.!?]", text)]


def char_to_token_spans(offsets, char_spans):
    """Map character spans to token index ranges using the tokenizer's offset mapping."""
    token_spans = []
    for cs, ce in char_spans:
        idx = [i for i, (ts, te) in enumerate(offsets) if te > ts and ts >= cs and te <= ce]
        token_spans.append((idx[0], idx[-1] + 1))
    return token_spans


@torch.no_grad()
def token_embeddings(model, tok, text):
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=8192)
    offsets = enc.pop("offset_mapping")[0].tolist()
    out = model(**enc).last_hidden_state[0]  # (num_tokens, dim)
    return out, offsets


@torch.no_grad()
def mean_pooled(model, tok, text):
    enc = tok(text, return_tensors="pt")
    return model(**enc).last_hidden_state[0].mean(dim=0)


def late_chunk(model, tok, text, char_spans):
    tokens, offsets = token_embeddings(model, tok, text)          # 1 forward pass, full context
    spans = char_to_token_spans(offsets, char_spans)
    return [tokens[s:e].mean(dim=0) for s, e in spans]            # pool AFTER the transformer


def naive_chunk(model, tok, text, char_spans):
    return [mean_pooled(model, tok, text[s:e]) for s, e in char_spans]  # 1 pass per chunk, no context


def cos(a, b):
    a, b = a.numpy(), b.numpy()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="Berlin")
    ap.add_argument("--file", help="optional .txt file to use instead of the built-in example")
    args = ap.parse_args()

    text = open(args.file, encoding="utf-8").read() if args.file else DOC
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).eval()

    spans = sentence_spans(text)
    q = mean_pooled(model, tok, args.query)  # the query is embedded normally
    naive = naive_chunk(model, tok, text, spans)
    late = late_chunk(model, tok, text, spans)

    print(f'query: "{args.query}"\n')
    print(f"{'naive':>7} {'late':>7}  chunk")
    for (s, e), n, l in zip(spans, naive, late):
        chunk = text[s:e].strip()
        print(f"{cos(q, n):7.3f} {cos(q, l):7.3f}  {chunk[:80]}{'...' if len(chunk) > 80 else ''}")


if __name__ == "__main__":
    main()
