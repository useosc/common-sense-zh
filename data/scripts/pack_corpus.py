"""Tokenize a corpus into train.bin / val.bin (uint16) + meta.json."""
from __future__ import annotations

import argparse
import gzip
import json
import os

import numpy as np
from tokenizers import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/corpus_common.jsonl.gz")
    ap.add_argument("--out", default="data/tokenized_common")
    ap.add_argument("--tokenizer", default="tokenizer/artifacts/tokenizer.json")
    ap.add_argument("--val-ratio", type=float, default=0.01)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eos = tok.token_to_id("<|endoftext|>")

    docs, chars, total_bytes = [], 0, 0
    with gzip.open(args.corpus, "rt", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            docs.append(t)
            chars += len(t)
            total_bytes += len(t.encode("utf-8"))
    print(f"docs={len(docs)} chars={chars/1e6:.1f}M")

    enc = tok.encode_batch(docs, add_special_tokens=False)
    ids = np.concatenate([np.asarray(e.ids, dtype=np.uint16) for e in enc]
                         + [np.array([eos], dtype=np.uint16)] * len(enc))
    n = len(ids)
    n_val = max(100_000, int(n * args.val_ratio))
    split = n - n_val
    ids[:split].tofile(os.path.join(args.out, "train.bin"))
    ids[split:].tofile(os.path.join(args.out, "val.bin"))
    meta = {"tokens": int(n), "tokens_train": int(split), "tokens_val": int(n_val),
            "bytes_per_token": total_bytes / max(n, 1), "vocab_size": tok.get_vocab_size(),
            "eos_id": eos, "docs": len(docs)}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
