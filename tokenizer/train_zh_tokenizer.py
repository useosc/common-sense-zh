"""Train appends-eos BPE tokenizer on a corpus sample."""
from __future__ import annotations

import argparse
import gzip
import json
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.normalizers import NFC, Sequence

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/corpus_common.jsonl.gz")
    ap.add_argument("--out", default="tokenizer/artifacts")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--mb", type=float, default=120)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    texts, total = [], 0
    with gzip.open(args.corpus, "rt", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            texts.append(t)
            total += len(t)
            if total >= args.mb * 1_000_000:
                break
    print(f"tokenizer sample: {len(texts)} docs, {total/1e6:.0f}M chars")

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = Sequence([NFC()])
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size, special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), min_frequency=2, show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(os.path.join(args.out, "tokenizer.json"))
    json.dump({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"},
              open(os.path.join(args.out, "special_tokens_map.json"), "w"), ensure_ascii=False)
    json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|endoftext|>",
               "pad_token": "<|endoftext|>", "model_max_length": 512},
              open(os.path.join(args.out, "tokenizer_config.json"), "w"), ensure_ascii=False)
    print("vocab", tok.get_vocab_size())


if __name__ == "__main__":
    main()
