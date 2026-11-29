"""Chat / compare with a trained checkpoint.

Batch mode (writes a table of outputs):
  python eval/chat.py --ckpt checkpoints/common_100m/best.pt --prompts eval/prompts.jsonl --out eval/samples/quick_common.txt

Interactive mode:
  python eval/chat.py --ckpt checkpoints/common_100m/best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def load(ckpt: str, device: str):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg


def gen(model, tok, prompt: str, device: str, n: int = 60, temp: float = 0.7, topk: int = 40) -> str:
    ids = tok.encode(prompt, add_special_tokens=False).ids
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        y = model.generate(x, max_new_tokens=n, temperature=temp, top_k=topk,
                           eos_id=tok.token_to_id("<|endoftext|>"))
    return tok.decode(y[0].tolist(), skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/artifacts/tokenizer.json")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load(args.ckpt, device)
    tok = Tokenizer.from_file(args.tokenizer)

    if args.prompts:
        items = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
        lines = []
        for it in items:
            out = gen(model, tok, it["prompt"], device, n=args.n)
            lines.append(f"[{it['lang']}] {it['prompt']}\n{out}\n")
            print(lines[-1])
        if args.out:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            open(args.out, "w", encoding="utf-8").write("\n".join(lines))
            print("saved", args.out)
        return

    print("输入内容回车生成，空行退出。")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print(gen(model, tok, q, device, n=args.n))


if __name__ == "__main__":
    main()
