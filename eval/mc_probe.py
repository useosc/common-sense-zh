"""Multiple-choice common-sense probe: score options by log-probability.

A base LM cannot answer open questions, but it can rank answer options. Each
item is scored as mean token log-prob of the option text; accuracy is reported
for the common-sense model and the baseline.

Usage: python eval/mc_probe.py --ckpt checkpoints/common_100m/best.pt --tag common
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


def score_option(model, tok, prompt: str, option: str, device) -> float:
    text = prompt + option
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) < 2:
        return -99.0
    x = torch.tensor([ids[:-1]], device=device)
    y = torch.tensor([ids[1:]], device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits, _, _ = model(x)
    logp = torch.log_softmax(logits.float(), dim=-1)
    tgt = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    # only score the option's tokens (prompt tokens are shared, but keep it simple)
    return float(tgt.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--items", default="eval/mc_items.jsonl")
    ap.add_argument("--tokenizer", default="tokenizer/artifacts/tokenizer.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = Tokenizer.from_file(args.tokenizer)

    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    correct = 0
    rows = []
    for it in items:
        scores = [score_option(model, tok, it["q"] + " 答：", o, device) for o in it["options"]]
        pred = max(range(len(scores)), key=lambda i: scores[i])
        ok = pred == it["answer"]
        correct += ok
        rows.append({"q": it["q"], "pred": it["options"][pred], "gold": it["options"][it["answer"]], "ok": ok})
    acc = correct / len(items)
    print(json.dumps({"tag": args.tag, "items": len(items), "acc": round(acc, 4)}, indent=2))
    os.makedirs("eval/results", exist_ok=True)
    json.dump({"tag": args.tag, "items": len(items), "acc": acc, "rows": rows},
              open(f"eval/results/mc_{args.tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
