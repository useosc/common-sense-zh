"""Split MC results into items whose answer is covered by the synthetic facts vs not.

The synthetic facts are part of the training corpus, so items that overlap them
measure memorisation of the seed data; the unseen subset is the generalisation
signal. Run after mc_probe.py.

Usage: python eval/analyze_probe.py --tag common
"""
from __future__ import annotations

import argparse
import gzip
import json
import re

CJK = re.compile(r"[\u4e00-\u9fff]")


def norm(s: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="common")
    ap.add_argument("--facts", default="data/processed/synth.jsonl.gz")
    args = ap.parse_args()

    corpus = []
    with gzip.open(args.facts, "rt", encoding="utf-8") as f:
        for line in f:
            corpus.append(norm(json.loads(line)["text"]))
    blob = "\n".join(corpus)

    data = json.load(open(f"eval/results/mc_{args.tag}.json", encoding="utf-8"))
    seen = unseen = seen_ok = unseen_ok = 0
    for r in data["rows"]:
        gold = r["gold"]
        key = norm(gold)[:12]
        overlap = key and key in blob
        if overlap:
            seen += 1
            seen_ok += r["ok"]
        else:
            unseen += 1
            unseen_ok += r["ok"]
    out = {
        "tag": args.tag,
        "total": len(data["rows"]),
        "acc_all": round((seen_ok + unseen_ok) / max(len(data["rows"]), 1), 4),
        "seen_in_facts": {"n": seen, "acc": round(seen_ok / max(seen, 1), 4)},
        "unseen": {"n": unseen, "acc": round(unseen_ok / max(unseen, 1), 4)},
    }
    print(json.dumps(out, indent=2))
    json.dump(out, open(f"eval/results/probe_split_{args.tag}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
