"""Score web documents with the common-sense classifier and keep the common ones.

Output: data/processed/web_common.jsonl.gz with {"text","bucket","source","p"}.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re

import joblib
import numpy as np

SENT_RE = re.compile(r"[。！？!?]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NEG_WORDS = ["代码", "函数", "算法", "股票", "基金", "诉讼", "临床", "剂量", "论文", "光刻", "芯片"]
DAILY_WORDS = ["孩子", "家长", "学校", "做饭", "超市", "天气", "感冒", "公交", "地铁", "邻居"]


def style_ok(t: str) -> bool:
    n = len(t)
    if not (80 <= n <= 1500):
        return False
    if len(CJK_RE.findall(t)) / n < 0.5:
        return False
    sents = [s for s in SENT_RE.split(t) if s.strip()]
    if not sents:
        return False
    if sum(len(s) for s in sents) / len(sents) > 50:
        return False
    if sum(w in t for w in NEG_WORDS) >= 2:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skypile", default="data/sources/skypile")
    ap.add_argument("--model", default="classifier/common_sense_lr.joblib")
    ap.add_argument("--out", default="data/processed/web_common.jsonl.gz")
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--max-docs", type=int, default=600_000)
    args = ap.parse_args()

    clf = joblib.load(args.model)
    files = sorted(glob.glob(os.path.join(args.skypile, "*.jsonl")))
    print("files", files)

    kept = seen = 0
    chars = 0
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        for path in files:
            batch = []
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if kept >= args.max_docs:
                        break
                    try:
                        t = json.loads(line)["text"].strip()
                    except Exception:
                        continue
                    seen += 1
                    if not style_ok(t):
                        continue
                    batch.append(t)
                    if len(batch) >= 2048:
                        probs = clf.predict_proba(batch)[:, 1]
                        for txt, p in zip(batch, probs):
                            if p >= args.threshold:
                                bucket = "F2" if sum(w in txt for w in DAILY_WORDS) >= 1 else "F1"
                                out.write(json.dumps({"text": txt, "bucket": bucket,
                                                      "source": "skypile", "p": round(float(p), 4)},
                                                     ensure_ascii=False) + "\n")
                                kept += 1
                                chars += len(txt)
                        batch = []
            print(path, "seen", seen, "kept", kept, flush=True)

    meta = {"seen": seen, "kept": kept, "chars": chars, "threshold": args.threshold,
            "est_tokens": int(chars / 1.6)}
    json.dump(meta, open("data/processed/web_common_meta.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
