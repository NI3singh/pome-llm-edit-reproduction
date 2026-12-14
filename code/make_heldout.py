#!/usr/bin/env python3
"""Held-out tuning slice: the first N problems of the original GSM8K training split."""
import argparse
import json
import os
import urllib.request

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = urllib.request.urlopen(URL, timeout=120).read().decode("utf-8")
    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        rows.append({"query": item["question"], "response": item["answer"]})
        if len(rows) >= args.n:
            break
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", args.out, len(rows), "problems")


if __name__ == "__main__":
    main()
