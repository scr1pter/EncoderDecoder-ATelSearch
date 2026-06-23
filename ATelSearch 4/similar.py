"""
similar.py - Given one telegram, find others about the same object/event.

This uses the same embeddings as search, but the "query" is an existing
telegram's own embedding. Great for finding follow-up reports (e.g. all the
ATels tracking one supernova or X-ray transient).

Usage
-----
    python similar.py 12340            # find telegrams similar to ATEL #12340
    python similar.py 12340 --k 10
    python similar.py                  # interactive: type an ATel number
"""

from __future__ import annotations

import argparse
import sys
import re

import common


def find_index_by_number(meta, num):
    num = int(re.sub(r"\D", "", str(num)))
    for i, m in enumerate(meta):
        if m["num_int"] == num:
            return i
    return None


def show_similar(bundle, num, top_k):
    meta = bundle["meta"]
    idx = find_index_by_number(meta, num)
    if idx is None:
        print(f"  ATEL #{num} is not in the indexed corpus.")
        return
    src = meta[idx]
    print(f"\nSeed: {src['number']}  ({src.get('date_iso') or '?'})")
    print(f"      {src['title']}")
    print(f"      subjects: {', '.join(src.get('subjects', []))}")
    print("-" * 72)
    qv = bundle["emb"][idx]                       # the telegram's own embedding
    hits = common.rank(qv, bundle["emb"], top_k=top_k, exclude={idx})
    if not hits:
        print("  (no similar telegrams found)")
        return
    for r, (j, score) in enumerate(hits, start=1):
        print(common.format_hit(meta[j], score, r))
        print()


def main():
    ap = argparse.ArgumentParser(description="Find related telegrams")
    ap.add_argument("number", nargs="?", default=None,
                    help="ATel number, e.g. 12340")
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    if not common.artifacts_exist():
        print("No trained model found. Train first:  python train.py --limit 300 --epochs 3")
        sys.exit(1)

    print("Loading model + corpus embeddings ...")
    bundle = common.load_bundle()
    print(f"Ready. {len(bundle['meta'])} telegrams indexed.")

    if args.number:
        show_similar(bundle, args.number, args.k)
        return

    print("\nType an ATel number (e.g. 12340), or :quit.")
    while True:
        try:
            line = input("ATel #> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line in (":quit", ":q", ":exit"):
            break
        if not line:
            continue
        show_similar(bundle, line, args.k)


if __name__ == "__main__":
    main()
