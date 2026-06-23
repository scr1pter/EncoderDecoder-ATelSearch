"""
search.py - Interactive semantic search over the ATel corpus.

Type a plain-English query and get back the most semantically similar telegrams,
ranked by cosine similarity of their embeddings -- even when the keywords don't
literally match.

Usage
-----
    python search.py
    python search.py --query "optical follow-up of a gravitational wave event"
    python search.py --subject X-ray --from 2018-01-01 --to 2018-12-31

Interactive commands (type at the > prompt):
    :subject <tag>     filter to telegrams whose subjects contain <tag>
    :from <YYYY-MM-DD>  set start date
    :to <YYYY-MM-DD>    set end date
    :clear             clear all filters
    :k <n>             change number of results
    :quit              exit
    <anything else>    treated as a search query
"""

from __future__ import annotations

import argparse
import sys

import common


def run_query(bundle, query, subject, date_from, date_to, top_k):
    allowed = common.filter_indices(bundle["meta"], subject, date_from, date_to)
    if not allowed:
        print("  (no telegrams match the current filters)")
        return
    qv = common.encode_query(bundle, query)
    hits = common.rank(qv, bundle["emb"], allowed=allowed, top_k=top_k)
    if not hits:
        print("  (no results)")
        return
    print(f"\nTop {len(hits)} results for: \"{query}\"")
    flt = []
    if subject:
        flt.append(f"subject~={subject}")
    if date_from:
        flt.append(f"from={date_from}")
    if date_to:
        flt.append(f"to={date_to}")
    if flt:
        print("filters:", ", ".join(flt))
    print("-" * 72)
    for r, (idx, score) in enumerate(hits, start=1):
        print(common.format_hit(bundle["meta"][idx], score, r))
        print()


def main():
    ap = argparse.ArgumentParser(description="ATelSearch semantic search")
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--subject", type=str, default=None)
    ap.add_argument("--from", dest="date_from", type=str, default=None)
    ap.add_argument("--to", dest="date_to", type=str, default=None)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    if not common.artifacts_exist():
        print("No trained model found. Train first:  python train.py --limit 300 --epochs 3")
        sys.exit(1)

    print("Loading model + corpus embeddings ...")
    bundle = common.load_bundle()
    print(f"Ready. {len(bundle['meta'])} telegrams indexed on {bundle['device']}.")

    subject, date_from, date_to, top_k = args.subject, args.date_from, args.date_to, args.k

    if args.query:
        run_query(bundle, args.query, subject, date_from, date_to, top_k)
        return

    print("\nType a query, or a :command. Type :quit to exit.")
    print("Tip: try words the corpus uses -- supernova, X-ray, outburst, redshift, GRB.\n")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":quit", ":q", ":exit"):
            break
        if line.startswith(":subject"):
            subject = line[len(":subject"):].strip() or None
            print(f"  subject filter = {subject}")
            continue
        if line.startswith(":from"):
            date_from = line[len(":from"):].strip() or None
            print(f"  from = {date_from}")
            continue
        if line.startswith(":to"):
            date_to = line[len(":to"):].strip() or None
            print(f"  to = {date_to}")
            continue
        if line.startswith(":k"):
            try:
                top_k = int(line[len(":k"):].strip())
            except ValueError:
                print("  usage: :k 10")
            continue
        if line == ":clear":
            subject = date_from = date_to = None
            print("  filters cleared")
            continue
        run_query(bundle, line, subject, date_from, date_to, top_k)


if __name__ == "__main__":
    main()
