"""
data.py - Parse The Astronomer's Telegram (ATel) corpus into clean records,
and build label-free training pairs for contrastive learning.

Plain-English summary
----------------------
The raw file `data/Atels_text.txt` is a big text dump of telegrams. Each
telegram looks like:

    ATEL #12339                       ATEL #12339
    Title:   Spectroscopic Observation of AT2018lab ...
    Author:  C. D. Kilpatrick, R. J. Foley (UCSC)
    Queries: cdkilpat@ucsc.edu
    Posted:  30 Dec 2018; 06:55 UT
    Subjects:Optical, Supernovae, Transient

    <body paragraph(s)>
    ------------------------------------------------------------------
    http://www.astronomerstelegram.org/?read=12339

We parse that into a list of dicts:
    {number, title, authors, date, subjects:[...], body, url}

We then build "positive pairs" for training the search model WITHOUT any
human labels, using signals that already exist in the data:
    * title  <-> body          (a title is a natural short query for its body)
    * subjects-as-query <-> body  (the tags make a short pseudo-query)
    * first sentence <-> rest of body  (optional extra signal)

Run this file directly to see parsing stats and a couple of sample records:
    python data.py
"""

from __future__ import annotations

import csv
import os
import re
import sys
import json
import random
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TXT = os.path.join(HERE, "data", "Atels_text.txt")
DEFAULT_CSV = os.path.join(HERE, "data", "Processed_Atels.csv")

# A telegram entry begins with a line like "ATEL #12339" at the start of a line.
# Inline cross-references inside bodies look like "ATEL#12320" (no space) and do
# NOT sit at the start of a line, so this pattern won't accidentally split them.
ENTRY_RE = re.compile(r"^ATEL\s+#(\d+)", re.MULTILINE)

# Field patterns. Note: "Subjects:" often has no space after the colon.
TITLE_RE = re.compile(r"^Title:\s*(.*?)(?=^\w+?:|\Z)", re.MULTILINE | re.DOTALL)
AUTHOR_RE = re.compile(r"^Author:\s*(.*?)(?=^\w+?:|\Z)", re.MULTILINE | re.DOTALL)
POSTED_RE = re.compile(r"^Posted:\s*(.*?)$", re.MULTILINE)
SUBJECTS_RE = re.compile(r"^Subjects:\s*(.*?)$", re.MULTILINE)
READ_RE = re.compile(r"\?read=(\d+)")

# Lines we never want inside a cleaned body.
_NOISE_PREFIXES = (
    "Password Certification",
    "http://www.astronomerstelegram.org",
    "Tweet",
    "ATEL #",
    "==========",
    "----------",
)


@dataclass
class Record:
    number: str                       # canonical "ATEL #12339"
    num_int: int                      # 12339 (for sorting / lookup)
    title: str
    authors: str
    date: str                         # raw "30 Dec 2018; 06:55 UT"
    date_iso: Optional[str]           # "2018-12-30" if parseable, else None
    subjects: List[str] = field(default_factory=list)
    body: str = ""
    url: str = ""

    def as_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Date parsing
# ---------------------------------------------------------------------------
_MONTHS = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
    "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}
_DATE_RE = re.compile(r"(\d{1,2})\s+([A-Za-z]{3,})\s+(\d{4})")


def parse_date_iso(raw: str) -> Optional[str]:
    """Turn '30 Dec 2018; 06:55 UT' into '2018-12-30'. Return None if it can't."""
    if not raw:
        return None
    m = _DATE_RE.search(raw)
    if not m:
        return None
    day, mon, year = m.group(1), m.group(2)[:3].lower(), m.group(3)
    if mon not in _MONTHS:
        return None
    return f"{year}-{_MONTHS[mon]}-{int(day):02d}"


# ---------------------------------------------------------------------------
# Body cleaning
# ---------------------------------------------------------------------------
import html as _html

_TAG_RE = re.compile(r"<[^>]+>")


def _clean_body(raw_block: str) -> str:
    """Strip footer noise / separators / HTML and collapse whitespace."""
    lines = raw_block.splitlines()
    kept = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if any(s.startswith(p) for p in _NOISE_PREFIXES):
            # Footer/cross-link/separator -> stop; the rest is boilerplate.
            break
        kept.append(s)
    text = " ".join(kept)
    text = _TAG_RE.sub(" ", text)        # drop <a href=...> and other HTML tags
    text = _html.unescape(text)          # &amp; -> &, &gt; -> > etc.
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------
def parse_atels(txt_path: str = DEFAULT_TXT, verbose: bool = False) -> List[Record]:
    """Parse the raw ATel text file into a list of Record objects.

    Malformed entries (no Title or no body) are skipped, counted, and reported.
    """
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    starts = [m.start() for m in ENTRY_RE.finditer(text)]
    if not starts:
        raise ValueError(f"No 'ATEL #' entries found in {txt_path}")

    bounds = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(text)
        bounds.append((s, e))

    records: List[Record] = []
    skipped = 0
    seen = set()

    for s, e in bounds:
        block = text[s:e]
        num_m = ENTRY_RE.search(block)
        if not num_m:
            skipped += 1
            continue
        num_int = int(num_m.group(1))
        if num_int in seen:
            continue  # repeated header line for the same telegram

        title_m = TITLE_RE.search(block)
        if not title_m:
            skipped += 1
            continue
        seen.add(num_int)

        title = re.sub(r"\s+", " ", title_m.group(1)).strip()
        author_m = AUTHOR_RE.search(block)
        authors = re.sub(r"\s+", " ", author_m.group(1)).strip() if author_m else ""
        posted_m = POSTED_RE.search(block)
        date_raw = posted_m.group(1).strip() if posted_m else ""
        subj_m = SUBJECTS_RE.search(block)
        subjects = []
        if subj_m:
            subjects = [t.strip() for t in subj_m.group(1).split(",") if t.strip()]

        # Body starts after the last header field we found.
        header_end = 0
        for m in (subj_m, posted_m):
            if m:
                header_end = max(header_end, m.end())
        if header_end == 0 and title_m:
            header_end = title_m.end()
        body = _clean_body(block[header_end:])

        if len(body) < 20:  # too short to be a real telegram body
            skipped += 1
            continue

        read_m = READ_RE.search(block)
        read_num = read_m.group(1) if read_m else str(num_int)
        url = f"http://www.astronomerstelegram.org/?read={read_num}"

        records.append(Record(
            number=f"ATEL #{num_int}",
            num_int=num_int,
            title=title,
            authors=authors,
            date=date_raw,
            date_iso=parse_date_iso(date_raw),
            subjects=subjects,
            body=body,
            url=url,
        ))

    records.sort(key=lambda r: r.num_int)
    if verbose:
        print(f"[data] parsed {len(records)} records, skipped {skipped} malformed")
    return records


def crosscheck_with_csv(records: List[Record], csv_path: str = DEFAULT_CSV) -> Dict:
    """Light sanity check against Processed_Atels.csv (counts + number overlap)."""
    if not os.path.exists(csv_path):
        return {"csv_found": False}
    csv_numbers = set()
    csv.field_size_limit(10_000_000)
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            num = (row.get("number") or "").strip()
            m = re.search(r"(\d+)", num)
            if m:
                csv_numbers.add(int(m.group(1)))
    txt_numbers = {r.num_int for r in records}
    return {
        "csv_found": True,
        "csv_count": len(csv_numbers),
        "txt_count": len(txt_numbers),
        "in_both": len(csv_numbers & txt_numbers),
        "txt_only": len(txt_numbers - csv_numbers),
        "csv_only": len(csv_numbers - txt_numbers),
    }


# ---------------------------------------------------------------------------
# Training pairs (label-free positives for contrastive learning)
# ---------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def first_sentence(body: str) -> str:
    parts = _SENT_SPLIT.split(body.strip())
    return parts[0] if parts else body


def subjects_as_query(subjects: List[str]) -> str:
    """Turn ['Optical','Supernovae'] into a short pseudo-query string."""
    return " ".join(subjects)


def build_pairs(records: List[Record],
                use_title: bool = True,
                use_subjects: bool = True,
                use_firstsent: bool = True,
                min_body_chars: int = 40) -> List[Dict]:
    """Return a list of {query, doc, number, kind} positive training pairs."""
    pairs: List[Dict] = []
    for r in records:
        if len(r.body) < min_body_chars:
            continue
        if use_title and r.title:
            pairs.append({"query": r.title, "doc": r.body,
                          "number": r.number, "kind": "title"})
        if use_subjects and r.subjects:
            q = subjects_as_query(r.subjects)
            if q:
                pairs.append({"query": q, "doc": r.body,
                              "number": r.number, "kind": "subjects"})
        if use_firstsent:
            fs = first_sentence(r.body)
            rest = r.body[len(fs):].strip()
            if len(fs) > 15 and len(rest) > min_body_chars:
                pairs.append({"query": fs, "doc": rest,
                              "number": r.number, "kind": "firstsent"})
    return pairs


def train_test_split(records: List[Record], test_frac: float = 0.1, seed: int = 0):
    """Deterministic split of records into (train, test) by telegram."""
    rng = random.Random(seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    n_test = max(1, int(len(records) * test_frac))
    test_idx = set(idx[:n_test])
    train = [records[i] for i in idx[n_test:]]
    test = [records[i] for i in sorted(test_idx)]
    return train, test


def all_subject_tags(records: List[Record]) -> List[str]:
    """Sorted list of unique subject tags across the corpus."""
    tags = set()
    for r in records:
        tags.update(r.subjects)
    return sorted(tags)


# ---------------------------------------------------------------------------
# CLI: quick look at the parsed data
# ---------------------------------------------------------------------------
def _main():
    txt = DEFAULT_TXT
    if len(sys.argv) > 1:
        txt = sys.argv[1]
    records = parse_atels(txt, verbose=True)
    print(f"[data] total records: {len(records)}")

    cc = crosscheck_with_csv(records)
    print(f"[data] CSV cross-check: {json.dumps(cc)}")

    tags = all_subject_tags(records)
    print(f"[data] unique subject tags: {len(tags)}")
    print("       e.g.:", ", ".join(tags[:20]))

    pairs = build_pairs(records)
    kinds = {}
    for p in pairs:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    print(f"[data] training pairs: {len(pairs)}  by kind: {kinds}")

    print("\n=== sample records ===")
    for r in records[:2]:
        print(f"\n{r.number}  ({r.date_iso})")
        print("  title   :", r.title)
        print("  authors :", r.authors[:70])
        print("  subjects:", r.subjects)
        print("  url     :", r.url)
        print("  body[:160]:", r.body[:160], "...")


if __name__ == "__main__":
    _main()
