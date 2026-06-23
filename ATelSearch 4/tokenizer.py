"""
tokenizer.py - Two hand-written tokenizers, no external libraries.

Why two?
--------
A tokenizer turns text into a list of integer IDs the model can read.

  * WordTokenizer  - splits on whitespace/punctuation. Simple and easy to read,
                     but every rare object name ("SN2018lab", "MAXIJ1631-479")
                     becomes its own vocabulary entry, so the vocab explodes and
                     anything unseen at test time becomes <unk> (unknown).

  * BPETokenizer   - "Byte Pair Encoding". Learns frequent character chunks and
                     merges them step by step ("super" + "nova"). Rare words get
                     broken into known sub-pieces instead of vanishing into <unk>.
                     Astronomy text is full of rare tokens, so BPE is the default.

Trade-off in one line: word-level is simpler to understand; BPE handles the
weird object names that fill ATel telegrams, at the cost of a slightly more
involved algorithm. Both are implemented here from scratch.

Special tokens: <pad>=0, <unk>=1, <bos>=2, <eos>=3.
"""

from __future__ import annotations

import re
import json
import collections
from typing import List, Dict, Tuple

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIALS = [PAD, UNK, BOS, EOS]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

# Split into word and punctuation pieces. Keeps decimals/identifiers reasonably
# together while separating most punctuation.
_WORD_RE = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?|[^\sA-Za-z0-9]")


def basic_tokenize(text: str) -> List[str]:
    """Lowercase + regex split into rough word/punct pieces (shared pre-step)."""
    return _WORD_RE.findall(text.lower())


# ===========================================================================
# Word-level tokenizer
# ===========================================================================
class WordTokenizer:
    kind = "word"

    def __init__(self, vocab: Dict[str, int] = None, max_vocab: int = 20000,
                 min_freq: int = 2):
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.stoi: Dict[str, int] = vocab or {}
        self.itos: Dict[int, str] = {i: s for s, i in self.stoi.items()}

    def train(self, texts: List[str]):
        counter = collections.Counter()
        for t in texts:
            counter.update(basic_tokenize(t))
        self.stoi = {s: i for i, s in enumerate(SPECIALS)}
        for tok, freq in counter.most_common():
            if freq < self.min_freq:
                break
            if len(self.stoi) >= self.max_vocab:
                break
            if tok not in self.stoi:
                self.stoi[tok] = len(self.stoi)
        self.itos = {i: s for s, i in self.stoi.items()}
        return self

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        ids = [self.stoi.get(tok, UNK_ID) for tok in basic_tokenize(text)]
        if add_special:
            ids = [BOS_ID] + ids + [EOS_ID]
        return ids

    def decode(self, ids: List[int]) -> str:
        toks = [self.itos.get(i, UNK) for i in ids
                if i not in (PAD_ID, BOS_ID, EOS_ID)]
        return " ".join(toks)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)


# ===========================================================================
# Byte Pair Encoding tokenizer (from scratch)
# ===========================================================================
class BPETokenizer:
    kind = "bpe"

    def __init__(self, num_merges: int = 4000):
        self.num_merges = num_merges
        self.merges: List[Tuple[str, str]] = []          # ordered merge rules
        self.ranks: Dict[Tuple[str, str], int] = {}      # pair -> merge rank
        self.stoi: Dict[str, int] = {}
        self.itos: Dict[int, str] = {}
        self._cache: Dict[str, List[str]] = {}

    # --- training -----------------------------------------------------------
    @staticmethod
    def _word_to_symbols(word: str) -> List[str]:
        # End-of-word marker "</w>" lets BPE know where words end.
        return list(word) + ["</w>"]

    def train(self, texts: List[str], verbose: bool = False):
        # 1) Count words (using the shared pre-tokenizer).
        word_counts = collections.Counter()
        for t in texts:
            word_counts.update(basic_tokenize(t))

        # 2) Represent each word as a list of symbols.
        corpus: Dict[Tuple[str, ...], int] = {
            tuple(self._word_to_symbols(w)): c for w, c in word_counts.items()
        }

        self.merges = []
        for step in range(self.num_merges):
            # Count adjacent symbol pairs weighted by word frequency.
            pairs = collections.Counter()
            for symbols, freq in corpus.items():
                for a, b in zip(symbols, symbols[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            best, best_freq = pairs.most_common(1)[0]
            if best_freq < 2:
                break
            self.merges.append(best)

            # Merge the winning pair everywhere in the corpus.
            new_corpus: Dict[Tuple[str, ...], int] = {}
            a, b = best
            for symbols, freq in corpus.items():
                merged = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                        merged.append(a + b)
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                new_corpus[tuple(merged)] = freq
            corpus = new_corpus
            if verbose and (step + 1) % 500 == 0:
                print(f"[bpe] merge {step + 1}/{self.num_merges}")

        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._build_vocab(corpus)
        self._cache = {}
        return self

    def _build_vocab(self, corpus):
        # Vocabulary = specials + every symbol that appears in the merged corpus.
        symbols = set()
        for syms in corpus:
            symbols.update(syms)
        # Also include single characters so any future char can be represented.
        for syms in corpus:
            for s in syms:
                for ch in s.replace("</w>", ""):
                    symbols.add(ch)
        self.stoi = {s: i for i, s in enumerate(SPECIALS)}
        for sym in sorted(symbols):
            if sym not in self.stoi:
                self.stoi[sym] = len(self.stoi)
        self.itos = {i: s for s, i in self.stoi.items()}

    # --- applying merges to a single word -----------------------------------
    def _bpe_word(self, word: str) -> List[str]:
        if word in self._cache:
            return self._cache[word]
        symbols = self._word_to_symbols(word)
        while len(symbols) > 1:
            # Find the highest-priority (lowest rank) adjacent pair present.
            best_rank = None
            best_i = None
            for i, (a, b) in enumerate(zip(symbols, symbols[1:])):
                r = self.ranks.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_i is None:
                break
            a, b = symbols[best_i], symbols[best_i + 1]
            symbols = symbols[:best_i] + [a + b] + symbols[best_i + 2:]
        self._cache[word] = symbols
        return symbols

    # --- encode / decode ----------------------------------------------------
    def encode(self, text: str, add_special: bool = True) -> List[int]:
        ids = []
        for word in basic_tokenize(text):
            for sym in self._bpe_word(word):
                if sym in self.stoi:
                    ids.append(self.stoi[sym])
                else:
                    # Fall back to characters, then <unk> for anything unseen.
                    for ch in sym.replace("</w>", ""):
                        ids.append(self.stoi.get(ch, UNK_ID))
        if add_special:
            ids = [BOS_ID] + ids + [EOS_ID]
        return ids

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            if i in (PAD_ID, BOS_ID, EOS_ID):
                continue
            out.append(self.itos.get(i, UNK))
        text = "".join(out).replace("</w>", " ")
        return re.sub(r"\s+", " ", text).strip()

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)


# ===========================================================================
# Save / load (single JSON file, works for either kind)
# ===========================================================================
def save_tokenizer(tok, path: str):
    payload = {"kind": tok.kind, "stoi": tok.stoi}
    if isinstance(tok, BPETokenizer):
        payload["merges"] = tok.merges
        payload["num_merges"] = tok.num_merges
    if isinstance(tok, WordTokenizer):
        payload["max_vocab"] = tok.max_vocab
        payload["min_freq"] = tok.min_freq
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def load_tokenizer(path: str):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    stoi = {s: int(i) for s, i in payload["stoi"].items()}
    if payload["kind"] == "bpe":
        tok = BPETokenizer(num_merges=payload.get("num_merges", 4000))
        tok.merges = [tuple(m) for m in payload.get("merges", [])]
        tok.ranks = {pair: i for i, pair in enumerate(tok.merges)}
        tok.stoi = stoi
        tok.itos = {i: s for s, i in stoi.items()}
        return tok
    else:
        tok = WordTokenizer(max_vocab=payload.get("max_vocab", 20000),
                            min_freq=payload.get("min_freq", 2))
        tok.stoi = stoi
        tok.itos = {i: s for s, i in stoi.items()}
        return tok


def build_tokenizer(kind: str, **kwargs):
    if kind == "bpe":
        return BPETokenizer(num_merges=kwargs.get("num_merges", 4000))
    return WordTokenizer(max_vocab=kwargs.get("max_vocab", 20000),
                         min_freq=kwargs.get("min_freq", 2))


# ===========================================================================
# Quick self-test
# ===========================================================================
if __name__ == "__main__":
    sample = [
        "We report spectroscopic observations of SN2018lab in galaxy IC 2163.",
        "MAXI J1631-479 is a new bright hard X-ray transient in outburst.",
        "Optical follow-up of a gravitational wave event with redshift 0.05.",
    ]
    print("=== Word tokenizer ===")
    wt = WordTokenizer(max_vocab=500, min_freq=1).train(sample)
    print("vocab:", wt.vocab_size)
    ids = wt.encode(sample[0])
    print("ids:", ids)
    print("decode:", wt.decode(ids))

    print("\n=== BPE tokenizer ===")
    bt = BPETokenizer(num_merges=200).train(sample)
    print("vocab:", bt.vocab_size)
    ids = bt.encode("X-ray transient outburst SN2018xyz")
    print("ids:", ids)
    print("decode:", bt.decode(ids))
    print("pieces for 'SN2018xyz':", bt._bpe_word("sn2018xyz"))
