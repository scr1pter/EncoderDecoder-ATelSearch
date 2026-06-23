# ATelSearch — Semantic Search for Astronomy Telegrams

A small **encoder Transformer, built from scratch**, that does **semantic search**
over [The Astronomer's Telegram](http://www.astronomerstelegram.org/) (ATel) —
the short public notices astronomers post about new observations (supernovae,
X-ray transients, gamma-ray bursts, gravitational-wave follow-ups, and so on).

"From scratch" means the attention, multi-head attention, positional encoding,
and encoder blocks are all hand-written using only basic PyTorch pieces
(`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`). **No GPT, no BERT, no Llama, no
`torch.nn.Transformer`, no pretrained weights.**

---

## Why this is useful

Keyword search on ATel fails because astronomers describe the same thing in many
different ways: *"X-ray brightening"* vs *"hard X-ray transient"* vs *"outburst"*.
A keyword search for one phrase misses the others. This model learns **meaning**,
so a plain-English query finds the right telegrams even when the exact words
don't match.

It does four things:

1. **Semantic search** — type a query like *"optical follow-up of a gravitational
   wave event"* and get the most relevant telegrams, ranked.
2. **Find similar telegrams** — give it one ATel and it finds related ones (e.g.
   follow-up reports about the same object).
3. **Subject classification** — predict a telegram's subject tags (Optical, X-ray,
   Supernovae, GRB, AGN, …) from its text, and report accuracy.
4. **Filters** — narrow any search by subject tag and/or date range.

---

## Quick start on a Mac (step by step)

You don't need to touch the command line if you don't want to.

1. **Unzip** the project folder somewhere easy, like your Desktop.
2. Double-click **`1 - TRAIN.command`**.
   - The first time, macOS may warn that it's from an unidentified developer.
     If so: right-click the file → **Open** → **Open**. (You only do this once.)
   - A Terminal window opens and sets things up automatically: it makes a local
     Python environment, installs PyTorch + NumPy, trains a small model, and
     trains the subject classifier. This takes a few minutes the first time.
3. When it says **"Done!"**, double-click **`2 - SEARCH.command`**.
   - Wait for the **`>`** prompt to appear. If it looks "stuck," it's just
     embedding the telegrams — give it a moment.
   - Type a query and press Return. Try: `supernova in a nearby galaxy`.
   - Type `:quit` to exit.

That's it. Everything below is optional detail.

> **No Python installed?** Get it from <https://www.python.org/downloads/>
> (any 3.9+), then double-click `1 - TRAIN.command` again.

### Prefer the terminal?

```bash
cd ATelSearch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py --limit 400 --epochs 3     # small, fast first run
python classify.py --train                 # train the subject classifier
python search.py                           # interactive semantic search
```

---

## What each capability does (and how to run it)

### 1. Semantic search
```bash
python search.py
python search.py --query "tidal disruption event in a nearby galaxy"
python search.py --subject X-ray --from 2018-01-01 --to 2018-12-31
```
At the interactive `>` prompt you can also type commands:
`:subject X-ray`, `:from 2018-01-01`, `:to 2018-06-30`, `:k 10`, `:clear`, `:quit`.

### 2. Find similar / related telegrams
```bash
python similar.py 12340        # telegrams related to ATEL #12340
```
Useful for pulling together all the follow-up reports about one object.

### 3. Subject classification
```bash
python classify.py --train                       # train + print accuracy
python classify.py --number 12340                # predict tags for a telegram
python classify.py --text "bright hard X-ray transient in outburst"
```

### 4. Evaluation (prove it works with numbers)
```bash
python eval.py
```
Reports **Recall@k** and **MRR** for search, plus classification **F1 / accuracy**,
all on a held-out split the model never trained on.

### One-command convenience
```bash
python run.py            # trains a small model if needed, then opens search
python run.py --retrain  # force a fresh train
```

---

## Part 2 — The chat model (a decoder, built from scratch)

The search tool above uses an **encoder** (it *understands* text). To *generate*
text — "ask a question, get a written answer" — you need the other half of the
Transformer family: a **decoder**, the same kind of model ChatGPT is. This
project now includes one, also hand-written from scratch (`decoder_model.py`).

The new idea in a decoder is the **causal mask**: when predicting the next word,
the model is only allowed to look at the words *before* it, never ahead. Train it
to "predict the next token" over and over on the telegrams, and it learns to
write telegram-style text.

**How `chat.py` works (a small from-scratch RAG):**

1. Your **encoder** retrieves the most relevant *real* telegrams for your
   question (trustworthy source text).
2. Your **decoder** writes a telegram-style response, seeded by your question and
   the topic of the best match.

You always see the retrieved real telegrams next to the generated text, so you
can tell fact from model-writing.

**Run it (Mac):** double-click **`3 - TRAIN CHAT.command`** once, then
**`4 - CHAT.command`**. Or from the terminal:

```bash
python train_decoder.py --limit 400 --epochs 5   # quick first run
python chat.py                                    # ask questions
python chat.py --raw                              # decoder only, no retrieval
```

**Be realistic about this part.** A ~15M-parameter decoder trained from scratch
on only ~1,200 short telegrams will produce astronomy-*flavoured*, telegram-
*shaped* text that is often locally sensible but **not factually reliable**. This
is a genuine, correct decoder — it just doesn't have the data or compute that
makes ChatGPT fluent. That's exactly why we ground it with retrieval: trust the
retrieved telegrams for facts; treat the generated text as the small model's own
writing. Scaling this up (much more text, a GPU/cloud) is the real path to
fluency, and is in the roadmap.

---

## Part 3 — The web UI

`app.py` (FastAPI) wraps the trained models in a web service and serves a
single-page browser UI (`static/index.html`) with four tabs:

- **Search** — semantic search with subject/date filters (the headline feature).
- **Find similar** — related telegrams for a given ATel number.
- **Subject tagging** — predicted subject tags with confidence bars.
- **Ask (experimental)** — retrieval-grounded chat, clearly labelled as a small
  from-scratch generator that may be inaccurate.

**Run it (Mac):** double-click **`5 - WEB UI.command`** — it starts the server
and opens `http://localhost:8000`. Or from the terminal:

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

The UI is deliberately **search-first**: retrieval is the trustworthy, production
feature; generation is presented as a labelled experiment.

---

## Deploying to AWS (architecture)

The intended cloud design uses four AWS services, each for what it's actually
good at:

- **S3** — object storage for the dataset and the trained artifacts (model
  weights `encoder.pt` / `decoder.pt`, embeddings `corpus_emb.npy`, tokenizers).
- **SageMaker** — where the models are *trained* (a training job pulls data from
  S3, runs `train.py` / `train_decoder.py`, writes artifacts back to S3). This is
  the correct service for training custom PyTorch models — **not** Bedrock, which
  only serves/fine-tunes hosted foundation models.
- **EC2** — runs the FastAPI app (`app.py`) + UI as the always-on service,
  loading the artifacts from S3 at startup.
- **Lambda** — serverless helpers: e.g. an S3-triggered function that re-embeds
  the corpus when new data lands, or a lightweight classification endpoint.

```
        train                serve
  S3  ───────►  SageMaker  ───────►  S3 (artifacts)
   ▲                                   │
   │ data/artifacts                    ▼
  Lambda (S3-triggered jobs)        EC2  ──►  FastAPI + Web UI  ──►  users
                                        ▲
                                   Lambda (API helpers)
```

(Optional) **Bedrock** could replace the small from-scratch decoder in the chat
step with a hosted LLM for fluent answers — at the cost of "from scratch."

---

## How it works, in plain words

### What is an encoder Transformer?
It's a neural network that reads a piece of text and turns it into a single
**vector** (a list of numbers) — an "embedding" — that captures its meaning. Two
texts about the same thing get vectors that point in nearly the same direction,
so we can measure similarity with a simple dot product.

The pipeline for one telegram:

```
token ids → token embeddings → + positional encoding
         → [ encoder block ] × N → masked mean pooling → L2-normalize → embedding
```

### What is attention (the key idea)?
Each word produces three vectors: a **Query** ("what am I looking for?"), a
**Key** ("what do I offer?"), and a **Value** ("what I'll pass along"). A word
compares its Query against every other word's Key to decide *how much to pay
attention* to each of them, then mixes their Values accordingly. So the word
"outburst" can pull in context from "X-ray" and "transient" elsewhere in the
sentence. **Multi-head** attention just does this several times in parallel so
the model can track several kinds of relationships at once.

Because attention by itself ignores word order, we add a fixed
**positional encoding** (sine/cosine waves) so the model knows which word came
where.

### How does it learn to search? (contrastive training)
We never hand-label anything. We make "positive pairs" for free from the data:

- **title ↔ body** — a title is a natural short query for its own body,
- **subjects-as-query ↔ body** — the subject tags make a short pseudo-query,
- **first sentence ↔ rest of body**.

For a batch of N pairs we encode all the queries and all the bodies, then build
an N×N similarity grid. The correct match for query *i* is body *i* (the
diagonal); every other body in the batch is a **negative** ("in-batch
negatives"). The **InfoNCE** loss pushes the diagonal up and everything else
down. After training, matching query/body pairs sit close together — which is
exactly what semantic search needs.

### The tokenizer: word-level vs subword (BPE)
A tokenizer chops text into pieces and maps each to an integer.

- **Word-level** is the simplest: split on spaces/punctuation. Easy to
  understand, but every rare object name (`SN 2018lab`, `MAXI J1631-479`) becomes
  its own entry, the vocabulary explodes, and anything unseen becomes `<unk>`.
- **Subword / BPE** (Byte Pair Encoding) learns frequent character chunks and
  merges them step by step (`super` + `nova`). Rare words get split into known
  pieces instead of vanishing into `<unk>`.

Astronomy text is *full* of rare tokens, so **BPE is the default here**. Both are
implemented from scratch in `tokenizer.py`; switch with `--tokenizer word`.

---

## The files

| File | What it is |
|------|------------|
| `data.py` | Parses `Atels_text.txt` into clean records and builds training pairs. |
| `tokenizer.py` | Word-level **and** BPE tokenizers, written from scratch. |
| `model.py` | The encoder Transformer (attention, heads, positional encoding, blocks). |
| `train.py` | Contrastive (InfoNCE) training; saves model + corpus embeddings. |
| `search.py` | Interactive semantic search with subject/date filters. |
| `similar.py` | Find telegrams related to a given ATel. |
| `classify.py` | Subject-tag classifier head + accuracy report. |
| `eval.py` | Recall@k, MRR, and classification F1 on a held-out split. |
| `common.py` | Shared loading / encoding / ranking / filtering helpers. |
| `run.py` | Train-if-needed, then drop into interactive search. |
| `decoder_model.py` | A GPT-style **decoder** Transformer, from scratch (causal attention). |
| `train_decoder.py` | Trains the decoder (next-token prediction) on the corpus. |
| `chat.py` | Ask a question → encoder retrieves, decoder writes a response (RAG). |
| `app.py` | FastAPI web server: JSON API + serves the browser UI. |
| `static/index.html` | The single-page web UI (search / similar / tagging / chat). |
| `selftest.py` | ~1-minute end-to-end smoke test (needs torch). |
| `_verify_numpy.py` | A no-torch sanity check of the architecture math + plumbing. |
| `data/` | The bundled ATel dataset (`Atels_text.txt`, `Processed_Atels.csv`). |
| `artifacts/` | Created by training: weights, tokenizer, corpus embeddings. |

After training, the corpus embeddings are **saved to disk** (`artifacts/`), so
search starts instantly instead of re-embedding everything on every launch.

---

## Useful flags

```bash
# Train bigger / longer (wants more time, ideally a GPU):
python train.py --epochs 8 --batch-size 32 --d-model 256 --n-layers 4

# Train on everything:
python train.py --epochs 6

# Tiny first run to see it work quickly:
python train.py --limit 300 --epochs 3

# Use the word-level tokenizer instead of BPE:
python train.py --tokenizer word
```

Key flags: `--limit` (how many telegrams), `--epochs`, `--batch-size`, `--lr`,
`--tokenizer {bpe,word}`, `--num-merges` (BPE vocab size), `--d-model`,
`--n-heads`, `--n-layers`, `--max-len`.

---

## Tips for good results

- Start small: `--limit` with a few epochs for your first train, then scale up.
- Search with words the corpus actually uses: *supernova, X-ray, outburst, radio,
  redshift, transient, optical, GRB*.
- If a launch looks "stuck," it's usually embedding the corpus — wait for the
  `>` prompt before typing.

---

## Honest limits

- **Small model, small data (~1,200 telegrams).** It learns real astronomy
  semantics, but it is not a giant pretrained model. Expect it to be good, not
  superhuman.
- **No external knowledge.** It only knows what's in the ATel corpus, so it can't
  answer questions the telegrams don't contain.
- **Subject classification** is limited to the most common tags (rare tags don't
  have enough examples to learn from) and predicts multiple tags per telegram.
- **CPU by default.** Training is intentionally small so it runs on a laptop. The
  full corpus with a bigger model really wants a GPU or the cloud.
- **Exhaustive search.** Similarity is computed against every telegram. That's
  instant at this scale; for millions of documents you'd want an index (see
  below).

---

## What's next (roadmap)

- **Subword tokenizer tuning** — bigger BPE vocab, or byte-level BPE for full
  robustness to any object name.
- **Hard negatives** — instead of only in-batch negatives, mine tough non-matches
  (e.g. same subject, different object) to sharpen the embeddings.
- **FAISS for scale** — swap the brute-force dot product for a FAISS index so
  search stays fast at millions of documents.
- **FastAPI + web UI** — wrap `search.py` in a small API and a simple web page so
  it's clickable in a browser, not just a terminal.
- **Deploy to AWS** — containerize it and run the API on a small EC2 instance (or
  Lambda for the API + S3 for the saved embeddings).
- **Better evaluation** — human-judged relevance, and de-duplicating near-identical
  follow-up telegrams.

---

## How this was verified

- `python data.py` parses **1,203** telegrams and cross-checks 100% against the
  CSV.
- `python tokenizer.py` exercises both tokenizers (encode → decode round-trip).
- `python _verify_numpy.py` re-implements the model's forward pass in NumPy and
  confirms the math: embeddings are L2-normalized, attention weights form a valid
  probability distribution, masked mean pooling ignores padding, and the
  ranking + filters return the right results.
- `python selftest.py` (needs torch) runs the **whole** pipeline at tiny scale
  and asserts the contrastive loss goes **down** and a query retrieves its own
  document. Run it first if you want a 1-minute confidence check.
```bash
python selftest.py
```
```

Happy hunting — and clear skies. 🔭
