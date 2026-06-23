"""
chat.py - Ask a question, get an answer. Encoder (retriever) + decoder (writer).

This is a small, from-scratch Retrieval-Augmented Generation (RAG) loop:

  1. RETRIEVE - your trained ENCODER finds the telegrams most relevant to the
     question (these are real, trustworthy text).
  2. GENERATE - your trained DECODER writes a telegram-style response, seeded by
     the question and the topic of the best match.

Why both? The decoder alone is a tiny from-scratch model and will happily make
things up. Grounding it with real retrieved telegrams means you always get
truthful source material next to the model's generated text -- and you can see
exactly which telegrams the answer is based on.

Usage
-----
    python chat.py
    python chat.py --raw          # decoder only, no retrieval (pure generation)

Interactive commands:
    :raw            toggle retrieval grounding on/off
    :temp 0.8       sampling temperature (lower = safer, higher = more creative)
    :topk 40        top-k sampling
    :tokens 100     how many tokens to generate
    :quit
"""

from __future__ import annotations

import os
import sys
import json
import argparse

import torch

import common
from tokenizer import load_tokenizer
from decoder_model import GPTDecoder, DecoderConfig

ART = common.ART


def load_decoder(device):
    need = ["decoder.pt", "decoder_tokenizer.json", "decoder_config.json"]
    if not all(os.path.exists(os.path.join(ART, f)) for f in need):
        return None
    with open(os.path.join(ART, "decoder_config.json")) as f:
        cfg = DecoderConfig(**json.load(f)["model"])
    model = GPTDecoder(cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(ART, "decoder.pt"),
                                     map_location=device))
    model.eval()
    tok = load_tokenizer(os.path.join(ART, "decoder_tokenizer.json"))
    return {"model": model, "tok": tok, "cfg": cfg, "device": device}


def generate(dec, prompt, max_new_tokens, temperature, top_k):
    tok, model = dec["tok"], dec["model"]
    ids = tok.encode(prompt, add_special=True)[:-1]   # drop trailing <eos>
    ids = ids[-dec["cfg"].block_size:]
    x = torch.tensor([ids], device=dec["device"])
    out = model.generate(x, max_new_tokens=max_new_tokens,
                         temperature=temperature, top_k=top_k, eos_id=3)
    text = tok.decode(out[0].tolist())
    return text


def answer(dec, enc, question, use_rag, gen_kwargs):
    sources = []
    seed_subjects = "general"
    if use_rag and enc is not None:
        qv = common.encode_query(enc, question)
        hits = common.rank(qv, enc["emb"], top_k=3)
        for idx, score in hits:
            m = enc["meta"][idx]
            sources.append((m, score))
        if sources:
            seed_subjects = ", ".join(sources[0][0].get("subjects", [])) or "general"

    if sources:
        print("\nMost relevant telegrams (retrieved, real):")
        print("-" * 72)
        for r, (m, score) in enumerate(sources, 1):
            print(common.format_hit(m, score, r))
            print()

    # Seed the decoder with the topic + the question framed as a title.
    prompt = f"Subjects: {seed_subjects}\nTitle: {question}\nBody:"
    text = generate(dec, prompt, **gen_kwargs)
    # Show just the Body the model wrote, if present.
    body = text.split("Body:", 1)[-1].strip() if "Body:" in text else text
    print("Model-generated response (from-scratch decoder; may be inaccurate):")
    print("-" * 72)
    print(body)
    print("-" * 72)
    if sources:
        print("(Trust the retrieved telegrams above for facts; the generated "
              "text is the small model's own writing.)")


def main():
    ap = argparse.ArgumentParser(description="ATelSearch chat (encoder+decoder)")
    ap.add_argument("--raw", action="store_true", help="decoder only, no retrieval")
    ap.add_argument("--temp", type=float, default=0.85)
    ap.add_argument("--topk", type=int, default=40)
    ap.add_argument("--tokens", type=int, default=110)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dec = load_decoder(device)
    if dec is None:
        print("No trained decoder found. Train it first:")
        print("   python train_decoder.py --limit 400 --epochs 4")
        sys.exit(1)
    print(f"Decoder loaded ({sum(p.numel() for p in dec['model'].parameters()):,} params) on {device}.")

    enc = None
    use_rag = not args.raw
    if use_rag:
        if common.artifacts_exist():
            enc = common.load_bundle(device=device)
            print(f"Encoder loaded for retrieval grounding ({len(enc['meta'])} telegrams).")
        else:
            print("(No encoder found -> running decoder-only. Train the encoder "
                  "for grounded answers.)")
            use_rag = False

    gen_kwargs = {"max_new_tokens": args.tokens, "temperature": args.temp,
                  "top_k": args.topk}

    print("\nAsk a question (e.g. 'a black hole X-ray binary in outburst').")
    print("Commands: :raw  :temp 0.8  :topk 40  :tokens 100  :quit\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not line:
            continue
        if line in (":quit", ":q", ":exit"):
            break
        if line == ":raw":
            use_rag = not use_rag and enc is not None
            print(f"  retrieval grounding = {use_rag}")
            continue
        if line.startswith(":temp"):
            try: gen_kwargs["temperature"] = float(line.split()[1])
            except Exception: print("  usage: :temp 0.8")
            continue
        if line.startswith(":topk"):
            try: gen_kwargs["top_k"] = int(line.split()[1])
            except Exception: print("  usage: :topk 40")
            continue
        if line.startswith(":tokens"):
            try: gen_kwargs["max_new_tokens"] = int(line.split()[1])
            except Exception: print("  usage: :tokens 100")
            continue
        answer(dec, enc, line, use_rag, gen_kwargs)
        print()


if __name__ == "__main__":
    main()
