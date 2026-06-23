"""
app.py - Web API + UI for ATelSearch (FastAPI).

This wraps the trained models in a small web service so the project is usable in
a browser instead of the terminal -- and it's the exact thing we deploy to AWS
(EC2). It serves a single-page UI and a handful of JSON endpoints:

    GET  /                      -> the web page (static/index.html)
    GET  /api/health            -> what's loaded
    GET  /api/search?q=&subject=&date_from=&date_to=&k=
    GET  /api/similar?number=&k=
    POST /api/classify          {text}
    POST /api/chat              {question, temperature, top_k, tokens, raw}

Run locally:
    pip install -r requirements.txt
    uvicorn app:app --host 0.0.0.0 --port 8000
    # then open http://localhost:8000

Everything is loaded once at startup so requests are fast. Components that
weren't trained yet (decoder, classifier) degrade gracefully with a clear
message instead of crashing.
"""

from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import common

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

app = FastAPI(title="ATelSearch", version="1.0")

# Lazily-populated singletons (loaded at startup).
STATE = {"enc": None, "dec": None, "clf": None, "device": "cpu"}


@app.on_event("startup")
def _load_models():
    import torch
    STATE["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    # Encoder (search / similar / grounding) -------------------------------
    if common.artifacts_exist():
        try:
            STATE["enc"] = common.load_bundle(device=STATE["device"])
            print(f"[app] encoder loaded: {len(STATE['enc']['meta'])} telegrams")
        except Exception as e:
            print(f"[app] encoder load failed: {e}")

    # Decoder (chat) -------------------------------------------------------
    try:
        import chat
        dec = chat.load_decoder(STATE["device"])
        if dec is not None:
            STATE["dec"] = dec
            print("[app] decoder loaded")
    except Exception as e:
        print(f"[app] decoder not loaded: {e}")

    # Classifier head ------------------------------------------------------
    try:
        import classify
        head, tags = classify._load_head()
        if head is not None:
            STATE["clf"] = {"head": head, "tags": tags}
            print(f"[app] classifier loaded: {len(tags)} tags")
    except Exception as e:
        print(f"[app] classifier not loaded: {e}")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------
class ClassifyReq(BaseModel):
    text: str


class ChatReq(BaseModel):
    question: str
    temperature: float = 0.85
    top_k: int = 40
    tokens: int = 110
    raw: bool = False


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "encoder": STATE["enc"] is not None,
        "decoder": STATE["dec"] is not None,
        "classifier": STATE["clf"] is not None,
        "telegrams": len(STATE["enc"]["meta"]) if STATE["enc"] else 0,
        "device": STATE["device"],
    }


@app.get("/api/search")
def search(q: str, subject: Optional[str] = None,
           date_from: Optional[str] = None, date_to: Optional[str] = None,
           k: int = 8):
    enc = STATE["enc"]
    if enc is None:
        return JSONResponse({"error": "encoder not trained"}, status_code=503)
    allowed = common.filter_indices(enc["meta"], subject, date_from, date_to)
    if not allowed:
        return {"query": q, "results": []}
    qv = common.encode_query(enc, q)
    hits = common.rank(qv, enc["emb"], allowed=allowed, top_k=k)
    return {"query": q, "results": [_hit(enc["meta"][i], s) for i, s in hits]}


@app.get("/api/similar")
def similar(number: str, k: int = 8):
    enc = STATE["enc"]
    if enc is None:
        return JSONResponse({"error": "encoder not trained"}, status_code=503)
    import re
    num = int(re.sub(r"\D", "", str(number)) or -1)
    idx = next((i for i, m in enumerate(enc["meta"]) if m["num_int"] == num), None)
    if idx is None:
        return JSONResponse({"error": f"ATEL #{number} not found"}, status_code=404)
    qv = enc["emb"][idx]
    hits = common.rank(qv, enc["emb"], top_k=k, exclude={idx})
    return {"seed": _hit(enc["meta"][idx], 1.0),
            "results": [_hit(enc["meta"][i], s) for i, s in hits]}


@app.post("/api/classify")
def classify_text(req: ClassifyReq):
    enc, clf = STATE["enc"], STATE["clf"]
    if enc is None or clf is None:
        return JSONResponse({"error": "classifier not trained"}, status_code=503)
    import torch
    import classify as C
    emb = C._embed_all(enc, [req.text])
    with torch.no_grad():
        probs = torch.sigmoid(clf["head"](torch.tensor(emb)))[0].numpy()
    ranked = sorted(zip(clf["tags"], [float(p) for p in probs]),
                    key=lambda x: -x[1])
    chosen = [t for t, p in ranked if p >= 0.5] or [ranked[0][0]]
    return {"predicted": chosen,
            "scores": [{"tag": t, "score": p} for t, p in ranked[:10]]}


@app.post("/api/chat")
def chat_answer(req: ChatReq):
    dec = STATE["dec"]
    if dec is None:
        return JSONResponse({"error": "decoder not trained"}, status_code=503)
    import chat as C
    enc = STATE["enc"]
    sources = []
    seed_subjects = "general"
    if not req.raw and enc is not None:
        qv = common.encode_query(enc, req.question)
        for i, s in common.rank(qv, enc["emb"], top_k=3):
            sources.append(_hit(enc["meta"][i], s))
        if sources:
            seed_subjects = ", ".join(sources[0]["subjects"]) or "general"
    prompt = f"Subjects: {seed_subjects}\nTitle: {req.question}\nBody:"
    text = C.generate(dec, prompt, max_new_tokens=req.tokens,
                      temperature=req.temperature, top_k=req.top_k)
    body = text.split("Body:", 1)[-1].strip() if "Body:" in text else text
    return {"question": req.question, "sources": sources, "generated": body}


def _hit(m, score):
    return {
        "number": m["number"], "num_int": m["num_int"], "title": m["title"],
        "date": m.get("date_iso") or m.get("date") or "",
        "subjects": m.get("subjects", []), "url": m["url"],
        "snippet": (m.get("body") or "")[:300], "score": round(float(score), 3),
    }


# ---------------------------------------------------------------------------
# Static UI
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


if os.path.isdir(STATIC):
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
