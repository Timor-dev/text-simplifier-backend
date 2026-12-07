# server.py - Text Simplifier API (FastAPI)
# Run:  pip install -r requirements.txt
#       uvicorn server:app --port 8000
#
# Model loading (automatic):
#   1. folder  ./text-simplifier-model  (unzip text-simplifier-model.zip here)  -> "finetuned"
#   2. env USE_BASE_MODEL=1 -> plain google/flan-t5-small (for testing only)    -> "base"
#   3. otherwise a small rule-based stub (no model needed)                      -> "stub"
#
# Endpoints
#   POST /simplify     {"text", "mode"?: "simplify"|"bullets", "bullets"?: int}
#                      -> {"scoreBefore","simplified","scoreAfter","bullets","mode","model","chunks"}
#   POST /extract-pdf  multipart file=<pdf>  -> {"text","pages","words"}
#   GET  /health

import io
import math
import os
import re
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "text-simplifier-model"))
PREFIX = "Simplify this scientific text: "  # must match the training notebook
MAX_CHARS = 60000
MAX_PDF_BYTES = 15 * 1024 * 1024
CHUNK_WORDS = 170  # model was trained on ~384 tokens, so keep each piece short


# ---------------------------------------------------------------- model
class Engine:
    def __init__(self):
        self.kind = "stub"
        self.tok = self.model = None
        name = None
        if MODEL_DIR.exists():
            name, self.kind = str(MODEL_DIR), "finetuned"
        elif os.environ.get("USE_BASE_MODEL") == "1":
            name, self.kind = "google/flan-t5-small", "base"
        if name:
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                self.tok = AutoTokenizer.from_pretrained(name)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
            except Exception as e:  # fall back, never crash the server
                print("Could not load model, using stub:", e)
                self.kind = "stub"

    def rewrite(self, text: str) -> str:
        if self.model is None:
            return stub_rewrite(text)
        import torch
        enc = self.tok(PREFIX + text, return_tensors="pt", truncation=True, max_length=384)
        with torch.inference_mode():
            ids = self.model.generate(**enc, max_new_tokens=200, num_beams=4)
        return self.tok.decode(ids[0], skip_special_tokens=True).strip()


SWAPS = {
    "utilize": "use", "utilise": "use", "demonstrate": "show", "demonstrates": "shows",
    "demonstrating": "showing", "subsequently": "then", "methodology": "method",
    "approximately": "about", "significant": "large", "facilitate": "help", "investigate": "study",
    "investigation": "study", "furthermore": "also", "moreover": "also", "however": "but",
    "in order to": "to", "a plethora of": "many", "numerous": "many", "obtain": "get",
    "exhibit": "show", "mitigate": "reduce", "mitigates": "reduces", "preserving": "keeping",
    "conventional": "usual", "heterogeneous": "mixed", "substantial": "large", "commence": "start",
    "additionally": "also", "consequently": "so", "therefore": "so", "approximate": "rough",
    "propose": "suggest", "employ": "use", "employs": "uses", "novel": "new", "framework": "system",
}


def stub_rewrite(text: str) -> str:
    out = text
    for k in sorted(SWAPS, key=len, reverse=True):
        out = re.sub(r"\b" + re.escape(k) + r"\b", SWAPS[k], out, flags=re.I)
    out = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)
    return out


engine = Engine()


# ---------------------------------------------------------------- text helpers
def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def sentences(text: str):
    # headings (a short paragraph with no end punctuation) are not sentences
    paras = re.split(r"\n\s*\n", text)
    text = " ".join(p for p in paras if re.search(r"[.!?]", p) or len(p.split()) > 14)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", clean(text))
    return [p.strip() for p in parts if p.strip()]


def syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def score(text: str) -> float:
    """Difficulty on the project's 0.6-28 scale (Flesch-Kincaid grade level).
    Placeholder for Model 1 (the readability regressor)."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if not words:
        return 0.6
    sents = max(len(sentences(text)), 1)
    syl = sum(syllables(w) for w in words)
    fk = 0.39 * len(words) / sents + 11.8 * syl / len(words) - 15.59
    return round(min(28.0, max(0.6, fk)), 1)


def chunk(text: str, limit=CHUNK_WORDS):
    chunks, cur, n = [], [], 0
    for s in sentences(text):
        w = len(s.split())
        if cur and n + w > limit:
            chunks.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def simplify_long(text: str):
    parts = chunk(text)
    return " ".join(engine.rewrite(p) for p in parts), len(parts)


STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being this that these those
it its we our us you your they their he she his her which who whom what when where while than then so such also can could
may might will would should do does did done have has had not no into over under between both each other more most some any
using use used based paper study results result show shows shown however thus""".split())


def shorten(s: str, max_words=24) -> str:
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"^(Furthermore|Moreover|Additionally|However|Subsequently|Finally|In addition|Therefore),?\s+", "", s)
    s = clean(s).rstrip(".;")
    w = s.split()
    if len(w) > max_words:
        # cut at the last clause break before the limit
        cut = " ".join(w[:max_words])
        m = max(cut.rfind(","), cut.rfind(";"))
        s = cut[:m] if m > len(cut) * 0.5 else cut
    s = s.strip(" ,;:")
    return s[:1].upper() + s[1:]


def bullets_for(text: str, n=None):
    sents = sentences(text)
    if not sents:
        return []
    total = sum(len(s.split()) for s in sents)
    if n is None:
        n = max(3, min(8, round(total / 60)))
    n = min(n, len(sents))
    freq = Counter(w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP)
    top = max(freq.values()) if freq else 1
    scored = []
    for i, s in enumerate(sents):
        toks = [w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOP]
        if not toks:
            continue
        sc = sum(freq[w] / top for w in toks) / math.sqrt(len(toks) + 4)
        if i == 0:
            sc *= 1.25
        if re.search(r"\d", s):
            sc *= 1.4
        if re.search(r"\b(we|show|found|result|propose|conclude|achiev|improv|\d+%|percent)", s.lower()):
            sc *= 1.2
        scored.append((sc, i))
    pick = sorted(i for _, i in sorted(scored, reverse=True)[:n])
    out = []
    for i in pick:
        b = shorten(sents[i])
        if b:
            out.append(engine.rewrite(b).rstrip(".") if engine.kind != "stub" else stub_rewrite(b))
    return [b[:1].upper() + b[1:] for b in out]


# ---------------------------------------------------------------- API
class Req(BaseModel):
    text: str
    mode: str = "simplify"  # "simplify" or "bullets"
    bullets: int | None = None


@app.get("/health")
def health():
    return {"ok": True, "model": engine.kind}


@app.post("/simplify")
def run(req: Req):
    raw = req.text
    text = clean(raw)
    if not text:
        raise HTTPException(400, "Empty text")
    if len(text) > MAX_CHARS:
        raise HTTPException(413, "Text too long (max %d characters)" % MAX_CHARS)
    before = score(text)
    base = {"scoreBefore": before, "model": engine.kind, "mode": req.mode}
    if req.mode == "bullets":
        bl = bullets_for(raw, req.bullets)
        joined = ". ".join(bl) + "."
        return {**base, "simplified": joined, "bullets": bl, "scoreAfter": score(joined), "chunks": 1}
    # Model 1 gate: only hard text goes to the simplifier
    if before < 8:
        return {**base, "simplified": text, "bullets": [], "scoreAfter": before, "chunks": 0, "gated": True}
    out, n = simplify_long(raw)
    return {**base, "simplified": out, "bullets": [], "scoreAfter": score(out), "chunks": n}


def fix_pdf_text(t: str) -> str:
    t = re.sub(r"-\n(?=[a-z])", "", t)             # join hyphenated line breaks
    t = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", t)      # lone page numbers
    t = re.sub(r"(?m)^.*(file:///|https?://\S+\s+\d+/\d+\s*$).*$", "", t)  # browser print headers/footers
    # a short line without end punctuation is a heading: keep it as its own paragraph
    t = re.sub(r"(?m)^([^\n.!?:;,]{3,80})\n(?!\n)", r"\1\n\n", t)
    t = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", t)    # single newlines inside paragraphs
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{2,}", "\n\n", t)).strip()


@app.post("/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "PDF too large (max 15 MB)")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This is not a PDF file")
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        pages = [(p.extract_text() or "") for p in reader.pages]
    except Exception:
        raise HTTPException(400, "Could not read this PDF")
    text = fix_pdf_text("\n\n".join(pages))
    if len(text.split()) < 5:
        raise HTTPException(422, "No text found. The PDF may be scanned images.")
    return {"text": text[:MAX_CHARS], "pages": len(pages), "words": len(text.split()),
            "truncated": len(text) > MAX_CHARS}
