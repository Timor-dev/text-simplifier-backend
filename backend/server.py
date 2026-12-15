# server.py - Text Simplifier API (FastAPI)
# Run:  pip install -r requirements.txt
#       uvicorn server:app --port 8000
#
# Model loading (automatic):
#   1. Hugging Face repo Timor21/text-simplifier-model (or MODEL_NAME env var) -> "finetuned"
#   2. env USE_BASE_MODEL=1 -> plain google/flan-t5-small (for testing only)    -> "base"
#   3. otherwise a small rule-based stub (no model needed)                      -> "stub"
#
# Endpoints
#   POST /simplify     {"text", "mode"?: "simplify"|"bullets", "bullets"?: int}
#                      -> {"scoreBefore","simplified","scoreAfter","bullets","mode","model","chunks"}
#   POST /extract-pdf  multipart file=<pdf>  -> {"text","pages","words"}
#   GET  /health

import io
import unicodedata
from threading import Lock
import math
import os
import re
from collections import Counter

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "150")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
inference_lock = Lock()


PHRASES = {
    "في الوقت الراهن": "الآن", "في الوقت الحالي": "الآن",
    "في حالة عدم": "عند عدم", "على الرغم من أن": "رغم أن",
    "فيما يتعلق": "بخصوص",
    "من أجل أن": "لكي", "بغية الحصول على": "للحصول على",
    "نتيجة لذلك": "لذلك", "بالإضافة إلى ذلك": "أيضا",
    "على سبيل المثال": "مثلا", "على نحو ملحوظ": "بوضوح",
    "نظرا لأن": "لأن",
    "يرجع ذلك إلى": "السبب هو", "يعود السبب إلى": "السبب هو",
    "مما يؤدي إلى": "وهذا يؤدي إلى", "يتعين على": "يجب على",
    "يتم استخدام الطاقة": "تُستخدم الطاقة", "يتم قياس درجة": "تُقاس درجة",
    "أظهرت النتائج أن": "بيّنت النتائج أن",
    "تقوم النباتات بتحويل": "تحوّل النباتات",
    "في غضون": "خلال",
    "تساهم": "تساعد", "يساهم": "يساعد", "تتسم": "تتميز",
    "العديد من": "كثير من", "كمية كبيرة من": "كثير من",
    "بصورة مستمرة": "باستمرار", "بصورة تدريجية": "تدريجيا",
    "بشكل متزامن": "في الوقت نفسه", "وبالتالي": "ولذلك",
    "يتطلب": "يحتاج إلى", "تتطلب": "تحتاج إلى",
}
PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(PHRASES,key=len,reverse=True))) + r")(?!\w)")


def is_arabic(text):
    return any(ch.isalpha() and 'ARABIC' in unicodedata.name(ch,'') for ch in text)


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!؟?؛])\s+|\n+", text) if s.strip()]


def words_per_sentence(text):
    return round(len(text.split()) / max(1, len(split_sentences(text))), 1)


def process_arabic(text, mode, count):
    sentences = split_sentences(text)
    if mode == "bullets":
        freq = Counter(w for w in re.findall(r"\w{4,}",text))
        def weight(i):
            tokens = set(re.findall(r"\w{4,}",sentences[i]))
            return sum(freq[w] for w in tokens) / max(1,len(tokens)) ** 0.5
        chosen = sorted(range(len(sentences)),key=weight,reverse=True)[:count or 5]
        sentences = [sentences[i] for i in sorted(chosen)]
    result = []
    for s in sentences:
        s = PATTERN.sub(lambda m: PHRASES[m[0]], s)
        s = re.sub(r"،\s+(?=وهذا يؤدي إلى|ولذلك|لذلك|لكن |كما أن )", ". ", s)
        result.append(s)
    output = " ".join(result)
    return dict(language="ar", model="arabic_rules", mode=mode, metric="words_per_sentence",
                scoreBefore=words_per_sentence(text), scoreAfter=words_per_sentence(output),
                simplified=output, bullets=result if mode=="bullets" else [], chunks=len(result))


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DEFAULT_MODEL = "Timor21/text-simplifier-model"
MODEL_NAME = os.environ.get("MODEL_NAME", DEFAULT_MODEL).strip()
MODEL_SUBFOLDER = os.environ.get(
    "MODEL_SUBFOLDER",
    "text-simplifier-model/text-simplifier-model" if MODEL_NAME == DEFAULT_MODEL else "",
).strip("/")
PREFIX = "Simplify this scientific text: "  # must match the training notebook
MAX_CHARS = 60000
MAX_PDF_BYTES = 15 * 1024 * 1024
CHUNK_WORDS = 170  # model was trained on ~384 tokens, so keep each piece short


# ---------------------------------------------------------------- model
class Engine:
    def __init__(self):
        self.kind = "stub"
        self.load_error = None
        self.tok = self.model = None
        use_base = os.environ.get("USE_BASE_MODEL") == "1"
        name = "google/flan-t5-small" if use_base else MODEL_NAME
        if not name:
            return
        opts = {"subfolder": MODEL_SUBFOLDER} if MODEL_SUBFOLDER and not use_base else {}
        try:
            from transformers import AutoModelForSeq2SeqLM, T5TokenizerFast
            tok = T5TokenizerFast.from_pretrained(name, **opts)
            if not tok.is_fast:
                raise RuntimeError("Fast tokenizer required")
            model = AutoModelForSeq2SeqLM.from_pretrained(name, **opts).eval()
            self.model, self.tok = model, tok
            self.kind = "base" if name == "google/flan-t5-small" else "finetuned"
        except Exception as exc:
            self.load_error = type(exc).__name__
            print("Could not load model, using stub:", exc, flush=True)

    def rewrite(self, text: str) -> str:
        if self.model is None:
            return stub_rewrite(text)
        import torch
        enc = self.tok(PREFIX + text, return_tensors="pt", truncation=True, max_length=384)
        with inference_lock, torch.inference_mode():
            ids = self.model.generate(**enc, max_new_tokens=200, num_beams=4, num_return_sequences=4, use_cache=True)
        return select_rewrite(text, self.tok.batch_decode(ids, skip_special_tokens=True))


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
    original = text
    # headings (a short paragraph with no end punctuation) are not sentences
    paras = re.split(r"\n\s*\n", text)
    text = " ".join(p for p in paras if re.search(r"[.!?]", p) or len(p.split()) > 14)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", clean(text))
    return [p.strip() for p in parts if p.strip()] or ([clean(original)] if clean(original) else [])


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
        while w > limit:
            words = s.split()
            chunks.append(" ".join(words[:limit]))
            s = " ".join(words[limit:])
            w -= limit
        if not s:
            continue
        cur.append(s)
        n += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def simplify_long(text: str):
    def fit(part):
        if engine.tok is None or len(engine.tok(PREFIX + part)["input_ids"]) <= 384:
            yield part
            return
        words = part.split()
        if len(words) == 1:
            raise HTTPException(422, "A single term exceeds the model input limit.")
        mid = len(words) // 2
        yield from fit(" ".join(words[:mid]))
        yield from fit(" ".join(words[mid:]))

    parts = [piece for part in chunk(text) for piece in fit(part)]
    return " ".join(engine.rewrite(p) for p in parts), len(parts)


STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being this that these those
it its we our us you your they their he she his her which who whom what when where while than then so such also can could
may might will would should do does did done have has had not no into over under between both each other more most some any
using use used based paper study results result show shows shown however thus""".split())


def safeguards(text):
    """Reject changes to explicit quantities, polarity and uncertainty markers."""
    text = text.lower().replace("n't", " not").replace(" percent", "%")
    groups = (
        r"\b(?:no|not|never|neither|without|cannot)\b",
        r"\b(?:roughly|about|approximately|around|nearly)\b",
        r"\b(?:may|might|could|possibly|potentially)\b",
        r"\b(?:usually|generally|typically|often)\b",
        r"\b(?:some|part of|a portion of|a fraction of)\b",
        r"\b(?:all|always|every|only)\b",
        r"\b(?:at least|at most|less than|more than|higher than|lower than)\b",
    )
    return (re.findall(r"[+-]?\d+(?:[.,]\d+)*%?", text),
            [len(re.findall(pattern, text)) for pattern in groups[:-1]],
            re.findall(groups[-1], text))


def select_rewrite(source, candidates):
    protected = safeguards(source)
    original = re.findall(r"[a-z0-9]+", source.lower())
    terms = {w for w in original if len(w) > 3 and w not in STOP}
    best, best_cost = source, float("inf")
    for rank, candidate in enumerate(candidates):
        candidate = candidate.strip()
        if not candidate or safeguards(candidate) != protected:
            continue
        words = re.findall(r"[a-z0-9]+", candidate.lower())
        if not 0.55 * len(original) <= len(words) <= 1.25 * len(original):
            continue
        retained = len(terms.intersection(words)) / len(terms) if terms else 1
        if retained < 0.52 or score(candidate) > score(source):
            continue
        cost = score(candidate) + 2 * (1 - retained) + rank * 0.12
        if cost < best_cost:
            best, best_cost = candidate, cost
    return protect_terms(source, best)


def safe_fallback(source):
    # Only simple equivalents when every generated candidate fails the checks.
    replacements = {
        "utilize": "use", "utilizes": "uses", "utilized": "used",
        "subsequently": "then", "approximately": "about",
        "in order to": "to", "a large number of": "many",
        "prior to": "before", "due to the fact that": "because",
        "furthermore": "also", "methodology": "method",
    }
    def swap(m):
        word = replacements[m[0].lower()]
        return word.capitalize() if m[0][0].isupper() else word
    out = re.sub(r"\b(?:" + "|".join(replacements) + r")\b", swap, source, flags=re.I)
    return out if score(out) <= score(source) else source


def protect_terms(source, best):
    # A lower reading grade alone does not justify dropping a technical relation.
    for pattern in (
        r"\b[a-z]+(?:-[a-z]+)+\b",
        r"\b(?:linearly|quadratically|exponentially|logarithmically|inversely|directly|proportional|relative to|compared with|compared to|respectively|necessarily)\b",
        r"\b[A-Z]{2,}[A-Z0-9]*\b",
        r"[≤≥±<>≈=]",
        r"\b(?:velocity|acceleration|radiation|wavelength|gravitational|dissipates|variance|median|momentum|entropy|density|frequency|resistance|voltage|current|pressure|mass|volume|energy|force|power|temperature|intensity|concentration|correlation|causation)\b",
    ):
        if Counter(re.findall(pattern, source)) != Counter(re.findall(pattern, best)):
            return safe_fallback(source)
    return best if best != source else safe_fallback(source)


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
        b = sents[i].strip()
        if b:
            out.append(simplify_long(b)[0].rstrip("."))
    return [b[:1].upper() + b[1:] for b in out]


# ---------------------------------------------------------------- API
class Req(BaseModel):
    text: str
    mode: str = "simplify"  # "simplify" or "bullets"
    bullets: int | None = None


@app.get("/health")
def health():
    return {"ok": True, "model": engine.kind, "version": "bilingual-2", "load_error": engine.load_error}


@app.post("/simplify")
def run(req: Req):
    raw = req.text
    text = clean(raw)
    if not text:
        raise HTTPException(400, "Empty text")
    if len(text) > MAX_CHARS:
        raise HTTPException(413, "Text too long (max %d characters)" % MAX_CHARS)
    if req.mode not in ("simplify", "bullets") or (req.bullets is not None and not 1 <= req.bullets <= 20):
        raise HTTPException(422, "Invalid mode or bullet count.")
    if is_arabic(text):
        return process_arabic(raw, req.mode, req.bullets)
    before = score(text)
    base = {"scoreBefore": before, "model": engine.kind, "mode": req.mode}
    if req.mode == "bullets":
        bl = bullets_for(raw, req.bullets)
        if not bl:
            bl = [text.rstrip(".")]
        joined = ". ".join(bl) + "."
        return {**base, "simplified": joined, "bullets": bl, "scoreAfter": score(joined), "chunks": 1}
    # Model 1 gate: only hard text goes to the simplifier
    if before < 8:
        return {**base, "simplified": text, "bullets": [], "scoreAfter": before, "chunks": 0, "gated": True}
    out, n = simplify_long(text)
    return {**base, "simplified": out, "bullets": [], "scoreAfter": score(out), "chunks": n}


def fix_pdf_text(t: str) -> str:
    t = re.sub(r"-\n(?=[a-z])", "", t)             # join hyphenated line breaks
    t = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", t)      # lone page numbers
    t = re.sub(r"(?m)^.*(file:///|https?://\S+\s+\d+/\d+\s*$).*$", "", t)  # browser print headers/footers
    if is_arabic(t):
        t = unicodedata.normalize("NFKC", t)
        return re.sub(r"(?m)^([.؟!])([^\n]+?)[ \t]*$", r"\2\1", t).strip()
    # a short line without end punctuation is a heading: keep it as its own paragraph
    t = re.sub(r"(?m)^([^\n.!?:;,]{3,80})\n(?!\n)", r"\1\n\n", t)
    t = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", t)    # single newlines inside paragraphs
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{2,}", "\n\n", t)).strip()


@app.post("/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)):
    data = await file.read(MAX_PDF_BYTES + 1)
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
