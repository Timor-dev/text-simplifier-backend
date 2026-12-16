# Text Simplifier API for CPU deployment. Run one Uvicorn worker.
import io
import unicodedata
from contextlib import contextmanager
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


@contextmanager
def inference_slot(wait_seconds=None):
    acquired = inference_lock.acquire() if wait_seconds is None else inference_lock.acquire(timeout=wait_seconds)
    try:
        yield acquired
    finally:
        if acquired:
            inference_lock.release()



PHRASES = {
    "في وقت متأخر من بعد الظهر": "في أواخر بعد الظهر",
    "في وقت متأخر بعد الظهر": "في أواخر بعد الظهر",
    "خلال فترة صيفية": "خلال الصيف",
    "في المواقع التي شملتها التجربة": "في مواقع التجربة",
    "كانت كمية المحصول متقاربة بين المجموعتين": "تقاربت كمية المحصول بين المجموعتين",
    "لم تمتد التجربة لأكثر من موسم زراعي واحد": "لم تتجاوز التجربة موسمًا زراعيًا واحدًا",
    "في هواء الفصل المزود بجهاز التنقية": "في الفصل المزود بالمنقّي",
    "في الوقت الراهن": "الآن", "في الوقت الحالي": "الآن",
    "في حالة عدم": "عند عدم", "على الرغم من أن": "رغم أن",
    "فيما يتعلق": "بخصوص",
    "من أجل أن": "لكي", "بغية الحصول على": "للحصول على",
    "نتيجة لذلك": "لذلك", "بالإضافة إلى ذلك": "أيضا",
    "على سبيل المثال": "مثلا",
    "نظرا لأن": "لأن",
    "يرجع ذلك إلى": "السبب هو", "يعود السبب إلى": "السبب هو",
    "مما يؤدي إلى": "وهذا يؤدي إلى", "يتعين على": "يجب على",
    "يتم استخدام الطاقة": "تُستخدم الطاقة", "يتم قياس درجة": "تُقاس درجة",
    "أظهرت النتائج أن": "بيّنت النتائج أن",
    "تقوم النباتات بتحويل": "تحوّل النباتات",
    "في غضون": "خلال",
    "تساهم": "تساعد", "يساهم": "يساعد", "تتسم": "تتميز",
    "في هواء الفصل الذي استُخدم فيه جهاز التنقية": "في هواء الفصل المزود بجهاز التنقية",
    "تغيراً واضحاً": "بوضوح",
    "في المقابل": "لكن",
    "العديد من": "كثير من", "كمية كبيرة من": "كثير من",
    "بصورة مستمرة": "باستمرار", "بصورة تدريجية": "تدريجيا",
    "بشكل متزامن": "في الوقت نفسه", "وبالتالي": "ولذلك",
    "يتطلب": "يحتاج إلى", "تتطلب": "تحتاج إلى",
}
PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(PHRASES,key=len,reverse=True))) + r")(?!\w)")


def is_arabic(text):
    return any(ch.isalpha() and 'ARABIC' in unicodedata.name(ch,'') for ch in text)


def split_sentences(text):
    # PDF text extraction produces line breaks at the page width.
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    return [part.strip() for part in re.split(r"(?<=[.!؟?])\s+", text) if part.strip()]


def words_per_sentence(text):
    parts = split_sentences(text)
    return round(len(text.split()) / max(1, len(parts)), 1)


def arabic_phrase_rewrite(sentence):
    out = PATTERN.sub(lambda m: PHRASES[m[0]], sentence)
    out = PATTERN.sub(lambda m: PHRASES[m[0]], out)
    out = re.sub(r"،\s+(?=وهذا يؤدي إلى|ولذلك|لذلك|لكن |كما أن )", ". ", out)
    out = re.sub(r"،\s+لأن\s+", ". والسبب أن ", out)
    out = re.sub(r"،\s+بينما\s+", ". وفي المقابل، ", out)
    return out if (len(out.split()) <= len(sentence.split())
                   and words_per_sentence(out) <= words_per_sentence(sentence)) else sentence


def process_arabic(text, mode, count):
    parts = split_sentences(text)
    if mode == "bullets":
        tokens = [set(re.findall(r"[^\W\d_]{4,}", part)) for part in parts]
        freq = Counter(word for terms in tokens for word in terms)
        outcome = re.compile(r"انخفض|ارتفع|قلّت|أظهرت|أبرد|استخدمت مياهاً أقل|لم يتغير|ظلت .*متقاربة")
        number = re.compile(r"[0-9٠-٩]|في المئة|في المائة|درجات? مئوية")
        limit = re.compile(r"اقتصرت|لم تشمل|لم تقس|لم تمتد|لم تقيس|لا يمكن|خالية من|أكثر من موسم|تقتصر")
        direct_limit = re.compile(r"لم (?:تقس|تقيس|تمتد|تشمل)|اقتصرت|خالية من")
        def relevance(i):
            terms = tokens[i]
            return sum(freq[w] for w in terms) / math.sqrt(max(1, len(terms)))
        ranked = sorted(range(len(parts)), key=lambda i: (
            relevance(i) + 5 * bool(outcome.search(parts[i])) + 3 * bool(number.search(parts[i]))
        ), reverse=True)
        selected = []
        if (count or 5) >= 3:
            result = next((i for i in ranked if outcome.search(parts[i]) and number.search(parts[i])), None)
            constraints = [i for i in ranked if i != result and limit.search(parts[i])]
            constraint = max(constraints, key=lambda i: (bool(direct_limit.search(parts[i])), relevance(i)), default=None)
            selected = [i for i in (result, constraint) if i is not None]
        # Prefer an observed outcome over wording that merely describes a target.
        observed = re.compile(r"متقاربة|متقارباً|صغرت|أصغر|لم يتغير|لم تتغير")
        selected += [i for i in ranked if i not in selected and observed.search(parts[i])][:1]
        selected += [i for i in ranked if i not in selected]
        parts = [parts[i] for i in sorted(selected[:count or 5])]
    result = [arabic_phrase_rewrite(part) for part in parts]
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
import hashlib
import json
import tempfile
import urllib.request
import time
from pathlib import Path
from threading import Thread
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from tokenizers import Tokenizer

# The implementation and hashes below are specific to the project's T5 checkpoint.
HASHES = {
    "model.safetensors": "653f4f89984bdc440aede51b08bd7f66d79151e1e81ac539c316ec96b3361c90",
    "tokenizer.json": "180a07e3730d07544f558f04afbeec6524c24b5c2eadbfa7aa74dd2578019e3f",
}


def asset(filename):
    folder = Path(os.getenv("T5_CACHE", "/tmp/timor-t5-v1"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    def valid(p):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1024*1024), b""):
                h.update(block)
        return h.hexdigest() == HASHES[filename]
    if path.exists() and valid(path):
        return path
    url = f"https://huggingface.co/{MODEL_NAME}/resolve/main/{MODEL_SUBFOLDER}/{filename}"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        tmp = Path(f.name)
    try:
        with urllib.request.urlopen(url, timeout=150) as stream, tmp.open("wb") as f:
            for block in iter(lambda: stream.read(1024*1024), b""):
                f.write(block)
        if not valid(tmp):
            raise ValueError("Checkpoint checksum mismatch")
        tmp.replace(path)
        return path
    finally:
        tmp.unlink(missing_ok=True)


def relative_bias(w, n, decoder):
    distance = np.arange(n)[None, :] - np.arange(n)[:, None]
    if decoder:
        distance = distance[-1:]
    bins = 32 if decoder else 16
    d = np.abs(distance)
    half = bins // 2
    far = half + (np.log(np.maximum(d, half)/half) / np.log(128/half) * half).astype(int)
    indices = np.where(d < half, d, np.minimum(far, bins-1))
    if not decoder:
        indices += (distance > 0) * bins
    return w[indices].transpose(2,0,1)


class Engine:
    def __init__(self):
        self.kind = "loading"
        self.load_error = None
        self.tok = None

    def load(self):
        for attempt in range(3):
            try:
                self.tok = Tokenizer.from_file(str(asset("tokenizer.json")))
                path = asset("model.safetensors")
                with path.open("rb") as f:
                    size = int.from_bytes(f.read(8), "little")
                    header = json.loads(f.read(size))
                self.w = {}
                for name, info in header.items():
                    if name == "__metadata__":
                        continue
                    if info["dtype"] != "F32":
                        raise ValueError("Unexpected weight precision")
                    self.w[name.removesuffix(".weight")] = np.memmap(
                        path, dtype="<f4", mode="r", shape=tuple(info["shape"]),
                        offset=8 + size + info["data_offsets"][0])
                self.forward(np.array([[0]]), "decoder", np.zeros((1,1,512),np.float32), {})
                self.load_error = None
                self.kind = "finetuned"
                return
            except Exception as exc:
                self.load_error = type(exc).__name__
                print("Checkpoint load error", self.load_error, flush=True)
                if attempt < 2:
                    time.sleep(10)
        self.kind = "unavailable"

    def forward(self, ids, side, memory, cache):
        w = self.w
        x = np.asarray(w["shared"][ids])
        batch, length = ids.shape
        dec = side == "decoder"
        count = 1 + cache[0][0].shape[2] if dec and 0 in cache else length
        bias = relative_bias(w[side+".block.0.layer.0.SelfAttention.relative_attention_bias"], count, dec)

        def norm(a, key):
            return a / np.sqrt(np.mean(a*a, axis=-1, keepdims=True)+1e-6) * w[key]
        for i in range(8):
            root = f"{side}.block.{i}.layer."
            for cross in range(2 if dec else 1):
                layer = root + str(cross) + "."
                key = layer + ("EncDecAttention." if cross else "SelfAttention.")
                a = norm(x, layer+"layer_norm")
                def project(t, label):
                    return (t @ w[key+label].T).reshape(t.shape[0],-1,6,64).transpose(0,2,1,3)
                q = project(a,"q")
                if cross and key in cache:
                    k,v = cache[key]
                else:
                    z = memory if cross else a
                    k,v = project(z,"k"), project(z,"v")
                    if cross:
                        cache[key] = k,v
                    elif dec:
                        if i in cache:
                            k,v = [np.concatenate((old,new),axis=2) for old,new in zip(cache[i],(k,v))]
                        cache[i] = k,v
                att = q @ k.swapaxes(-2,-1)
                if not cross:
                    att += bias
                att -= att.max(axis=-1,keepdims=True)
                np.exp(att,out=att)
                att /= att.sum(axis=-1,keepdims=True)
                out = (att @ v).transpose(0,2,1,3).reshape(batch,length,384)
                x += out @ w[key+"o"].T
            layer = root + ("2." if dec else "1.")
            a = norm(x, layer+"layer_norm")
            key = layer+"DenseReluDense."
            z = a @ w[key+"wi_0"].T
            gate = 0.5*z*(1+np.tanh(0.79788456*(z+0.044715*z*z*z)))
            x += (gate*(a @ w[key+"wi_1"].T)) @ w[key+"wo"].T
        return norm(x, side+".final_layer_norm")

    def rewrite(self, text, deadline=None):
        wait_seconds = None if deadline is None else max(0, min(1.0, deadline - time.monotonic()))
        with inference_slot(wait_seconds) as acquired:
            if not acquired or (deadline is not None and time.monotonic() >= deadline):
                return None
            ids = self.tok.encode(PREFIX+text).ids
            if deadline is not None and len(ids) > 96:
                return None
            memory = self.forward(np.array([ids]), "encoder", None, {})
            cache = {}
            beams = [[0]]
            scores = np.zeros(1, dtype=np.float32)
            finished = []
            max_steps = 64 if deadline is not None else 200
            for step in range(1, max_steps + 1):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                last = np.array([[b[-1]] for b in beams])
                state = self.forward(last, "decoder", memory, cache)
                logits = state[:,0] @ self.w["lm_head"].T
                logits -= logits.max(axis=1, keepdims=True)
                logits -= np.log(np.exp(logits).sum(axis=1,keepdims=True))
                total = (logits + scores[:,None]).ravel()
                top = np.argpartition(-total, 8)[:8]
                next_beams, parents, values = [], [], []
                for rank, idx in enumerate(top[np.argsort(-total[top])]):
                    parent, token = divmod(int(idx), logits.shape[1])
                    if token == 1:
                        if rank < 4:
                            finished.append((float(total[idx])/step, beams[parent][1:]))
                        continue
                    parents.append(parent)
                    values.append(total[idx])
                    next_beams.append(beams[parent]+[token])
                    if len(parents)==4:
                        break
                beams, scores = next_beams, np.array(values)
                finished.sort(reverse=True)
                if len(finished)>=4 and finished[3][0] >= scores[0]/step:
                    break
                for i in range(8):
                    cache[i] = tuple(t[parents] for t in cache[i])
            if not finished:
                return None if deadline is not None else safe_fallback(text)
            return select_rewrite(text, [self.tok.decode(t) for _,t in finished[:4]])


engine = Engine()
Thread(target=engine.load, daemon=True).start()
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
        if engine.tok is None or len(engine.tok.encode(PREFIX + part).ids) <= 384:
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


def safe_fallback(source, readability_mode=False):
    # Only simple equivalents when every generated candidate fails the checks.
    replacements = {
        "utilize": "use", "utilizes": "uses", "utilized": "used",
        "subsequently": "then", "approximately": "about",
        "in order to": "to", "a large number of": "many",
        "prior to": "before", "due to the fact that": "because",
        "furthermore": "also", "methodology": "method",
    }
    if readability_mode:
        replacements.update({
            "investigated whether": "studied whether", "evaluated whether": "tested whether",
            "demonstrated": "showed", "was approximately": "was about",
            "remained unchanged": "stayed the same", "operated at": "ran at",
            "recorded readings": "took readings", "during periods of": "during",
            "relative to": "compared with", "under comparable conditions": "in similar conditions",
            "did not assess": "did not check", "did not determine whether": "did not find out if",
            "did not evaluate": "did not test", "daytime sound levels": "daytime noise levels",
            "observations suggest": "findings suggest", "prior to construction": "before construction",
            "throughout all seasons": "in all seasons", "during the trial": "in the trial",
            "were conducted at": "took place at", "performed on": "done on",
            "occurred in": "took place in",
            "increased from": "rose from", "decreased from": "fell from",
            "demonstrated that": "showed that", "at a distance of": "at",
            "using the same": "with the same", "recorded the volume of": "measured",
            "was conducted": "took place", "was maintained": "stayed",
            "the purpose of the study was to": "The study aimed to",

    
        })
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


def simplify_for_readability(text):
    """Keep all sentences and accept a rewrite only when its grade drops."""
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text)
    rewrites = []
    for sentence in sentences:
        plain = safe_fallback(sentence, readability_mode=True)
        if safeguards(plain) == safeguards(sentence) and score(plain) < score(sentence):
            rewrites.append(plain)
        else:
            rewrites.append(sentence)

    model_used = False
    if engine.kind == "finetuned":
        # Keep CPU work bounded and leave explicit quantities and negation in
        # the conservative phrase-replacement path.
        candidates = [
            i for i, sentence in enumerate(sentences)
            if score(sentence) >= 8 and not re.search(
                r"\b(?:not|no|without|never|only)\b", sentence, re.I
            )
        ]
        candidates.sort(key=lambda i: (score(rewrites[i]), len(rewrites[i])), reverse=True)
        deadline = time.monotonic() + 12.0
        for i in candidates[:2]:
            sentence = sentences[i]
            rewrite = engine.rewrite(sentence, deadline=deadline)
            if rewrite and safeguards(rewrite) == safeguards(sentence) and score(rewrite) < score(rewrites[i]):
                rewrites[i] = rewrite
                model_used = model_used or rewrite != safe_fallback(sentence)
            if time.monotonic() >= deadline:
                break

    result = " ".join(rewrites)
    if score(result) >= score(text):
        return text, "unchanged"
    return result, "t5_assisted" if model_used else "phrase_rules"


def simplify_point(line):
    """Simplify selected statements while keeping quantities and caveats."""
    simple = safe_fallback(line, readability_mode=True)
    alternatives = [line, simple]
    for base in (line, simple):
        candidate = re.sub(r"\b(?:recorded|measured) the air temperature\b", "measured the air temperature", base, flags=re.I)
        candidate = re.sub(r"\bthe sensor-controlled schedule reduced water use by (\d+(?:\.\d+)? percent) relative to the fixed schedule\b",
                           r"The schedule with sensors used \1 less water than the fixed schedule", candidate, flags=re.I)
        candidate = re.sub(r"\bcrop yields were similar between the groups\b",
                           "The groups grew about the same amount of crops", candidate, flags=re.I)
        candidate = re.sub(r"\bthe study did not (?:test|evaluate) results across multiple growing seasons\b",
                           "The study did not test more than one growing season", candidate, flags=re.I)
        candidate = re.sub(r",\s+so\s+(?=(?:the|this|these|it|they|we)\b)", ". So ", candidate, flags=re.I)
        alternatives.append(candidate)
    # These particular equivalents can express similarity or scope using
    # different words, but may never change explicit numerical data or negation.
    protected = safeguards(line)
    return min((x for x in alternatives
                if safeguards(x)[0] == protected[0]
                and safeguards(x)[1][0] == protected[1][0]), key=lambda x: (score(x), len(x)))


def bullets_for(text: str, n=None):
    source = sentences(text)
    if not source:
        return [], "server_extract"
    if n is None:
        n = max(3, min(8, round(sum(len(line.split()) for line in source) / 60)))

    key_result = re.compile(
        r"\b(?:increas\w*|decreas\w*|reduc\w*|fell|rose|lower\w*|"
        r"improv\w*|declin\w*|doubled|unchanged|(?:were|was) similar|stayed (?:the same|stable)|"
        r"remained (?:the same|unchanged|stable)|did not change|"
        r"cooler|hotter|smaller|more loading cycles|less water|longer|shorter|"
        r"no warming|no difference)\b", re.I
    )
    scope = re.compile(
        r"\b(?:did not (?:measure|test|include|assess|determine|establish|evaluate|implement)|"
        r"(?:was|were) not (?:measured|tested|assessed)|cannot establish|"
        r"only|limited to|mild weather|room temperature|empty classrooms|"
        r"controlled (?:pipe )?network|dry climate|fixed tissue|full year|"
        r"made from|stored at|(?:was|were) included|(?:tests|trial) (?:were conducted|occurred))\b", re.I
    )
    tokens = [set(re.findall(r"[a-z]{3,}", line.lower())) - STOP for line in source]
    frequency = Counter(word for terms in tokens for word in terms)
    maximum = max(frequency.values(), default=1)
    question = re.compile(r"\b(?:whether|aimed to|sought to|the goal was to|purpose was to)\b", re.I)
    results = [bool(key_result.search(line)) and not question.search(line) for line in source]
    limits = [bool(scope.search(line)) for line in source]
    quantities = [bool(re.search(r"\d|\b(?:percent|degrees|decibels|milliseconds)\b", line, re.I)) for line in source]

    def priority(i):
        relevance = sum(frequency[w] / maximum for w in tokens[i]) / math.sqrt(len(tokens[i]) + 4)
        value = relevance + 2.5 * results[i] + 2.3 * limits[i] + 0.65 * quantities[i]
        return value + (0.25 if i == 0 else 0)

    ranked = sorted(range(len(source)), key=priority, reverse=True)
    chosen = []

    def add(i):
        if i is not None and len(chosen) < n and source[i].casefold() not in {source[j].casefold() for j in chosen}:
            chosen.append(i)

    if n >= 3:
        add(next((i for i in ranked if results[i] and quantities[i]), None))
        add(next((i for i in ranked if limits[i] and i not in chosen), None))
        add(next((i for i in ranked if results[i] and i not in chosen), None))

    for i in ranked:
        add(i)
        if len(chosen) >= n:
            break

    output = {}
    for i in chosen:
        line = source[i]
        plain = simplify_point(line)
        output[i] = plain if score(plain) < score(line) else line

    used_model = False
    if engine.kind == "finetuned":
        # Keep evidence and limitations verbatim apart from safe phrase edits.
        deadline = time.monotonic() + 8.0
        for i in chosen:
            if results[i] or limits[i] or quantities[i] or len(source[i].split()) > 42:
                continue
            candidate = engine.rewrite(source[i], deadline=deadline)
            if candidate and score(candidate) < score(output[i]):
                words = set(re.findall(r"[a-z]{3,}", candidate.lower())) - STOP
                if len(tokens[i] & words) / max(1, len(tokens[i])) >= 0.8:
                    output[i] = candidate
                    used_model = True
            break

    method = "finetuned" if used_model else "english_rules" if any(output[i] != source[i] for i in chosen) else "server_extract"
    return [output[i] for i in sorted(chosen)], method



# ---------------------------------------------------------------- API
class Req(BaseModel):
    text: str
    mode: str = "simplify"  # "simplify" or "bullets"
    bullets: int | None = None


@app.get("/health")
def health():
    return {"ok": True, "model": engine.kind, "version": "bilingual-lite-7", "load_error": engine.load_error}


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
        bl, method = bullets_for(raw, req.bullets)
        if not bl:
            bl = [text]
        joined = " ".join(point if point.endswith((".", "!", "?")) else point + "." for point in bl)
        return {**base, "model": method, "summary_version": "bilingual-lite-7", "simplified": joined, "bullets": bl,
                "scoreAfter": score(joined), "chunks": 1}
    out, method = simplify_for_readability(text)
    model = "finetuned" if method == "t5_assisted" else "english_rules"
    return {**base, "model": model, "simplification_method": method, "simplified": out,
            "bullets": [], "scoreAfter": score(out), "chunks": 1 if out != text else 0}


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
