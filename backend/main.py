import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import io, re, time, traceback
import numpy as np
import torch
import uvicorn
from PIL import Image, ImageOps
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    OwlViTProcessor,
    OwlViTForObjectDetection,
    CLIPModel,
    CLIPProcessor,
    AutoModelForSequenceClassification,
    BlipProcessor,
    BlipForConditionalGeneration,
)

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Modellar yuklanmoqda...", flush=True)


def load_hf(loader, repo_id, **kwargs):
    try:
        return loader.from_pretrained(repo_id, **kwargs)
    except Exception:
        return loader.from_pretrained(repo_id, local_files_only=True, **kwargs)


nllb_tok = load_hf(AutoTokenizer, "facebook/nllb-200-distilled-600M", src_lang="uzn_Latn")
nllb = load_hf(AutoModelForSeq2SeqLM, "facebook/nllb-200-distilled-600M").to(dev).eval()

owl_proc = load_hf(OwlViTProcessor, "google/owlvit-base-patch32")
owl = load_hf(OwlViTForObjectDetection, "google/owlvit-base-patch32").to(dev).eval()

clip_proc = load_hf(CLIPProcessor, "openai/clip-vit-base-patch32")
clip = load_hf(CLIPModel, "openai/clip-vit-base-patch32").to(dev).eval()

SENT = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
s_tok = load_hf(AutoTokenizer, SENT)
s_model = load_hf(AutoModelForSequenceClassification, SENT).to(dev).eval()

blip_proc = load_hf(BlipProcessor, "Salesforce/blip-image-captioning-base")
blip = load_hf(BlipForConditionalGeneration, "Salesforce/blip-image-captioning-base").to(dev).eval()
print("Tayyor!", flush=True)


# ---------- Yozuv: kirill -> lotin ----------
C2L = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "x", "ц": "ts", "ч": "ch", "ш": "sh", "ъ": "'", "ь": "", "э": "e",
    "ю": "yu", "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
}


def normalize(text):
    text = re.sub(r"[\u2018\u2019\u02BB\u02BC`\u00B4]", "'", text or "").strip()
    if len(re.findall(r"[\u0400-\u04FF]", text)) > len(re.findall(r"[A-Za-z]", text)):
        out = []
        for ch in text:
            r = C2L.get(ch.lower())
            out.append(ch if r is None else (r.capitalize() if ch != ch.lower() and r else r))
        text = "".join(out)
    return text


# ---------- Tarjima va tavsif ----------
def translate(text, target, src="uzn_Latn"):
    nllb_tok.src_lang = src
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] or [text]
    inp = nllb_tok(sents, return_tensors="pt", padding=True, truncation=True, max_length=200).to(dev)
    bos_id = nllb_tok.convert_tokens_to_ids(target)
    with torch.no_grad():
        out = nllb.generate(
            **inp,
            forced_bos_token_id=bos_id,
            max_new_tokens=200,
            num_beams=2,
        )
    return " ".join(nllb_tok.batch_decode(out, skip_special_tokens=True)).strip()


def caption(image):
    inp = blip_proc(images=image, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = blip.generate(**inp, max_new_tokens=50, min_length=15, num_beams=3, repetition_penalty=1.3)
    t = blip_proc.decode(out[0], skip_special_tokens=True).strip()
    if not t:
        return "An image."
    return t[0].upper() + t[1:] + ("" if t.endswith((".", "!", "?")) else ".")


# ---------- Matndan obyekt nomlari ----------
SKIP = {
    "a", "an", "the", "some", "many", "several", "this", "that", "it", "its", "their", "his", "her",
    "there", "busy", "large", "small", "big", "image", "picture", "photo", "photograph", "scene",
    "view", "shot", "lot", "lots", "bunch", "group", "number", "kind", "type", "side", "front",
    "background", "foreground", "top", "middle", "center", "left", "right", "day", "night", "time",
}
SPLIT = (
    r",|\b(?:and|with|in|on|at|near|behind|next to|under|over|of|while|which|is|are|was|were|has|have|"
    r"from|to|by|around|beside|between|who|where|shows|show|showing|into|through|across|along|as|but|"
    r"or|that|standing|sitting|walking|driving|parked|holding|wearing|looking|being|seen)\b"
)


def get_queries(en):
    t = re.sub(r"[^a-z\s,]", " ", (en or "").lower())
    qs = []
    for p in re.split(SPLIT, t):
        words = [w for w in p.split() if w not in SKIP]
        if 1 <= len(words) <= 3:
            q = " ".join(words)
            if q not in qs:
                qs.append(q)
    return qs[:10]


# ---------- Obyektlarni topish ----------
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def detect(image, queries, thr=0.12):
    if not queries:
        queries = ["object"]
    inp = owl_proc(text=[["a photo of " + q for q in queries]], images=image, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = owl(**inp)
    probs = torch.sigmoid(out.logits[0]).cpu().numpy()
    bx = out.pred_boxes[0].cpu().numpy()
    cx, cy, w, h = bx[:, 0], bx[:, 1], bx[:, 2], bx[:, 3]
    boxes = np.clip(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), 0, 1)

    dets, objects = [], []
    for qi, q in enumerate(queries):
        s = probs[:, qi]
        idx = np.where(s > thr)[0]
        idx = idx[np.argsort(-s[idx])]
        keep = []
        for i in idx:
            b = boxes[i]
            if (b[2] - b[0]) * (b[3] - b[1]) > 0.85:
                continue
            if all(iou(b, boxes[k]) < 0.4 for k in keep):
                keep.append(int(i))
            if len(keep) >= 5:
                break
        if not keep:
            continue
        mask = np.zeros((100, 100), dtype=bool)
        for i in keep:
            b = boxes[i]
            mask[int(b[1] * 100):int(np.ceil(b[3] * 100)), int(b[0] * 100):int(np.ceil(b[2] * 100))] = True
            dets.append({"label": q, "conf": round(float(s[i]), 2), "box": [round(float(v), 4) for v in b]})
        objects.append({"label": q, "count": len(keep), "percent": round(float(mask.mean() * 100), 1)})
    objects.sort(key=lambda o: -o["percent"])
    return dets, objects


# ---------- Rasm va matn mosligi ----------
def similarity(image, en):
    inp = clip_proc(text=[en or "photo"], images=image, return_tensors="pt", padding=True, truncation=True).to(dev)
    with torch.no_grad():
        out = clip(**inp)
    cos = out.logits_per_image.item() / clip.logit_scale.exp().item()
    return round(float(min(1.0, max(0.0, (cos - 0.15) / 0.20))) * 100, 1)


# ---------- Sentiment + so'zlar isboti ----------
def sent_probs(texts):
    inp = s_tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
    with torch.no_grad():
        p = torch.softmax(s_model(**inp).logits, dim=-1).cpu().numpy()
    names = [s_model.config.id2label[i].lower() for i in range(p.shape[1])]
    return p, names


def sentiment(uz, en):
    p, names = sent_probs([uz or ".", en or "."])
    d = dict(zip(names, p.mean(0)))
    pos = float(d.get("positive", 0.0))
    neu = float(d.get("neutral", 0.0))
    neg = float(d.get("negative", 0.0))
    ip = names.index("positive") if "positive" in names else 0
    ineg = names.index("negative") if "negative" in names else min(1, p.shape[1] - 1)

    words = (uz or "").split()
    if not words:
        impacts = []
    else:
        base = float(p[0][ip] - p[0][ineg])
        variants = [" ".join(words[:i] + words[i + 1:]) or "." for i in range(len(words))]
        vp, _ = sent_probs(variants)
        impacts = [
            {"word": w.strip(".,!?;:"), "impact": round(float(base - (r[ip] - r[ineg])), 3)}
            for w, r in zip(words, vp)
        ]

    if neu >= max(pos, neg):
        label = "neytral"
    else:
        label = "pozitiv" if pos >= neg else "negativ"

    return {
        "label": label,
        "positive": round(pos, 3),
        "neutral": round(neu, 3),
        "negative": round(neg, 3),
    }, impacts


# ---------- Server ----------
app = FastAPI(title="PiFT")


@app.post("/analyze")
def analyze(file: UploadFile = File(...), text: str = Form("")):
    try:
        t0 = time.time()
        raw = file.file.read()
        if not raw:
            return JSONResponse({"detail": "Rasm fayli bo'sh"}, status_code=400)

        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        image.thumbnail((1000, 1000))

        uz = normalize(text)
        auto = not bool(uz)
        if auto:
            en = caption(image)
            uz = translate(en, "uzn_Latn", "eng_Latn")
            ru = translate(en, "rus_Cyrl", "eng_Latn")
        else:
            en = translate(uz, "eng_Latn", "uzn_Latn")
            ru = translate(uz, "rus_Cyrl", "uzn_Latn")

        queries = get_queries(en) or ["object"]
        dets, objects = detect(image, queries)
        sent, words = sentiment(uz, en)
        sim = similarity(image, en)

        res = {
            "auto": auto,
            "uzbek": uz,
            "english": en,
            "russian": ru,
            "detections": dets,
            "objects": objects,
            "top": objects[:5],
            "similarity": sim,
            "sentiment": sent,
            "words": words,
        }
        print("Tahlil vaqti: %.1f s" % (time.time() - t0), flush=True)
        return res
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"detail": str(e)}, status_code=500)


FRONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")
app.mount("/", StaticFiles(directory=FRONT, html=True), name="front")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)