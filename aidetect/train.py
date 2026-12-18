"""Train the AI-writing classifier: bge-m3 meaning vectors (Cloudflare worker) + light style features.

data-*.jsonl (Hugging Face) -> vectors.json cache -> logistic regression.
Every number in the report is measured on texts whose topic was never seen in training (5-fold by title).
Thresholds come from those out-of-fold scores, never from the training scores (that leaked: 1% planned, 2.9% real).

Rules ("no score unless sure"):
  - t_hi: score above it = "AI". Set so at most 1% of human texts pass it (per language, never below the global one).
  - t_lo: score below it = "human". Between t_lo and t_hi = "can't tell".
  - A document gets an AI % only from 300 words, and the % is shown only when >= 20% of its words are in AI chunks
    (Turnitin's asterisk rule). Documents are simulated by joining 2-4 held-out texts of one language.
out: model.json {"w","b","t","t_lo","t_lang","mu","sd","feat",...}   (w/b/t stay as before for the worker)
usage: python train.py [--local]   (--local: no download/upload, only rows that already have vectors)
"""
import glob, hashlib, json, os, random, re, shutil, sys, time, urllib.request
import numpy as np

AI = "https://denwix-plg-ai.denwix.workers.dev/"
REPO = "mediawizards01/denwix-plag-index"
LOCAL = "--local" in sys.argv
if not LOCAL:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    for f in api.list_repo_files(REPO, repo_type="dataset"):
        if f.startswith("aidetect/") and f.endswith((".jsonl", "vectors.json")):
            shutil.copy(hf_hub_download(REPO, f, repo_type="dataset"), os.path.basename(f))
            os.chmod(os.path.basename(f), 0o644)  # HF cache files are read-only
from safejson import read as read_jsonl
rows = [o for f in sorted(glob.glob("data-*.jsonl")) for o in read_jsonl(f)]
cache = "vectors.json"  # sha1(text) -> int8 vector
known = json.load(open(cache)) if os.path.exists(cache) else {}
key = lambda r: hashlib.sha1(r["text"][:2000].encode()).hexdigest()
if LOCAL:
    rows = [r for r in rows if key(r) in known]
else:
    todo = [r for r in rows if key(r) not in known]
    for i in range(0, len(todo), 32):
        part = todo[i:i + 32]
        req = urllib.request.Request(AI, json.dumps({"texts": [r["text"][:2000] for r in part]}).encode(),
                                     {"Content-Type": "application/json", "User-Agent": "denwix-train"})
        for t in range(5):  # worker 503/429 (busy or daily quota) -> retry, then stop cleanly
            try:
                vecs = json.load(urllib.request.urlopen(req, timeout=120))["vectors"]; break
            except Exception as e:  # noqa: BLE001
                print("embed retry", t, str(e)[:100], flush=True); time.sleep(60 * (t + 1))
        else:
            json.dump(known, open(cache, "w"))
            HfApi().upload_file(path_or_fileobj=cache, path_in_repo="aidetect/vectors.json", repo_id=REPO,
                                repo_type="dataset", commit_message=f"aidetect vectors ({len(known)}, partial)")
            print("Embedding service not available now (Workers AI busy or daily quota used).",
                  "Old model.json kept; the next run trains again.")
            sys.exit(0)
        for r, v in zip(part, vecs):
            known[key(r)] = v
        print("embedded", i + len(part), "/", len(todo), flush=True)
        json.dump(known, open(cache, "w"))
# keep whole pairs only (a title with both a human and an AI text)
lab = {}
for r in rows:
    lab.setdefault(r["title"], set()).add(r["label"])
rows = [r for r in rows if lab[r["title"]] == {0, 1}]
langs = sorted({r["lang"] for r in rows})
print("rows", len(rows), "pairs", {l: sum(r["lang"] == l and r["label"] == 0 for r in rows) for l in langs})

# ---- style features (cheap, same code can run in the browser) ----
FUNC = {
    "en": "the of and to a in is that for it as with was on be by this are or from at which an have not",
    "es": "de la que el en y a los del se las por un para con no una su al lo como más pero sus le ya o",
    "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an werden",
    "fr": "de la le et les des en un du une que est pour qui dans par sur au plus ne pas se avec il ce",
    "it": "di e il la che in a per un del è non una con i le si da al della sono come lo gli più",
    "ar": "في من على أن إلى عن مع هذا هذه التي الذي كان ما لا أو ثم قد كما بين بعد عند كل",
}
FUNC = {l: w.split() for l, w in FUNC.items()}
PUNCT = list(",.;:!?()\"'-–—«»،؛؟")
FEAT = ["sent_mean", "sent_cv", "sent_minmax", "word_len", "ttr", "func_rate", "func_ent"] + ["p" + str(i) for i in range(len(PUNCT))]


def style(text, lang):
    sents = [s for s in re.split(r"(?<=[.!?؟])\s+", text) if s.strip()]
    sl = np.array([len(s.split()) for s in sents] or [1], np.float32)
    words = re.findall(r"\w+", text.lower())
    n = max(len(words), 1)
    fw = FUNC.get(lang, FUNC["en"])
    cnt = np.array([words.count(w) for w in fw], np.float32)
    pf = cnt / max(cnt.sum(), 1)
    ent = float(-(pf[pf > 0] * np.log(pf[pf > 0])).sum())
    out = [sl.mean(), sl.std() / (sl.mean() + 1e-6), (sl.max() - sl.min()) / (sl.mean() + 1e-6),
           np.mean([len(w) for w in words]) if words else 0, len(set(words[:200])) / max(min(n, 200), 1), cnt.sum() / n, ent]
    out += [text.count(c) * 100 / n for c in PUNCT]
    return out


vec = np.array([known[key(r)] for r in rows], np.int8).astype(np.float32) / 127
sty = np.array([style(r["text"], r["lang"]) for r in rows], np.float32)
y = np.array([r["label"] for r in rows], np.float32)
L = np.array([r["lang"] for r in rows])
W = np.array([len(r["text"].split()) for r in rows])


def fit(X, y, l2=1e-3, it=3000, lr=0.5):
    w = np.zeros(X.shape[1], np.float32); b = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w); b -= lr * g.mean()
    return w, b


titles = sorted({r["title"] for r in rows})
random.Random(7).shuffle(titles)
fold_of = {t: i % 5 for i, t in enumerate(titles)}
fold = np.array([fold_of[r["title"]] for r in rows])


def oof(X, l2):
    """Out-of-fold scores: every text scored by a model that never saw its topic."""
    s = np.zeros(len(y), np.float32)
    for k in range(5):
        tr = fold != k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        w, b = fit((X[tr] - mu) / sd, y[tr], l2)
        s[~tr] = ((X[~tr] - mu) / sd) @ w + b
    return s


def thresholds(s, use=None):
    use = np.ones(len(y), bool) if use is None else use
    hum, ai = s[use & (y == 0)], s[use & (y == 1)]
    t_hi = float(np.quantile(hum, 0.99))
    t_lo = float(np.quantile(ai, 0.05))  # at most 5% of AI texts called "human"
    t_lang = {}
    for l in langs:
        h = s[use & (y == 0) & (L == l)]
        # small samples: the 1% quantile is the max, plus a margin of one human spread / sqrt(n)
        t_lang[l] = max(t_hi, float(np.quantile(h, 0.99)) + float(h.std()) / max(len(h), 1) ** 0.5)
    return t_hi, min(t_lo, t_hi), t_lang


def judge(s, rule):
    """Each fold judged with thresholds picked on the OTHER folds only (honest: no threshold sees its own test texts)."""
    v = np.zeros(len(y), int)
    for k in range(5):
        t_hi, t_lo, t_lang = thresholds(s, fold != k)
        m = fold == k
        if not rule:
            v[m] = np.where(s[m] > t_hi, 1, 0); continue
        th = np.array([t_lang[l] for l in L[m]])
        v[m] = np.where(s[m] > th, 1, np.where(s[m] < t_lo, 0, -1))  # 1 AI, 0 human, -1 can't tell
        if rule == 2:
            v[m] = np.where(W[m] < 300, -1, v[m])  # no score under 300 words
    return v


def table(name, s, rule):
    v = judge(s, rule)
    print(f"\n## {name}" + ["  (one threshold)", "  + can't-tell band + per-language threshold", "  + band + per-language + 300-word minimum"][rule])
    print("lang  pairs  FPR    TPR    cant-tell")
    for l in langs + ["all"]:
        m = (L == l) if l != "all" else np.ones(len(y), bool)
        h, a = m & (y == 0), m & (y == 1)
        print(f"{l:4} {h.sum():5}  {(v[h] == 1).mean():.3f}  {(v[a] == 1).mean():.3f}  {(v[m] == -1).mean():.3f}")
    return v


results = {}
for name, X, l2 in [("bge-m3 only", vec, 1e-3), ("bge-m3 + style", np.hstack([vec, sty]), 1e-3), ("style only", sty, 1e-3)]:
    s = oof(X, l2)
    results[name] = s
    for rule in (0, 1, 2):
        table(name, s, rule)


def docs(s, t_lang, n=400, seed=3):
    """Simulated documents: 2-4 held-out texts of one language joined; doc AI % = share of words in AI texts."""
    rnd = random.Random(seed)
    th = np.array([t_lang[l] for l in L])
    out = {"human": [0, 0, 0], "ai": [0, 0, 0]}  # [flagged >=20%, shown <20%*, too short]
    for kind, lbl in (("human", 0), ("ai", 1)):
        for l in langs:
            idx = [i for i in range(len(y)) if L[i] == l and y[i] == lbl]
            for _ in range(n // len(langs)):
                pick = rnd.sample(idx, min(len(idx), rnd.randint(2, 4)))
                words = W[pick].sum()
                if words < 300:
                    out[kind][2] += 1; continue
                share = W[pick][s[pick] > th[pick]].sum() / words
                out[kind][0 if share >= 0.2 else 1] += 1
    return out


s = results["bge-m3 + style"]
t_hi, t_lo, t_lang = thresholds(s)
d = docs(s, t_lang)
print("\n## documents (2-4 texts, >=300 words, AI % shown only at >=20%)")
for k, (f, a, sh) in d.items():
    tot = max(f + a + sh, 1)
    print(f"{k:5} docs {tot}: shown AI% {f / tot:.3f}  '<20%*' {a / tot:.3f}  too short {sh / tot:.3f}")
print("\nshare of texts >= 300 words:", round(float((W >= 300).mean()), 3))
for k in sorted({r["kind"] for r in rows if r["label"] == 1}):
    m = np.array([r["kind"] == k for r in rows])
    print(f"{k[:25]:25} TPR {(s[m] > np.array([t_lang[l] for l in L])[m]).mean():.3f} n={m.sum()}")
for mdl in sorted({r.get("model", "") for r in rows if r["label"] == 1}):
    m = np.array([r.get("model", "") == mdl for r in rows]) & (y == 1)
    print(f"{mdl[:40]:40} TPR {(s[m] > np.array([t_lang[l] for l in L])[m]).mean():.3f} n={m.sum()}")

# final model on all rows (thresholds from the out-of-fold scores above)
X = np.hstack([vec, sty])
mu, sd = X.mean(0), X.std(0) + 1e-6
w, b = fit((X - mu) / sd, y)
# fold the bge-m3 part back to raw int8/127 space so the worker formula (sum w*v/127 + b) still works for it
wv = w[:1024] / sd[:1024]
b0 = float(b - (mu[:1024] / sd[:1024]) @ w[:1024])
json.dump({"w": [round(float(x), 5) for x in wv], "b": b0, "t": t_hi, "t_lo": t_lo, "t_lang": t_lang,
           "ws": [round(float(x), 5) for x in w[1024:]], "mu_s": [round(float(x), 5) for x in mu[1024:]],
           "sd_s": [round(float(x), 5) for x in sd[1024:]], "feat": FEAT, "min_words": 300, "doc_min_share": 0.2,
           "trained": len(rows), "note": "style part (ws) needed for t/t_lang; worker without it must not show a score"},
          open("model.json", "w"))
if not LOCAL:
    api.upload_file(path_or_fileobj="model.json", path_in_repo="aidetect/model.json", repo_id=REPO, repo_type="dataset", commit_message="aidetect model")
    api.upload_file(path_or_fileobj=cache, path_in_repo="aidetect/vectors.json", repo_id=REPO, repo_type="dataset", commit_message="aidetect vectors")
