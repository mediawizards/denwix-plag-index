"""Train the AI-writing classifier on bge-m3 sentence-meaning vectors (Cloudflare worker).

data.jsonl -> vectors.npy cache -> logistic regression, evaluated on held-out topics.
The decision threshold is chosen for at most 1% false positives on human text (Turnitin's aim).
out: model.json {"w": [...1024], "b": float, "t": threshold, ...}
usage: python train.py
"""
import json, os, urllib.request, random
import numpy as np

AI = "https://denwix-plg-ai.denwix.workers.dev/"
import glob
from huggingface_hub import HfApi, hf_hub_download
REPO = "mediawizards01/denwix-plag-index"
api = HfApi()
for f in api.list_repo_files(REPO, repo_type="dataset"):
    if f.startswith("aidetect/") and f.endswith((".jsonl", "vectors.json")):
        import shutil
        shutil.copy(hf_hub_download(REPO, f, repo_type="dataset"), os.path.basename(f))
rows = [json.loads(l) for f in sorted(glob.glob("data-*.jsonl")) for l in open(f, encoding="utf-8")]
print("rows", len(rows))
import hashlib
cache = "vectors.json"  # sha1(text) -> int8 vector, so rows from growing files can come in any order
known = json.load(open(cache)) if os.path.exists(cache) else {}
key = lambda r: hashlib.sha1(r["text"][:2000].encode()).hexdigest()
todo = [r for r in rows if key(r) not in known]
for i in range(0, len(todo), 32):
    part = todo[i:i + 32]
    req = urllib.request.Request(AI, json.dumps({"texts": [r["text"][:2000] for r in part]}).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "denwix-train"})
    for r, v in zip(part, json.load(urllib.request.urlopen(req, timeout=120))["vectors"]):
        known[key(r)] = v
    print("embedded", i + len(part), "/", len(todo), flush=True)
    json.dump(known, open(cache, "w"))
vec = np.array([known[key(r)] for r in rows], np.int8)

X = vec.astype(np.float32) / 127
y = np.array([r["label"] for r in rows], np.float32)
titles = sorted({r["title"] for r in rows})
random.Random(7).shuffle(titles)
test_t = set(titles[: len(titles) // 5])
te = np.array([r["title"] in test_t for r in rows])


def fit(X, y, l2=1e-3, it=3000, lr=0.5):
    w = np.zeros(X.shape[1], np.float32); b = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w); b -= lr * g.mean()
    return w, b


w, b = fit(X[~te], y[~te])
s_tr = X[~te] @ w + b
# Threshold: 1% of training human texts above it.
t = float(np.quantile(s_tr[y[~te] == 0], 0.99))
s = X[te] @ w + b
yt = y[te]
fpr = float((s[yt == 0] > t).mean()); tpr = float((s[yt == 1] > t).mean())
acc = float(((s > 0) == (yt == 1)).mean())
REPORT = []
print(f"test: {te.sum()} texts, acc@0 {acc:.3f}, at 1%-FPR threshold: FPR {fpr:.3f} TPR(AI caught) {tpr:.3f}")
langs = sorted({r["lang"] for r in rows})
for l in langs:
    m = np.array([r["lang"] == l for r in rows])[te]
    if m.sum():
        print(l, "FPR", round(float((s[m & (yt == 0)] > t).mean()), 3), "TPR", round(float((s[m & (yt == 1)] > t).mean()), 3))
kinds = sorted({r["kind"] for r in rows if r["label"] == 1})
for k in kinds:
    m = np.array([r["kind"] == k for r in rows])[te]
    if m.sum():
        print(k[:25], "TPR", round(float((s[m] > t).mean()), 3), int(m.sum()))
json.dump({"w": [round(float(x), 5) for x in w], "b": float(b), "t": t, "trained": len(rows), "fpr_test": fpr, "tpr_test": tpr},
          open("model.json", "w"))

api.upload_file(path_or_fileobj="model.json", path_in_repo="aidetect/model.json", repo_id=REPO, repo_type="dataset", commit_message="aidetect model")
api.upload_file(path_or_fileobj=cache, path_in_repo="aidetect/vectors.json", repo_id=REPO, repo_type="dataset", commit_message="aidetect vectors")
