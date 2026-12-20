"""Desklib AI-text detector for the plagiarism checker's on-device "AI writing" score (runs in GitHub Actions).

desklib/ai-text-detector-v1.01 (MIT, DeBERTa-v3-large + mean pooling + 1 linear unit, sigmoid = AI chance).
1. export to ONNX (one output: the logit), int8 dynamic quantization (the file the browser downloads)
2. parity: int8 vs the original PyTorch model on English texts
3. calibration on OUR English held-out texts (Gemini + Workers AI vs pre-2022 human text), chunked exactly as
   the browser does (ai-core.js): words -> chunks of <= 510 tokens.
   t_hi  = chunk is "AI" above it: at most 1% of human chunks pass (checked cross-fold, then set on all humans)
   t_lo  = chunk is "human" below it: 95th percentile of human chunks; between = "can't tell"
   Document rules (as on the page): < 300 words = no score; AI share = words in AI chunks; < 20% shown as "under 20%".
4. ref.json for the JavaScript test (token ids + int8 scores), desklib.json (thresholds + numbers), upload to HF
   aidetect/desklib/ (UPLOAD=1).
"""
import glob, json, os, random, shutil, time, unicodedata
import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import HfApi, hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

NAME = "desklib/ai-text-detector-v1.01"
REPO = "mediawizards01/denwix-plag-index"
MAXT = 510  # tokens per chunk, + [CLS] and [SEP]
torch.set_num_threads(4)
os.makedirs("out", exist_ok=True)


class Desklib(PreTrainedModel):
    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = torch.nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask):
        h = self.model(input_ids, attention_mask=attention_mask)[0]
        m = attention_mask.unsqueeze(-1).float()
        return self.classifier((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).squeeze(-1)


tok = AutoTokenizer.from_pretrained(NAME)
model = Desklib.from_pretrained(NAME).eval()
tok.backend_tokenizer.save("out/tokenizer.json")
CLS, SEP = tok.cls_token_id, tok.sep_token_id
print("special", CLS, SEP, tok.unk_token_id, tok.pad_token_id, "vocab", len(tok))

# 1. export + quantize
if not os.path.exists("fp32/model.onnx"):
    os.makedirs("fp32", exist_ok=True)
    x = tok(["An example sentence for the export. " * 80], return_tensors="pt", padding="max_length", truncation=True, max_length=MAXT + 2)
    x["attention_mask"][0, 300:] = 0  # padded like every chunk on the page
    torch.onnx.export(model, (x["input_ids"], x["attention_mask"]), "fp32/model.onnx", input_names=["input_ids", "attention_mask"],
                      output_names=["logit"],
                      opset_version=17, dynamo=False)
so = ort.SessionOptions(); so.intra_op_num_threads = 4
sess = None


def words_of(text):
    return unicodedata.normalize("NFKC", text).split()


def chunks(text):
    """Same as ai-core.js: [(ids, n_words_counted)]; a short tail (< 120 words) is filled from before (overlap)."""
    ws = words_of(text)
    if not ws:
        return []
    per = tok(ws, add_special_tokens=False)["input_ids"]
    out, cur, n = [], [], 0
    for i, ids in enumerate(per):
        ids = ids[:MAXT]
        if cur and len(cur) + len(ids) > MAXT:
            out.append([cur, n, i]); cur, n = [], 0
        cur = cur + ids; n += 1
    out.append([cur, n, len(per)])
    if len(out) > 1 and out[-1][1] < 120:
        ids, n, end = out[-1]
        k = end - n
        while k > 0 and len(per[k - 1]) + len(ids) <= MAXT:
            k -= 1; ids = per[k][:MAXT] + ids
        out[-1][0] = ids
    return [(c[0], c[1]) for c in out]


def score(ids):
    """Always 512 tokens (the export is traced at that length): [CLS] ids [SEP] then [PAD] with mask 0."""
    n = len(ids) + 2
    a = np.full((1, MAXT + 2), tok.pad_token_id, dtype=np.int64); a[0, :n] = [CLS] + ids + [SEP]
    m = np.zeros((1, MAXT + 2), dtype=np.int64); m[0, :n] = 1
    z = sess.run(None, {"input_ids": a, "attention_mask": m})[0]
    return float(1 / (1 + np.exp(-float(np.ravel(z)[0]))))


# data: our English rows (RAID reported apart: desklib was trained on RAID)
for f in HfApi().list_repo_files(REPO, repo_type="dataset"):
    if f.startswith("aidetect/data-") and f.endswith(".jsonl"):
        shutil.copy(hf_hub_download(REPO, f, repo_type="dataset"), os.path.basename(f))
from safejson import read as read_jsonl
rows = [o for f in sorted(glob.glob("data-*.jsonl")) for o in read_jsonl(f) if o["lang"] == "en"]
random.Random(7).shuffle(rows)
ours = [r for r in rows if not r.get("kind", "").startswith("raid")]
raid = [r for r in rows if r.get("kind", "").startswith("raid")][: int(os.environ.get("RAID_N", "400"))]
lens = sorted(len(words_of(r["text"])) for r in ours)
print("ours", len(ours), "words p10/p50/p90", lens[len(lens) // 10], lens[len(lens) // 2], lens[9 * len(lens) // 10], "raid", len(raid))

# 2. int8 variants: keep the first whose scores match the original model (40 texts, first chunk)
probe = [chunks(r["text"])[0][0] for r in ours[:40]]
with torch.no_grad():
    ref_p = [float(torch.sigmoid(model(torch.tensor([[CLS] + i + [SEP]]), torch.ones(1, len(i) + 2, dtype=torch.long)))) for i in probe]
del model
import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer


def nbits(bits, gather, gbits=None):
    """Weight-only block quantization (activations stay float: DeBERTa-v3 has outlier activations that
    per-tensor activation quantization destroys). gbits = second pass on the embeddings only."""
    def run(src, dst):
        kw = dict(bits=bits, block_size=32, is_symmetric=True)
        if gather:
            kw["op_types_to_quantize"] = ("MatMul", "Gather")
            kw["quant_axes"] = (("MatMul", 0), ("Gather", 1))
        q = MatMulNBitsQuantizer(onnx.load(src), **kw)
        q.process()
        m = q.model.model
        if gbits:
            q = MatMulNBitsQuantizer(m, bits=gbits, block_size=32, is_symmetric=True, op_types_to_quantize=("Gather",), quant_axes=(("Gather", 1),))
            q.process()
        q.model.save_model_to_file(dst, use_external_data_format=False)
    return run


VARIANTS = [
    ("8-bit blocks MatMul, 4-bit embeddings", nbits(8, False, 4)),
    ("8-bit blocks, MatMul + embeddings", nbits(8, True)),
]
sess = ort.InferenceSession("fp32/model.onnx", so, providers=["CPUExecutionProvider"])
d = [abs(score(i) - p) for i, p in zip(probe, ref_p)]
print(f"fp32 onnx vs torch: mean |dp| {np.mean(d):.4f} max {np.max(d):.4f}", flush=True)
best = None
for name, kw in VARIANTS:
    try:
        kw("fp32/model.onnx", "q.onnx")
    except Exception as e:  # noqa: BLE001
        print(f"variant {name}: failed {str(e)[:150]}", flush=True)
        continue
    sess = ort.InferenceSession("q.onnx", so, providers=["CPUExecutionProvider"])
    d = [abs(score(i) - p) for i, p in zip(probe, ref_p)]
    mb = os.path.getsize("q.onnx") / 1e6
    print(f"variant {name}: {mb:.0f} MB, mean |dp| {np.mean(d):.4f} max {np.max(d):.4f}", flush=True)
    if best is None or np.mean(d) < best[1]:
        best = (name, float(np.mean(d)), float(np.max(d)), mb)
        shutil.copy("q.onnx", "out/model_quantized.onnx")
    if np.mean(d) < 0.01 and np.max(d) < 0.1:
        break
print("chosen", best)
if best[1] > 0.03:
    raise SystemExit("no int8 variant matches the original model")
sess = ort.InferenceSession("out/model_quantized.onnx", so, providers=["CPUExecutionProvider"])
d = [abs(score(i) - p) for i, p in zip(probe, ref_p)]

# 3. chunk scores
t0, nch = time.time(), 0
for r in ours + raid:
    r["ch"] = [(score(ids), n) for ids, n in chunks(r["text"])]
    nch += len(r["ch"])
ms = (time.time() - t0) * 1000 / nch
H = lambda rs: np.array([p for r in rs if r["label"] == 0 for p, _ in r["ch"]])
A = lambda rs: np.array([p for r in rs if r["label"] == 1 for p, _ in r["ch"]])
h, a = H(ours), A(ours)
rep = [f"quantized: {best[0]}, {best[3]:.0f} MB", f"ours: {len(h)} human chunks, {len(a)} AI chunks; int8 {ms:.0f} ms/chunk (4 threads)", f"parity mean |dp| {np.mean(d):.4f} max {np.max(d):.4f}"]


def doc(parts, t_hi, t_lo):
    """parts = [(p, words)] -> (verdict, ai%) like the page (ai-core.js verdict())."""
    tot = sum(n for _, n in parts)
    if tot < 300:
        return "short", 0
    ai = sum(n for p, n in parts if p > t_hi)
    uns = sum(n for p, n in parts if t_lo < p <= t_hi)
    if uns * 2 > tot:
        return "unsure", 0
    pc = round(100 * ai / tot)
    return ("ai" if pc >= 20 else "low"), pc


def sim(rs, lab, t_hi, t_lo, n=1500, seed=3):
    """Simulated documents of 1-3 texts of one kind -> share of each verdict."""
    rng = random.Random(seed)
    pool = [r for r in rs if r["label"] == lab]
    res = [doc([c for r in rng.sample(pool, rng.choice((1, 2, 3))) for c in r["ch"]], t_hi, t_lo)[0] for _ in range(n)]
    return {v: res.count(v) / len(res) for v in ("ai", "low", "unsure", "short")}


def pick(rs):
    """Lowest threshold with <= 1% of human chunks AND <= 1% of simulated human documents called AI."""
    hh = np.sort(H(rs))
    for q in np.linspace(0.99, 1.0, 101):
        t = float(max(np.quantile(hh, q), 0.5))
        lo = float(min(np.quantile(hh, 0.95), t))
        if (hh > t).mean() <= 0.01 and sim(rs, 0, t, lo, 600)["ai"] <= 0.01:
            return t, lo
    return float(hh[-1]), float(min(np.quantile(hh, 0.95), hh[-1]))


folds = [[r for i, r in enumerate(ours) if i % 2 == k] for k in (0, 1)]
for k in (0, 1):
    t, lo = pick(folds[k])
    o = folds[1 - k]
    rep.append(f"cross-fold {k}: t {t:.4f} -> other half: human chunks {(H(o) > t).mean():.4f}, human docs AI {sim(o, 0, t, lo)['ai']:.4f}, "
               f"AI chunks {(A(o) > t).mean():.4f}, AI docs AI {sim(o, 1, t, lo)['ai']:.4f}")
t_hi, t_lo = pick(ours)
rep.append(f"t_hi {t_hi:.4f} t_lo {t_lo:.4f}: human chunks AI {(h > t_hi).mean():.4f} unsure {((h > t_lo) & (h <= t_hi)).mean():.4f}; "
           f"AI chunks AI {(a > t_hi).mean():.4f} unsure {((a > t_lo) & (a <= t_hi)).mean():.4f}")
hr, ar = H(raid), A(raid)
if len(hr):
    rep.append(f"RAID (trained on): human FPR {(hr > t_hi).mean():.4f} ({len(hr)}), AI TPR {(ar > t_hi).mean():.4f} ({len(ar)})")
sh, sa = sim(ours, 0, t_hi, t_lo), sim(ours, 1, t_hi, t_lo)
for name, v in (("human", sh), ("AI", sa)):
    rep.append(f"simulated {name} docs (1-3 texts): " + ", ".join(f"{k} {x:.3f}" for k, x in v.items()))
single = [doc(r["ch"], t_hi, t_lo)[0] for r in ours if r["label"] == 0]
rep.append("single human texts: " + ", ".join(f"{v} {single.count(v)}" for v in ("ai", "low", "unsure", "short")))
print("\n".join(rep))

# 4. outputs
ref = []
for r in ours[:30]:
    ch = chunks(r["text"])
    ref.append({"text": r["text"], "label": r["label"], "ids": [c[0] for c in ch], "words": [c[1] for c in ch], "p": [p for p, _ in r["ch"]]})
json.dump(ref, open("out/ref.json", "w"))
meta = {"model": NAME, "license": "MIT", "t_hi": round(t_hi, 6), "t_lo": round(t_lo, 6), "max_tokens": MAXT, "min_words": 300, "doc_min_pct": 20,
        "cls": CLS, "sep": SEP, "pad": tok.pad_token_id, "seq": MAXT + 2, "built": time.strftime("%Y-%m-%d"), "report": rep}
json.dump(meta, open("out/desklib.json", "w"), indent=1)
open("out/LICENSE", "w").write("desklib/ai-text-detector-v1.01 - MIT License (https://huggingface.co/desklib/ai-text-detector-v1.01).\n"
                               "Converted to ONNX int8 for in-browser use by Denwix.\n")
if os.environ.get("UPLOAD") == "1":
    if (h > t_hi).mean() > 0.01 or sh["ai"] > 0.01:
        raise SystemExit("human false alarms above 1%: not uploaded")
    api = HfApi()
    for f in ("model_quantized.onnx", "tokenizer.json", "desklib.json", "LICENSE", "ref.json"):
        api.upload_file(path_or_fileobj=f"out/{f}", path_in_repo=f"aidetect/desklib/{f}", repo_id=REPO, repo_type="dataset", commit_message="desklib onnx")
    print("uploaded")
