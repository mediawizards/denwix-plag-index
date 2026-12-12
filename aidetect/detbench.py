"""Test open-source AI-text detector models on our English held-out texts (runs in GitHub Actions).

Models (licence checked 2026-12-13): openai-community/roberta-base-openai-detector (MIT),
fakespot-ai/roberta-base-ai-text-detection-v1 (Apache-2.0), desklib/ai-text-detector-v1.01 (MIT, DeBERTa-v3-large).
Data: aidetect/data-*.jsonl on Hugging Face, English rows. RAID rows are reported apart (desklib was trained on RAID).
For each model: TPR at a threshold that lets at most 1% of human texts through (threshold from half the
humans, measured on the other half), AUC, int8 size estimate (MB) and CPU speed per text.
"""
import glob, json, os, random, shutil, time
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel

REPO = "mediawizards01/denwix-plag-index"
for f in HfApi().list_repo_files(REPO, repo_type="dataset"):
    if f.startswith("aidetect/data-") and f.endswith(".jsonl"):
        shutil.copy(hf_hub_download(REPO, f, repo_type="dataset"), os.path.basename(f))
from safejson import read as read_jsonl
rows = [o for f in sorted(glob.glob("data-*.jsonl")) for o in read_jsonl(f)]
rows = [r for r in rows if r["lang"] == "en"]
random.Random(5).shuffle(rows)
N = int(os.environ.get("PER_GROUP", "400"))
groups = {
    "ours (Gemini + Workers AI)": [r for r in rows if not r.get("kind", "").startswith("raid")][: 2 * N],
    "RAID": [r for r in rows if r.get("kind", "").startswith("raid")][: 2 * N],
}
print({k: (sum(r["label"] == 0 for r in v), sum(r["label"] == 1 for r in v)) for k, v in groups.items()})
torch.set_num_threads(4)


class Desklib(PreTrainedModel):
    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = torch.nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask=None):
        h = self.model(input_ids, attention_mask=attention_mask)[0]
        m = attention_mask.unsqueeze(-1).float()
        return self.classifier((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).squeeze(-1)


def loader(name):
    tok = AutoTokenizer.from_pretrained(name)
    if "desklib" in name:
        model = Desklib.from_pretrained(name).eval()
        return tok, model, lambda out: torch.sigmoid(out)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    labels = {i: l.lower() for i, l in model.config.id2label.items()}
    ai = next((i for i, l in labels.items() if any(k in l for k in ("fake", "ai", "machine", "generated"))), 1)
    print(name, "labels", labels, "AI label", ai)
    return tok, model, lambda out: torch.softmax(out.logits, -1)[:, ai]


def auc(h, a):
    s = np.concatenate([h, a]); r = s.argsort().argsort() + 1
    return float((r[len(h):].sum() - len(a) * (len(a) + 1) / 2) / (len(h) * len(a)))


report = ["| model | data | humans | AI | AUC | FPR (held-out) | TPR at 1% FPR | int8 MB | ms/text |", "|---|---|---|---|---|---|---|---|---|"]
for name in ["openai-community/roberta-base-openai-detector", "fakespot-ai/roberta-base-ai-text-detection-v1", "desklib/ai-text-detector-v1.01"]:
    try:
        tok, model, prob = loader(name)
    except Exception as e:  # noqa: BLE001
        report.append(f"| {name} | load failed: {str(e)[:80]} |"); continue
    params = sum(p.numel() for p in model.parameters())
    for g, rs in groups.items():
        if not rs:
            continue
        scores, t0 = [], time.time()
        with torch.no_grad():
            for i in range(0, len(rs), 8):
                b = tok([r["text"] for r in rs[i:i + 8]], truncation=True, max_length=512, padding=True, return_tensors="pt")
                scores += prob(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])).tolist()
        ms = (time.time() - t0) * 1000 / len(rs)
        s, y = np.array(scores), np.array([r["label"] for r in rs])
        h, a = s[y == 0], s[y == 1]
        half = len(h) // 2
        t = np.quantile(h[:half], 0.99)  # threshold from one half of the humans ...
        fpr = float((h[half:] > t).mean())  # ... checked on the other half
        tpr = float((a > t).mean())
        report.append(f"| {name.split('/')[-1]} | {g} | {len(h)} | {len(a)} | {auc(h, a):.3f} | {fpr:.3f} | {tpr:.3f} | {params / 1e6:.0f} | {ms:.0f} |")
        print(report[-1], flush=True)
    del model
open("detbench.md", "w").write("\n".join(report) + "\n\nint8 MB = parameters in millions (1 byte each after int8 quantization, the transformers.js q8 build); ms/text = 4-core runner CPU, 512 tokens max.\n")
print("\n".join(report))
