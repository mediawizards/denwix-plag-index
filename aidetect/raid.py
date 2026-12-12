"""Paired human / AI texts from RAID (liamdugan/raid, MIT license), streamed - never downloaded whole.

Only rows without adversarial attacks. A pair = the human source text + one AI generation from the same
source (models rotated so every RAID generator is covered). Texts cut to 400 words, at least 150.
Runs in GitHub Actions only (owner rule: nothing on the owner's PC).
out: data-raid.jsonl {"lang","title","label","kind","model","text"}  (same format as gen.py)
usage: python raid.py PAIRS_PER_LANG
"""
import json, random, sys, time
from datasets import load_dataset

PER = int(sys.argv[1]) if len(sys.argv) > 1 else 500
STOP = time.time() + 5 * 3600


def clip(t):
    w = " ".join(str(t or "").split()).split()
    return " ".join(w[:400]) if len(w) >= 150 else None


def run(config, split, lang_of, only=None):
    ds = load_dataset("liamdugan/raid", config, split=split, streaming=True)
    human, gens, pairs, seen = {}, {}, {}, 0
    out = []
    used_models = {}
    for r in ds:
        seen += 1
        if seen == 1:
            print("columns", list(r.keys()), flush=True)
        if seen % 200000 == 0:
            print("seen", seen, "pairs", {k: len(v) for k, v in pairs.items()}, flush=True)
        if time.time() > STOP:
            break
        if str(r.get("attack", "none")) not in ("none", "None", ""):
            continue
        lang = lang_of(r)
        if lang and len(pairs.get(lang, ())) >= PER:
            if lang == only:
                break
            continue
        if not lang:
            continue
        sid = r.get("source_id") or r.get("id")
        text = clip(r.get("generation"))
        if not text or not sid:
            continue
        if str(r.get("model")) == "human":
            human[sid] = (r, text)
        else:
            gens.setdefault(sid, []).append((r, text))
        if sid in human and gens.get(sid) and sid not in pairs.setdefault(lang, {}):
            # rotate generators: pick the model used least so far
            r2, ai = min(gens[sid], key=lambda g: used_models.get(g[0].get("model"), 0))
            m = str(r2.get("model"))
            used_models[m] = used_models.get(m, 0) + 1
            hr, ht = human[sid]
            title = f"raid:{sid}"
            dom = r2.get("domain", "")
            out.append({"lang": lang, "title": title, "label": 0, "kind": f"raid-human-{dom}", "text": ht})
            out.append({"lang": lang, "title": title, "label": 1, "kind": f"raid-{dom}", "model": m, "text": ai})
            pairs[lang][sid] = 1
            gens.pop(sid, None); human.pop(sid, None)
        if len(human) > 200000:  # memory guard
            human.clear(); gens.clear()
    print(config, split, "seen", seen, "pairs", {k: len(v) for k, v in pairs.items()}, "models", used_models, flush=True)
    return out


rows = []
rows += run("raid", "train", lambda r: "en", only="en")
try:  # RAID-extra has German (and Czech); keep German only
    rows += run("raid", "extra", lambda r: "de" if "german" in str(r.get("domain", "")).lower() else None)
except Exception as e:
    print("no extra split:", e, flush=True)
random.Random(1).shuffle(rows)
with open("data-raid.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", len(rows), "rows")
