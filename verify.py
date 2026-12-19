"""Check that an index folder on Hugging Face is complete and not corrupt (no big downloads).

usage: python verify.py NAME [NAME ...]      exit 1 when any is broken (prints why)
Checks:
  - meta.json parses and has the fields the engine needs
  - offsets.bin is exactly (2^bb + 1) * 4 bytes, rises monotonically, ends at meta.records
  - fp-NN.bin sizes = 8 * records of that part (from meta.part_starts / records)
  - every shard in meta.shards has docs/<shard>.txt and .idx; .idx size = 4 * (docs + 1)
  - 64 random index records (range reads) point at a real shard and a doc number inside it
"""
import json, random, sys, urllib.request
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO = "mediawizards01/denwix-plag-index"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/v2/"


def rng(name, path, a, b):
    req = urllib.request.Request(URL + f"{name}/{path}", headers={"Range": f"bytes={a}-{b}", "User-Agent": "denwix-verify"})
    for t in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            import time; time.sleep(5 * (t + 1))
    raise RuntimeError(f"range read failed {path}")


def check(name):
    api = HfApi()
    try:
        files = {f.path[len(f"v2/{name}/"):]: f.size for f in api.list_repo_tree(REPO, path_in_repo=f"v2/{name}", recursive=True, repo_type="dataset") if hasattr(f, "size")}
    except Exception as e:  # noqa: BLE001
        return [f"folder missing ({str(e)[:60]})"]
    err = []
    try:
        m = json.load(open(hf_hub_download(REPO, f"v2/{name}/meta.json", repo_type="dataset", force_download=True)))
        for k in ("records", "parts", "part_starts", "bb", "shards"):  # spec/docs: older indexes lack them (engine defaults)
            if k not in m:
                err.append(f"meta.json lacks {k}")
    except Exception as e:  # noqa: BLE001
        return ["not built"] if "meta.json" not in files else [f"meta.json unreadable ({str(e)[:60]})"]
    if err:
        return err
    if not m["records"] or not m["shards"]:
        return ["empty index (0 records or no shards)"]
    nb = (1 << m["bb"]) + 1
    if files.get("offsets.bin") != nb * 4:
        return [f"offsets.bin size {files.get('offsets.bin')} != {nb * 4}"]
    off = np.fromfile(hf_hub_download(REPO, f"v2/{name}/offsets.bin", repo_type="dataset", force_download=True), "<u4").astype(np.int64)
    if len(off) != nb or off[0] != 0 or int(off[-1]) != m["records"] or (np.diff(off) < 0).any():
        err.append("offsets.bin not monotonic or does not end at records")
    starts = m["part_starts"] + [m["records"]]
    for p in range(m["parts"]):
        want = 8 * (starts[p + 1] - starts[p])
        if files.get(f"fp-{p:02d}.bin") != want:
            err.append(f"fp-{p:02d}.bin size {files.get(f'fp-{p:02d}.bin')} != {want}")
    ndocs = {}
    for s in m["shards"]:
        sd = f"{s:03d}"
        if f"docs/{sd}.txt" not in files or f"docs/{sd}.idx" not in files:
            err.append(f"docs {sd} missing"); continue
        ndocs[s] = files[f"docs/{sd}.idx"] // 4 - 1
    if err:
        return err
    rnd = random.Random()
    for _ in range(64):
        p = rnd.randrange(m["parts"])
        if starts[p + 1] == starts[p]:
            continue
        i = rnd.randrange(starts[p + 1] - starts[p])
        doc = int(np.frombuffer(rng(name, f"fp-{p:02d}.bin", i * 8, i * 8 + 7), "<u4")[1])
        shard, local = doc >> 20, doc & 0xFFFFF
        if shard not in ndocs or local >= ndocs[shard]:
            err.append(f"record {p}:{i} points at shard {shard} doc {local}, not in the docs"); break
    return err


if __name__ == "__main__":
    bad = 0
    for n in sys.argv[1:]:
        e = check(n)
        print(n, "OK" if not e else "BROKEN: " + "; ".join(e[:5]), flush=True)
        bad += bool(e)
    sys.exit(1 if bad else 0)
