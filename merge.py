"""Merge the staged shards of one language into the final index and publish it.

usage: python merge.py LANG [--local DIR] [--no-upload] [--force]

Safety: with no staged shards, or far fewer than the live index was built from, it stops
before writing anything (an empty staging folder once wiped the live pmc index). --force skips this.

Final layout in the dataset repo (v2/<lang>/):
  fp-NN.bin    records (uint32 key, uint32 docid) sorted by (bucket, key); part NN
               holds buckets NN*65536 .. NN*65536+65535
  offsets.bin  uint32[2^20 + 1] global record index where each bucket starts
  meta.json
"""
import os, sys, json, glob, time, shutil, argparse
import numpy as np
from huggingface_hub import HfApi, snapshot_download
from fp import K, W, BB, SPEC

REPO = os.environ.get("INDEX_REPO", "mediawizards01/denwix-plag-index")
PARTS, MAX_DF = 16, 50
REC = np.dtype([("fp", "<u8"), ("doc", "<u4")])
PER = (1 << BB) // PARTS



def retry(fn, *a, **k):
    """HF answers 429 when many commits land at once: wait and try again."""
    import time
    for i in range(15):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            if i == 14 or not any(s in str(e) for s in ("429", "Too Many", "rate", "502", "503", "504", "timed out")):
                raise
            print("HF busy, retry in", 60 * (i + 1), "s:", str(e)[:120], flush=True)
            time.sleep(60 * (i + 1))

PMC_KEEP = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang"); ap.add_argument("--local"); ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--force", action="store_true", help="publish even when staging has far fewer shards than live")
    a = ap.parse_args()
    api = HfApi()
    t0 = time.time()
    out = f"final/v2/{a.lang}"
    os.makedirs(out, exist_ok=True)
    # cirrus / mixed builds publish v2/<name>/source.json: kind, lang, source, url, host, docs, keep, keep_staging
    srcj = {}
    try:
        from huggingface_hub import hf_hub_download
        srcj = json.load(open(hf_hub_download(REPO, f"v2/{a.lang}/source.json", repo_type="dataset")))
    except Exception:  # noqa: BLE001
        pass
    src = a.local or "stage"
    shards = sorted({os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{a.local}/staging/{a.lang}/*/p00.bin")}) if a.local else \
        sorted({x.split("/")[2] for x in retry(api.list_repo_files, REPO, repo_type="dataset") if x.startswith(f"staging/{a.lang}/")})
    if not shards:
        raise SystemExit(f"no staged shards in staging/{a.lang}: nothing to merge, live index left as it is")
    if not a.force and not a.local:
        try:
            from huggingface_hub import hf_hub_download
            live = json.load(open(hf_hub_download(REPO, f"v2/{a.lang}/meta.json", repo_type="dataset", force_download=True)))
            n_live = len(live.get("shards") or []) if live.get("records") else 0
        except Exception:  # noqa: BLE001  (no live index yet)
            n_live = 0
        if n_live and len(shards) < 0.5 * n_live:
            raise SystemExit(f"staging/{a.lang} has {len(shards)} shards, live index was built from {n_live}: "
                             "refusing to replace it with a much smaller one (use --force to override)")
    keep_n = int(srcj.get("keep") or (PMC_KEEP if a.lang in ("pmc", "epmc") else 1))
    offsets = np.zeros((1 << BB) + 1, np.int64)
    total = dropped = 0
    for p in range(PARTS):
        if a.local:
            files = sorted(glob.glob(f"{a.local}/staging/{a.lang}/*/p{p:02d}.bin"))
        else:
            d = snapshot_download(REPO, repo_type="dataset", local_dir="stage",
                                  allow_patterns=[f"staging/{a.lang}/*/p{p:02d}.bin"])
            files = sorted(glob.glob(f"stage/staging/{a.lang}/*/p{p:02d}.bin"))
        # pmc: shards keep 1 fingerprint in 4; the merged index keeps 1 in PMC_KEEP so it fits a runner's memory
        # and uint32 offsets. The filter runs per file, before the part is put together.
        thin = (lambda r: r[((r["fp"] >> np.uint64(BB)) & np.uint64(0xFFFFFFFF)) % np.uint64(keep_n) == 0]) if keep_n > 1 else (lambda r: r)
        rec = np.concatenate([thin(np.fromfile(f, REC)) for f in files]) if files else np.empty(0, REC)
        bucket = rec["fp"] & np.uint64((1 << BB) - 1)
        key = (rec["fp"] >> np.uint64(BB)) & np.uint64(0xFFFFFFFF)
        sk = (bucket << np.uint64(32)) | key
        order = np.argsort(sk, kind="stable")
        rec, sk = rec[order], sk[order]
        cnt_sorted = np.unique(sk, return_counts=True)[1]  # documents per shingle (52-bit key)
        keep = np.repeat(cnt_sorted <= MAX_DF, cnt_sorted)
        dropped += int((~keep).sum())
        rec, sk = rec[keep], sk[keep]
        bucket = (sk >> np.uint64(32)).astype(np.int64)
        counts = np.bincount(bucket - p * PER, minlength=PER)
        offsets[p * PER + 1:(p + 1) * PER + 1] = total + np.cumsum(counts)
        o = np.empty((len(rec), 2), "<u4")
        o[:, 0] = (sk & np.uint64(0xFFFFFFFF)).astype("<u4")
        o[:, 1] = rec["doc"]
        fn = f"{out}/fp-{p:02d}.bin"
        o.tofile(fn)
        total += len(rec)
        del rec, o, bucket, keep, sk, order
        print(f"part {p:02d}: {len(files)} shards, total {total} {time.time()-t0:.0f}s", flush=True)
        if not a.no_upload:
            retry(api.upload_file, path_or_fileobj=fn, path_in_repo=f"v2/{a.lang}/fp-{p:02d}.bin", repo_id=REPO,
                            repo_type="dataset", commit_message=f"{a.lang} part {p:02d}")
            os.remove(fn)
            shutil.rmtree("stage", ignore_errors=True)
    # offsets[p*PER] was written by part p-1 (its last end), so the array is continuous
    if total >= 1 << 32:
        raise SystemExit("too many records for uint32 offsets")
    offsets.astype("<u4").tofile(f"{out}/offsets.bin")
    # oa-<lang> = OpenAlex abstracts (build_oa.py), pmc = PMC full-text articles (build_pmc.py):
    # each docs line is "title<TAB>url".
    oa = a.lang.startswith("oa-")
    pmc = a.lang in ("pmc", "epmc")
    meta = {"version": 2, "spec": SPEC, "lang": a.lang[3:] if oa else ("any" if pmc else a.lang),
            "kind": "oa" if oa else (a.lang if pmc else "wiki"),
            "docs": "title	url" if oa or pmc else "title",
            "source": "openalex abstracts (CC0)" if oa else (("Europe PMC preprints full text, commercial licences (EMBL-EBI)" if a.lang == "epmc" else "PubMed Central OA, commercial licences (NLM)") if pmc
                      else f"wikipedia-{a.lang} 20231101"), "k": K, "w": W, "bb": BB,
            "parts": PARTS, "records": int(total),
            "part_starts": [int(offsets[p * PER]) for p in range(PARTS)], "dropped_common": dropped, "max_df": MAX_DF,
            "shards": [int(s) for s in shards], "built": time.strftime("%Y-%m-%d"),
            "url": None if oa or pmc else f"https://{a.lang}.wikipedia.org/wiki/{{title}}"}
    meta.update({k: v for k, v in srcj.items() if k != "keep_staging"})
    if keep_n > 1:
        meta["keep"] = keep_n  # only fingerprints with key % keep == 0 are stored
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(meta, flush=True)
    if not a.no_upload:
        for f in ("offsets.bin", "meta.json"):
            retry(api.upload_file, path_or_fileobj=f"{out}/{f}", path_in_repo=f"v2/{a.lang}/{f}", repo_id=REPO,
                            repo_type="dataset", commit_message=f"{a.lang} {f}")
        if srcj.get("keep_staging"):  # mixed index: sources are added over time, every merge needs all shards
            return
        retry(api.delete_folder, path_in_repo=f"staging/{a.lang}", repo_id=REPO, repo_type="dataset",
                          commit_message=f"{a.lang}: drop staging")


if __name__ == "__main__":
    main()
