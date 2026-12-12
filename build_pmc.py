"""Fingerprint full-text journal articles from the PMC Open Access dataset (NLM, AWS Open Data).

usage: python build_pmc.py SHARD_NO PREFIX [PREFIX ...] [--no-upload] [--max-docs N]

PREFIX = key prefix under s3://pmc-oa-opendata/metadata/ (e.g. PMC57 or PMC118). Each
article's metadata JSON is read; only articles whose licence allows commercial reuse
(CC0, CC BY, CC BY-SA, CC BY-ND) and that are not retracted are kept, then the plain
text (.txt) is fingerprinted. Output like build_oa.py, one index for all languages:
  v2/pmc/docs/<shard>.txt   "title<TAB>url" per line
  v2/pmc/docs/<shard>.idx   uint32 byte offsets
  staging/pmc/<shard>/pNN.bin  records (uint64 fp, uint32 docid)
Only one fingerprint in KEEP is stored (key % KEEP == 0) so the index stays ~10 GB;
merge.py writes "keep" into meta.json and the browser drops the others before lookup.

Only hashes, titles and links are stored, never article text. Source: NLM / PubMed Central.
"""
import os, sys, time, json, argparse, urllib.request, urllib.parse, re
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np
from fp import fingerprints, BB
from build_shard import retry, REC, PARTS

REPO = os.environ.get("INDEX_REPO", "mediawizards01/denwix-plag-index")
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
LICENCES = {"CC0", "CC BY", "CC BY-SA", "CC BY-ND"}
KEEP = 4
MIN_WORDS = 300
MAX_WORDS = 20000
UA = {"User-Agent": "denwix-plag-index-builder"}


def get(url, tries=6):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:
            err = e
        time.sleep(2 * (t + 1))
    print("give up", url, err, flush=True)
    return None


def keys(prefix):
    tok = None
    while True:
        q = {"list-type": "2", "prefix": "metadata/" + prefix, "max-keys": "1000"}
        if tok:
            q["continuation-token"] = tok
        x = get(BUCKET + "?" + urllib.parse.urlencode(q)).decode()
        for k in re.findall(r"<Key>(metadata/[^<]+\.json)</Key>", x):
            yield k
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return
        tok = m.group(1)


def fetch(key):
    """Metadata, then text when the licence allows. Returns (title, url, text) or None."""
    raw = get(BUCKET + key)
    if not raw:
        return None
    o = json.loads(raw)
    if o.get("license_code") not in LICENCES or o.get("is_retracted") or not o.get("is_pmc_openaccess"):
        return None
    tu = (o.get("text_url") or "").split("?")[0].replace("s3://pmc-oa-opendata/", BUCKET)
    if not tu:
        return None
    txt = get(tu)
    if not txt:
        return None
    title = " ".join(str(o.get("title") or o["pmcid"]).split())[:300].replace("\t", " ")
    url = "https://pmc.ncbi.nlm.nih.gov/articles/" + o["pmcid"] + "/"
    return title, url, txt.decode("utf-8", "replace")


def fp_one(item):
    title, url, text = item
    words = text.split()
    if len(words) < MIN_WORDS:
        return None
    f = np.unique(fingerprints(" ".join(words[:MAX_WORDS])))
    f = f[((f >> np.uint64(BB)) & np.uint64(0xFFFFFFFF)) % np.uint64(KEEP) == 0]
    return (title, url, f) if len(f) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=int); ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--no-upload", action="store_true"); ap.add_argument("--max-docs", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    sd = f"{a.shard:03d}"
    out, name = "out", "pmc"
    titles, fps, docs = [], [], []
    seen = 0
    allkeys = [k for p in a.prefixes for k in keys(p)]
    if a.max_docs:
        allkeys = allkeys[:a.max_docs]
    print(f"shard {sd}: {len(allkeys)} articles listed {time.time()-t0:.0f}s", flush=True)
    with ThreadPoolExecutor(48) as io, Pool(os.cpu_count() or 4) as cpu:
        got = (r for r in io.map(fetch, allkeys) if r)
        for r in cpu.imap(fp_one, got, chunksize=4):
            seen += 1
            if not r:
                continue
            local = len(titles)
            if local >= (1 << 20):
                raise SystemExit("shard has more than 2^20 docs")
            titles.append(r[0] + "\t" + r[1])
            fps.append(r[2])
            docs.append(np.full(len(r[2]), (a.shard << 20) | local, np.uint32))
            if len(titles) % 5000 == 0:
                print(f"licensed {seen} kept {len(titles)} {time.time()-t0:.0f}s", flush=True)
    if not titles:
        print(f"shard {sd}: nothing kept", flush=True)
        return
    os.makedirs(f"{out}/v2/{name}/docs", exist_ok=True)
    os.makedirs(f"{out}/staging/{name}/{sd}", exist_ok=True)
    fp = np.concatenate(fps); dc = np.concatenate(docs)
    part = ((fp & np.uint64((1 << BB) - 1)) >> np.uint64(BB - 4)).astype(np.int64)
    for p in range(PARTS):
        sel = part == p
        rec = np.empty(int(sel.sum()), REC)
        rec["fp"] = fp[sel]; rec["doc"] = dc[sel]
        rec.tofile(f"{out}/staging/{name}/{sd}/p{p:02d}.bin")
    open(f"{out}/v2/{name}/docs/{sd}.txt", "wb").write(("\n".join(titles) + "\n").encode("utf-8"))
    lens = np.array([len(t.encode("utf-8")) + 1 for t in titles], np.int64)
    np.concatenate([[0], np.cumsum(lens)]).astype("<u4").tofile(f"{out}/v2/{name}/docs/{sd}.idx")
    print(f"shard {sd} done: {len(allkeys)} listed, {seen} licensed, {len(titles)} kept, {len(fp)} fps {time.time()-t0:.0f}s", flush=True)
    if not a.no_upload:
        from huggingface_hub import HfApi
        api = HfApi()
        for attempt in range(6):
            try:
                retry(api.upload_folder, folder_path=out, repo_id=REPO, repo_type="dataset",
                      commit_message=f"pmc shard {sd}")
                break
            except Exception as e:
                print("upload retry", attempt, e, flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            raise SystemExit("upload failed")


if __name__ == "__main__":
    main()
