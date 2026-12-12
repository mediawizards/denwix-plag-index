"""Fingerprint one chunk of an official Wikimedia CirrusSearch dump and stage it on Hugging Face.

Source: https://dumps.wikimedia.org/other/cirrus_search_index/<date>/index_name=<wiki>_content/  (weekly, CC BY-SA)
Works for any Wikimedia project: enwiki (Wikipedia), enwikisource, enwikibooks, enwikinews ...
Each chunk is streamed (bz2 -> JSON lines), never stored whole.

usage: python build_cirrus.py NAME SHARD URL [--no-upload] [--max-docs N]
Writes the same layout as build_shard.py, under v2/NAME/ and staging/NAME/.
"""
import argparse, bz2, json, os, sys, time, urllib.request
import numpy as np
from fp import fingerprints, BB
from build_shard import retry, REPO, PARTS, REC

UA = {"User-Agent": "DenwixPlagIndex/1.0 (plagiarism checker index build; github.com/mediawizards)"}


def docs(url):
    """Yield (title, text) of main-namespace pages, streaming the bz2 file."""
    for attempt in range(6):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300)
            break
        except Exception as e:  # noqa: BLE001
            print("download retry", attempt, e, flush=True)
            time.sleep(60 * (attempt + 1))
    else:
        raise SystemExit("download failed")
    d = bz2.BZ2Decompressor()
    buf = b""
    while True:
        block = r.read(1 << 20)
        if not block:
            break
        buf += d.decompress(block)
        lines = buf.split(b"\n")
        buf = lines.pop()
        for line in lines:
            if not line.startswith(b'{"page_id"') and b'"title"' not in line[:400]:
                continue
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if o.get("namespace", 0) != 0 or not o.get("text"):
                continue
            yield o.get("title") or "", o["text"]
        if d.eof:  # multi-stream bz2: start a new decompressor on the rest
            rest = d.unused_data
            d = bz2.BZ2Decompressor()
            if rest:
                buf += d.decompress(rest)


def stage(name, shard, items, upload=True, max_docs=0, keep=1):
    """items: (docs line, text). Writes v2/NAME/docs/<shard>.txt|.idx + staging/NAME/<shard>/pNN.bin, uploads."""
    t0 = time.time()
    out, sd = "out", f"{shard:03d}"
    os.makedirs(f"{out}/v2/{name}/docs", exist_ok=True)
    os.makedirs(f"{out}/staging/{name}/{sd}", exist_ok=True)
    titles, fps, dcs = [], [], []
    for line, text in items:
        if max_docs and len(titles) >= max_docs:
            break
        local = len(titles)
        if local >= (1 << 20):
            raise SystemExit("shard has more than 2^20 docs")
        f = np.unique(fingerprints(text))
        if keep > 1:  # store 1 fingerprint in KEEP (same rule as merge.py / the engine's meta.keep)
            f = f[((f >> np.uint64(BB)) & np.uint64(0xFFFFFFFF)) % np.uint64(keep) == 0]
        titles.append(line.replace("\n", " "))
        if len(f):
            fps.append(f); dcs.append(np.full(len(f), (shard << 20) | local, np.uint32))
        if local % 5000 == 0:
            print(f"{local} docs {time.time()-t0:.0f}s", flush=True)
    fp = np.concatenate(fps) if fps else np.empty(0, np.uint64)
    dc = np.concatenate(dcs) if dcs else np.empty(0, np.uint32)
    part = ((fp & np.uint64((1 << BB) - 1)) >> np.uint64(BB - 4)).astype(np.int64)
    for p in range(PARTS):
        sel = part == p
        rec = np.empty(int(sel.sum()), REC)
        rec["fp"] = fp[sel]; rec["doc"] = dc[sel]
        rec.tofile(f"{out}/staging/{name}/{sd}/p{p:02d}.bin")
    open(f"{out}/v2/{name}/docs/{sd}.txt", "wb").write(("\n".join(titles) + "\n").encode("utf-8"))
    lens = np.array([len(t.encode("utf-8")) + 1 for t in titles], np.int64)
    np.concatenate([[0], np.cumsum(lens)]).astype("<u4").tofile(f"{out}/v2/{name}/docs/{sd}.idx")
    print(f"shard {sd}: {len(titles)} docs, {len(fp)} fingerprints, {time.time()-t0:.0f}s", flush=True)
    if upload:
        from huggingface_hub import HfApi
        retry(HfApi().upload_folder, folder_path=out, repo_id=REPO, repo_type="dataset", commit_message=f"{name} shard {sd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("shard", type=int); ap.add_argument("url")
    ap.add_argument("--no-upload", action="store_true"); ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--tab", default="", help="site host: docs lines become 'title<TAB>https://host/wiki/Title' (mixed x- index)")
    ap.add_argument("--offset", type=int, default=0, help="first shard number (several sources in one index)")
    ap.add_argument("--keep", type=int, default=1)
    a = ap.parse_args()
    import urllib.parse
    line = (lambda t: t + "\t" + f"https://{a.tab}/wiki/" + urllib.parse.quote(t.replace(" ", "_"))) if a.tab else (lambda t: t)
    stage(a.name, a.offset + a.shard, ((line(t), x) for t, x in docs(a.url)), not a.no_upload, a.max_docs, a.keep)


if __name__ == "__main__":
    main()
