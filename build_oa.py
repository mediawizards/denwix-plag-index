"""Fingerprint a slice of the OpenAlex works snapshot (abstracts) and stage it on Hugging Face.

usage: python build_oa.py SHARD_NO FILE [FILE ...] [--no-upload] [--max-records N] [--local-jsonl]

FILE = path inside s3://openalex (e.g. data/jsonl/works/updated_date=2026-10-12/part_0067.gz),
streamed over plain HTTPS from the public bucket (no account, nothing kept on disk).

Kept: works whose abstract is in one of LANGS, of a scholarly TYPE, with at least
MIN_WORDS words; English ones only with MIN_CITED_EN citations or more (there are
too many English abstracts to hold them all). Per language, like build_shard.py:
  v2/oa-<lang>/docs/<shard>.txt   "title<TAB>url" per line, local doc number = line number
  v2/oa-<lang>/docs/<shard>.idx   uint32 byte offsets into the .txt (n + 1 entries)
  staging/oa-<lang>/<shard>/pNN.bin  records (uint64 fp, uint32 docid)
docid = shard << 20 | local doc number.

OpenAlex data is CC0. Only hashes, titles and links are stored, never an abstract.
"""
import os, sys, gzip, time, argparse, urllib.request
import numpy as np
from fp import fingerprints, BB
from build_shard import retry, REC, PARTS

try:
    import orjson as _json
    loads = _json.loads
except ImportError:  # local tests without orjson
    import json
    loads = json.loads

REPO = os.environ.get("INDEX_REPO", "mediawizards01/denwix-plag-index")
BUCKET = "https://openalex.s3.amazonaws.com/"
LANGS = ("en", "es", "de", "fr", "it", "ar")
TYPES = {"article", "review", "book", "book-chapter", "dissertation", "preprint", "report", "conference-paper"}
MIN_WORDS = 40
MIN_CITED_EN = 10


def abstract(inv):
    """Rebuild the abstract from OpenAlex's inverted index {word: [positions]}."""
    at = {}
    for w, ps in inv.items():
        for p in ps:
            at[p] = w
    return " ".join(at[p] for p in sorted(at))


def records(src, local):
    if local:
        f = open(src, "rb")
    else:
        req = urllib.request.Request(BUCKET + src, headers={"User-Agent": "denwix-plag-index-builder"})
        f = gzip.GzipFile(fileobj=urllib.request.urlopen(req, timeout=120))
    with f:
        for line in f:
            # Most works have no abstract: skip those before parsing the whole record.
            if b'"abstract_inverted_index": null' in line or b'"abstract_inverted_index":null' in line:
                continue
            try:
                yield loads(line)
            except ValueError:
                if not local:  # local test files are cut mid-record; the real stream is whole
                    raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=int); ap.add_argument("files", nargs="+")
    ap.add_argument("--no-upload", action="store_true"); ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--local-jsonl", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    sd = f"{a.shard:03d}"
    out = "out"
    per = {l: {"titles": [], "fps": [], "docs": []} for l in LANGS}
    seen = kept = 0
    for src in a.files:
        for o in records(src, a.local_jsonl):
            seen += 1
            if a.max_records and seen > a.max_records:
                break
            lang = o.get("language")
            inv = o.get("abstract_inverted_index")
            if lang not in per or not inv or o.get("type") not in TYPES:
                continue
            if lang == "en" and (o.get("cited_by_count") or 0) < MIN_CITED_EN:
                continue
            text = abstract(inv)
            if len(text.split()) < MIN_WORDS:
                continue
            f = np.unique(fingerprints(text))
            if not len(f):
                continue
            b = per[lang]
            local = len(b["titles"])
            if local >= (1 << 20):
                raise SystemExit(f"{lang}: shard has more than 2^20 docs")
            title = " ".join(str(o.get("title") or o.get("display_name") or "").split())[:300]
            url = o.get("doi") or o.get("id") or ""
            b["titles"].append(title.replace("\t", " ") + "\t" + url)
            b["fps"].append(f)
            b["docs"].append(np.full(len(f), (a.shard << 20) | local, np.uint32))
            kept += 1
            if kept % 20000 == 0:
                print(f"seen {seen} kept {kept} {time.time()-t0:.0f}s", flush=True)
        print(f"{src}: seen {seen} kept {kept} {time.time()-t0:.0f}s", flush=True)

    for lang, b in per.items():
        if not b["titles"]:
            continue
        name = "oa-" + lang
        os.makedirs(f"{out}/v2/{name}/docs", exist_ok=True)
        os.makedirs(f"{out}/staging/{name}/{sd}", exist_ok=True)
        fp = np.concatenate(b["fps"])
        dc = np.concatenate(b["docs"])
        part = ((fp & np.uint64((1 << BB) - 1)) >> np.uint64(BB - 4)).astype(np.int64)
        for p in range(PARTS):
            sel = part == p
            rec = np.empty(int(sel.sum()), REC)
            rec["fp"] = fp[sel]; rec["doc"] = dc[sel]
            rec.tofile(f"{out}/staging/{name}/{sd}/p{p:02d}.bin")
        blob = ("\n".join(b["titles"]) + "\n").encode("utf-8")
        open(f"{out}/v2/{name}/docs/{sd}.txt", "wb").write(blob)
        lens = np.array([len(t.encode("utf-8")) + 1 for t in b["titles"]], np.int64)
        np.concatenate([[0], np.cumsum(lens)]).astype("<u4").tofile(f"{out}/v2/{name}/docs/{sd}.idx")
        print(f"{name} shard {sd}: {len(b['titles'])} docs, {len(fp)} fingerprints", flush=True)

    print(f"shard {sd} done: seen {seen} kept {kept} {time.time()-t0:.0f}s", flush=True)
    if not a.no_upload and kept:
        from huggingface_hub import HfApi
        api = HfApi()
        for attempt in range(6):
            try:
                retry(api.upload_folder, folder_path=out, repo_id=REPO, repo_type="dataset",
                      commit_message=f"openalex shard {sd}")
                break
            except Exception as e:  # concurrent commits from other jobs: back off and retry
                print("upload retry", attempt, e, flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            raise SystemExit("upload failed")


if __name__ == "__main__":
    main()
