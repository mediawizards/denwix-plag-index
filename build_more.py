"""More open sources for the mixed index v2/x-<lang> (docs "title<TAB>url", 1 fingerprint in KEEP).

usage:
  python build_more.py gutenberg NAME SHARD FILE   FILE = data/en-00000-of-00052-....parquet in manu/project_gutenberg
                                                    (Project Gutenberg books, public domain; only fingerprints + link kept)
  python build_more.py se NAME SHARD SITE          SITE = academia.stackexchange.com (archive.org Stack Exchange dump, CC BY-SA)
options: --keep N (default 4), --no-upload, --max-docs N
"""
import argparse, html, os, re, subprocess, sys, time, urllib.request
import xml.etree.ElementTree as ET
from build_cirrus import stage

SE_ITEM = os.environ.get("SE_ITEM", "stackexchange_20260930")


def gutenberg(file):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("manu/project_gutenberg", file, repo_type="dataset", local_dir="raw")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=50, columns=["id", "text"]):
        for bid, text in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
            text = text or ""
            m = re.search(r"^Title:\s*(.+)$", text[:5000], re.M)
            title = (m.group(1).strip() if m else f"Gutenberg book {bid}")[:200]
            a = re.search(r"\*\*\* ?START OF [^\n]*\*\*\*", text)
            b = re.search(r"\*\*\* ?END OF [^\n]*\*\*\*", text)
            body = text[a.end() if a else 0: b.start() if b else len(text)]
            num = re.sub(r"\D", "", str(bid)) or str(bid)
            yield f"{title}\thttps://www.gutenberg.org/ebooks/{num}", body
    try:
        os.remove(path)
    except OSError:
        pass


TAG = re.compile(r"<[^>]+>")


def se(site):
    url = f"https://archive.org/download/{SE_ITEM}/{SE_ITEM}/{site}.7z"
    fn = f"raw/{site}.7z"
    os.makedirs("raw", exist_ok=True)
    for t in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DenwixPlagIndex/1.0"})
            with urllib.request.urlopen(req, timeout=600) as r, open(fn, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            break
        except Exception as e:  # noqa: BLE001
            print("download retry", t, e, flush=True)
            time.sleep(60 * (t + 1))
    else:
        raise SystemExit("download failed")
    p = subprocess.Popen(["7z", "e", "-so", fn, "Posts.xml"], stdout=subprocess.PIPE)
    titles = {}
    for _, el in ET.iterparse(p.stdout, events=("end",)):
        if el.tag != "row":
            continue
        a = el.attrib
        body = html.unescape(TAG.sub(" ", a.get("Body", "")))
        body = " ".join(body.split())
        pid, kind = a.get("Id"), a.get("PostTypeId")
        if kind == "1":
            titles[pid] = a.get("Title", "")
            line = f"{titles[pid]}\thttps://{site}/q/{pid}"
            body = titles[pid] + ". " + body
        elif kind == "2":
            line = f"{titles.get(a.get('ParentId'), site)} (answer)\thttps://{site}/a/{pid}"
        else:
            el.clear(); continue
        el.clear()
        if len(body.split()) >= 60:
            yield line, body
    p.wait()
    os.remove(fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["gutenberg", "se"]); ap.add_argument("name"); ap.add_argument("shard", type=int); ap.add_argument("arg")
    ap.add_argument("--keep", type=int, default=4); ap.add_argument("--no-upload", action="store_true"); ap.add_argument("--max-docs", type=int, default=0)
    a = ap.parse_args()
    items = gutenberg(a.arg) if a.kind == "gutenberg" else se(a.arg)
    stage(a.name, a.shard, items, not a.no_upload, a.max_docs, a.keep)


if __name__ == "__main__":
    main()
