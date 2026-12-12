"""Fingerprint Europe PMC preprint full texts (EMBL-EBI FTP, preprints/*.xml.gz).

usage: python build_epmc.py SHARD_NO FILE_NAME [--no-upload] [--max-docs N]

FILE_NAME = one file of https://ftp.ebi.ac.uk/pub/databases/pmc/preprints/ (e.g. PPR7001_PPR208218.xml.gz).
The file is streamed (never stored whole). Only preprints whose licence allows commercial reuse
(CC0, CC BY, CC BY-SA, CC BY-ND; no NC) are kept; the body text (no reference list) is fingerprinted.
Output like build_pmc.py, one index for all languages:
  v2/epmc/docs/<shard>.txt   "title<TAB>url" per line (url = europepmc.org/article/PPR/<id>)
  v2/epmc/docs/<shard>.idx   uint32 byte offsets
  staging/epmc/<shard>/pNN.bin  records (uint64 fp, uint32 docid)
One fingerprint in KEEP is stored (same rule as the PMC index, so the browser's filter is the same).

Only hashes, titles and links are stored, never article text. Source: Europe PMC (EMBL-EBI).
"""
import os, sys, time, re, zlib, argparse, urllib.request, html
from multiprocessing import Pool
import numpy as np
from fp import fingerprints, BB
from build_shard import retry, REC, PARTS

REPO = os.environ.get("INDEX_REPO", "mediawizards01/denwix-plag-index")
FTP = "https://ftp.ebi.ac.uk/pub/databases/pmc/preprints/"
KEEP = 8
MIN_WORDS = 300
MAX_WORDS = 20000
OK_LICENCE = re.compile(r"creativecommons\.org/(?:licenses/(?:by|by-sa|by-nd)/|publicdomain/zero/)", re.I)
UA = {"User-Agent": "denwix-plag-index-builder"}


def articles(name):
    """Yield the XML of each <article> in the gzipped file, streaming."""
    req = urllib.request.Request(FTP + name, headers=UA)
    for t in range(10):  # the EBI server refuses connections when several jobs start at once
        try:
            r = urllib.request.urlopen(req, timeout=120)
            break
        except Exception as e:
            print("connect retry", t, e, flush=True)
            time.sleep(30 * (t + 1))
    else:
        raise SystemExit("cannot reach " + FTP + name)
    with r:
        z = zlib.decompressobj(31)
        buf = ""
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            buf += z.decompress(chunk).decode("utf-8", "replace")
            while True:
                a = buf.find("<article ")
                b = buf.find("</article>", a + 1) if a >= 0 else -1
                if b < 0:
                    if a > 0:
                        buf = buf[a:]
                    break
                yield buf[a:b + 10]
                buf = buf[b + 10:]


def text_of(xml):
    xml = re.sub(r"<(xref|table-wrap|fig|disp-formula|inline-formula|ref-list|supplementary-material)\b.*?</\1>", " ", xml, flags=re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", xml)).split())


def parse(xml):
    """(title, url, text) when the licence allows commercial reuse, else None."""
    head, _, rest = xml.partition("<body")
    lic = re.search(r"<license\b.*?</license>|<license\b[^>]*/>", head, re.S)
    if not lic or not OK_LICENCE.search(lic.group(0)) or re.search(r"/by-nc", lic.group(0)):
        return None
    ppr = re.search(r'<article-id pub-id-type="archive">(PPR\d+)</article-id>', head)
    if not ppr or not rest:
        return None
    t = re.search(r"<article-title>(.*?)</article-title>", head, re.S)
    title = (text_of(t.group(1)) if t else ppr.group(1))[:300].replace("\t", " ") or ppr.group(1)
    body = rest.split("</body>", 1)[0]
    return title, "https://europepmc.org/article/PPR/" + ppr.group(1), text_of("<x" + body)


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
    ap.add_argument("shard", type=int); ap.add_argument("file")
    ap.add_argument("--no-upload", action="store_true"); ap.add_argument("--max-docs", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    sd = f"{a.shard:03d}"
    out, name = "out", "epmc"
    titles, fps, docs = [], [], []
    seen = licensed = 0

    def items():
        nonlocal seen, licensed
        for x in articles(a.file):
            seen += 1
            r = parse(x)
            if r:
                licensed += 1
                yield r
            if a.max_docs and seen >= a.max_docs:
                return

    with Pool(os.cpu_count() or 4) as cpu:
        for r in cpu.imap(fp_one, items(), chunksize=4):
            if not r:
                continue
            local = len(titles)
            titles.append(r[0] + "\t" + r[1])
            fps.append(r[2])
            docs.append(np.full(len(r[2]), (a.shard << 20) | local, np.uint32))
            if len(titles) % 2000 == 0:
                print(f"seen {seen} licensed {licensed} kept {len(titles)} {time.time()-t0:.0f}s", flush=True)
    if not titles:
        print(f"shard {sd}: nothing kept ({seen} seen)", flush=True)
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
    print(f"shard {sd} done: {seen} seen, {licensed} licensed, {len(titles)} kept, {len(fp)} fps {time.time()-t0:.0f}s", flush=True)
    if not a.no_upload:
        from huggingface_hub import HfApi
        api = HfApi()
        for attempt in range(6):
            try:
                retry(api.upload_folder, folder_path=out, repo_id=REPO, repo_type="dataset",
                      commit_message=f"epmc shard {sd}")
                break
            except Exception as e:
                print("upload retry", attempt, e, flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            raise SystemExit("upload failed")


if __name__ == "__main__":
    main()
