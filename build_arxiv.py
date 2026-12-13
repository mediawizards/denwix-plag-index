"""arXiv abstracts index from the arXiv OAI-PMH feed -> build areas v2/ab-arxiv (English) and v2/ab-arxiv-x
(es/de/fr/it/ar), published as v2/arxiv and v2/arxiv-x by promote.py.

arXiv's descriptive metadata (title, abstract, authors, ids) is CC0 1.0, commercial use allowed
(info.arxiv.org/help/api/tou.html). Only fingerprints + "title<TAB>https://arxiv.org/abs/<id>" are kept.
arXiv rules: one request every 3 seconds, one connection at a time (the workflow runs these jobs one by one).

usage: python build_arxiv.py FROM UNTIL SHARD_BASE [--max-pages N] [--no-upload]
  FROM/UNTIL = YYYY-MM-DD (OAI datestamps, i.e. new or changed records). Shards SHARD_BASE, SHARD_BASE+1, ...
  get CHUNK documents each (a shard holds at most 2^20).
"""
import argparse, shutil, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from build_cirrus import stage
from langlite import guess

OAI = "https://oaipmh.arxiv.org/oai"
NS = {"o": "http://www.openarchives.org/OAI/2.0/", "a": "http://arxiv.org/OAI/arXiv/"}
UA = {"User-Agent": "DenwixPlagIndex/1.0 (plagiarism checker index; fingerprints and links only)"}
GAP = 3.2  # seconds between requests (arXiv asks for at least 3)
CHUNK = 400_000
_last = [0.0]


def get(params):
    url = OAI + "?" + urllib.parse.urlencode(params)
    for t in range(10):
        wait = _last[0] + GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            ra = e.headers.get("Retry-After") if e.headers else None
            pause = int(ra) if ra and ra.isdigit() else 30 * (t + 1)
            print("HTTP", e.code, "wait", pause, flush=True)
            time.sleep(pause)
        except Exception as e:  # noqa: BLE001
            print("retry", t, e, flush=True)
            time.sleep(30 * (t + 1))
    raise SystemExit("arXiv OAI keeps failing")


def harvest(frm, until, max_pages):
    params = {"verb": "ListRecords", "metadataPrefix": "arXiv", "from": frm, "until": until}
    page = 0
    while True:
        root = ET.fromstring(get(params))
        err = root.find("o:error", NS)
        if err is not None:
            if err.get("code") == "noRecordsMatch":
                return
            raise SystemExit(f"OAI error {err.get('code')}: {err.text}")
        lr = root.find("o:ListRecords", NS)
        for rec in lr.findall("o:record", NS):
            if rec.find("o:header", NS).get("status") == "deleted":
                continue
            m = rec.find("o:metadata/a:arXiv", NS)
            if m is None:
                continue
            aid = (m.findtext("a:id", "", NS) or "").strip()
            title = " ".join((m.findtext("a:title", "", NS) or "").split())
            abstract = " ".join((m.findtext("a:abstract", "", NS) or "").split())
            if aid and abstract:
                yield aid, title, abstract
        page += 1
        tok = lr.find("o:resumptionToken", NS)
        print(f"page {page}", (tok.get("completeListSize") if tok is not None else ""), flush=True)
        if tok is None or not (tok.text or "").strip() or (max_pages and page >= max_pages):
            return
        params = {"verb": "ListRecords", "resumptionToken": tok.text.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frm"); ap.add_argument("until"); ap.add_argument("shard_base", type=int)
    ap.add_argument("--max-pages", type=int, default=0); ap.add_argument("--no-upload", action="store_true")
    a = ap.parse_args()
    buf = {"ab-arxiv": [], "ab-arxiv-x": []}
    used = {"ab-arxiv": 0, "ab-arxiv-x": 0}
    seen, skipped = set(), 0

    def flush(name):
        if not buf[name]:
            return
        if used[name] >= 8:
            raise SystemExit("more than 8 shards in one job: use a shorter date range")
        shutil.rmtree("out", ignore_errors=True)
        stage(name, a.shard_base + used[name], iter(buf[name]), not a.no_upload, 0, 1)
        used[name] += 1
        buf[name] = []

    for aid, title, abstract in harvest(a.frm, a.until, a.max_pages):
        if aid in seen:
            continue
        seen.add(aid)
        text = f"{title}. {abstract}"
        if len(abstract.split()) < 40:
            skipped += 1; continue
        lang = guess(abstract)
        if lang is None:
            skipped += 1; continue
        name = "ab-arxiv" if lang == "en" else "ab-arxiv-x"
        buf[name].append((f"{title}\thttps://arxiv.org/abs/{aid}", text))
        if len(buf[name]) >= CHUNK:
            flush(name)
    for n in buf:
        flush(n)
    print(f"done {a.frm}..{a.until}: {len(seen)} records, skipped {skipped} (short / other language), shards {used}", flush=True)


if __name__ == "__main__":
    main()
