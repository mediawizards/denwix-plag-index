"""Open-web index from Common Crawl WET files (plain text of crawled pages) -> v2/ccb-<lang>/ (build area), published as v2/cc-<lang> by promote.py.

Only fingerprints + "title<TAB>url" are kept (like a search engine index), 1 fingerprint in KEEP.
Pages: first identified language is one of ours, >= 150 words, prose-like lines, no adult/gambling/spam hosts,
one page per URL. Each job reads COUNT WET files (~68 MB each) and writes one shard per language.

usage: python build_cc.py CRAWL START COUNT SHARD [--keep 4] [--no-upload]
"""
import argparse, gzip, os, re, shutil, time, urllib.request
from urllib.parse import urlsplit
from build_cirrus import stage

BASE = "https://data.commoncrawl.org/"
LANG3 = {"eng": "en", "spa": "es", "deu": "de", "fra": "fr", "ita": "it", "ara": "ar"}
BAD = re.compile(r"porn|xxx|sex|adult|escort|casino|betting|bet365|slot|hentai|nude|cam(s|girl)|viagra|cialis|loan|torrent|crack|keygen|replica", re.I)
MAX_SECONDS = 285 * 60  # the job is killed at 340 min and would lose everything: stop reading, save what is there
UA = {"User-Agent": "DenwixPlagIndex/1.0 (plagiarism checker; fingerprints only)"}


def fetch(path):
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + path, headers=UA), timeout=300) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001  (503 = slow down)
            print("retry", t, path[-40:], e, flush=True)
            time.sleep(30 * (t + 1))
    return None


def prose(text):
    lines = [l for l in text.split("\n") if l.strip()]
    if not lines:
        return ""
    good = [l for l in lines if len(l.split()) >= 8 and l.rstrip()[-1:] in ".!?؟:;\"”»)"]
    body = " ".join(good)
    return body if len(body.split()) >= 150 and len(good) >= 0.3 * len(lines) else ""


def records(raw):
    data = gzip.decompress(raw).decode("utf-8", "replace")
    for rec in data.split("WARC/1.0\r\n")[1:]:
        head, _, body = rec.partition("\r\n\r\n")
        if "WARC-Type: conversion" not in head:
            continue
        h = dict(l.split(": ", 1) for l in head.split("\r\n") if ": " in l)
        yield h.get("WARC-Target-URI", ""), h.get("WARC-Identified-Content-Language", ""), body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crawl"); ap.add_argument("start", type=int); ap.add_argument("count", type=int); ap.add_argument("shard", type=int)
    ap.add_argument("--keep", type=int, default=4); ap.add_argument("--no-upload", action="store_true")
    a = ap.parse_args()
    paths = gzip.decompress(fetch(f"crawl-data/{a.crawl}/wet.paths.gz")).decode().split()[a.start:a.start + a.count]
    per = {l: {} for l in LANG3.values()}
    started = time.time()
    for i, p in enumerate(paths):
        if time.time() - started > MAX_SECONDS:
            print(f"time limit: saving {i} of {len(paths)} files", flush=True)
            break
        raw = fetch(p)
        if not raw:
            continue
        for url, langs, body in records(raw):
            lang = LANG3.get(langs.split(",")[0])
            if not lang or url in per[lang]:
                continue
            u = urlsplit(url)
            if BAD.search(u.netloc) or BAD.search(u.path[:120]):
                continue
            text = prose(body)
            if text:
                title = (u.netloc + u.path)[:120]
                per[lang][url] = (f"{title}\t{url}", text)
        print(i + 1, "/", len(paths), {l: len(d) for l, d in per.items()}, flush=True)
    for lang, d in per.items():
        if not d:
            continue
        shutil.rmtree("out", ignore_errors=True)
        stage(f"ccb-{lang}", a.shard, iter(d.values()), not a.no_upload, 0, a.keep)


if __name__ == "__main__":
    main()
