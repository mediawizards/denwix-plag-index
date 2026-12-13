"""News articles from Common Crawl's CC-NEWS crawl -> the open-web build areas v2/ccb-<lang> (published with the
Common Crawl pages as v2/cc-<lang> by promote.py, so the engine needs no new index).

Like build_cc.py: only fingerprints + "title<TAB>url" are kept, 1 fingerprint in KEEP, same prose filter and
adult/gambling/spam host filter. CC-NEWS is published as WARC (raw HTML), so the article text is the page's
<p> paragraphs. Language: the page's <html lang>, checked by the common-word guess (langlite.py).
Common Crawl Terms of Use: commoncrawl.org/terms-of-use (index built by fingerprints only, links back to the page).

usage: python build_ccnews.py YYYY/MM START COUNT SHARD [--step N] [--keep 4] [--no-upload]
  COUNT WARC files from crawl-data/CC-NEWS/YYYY/MM/warc.paths.gz (~1 GB each): START, START+N, ... (spread over the month).
"""
import argparse, gzip, html, re, shutil, urllib.request
from urllib.parse import urlsplit
from build_cirrus import stage
from build_cc import BAD, UA, BASE, fetch, prose
from langlite import guess

LANGS = ("en", "es", "de", "fr", "it", "ar")
P = re.compile(rb"<p(?:\s[^>]*)?>(.*?)</p>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")
TITLE = re.compile(rb"<title[^>]*>(.*?)</title>", re.S | re.I)
OG = re.compile(rb'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)', re.I)
HLANG = re.compile(rb"<html[^>]*\blang=[\"']?([a-zA-Z]{2})", re.I)


def warc(url):
    """Stream the WARC records of one gzipped WARC file: (headers dict, payload bytes)."""
    req = urllib.request.Request(BASE + url, headers=UA)
    with urllib.request.urlopen(req, timeout=600) as r, gzip.GzipFile(fileobj=r) as f:
        while True:
            line = f.readline()
            if not line:
                return
            if not line.startswith(b"WARC/"):
                continue
            h = {}
            while True:
                l = f.readline()
                if not l or l in (b"\r\n", b"\n"):
                    break
                k, _, v = l.decode("utf-8", "replace").partition(":")
                h[k.strip().lower()] = v.strip()
            body = f.read(int(h.get("content-length", "0") or 0))
            yield h, body


def text_of(s):
    return " ".join(html.unescape(TAG.sub(" ", s.decode("utf-8", "replace"))).split())


def article(body):
    head, _, page = body.partition(b"\r\n\r\n")
    if b"text/html" not in head[:2000].lower():
        return None
    paras = [text_of(m.group(1)) for m in P.finditer(page)]
    text = prose("\n".join(p for p in paras if p))
    if not text:
        return None
    m = OG.search(page) or TITLE.search(page)
    title = text_of(m.group(1))[:200] if m else ""
    hl = HLANG.search(page[:3000])
    lang = guess(text)
    if lang is None and hl and hl.group(1).decode().lower() in LANGS:
        lang = hl.group(1).decode().lower()
    return lang, title, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("month"); ap.add_argument("start", type=int); ap.add_argument("count", type=int); ap.add_argument("shard", type=int)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--keep", type=int, default=4); ap.add_argument("--no-upload", action="store_true")
    a = ap.parse_args()
    paths = gzip.decompress(fetch(f"crawl-data/CC-NEWS/{a.month}/warc.paths.gz")).decode().split()[a.start:a.start + a.count * a.step:a.step]
    per = {l: {} for l in LANGS}
    for i, p in enumerate(paths):
        n = 0
        try:
            for h, body in warc(p):
                if h.get("warc-type") != "response":
                    continue
                url = h.get("warc-target-uri", "")
                u = urlsplit(url)
                if not u.netloc or BAD.search(u.netloc) or BAD.search(u.path[:120]):
                    continue
                got = article(body)
                n += 1
                if not got or got[0] not in per or url in per[got[0]]:
                    continue
                lang, title, text = got
                per[lang][url] = (f"{title or (u.netloc + u.path)[:120]}\t{url}", text)
        except Exception as e:  # noqa: BLE001  (a broken download: keep what was read, go on)
            print("file failed", p[-50:], e, flush=True)
        print(i + 1, "/", len(paths), n, "pages", {l: len(d) for l, d in per.items()}, flush=True)
    for lang, d in per.items():
        if not d:
            continue
        shutil.rmtree("out", ignore_errors=True)
        stage(f"ccb-{lang}", a.shard, iter(d.values()), not a.no_upload, 0, a.keep)


if __name__ == "__main__":
    main()
