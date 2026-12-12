"""Fingerprinting spec v3 for the Denwix plagiarism index.

The browser port (assets/js/plag-fp.js on denwix.com) MUST reproduce this exactly:
  1. NFKC, then words = runs of Unicode letters, digits, marks (M) and format
     characters (Cf), so a zero-width space or soft hyphen inside a word cannot
     split it.
  2. Per word: Cyrillic/Greek look-alike letters become Latin (only in a word
     that also has Latin letters, or whose Cyrillic/Greek letters are ALL
     look-alikes), then lowercase, drop marks, format characters and the Arabic
     tatweel (U+0640), fold Arabic letter variants (alef forms -> alef, alef
     maqsura and Persian yeh -> yeh, teh marbuta -> heh, Persian kaf -> kaf)
     and Eastern digits to ASCII, then re-split into runs of letters/digits.
  3. word hash = FNV-1a 64 over the word's UTF-8 bytes.
  4. shingle hash: h = h*P + w (mod 2^64) over K words, then the splitmix64 mix.
  5. winnowing: window W, keep the minimum (rightmost on ties), unique positions.
Index key: bucket = fp & (2^BB - 1), key = (fp >> BB) & 0xffffffff. (Low bits: winnowing
keeps window minimums, so the HIGH bits of kept hashes are skewed toward 0.)

Spec v2 (indexes built before) had no Cf joining, no look-alike swap and no Arabic
fold; merge.py writes "spec": SPEC into meta.json so the browser knows which it reads.
"""
import unicodedata
import numpy as np
import regex

SPEC = 3
K = 5           # words per shingle
W = 4           # winnowing window
BB = 20         # bucket bits
P = np.uint64(1099511628211)
MASK = (1 << 64) - 1
_TOK = regex.compile(r"[\p{L}\p{N}]+")
_SCAN = regex.compile(r"[\p{L}\p{N}\p{M}\p{Cf}]+")
_PLAIN = regex.compile(r"^[\p{L}\p{N}]+$")
_DROP = regex.compile("[\\p{M}\\p{Cf}" + chr(0x640) + "]+")
_LATIN = regex.compile("[A-Za-z" + chr(0xC0) + "-" + chr(0x24F) + "]")
_FOREIGN = regex.compile("[" + chr(0x370) + "-" + chr(0x3FF) + chr(0x400) + "-" + chr(0x52F) + "]")
_LOOK = {chr(c): l for c, l in [
    (0x410, "A"), (0x412, "B"), (0x415, "E"), (0x41A, "K"), (0x41C, "M"), (0x41D, "H"), (0x41E, "O"),
    (0x420, "P"), (0x421, "C"), (0x422, "T"), (0x423, "Y"), (0x425, "X"), (0x405, "S"), (0x406, "I"),
    (0x408, "J"), (0x51A, "Q"), (0x51C, "W"), (0x4AE, "Y"),
    (0x430, "a"), (0x435, "e"), (0x43E, "o"), (0x440, "p"), (0x441, "c"), (0x443, "y"), (0x445, "x"),
    (0x455, "s"), (0x456, "i"), (0x458, "j"), (0x501, "d"), (0x4BB, "h"), (0x4CF, "l"), (0x51B, "q"),
    (0x51D, "w"), (0x4AF, "y"),
    (0x391, "A"), (0x392, "B"), (0x395, "E"), (0x396, "Z"), (0x397, "H"), (0x399, "I"), (0x39A, "K"),
    (0x39C, "M"), (0x39D, "N"), (0x39F, "O"), (0x3A1, "P"), (0x3A4, "T"), (0x3A5, "Y"), (0x3A7, "X"),
    (0x3B1, "a"), (0x3BF, "o"), (0x3C1, "p"), (0x3B9, "i"), (0x3BD, "v"), (0x3C5, "u"), (0x3BA, "k"),
    (0x3C7, "x"),
]}
_AR = {chr(a): chr(b) for a, b in [(0x623, 0x627), (0x625, 0x627), (0x622, 0x627), (0x671, 0x627),
                                    (0x649, 0x64A), (0x6CC, 0x64A), (0x629, 0x647), (0x6A9, 0x643)]}
for _d in range(10):
    _AR[chr(0x660 + _d)] = str(_d)
    _AR[chr(0x6F0 + _d)] = str(_d)
_AR_T = str.maketrans(_AR)
_wcache = {}


def _unlook(word):
    foreign = _FOREIGN.findall(word)
    if not foreign:
        return word
    if not _LATIN.search(word) and not all(c in _LOOK for c in foreign):
        return word
    return "".join(_LOOK.get(c, c) for c in word)


def _split(low):
    if not low:
        return []
    return [low] if _PLAIN.match(low) else _TOK.findall(low)


def tokens(text):
    out = []
    for raw in _SCAN.findall(unicodedata.normalize("NFKC", text)):
        if raw.isascii():
            out.extend(_split(raw.lower()))
            continue
        low = _DROP.sub("", _unlook(raw).lower())
        out.extend(_split(low.translate(_AR_T)))
    return out


def word_hash(w):
    h = _wcache.get(w)
    if h is None:
        h = 0xCBF29CE484222325
        for b in w.encode("utf-8"):
            h = ((h ^ b) * 0x100000001B3) & MASK
        if len(_wcache) < 4_000_000:
            _wcache[w] = h
    return h


def _mix(z):
    z = z ^ (z >> np.uint64(30))
    z = z * np.uint64(0xBF58476D1CE4E5B9)
    z = z ^ (z >> np.uint64(27))
    z = z * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def fingerprints(text, return_pos=False):
    toks = tokens(text)
    n = len(toks)
    empty = np.empty(0, np.uint64)
    if n < K:
        return (empty, np.empty(0, np.int64)) if return_pos else empty
    wh = np.fromiter((word_hash(t) for t in toks), np.uint64, n)
    m = n - K + 1
    h = np.zeros(m, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(K):
            h = h * P + wh[j:j + m]
        h = _mix(h)
    if m <= W:
        pos = np.array([m - 1 - int(np.argmin(h[::-1]))])
    else:
        win = np.lib.stride_tricks.sliding_window_view(h, W)
        r = W - 1 - np.argmin(win[:, ::-1], axis=1)
        pos = np.unique(np.arange(len(win)) + r)
    fp = h[pos]
    return (fp, pos) if return_pos else fp
