"""Tiny language guess for our six languages (no model, no licence question): Arabic by script,
the rest by counting very common words. Returns None when the text is not clearly one of them."""
import re

STOP = {
    "en": "the of and to in is that for with as are this on by be from we which an it at or not have has these can our".split(),
    "es": "el la de que y en los las del se por un una para con es como su al lo más pero sus le ya o este entre".split(),
    "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an werden aus".split(),
    "fr": "le la les de des et en un une du est que pour dans qui sur au par pas avec ce sont plus ou ne se".split(),
    "it": "il la di che e in un una per del della è non sono con si le dei delle gli al da come anche più nel".split(),
}
SETS = {k: set(v) for k, v in STOP.items()}
WORD = re.compile(r"[^\W\d_]+", re.U)
ARABIC = re.compile(r"[؀-ۿ]")


def guess(text, sample=4000):
    t = text[:sample]
    letters = sum(c.isalpha() for c in t)
    if letters and len(ARABIC.findall(t)) > 0.5 * letters:
        return "ar"
    words = [w.lower() for w in WORD.findall(t)]
    if len(words) < 20:
        return None
    score = {k: sum(w in s for w in words) for k, s in SETS.items()}
    best = max(score, key=score.get)
    # clearly that language: common words make up a real share, and it beats the runner-up
    second = sorted(score.values())[-2]
    if score[best] < 0.12 * len(words) or score[best] < 1.5 * second:
        return None
    return best
