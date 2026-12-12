"""Build the AI-detection training set: paired human / AI texts on the same topics.

human: Wikipedia article sections (revision from before 2022-06, so no LLM text), 6 languages.
ai:    Gemini (free tier), or with GEN=cf the free Cloudflare Workers AI models (Llama, Mistral, Qwen, Gemma)
       through the dev worker's /gen (CF_MAX texts per run, so the shared 10k-neuron daily quota stays free), writing on the same title in several styles, plus Gemini rewriting
       the human section in its own words (the hardest case: AI paraphrase of a human text).
out:   data.jsonl  {"lang","title","label":0|1,"kind","text"}   (appends; resumable)
usage: python gen.py PER_LANG
"""
import json, os, random, re, sys, time, urllib.parse, urllib.request

LANGS = os.environ.get("LANGS", "en,es,de,fr,it,ar").split(",")
NAMES = {"en": "English", "es": "Spanish", "de": "German", "fr": "French", "it": "Italian", "ar": "Arabic"}
STYLES = ["a short encyclopedic overview", "a blog post", "a student essay paragraph", "a news-style explainer",
          "an informal forum answer", "a section of a school report"]
MODELS = ["gemini-3.1-flash-lite", "gemini-3-flash-preview", "gemini-flash-latest"]
GEN = os.environ.get("GEN", "gemini")
CF_MODELS = ["@cf/meta/llama-3.1-8b-instruct-fast", "@cf/meta/llama-3.2-3b-instruct", "@cf/mistralai/mistral-small-3.1-24b-instruct",
             "@cf/qwen/qwen3-30b-a3b-fp8", "@cf/google/gemma-3-12b-it"]
CF_URL = os.environ.get("CF_GEN_URL", "https://denwix-plg-ai-dev.denwix.workers.dev/gen")
CF_MAX = int(os.environ.get("CF_MAX", "100"))  # ~25 neurons each -> ~2.5k of the 10k free neurons
if GEN == "cf":
    MODELS = CF_MODELS
    KEY = os.environ.get("GEN_KEY") or open(os.path.expanduser("~/.secrets/denwix-gen.key")).read().strip()
else:
    KEY = os.environ.get("GEMINI_KEY") or open(os.path.expanduser("~/.secrets/gemini.key")).read().strip()
STOP = time.time() + float(os.environ.get("MAX_SECONDS", "1e12"))  # GitHub job time budget
UA = {"User-Agent": "DenwixAIDetectData/1.0 (research; low volume)"}
OUT = os.environ.get("OUT", "data.jsonl")


def get(url, data=None, headers=UA, tries=6):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503):
                time.sleep(20 * (t + 1)); continue
            raise
        except Exception:
            time.sleep(5 * (t + 1))
    return None


def wiki_human(lang):
    """A random long article, text as of 2022-06-01, one 150-400 word chunk of plain paragraphs."""
    api = f"https://{lang}.wikipedia.org/w/api.php?"
    while True:
        time.sleep(1.2)
        r = get(api + urllib.parse.urlencode({"action": "query", "list": "random", "rnnamespace": 0, "rnlimit": 1, "format": "json"}))
        title = r["query"]["random"][0]["title"]
        time.sleep(1.2)
        r = get(api + urllib.parse.urlencode({"action": "query", "prop": "revisions", "titles": title, "rvprop": "content",
                                              "rvslots": "main", "rvlimit": 1, "rvstart": "2022-06-01T00:00:00Z",
                                              "rvdir": "older", "format": "json", "formatversion": 2}))
        try:
            wt = r["query"]["pages"][0]["revisions"][0]["slots"]["main"]["content"]
        except (KeyError, IndexError, TypeError):
            continue
        paras = []
        for p in wt.split("\n\n"):
            p = p.strip()
            if not p or p[0] in "{|[=*#:;<!" or "{{" in p[:5]:
                continue
            p = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", p, flags=re.S)
            p = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", p)
            p = re.sub(r"\{\{[^{}]*\}\}|'''?|<[^>]+>", "", p)
            p = " ".join(p.split())
            if len(p.split()) >= 40 and "http" not in p:
                paras.append(p)
        text = " ".join(paras)
        words = text.split()
        if len(words) >= 150:
            return title, " ".join(words[:400])


def gemini(prompt, model):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={KEY}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": random.choice([0.4, 0.7, 1.0])}}).encode()
    r = get(url, body, {"Content-Type": "application/json"})
    try:
        return r["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError):
        return None


def cf(prompt, model):
    body = json.dumps({"key": KEY, "model": model, "prompt": prompt, "temperature": random.choice([0.4, 0.7, 1.0])}).encode()
    try:
        req = urllib.request.Request(CF_URL, body, {"Content-Type": "application/json", **UA})
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.load(r).get("text") or None
    except urllib.error.HTTPError as e:
        if e.code == 503:  # daily free quota spent (or model busy): stop for today
            raise SystemExit("quota")
        print("cf error", e.code, e.read()[:200], flush=True)
    except Exception as e:
        print("cf error", e, flush=True)
    return None


def main():
    per = int(sys.argv[1])
    have = {}
    if os.path.exists(OUT):
        from safejson import repair
        rows = repair(OUT)  # drops a half-written last line from a stopped job
        # keep whole pairs only: a human text whose AI twin was cut off is removed too
        titles = {}
        for o in rows:
            titles.setdefault((o["lang"], o["title"]), set()).add(o["label"])
        rows = [o for o in rows if titles[(o["lang"], o["title"])] == {0, 1}]
        with open(OUT, "w", encoding="utf-8") as g:
            for o in rows:
                g.write(json.dumps(o, ensure_ascii=False) + "\n")
        for o in rows:
            have[o["lang"]] = have.get(o["lang"], 0) + (o["label"] == 0)
    f = open(OUT, "a", encoding="utf-8")
    made = 0
    for i in range(per):
        for lang in LANGS:
            if time.time() > STOP:
                return
            if have.get(lang, 0) > i:
                continue
            if GEN == "cf" and CF_MAX <= made:
                return
            title, human = wiki_human(lang)
            n = len(human.split())
            model = MODELS[i % len(MODELS)]
            if i % 2:
                kind = "rewrite"
                prompt = f"Rewrite the following {NAMES[lang]} text in your own words, in {NAMES[lang]}, about the same length. Output only the text.\n\n{human}"
            else:
                kind = random.choice(STYLES)
                prompt = f"Write {kind} in {NAMES[lang]} about \"{title}\", about {n} words, as plain paragraphs with no headings or lists. Output only the text."
            if GEN == "cf":
                if CF_MAX <= made:
                    return
                made += 1
                model = CF_MODELS[(i + LANGS.index(lang)) % len(CF_MODELS)]
                ai = cf(prompt, model)
            else:
                ai = gemini(prompt, model)
            if not ai or len(ai.split()) < 60:
                continue
            ai = " ".join(re.sub(r"[#*_`]+", "", ai).split())
            f.write(json.dumps({"lang": lang, "title": title, "label": 0, "kind": "wikipedia-2022", "text": human}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"lang": lang, "title": title, "label": 1, "kind": kind, "model": model, "text": ai}, ensure_ascii=False) + "\n")
            f.flush()
            print(i, lang, model, kind[:20], ascii(title[:40]), flush=True)
            time.sleep(4)


if __name__ == "__main__":
    main()
