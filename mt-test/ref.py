"""Reference: Hugging Face transformers MarianMT, greedy (num_beams=1), plus the tokenizer's ids.
usage: python ref.py OUT.json   (pairs from MT_PAIRS, models from Helsinki-NLP)"""
import json, sys
from transformers import MarianMTModel, MarianTokenizer

PAIRS = ["es-en", "de-en", "fr-en", "it-en", "ar-en", "en-es", "en-de", "en-fr", "en-it", "en-ar"]
S = json.load(open("sentences.json", encoding="utf-8"))
out = {}
for pair in PAIRS:
    src = pair.split("-")[0]
    name = f"Helsinki-NLP/opus-mt-{pair}"
    tok = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name)
    texts = S[src]
    ids = [tok(t)["input_ids"] for t in texts]
    b = tok(texts, return_tensors="pt", padding=True)
    gen = model.generate(**b, num_beams=1, do_sample=False, max_new_tokens=200)
    out[pair] = {"ids": ids, "out": tok.batch_decode(gen, skip_special_tokens=True)}
    print(pair, out[pair]["out"], flush=True)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
