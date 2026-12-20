# python pageaudio/build.py <slug> <ver>: joins the chunks, cleans every file (cleanaudio: watermark scrub, metadata wipe,
# Denwix tags + the page's own title, loudnorm), writes final/denwix-page-<slug>-<lang>-<ver>.mp3 + final/durations.json
import glob, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cleanaudio
slug, ver = sys.argv[1], sys.argv[2]
B = 'pageaudio'; os.makedirs(B + '/final', exist_ok=True)
titles = json.load(open('%s/text/%s/titles.json' % (B, slug), encoding='utf-8'))
dur, modes = {}, {}
for l in ['en', 'es', 'de', 'fr', 'it', 'ar']:
    parts = sorted(glob.glob('%s/out/%s/%s/*.mp3' % (B, slug, l)))
    lst = '%s/out/%s/%s.txt' % (B, slug, l)
    open(lst, 'w').write(''.join("file '%s'\n" % os.path.abspath(p) for p in parts))
    out = '%s/final/denwix-page-%s-%s-%s.mp3' % (B, slug, l, ver)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-ac', '1', '-ar', '44100', '-b:a', '128k', out], check=True)
    modes[l] = cleanaudio.clean(out, titles[l])
    dur[l] = round(cleanaudio._dur(out))
    print(l, len(parts), 'chunks', dur[l], 's', modes[l], cleanaudio._tags(out), flush=True)
json.dump({'dur': dur, 'modes': modes}, open(B + '/final/durations.json', 'w'), indent=1)
assert all(m == 'full' for m in modes.values()), modes
