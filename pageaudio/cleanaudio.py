# Har final mp3 ko auto saaf karta hai: saara metadata hatao, invisible audio watermark scrub karo
# (remove-ai-watermarks, spectral), phir "Created by Denwix.com" tags lagao. build.py khud chalata hai.
# Self-repair: tool na mile to khud install; scrub fail ho to 2 baar retry, phir sirf metadata-clean + tag
# (state 'meta', agli build.py run par dobara full try). Har output ffprobe se verify hota hai.
#   Akela chalana: python -I cleanaudio.py file.mp3 [title]
import glob, os, shutil, subprocess, sys, threading
VER = 1  # badlein to saari files dobara clean + re-upload hongi
CREDIT = 'Created by Denwix.com'
PKG = 'remove-ai-watermarks[audio,audio-detect]'
_lock = threading.Lock(); _exe = [None]

def _find():
    home = os.path.expanduser('~')
    for p in [os.path.join(home, '.local', 'bin', 'remove-ai-watermarks.exe'), os.path.join(home, '.local', 'bin', 'remove-ai-watermarks'), shutil.which('remove-ai-watermarks') or '']:
        if p and os.path.exists(p): return p
    return None

def tool():
    with _lock:
        if _exe[0] and os.path.exists(_exe[0]): return _exe[0]
        p = _find()
        if not p:
            print('cleanaudio: remove-ai-watermarks nahi mila - khud install kar raha hoon...', flush=True)
            py = sys.executable
            if subprocess.run([py, '-m', 'uv', '--version'], capture_output=True).returncode:
                subprocess.run([py, '-m', 'pip', 'install', '--user', '-q', 'uv'], capture_output=True)
            subprocess.run([py, '-m', 'uv', 'tool', 'install', '--force', PKG], capture_output=True)
            p = _find()
            print('cleanaudio: install ' + ('OK' if p else 'FAIL (sirf metadata clean hoga)'), flush=True)
        _exe[0] = p; return p

LOUD_TARGET = -12.5  # DENWIX_LOUD=1 (Speechify): har file exact is LUFS par
def _lufs(p):
    import re
    e = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', p, '-af', 'ebur128', '-f', 'null', '-'], capture_output=True, text=True, errors='replace').stderr
    m = re.findall(r'I:\s+(-?[\d.]+) LUFS', e); return float(m[-1]) if m else LOUD_TARGET
def _loud_af(src):
    lim = ',alimiter=limit=0.84:attack=3:release=60:level=false'
    g = LOUD_TARGET - _lufs(src) + 0.4
    for _ in range(2):  # trial pass: limiter ka asar naap kar gain theek
        t = src + '.loudtry.wav'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-af', 'volume=%.2fdB' % g + lim, '-ac', '1', t], check=True)
        d = LOUD_TARGET + 0.4 - _lufs(t); os.remove(t)  # +0.4: 48k mp3 encode mein itna ghat jata hai
        if abs(d) < 0.15: break
        g += d
    return 'volume=%.2fdB' % g + lim
def _dur(p):
    try: return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p], capture_output=True, text=True, timeout=60).stdout)
    except Exception: return 0.0

def _tags(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format_tags', '-of', 'default=nw=1', p], capture_output=True, text=True, timeout=60).stdout
    return dict(l[4:].split('=', 1) for l in r.splitlines() if l.startswith('TAG:') and '=' in l)

def _scrub(src, wav):
    exe = tool()
    if not exe: return False
    # 2 normal try; tool ka quality gate kabhi borderline par rok deta hai (test: forced file ka SNR ~14 dB =
    # pass hone wali files jaisa), is liye teesri try --force. Duration check clean() mein hota hai.
    for i in range(3):
        if os.path.exists(wav): os.remove(wav)
        try:
            r = subprocess.run([exe, 'audio', 'all', src, '--invisible', '--allow-unverified', '--no-verify', '--method', 'spectral', '--remove-all', '-o', wav] + (['--force'] if i == 2 else []), capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900)
        except subprocess.TimeoutExpired: continue
        if r.returncode == 0 and os.path.exists(wav) and os.path.getsize(wav) > 1000 and 'processed' in r.stdout: return True
    return False

def clean(path, title=''):
    """'full' = scrub + tag, 'meta' = sirf metadata clean + tag, None = fail (file waisi hi)."""
    base = path[:-4]; wav = base + '.raiw.wav'; tmp = base + '.tag.mp3'
    want = _dur(path)
    if want <= 0: return None
    mode = 'full' if _scrub(path, wav) else 'meta'
    src = wav if mode == 'full' else path
    meta = {'title': title or 'Denwix.com', 'artist': 'Denwix.com', 'album_artist': 'Denwix.com', 'album': 'Denwix.com',
            'publisher': 'Denwix.com', 'copyright': 'Denwix.com', 'encoded_by': 'Denwix.com', 'comment': CREDIT, 'description': CREDIT}
    cmd = ['ffmpeg', '-v', 'error', '-y', '-i', src, '-map', '0:a:0', '-map_metadata', '-1', '-map_chapters', '-1',
           '-fflags', '+bitexact', '-flags:a', '+bitexact', '-af', (_loud_af(src) if os.environ.get('DENWIX_LOUD') else 'loudnorm=I=-14:TP=-1:LRA=11'),
           '-ac', '1', '-ar', '44100', '-b:a', os.environ.get('DENWIX_BITRATE', '64k'), '-compression_level', '0', '-id3v2_version', '3', '-write_id3v1', '0']
    for k, v in meta.items(): cmd += ['-metadata', '%s=%s' % (k, v)]
    ok = subprocess.run(cmd + [tmp], capture_output=True).returncode == 0 and os.path.exists(tmp)
    if ok:
        t = _tags(tmp)
        ok = t.get('comment') == CREDIT and t.get('artist') == 'Denwix.com' and 'encoder' not in t and abs(_dur(tmp) - want) < 1.5
    if ok: os.replace(tmp, path)
    for f in (wav, tmp):
        if os.path.exists(f): os.remove(f)
    return mode if ok else None

if __name__ == '__main__':
    for f in sys.argv[1:2] and glob.glob(sys.argv[1]):
        print(f, clean(f, sys.argv[2] if len(sys.argv) > 2 else ''))
