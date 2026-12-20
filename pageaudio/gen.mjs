// node pageaudio/gen.mjs <slug> [langs]  -> pageaudio/out/<slug>/<lang>/NN.mp3 (ElevenLabs, Hope voice, key from env EL_KEY)
import fs from 'fs';
const KEY = process.env.EL_KEY; if (!KEY) { console.log('EL_KEY missing'); process.exit(1); }
const slug = process.argv[2], langs = (process.argv[3] || 'en,es,de,fr,it,ar').split(',');
const VOICE = 'tnSpp4vdxKPjI9w0GnoV';
for (const l of langs) {
  const secs = fs.readFileSync(`pageaudio/text/${slug}/${l}.txt`, 'utf8').trim().split(/\n\s*\n/).map(s => s.trim()).filter(Boolean);
  const chunks = []; let cur = '';
  for (const s of secs) {
    for (const part of s.length > 1800 ? s.split('\n') : [s]) {
      if (cur && (cur + '\n\n' + part).length > 1800) { chunks.push(cur); cur = part; } else cur = cur ? cur + '\n\n' + part : part;
    }
  }
  if (cur) chunks.push(cur);
  const dir = `pageaudio/out/${slug}/${l}`; fs.mkdirSync(dir, { recursive: true });
  for (const [i, c] of chunks.entries()) {
    const f = `${dir}/${String(i).padStart(2, '0')}.mp3`; if (fs.existsSync(f)) continue;
    const body = { text: c, model_id: 'eleven_multilingual_v2', voice_settings: { stability: 0.5, similarity_boost: 0.75, style: 0, use_speaker_boost: true } };
    if (i > 0) body.previous_text = chunks[i - 1].slice(-600);
    if (i < chunks.length - 1) body.next_text = chunks[i + 1].slice(0, 300);
    if (l !== 'en') body.language_code = l;
    let r;
    for (let t = 0; t < 4; t++) {
      r = await fetch(`https://api.elevenlabs.io/v1/text-to-speech/${VOICE}?output_format=mp3_44100_128`, { method: 'POST', headers: { 'xi-api-key': KEY, 'content-type': 'application/json' }, body: JSON.stringify(body) });
      if (r.ok) break;
      console.log(l, i, r.status, (await r.text()).slice(0, 200)); await new Promise(z => setTimeout(z, 5000 * (t + 1)));
    }
    if (!r.ok) process.exit(1);
    fs.writeFileSync(f, Buffer.from(await r.arrayBuffer())); console.log(l, i + 1, '/', chunks.length, c.length);
  }
}
