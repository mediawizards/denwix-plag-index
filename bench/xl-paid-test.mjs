// Paid cross-language check with the daily limit (dev worker): 6 checks with one code -> 5 run, the 6th says 'you'.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const core = await import( pathToFileURL( path.join( import.meta.dirname, '..', '..', '..', 'denwix-fresh', 'wordpress', 'wp-content', 'themes', 'denwix', 'assets', 'js', 'plag-core.js' ) ).href );
const cases = fs.readFileSync( path.join( import.meta.dirname, 'cases-xl15.jsonl' ), 'utf8' ).trim().split( '\n' ).map( JSON.parse ).slice( 0, 6 );
const code = 'BENCH' + Date.now().toString( 36 ).toUpperCase();
for ( const c of cases ) {
	const r = await core.check( c.doc, { lang: c.lang, xlang: code, trUrl: 'https://denwix-plg-ai-dev.denwix.workers.dev/tr', paraphrase: false, repo: false } );
	const xs = r.sources.filter( ( s ) => 'xlang' === s.kind );
	console.log( c.id, 'xlang sources', xs.length, xs.map( ( s ) => s.xlang + ':' + s.title ).join( ' | ' ).slice( 0, 90 ), 'limit=', r.xlangLimit || '-' );
}
const free = await core.check( cases[ 0 ].doc, { lang: cases[ 0 ].lang, xlang: '', paraphrase: false, repo: false } );
console.log( 'free check xlang sources', free.sources.filter( ( s ) => 'xlang' === s.kind ).length );
