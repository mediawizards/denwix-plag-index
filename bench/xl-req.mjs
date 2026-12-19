// Counts Hugging Face requests of the translated-copy step, old engine vs new (runs in GitHub Actions).
// A copied English Wikipedia passage is checked as if it were Spanish; the "translator" hands the
// sentences back unchanged into English, so the English index finds the source and every round runs.
import { readFileSync } from 'node:fs';
const real = globalThis.fetch;
let hf = 0;
globalThis.fetch = ( u, o ) => {
	if ( String( u ).includes( 'huggingface' ) || String( u ).includes( 'hf.co' ) ) hf++;
	return real( u, o );
};
const cases = readFileSync( new URL( './cases.jsonl', import.meta.url ), 'utf8' ).trim().split( '\n' ).map( JSON.parse )
	.filter( ( x ) => x.lang === 'en' && x.kind === 'exact' ).slice( 0, Number( process.env.N || 4 ) );
const mt = async ( texts ) => texts;
for ( const name of [ 'plag-core.old.js', 'plag-core.js' ] ) {
	const E = await import( `./engine/${ name }?v=${ name }` );
	let total = 0, found = 0;
	for ( const x of cases ) {
		hf = 0;
		const r = await E.check( x.doc, { lang: 'es', indexes: [ 'es' ], paraphrase: false, repo: false, refs: false, mt, mtTo: 'en' } );
		const xs = r.sources.filter( ( s ) => s.kind === 'xlang' );
		console.log( name, x.id, 'hf requests', hf, 'xlang sources', xs.map( ( s ) => s.title ).join( ' | ' ) );
		total += hf; found += xs.length;
	}
	console.log( `${ name }: ${ total } HF requests, ${ found } xlang sources in ${ cases.length } docs` );
}
