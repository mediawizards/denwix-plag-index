// Debug one cross-language case: node xl-dbg.mjs <case id>
import { readFileSync } from 'node:fs';
import { install } from './cache-fetch.mjs';
install();
const real = globalThis.fetch;
globalThis.fetch = async ( u, o = {} ) => {
	const r = await real( u, o );
	if ( String( u ).includes( '/tr' ) ) {
		const t = await r.clone().text();
		console.log( 'TR', r.status, t.slice( 0, 400 ) );
	}
	return r;
};
globalThis.XL_DEBUG = 1;
const E = await import( 'file:///C:/SandboxData/denwix%202/denwix-fresh/wordpress/wp-content/themes/denwix/assets/js/plag-core.js' );
const x = readFileSync( 'cases-xl.jsonl', 'utf8' ).split( '\n' ).filter( Boolean ).map( ( l ) => JSON.parse( l ) ).find( ( c ) => c.id === process.argv[ 2 ] );
const t0 = Date.now();
const r = await E.check( x.doc, { lang: x.lang, refs: true, xlang: true, trUrl: 'https://denwix-plg-ai-dev.denwix.workers.dev/tr' } );
console.log( Date.now() - t0, 'ms', r.matchedPct, r.sources.map( ( s ) => s.kind + ':' + s.title + ':' + s.words ) );
