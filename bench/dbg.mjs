import { readFileSync } from 'node:fs';
import { install } from './cache-fetch.mjs';
install();
const E = await import( '../../denwix-fresh/wordpress/wp-content/themes/denwix/assets/js/plag-core.js' );
const A = await import( '../../denwix-fresh/tools/scratch/plgA/stage/assets/js/plag-core.js' );
const cases = readFileSync( 'cases.jsonl', 'utf8' ).trim().split( '\n' ).map( ( l ) => JSON.parse( l ) );
for ( const id of process.argv.slice( 2 ) ) {
	const x = cases.find( ( c ) => c.id === id );
	const rn = await E.check( x.doc, { lang: x.lang, refs: true } );
	const rw = await E.check( x.doc, { lang: x.lang, refs: true, indexes: [ x.lang ], minHits: 1 } );
	const ra = await A.check( x.doc, { lang: x.lang, refs: true } );
	console.log( id, 'new', rn.matchedPct, rn.sources.map( ( s ) => s.kind + ':' + s.title ).join( ';' ), '| wiki-only minHits1', rw.matchedPct, rw.sources.map( ( s ) => s.title + ' ' + s.exact ).join( ';' ), '| a', ra.matchedPct, ra.sources.map( ( s ) => s.title ).join( ';' ) );
}
