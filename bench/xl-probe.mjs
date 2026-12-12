// Feasibility probe for cross-language lookup.
//   node xl-probe.mjs [--n=40]
// For each cases-xl.jsonl case: the translated passage (language B) is cut into sentences, m2m100
// (dev worker /tr) translates them back into the source language A, and the plain engine looks the
// result up in A's Wikipedia index. Reports: right article found (top 3), matched %.
// Negatives: Denwix-only text of each language translated into the 5 others, any source = false alarm.
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { install } from './cache-fetch.mjs';

install();
const HERE = dirname( fileURLToPath( import.meta.url ) );
const TR = process.env.TR_URL || 'https://denwix-plg-ai-dev.denwix.workers.dev/tr';
const E = await import( pathToFileURL( join( HERE, '..', '..', '..', 'denwix-fresh', 'wordpress/wp-content/themes/denwix/assets/js/plag-core.js' ) ).href );
const arg = ( k, d ) => ( process.argv.find( ( a ) => a.startsWith( '--' + k + '=' ) ) || '' ).split( '=' )[ 1 ] || d;
const LANGS = [ 'en', 'es', 'de', 'fr', 'it', 'ar' ];
const norm = ( t ) => String( t || '' ).replace( /_/g, ' ' ).trim().toLowerCase();
const sents = ( s ) => ( s.match( /[^.!?؟]+[.!?؟]*/g ) || [] ).map( ( x ) => x.trim() ).filter( ( x ) => x.split( /\s+/ ).length >= 6 );

async function tr( texts, src, tgts ) {
	for ( let t = 0; t < 4; t++ ) {
		const r = await fetch( TR, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify( { texts: texts.slice( 0, 16 ), src, tgts } ) } );
		if ( r.ok ) return ( await r.json() ).out;
		console.log( 'tr', r.status, ( await r.text() ).slice( 0, 120 ) );
		await new Promise( ( ok ) => setTimeout( ok, 5000 ) );
	}
	return null;
}

const cases = readFileSync( join( HERE, 'cases-xl.jsonl' ), 'utf8' ).trim().split( '\n' ).map( ( l ) => JSON.parse( l ) ).slice( 0, Number( arg( 'n', 999 ) ) );
const rows = [];
let nx = 0;
async function one( x ) {
	const s = sents( x.doc.slice( x.truth[ 0 ], x.truth[ 1 ] ) );
	const out = await tr( s, x.lang, [ x.srcLang ] );
	if ( ! out ) return;
	const back = out[ x.srcLang ].join( ' ' );
	const r = await E.check( back, { lang: x.srcLang, indexes: [ x.srcLang ], paraphrase: false } );
	const top = r.sources.slice( 0, 3 ).map( ( z ) => norm( z.title ) );
	const row = { id: x.id, found: top.includes( norm( x.title ) ), pct: r.matchedPct, srcs: r.sources.length, top: r.sources[ 0 ] && r.sources[ 0 ].title };
	rows.push( row );
	console.log( row.found ? 'OK ' : '-- ', row.pct + '%', x.id, x.title, '|', row.top || '' );
}
await Promise.all( Array.from( { length: 4 }, async () => { while ( nx < cases.length ) await one( cases[ nx++ ] ); } ) );
const neg = [];
if ( ! process.argv.includes( '--no-neg' ) ) {
	const all = readFileSync( join( HERE, 'cases.jsonl' ), 'utf8' ).trim().split( '\n' ).map( ( l ) => JSON.parse( l ) ).filter( ( x ) => 'negative' === x.kind );
	for ( const x of all.filter( ( _, i ) => i % 2 === 0 ) ) {
		const s = sents( x.doc ).slice( 0, 16 );
		const tgts = LANGS.filter( ( l ) => l !== x.lang );
		const out = await tr( s, x.lang, tgts );
		if ( ! out ) continue;
		for ( const L of tgts ) {
			const r = await E.check( out[ L ].join( ' ' ), { lang: L, indexes: [ L ], paraphrase: false } );
			neg.push( { id: x.id + '>' + L, srcs: r.sources.length, pct: r.matchedPct, top: r.sources[ 0 ] && r.sources[ 0 ].title } );
			if ( r.sources.length ) console.log( 'FALSE ALARM', x.id, '>', L, r.matchedPct + '%', r.sources[ 0 ].title );
		}
	}
}
const ok = rows.filter( ( r ) => r.found ).length;
console.log( `positives ${ rows.length }, right article ${ ok } (${ ( 100 * ok / Math.max( 1, rows.length ) ).toFixed( 1 ) }%) | negatives ${ neg.length }, any source ${ neg.filter( ( r ) => r.srcs ).length }` );
writeFileSync( join( HERE, 'xl-probe.json' ), JSON.stringify( { rows, neg }, null, 1 ) );
