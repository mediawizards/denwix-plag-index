// Run one engine over cases.jsonl and score it.
//   node run.mjs new|old [--offline] [--par=2] [--lang=en]
// Writes results-<engine>.json (per case + totals). Same live index (Hugging Face v2)
// and Wikipedia text for both engines, replayed from ./cache once fetched.
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { install, stats } from './cache-fetch.mjs';

const HERE = dirname( fileURLToPath( import.meta.url ) );
const FRESH = join( HERE, '..', '..', '..', 'denwix-fresh' );
const ENGINES = {
	// ENGINE_DIR: a copy of the theme engine (bench/engine/, for GitHub Actions where the theme is not checked out)
	new: process.env.ENGINE_DIR ? join( process.env.ENGINE_DIR, 'plag-core.js' ) : join( FRESH, 'wordpress/wp-content/themes/denwix/assets/js/plag-core.js' ),
	old: join( FRESH, 'tools/scratch/plgA/orig/plag-core.js' ), // before Phase A
	a: join( FRESH, 'tools/scratch/plgA/stage-419/assets/js/plag-core.js' ), // Phase A, live v3.124.419
};
const name = process.argv[ 2 ];
const arg = ( k, d ) => ( process.argv.find( ( a ) => a.startsWith( '--' + k + '=' ) ) || '' ).split( '=' )[ 1 ] || d;
const offline = process.argv.includes( '--offline' );
const PAR = Number( arg( 'par', 2 ) );
const only = arg( 'lang', '' );
const XL = process.argv.includes( '--xlang' );
// --wiki=wn- : use the index v2/wn-<lang> as the Wikipedia index (e.g. a fresh dump before it replaces v2/<lang>)
const WIKI = arg( 'wiki', '' );

install( { offline } );
globalThis.XL_DEBUG = process.env.XL_DEBUG;
const E = await import( pathToFileURL( ENGINES[ name ] ).href );
const CASES = arg( 'cases', 'cases.jsonl' );
const cases = readFileSync( join( HERE, CASES ), 'utf8' ).trim().split( '\n' ).map( ( l ) => JSON.parse( l ) ).filter( ( x ) => ! only || x.lang === only ).filter( ( x ) => ! arg( 'kind', '' ) || arg( 'kind', '' ).split( ',' ).includes( x.kind ) );

let peak = 0;
const sampler = setInterval( () => { peak = Math.max( peak, process.memoryUsage().rss ); }, 50 );
const norm = ( t ) => String( t || '' ).replace( /_/g, ' ' ).trim().toLowerCase();

function score( x, r ) {
	// Which characters of the document the engine marked as matched.
	const marked = new Uint8Array( x.doc.length + 1 );
	r.toks.forEach( ( t, k ) => {
		if ( r.wordSrc[ k ] >= 0 ) marked.fill( 1, t.i, t.e );
	} );
	// Count by plain words of the document, the same yardstick for both engines.
	let tp = 0, fp = 0, fn = 0, inTruth = 0;
	for ( const m of x.doc.matchAll( /[\p{L}\p{N}]+/gu ) ) {
		const a = m.index, b = a + m[ 0 ].length;
		const hit = marked.subarray( a, b ).some( Boolean );
		const truth = !! x.truth && a >= x.truth[ 0 ] && b <= x.truth[ 1 ];
		inTruth += truth ? 1 : 0;
		if ( hit && truth ) tp++;
		else if ( hit ) fp++;
		else if ( truth ) fn++;
	}
	const top = r.sources.slice( 0, 3 ).map( ( s ) => norm( s.title ) );
	return {
		tp, fp, fn, inTruth,
		recall: inTruth ? tp / inTruth : null,
		attributed: !! x.title && top.includes( norm( x.title ) ),
		topSource: r.sources[ 0 ] ? r.sources[ 0 ].title : '',
		matchedPct: r.matchedPct,
		sources: r.sources.length,
	};
}

const out = [];
let next = 0;
async function worker() {
	while ( next < cases.length ) {
		const x = cases[ next++ ];
		const miss0 = stats.miss;
		const t0 = performance.now();
		let row;
		try {
			const r = await E.check( x.doc, { lang: x.lang, ...( WIKI ? { indexes: [ WIKI + x.lang, 'oa-' + x.lang, 'pmc', 'epmc' ] } : {} ), refs: true, repo: false, xlang: XL, trUrl: process.env.TR_URL || 'https://denwix-plg-ai-dev.denwix.workers.dev/tr' } );
			row = { id: x.id, lang: x.lang, kind: x.kind, ms: Math.round( performance.now() - t0 ), cold: stats.miss > miss0, ...score( x, r ) };
		} catch ( e ) {
			row = { id: x.id, lang: x.lang, kind: x.kind, error: String( e.message || e ) };
		}
		out.push( row );
		process.stdout.write( ( row.error ? 'ERR ' + row.error : row.matchedPct + '% rec=' + ( row.recall === null ? '-' : row.recall.toFixed( 2 ) ) + ' src=' + ( row.attributed ? 'ok' : '-' ) + ' ' + row.ms + 'ms' ) + '  ' + x.id + '\n' );
	}
}
await Promise.all( Array.from( { length: PAR }, worker ) );
clearInterval( sampler );

out.sort( ( a, b ) => a.id.localeCompare( b.id ) );
writeFileSync( join( HERE, 'results-' + name + ( WIKI ? '-' + WIKI.replace( /-$/, '' ) : '' ) + ( XL ? '-xl' : '' ) + ( 'cases.jsonl' === CASES ? '' : '-' + CASES.replace( /^cases-|\.jsonl$/g, '' ) ) + ( only ? '-' + only : '' ) + '.json' ), JSON.stringify( { engine: name + ( WIKI ? ' (' + WIKI + ')' : '' ), peakRssMB: Math.round( peak / 1048576 ), fetch: stats, rows: out }, null, 1 ) );
console.log( 'done', name, out.length, 'errors', out.filter( ( r ) => r.error ).length, 'peak RSS MB', Math.round( peak / 1048576 ), 'fetch', JSON.stringify( stats ) );
