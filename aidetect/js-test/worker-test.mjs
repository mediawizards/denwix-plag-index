// The theme's AI worker as shipped (mt-test/site/assets/plgmt/ai-worker.js + ai-core.js), driven by the
// engine's aiScorer() (bench/engine/plag-core.js) in Chromium: model download from Hugging Face, Cache
// Storage, a score for a long AI-like text and a long human text, then a second run from the cache.
// usage: node worker-test.mjs REF_JSON
import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { extname } from 'node:path';
import { chromium } from 'playwright';

const ref = JSON.parse( readFileSync( process.argv[ 2 ], 'utf8' ) );
const TYPES = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
const page = `<!doctype html><meta charset="utf-8"><script type="module">
import { aiScorer } from '/assets/js/plag-core.js';
const seen = [];
window.run = async ( texts ) => {
	const ai = aiScorer( '/assets/plgmt/', '/w/', ( m ) => seen.push( m.step ) );
	const t0 = performance.now();
	const out = [];
	for ( const t of texts ) {
		out.push( await ai( t ) );
	}
	const t1 = performance.now();
	const ai2 = aiScorer( '/assets/plgmt/', '/w/', () => {} );
	const again = await ai2( texts[ 0 ] );
	const t2 = performance.now();
	const keys = await ( await caches.open( 'dnx-plgai-1' ) ).keys();
	return { out: out.map( ( r ) => ( { kind: r.kind, pct: r.pct, words: r.words, ps: ( r.parts || [] ).map( ( c ) => +c.p.toFixed( 4 ) ) } ) ), again: again.pct, first: Math.round( t1 - t0 ), cached: Math.round( t2 - t1 ), cacheKeys: keys.length, steps: [ ...new Set( seen ) ] };
};
window.ready = true;
</script>`;
const srv = createServer( ( req, res ) => {
	const u = decodeURIComponent( req.url.split( '?' )[ 0 ] );
	if ( '/' === u ) {
		res.writeHead( 200, { 'Content-Type': 'text/html' } );
		return res.end( page );
	}
	const f = u.startsWith( '/w/vendor/' ) ? 'node_modules/onnxruntime-web/dist/' + u.slice( 10 ) : u.startsWith( '/assets/js/' ) ? '../../bench/engine/' + u.slice( 11 ) : u.startsWith( '/assets/' ) ? '../../mt-test/site' + u : null;
	if ( ! f || ! existsSync( f ) ) {
		res.writeHead( 404 );
		return res.end();
	}
	res.writeHead( 200, { 'Content-Type': TYPES[ extname( f ) ] || 'application/octet-stream' } );
	res.end( readFileSync( f ) );
} ).listen( 8125 );
// A normal (persistent) browser profile, like a visitor's Chrome: its storage quota is a share of the
// disk, not the small in-memory one of a throwaway context. The profile is closed and opened again to
// show the model stays cached between visits.
const PROFILE = '/tmp/ai-profile';
const join = ( label ) => ref.filter( ( r ) => r.label === label ).slice( 0, 3 ).map( ( r ) => r.text ).join( '\n\n' );
async function visit( texts ) {
	const ctx = await chromium.launchPersistentContext( PROFILE );
	const tab = await ctx.newPage();
	tab.on( 'console', ( m ) => console.log( 'page:', m.text() ) );
	tab.on( 'pageerror', ( e ) => console.log( 'page error:', e.message ) );
	await tab.goto( 'http://localhost:8125/' );
	await tab.waitForFunction( () => window.ready );
	const r = await tab.evaluate( ( t ) => window.run( t ), texts );
	r.storage = await tab.evaluate( async () => {
		const e = await navigator.storage.estimate();
		const c = await caches.open( 'dnx-plgai-1' );
		const files = [];
		for ( const k of await c.keys() ) {
			files.push( [ k.url.split( '/' ).pop(), ( await ( await c.match( k ) ).arrayBuffer() ).byteLength ] );
		}
		return { quotaMB: Math.round( e.quota / 1e6 ), usedMB: Math.round( e.usage / 1e6 ), files };
	} );
	await ctx.close();
	return r;
}
const r1 = await visit( [ join( 1 ), join( 0 ), 'Too short to score.' ] );
console.log( 'visit 1', JSON.stringify( r1 ) );
const r2 = await visit( [ join( 1 ) ] );
console.log( 'visit 2 (browser reopened)', JSON.stringify( { first: r2.first, steps: r2.steps, out: r2.out, storage: r2.storage } ) );
const ok = r1.out.length === 3 && 'short' === r1.out[ 2 ].kind && r1.storage.files.length === 3 && r2.storage.files.length === 3 && r2.out[ 0 ].pct === r1.out[ 0 ].pct;
console.log( `model cached: ${ r1.storage.files.length }/3 files after visit 1, ${ r2.storage.files.length }/3 after reopening; visit 1 ${ r1.first } ms, visit 2 ${ r2.first } ms` );
console.log( ok ? 'AI WORKER OK' : 'AI WORKER FAILED' );
srv.close();
process.exit( ok ? 0 : 1 );
