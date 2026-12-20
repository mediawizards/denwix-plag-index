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
const browser = await chromium.launch();
const tab = await browser.newPage();
tab.on( 'console', ( m ) => console.log( 'page:', m.text() ) );
tab.on( 'pageerror', ( e ) => console.log( 'page error:', e.message ) );
await tab.goto( 'http://localhost:8125/' );
await tab.waitForFunction( () => window.ready );
const join = ( label ) => ref.filter( ( r ) => r.label === label ).slice( 0, 3 ).map( ( r ) => r.text ).join( '\n\n' );
const r = await tab.evaluate( ( t ) => window.run( t ), [ join( 1 ), join( 0 ), 'Too short to score.' ] );
console.log( JSON.stringify( r ) );
const ok = r.out.length === 3 && 'short' === r.out[ 2 ].kind && r.cacheKeys >= 3 && r.again === r.out[ 0 ].pct;
console.log( ok ? 'AI WORKER OK' : 'AI WORKER FAILED' );
await browser.close();
srv.close();
process.exit( ok ? 0 : 1 );
