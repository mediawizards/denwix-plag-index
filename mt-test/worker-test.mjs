// The theme's worker as shipped (site/assets/plgmt/mt-worker.js, copies of the theme files), in Chromium:
// imports, wasm paths, model download from Hugging Face, Cache Storage on the second run, translation.
// Also runs the engine's mtTranslator() client (site/plag-core.js) against it.
// usage: node worker-test.mjs
import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { extname } from 'node:path';
import { chromium } from 'playwright';

const TYPES = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
const page = `<!doctype html><meta charset="utf-8"><script type="module">
import { mtTranslator } from '/assets/js/plag-core.js';
const seen = [];
const mt = mtTranslator( '/assets/plgmt/', '/w/', ( m ) => seen.push( m.step ) );
window.run = async () => {
	const t0 = performance.now();
	const a = await mt( [ 'Die Brücke wurde gesperrt, nachdem Ingenieure Risse in zwei Pfeilern gefunden hatten.' ], 'de', 'en' );
	const t1 = performance.now();
	const b = await mt( [ 'An vielen Universitäten führt ein nachgewiesenes Plagiat zum Ausschluss vom Studium.' ], 'de', 'en' );
	const t2 = performance.now();
	mt.close();
	// A fresh worker: the model now comes from Cache Storage.
	const mt2 = mtTranslator( '/assets/plgmt/', '/w/', () => {} );
	const c = await mt2( [ 'Plagiat bedeutet, fremde Texte als eigene Arbeit auszugeben.' ], 'de', 'en' );
	const t3 = performance.now();
	const keys = await ( await caches.open( 'dnx-plgmt-1' ) ).keys();
	return { a, b, c, first: Math.round( t1 - t0 ), second: Math.round( t2 - t1 ), cached: Math.round( t3 - t2 ), cacheKeys: keys.length, steps: [ ...new Set( seen ) ] };
};
window.ready = true;
</script>`;

const srv = createServer( ( req, res ) => {
	const u = decodeURIComponent( req.url.split( '?' )[ 0 ] );
	if ( '/' === u ) {
		res.writeHead( 200, { 'Content-Type': 'text/html' } );
		return res.end( page );
	}
	let f = null;
	if ( u.startsWith( '/w/vendor/' ) ) {
		f = 'node_modules/onnxruntime-web/dist/' + u.slice( 10 );
	} else if ( u.startsWith( '/assets/js/' ) ) {
		f = '../bench/engine/' + u.slice( 11 );
	} else if ( u.startsWith( '/assets/' ) ) {
		f = 'site' + u;
	}
	if ( ! f || ! existsSync( f ) ) {
		res.writeHead( 404 );
		return res.end();
	}
	res.writeHead( 200, { 'Content-Type': TYPES[ extname( f ) ] || 'application/octet-stream' } );
	res.end( readFileSync( f ) );
} ).listen( 8124 );

const browser = await chromium.launch();
const tab = await browser.newPage();
tab.on( 'console', ( m ) => console.log( 'page:', m.text() ) );
tab.on( 'pageerror', ( e ) => console.log( 'page error:', e.message ) );
await tab.goto( 'http://localhost:8124/' );
await tab.waitForFunction( () => window.ready );
const r = await tab.evaluate( () => window.run() );
console.log( JSON.stringify( r, null, 1 ) );
const ok = r.a[ 0 ] && r.b[ 0 ] && r.c[ 0 ] && r.cacheKeys >= 5;
console.log( ok ? 'WORKER OK' : 'WORKER FAILED' );
await browser.close();
srv.close();
process.exit( ok ? 0 : 1 );
