// Real browser: Chromium (Playwright), onnxruntime-web wasm, cross-origin isolated page (threads, like the
// plagiarism page), ai-core.js. Load time + time per 510-token chunk.
// usage: node browser-test.mjs OUT_DIR
import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { extname } from 'node:path';
import { chromium } from 'playwright';

const dir = process.argv[ 2 ];
const ref = JSON.parse( readFileSync( dir + '/ref.json', 'utf8' ) );
const TYPES = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json', '.html': 'text/html' };
const page = `<!doctype html><meta charset="utf-8"><script type="module">
import * as ort from '/ort/ort.wasm.min.mjs';
import { makeDetector } from '/ai-core.js';
ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = Math.min( 4, navigator.hardwareConcurrency || 4 );
window.run = async ( texts ) => {
	const t0 = performance.now();
	const files = { model: new Uint8Array( await ( await fetch( '/m/model_quantized.onnx' ) ).arrayBuffer() ), tokenizer: await ( await fetch( '/m/tokenizer.json' ) ).json(), meta: await ( await fetch( '/m/desklib.json' ) ).json() };
	const det = await makeDetector( ort, files );
	const t1 = performance.now();
	const out = [];
	let chunks = 0;
	for ( const t of texts ) {
		const r = await det.check( t );
		chunks += ( r.parts || [] ).length;
		out.push( r.parts ? r.parts.map( ( c ) => c.p ) : [] );
	}
	return { iso: self.crossOriginIsolated, threads: ort.env.wasm.numThreads, load: Math.round( t1 - t0 ), perChunk: Math.round( ( performance.now() - t1 ) / Math.max( 1, chunks ) ), chunks, out };
};
window.ready = true;
</script>`;
const H = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };
createServer( ( req, res ) => {
	const u = decodeURIComponent( req.url.split( '?' )[ 0 ] );
	if ( '/' === u ) {
		res.writeHead( 200, { 'Content-Type': 'text/html', ...H } );
		return res.end( page );
	}
	const f = u.startsWith( '/ort/' ) ? 'node_modules/onnxruntime-web/dist/' + u.slice( 5 ) : u.startsWith( '/m/' ) ? dir + '/' + u.slice( 3 ) : '/ai-core.js' === u ? 'ai-core.js' : null;
	if ( ! f || ! existsSync( f ) ) {
		res.writeHead( 404 );
		return res.end();
	}
	res.writeHead( 200, { 'Content-Type': TYPES[ extname( f ) ] || 'application/octet-stream', ...H } );
	res.end( readFileSync( f ) );
} ).listen( 8124 );
const browser = await chromium.launch();
const tab = await browser.newPage();
tab.on( 'console', ( m ) => console.log( 'page:', m.text() ) );
await tab.goto( 'http://127.0.0.1:8124/' );
await tab.waitForFunction( () => window.ready );
const texts = ref.filter( ( r ) => r.text.split( /\s+/ ).length >= 300 ).slice( 0, 6 ).map( ( r ) => r.text );
const r = await tab.evaluate( ( t ) => window.run( t ), texts );
let dp = 0;
const used = ref.filter( ( r ) => r.text.split( /\s+/ ).length >= 300 );
r.out.forEach( ( ps, i ) => ps.forEach( ( p, j ) => ( dp = Math.max( dp, Math.abs( p - used[ i ].p[ j ] ) ) ) ) );
console.log( `chromium: isolated ${ r.iso }, threads ${ r.threads }, load ${ r.load } ms, ${ r.perChunk } ms per chunk (${ r.chunks } chunks), max |dp| vs python ${ dp.toFixed( 5 ) }` );
await browser.close();
process.exit( 0 );
