// Real browser speed: Chromium (Playwright), onnxruntime-web wasm, 1 thread (the page is not cross-origin
// isolated), mt-core.js. 12 sentences (~20-30 words, like one free check) per pair.
// usage: node browser-test.mjs MODELS_DIR PAIR [PAIR ...]
import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { extname } from 'node:path';
import { chromium } from 'playwright';

const [ dir, ...pairs ] = process.argv.slice( 2 );
const S = JSON.parse( readFileSync( 'sentences.json', 'utf8' ) );
const TYPES = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json', '.html': 'text/html' };
const page = `<!doctype html><meta charset="utf-8"><script type="module">
import * as ort from '/ort/ort.wasm.min.mjs';
import { makeTranslator } from '/mt-core.js';
ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1;
window.run = async ( pair, texts ) => {
	const get = async ( f ) => new Uint8Array( await ( await fetch( '/models/' + pair + '/' + f ) ).arrayBuffer() );
	const t0 = performance.now();
	const files = { encoder: await get( 'onnx/encoder_model_quantized.onnx' ), decoder: await get( 'onnx/decoder_model_merged_quantized.onnx' ),
		tokenizer: await ( await fetch( '/models/' + pair + '/tokenizer.json' ) ).json(), config: await ( await fetch( '/models/' + pair + '/config.json' ) ).json(), spm: await get( 'source.spm' ) };
	const tr = await makeTranslator( ort, files );
	const t1 = performance.now();
	const out = await tr.translate( texts );
	const t2 = performance.now();
	return { load: Math.round( t1 - t0 ), translate: Math.round( t2 - t1 ), out };
};
window.ready = true;
</script>`;

const srv = createServer( ( req, res ) => {
	const u = decodeURIComponent( req.url.split( '?' )[ 0 ] );
	let f = null;
	if ( '/' === u ) {
		res.writeHead( 200, { 'Content-Type': 'text/html' } );
		return res.end( page );
	}
	if ( u.startsWith( '/ort/' ) ) {
		f = 'node_modules/onnxruntime-web/dist/' + u.slice( 5 );
	} else if ( u.startsWith( '/models/' ) ) {
		f = dir + '/' + u.slice( 8 );
	} else if ( '/mt-core.js' === u ) {
		f = 'mt-core.js';
	}
	if ( ! f || ! existsSync( f ) ) {
		res.writeHead( 404 );
		return res.end();
	}
	res.writeHead( 200, { 'Content-Type': TYPES[ extname( f ) ] || 'application/octet-stream' } );
	res.end( readFileSync( f ) );
} ).listen( 8123 );

const browser = await chromium.launch();
const tab = await browser.newPage();
tab.on( 'console', ( m ) => console.log( 'page:', m.text() ) );
await tab.goto( 'http://127.0.0.1:8123/' );
await tab.waitForFunction( () => window.ready );
const rows = [];

for ( const pair of pairs ) {
	const src = S[ pair.split( '-' )[ 0 ] ];
	const texts = [ ...src, ...src, ...src, ...src ]; // 12 sentences
	const r = await tab.evaluate( ( [ p, t ] ) => window.run( p, t ), [ pair, texts ] );
	const words = texts.join( ' ' ).split( /\s+/ ).length;
	console.log( pair, 'load', r.load, 'ms; translate', r.translate, 'ms for', texts.length, 'sentences,', words, 'words' );
	console.log( '  ' + r.out.slice( 0, 3 ).join( '\n  ' ) );
	rows.push( `| ${ pair } | ${ r.load } ms | ${ r.translate } ms | ${ words } | ${ Math.round( r.translate * 500 / words ) } ms |` );
}

console.log( '\n| pair | load (local disk, compile) | translate 12 sentences | words | per 500 words |\n|---|---|---|---|---|\n' + rows.join( '\n' ) );
await browser.close();
srv.close();
