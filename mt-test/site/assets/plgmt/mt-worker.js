/* Denwix plagiarism checker: on-device translation worker. Source of the core: tools/plg-mt/src/mt-core.js.
 *
 * Opus-MT (Helsinki-NLP, Apache-2.0) as ONNX (Xenova's ports on Hugging Face), run by ONNX Runtime Web
 * (assets/tts/vendor/, MIT). The text never leaves the visitor's device; the models are fetched once
 * from Hugging Face and kept in the browser's Cache Storage.
 *
 * Messages in:  { id, pair: 'de-en', texts: [ ... ] }
 * Messages out: { id, got: n, of: total, step: 'load' }  (bytes while downloading)
 *               { id, step: 'run', done, of }           (sentences while translating)
 *               { id, out: [ ... ] } | { id, error }
 * The page passes ?w=<base of the runtime's .wasm, ending in />.
 */
import * as ort from '../tts/vendor/ort.wasm.min.mjs';
import { makeTranslator, MT_FILES, MT_PAIRS, mtRepo } from './mt-core.js';

const q = new URL( self.location.href ).searchParams;
const wasmBase = ( () => {
	try {
		const u = new URL( q.get( 'w' ) || '', self.location.href );
		return 'https:' === u.protocol || u.origin === self.location.origin ? u.href.replace( /\/?$/, '/' ) : '';
	} catch {
		return '';
	}
} )();

ort.env.wasm.wasmPaths = { mjs: new URL( '../tts/vendor/ort-wasm-simd-threaded.mjs', self.location.href ).href, wasm: wasmBase + 'vendor/ort-wasm-simd-threaded.wasm' };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min( 4, navigator.hardwareConcurrency || 4 ) : 1;

const HF = 'https://huggingface.co/';
const CACHE = 'dnx-plgmt-1';
const ready = new Map(); // pair -> Promise<translator>

/** One model file, from Cache Storage when it is there, else from Hugging Face (then kept). */
async function file( pair, f, onBytes ) {
	const url = HF + mtRepo( pair ) + '/resolve/main/' + f;
	let cache = null;

	try {
		cache = await caches.open( CACHE );
		const hit = await cache.match( url );

		if ( hit ) {
			const b = new Uint8Array( await hit.arrayBuffer() );
			onBytes( b.length, b.length );
			return b;
		}
	} catch {
		cache = null;
	}

	const r = await fetch( url, { mode: 'cors', credentials: 'omit' } );

	if ( ! r.ok || ! r.body ) {
		throw new Error( 'model ' + r.status );
	}

	const total = Number( r.headers.get( 'Content-Length' ) ) || 0;
	const parts = [];
	let got = 0;
	const rd = r.body.getReader();

	for ( ;; ) {
		const { done, value } = await rd.read();

		if ( done ) {
			break;
		}

		parts.push( value );
		got += value.length;
		onBytes( got, total );
	}

	const b = new Uint8Array( got );
	let at = 0;

	for ( const p of parts ) {
		b.set( p, at );
		at += p.length;
	}

	if ( cache ) {
		await cache.put( url, new Response( b, { headers: { 'Content-Type': 'application/octet-stream' } } ) ).catch( () => {} );
	}

	return b;
}

function load( pair, id ) {
	if ( ! ready.has( pair ) ) {
		const job = ( async () => {
			const got = {}, of = {};
			const tell = ( f ) => ( n, t ) => {
				got[ f ] = n;
				of[ f ] = t || n;
				self.postMessage( { id, step: 'load', got: Object.values( got ).reduce( ( a, x ) => a + x, 0 ), of: Object.values( of ).reduce( ( a, x ) => a + x, 0 ) } );
			};
			const [ encoder, decoder, tk, cfg, spm ] = await Promise.all( MT_FILES.map( ( f ) => file( pair, f, tell( f ) ) ) );
			const dec = new TextDecoder();

			return makeTranslator( ort, { encoder, decoder, tokenizer: JSON.parse( dec.decode( tk ) ), config: JSON.parse( dec.decode( cfg ) ), spm } );
		} )();

		// A failed download is tried again next time.
		job.catch( () => ready.delete( pair ) );
		ready.set( pair, job );
	}

	return ready.get( pair );
}

self.onmessage = async ( e ) => {
	const { id, pair, texts } = e.data || {};

	try {
		if ( ! MT_PAIRS.includes( pair ) || ! Array.isArray( texts ) ) {
			throw new Error( 'pair' );
		}

		const tr = await load( pair, id );
		const out = await tr.translate( texts.map( ( t ) => String( t ).slice( 0, 600 ) ), ( done, of ) => self.postMessage( { id, step: 'run', done, of } ) );
		self.postMessage( { id, out } );
	} catch ( err ) {
		self.postMessage( { id, error: String( ( err && err.message ) || err ) } );
	}
};
