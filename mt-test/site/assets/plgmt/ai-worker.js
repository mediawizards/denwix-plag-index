/* Denwix plagiarism checker: on-device "AI writing" score worker. Core: ai-core.js (same folder).
 *
 * desklib/ai-text-detector-v1.01 (MIT) as ONNX int8, run by ONNX Runtime Web (assets/tts/vendor/, MIT).
 * The text never leaves the visitor's device; the model (~440 MB) is fetched once from Hugging Face and
 * kept in the browser's Cache Storage.
 *
 * Messages in:  { id, text }
 * Messages out: { id, step: 'load', got, of } (bytes) | { id, step: 'run', done, of } (chunks)
 *               { id, out: { kind, pct, words, parts } } | { id, error }
 * The page passes ?w=<base of the runtime's .wasm, ending in />.
 */
import * as ort from '../tts/vendor/ort.wasm.min.mjs';
import { makeDetector, AI_FILES, AI_BASE } from './ai-core.js';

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

const CACHE = 'dnx-plgai-1';
let ready = null;

/** One model file, from Cache Storage when it is there, else from Hugging Face (then kept). */
async function file( f, onBytes ) {
	const url = AI_BASE + f;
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
	const b0 = total ? new Uint8Array( total ) : null;
	const parts = [];
	let got = 0;
	const rd = r.body.getReader();

	for ( ;; ) {
		const { done, value } = await rd.read();

		if ( done ) {
			break;
		}

		if ( b0 && got + value.length <= total ) {
			b0.set( value, got );
		} else {
			parts.push( value );
		}

		got += value.length;
		onBytes( got, total );
	}

	let b = b0;

	if ( ! b0 || got !== total ) {
		// No (or wrong) length header: join the pieces.
		b = new Uint8Array( got );
		let at = 0;

		if ( b0 ) {
			const head = Math.min( got, total );
			b.set( b0.subarray( 0, head ) );
			at = head;
		}

		for ( const p of parts ) {
			b.set( p, at );
			at += p.length;
		}
	}

	if ( cache ) {
		await cache.put( url, new Response( b, { headers: { 'Content-Type': 'application/octet-stream' } } ) ).catch( () => {} );
	}

	return b;
}

function load( id ) {
	if ( ! ready ) {
		ready = ( async () => {
			const got = {}, of = {};
			const tell = ( f ) => ( n, t ) => {
				got[ f ] = n;
				of[ f ] = t || n;
				self.postMessage( { id, step: 'load', got: Object.values( got ).reduce( ( a, x ) => a + x, 0 ), of: Object.values( of ).reduce( ( a, x ) => a + x, 0 ) } );
			};
			const [ model, tk, meta ] = await Promise.all( AI_FILES.map( ( f ) => file( f, tell( f ) ) ) );
			const dec = new TextDecoder();

			return makeDetector( ort, { model, tokenizer: JSON.parse( dec.decode( tk ) ), meta: JSON.parse( dec.decode( meta ) ) } );
		} )();

		// A failed download is tried again next time.
		ready.catch( () => ( ready = null ) );
	}

	return ready;
}

self.onmessage = async ( e ) => {
	const { id, text } = e.data || {};

	try {
		if ( 'string' !== typeof text ) {
			throw new Error( 'text' );
		}

		const det = await load( id );
		const out = await det.check( text.slice( 0, 200000 ), ( done, of ) => self.postMessage( { id, step: 'run', done, of } ) );
		self.postMessage( { id, out } );
	} catch ( err ) {
		self.postMessage( { id, error: String( ( err && err.message ) || err ) } );
	}
};
