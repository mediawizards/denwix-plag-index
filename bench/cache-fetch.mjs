// Disk-cached fetch for the benchmark: every index range and Wikipedia answer is
// fetched once, then replayed, so both engines see the same data, reruns are
// fast and repeatable, and Hugging Face / Wikipedia get as few requests as possible.
import { createHash } from 'node:crypto';
import { mkdirSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const DIR = join( dirname( fileURLToPath( import.meta.url ) ), 'cache' );
const real = globalThis.fetch;
const UA = 'DenwixPlagBench/1.0 (benchmark; low volume)';
export const stats = { hit: 0, miss: 0, wait: 0, r429: 0, wiki: 0, hf: 0 };
// Bump when that index is rebuilt.
const GENS = { '/v2/ar/': process.env.AR_GEN || '', '/v2/oa-': process.env.OA_GEN || '' };
let last = 0;
let queue = Promise.resolve();

const sleep = ( ms ) => new Promise( ( r ) => setTimeout( r, ms ) );

export function install( { offline = false } = {} ) {
	globalThis.fetch = async ( url, opts = {} ) => {
		url = String( url );
		// The paraphrase worker (POST) is asked live every time: its answer depends on the body.
		if ( opts.method && 'GET' !== opts.method ) {
			return real( url, opts );
		}

		const range = opts.headers && ( opts.headers.Range || opts.headers.range ) || '';
		// An index rebuilt on Hugging Face gets a new generation, so its old cached ranges are not reused.
		const gen = Object.entries( GENS ).filter( ( [ k, v ] ) => v && url.includes( k ) ).map( ( [ , v ] ) => v ).join( ',' );
		const key = createHash( 'sha1' ).update( url + '|' + range + ( gen ? '|' + gen : '' ) ).digest( 'hex' );
		const f = join( DIR, key.slice( 0, 2 ), key );
		// meta.json is never cached: it says whether an index exists and which spec it uses.
		const live = url.endsWith( '/meta.json' );

		if ( ! live && existsSync( f ) ) {
			stats.hit++;
			const raw = readFileSync( f );
			const n = raw.readUInt32LE( 0 );
			const meta = JSON.parse( raw.subarray( 4, 4 + n ).toString() );
			const r = new Response( raw.subarray( 4 + n ), { status: meta.status, headers: meta.headers } );
			Object.defineProperty( r, 'url', { value: url } );
			return r;
		}

		if ( offline ) {
			throw new Error( 'offline cache miss ' + url );
		}

		stats.miss++;
		stats[ url.includes( 'wikipedia.org' ) ? 'wiki' : 'hf' ]++;

		// Wikipedia rate-limits anonymous API clients: one request a second.
		// Parallel callers queue up, so the gap holds across them too.
		if ( url.includes( 'wikipedia.org' ) ) {
			await ( queue = queue.then( async () => {
				const gap = 1300 - ( Date.now() - last );
				if ( gap > 0 ) {
					stats.wait += gap;
					await sleep( gap );
				}
				last = Date.now();
			} ) );
		}

		let r;
		for ( let tries = 0; ; tries++ ) {
			// Hugging Face limits anonymous clients per IP; a CI runner is one IP, so it signs in (HF_TOKEN).
			const auth = process.env.HF_TOKEN && url.includes( 'huggingface.co' ) ? { Authorization: 'Bearer ' + process.env.HF_TOKEN } : {};
			r = await real( url, { ...opts, headers: { ...( opts.headers || {} ), 'User-Agent': UA, ...auth } } );
			if ( ( 429 === r.status || r.status >= 500 ) && tries < 8 ) {
				stats.r429++;
				await sleep( 5000 * ( tries + 1 ) );
				continue;
			}
			break;
		}

		const body = Buffer.from( await r.arrayBuffer() );

		if ( ! live && ( 200 === r.status || 206 === r.status || 404 === r.status ) ) {
			const meta = Buffer.from( JSON.stringify( { status: r.status, headers: { 'content-type': r.headers.get( 'content-type' ) || '' } } ) );
			const len = Buffer.alloc( 4 );
			len.writeUInt32LE( meta.length );
			mkdirSync( dirname( f ), { recursive: true } );
			writeFileSync( f, Buffer.concat( [ len, meta, body ] ) );
		}

		const out = new Response( body, { status: r.status, headers: { 'content-type': r.headers.get( 'content-type' ) || '' } } );
		Object.defineProperty( out, 'url', { value: url } );
		return out;
	};
}
