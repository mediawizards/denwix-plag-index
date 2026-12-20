/**
 * The plagiarism checker's engine (/plagiarism-checker/).
 *
 * WHERE THE SOURCES LIVE
 *
 * The index is a public Hugging Face dataset (mediawizards01/denwix-plag-index)
 * built by GitHub Actions from Wikipedia in six languages. The browser reads it
 * with HTTP range requests, a few kilobytes at a time, so a check costs the site
 * nothing and there is no daily cap to run out of.
 *
 * HOW A CHECK RUNS
 *
 *   1. The text becomes 5-word shingles and winnowed fingerprints (plag-fp.js).
 *      Hidden characters and look-alike letters are undone first, and quoted
 *      passages and the reference list can be left out.
 *   2. A sample of the fingerprints, more for a longer text, is looked up in
 *      the index: one 8-byte read of offsets.bin per bucket, then its records.
 *   3. The articles hit most are candidates. Their current text comes from the
 *      Wikipedia API and EVERY shingle of the visitor's text is compared with
 *      it, which gives exact highlights and removes hash collisions.
 *   4. Two copied runs from the same place in a source with one to four
 *      changed words between them are joined as a NEAR match (a swapped word,
 *      an inserted one). Near matches are counted and shown apart from exact ones.
 *
 * Pure apart from fetch (and a worker for PDFs): no DOM, so the node test can import it.
 */

import { tokens, fingerprints, shingles, cleanText, K, SPEC } from './plag-fp.js';

export { K };

export const INDEX = 'https://huggingface.co/datasets/mediawizards01/denwix-plag-index/resolve/main/v2/';
export const AI_URL = 'https://denwix-plg-ai.denwix.workers.dev/';
export const PMC_TEXT = AI_URL + 'pmc/';
export const EPMC_TEXT = AI_URL + 'epmc/'; // Europe PMC preprint full text, plain
export const LANGS = [ 'en', 'es', 'de', 'fr', 'it', 'ar' ];

const SAMPLE_MIN = 48;
const SAMPLE_MAX = 240;
const KEEP_MAX = 80; // lookups in an index that keeps one fingerprint in m.keep (PMC): each is a request
const SAMPLE_PER = 6; // one lookup per this many usable fingerprints, between the two bounds
const PAR = 24;
const MAX_CANDIDATES = 12;
const MAX_OA = 8; // research-abstract candidates, counted apart from the articles
const GAP = 4; // at most this many changed words inside a near match
const MAX_PDF_BYTES = 30 * 1024 * 1024;
const MAX_PDF_PAGES = 400;

/** Smallest number of EXACTLY copied words a source needs before it is listed. */
export const SENSITIVITY = { strict: 8, normal: 12, relaxed: 18 };

const cp = ( ...n ) => String.fromCharCode( ...n );
const CF_ALL = /\p{Cf}/gu;
const direct = new Map();
const metas = new Map();

/* -------------------------------------------------------------- the index */

// Index files never change during a visit, and the translated-copy step looks the same text up several
// times (each round, then the final pass): answered ranges are kept, up to RANGE_KEEP bytes, oldest out first.
const RANGE_KEEP = 16 * 1024 * 1024;
const ranges = new Map();
const sizes = new Map();
let rangeBytes = 0;

async function range( path, a, b, signal ) {
	const k = path + '|' + a + '|' + b;
	let p = ranges.get( k );

	if ( p ) {
		ranges.delete( k ); // most recently used goes last
		ranges.set( k, p );
	} else {
		p = fetchRange( path, a, b, signal );
		ranges.set( k, p );
		p.then( ( v ) => {
			if ( ranges.get( k ) !== p ) {
				return;
			}

			sizes.set( k, v.byteLength );
			rangeBytes += v.byteLength;

			for ( const old of [ ...ranges.keys() ] ) {
				if ( rangeBytes <= RANGE_KEEP || old === k ) {
					break;
				}

				if ( sizes.has( old ) ) { // a request still on its way has no size yet and stays
					rangeBytes -= sizes.get( old );
					sizes.delete( old );
					ranges.delete( old );
				}
			}
		}, () => ranges.get( k ) === p && ranges.delete( k ) );
	}

	try {
		return await p;
	} catch ( e ) {
		// A shared request stopped by another check's Cancel: this check was not cancelled, so ask again.
		if ( 'AbortError' === e.name && ! signal?.aborted ) {
			return fetchRange( path, a, b, signal );
		}

		throw e;
	}
}

async function fetchRange( path, a, b, signal ) {
	const opts = { headers: { Range: 'bytes=' + a + '-' + b }, signal };
	const cdn = direct.get( path );

	if ( cdn ) {
		try {
			const r = await fetch( cdn, opts );

			if ( 206 === r.status ) {
				return new DataView( await r.arrayBuffer() );
			}
		} catch ( e ) {
			if ( 'AbortError' === e.name ) {
				throw e;
			}
		}

		// The signed CDN address expires after a while; ask for a fresh one.
		direct.delete( path );
	}

	let r = await fetch( INDEX + path, opts );

	// Hugging Face slows a busy address down with 429: wait a little and ask again.
	for ( let tries = 1; ( 429 === r.status || r.status >= 500 ) && tries <= 3; tries++ ) {
		await new Promise( ( ok ) => setTimeout( ok, 1500 * tries ) );
		r = await fetch( INDEX + path, opts );
	}

	if ( 206 !== r.status ) {
		throw new Error( 'index ' + r.status );
	}

	if ( r.url && r.url !== INDEX + path ) {
		direct.set( path, r.url );
	}

	return new DataView( await r.arrayBuffer() );
}

/** Plain text of a PubMed Central OA article, or '' (the index hits still mark what they can). */
async function pmcText( id, signal ) {
	try {
		const r = await fetch( ( id.startsWith( 'PPR' ) ? EPMC_TEXT : PMC_TEXT ) + id, { signal } );
		return r.ok ? await r.text() : '';
	} catch ( e ) {
		if ( 'AbortError' === e.name ) {
			throw e;
		}

		return '';
	}
}

/** The language's meta.json, or null while that index is not built yet. */
export async function indexMeta( lang, signal ) {
	if ( metas.has( lang ) ) {
		return metas.get( lang );
	}

	let m = null;

	try {
		// A busy Hugging Face answers 429: wait and ask again, or the whole index would be skipped.
		for ( let tries = 0; ; tries++ ) {
			const r = await fetch( INDEX + lang + '/meta.json', { signal } );

			if ( ( 429 === r.status || r.status >= 500 ) && tries < 3 ) {
				await new Promise( ( ok ) => setTimeout( ok, 1500 * ( tries + 1 ) ) );
				continue;
			}

			m = r.ok ? await r.json() : null;
			break;
		}
	} catch ( e ) {
		if ( 'AbortError' === e.name ) {
			throw e;
		}
	}

	// version = the index format (2). Metas published by promote.py before 2026-12-13 evening held the publish
	// count there instead (3, 1, ...): an index with 'updated' is format 2 whatever that field says.
	if ( m && 2 !== m.version && m.updated && m.bb ) {
		m.version = 2;
	}

	if ( m && 2 === m.version && Array.isArray( m.part_starts ) ) {
		metas.set( lang, m );
		return m;
	}

	if ( m && 2 === m.version ) {
		// Built before part_starts was written: every part starts where the last ended.
		m.part_starts = null;
		metas.set( lang, m );
		return m;
	}

	return null;
}

async function pool( jobs, fn, par = PAR ) {
	const out = new Array( jobs.length );
	let next = 0;

	await Promise.all( Array.from( { length: Math.min( par, jobs.length ) }, async () => {
		while ( next < jobs.length ) {
			const i = next++;
			out[ i ] = await fn( jobs[ i ], i );
		}
	} ) );

	return out;
}

async function partStart( m, lang, part, signal ) {
	if ( m.part_starts ) {
		return m.part_starts[ part ];
	}

	const v = await range( lang + '/offsets.bin', part * 65536 * 4, part * 65536 * 4 + 3, signal );
	return v.getUint32( 0, true );
}

/** Look fingerprints up; returns Map(docid -> Set of token positions where a hit starts). */
async function lookup( lang, m, fps, sample, signal, onStep ) {
	const bb = BigInt( m.bb );
	const mask = ( 1n << bb ) - 1n;
	const want = new Map();

	for ( const i of sample ) {
		const f = fps[ i ].fp;
		const b = Number( f & mask );
		const k = Number( ( f >> bb ) & 0xFFFFFFFFn );

		if ( ! want.has( b ) ) {
			want.set( b, new Map() );
		}

		const keys = want.get( b );

		if ( ! keys.has( k ) ) {
			keys.set( k, [] );
		}

		keys.get( k ).push( fps[ i ].pos );
	}

	const hits = new Map();
	const buckets = [ ...want.keys() ];
	const shift = m.bb - 4;
	let done = 0;

	await pool( buckets, async ( b ) => {
		const o = await range( lang + '/offsets.bin', b * 4, b * 4 + 7, signal );
		const lo = o.getUint32( 0, true );
		const hi = o.getUint32( 4, true );

		if ( hi > lo ) {
			const part = b >> shift;
			const start = await partStart( m, lang, part, signal );
			const v = await range( lang + '/fp-' + String( part ).padStart( 2, '0' ) + '.bin', ( lo - start ) * 8, ( hi - start ) * 8 - 1, signal );
			const keys = want.get( b );

			for ( let at = 0; at + 8 <= v.byteLength; at += 8 ) {
				const where = keys.get( v.getUint32( at, true ) );

				if ( where ) {
					const d = v.getUint32( at + 4, true );

					if ( ! hits.has( d ) ) {
						hits.set( d, new Set() );
					}

					where.forEach( ( pos ) => hits.get( d ).add( pos ) );
				}
			}
		}

		onStep( ++done / buckets.length );
	} );

	return hits;
}

async function title( lang, d, signal ) {
	const shard = String( d >>> 20 ).padStart( 3, '0' );
	const local = d & 0xFFFFF;
	const ix = await range( lang + '/docs/' + shard + '.idx', local * 4, local * 4 + 7, signal );
	const a = ix.getUint32( 0, true );
	const b = ix.getUint32( 4, true );
	const v = await range( lang + '/docs/' + shard + '.txt', a, b - 2, signal );

	return new TextDecoder().decode( v );
}

/** The page's current plain text from the Wikimedia API ('' when it is gone). host: en.wikipedia.org, en.wikisource.org ... */
async function wikiText( host, t, signal ) {
	const u = 'https://' + host + '/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&formatversion=2&origin=*&titles=' + encodeURIComponent( t );

	try {
		const j = await ( await fetch( u, { signal } ) ).json();
		const p = j && j.query && j.query.pages && j.query.pages[ 0 ];
		return ( p && p.extract ) || '';
	} catch ( e ) {
		if ( 'AbortError' === e.name ) {
			throw e;
		}

		return '';
	}
}

/* ------------------------------------------------------------ preparing */

const QUOTES = [ [ '"', '"' ], [ cp( 0x201C ), cp( 0x201D ) ], [ cp( 0xAB ), cp( 0xBB ) ], [ cp( 0x201E ), cp( 0x201C ) ] ];

/** [start, end) ranges of quoted passages, so a cited quote can be left out. */
export function quotedSpans( s ) {
	const spans = [];

	for ( const [ open, close ] of QUOTES ) {
		let at = 0;

		while ( true ) {
			const a = s.indexOf( open, at );

			if ( -1 === a ) {
				break;
			}

			const b = s.indexOf( close, a + 1 );

			if ( -1 === b || b - a > 2000 ) {
				break;
			}

			spans.push( [ a, b + 1 ] );
			at = b + 1;
		}
	}

	return spans;
}

/*
 * Headings that start a reference list, in the six languages. A heading counts
 * only on a line of its own (an optional number or # before it, a colon after)
 * and only in the last 60% of the text, so a table of contents is not taken
 * for the list itself.
 */
const REF_WORDS = [
	'references', 'reference list', 'bibliography', 'works cited', 'works consulted', 'literature cited', 'sources', 'sources cited', 'citations',
	'referencias', 'referencias bibliogr' + cp( 0xE1 ) + 'ficas', 'bibliograf' + cp( 0xED ) + 'a', 'obras citadas', 'fuentes',
	'literatur', 'literaturverzeichnis', 'literaturangaben', 'quellen', 'quellenverzeichnis', 'quellenangaben', 'bibliografie',
	'r' + cp( 0xE9 ) + 'f' + cp( 0xE9 ) + 'rences', 'r' + cp( 0xE9 ) + 'f' + cp( 0xE9 ) + 'rences bibliographiques', 'bibliographie', 'ouvrages cit' + cp( 0xE9 ) + 's',
	'bibliografia', 'riferimenti', 'riferimenti bibliografici', 'fonti', 'opere citate',
	cp( 0x627, 0x644, 0x645, 0x631, 0x627, 0x62C, 0x639 ), // al-maraji'
	cp( 0x627, 0x644, 0x645, 0x635, 0x627, 0x62F, 0x631 ), // al-masadir
	cp( 0x642, 0x627, 0x626, 0x645, 0x629, 0x20, 0x627, 0x644, 0x645, 0x631, 0x627, 0x62C, 0x639 ), // qa'imat al-maraji'
	cp( 0x642, 0x627, 0x626, 0x645, 0x629, 0x20, 0x627, 0x644, 0x645, 0x635, 0x627, 0x62F, 0x631 ), // qa'imat al-masadir
	cp( 0x627, 0x644, 0x645, 0x635, 0x627, 0x62F, 0x631, 0x20, 0x648, 0x627, 0x644, 0x645, 0x631, 0x627, 0x62C, 0x639 ),
	cp( 0x627, 0x644, 0x645, 0x631, 0x627, 0x62C, 0x639, 0x20, 0x648, 0x627, 0x644, 0x645, 0x635, 0x627, 0x62F, 0x631 ),
];
const REF_HEAD = new RegExp( '^[ \\t]*(?:#{1,6}[ \\t]*)?(?:(?:[0-9]+|[IVXLC]+)[.)]?[ \\t]+)?(?:' + REF_WORDS.join( '|' ) + ')[ \\t]*:?[ \\t]*$', 'gimu' );

/** Where the reference list starts in the NFKC text, or -1. */
export function refsStart( s ) {
	const min = s.length * 0.4;

	for ( const m of s.matchAll( REF_HEAD ) ) {
		if ( m.index >= min ) {
			return m.index;
		}
	}

	return -1;
}

/** Sentence ranges over the NFKC text, for the sentence-by-sentence view. */
export function sentences( s ) {
	const out = [];
	const stops = '.!?' + cp( 0x3002, 0x61F );
	const re = new RegExp( '[^' + stops + '\n]+[' + stops + ']*', 'gu' );

	for ( const m of s.matchAll( re ) ) {
		const text = m[ 0 ].trim();

		if ( text ) {
			const i = m.index + m[ 0 ].indexOf( text );
			out.push( { i, e: i + text.length, text } );
		}
	}

	return out;
}

const COMMON = {
	en: [ 'the', 'and', 'of', 'to', 'is', 'that', 'with', 'for', 'was', 'this', 'are', 'it' ],
	es: [ 'el', 'la', 'de', 'que', 'y', 'los', 'las', 'del', 'por', 'una', 'para', 'con' ],
	de: [ 'der', 'die', 'und', 'das', 'ist', 'nicht', 'mit', 'den', 'sich', 'auch', 'ein', 'eine' ],
	fr: [ 'le', 'la', 'les', 'et', 'des', 'est', 'une', 'du', 'que', 'pour', 'dans', 'pas' ],
	it: [ 'il', 'di', 'che', 'e', 'la', 'per', 'un', 'una', 'non', 'sono', 'della', 'gli' ],
};

/** Guess the text's language: Arabic by its script, the rest by their commonest words. */
export function detectLang( text ) {
	const sample = String( text || '' ).slice( 0, 20000 );
	const arabic = ( sample.match( /\p{Script=Arabic}/gu ) || [] ).length;
	const latin = ( sample.match( /\p{Script=Latin}/gu ) || [] ).length;

	if ( arabic > latin ) {
		return 'ar';
	}

	const words = tokens( sample ).toks.map( ( t ) => t.w );
	let best = 'en';
	let top = 0;

	for ( const [ lang, list ] of Object.entries( COMMON ) ) {
		const set = new Set( list );
		const n = words.reduce( ( a, w ) => a + ( set.has( w ) ? 1 : 0 ), 0 );

		if ( n > top ) {
			top = n;
			best = lang;
		}
	}

	return best;
}

/** Counts for the side panel, so they agree with what the check uses. */
export function textStats( text ) {
	const { toks } = tokens( text );
	const words = toks.length;

	return { words, chars: String( text || '' ).length, minutes: Math.max( 1, Math.round( words / 230 ) ), fingerprints: Math.max( 0, words - K + 1 ) };
}

/**
 * Words that were tampered with to dodge a checker: an invisible character
 * inside a word, or Cyrillic/Greek look-alikes standing in for Latin letters.
 * Both are undone before matching; this only reports them.
 */
function suspicious( s, toks ) {
	const hidden = new Map();
	const look = new Map();

	for ( const t of toks ) {
		if ( t.cf && ! hidden.has( t.i ) ) {
			hidden.set( t.i, s.slice( t.i, t.e ).replace( CF_ALL, cp( 0xB7 ) ) );
		}

		if ( t.hg && ! look.has( t.i ) ) {
			look.set( t.i, s.slice( t.i, t.e ) );
		}
	}

	const top = ( m ) => [ ...new Set( m.values() ) ].slice( 0, 6 );

	return { hidden: hidden.size, look: look.size, hiddenWords: top( hidden ), lookWords: top( look ) };
}

/**
 * Tokens, the words left out (quotes, reference list), every shingle hash and
 * whether each shingle may count (it touches no left-out word).
 */
function prepare( text, opts = {} ) {
	const { s, toks } = tokens( text );
	const skip = new Uint8Array( toks.length );
	const spans = opts.quotes ? quotedSpans( s ) : [];
	const refAt = opts.refs ? refsStart( s ) : -1;

	if ( spans.length || refAt >= 0 ) {
		toks.forEach( ( t, i ) => {
			if ( ( refAt >= 0 && t.i >= refAt ) || spans.some( ( [ a, b ] ) => t.i >= a && t.e <= b ) ) {
				skip[ i ] = 1;
			}
		} );
	}

	const hs = shingles( toks );
	const ok = new Uint8Array( hs.length );
	let bad = 0;

	// A sliding count of left-out words inside the K-word window.
	for ( let i = 0; i < toks.length; i++ ) {
		bad += skip[ i ];

		if ( i >= K ) {
			bad -= skip[ i - K ];
		}

		if ( i >= K - 1 ) {
			ok[ i - K + 1 ] = bad ? 0 : 1;
		}
	}

	return { s, toks, skip, hs, ok, refAt, flags: suspicious( s, toks ) };
}

function evenly( list, n ) {
	if ( list.length <= n ) {
		return list.slice();
	}

	return [ ...new Set( Array.from( { length: n }, ( _, i ) => list[ Math.floor( i * list.length / n ) ] ) ) ];
}

/* ------------------------------------------------------------- matching */

/** Shingle hash -> where it sits in a source (first few places only). */
function placesOf( hs ) {
	const at = new Map();

	hs.forEach( ( h, j ) => {
		const list = at.get( h );

		if ( ! list ) {
			at.set( h, [ j ] );
		} else if ( list.length < 8 ) {
			list.push( j );
		}
	} );

	return at;
}

/**
 * Mark the words of one text that a source shares: 1 = inside an exactly
 * shared 5-word run, 2 = a near match (one to GAP words between two exact
 * runs that sit at the same place in the source, in the same order).
 */
function markWith( hs, ok, skip, words, at ) {
	const mark = new Uint8Array( words );
	let prevI = -1;
	let prevS = -1;

	for ( let i = 0; i < hs.length; i++ ) {
		if ( ! ok[ i ] ) {
			continue;
		}

		const list = at.get( hs[ i ] );

		if ( ! list ) {
			continue;
		}

		let sp = list[ 0 ];

		if ( prevI >= 0 ) {
			// Of a shingle's places in the source, take the one that continues the last run.
			const want = prevS + ( i - prevI );
			sp = list.reduce( ( best, x ) => ( Math.abs( x - want ) < Math.abs( best - want ) ? x : best ), list[ 0 ] );

			const from = prevI + K;
			const gap = i - from;
			const d = sp - prevS;

			if ( gap >= 1 && gap <= GAP && d > 0 && Math.abs( d - ( i - prevI ) ) <= GAP ) {
				for ( let w = from; w < i; w++ ) {
					if ( ! skip[ w ] && ! mark[ w ] ) {
						mark[ w ] = 2;
					}
				}
			}
		}

		mark.fill( 1, i, i + K );
		prevI = i;
		prevS = sp;
	}

	return mark;
}

const markSource = ( p, text ) => markWith( p.hs, p.ok, p.skip, p.toks.length, placesOf( shingles( tokens( text ).toks ) ) );
const exactCount = ( mark ) => mark.reduce( ( a, v ) => a + ( 1 === v ? 1 : 0 ), 0 );

/* ------------------------------------------------- growing index hits */

const R_DENSE = 24; // words either side of a hit whose fingerprints are looked up too
const MAX_DENSE = 400; // most extra fingerprints one check looks up per index
const PROBE = 40; // tied candidates probed before the best are verified
const PROBE_BUDGET = 120; // fingerprints that probe may look up per index

const hostOf = ( url ) => {
	try {
		return new URL( url ).host;
	} catch ( e ) {
		return '';
	}
};

/**
 * A source known only from the index (an abstract, or an article changed since
 * the dump): look up every fingerprint near its hits, then near the new hits,
 * until nothing new turns up. targets: Map(docid -> Set of hit positions), grown in place.
 */
async function grow( x, targets, p, signal, { budget = MAX_DENSE, radius = R_DENSE, rounds = 8 } = {} ) {
	let fresh = new Map( [ ...targets ].map( ( [ d, s ] ) => [ d, [ ...s ] ] ) );

	for ( let round = 0; round < rounds && budget > 0 && fresh.size; round++ ) {
		const near = [ ...new Set( [ ...fresh.values() ].flat() ) ];
		const dist = [];

		x.fps.forEach( ( f, i ) => {
			if ( x.looked.has( i ) || ! p.ok[ f.pos ] ) {
				return;
			}

			const gap = near.reduce( ( m, h ) => Math.min( m, Math.abs( h - f.pos ) ), Infinity );

			if ( gap <= radius ) {
				dist.push( [ gap, i ] );
			}
		} );

		// Closest to a hit first, so a small budget is spent where a match most likely continues.
		const want = dist.sort( ( a, b ) => a[ 0 ] - b[ 0 ] ).slice( 0, budget ).map( ( [ , i ] ) => i );

		if ( ! want.length ) {
			break;
		}

		budget -= want.length;
		want.forEach( ( i ) => x.looked.add( i ) );

		const h = await lookup( x.name, x.m, x.fps, want, signal, () => {} );
		fresh = new Map();

		for ( const [ d, s ] of targets ) {
			const add = [ ...( h.get( d ) || [] ) ].filter( ( pos ) => ! s.has( pos ) );

			add.forEach( ( pos ) => s.add( pos ) );

			if ( add.length ) {
				fresh.set( d, add );
			}
		}
	}
}

/** Mark the shingles at the given positions, then the short gaps between them as near matches. */
function fillDense( mark, at, p ) {
	for ( const pos of at ) {
		if ( p.ok[ pos ] ) {
			mark.fill( 1, pos, Math.min( mark.length, pos + K ) );
		}
	}

	let last = -1;

	for ( let w = 0; w < mark.length; w++ ) {
		if ( 1 !== mark[ w ] ) {
			continue;
		}

		if ( last >= 0 && w - last - 1 >= 1 && w - last - 1 <= GAP ) {
			for ( let g = last + 1; g < w; g++ ) {
				if ( ! mark[ g ] && ! p.skip[ g ] ) {
					mark[ g ] = 2;
				}
			}
		}

		last = w;
	}
}

/* ---------------------------------------------------------------- check */

/**
 * Check text against one language's index.
 *
 * opts: lang, quotes (leave quoted passages out), refs (leave the reference
 * list out), minHits (fewest exact words per source), sample, extra (premium
 * web search: a function of the prepared text that resolves to { pages }).
 * onProgress( fraction, stage ) where stage is 'index', 'sources' or 'web'.
 */
/**
 * The indexes a check reads: Wikipedia, research abstracts (OpenAlex; arXiv: 'arxiv' holds the English
 * abstracts, 'arxiv-x' the few in our other languages), PMC and Europe PMC full text, the smaller open
 * sources (x-) and the open web + news (cc-). An index that is not built yet is skipped.
 */
function defaultIndexes( lang ) {
	return [ lang, 'oa-' + lang, 'en' === lang ? 'arxiv' : 'arxiv-x', 'pmc', 'epmc', 'x-' + lang, 'cc-' + lang ];
}

/**
 * When the indexes this language uses were last updated (v2/status.json, written by promote.py on every
 * automatic update; older indexes fall back to their meta.json build date).
 * Returns { date: 'YYYY-MM-DD', list: [ { name, date, version, docs } ] } or null.
 */
export async function dataStatus( lang, signal ) {
	const names = defaultIndexes( lang );
	let st = null;

	try {
		const r = await fetch( INDEX + 'status.json', { signal } );
		st = r.ok ? await r.json() : null;
	} catch ( e ) {
		st = null;
	}

	const list = [];

	for ( const n of names ) {
		const s = st && st.indexes && st.indexes[ n ];
		const m = s ? null : ( n === lang ? await indexMeta( n, signal ) : null );
		const date = String( ( s && ( s.updated || s.built ) ) || ( m && m.built ) || '' ).slice( 0, 10 );

		if ( date ) {
			list.push( { name: n, date, version: ( s && ( s.update || s.version ) ) || 1, docs: ( s && s.documents ) || 0 } );
		}
	}

	return list.length ? { date: list.map( ( x ) => x.date ).sort().pop(), list } : null;
}

export async function check( text, opts = {}, onProgress = () => {}, signal = undefined ) {
	const t0 = Date.now();
	const lang = LANGS.includes( opts.lang ) ? opts.lang : 'en';
	const minWords = opts.minHits || SENSITIVITY.normal;
	const p = prepare( text, { quotes: !! opts.quotes, refs: !! opts.refs } );
	const words = p.toks.length;

	if ( ! p.ok.some( Boolean ) ) {
		return finish( p, [], lang, t0, true );
	}

	// Live web pages (premium) are fetched by the server while the index is read here.
	const webJob = opts.extra ? opts.extra( p ).catch( ( e ) => ( { error: e } ) ) : null;
	// Documents saved to Denwix's student repository (fingerprints only), asked while the index is read.
	const repoJob = false !== opts.repo ? repoMatch( p, opts, signal ).catch( ( e ) => {
		if ( 'AbortError' === e.name ) {
			throw e;
		}

		return [];
	} ) : null;
	// Wikipedia, plus the research abstracts (OpenAlex) where that index is built.
	// x-<lang>: one index for the smaller open sources (Wikisource, Wikibooks, Wikinews, Gutenberg, Stack Exchange);
	// cc-<lang>: the open web (Common Crawl). An index that is not built yet is skipped.
	const names = ( opts.indexes || defaultIndexes( lang ) );
	const metaList = await Promise.all( names.map( ( n ) => indexMeta( n, signal ) ) );
	// 'oa' marks the indexes whose docs are "title<TAB>url": OpenAlex abstracts and PMC full-text journals.
	const ixs = names.map( ( name, i ) => ( { name, m: metaList[ i ], oa: name.startsWith( 'oa-' ) || 'pmc' === name || 'epmc' === name || /\t/.test( ( metaList[ i ] || {} ).docs || '' ),
		kind: 'pmc' === name || 'epmc' === name ? name : ( name.startsWith( 'oa-' ) || 'oa' === ( metaList[ i ] || {} ).kind ? 'oa' : 'site' ) } ) ).filter( ( x ) => x.m );

	if ( ! ixs.length && ! webJob ) {
		const err = new Error( 'no index' );
		err.code = 'noindex';
		throw err;
	}

	const steps = new Array( ixs.length ).fill( 0 );

	await Promise.all( ixs.map( async ( x, n ) => {
		// An index built before spec v3 holds Arabic words unfolded: look those up in their old form.
		x.fps = fingerprints( p.toks, ! ( x.m.spec >= SPEC ) );

		// An index that stores one fingerprint in 'keep' (PMC full text): drop the rest, and look up every one left.
		if ( x.m.keep > 1 ) {
			const bb = BigInt( x.m.bb ), keep = BigInt( x.m.keep );
			x.fps = x.fps.filter( ( f ) => 0n === ( ( f.fp >> bb ) & 0xFFFFFFFFn ) % keep );
		}

		const usable = x.fps.map( ( f, i ) => i ).filter( ( i ) => p.ok[ x.fps[ i ].pos ] );
		const want = x.m.keep > 1 ? evenly( usable, KEEP_MAX ) : evenly( usable, opts.sample || Math.min( SAMPLE_MAX, Math.max( SAMPLE_MIN, Math.round( usable.length / SAMPLE_PER ) ) ) );

		x.looked = new Set( want );
		x.hits = await lookup( x.name, x.m, x.fps, want, signal, ( f ) => {
			steps[ n ] = f;
			onProgress( 0.7 * steps.reduce( ( a, b ) => a + b, 0 ) / ixs.length, 'index' );
		} );
	} ) );

	// Many sources tied on one or two hits (a disguised copy leaves few intact shingles): which of them
	// gets verified must not be luck. Probe the fingerprints right next to each one's hits and rank again.
	await Promise.all( ixs.map( async ( x ) => {
		const cap = x.oa ? MAX_OA : MAX_CANDIDATES;
		const ranked = [ ...x.hits ].sort( ( a, b ) => b[ 1 ].size - a[ 1 ].size );

		if ( ranked.length > cap && ranked[ cap - 1 ][ 1 ].size === ranked[ cap ][ 1 ].size ) {
			const probe = new Map( ranked.slice( 0, PROBE ).map( ( [ d, s ] ) => [ d, s ] ) );
			await grow( x, probe, p, signal, { budget: PROBE_BUDGET, radius: 12, rounds: 1 } );
		}
	} ) );

	// Each index keeps its own best candidates, so a crowd of weak abstract hits never pushes out the article.
	const cands = ixs.flatMap( ( x ) => [ ...x.hits ].map( ( [ d, starts ] ) => ( { x, d, starts } ) )
		.sort( ( a, b ) => b.starts.size - a.starts.size || a.d - b.d ).slice( 0, x.oa ? MAX_OA : MAX_CANDIDATES ) );
	let done = 0;

	const found = await pool( cands, async ( c ) => {
		const line = await title( c.x.name, c.d, signal );
		let src;

		if ( c.x.oa ) {
			const [ name, url ] = line.split( '\t' );
			src = { title: name || url, url, mark: new Uint8Array( p.toks.length ), kind: c.x.kind, host: hostOf( url ) };

			// A PMC article's full text comes through Denwix's worker (the NLM bucket sends no CORS headers).
			const id = ( 'pmc' === c.x.kind && ( url.match( /PMC\d+/ ) || [] )[ 0 ] ) || ( 'epmc' === c.x.kind && ( url.match( /PPR\d+/ ) || [] )[ 0 ] );

			if ( id ) {
				src.text = await pmcText( id, signal );
				src.mark = markSource( p, src.text );
			}

			// Wikisource / Wikibooks / Wikinews pages: current text from the Wikimedia API (it allows CORS).
			const wm = url && url.match( /^https:\/\/([a-z-]+\.(?:wikisource|wikibooks|wikinews)\.org)\/wiki\// );

			if ( wm ) {
				src.text = await wikiText( wm[ 1 ], name, signal );
				src.mark = markSource( p, src.text );
			}
		} else {
			const host = c.x.m.host || lang + '.wikipedia.org';
			const text = await wikiText( host, line, signal );
			src = { title: line, url: 'https://' + host + '/wiki/' + encodeURIComponent( line.replace( / /g, '_' ) ), mark: markSource( p, text ), kind: 'wiki' === c.x.m.kind || ! c.x.m.host ? 'wiki' : 'site', host, text };
		}

		// Index hits the source text did not explain (no text, or the article changed since the dump):
		// look up the fingerprints around them too, so the whole shared passage is found.
		c.grow = new Set( [ ...c.starts ].filter( ( pos ) => p.ok[ pos ] && ! src.mark[ pos ] ) );
		onProgress( 0.7 + 0.2 * ++done / Math.max( 1, cands.length ), 'sources' );

		return src;
	}, MAX_CANDIDATES );

	for ( const x of ixs ) {
		const mine = cands.map( ( c, n ) => ( { c, n } ) ).filter( ( { c } ) => c.x === x && c.grow.size );

		if ( ! mine.length ) {
			continue;
		}

		const targets = new Map( mine.map( ( { c } ) => [ c.d, c.grow ] ) );
		await grow( x, targets, p, signal );

		for ( const { c, n } of mine ) {
			fillDense( found[ n ].mark, targets.get( c.d ), p );
		}
	}

	onProgress( 0.92, 'sources' );

	let web = null;

	if ( webJob ) {
		onProgress( 0.9, 'web' );
		web = await webJob;

		for ( const page of ( web && Array.isArray( web.pages ) ) ? web.pages : [] ) {
			const mark = markSource( p, page.text || '' );

			// The same article twice (Wikipedia found by Google too): merge into one.
			const twin = found.find( ( f ) => f.url === page.url );

			if ( twin ) {
				mark.forEach( ( v, w ) => {
					if ( 1 === v || ( 2 === v && ! twin.mark[ w ] ) ) {
						twin.mark[ w ] = v;
					}
				} );
			} else {
				found.push( { title: page.title || page.host, url: page.url, mark, kind: 'web', host: page.host, text: page.text || '' } );
			}
		}
	}

	const kept = found.filter( ( x ) => exactCount( x.mark ) >= minWords );

	// Copied from another language: the unmatched sentences are translated into the other five
	// languages (m2m100 on Denwix's worker) and looked up in those Wikipedia indexes.
	// Paid codes only (opts.xlang = the code); the worker keeps a daily limit per code and in all.
	// Free: opts.mt translates on the visitor's own device into one language (opts.mtTo), no quota.
	let xlangLimit = '';

	if ( opts.xlang || ( opts.mt && opts.mtTo && opts.mtTo !== lang ) ) {
		onProgress( 0.93, 'sources' );
		const xs = await xlang( p, kept, lang, { ...opts, onLimit: ( l ) => {
			xlangLimit = l;
		} }, signal ).catch( ( e ) => {
			if ( 'AbortError' === e.name ) {
				throw e;
			}

			return [];
		} );
		kept.push( ...xs );
	}

	// Sentences said again in other words, compared by meaning with the sources already found.
	if ( false !== opts.paraphrase && kept.some( ( x ) => x.text ) ) {
		onProgress( 0.95, 'sources' );
		await paraphrase( p, kept, signal ).catch( ( e ) => {
			if ( 'AbortError' === e.name ) {
				throw e;
			}
		} );
	}

	if ( repoJob ) {
		kept.push( ...( await repoJob ) );
	}

	const out = finish( p, kept, lang, t0, false );
	out.web = web;
	out.words = words;
	out.xlangLimit = xlangLimit;

	return out;
}

/* ----------------------------------------------------------- student repository */

export const REPO_URL = AI_URL + 'repo/';
const REPO_KEEP = 4n; // one fingerprint in 4 is saved and looked up
const REPO_LOOK = 400; // most fingerprints sent per check
const REPO_FILL = 32; // words between two hits of the same saved document that count as matched too (1 fingerprint in 4 is kept, so hits are ~10 words apart)

/** The fingerprints the repository works with: [{h: hex, pos}] (one in REPO_KEEP, words not left out). */
export function repoFingerprints( p ) {
	return fingerprints( p.toks ).filter( ( f ) => p.ok[ f.pos ] && 0n === ( ( f.fp >> 20n ) % REPO_KEEP ) )
		.map( ( f ) => ( { h: f.fp.toString( 16 ).padStart( 16, '0' ), pos: f.pos } ) );
}

async function repoPost( op, body, opts, signal ) {
	const r = await fetch( ( opts.repoUrl || REPO_URL ) + op, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify( body ), signal } );
	return r.ok ? r.json() : { error: 'http ' + r.status };
}

async function repoMatch( p, opts, signal ) {
	const all = repoFingerprints( p );
	const send = evenly( all.map( ( _, i ) => i ), REPO_LOOK ).map( ( i ) => all[ i ] );

	if ( send.length < 10 ) {
		return [];
	}

	const res = await repoPost( 'match', { fps: send.map( ( f ) => f.h ), mine: opts.repoMine || [] }, opts, signal );
	const minWords = opts.minHits || SENSITIVITY.normal;

	return ( res.docs || [] ).map( ( d ) => {
		const hits = new Set( d.hits );
		const at = send.filter( ( f ) => hits.has( f.h.slice( 0, 13 ) ) ).map( ( f ) => f.pos ).sort( ( a, b ) => a - b );
		const mark = new Uint8Array( p.toks.length );

		at.forEach( ( pos, i ) => {
			mark.fill( 1, pos, Math.min( mark.length, pos + K ) );
			const next = at[ i + 1 ];

			// Only 1 fingerprint in 4 is kept: words between two close hits of the same document belong to the copy.
			if ( undefined !== next && next - pos <= REPO_FILL ) {
				mark.fill( 1, pos, next );
			}
		} );

		p.skip.forEach( ( v, w ) => {
			if ( v ) {
				mark[ w ] = 0;
			}
		} );

		return { title: d.day, url: '', kind: 'repo', host: 'denwix.com', day: d.day, mark, text: '', exactish: exactCount( mark ) >= minWords };
	} ).filter( ( x ) => x.exactish );
}

/** Save the document's fingerprints (never its text). Resolves to {id, code} or {error}. */
export async function repoSave( text, opts = {} ) {
	const p = prepare( text, { quotes: !! opts.quotes, refs: !! opts.refs } );
	const fps = repoFingerprints( p );

	return repoPost( 'add', { fps: fps.map( ( f ) => f.h ), lang: opts.lang || 'xx', words: p.toks.length }, opts );
}

/** Delete a saved document by its removal code. Resolves to {deleted: 0|1, id}. */
export function repoDelete( code, opts = {} ) {
	return repoPost( 'del', { code }, opts );
}

/* ----------------------------------------------------------- cross-language */

export const TR_URL = AI_URL + 'tr';
const XL_SENT = 12; // sentences translated per check (the free translation quota is per day)
const XL_FREE_MAX = 200; // most sentences translated on the visitor's device (about 4,000 words, ~40 s)
const XL_SAMPLE = 40; // index lookups per language for the translated text
const XL_MIN = 0.4; // share of a translated sentence the source must match to mark the user's sentence
const XL_FIND = 6; // exact words that make a lead worth growing (the final bar is the normal one)
const XL_SENTS_MIN = 2; // a cross-language source must match at least this many of the user's sentences
const XL_NEAR = 4; // sentences either side of a cross-language hit translated next
const XL_MORE = 24; // most extra sentences per round (one language only)

/** Sentences of 8+ words that nothing marked yet and that are not quoted/reference text. */
function openSentences( p, found ) {
	const marked = new Uint8Array( p.toks.length );
	found.forEach( ( f ) => f.mark.forEach( ( v, w ) => {
		if ( v ) {
			marked[ w ] = 1;
		}
	} ) );

	const out = [];
	let ti = 0;

	for ( const st of paraSentences( p.s ) ) {
		while ( ti < p.toks.length && p.toks[ ti ].i < st.a ) {
			ti++;
		}

		let tj = ti, hit = 0, skipped = 0;

		while ( tj < p.toks.length && p.toks[ tj ].i < st.b ) {
			hit += marked[ tj ];
			skipped += p.skip[ tj ];
			tj++;
		}

		if ( tj - ti >= 8 && ! skipped && hit / ( tj - ti ) <= 0.3 ) {
			out.push( { from: ti, to: tj, t: st.t } );
		}
	}

	return out;
}

async function xlang( p, found, lang, opts, signal ) {
	const open = openSentences( p, found );
	// On the visitor's device there is no quota: every open sentence is translated (up to XL_FREE_MAX).
	const first = opts.xlang ? evenly( open.map( ( _, i ) => i ), XL_SENT ) : open.map( ( _, i ) => i ).slice( 0, XL_FREE_MAX );

	if ( ! first.length ) {
		return [];
	}

	// One job id per check: the worker counts the check once, however many calls it makes.
	const job = [ ...crypto.getRandomValues( new Uint8Array( 8 ) ) ].map( ( x ) => x.toString( 16 ).padStart( 2, '0' ) ).join( '' );
	let stop = false;

	// Translate open[idx] into tgts. Returns {L: [{idx: [...], t}]} (the worker may join neighbours), or null.
	const tr = async ( idx, tgts ) => {
		if ( stop ) {
			return null;
		}

		// On this device (Opus-MT in a worker): one sentence per unit, nothing sent anywhere.
		if ( ! opts.xlang && opts.mt ) {
			const res = {};

			for ( const L of tgts ) {
				const out = await opts.mt( idx.map( ( i ) => open[ i ].t ), lang, L, signal );
				res[ L ] = idx.map( ( i, k ) => ( { idx: [ i ], t: String( out[ k ] || '' ) } ) ).filter( ( u ) => u.t );
			}

			return res;
		}

		const body = JSON.stringify( { texts: idx.map( ( i ) => open[ i ].t.slice( 0, 600 ) ), src: lang, tgts, code: String( opts.xlang ), job } );
		const ask = () => fetch( opts.trUrl || TR_URL, { method: 'POST', headers: { 'Content-Type': 'application/json' }, signal, body } );
		let r = await ask();

		// Model busy for a moment: one more try. A spent daily quota says so and is not retried.
		if ( ! r.ok && r.status >= 429 && ! ( await r.clone().json().catch( () => ( {} ) ) ).quota ) {
			await new Promise( ( ok ) => setTimeout( ok, 1500 ) );
			r = await ask();
		}

		// Quota for today used up, or the worker is busy: the check simply goes on without this step.
		if ( ! r.ok ) {
			return null;
		}

		const { out, groups, error, limit } = await r.json();

		// Daily limit reached (this code, or all codes together): no more calls for this check.
		if ( 'limit' === error ) {
			stop = true;
			opts.onLimit?.( 'day' === limit ? 'day' : 'you' );
			return null;
		}

		const gs = Array.isArray( groups ) ? groups : idx.map( ( _, k ) => [ k ] );
		const res = {};

		for ( const L of tgts ) {
			res[ L ] = gs.map( ( g, k ) => ( { idx: g.map( ( j ) => idx[ j ] ).filter( ( i ) => undefined !== i ), t: String( ( out && out[ L ] && out[ L ][ k ] ) || '' ) } ) ).filter( ( u ) => u.t && u.idx.length );
		}

		return res;
	};

	// Look the translated units up in L's index; per source, which units it matched.
	const look = async ( L, units, minHits, loose ) => {
		const at = [];
		let back = '';

		units.forEach( ( u ) => {
			at.push( [ back.length, back.length + u.t.length ] );
			back += u.t + ' ';
		} );

		// On the device every sentence is translated: look the text up as densely as a normal check would.
		const sub = await check( back, { lang: L, indexes: [ L ], paraphrase: false, repo: false, sample: opts.xlang ? XL_SAMPLE : 0, minHits }, () => {}, signal ).catch( ( e ) => {
			if ( 'AbortError' === e.name ) {
				throw e;
			}

			return null;
		} );

		return ( sub ? sub.sources : [] ).map( ( s ) => {
			const hit = new Set();

			units.forEach( ( u, k ) => {
				let n = 0, h = 0;

				sub.toks.forEach( ( tok, w ) => {
					if ( tok.i >= at[ k ][ 0 ] && tok.e <= at[ k ][ 1 ] ) {
						n++;
						h += s.mark[ w ] ? 1 : 0;
					}
				} );

				if ( n && ( h / n >= XL_MIN || ( loose && h >= 4 ) ) ) {
					u.idx.forEach( ( i ) => hit.add( i ) );
				}
			} );

			return { s, hit };
		} ).filter( ( x ) => x.hit.size );
	};

	const tgts = opts.xlang ? LANGS.filter( ( l ) => l !== lang ) : [ opts.mtTo ];
	const t1 = await tr( first, tgts );

	if ( ! t1 ) {
		return [];
	}

	const per = await Promise.all( tgts.map( async ( L ) => {
		let units = t1[ L ];
		let srcs = await look( L, units, XL_FIND, true );

		// Found something in L: translate the sentences around each hit into L only (cheap), look again.
		for ( let round = 0; round < 2 && srcs.length; round++ ) {
			const done = new Set( units.flatMap( ( u ) => u.idx ) );
			const near = new Set();

			srcs.forEach( ( x ) => x.hit.forEach( ( i ) => {
				for ( let j = i - XL_NEAR; j <= i + XL_NEAR; j++ ) {
					if ( j >= 0 && j < open.length && ! done.has( j ) ) {
						near.add( j );
					}
				}
			} ) );

			if ( ! near.size ) {
				break;
			}

			const more = await tr( [ ...near ].sort( ( a, b ) => a - b ).slice( 0, XL_MORE ), [ L ] );

			if ( ! more ) {
				break;
			}

			units = [ ...units, ...more[ L ] ].sort( ( a, b ) => a.idx[ 0 ] - b.idx[ 0 ] );
			srcs = await look( L, units, XL_FIND, true );
		}

		// Final say with the normal bar (as many exact words as a same-language match needs), on the
		// sentences around the leads only: in the whole translated text a copied passage gets too few
		// lookups and its source is marked too thinly to pass.
		if ( srcs.length ) {
			const keep = new Set();

			srcs.forEach( ( x ) => x.hit.forEach( ( i ) => {
				for ( let j = i - XL_NEAR; j <= i + XL_NEAR; j++ ) {
					keep.add( j );
				}
			} ) );

			const focus = units.filter( ( u ) => u.idx.some( ( i ) => keep.has( i ) ) );

			// One translated sentence alone can match by chance (stock phrases): a copy spans 2+ sentences.
			srcs = ( await look( L, focus, opts.minHits || SENSITIVITY.normal, false ) ).filter( ( x ) => x.hit.size >= XL_SENTS_MIN );
		}

		return srcs.map( ( { s, hit } ) => {
			const mark = new Uint8Array( p.toks.length );

			hit.forEach( ( i ) => {
				for ( let w = open[ i ].from; w < open[ i ].to; w++ ) {
					if ( ! p.skip[ w ] ) {
						mark[ w ] = 4;
					}
				}
			} );

			return { title: s.title, url: s.url, kind: 'xlang', xlang: L, host: s.host, mark, text: '' };
		} );
	} ) );

	return per.flat();
}

/* ----------------------------------------------------------- paraphrase */

const SENT = /[^.!?\u061F\u3002\n]+[.!?\u061F\u3002]*/g;
const PARA_MIN = 0.84; // cosine of two sentence meanings; a paraphrase scores ~0.86+, unrelated text ~0.3
const PARA_USER = 48; // user sentences sent per check
const PARA_SRC = 128; // source sentences sent per check

function paraSentences( text, from = 0 ) {
	return [ ...text.matchAll( SENT ) ].map( ( m ) => ( { a: from + m.index, b: from + m.index + m[ 0 ].length, t: m[ 0 ].trim() } ) ).filter( ( x ) => x.t );
}

function contentWords( t ) {
	return new Set( ( t.toLowerCase().match( /[\p{L}\p{N}]{4,}/gu ) || [] ) );
}

async function embed( texts, signal ) {
	const out = [];

	for ( let i = 0; i < texts.length; i += 64 ) {
		const r = await fetch( AI_URL, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify( { texts: texts.slice( i, i + 64 ) } ), signal } );

		if ( ! r.ok ) {
			throw new Error( 'ai ' + r.status );
		}

		out.push( ...( await r.json() ).vectors );
	}

	return out;
}

/**
 * Mark user sentences that say what a source sentence says in other words (mark value 3).
 * Only sentences mostly unmarked so far are tried, and only against source sentences that
 * share several content words with them, so meaning alone never links unrelated text.
 */
async function paraphrase( p, found, signal ) {
	const marked = new Uint8Array( p.toks.length );
	found.forEach( ( f ) => f.mark.forEach( ( v, w ) => {
		if ( v ) {
			marked[ w ] = 1;
		}
	} ) );

	// User sentences -> their word ranges.
	let ti = 0;
	const users = [];

	for ( const st of paraSentences( p.s ) ) {
		while ( ti < p.toks.length && p.toks[ ti ].i < st.a ) {
			ti++;
		}

		let tj = ti;

		while ( tj < p.toks.length && p.toks[ tj ].i < st.b ) {
			tj++;
		}

		const n = tj - ti;
		let hit = 0, skipped = 0;

		for ( let w = ti; w < tj; w++ ) {
			hit += marked[ w ];
			skipped += p.skip[ w ];
		}

		if ( n >= 8 && ! skipped && hit / n <= 0.3 ) {
			users.push( { from: ti, to: tj, t: st.t.slice( 0, 2000 ), cw: contentWords( st.t ) } );
		}
	}

	if ( ! users.length ) {
		return;
	}

	const mine = users.slice( 0, PARA_USER );
	const byWord = new Map();
	mine.forEach( ( u, n ) => u.cw.forEach( ( w ) => {
		if ( ! byWord.has( w ) ) {
			byWord.set( w, [] );
		}

		byWord.get( w ).push( n );
	} ) );

	// Source sentences that share enough words with a user sentence.
	const pairs = [];

	found.forEach( ( f, fi ) => {
		if ( ! f.text ) {
			return;
		}

		for ( const st of paraSentences( f.text.slice( 0, 300000 ) ) ) {
			const len = st.t.split( /\s+/ ).length;

			if ( len < 6 || len > 90 ) {
				continue;
			}

			const share = new Map();

			for ( const w of contentWords( st.t ) ) {
				for ( const n of byWord.get( w ) || [] ) {
					share.set( n, ( share.get( n ) || 0 ) + 1 );
				}
			}

			for ( const [ n, c ] of share ) {
				if ( c >= 3 && c >= 0.3 * mine[ n ].cw.size ) {
					pairs.push( { n, fi, t: st.t.slice( 0, 2000 ), c } );
				}
			}
		}
	} );

	// The best few per user sentence, then the best overall up to the budget.
	const per = new Map();
	pairs.sort( ( a, b ) => b.c - a.c ).forEach( ( x ) => {
		const l = per.get( x.n ) || [];

		if ( l.length < 3 ) {
			l.push( x );
			per.set( x.n, l );
		}
	} );

	const chosen = [ ...per.values() ].flat().sort( ( a, b ) => b.c - a.c ).slice( 0, PARA_SRC );

	if ( ! chosen.length ) {
		return;
	}

	const ask = [ ...new Set( chosen.map( ( x ) => x.n ) ) ];
	const vecs = await embed( [ ...ask.map( ( n ) => mine[ n ].t ), ...chosen.map( ( x ) => x.t ) ], signal );
	const uv = new Map( ask.map( ( n, i ) => [ n, vecs[ i ] ] ) );
	const best = new Map();

	chosen.forEach( ( x, i ) => {
		const a = uv.get( x.n ), b = vecs[ ask.length + i ];
		let dot = 0;

		for ( let k = 0; k < a.length; k++ ) {
			dot += a[ k ] * b[ k ];
		}

		const cos = dot / ( 127 * 127 );

		if ( cos >= PARA_MIN && cos > ( best.get( x.n ) || { cos: 0 } ).cos ) {
			best.set( x.n, { cos, fi: x.fi } );
		}
	} );

	for ( const [ n, { fi } ] of best ) {
		const u = mine[ n ];
		const mark = found[ fi ].mark;

		for ( let w = u.from; w < u.to; w++ ) {
			if ( ! mark[ w ] && ! p.skip[ w ] ) {
				mark[ w ] = 3;
			}
		}
	}
}

/** Rank the sources, colour each word by the biggest one, and work out the percentages. */
function finish( p, found, lang, t0, empty ) {
	const words = p.toks.length;
	const counted = words - p.skip.reduce( ( a, b ) => a + b, 0 );
	const pct = ( n ) => ( counted ? Math.round( 1000 * n / counted ) / 10 : 0 );
	const wordSrc = new Int16Array( words ).fill( -1 );
	const wordKind = new Uint8Array( words );

	// Most-matched source first, so a word shared by two keeps the bigger one's colour.
	const order = found.map( ( src, n ) => ( { n, c: src.mark.reduce( ( a, v ) => a + ( v ? 1 : 0 ), 0 ) } ) ).sort( ( a, b ) => b.c - a.c );

	const sources = order.map( ( { n, c }, rank ) => {
		const mark = found[ n ].mark;
		let exact = 0, para = 0, trans = 0;

		mark.forEach( ( v, w ) => {
			if ( ! v ) {
				return;
			}

			exact += 1 === v ? 1 : 0;
			para += 3 === v ? 1 : 0;
			trans += 4 === v ? 1 : 0;

			if ( -1 === wordSrc[ w ] ) {
				wordSrc[ w ] = rank;
				wordKind[ w ] = v;
			} else if ( v < wordKind[ w ] ) {
				wordKind[ w ] = 1;
			}
		} );

		return { title: found[ n ].title, url: found[ n ].url, kind: found[ n ].kind || 'wiki', host: found[ n ].host || '', xlang: found[ n ].xlang || '', words: c, exact, near: c - exact - para - trans, para, trans, pct: pct( c ), mark, text: found[ n ].text || '' };
	} );

	const matched = wordSrc.reduce( ( a, v ) => a + ( v >= 0 ? 1 : 0 ), 0 );
	const exact = wordKind.reduce( ( a, v ) => a + ( 1 === v ? 1 : 0 ), 0 );
	const para = wordKind.reduce( ( a, v ) => a + ( 3 === v ? 1 : 0 ), 0 );
	const trans = wordKind.reduce( ( a, v ) => a + ( 4 === v ? 1 : 0 ), 0 );
	const matchedPct = pct( matched );

	return {
		...p, words, counted, lang, sources, wordSrc, wordKind, matched, exact, near: matched - exact - para - trans, para, trans,
		matchedPct, exactPct: pct( exact ), nearPct: pct( matched - exact - para - trans ), paraPct: pct( para ), transPct: pct( trans ),
		uniquePct: Math.round( ( 100 - matchedPct ) * 10 ) / 10, ms: Date.now() - t0, empty,
	};
}

/**
 * Up to n sentences worth searching on the live web: 8 to 30 words, spread
 * over the whole text, the ones with the longest (rarest) words first. Hidden
 * characters and look-alike letters are undone so the search can find them.
 */
const WS = new RegExp( cp( 92 ) + 's+' );
const QMARKS = new RegExp( '["' + cp( 0x201C, 0x201D ) + ']', 'g' );

export function samplePhrases( text, n = 10, skipQuotes = true, skipRefs = true ) {
	const s = cleanText( text );
	const spans = skipQuotes ? quotedSpans( s ) : [];
	const refAt = skipRefs ? refsStart( s ) : -1;
	const pool1 = sentences( s )
		.filter( ( x ) => ! spans.some( ( [ a, b ] ) => x.i >= a && x.e <= b ) && ( refAt < 0 || x.i < refAt ) )
		.map( ( x, i ) => {
			const words = x.text.split( WS ).filter( Boolean );
			const clip = words.slice( 0, 30 ).join( ' ' ).replace( QMARKS, '' );
			const avg = words.reduce( ( a, w ) => a + w.length, 0 ) / ( words.length || 1 );

			return { i, text: clip, words: Math.min( 30, words.length ), score: avg };
		} )
		.filter( ( x, k, all ) => x.words >= 8 && all.findIndex( ( y ) => y.text === x.text ) === k );

	if ( pool1.length <= n ) {
		return pool1.map( ( x ) => x.text );
	}

	// One pick per slice of the text, the best-scoring sentence in each.
	const out = [];
	const per = pool1.length / n;

	for ( let k = 0; k < n; k++ ) {
		const slice = pool1.slice( Math.floor( k * per ), Math.floor( ( k + 1 ) * per ) );
		out.push( slice.sort( ( a, b ) => b.score - a.score )[ 0 ].text );
	}

	return out;
}

/* ------------------------------------------------------- two texts side by side */

/**
 * Compare two texts with each other, entirely in the tab. A word counts as
 * shared when it sits inside a 5-word run both texts have (mark 1), or is one
 * of up to GAP changed words between two such runs (mark 2, a near match).
 */
export function compare( a, b ) {
	const A = prepare( a );
	const B = prepare( b );
	const markA = markWith( A.hs, A.ok, A.skip, A.toks.length, placesOf( B.hs ) );
	const markB = markWith( B.hs, B.ok, B.skip, B.toks.length, placesOf( A.hs ) );
	const share = ( mark ) => ( mark.length ? Math.round( 1000 * mark.reduce( ( x, y ) => x + ( y ? 1 : 0 ), 0 ) / mark.length ) / 10 : 0 );
	const nearOf = ( mark ) => mark.reduce( ( x, y ) => x + ( 2 === y ? 1 : 0 ), 0 );
	const runs = [];
	let start = -1;

	for ( let i = 0; i <= markA.length; i++ ) {
		if ( i < markA.length && markA[ i ] ) {
			if ( -1 === start ) {
				start = i;
			}
		} else if ( -1 !== start ) {
			runs.push( { words: i - start, text: A.s.slice( A.toks[ start ].i, A.toks[ i - 1 ].e ) } );
			start = -1;
		}
	}

	return {
		a: { ...A, mark: markA, pct: share( markA ), near: nearOf( markA ) },
		b: { ...B, mark: markB, pct: share( markB ), near: nearOf( markB ) },
		runs: runs.sort( ( x, y ) => y.words - x.words ),
	};
}

/* ------------------------------------------------------------- documents */

function xmlText( xml, para ) {
	const ent = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };

	return xml
		.replace( new RegExp( '</' + para + '>', 'g' ), '\n' )
		.replace( /<w:tab\/>|<text:tab\/>/g, '\t' )
		.replace( /<w:br\/>|<text:line-break\/>/g, '\n' )
		.replace( /<[^>]+>/g, '' )
		.replace( /&(#x?[0-9a-fA-F]+|\w+);/g, ( m, e ) => {
			if ( '#' === e[ 0 ] ) {
				const n = 'x' === e[ 1 ] || 'X' === e[ 1 ] ? parseInt( e.slice( 2 ), 16 ) : parseInt( e.slice( 1 ), 10 );
				return Number.isFinite( n ) ? String.fromCodePoint( n ) : m;
			}

			return ent[ e ] ?? m;
		} )
		.replace( /\n{3,}/g, '\n\n' )
		.trim();
}

/*
 * Text a Word reader cannot see: a run marked hidden (w:vanish), white text,
 * or text one point high or smaller. It is a known way to break up copied
 * passages for a checker, so it is taken out and counted.
 */
const RUN = /<w:r[ >][^]*?<\/w:r>/g;
const RPR = /<w:rPr[ >][^]*?<\/w:rPr>/;
const VANISH = /<w:vanish(?: w:val="(?:true|1|on)")? ?\/>/;
const WHITE = /<w:color w:val="(?:FFFFFF|ffffff)"/;
const TINY = /<w:sz w:val="[0-2]"/;

function docxText( xml ) {
	let hidden = 0;
	const seen = xml.replace( RUN, ( run ) => {
		const pr = ( run.match( RPR ) || [ '' ] )[ 0 ];

		if ( pr && ( VANISH.test( pr ) || WHITE.test( pr ) || TINY.test( pr ) ) ) {
			hidden += tokens( xmlText( run, 'w:p' ) ).toks.length;
			return '';
		}

		return run;
	} );

	return { text: xmlText( seen, 'w:p' ), hidden };
}

/** One file out of a zip (docx/odt are zips), read with the browser's own inflate. */
async function unzipOne( buf, name ) {
	const v = new DataView( buf );
	let eocd = -1;

	for ( let i = buf.byteLength - 22; i >= Math.max( 0, buf.byteLength - 65557 ); i-- ) {
		if ( 0x06054b50 === v.getUint32( i, true ) ) {
			eocd = i;
			break;
		}
	}

	if ( -1 === eocd ) {
		throw new Error( 'zip' );
	}

	const count = v.getUint16( eocd + 10, true );
	let at = v.getUint32( eocd + 16, true );
	const dec = new TextDecoder();

	for ( let n = 0; n < count; n++ ) {
		const method = v.getUint16( at + 10, true );
		const size = v.getUint32( at + 20, true );
		const nameLen = v.getUint16( at + 28, true );
		const extra = v.getUint16( at + 30, true );
		const comment = v.getUint16( at + 32, true );
		const local = v.getUint32( at + 42, true );
		const fname = dec.decode( new Uint8Array( buf, at + 46, nameLen ) );

		if ( fname === name ) {
			const data = local + 30 + v.getUint16( local + 26, true ) + v.getUint16( local + 28, true );
			const raw = new Uint8Array( buf, data, size );

			if ( 0 === method ) {
				return dec.decode( raw );
			}

			const out = new Blob( [ raw ] ).stream().pipeThrough( new DecompressionStream( 'deflate-raw' ) );
			return dec.decode( await new Response( out ).arrayBuffer() );
		}

		at += 46 + nameLen + extra + comment;
	}

	throw new Error( 'zip' );
}

/* PDFs: pdf.js (Mozilla, Apache-2.0), self-hosted in assets/pdfjs/, loaded only when a PDF is picked. */
const PDF_WORKER = '/assets/pdfjs/pdf.worker.min.mjs';
const PDF_VER = '6.5.438';
let pdfLib = null;
let pdfPolicy;

/** The one worker address the dnx-pdf policy lets through: pdf.js's own, on this site. */
function pdfWorkerUrl( base ) {
	const href = new URL( base + 'pdf.worker.min.mjs?v=' + PDF_VER, location.href ).href;

	if ( ! self.trustedTypes ) {
		return href;
	}

	if ( undefined === pdfPolicy ) {
		try {
			pdfPolicy = self.trustedTypes.createPolicy( 'dnx-pdf', {
				createScriptURL: ( raw ) => {
					const u = new URL( raw, location.href );

					if ( u.origin === location.origin && u.pathname.endsWith( PDF_WORKER ) ) {
						return u.href;
					}

					throw new TypeError( 'Blocked worker URL' );
				},
			} );
		} catch ( e ) {
			pdfPolicy = null;
		}
	}

	if ( ! pdfPolicy ) {
		throw new Error( 'policy' );
	}

	return pdfPolicy.createScriptURL( href );
}

/* ------------------------------------------------- on-device translation */

/*
 * Free translated-copy check: Opus-MT (Helsinki-NLP, Apache-2.0) runs in a worker on the visitor's
 * device (assets/plgmt/mt-worker.js), so the text is never sent anywhere and no quota is spent.
 * Each language pair is a ~100 MB download the first time, then kept by the browser.
 */
const MT_WORKER = '/assets/plgmt/mt-worker.js';
const AI_WORKER = '/assets/plgmt/ai-worker.js';
export const MT_MB = { 'es-en': 107, 'de-en': 100, 'fr-en': 101, 'it-en': 121, 'ar-en': 105, 'en-es': 107, 'en-de': 100, 'en-fr': 101, 'en-it': 121, 'en-ar': 104 };
let mtPolicy;

function mtWorkerUrl( base, wasm, file = 'mt-worker.js?v=1' ) {
	const href = new URL( base + file + '&w=' + encodeURIComponent( wasm || '' ), location.href ).href;

	if ( ! self.trustedTypes ) {
		return href;
	}

	if ( undefined === mtPolicy ) {
		try {
			mtPolicy = self.trustedTypes.createPolicy( 'dnx-mt', {
				createScriptURL: ( raw ) => {
					const u = new URL( raw, location.href );

					if ( u.origin === location.origin && ( u.pathname.endsWith( MT_WORKER ) || u.pathname.endsWith( AI_WORKER ) ) ) {
						return u.href;
					}

					throw new TypeError( 'Blocked worker URL' );
				},
			} );
		} catch ( e ) {
			mtPolicy = null;
		}
	}

	if ( ! mtPolicy ) {
		throw new Error( 'policy' );
	}

	return mtPolicy.createScriptURL( href );
}

/**
 * A translator for opts.mt: ( texts, src, tgt, signal ) -> Promise<string[]>.
 * base = assets/plgmt/ URL, wasm = base of the runtime's .wasm. onProgress( { step, got, of } ).
 * Only to or from English (Opus-MT pairs); anything else returns the texts untranslated.
 */
export function mtTranslator( base, wasm, onProgress ) {
	let worker = null;
	let seq = 0;
	const wait = new Map();

	const start = () => {
		worker = new Worker( mtWorkerUrl( base, wasm ), { type: 'module' } );
		worker.onmessage = ( e ) => {
			const m = e.data || {};
			const w = wait.get( m.id );

			if ( ! w ) {
				return;
			}

			if ( m.step ) {
				onProgress?.( m );
				return;
			}

			wait.delete( m.id );
			return m.error ? w.no( new Error( m.error ) ) : w.ok( m.out );
		};
		worker.onerror = () => {
			wait.forEach( ( w ) => w.no( new Error( 'worker' ) ) );
			wait.clear();
			worker = null;
		};
	};

	const fn = ( texts, src, tgt, signal ) => {
		const pair = src + '-' + tgt;

		if ( ! MT_MB[ pair ] ) {
			return Promise.reject( new Error( 'pair' ) );
		}

		if ( ! worker ) {
			start();
		}

		return new Promise( ( ok, no ) => {
			const id = ++seq;
			wait.set( id, { ok, no } );
			worker.postMessage( { id, pair, texts } );
			signal?.addEventListener( 'abort', () => {
				// Stopping a check stops the translation too; the next one starts a fresh worker.
				if ( wait.delete( id ) ) {
					worker?.terminate();
					worker = null;
					wait.forEach( ( w ) => w.no( new DOMException( 'Stopped', 'AbortError' ) ) );
					wait.clear();
					no( new DOMException( 'Stopped', 'AbortError' ) );
				}
			}, { once: true } );
		} );
	};

	fn.close = () => {
		worker?.terminate();
		worker = null;
	};

	return fn;
}

/** Plain text of a PDF, page by page, read in a worker inside this tab. */
async function pdfText( buf, base ) {
	if ( ! base ) {
		throw new Error( 'type' );
	}

	if ( buf.byteLength > MAX_PDF_BYTES ) {
		throw new Error( 'big' );
	}

	pdfLib = pdfLib || import( base + 'pdf.min.mjs?v=' + PDF_VER );
	const lib = await pdfLib;
	const worker = new Worker( pdfWorkerUrl( base ), { type: 'module' } );
	let timer = 0;

	try {
		lib.GlobalWorkerOptions.workerPort = worker;
		const task = lib.getDocument( { data: new Uint8Array( buf ), isEvalSupported: false, disableFontFace: true, enableXfa: false, stopAtErrors: false } );
		const giveUp = new Promise( ( _, reject ) => {
			timer = setTimeout( () => reject( new Error( 'slow' ) ), 90000 );
		} );

		const read = ( async () => {
			const doc = await task.promise;
			const out = [];

			for ( let n = 1; n <= Math.min( doc.numPages, MAX_PDF_PAGES ); n++ ) {
				const page = await doc.getPage( n );
				const content = await page.getTextContent();
				let line = '';

				for ( const item of content.items ) {
					line += item.str || '';
					line += item.hasEOL ? '\n' : '';
				}

				out.push( line.trim() );
				page.cleanup();
			}

			return out.join( '\n\n' );
		} )();

		try {
			return await Promise.race( [ read, giveUp ] );
		} finally {
			// The loading task owns the document in pdf.js 6; destroying it frees both.
			await task.destroy().catch( () => {} );
		}
	} finally {
		clearTimeout( timer );
		worker.terminate();
	}
}

/**
 * Text out of a .pdf, .docx, .odt, .txt, .md, .html (and friends) file.
 * Returns { text, hidden } where hidden counts words Word would not show.
 * Throws 'type' for a file it cannot read, 'big' for a PDF over the limit.
 * opts.pdf = the folder pdf.js is served from.
 */
export async function readDocumentInfo( file, opts = {} ) {
	const name = String( file.name || '' ).toLowerCase();

	if ( name.endsWith( '.pdf' ) || 'application/pdf' === file.type ) {
		return { text: ( await pdfText( await file.arrayBuffer(), opts.pdf ) ).trim(), hidden: 0 };
	}

	if ( name.endsWith( '.docx' ) ) {
		return docxText( await unzipOne( await file.arrayBuffer(), 'word/document.xml' ) );
	}

	if ( name.endsWith( '.odt' ) ) {
		return { text: xmlText( await unzipOne( await file.arrayBuffer(), 'content.xml' ), 'text:p' ), hidden: 0 };
	}

	if ( /\.(txt|md|markdown|csv|rtf|tex)$/.test( name ) || 'text/plain' === file.type ) {
		return { text: ( await file.text() ).trim(), hidden: 0 };
	}

	if ( /\.(html?|xhtml)$/.test( name ) ) {
		return { text: xmlText( ( await file.text() ).replace( /<(script|style)[^]*?<\/\1>/gi, '' ), 'p' ), hidden: 0 };
	}

	throw new Error( 'type' );
}

/** Plain text only (kept for callers that need no more). */
export async function readDocument( file, opts = {} ) {
	return ( await readDocumentInfo( file, opts ) ).text;
}

/* ------------------------------------------------ on-device AI writing score */

/*
 * "AI writing" score: desklib/ai-text-detector-v1.01 (MIT) in a worker on the visitor's device
 * (assets/plgmt/ai-worker.js + ai-core.js). English only, 300 words or more. The model is a ~440 MB
 * download the first time, then kept by the browser. Thresholds: index-repo aidetect/desklib_build.py.
 */
export const AI_MB = 440;

/**
 * ( text, signal ) -> Promise<{ kind: 'ai' | 'low' | 'unsure' | 'short', pct, words }>.
 * base = assets/plgmt/ URL, wasm = base of the runtime's .wasm. onProgress( { step, got, of } | { step, done, of } ).
 */
export function aiScorer( base, wasm, onProgress ) {
	let worker = null;
	let seq = 0;
	const wait = new Map();
	const fail = ( e ) => {
		wait.forEach( ( w ) => w.no( e ) );
		wait.clear();
		worker?.terminate();
		worker = null;
	};

	return ( text, signal ) => new Promise( ( ok, no ) => {
		if ( ! worker ) {
			worker = new Worker( mtWorkerUrl( base, wasm, 'ai-worker.js?v=1' ), { type: 'module' } );
			worker.onmessage = ( e ) => {
				const m = e.data || {};
				const w = wait.get( m.id );

				if ( ! w ) {
					return;
				}

				if ( m.step ) {
					onProgress?.( m );
					return;
				}

				wait.delete( m.id );
				return m.error ? w.no( new Error( m.error ) ) : w.ok( m.out );
			};
			worker.onerror = () => fail( new Error( 'worker' ) );
		}

		const id = ++seq;
		wait.set( id, { ok, no } );
		worker.postMessage( { id, text } );
		signal?.addEventListener( 'abort', () => {
			if ( wait.has( id ) ) {
				fail( new DOMException( 'Stopped', 'AbortError' ) );
			}
		}, { once: true } );
	} );
}
