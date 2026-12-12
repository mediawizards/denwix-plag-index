/**
 * Fingerprints for the plagiarism checker (spec v3).
 *
 * This file and fp.py in github.com/mediawizards/denwix-plag-index MUST agree to
 * the bit, because the index the browser reads was built by the Python side:
 *
 *   1. NFKC, then words are runs of letters, digits, marks and invisible
 *      format characters (so a zero-width space or soft hyphen pushed into a
 *      word cannot split it in two).
 *   2. Per word: look-alike Cyrillic/Greek letters become Latin (only in a
 *      word that mixes them with Latin, or is made of look-alikes only), then
 *      lowercase, drop combining marks, format characters and the Arabic
 *      tatweel, fold Arabic letter variants (alef forms, alef maqsura, teh
 *      marbuta, Persian kaf/yeh) and Eastern digits, then re-split.
 *   3. word hash = FNV-1a 64 over the word's UTF-8 bytes.
 *   4. shingle hash over K words: h = h * P + w (mod 2^64), then splitmix64.
 *   5. winnowing over W shingles: keep the smallest, the rightmost on a tie.
 *
 * Spec v2 indexes (meta.json without "spec": 3) were built without the Arabic
 * fold, so every token also keeps w0, its v2 form, for looking those up.
 *
 * Tokens keep their place in the visitor's own text so a match can be painted.
 * Pure: no DOM, so the node test can import it.
 */

export const K = 5;
export const W = 4;
export const SPEC = 3;

const M64 = ( 1n << 64n ) - 1n;
const P = 1099511628211n;
const TOK = /[\p{L}\p{N}]+/gu;
const SCAN = /[\p{L}\p{N}\p{M}\p{Cf}]+/gu;
const DROP = new RegExp( '[\\p{M}\\p{Cf}' + String.fromCharCode( 0x640 ) + ']', 'gu' );
const CF = /\p{Cf}/u;
const CF_EDGES = /^\p{Cf}+|\p{Cf}+$/gu;
const CF_ALL = /\p{Cf}/gu;
const PLAIN = /^[\p{L}\p{N}]+$/u;
const cp = ( ...n ) => String.fromCharCode( ...n );
const LATIN = new RegExp( '[A-Za-z' + cp( 0xC0 ) + '-' + cp( 0x24F ) + ']' );
const FOREIGN = '[' + cp( 0x370 ) + '-' + cp( 0x3FF ) + cp( 0x400 ) + '-' + cp( 0x52F ) + ']';
const CYRGRK = new RegExp( FOREIGN );
const CYRGRK_ALL = new RegExp( FOREIGN, 'g' );

/** Cyrillic and Greek letters that look like Latin ones, case by case. */
const LOOK = new Map( [
	// Cyrillic capitals, then small letters.
	[ 0x410, 'A' ], [ 0x412, 'B' ], [ 0x415, 'E' ], [ 0x41A, 'K' ], [ 0x41C, 'M' ], [ 0x41D, 'H' ], [ 0x41E, 'O' ],
	[ 0x420, 'P' ], [ 0x421, 'C' ], [ 0x422, 'T' ], [ 0x423, 'Y' ], [ 0x425, 'X' ], [ 0x405, 'S' ], [ 0x406, 'I' ],
	[ 0x408, 'J' ], [ 0x51A, 'Q' ], [ 0x51C, 'W' ], [ 0x4AE, 'Y' ],
	[ 0x430, 'a' ], [ 0x435, 'e' ], [ 0x43E, 'o' ], [ 0x440, 'p' ], [ 0x441, 'c' ], [ 0x443, 'y' ], [ 0x445, 'x' ],
	[ 0x455, 's' ], [ 0x456, 'i' ], [ 0x458, 'j' ], [ 0x501, 'd' ], [ 0x4BB, 'h' ], [ 0x4CF, 'l' ], [ 0x51B, 'q' ],
	[ 0x51D, 'w' ], [ 0x4AF, 'y' ],
	// Greek capitals, then small letters.
	[ 0x391, 'A' ], [ 0x392, 'B' ], [ 0x395, 'E' ], [ 0x396, 'Z' ], [ 0x397, 'H' ], [ 0x399, 'I' ], [ 0x39A, 'K' ],
	[ 0x39C, 'M' ], [ 0x39D, 'N' ], [ 0x39F, 'O' ], [ 0x3A1, 'P' ], [ 0x3A4, 'T' ], [ 0x3A5, 'Y' ], [ 0x3A7, 'X' ],
	[ 0x3B1, 'a' ], [ 0x3BF, 'o' ], [ 0x3C1, 'p' ], [ 0x3B9, 'i' ], [ 0x3BD, 'v' ], [ 0x3C5, 'u' ], [ 0x3BA, 'k' ],
	[ 0x3C7, 'x' ],
].map( ( [ c, l ] ) => [ cp( c ), l ] ) );

/** Arabic letter variants folded to one form, and Eastern digits to ASCII. */
const AR_FOLD = new Map( [
	[ 0x623, 0x627 ], [ 0x625, 0x627 ], [ 0x622, 0x627 ], [ 0x671, 0x627 ],
	[ 0x649, 0x64A ], [ 0x6CC, 0x64A ], [ 0x629, 0x647 ], [ 0x6A9, 0x643 ],
].map( ( [ a, b ] ) => [ cp( a ), cp( b ) ] ) );

for ( let d = 0; d < 10; d++ ) {
	AR_FOLD.set( cp( 0x660 + d ), String( d ) );
	AR_FOLD.set( cp( 0x6F0 + d ), String( d ) );
}

const AR_RE = new RegExp( '[' + [ ...AR_FOLD.keys() ].join( '' ) + ']', 'g' );

const enc = new TextEncoder();
const cache = new Map();

/** Look-alike letters to Latin, when the word is a disguised Latin word. */
function unlook( word ) {
	if ( ! CYRGRK.test( word ) ) {
		return word;
	}

	const foreign = word.match( CYRGRK_ALL );

	if ( ! LATIN.test( word ) && ! foreign.every( ( c ) => LOOK.has( c ) ) ) {
		return word;
	}

	let out = '';

	for ( const c of word ) {
		out += LOOK.get( c ) ?? c;
	}

	return out;
}

/**
 * The text as a reader sees it: invisible characters out of words and
 * look-alike letters back to Latin. Used for the phrases sent to a web search,
 * which a hidden character would otherwise make unfindable.
 */
export function cleanText( text ) {
	return String( text || '' ).normalize( 'NFKC' ).replace( SCAN, ( m ) => unlook( m ).replace( CF_ALL, '' ) );
}

function split( low ) {
	if ( ! low ) {
		return [];
	}

	return PLAIN.test( low ) ? [ low ] : ( low.match( TOK ) || [] );
}

/**
 * Tokens with their [start, end) offsets in the NFKC form of the text.
 * Each token: w (spec v3 form), w0 (spec v2 form, only when it differs),
 * hg (look-alike letters were swapped), cf (an invisible character sat inside it).
 */
export function tokens( text ) {
	const s = String( text || '' ).normalize( 'NFKC' );
	const out = [];

	for ( const m of s.matchAll( SCAN ) ) {
		const i = m.index;
		const e = i + m[ 0 ].length;
		const raw = m[ 0 ];
		const un = unlook( raw );
		const low = un.toLowerCase().replace( DROP, '' );
		const words = split( low.replace( AR_RE, ( c ) => AR_FOLD.get( c ) ) );

		if ( ! words.length ) {
			continue;
		}

		const old = split( low );
		const hg = un !== raw;
		const cf = CF.test( raw ) && CF.test( raw.replace( CF_EDGES, '' ) );

		words.forEach( ( w, n ) => {
			const t = { w, i, e };

			if ( old.length === words.length && old[ n ] !== w ) {
				t.w0 = old[ n ];
			}

			if ( hg ) {
				t.hg = true;
			}

			if ( cf ) {
				t.cf = true;
			}

			out.push( t );
		} );
	}

	return { s, toks: out };
}

function wordHash( w ) {
	let h = cache.get( w );

	if ( undefined !== h ) {
		return h;
	}

	h = 0xCBF29CE484222325n;

	for ( const b of enc.encode( w ) ) {
		h = ( ( h ^ BigInt( b ) ) * 0x100000001B3n ) & M64;
	}

	if ( cache.size < 300000 ) {
		cache.set( w, h );
	}

	return h;
}

function mix( z ) {
	z ^= z >> 30n;
	z = ( z * 0xBF58476D1CE4E5B9n ) & M64;
	z ^= z >> 27n;
	z = ( z * 0x94D049BB133111EBn ) & M64;
	return z ^ ( z >> 31n );
}

/** Every shingle hash, in order. legacy = the spec v2 word forms. */
export function shingles( toks, legacy = false ) {
	const m = toks.length - K + 1;

	if ( m < 1 ) {
		return [];
	}

	const wh = toks.map( ( t ) => wordHash( legacy && t.w0 ? t.w0 : t.w ) );
	const h = new Array( m );

	for ( let i = 0; i < m; i++ ) {
		let x = 0n;

		for ( let j = 0; j < K; j++ ) {
			x = ( x * P + wh[ i + j ] ) & M64;
		}

		h[ i ] = mix( x );
	}

	return h;
}

/** The winnowed fingerprints: [{ fp: BigInt, pos: first token of the shingle }]. */
export function fingerprints( toks, legacy = false ) {
	const h = shingles( toks, legacy );
	const m = h.length;

	if ( ! m ) {
		return [];
	}

	const keep = new Set();
	const windows = m <= W ? 1 : m - W + 1;
	const width = m <= W ? m : W;

	for ( let s = 0; s < windows; s++ ) {
		let best = s;

		for ( let j = s + 1; j < s + width; j++ ) {
			if ( h[ j ] <= h[ best ] ) {
				best = j;
			}
		}

		keep.add( best );
	}

	return [ ...keep ].sort( ( a, b ) => a - b ).map( ( pos ) => ( { fp: h[ pos ], pos } ) );
}
