// Build the benchmark corpus: cases.jsonl.
//   node build-corpus.mjs [articlesPerLang=8] [negativesPerLang=8]
//
// Positive case = Denwix's own hand-written text (not on Wikipedia) with one
// Wikipedia passage pasted in the middle, after one disguise:
//   exact    copied as is
//   hidden   zero-width / soft-hyphen characters pushed into words
//   look     Cyrillic/Greek look-alike letters (Arabic: hamza/teh-marbuta spelling variants instead)
//   swap     every 7th word replaced
//   insert   a word added after every 8th
//   delete   every 8th word dropped
// Negative case = Denwix text only (measures false positives).
// Articles are taken only if created before 2022-07, so the 2023 index holds them.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { install } from './cache-fetch.mjs';

install();
const HERE = dirname( fileURLToPath( import.meta.url ) );
const I18N = join( HERE, '..', '..', 'denwix-fresh', 'i18n-work' );
const LANGS = [ 'en', 'es', 'de', 'fr', 'it', 'ar' ];
const PER = Number( process.argv[ 2 ] || 8 );
const NEG = Number( process.argv[ 3 ] || 8 );
const c = ( ...n ) => String.fromCharCode( ...n );

// Seeded random, so the corpus is the same every time.
let seed = 20261212;
const rnd = () => {
	seed |= 0; seed = seed + 0x6D2B79F5 | 0;
	let t = Math.imul( seed ^ seed >>> 15, 1 | seed );
	t = t + Math.imul( t ^ t >>> 7, 61 | t ) ^ t;
	return ( ( t ^ t >>> 14 ) >>> 0 ) / 4294967296;
};
const pick = ( a ) => a[ Math.floor( rnd() * a.length ) ];
const words = ( s ) => s.split( /\s+/ ).filter( Boolean );

/* ------------------------------------------------------ Denwix filler */

function filler( lang ) {
	const files = readdirSync( join( I18N, lang === 'en' ? 'jobs' : 'done' ) )
		.filter( ( f ) => lang === 'en' ? /^[a-z0-9-]+\.txt$/.test( f ) && ! f.startsWith( 'strings' ) : f.endsWith( '.' + lang + '.txt' ) && ! f.startsWith( 'strings' ) )
		.sort();
	const out = [];
	for ( const f of files ) {
		for ( const line of readFileSync( join( I18N, lang === 'en' ? 'jobs' : 'done', f ), 'utf8' ).split( /\r?\n/ ) ) {
			const m = line.match( /^\d+\t(.+)$/ );
			if ( ! m ) continue;
			const t = m[ 1 ].replace( /<[^>]+>/g, ' ' ).replace( /&[a-z]+;/g, ' ' ).replace( /\{[a-z]+\}/g, '' ).replace( /\s+/g, ' ' ).trim();
			// Real prose only: long enough, ends like a sentence, no code or URLs.
			if ( words( t ).length >= 14 && /[.!?؟]$/.test( t ) && ! /https?:|[{}<>=;]|\.(?:js|css|php)\b/.test( t ) ) {
				out.push( t.normalize( 'NFKC' ) );
			}
		}
	}
	return [ ...new Set( out ) ];
}

function fill( pool, n ) {
	const out = [];
	let w = 0;
	while ( w < n ) {
		const p = pick( pool );
		out.push( p );
		w += words( p ).length;
	}
	return out.join( ' ' );
}

/* ------------------------------------------------------ Wikipedia */

const api = async ( lang, q ) => ( await fetch( 'https://' + lang + '.wikipedia.org/w/api.php?format=json&formatversion=2&' + q ) ).json();

async function passageFor( lang, title ) {
	const j = await api( lang, 'action=query&prop=extracts&explaintext=1&redirects=1&titles=' + encodeURIComponent( title ) );
	const page = j.query && j.query.pages && j.query.pages[ 0 ];
	if ( ! page || ! page.extract ) return null;
	// Prose paragraphs from the body (not the lead, not lists or headings).
	const paras = page.extract.split( /\n+/ ).map( ( p ) => p.trim() )
		.filter( ( p ) => ! p.startsWith( '=' ) && words( p ).length >= 60 && /[.!?؟]$/.test( p ) );
	if ( paras.length < 3 ) return null;
	const p = paras[ 1 + Math.floor( rnd() * ( paras.length - 1 ) ) ];
	// 90 to 180 words, cut at sentence ends.
	const sents = p.match( /[^.!?؟]+[.!?؟]+(?:\s|$)/g ) || [ p ];
	let out = '';
	for ( const s of sents ) {
		if ( words( out ).length >= 90 ) break;
		if ( words( out + s ).length > 180 && out ) break;
		out += s;
	}
	out = out.trim();
	return words( out ).length >= 60 ? { title: page.title, text: out.normalize( 'NFKC' ) } : null;
}

async function articles( lang, n ) {
	const got = [];
	const seen = new Set();
	for ( let round = 0; got.length < n && round < 40; round++ ) {
		// A new list each round (the round number keeps the cached answers apart); long articles only.
		const j = await api( lang, 'action=query&generator=random&grnnamespace=0&grnlimit=30&grnfilterredir=nonredirects&prop=info&bench_round=' + round );
		for ( const r of j.query.pages.filter( ( p ) => p.length >= 12000 ) ) {
			if ( got.length >= n || seen.has( r.title ) ) continue;
			seen.add( r.title );
			const rv = await api( lang, 'action=query&prop=revisions&rvdir=newer&rvlimit=1&rvprop=timestamp&titles=' + encodeURIComponent( r.title ) );
			const ts = rv.query.pages[ 0 ].revisions && rv.query.pages[ 0 ].revisions[ 0 ].timestamp;
			if ( ! ts || ts >= '2022-07-01' ) continue;
			const p = await passageFor( lang, r.title );
			if ( p ) {
				got.push( p );
				process.stdout.write( lang + ' ' + got.length + '/' + n + ' ' + p.title + '\n' );
			}
		}
	}
	return got;
}

/* ------------------------------------------------------ disguises */

const ZW = [ c( 0x200B ), c( 0xAD ), c( 0x200C ), c( 0x200D ), c( 0x2060 ) ];
const LOOK = { a: c( 0x430 ), e: c( 0x435 ), o: c( 0x43E ), p: c( 0x440 ), c: c( 0x441 ), x: c( 0x445 ), i: c( 0x456 ), y: c( 0x443 ) };
// Arabic spelling variants a copier might type: hamza on alef dropped, teh marbuta as heh, yeh as alef maqsura.
const AR = [ [ c( 0x623 ), c( 0x627 ) ], [ c( 0x625 ), c( 0x627 ) ], [ c( 0x629 ), c( 0x647 ) ], [ c( 0x64A ) + ' ', c( 0x649 ) + ' ' ] ];

function disguise( kind, text, lang, pool ) {
	const ws = text.split( ' ' );
	const extra = words( pool.join( ' ' ) ).filter( ( w ) => /^\p{L}+$/u.test( w ) );
	switch ( kind ) {
		case 'exact':
			return text;
		case 'hidden':
			return ws.map( ( w, i ) => ( i % 4 === 1 && w.length > 3 ? w.slice( 0, 2 ) + pick( ZW ) + w.slice( 2 ) : w ) ).join( ' ' );
		case 'look':
			if ( 'ar' === lang ) {
				let t = text;
				for ( const [ a, b ] of AR ) t = t.split( a ).join( b );
				return t;
			}
			return ws.map( ( w, i ) => ( i % 4 === 1 ? w.replace( /[aeopcxiy]/, ( m ) => LOOK[ m ] ) : w ) ).join( ' ' );
		case 'swap':
			return ws.map( ( w, i ) => ( i % 7 === 3 ? pick( extra ) : w ) ).join( ' ' );
		case 'insert':
			return ws.flatMap( ( w, i ) => ( i % 8 === 4 ? [ w, pick( extra ) ] : [ w ] ) ).join( ' ' );
		case 'delete':
			return ws.filter( ( w, i ) => i % 8 !== 5 ).join( ' ' );
	}
	throw new Error( kind );
}

/* ------------------------------------------------------ build */

const KINDS = [ 'exact', 'hidden', 'look', 'swap', 'insert', 'delete' ];
const OA = process.argv.includes( '--oa' );
const cases = [];

/* ------------------------------------------------------ OpenAlex abstracts (--oa) */

const IDX = 'https://huggingface.co/datasets/mediawizards01/denwix-plag-index/resolve/main/v2/';

/** Random abstracts that ARE in the oa-<lang> index: a docs line, then the abstract from the OpenAlex API (single-work lookups are free). */
async function abstracts( lang, n ) {
	const r = await fetch( IDX + 'oa-' + lang + '/meta.json' );
	if ( ! r.ok ) return [];
	const m = await r.json();
	const got = [];
	for ( let tries = 0; got.length < n && tries < n * 6; tries++ ) {
		const sd = String( pick( m.shards ) ).padStart( 3, '0' );
		const ixAll = await ( await fetch( IDX + 'oa-' + lang + '/docs/' + sd + '.idx' ) ).arrayBuffer();
		const ix = new DataView( ixAll );
		const count = ix.byteLength / 4 - 1;
		const k = Math.floor( rnd() * count );
		const a = ix.getUint32( k * 4, true ), b = ix.getUint32( k * 4 + 4, true );
		const line = new TextDecoder().decode( await ( await fetch( IDX + 'oa-' + lang + '/docs/' + sd + '.txt', { headers: { Range: 'bytes=' + a + '-' + ( b - 2 ) } } ) ).arrayBuffer() );
		const [ title, url ] = line.split( '\t' );
		const id = url.startsWith( 'https://openalex.org/' ) ? url.slice( 21 ) : url;
		const w = await ( await fetch( 'https://api.openalex.org/works/' + id + '?select=title,abstract_inverted_index' ) ).json().catch( () => null );
		const inv = w && w.abstract_inverted_index;
		if ( ! inv ) continue;
		const at = [];
		for ( const [ word, ps ] of Object.entries( inv ) ) for ( const p of ps ) at[ p ] = word;
		const text = at.filter( Boolean ).slice( 0, 180 ).join( ' ' ).normalize( 'NFKC' );
		if ( words( text ).length < 60 ) continue;
		got.push( { title, text } );
		process.stdout.write( lang + ' ' + got.length + '/' + n + ' ' + title.slice( 0, 60 ) + '\n' );
	}
	return got;
}

for ( const lang of LANGS ) {
	const pool = filler( lang );
	console.log( lang, 'filler paragraphs', pool.length );
	const arts = OA ? await abstracts( lang, PER ) : await articles( lang, PER );
	arts.forEach( ( a, n ) => {
		// Each passage is used once per disguise.
		for ( const kind of ( OA ? [ 'exact', 'hidden', 'swap', 'insert' ] : KINDS ) ) {
			const before = fill( pool, 160 + Math.floor( rnd() * 120 ) );
			const after = fill( pool, 160 + Math.floor( rnd() * 120 ) );
			const passage = disguise( kind, a.text, lang, pool );
			const doc = before + '\n\n' + passage + '\n\n' + after;
			const start = before.length + 2;
			cases.push( { id: ( OA ? 'oa-' : '' ) + lang + '-' + n + '-' + kind, lang, kind, title: a.title, doc, truth: [ start, start + passage.length ] } );
		}
	} );
	for ( let n = 0; ! OA && n < NEG; n++ ) {
		cases.push( { id: lang + '-neg-' + n, lang, kind: 'negative', title: '', doc: fill( pool, 380 + Math.floor( rnd() * 200 ) ), truth: null } );
	}
}

writeFileSync( join( HERE, OA ? 'cases-oa.jsonl' : 'cases.jsonl' ), cases.map( ( x ) => JSON.stringify( x ) ).join( '\n' ) + '\n' );
console.log( 'cases', cases.length );
