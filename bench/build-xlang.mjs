// Cross-language cases: cases-xl.jsonl
//   node build-xlang.mjs [perPair=4]
// Takes the 'exact' Wikipedia passages of cases.jsonl (language A), has Gemini translate the
// passage into language B (what a student would do with an online translator), and puts it
// inside Denwix text of language B. truth = the translated passage; title = the A article;
// srcLang = A. Negatives: the Denwix-only negatives of B are reused by run.mjs as they are.
import { readFileSync, writeFileSync, appendFileSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';
import { install } from './cache-fetch.mjs';

install();
const HERE = dirname( fileURLToPath( import.meta.url ) );
const KEY = process.env.GEMINI_KEY || readFileSync( join( homedir(), '.secrets', 'gemini.key' ), 'utf8' ).trim();
const PER = Number( process.argv[ 2 ] || 4 );
const NAMES = { en: 'English', es: 'Spanish', de: 'German', fr: 'French', it: 'Italian', ar: 'Arabic' };
const LANGS = Object.keys( NAMES );
const cases = readFileSync( join( HERE, 'cases.jsonl' ), 'utf8' ).trim().split( '\n' ).map( ( l ) => JSON.parse( l ) );

async function gemini( prompt ) {
	for ( const model of [ 'gemini-3.1-flash-lite', 'gemini-flash-latest', 'gemini-3-flash-preview' ] ) {
		for ( let t = 0; t < 3; t++ ) {
			const r = await fetch( 'https://generativelanguage.googleapis.com/v1beta/models/' + model + ':generateContent?key=' + KEY, {
				method: 'POST', headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify( { contents: [ { parts: [ { text: prompt } ] } ], generationConfig: { temperature: 0.2 } } ),
			} );
			if ( r.ok ) {
				const j = await r.json();
				const s = j.candidates && j.candidates[ 0 ].content.parts[ 0 ].text;
				if ( s ) return s.trim();
			}
			await new Promise( ( ok ) => setTimeout( ok, 8000 * ( t + 1 ) ) );
		}
	}
	return null;
}

const OUT = join( HERE, 'cases-xl.jsonl' );
const have = new Set( existsSync( OUT ) ? readFileSync( OUT, 'utf8' ).trim().split( '\n' ).filter( Boolean ).map( ( l ) => JSON.parse( l ).id ) : [] );
const out = [];
for ( const A of LANGS ) {
	const src = cases.filter( ( x ) => x.lang === A && x.kind === 'exact' );
	let k = 0;
	for ( const B of LANGS ) {
		if ( B === A ) continue;
		// Different source passages per target language, PER of each.
		for ( let n = 0; n < PER; n++ ) {
			const x = src[ ( k++ ) % src.length ];
			if ( have.has( A + '2' + B + '-' + n ) ) continue;
			const host = cases.find( ( y ) => y.lang === B && y.kind === 'negative' && y.id.endsWith( '-' + ( n % 8 ) + '-negative' ) ) || cases.find( ( y ) => y.lang === B && y.kind === 'negative' );
			const passage = x.doc.slice( x.truth[ 0 ], x.truth[ 1 ] );
			const tr = await gemini( 'Translate this ' + NAMES[ A ] + ' text into ' + NAMES[ B ] + '. Output only the translation.\n\n' + passage );
			if ( ! tr ) continue;
			const t = tr.replace( /\s+/g, ' ' );
			const cut = host.doc.indexOf( ' ', Math.floor( host.doc.length / 2 ) );
			const doc = host.doc.slice( 0, cut + 1 ) + t + ' ' + host.doc.slice( cut + 1 );
			const o = { id: A + '2' + B + '-' + n, lang: B, srcLang: A, kind: 'xlang', title: x.title, doc, truth: [ cut + 1, cut + 1 + t.length ] };
			out.push( o );
			appendFileSync( OUT, JSON.stringify( o ) + '\n' );
			process.stdout.write( A + '→' + B + ' ' + x.title + '\n' );
			await new Promise( ( ok ) => setTimeout( ok, 4000 ) );
		}
	}
}
console.log( 'cases', out.length );
