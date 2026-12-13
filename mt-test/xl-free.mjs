// Free on-device translated-copy check, end to end with the real engine (bench/engine/plag-core.js, a copy of
// the theme's) and the real index on Hugging Face; opts.mt = our Opus-MT core under onnxruntime-node.
// Positives: bench/cases-xl.jsonl with English on one side (what Opus-MT pairs allow). Negatives: cases-neg24.
// usage: node xl-free.mjs MODELS_DIR
import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-node';
import { makeTranslator } from './mt-core.js';
import * as core from '../bench/engine/plag-core.js';
import { install, stats } from '../bench/cache-fetch.mjs';

install(); // HF_TOKEN sign-in, retries on 429, Wikipedia 1 request/1.3 s, disk cache

const dir = process.argv[ 2 ];
const rd = ( f ) => readFileSync( f, 'utf8' ).trim().split( '\n' ).map( JSON.parse );
const pos = rd( '../bench/cases-xl.jsonl' ).filter( ( c ) => ( 'en' === c.srcLang ) !== ( 'en' === c.lang ) );
const neg = rd( '../bench/cases-neg24.jsonl' );
const trs = new Map();
let sentences = 0, mtMs = 0;

async function mt( texts, src, tgt ) {
	const pair = src + '-' + tgt;

	if ( ! trs.has( pair ) ) {
		const d = `${ dir }/${ pair }/`;
		trs.set( pair, await makeTranslator( ort, {
			encoder: readFileSync( d + 'onnx/encoder_model_quantized.onnx' ), decoder: readFileSync( d + 'onnx/decoder_model_merged_quantized.onnx' ),
			tokenizer: JSON.parse( readFileSync( d + 'tokenizer.json', 'utf8' ) ), config: JSON.parse( readFileSync( d + 'config.json', 'utf8' ) ), spm: readFileSync( d + 'source.spm' ),
		}, { session: { executionProviders: [ 'cpu' ], intraOpNumThreads: 1 } } ) );
	}

	const t0 = Date.now();
	const out = await trs.get( pair ).translate( texts );
	mtMs += Date.now() - t0;
	sentences += texts.length;
	return out;
}

const rows = [];
let tp = 0, fp = 0;

for ( const c of [ ...pos, ...neg ] ) {
	const mtTo = 'en' !== c.lang ? 'en' : ( c.srcLang || 'es' );
	const s0 = sentences;
	const t0 = Date.now();
	const r = await core.check( c.doc, { lang: c.lang, mt, mtTo, paraphrase: false, repo: false } );
	const xs = r.sources.filter( ( s ) => 'xlang' === s.kind );
	const right = xs.some( ( s ) => s.title === c.title );
	const isPos = 'xlang' === c.kind;

	if ( isPos && right ) {
		tp++;
	}

	if ( ! isPos && xs.length ) {
		fp++;
	}

	const line = `| ${ c.id } | ${ c.lang }->${ mtTo } | ${ isPos ? c.title : '(none)' } | ${ xs.map( ( s ) => s.title ).join( '; ' ).slice( 0, 80 ) || '-' } | ${ isPos ? ( right ? 'found' : 'MISSED' ) : ( xs.length ? 'FALSE HIT' : 'ok' ) } | ${ sentences - s0 } | ${ Date.now() - t0 } ms |`;
	console.log( line );
	rows.push( line );
}

console.log( 'fetch stats', JSON.stringify( stats ) );
console.log( `\nFound ${ tp } of ${ pos.length } translated copies; ${ fp } of ${ neg.length } clean texts got a false hit. ${ sentences } sentences translated in ${ ( mtMs / 1000 ).toFixed( 1 ) } s (node CPU, 1 thread).` );
console.log( '\n| case | text -> looked in | expected | found (xlang) | result | sentences translated | time |\n|---|---|---|---|---|---|---|\n' + rows.join( '\n' ) );
