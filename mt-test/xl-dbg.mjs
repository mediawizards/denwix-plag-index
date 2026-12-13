// One case step by step: back-translate the truth passage, check it as plain English; then the whole doc.
import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-node';
import { makeTranslator } from './mt-core.js';
import * as core from '../bench/engine/plag-core.js';
import { install, stats } from '../bench/cache-fetch.mjs';

install(); // HF_TOKEN sign-in, retries on 429, Wikipedia 1 request/1.3 s, disk cache

const dir = process.argv[ 2 ];
const id = process.argv[ 3 ] || 'en2de-0';
const c = readFileSync( '../bench/cases-xl.jsonl', 'utf8' ).trim().split( '\n' ).map( JSON.parse ).find( ( x ) => x.id === id );
const pair = c.lang + '-' + ( 'en' === c.lang ? c.srcLang : 'en' );
const d = `${ dir }/${ pair }/`;
const tr = await makeTranslator( ort, { encoder: readFileSync( d + 'onnx/encoder_model_quantized.onnx' ), decoder: readFileSync( d + 'onnx/decoder_model_merged_quantized.onnx' ), tokenizer: JSON.parse( readFileSync( d + 'tokenizer.json', 'utf8' ) ), config: JSON.parse( readFileSync( d + 'config.json', 'utf8' ) ), spm: readFileSync( d + 'source.spm' ) }, { session: { executionProviders: [ 'cpu' ] } } );
const L = pair.split( '-' )[ 1 ];
const sents = c.doc.slice( c.truth[ 0 ], c.truth[ 1 ] ).match( /[^.!?؟]+[.!?؟]*/g ).map( ( s ) => s.trim() );
const back = ( await tr.translate( sents ) ).join( ' ' );
console.log( 'BACK:', back.slice( 0, 400 ) );
for ( const minHits of [ 6, 12 ] ) {
	const r = await core.check( back, { lang: L, indexes: [ L ], paraphrase: false, repo: false, minHits } );
	console.log( `plain check of back text (minHits ${ minHits }): ${ r.matchedPct }%`, r.sources.slice( 0, 3 ).map( ( s ) => s.title + ' ' + s.pct + '%' ).join( ' | ' ) );
}
const calls = [];
const mt = async ( texts, src, tgt ) => {
	const o = await tr.translate( texts );
	calls.push( { n: texts.length, sample: texts.slice( 0, 2 ), out: o.slice( 0, 2 ) } );
	return o;
};
globalThis.XLDBG = 1;
const r = await core.check( c.doc, { lang: c.lang, mt, mtTo: L, paraphrase: false, repo: false } );
console.log( 'full doc: xlang sources', r.sources.filter( ( s ) => 'xlang' === s.kind ).map( ( s ) => s.title ), 'all', r.sources.map( ( s ) => s.kind + ':' + s.title ).slice( 0, 5 ) );
console.log( 'mt calls', JSON.stringify( calls ).slice( 0, 1500 ) );
console.log( 'fetch stats', JSON.stringify( stats ) );
