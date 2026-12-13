// Why translated copies are missed: back-translate each case's translated passage (truth) with Opus-MT and
// compare it with the original Wikipedia passage (bench/cases.jsonl, kind 'exact', same title + language).
// Per case: share of back-translated words inside 3/4/5-word runs that also occur in the original, per sentence.
// usage: node xl-diag.mjs MODELS_DIR
import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-node';
import { makeTranslator } from './mt-core.js';

const dir = process.argv[ 2 ];
const rd = ( f ) => readFileSync( f, 'utf8' ).trim().split( '\n' ).map( JSON.parse );
const orig = rd( '../bench/cases.jsonl' ).filter( ( c ) => 'exact' === c.kind );
const pos = rd( '../bench/cases-xl.jsonl' ).filter( ( c ) => ( 'en' === c.srcLang ) !== ( 'en' === c.lang ) );
const trs = new Map();
const words = ( s ) => s.toLowerCase().match( /[\p{L}\p{N}]+/gu ) || [];
const grams = ( w, k ) => new Set( w.map( ( _, i ) => w.slice( i, i + k ).join( ' ' ) ).filter( ( _, i ) => i + k <= w.length ) );
const cover = ( w, set, k ) => {
	const on = new Uint8Array( w.length );
	for ( let i = 0; i + k <= w.length; i++ ) {
		if ( set.has( w.slice( i, i + k ).join( ' ' ) ) ) {
			on.fill( 1, i, i + k );
		}
	}
	return on.reduce( ( a, x ) => a + x, 0 );
};

async function mt( texts, pair ) {
	if ( ! trs.has( pair ) ) {
		const d = `${ dir }/${ pair }/`;
		trs.set( pair, await makeTranslator( ort, {
			encoder: readFileSync( d + 'onnx/encoder_model_quantized.onnx' ), decoder: readFileSync( d + 'onnx/decoder_model_merged_quantized.onnx' ),
			tokenizer: JSON.parse( readFileSync( d + 'tokenizer.json', 'utf8' ) ), config: JSON.parse( readFileSync( d + 'config.json', 'utf8' ) ), spm: readFileSync( d + 'source.spm' ),
		}, { session: { executionProviders: [ 'cpu' ] } } ) );
	}
	return trs.get( pair ).translate( texts );
}

console.log( '| case | sentences | words | in 3-word runs | in 4-word runs | in 5-word runs | per-sentence share (5-word) |\n|---|---|---|---|---|---|---|' );

for ( const c of pos ) {
	const o = orig.find( ( x ) => x.title === c.title && x.lang === c.srcLang );
	if ( ! o ) {
		console.log( `| ${ c.id } | original not found |` );
		continue;
	}
	const ow = words( o.doc.slice( o.truth[ 0 ], o.truth[ 1 ] ) );
	const sents = c.doc.slice( c.truth[ 0 ], c.truth[ 1 ] ).match( /[^.!?؟]+[.!?؟]*/g ).map( ( s ) => s.trim() ).filter( ( s ) => s.length > 3 );
	const back = await mt( sents, c.lang + '-' + c.srcLang );
	const bw = back.flatMap( words );
	const g = ( k ) => grams( ow, k );
	const pct = ( k ) => Math.round( 100 * cover( bw, g( k ), k ) / Math.max( 1, bw.length ) ) + '%';
	const per = back.map( ( s ) => {
		const w = words( s );
		return Math.round( 100 * cover( w, g( 5 ), 5 ) / Math.max( 1, w.length ) );
	} );
	console.log( `| ${ c.id } | ${ sents.length } | ${ bw.length } | ${ pct( 3 ) } | ${ pct( 4 ) } | ${ pct( 5 ) } | ${ per.join( ' ' ) } |` );
	if ( 'en2de-0' === c.id || 'es2en-0' === c.id ) {
		console.log( '\n  original: ' + o.doc.slice( o.truth[ 0 ], o.truth[ 1 ] ).slice( 0, 500 ) + '\n  back:     ' + back.join( ' ' ).slice( 0, 500 ) + '\n' );
	}
}
