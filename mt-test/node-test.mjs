// Our translator core (mt-core.js) under onnxruntime-node vs the transformers reference (ref.json).
// usage: node node-test.mjs MODELS_DIR ref.json   -> prints per pair: token ids equal?, outputs, time
import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-node';
import { makeTranslator, makeTokenizer, MT_PAIRS } from './mt-core.js';

const [ dir, refFile ] = process.argv.slice( 2 );
const ref = JSON.parse( readFileSync( refFile, 'utf8' ) );
const S = JSON.parse( readFileSync( 'sentences.json', 'utf8' ) );
let bad = 0;
const summary = [];

for ( const pair of MT_PAIRS ) {
	const d = `${ dir }/${ pair }/`;
	const tokenizer = JSON.parse( readFileSync( d + 'tokenizer.json', 'utf8' ) );
	const config = JSON.parse( readFileSync( d + 'config.json', 'utf8' ) );
	const spm = readFileSync( d + 'source.spm' );
	const tk = makeTokenizer( tokenizer, spm );
	const texts = S[ pair.split( '-' )[ 0 ] ];
	const idsOk = texts.map( ( t, i ) => JSON.stringify( tk.encode( t ) ) === JSON.stringify( ref[ pair ].ids[ i ] ) );
	const t0 = Date.now();
	const tr = await makeTranslator( ort, { encoder: readFileSync( d + 'onnx/encoder_model_quantized.onnx' ), decoder: readFileSync( d + 'onnx/decoder_model_merged_quantized.onnx' ), tokenizer, config, spm }, { session: { executionProviders: [ 'cpu' ] } } );
	const t1 = Date.now();
	const out = await tr.translate( texts );
	const t2 = Date.now();
	const same = out.map( ( o, i ) => o === ref[ pair ].out[ i ] );
	console.log( `\n${ pair }: ids ${ idsOk.join( ' ' ) } | same text ${ same.join( ' ' ) } | load ${ t1 - t0 } ms, translate ${ t2 - t1 } ms` );
	out.forEach( ( o, i ) => {
		console.log( '  ours: ' + o );

		if ( ! same[ i ] ) {
			console.log( '  ref : ' + ref[ pair ].out[ i ] );
			if ( ! idsOk[ i ] ) {
				console.log( '  ids ours ' + JSON.stringify( tk.encode( texts[ i ] ) ) + '\n  ids ref  ' + JSON.stringify( ref[ pair ].ids[ i ] ) );
			}
		}
	} );
	bad += idsOk.filter( ( x ) => ! x ).length;
	summary.push( `| ${ pair } | ${ idsOk.filter( Boolean ).length }/3 | ${ same.filter( Boolean ).length }/3 | ${ t2 - t1 } ms |` );
}

console.log( '\n| pair | token ids = reference | text = reference (int8 vs fp32 may differ) | node CPU time, 3 sentences |\n|---|---|---|---|\n' + summary.join( '\n' ) );
process.exit( bad ? 1 : 0 );
