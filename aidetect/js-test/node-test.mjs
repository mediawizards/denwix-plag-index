// ai-core.js under onnxruntime-node vs desklib_build.py's ref.json (same token ids? same scores?).
// usage: node node-test.mjs OUT_DIR
import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-node';
import { makeDetector } from './ai-core.js';

const dir = process.argv[ 2 ];
const ref = JSON.parse( readFileSync( dir + '/ref.json', 'utf8' ) );
const det = await makeDetector( ort, { model: readFileSync( dir + '/model_quantized.onnx' ), tokenizer: JSON.parse( readFileSync( dir + '/tokenizer.json', 'utf8' ) ), meta: JSON.parse( readFileSync( dir + '/desklib.json', 'utf8' ) ) } );
let idsOk = 0, chunksOk = 0, maxDp = 0, n = 0;
for ( const r of ref ) {
	const cs = det.chunks( r.text );
	const same = cs.length === r.ids.length && cs.every( ( c, i ) => c.words === r.words[ i ] && c.ids.join() === r.ids[ i ].join() );
	idsOk += same ? 1 : 0;
	chunksOk += cs.length === r.ids.length ? 1 : 0;
	if ( ! same && cs.length ) {
		const a = cs[ 0 ].ids, b = r.ids[ 0 ];
		const k = a.findIndex( ( x, i ) => x !== b[ i ] );
		console.log( 'ids differ at', k, 'js', a.slice( k, k + 6 ).join(), 'py', ( b || [] ).slice( k, k + 6 ).join() );
	}
	for ( let i = 0; i < Math.min( 2, r.ids.length ); i++ ) {
		maxDp = Math.max( maxDp, Math.abs( ( await det.score( r.ids[ i ] ) ) - r.p[ i ] ) );
		n++;
	}
}
console.log( `token ids same: ${ idsOk }/${ ref.length }, chunk count same: ${ chunksOk }/${ ref.length }, score max |dp| ${ maxDp.toFixed( 5 ) } over ${ n } chunks` );
if ( idsOk < ref.length || maxDp > 0.01 ) {
	process.exit( 1 );
}
