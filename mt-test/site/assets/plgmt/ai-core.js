/* Denwix plagiarism checker: on-device "AI writing" score (core, shared by ai-worker.js and the tests).
 *
 * Model: desklib/ai-text-detector-v1.01 (MIT; DeBERTa-v3-large, mean pooling, one output = AI chance),
 * converted to ONNX int8 by index-repo aidetect/desklib_build.py, which also sets the thresholds in
 * desklib.json on held-out human and AI texts (at most 1% of human chunks scored as AI).
 * English only. The text is split into chunks of up to 510 tokens; each chunk is "ai", "human" or
 * "unsure"; the document score is the share of words in "ai" chunks.
 */
const SP = '\u2581';
export const AI_FILES = [ 'model_quantized.onnx', 'tokenizer.json', 'desklib.json' ];
export const AI_BASE = 'https://huggingface.co/datasets/mediawizards01/denwix-plag-index/resolve/main/aidetect/desklib/';

/** SentencePiece Unigram over tokenizer.json's pieces (as transformers' DebertaV2 tokenizer). */
export function makeTokenizer( tj ) {
	const vocab = tj.model.vocab;
	const skip = new Set( ( tj.added_tokens || [] ).map( ( t ) => t.id ) );
	const unk = Number.isInteger( tj.model.unk_id ) ? tj.model.unk_id : 3;
	const pieces = new Map();
	let maxLen = 1;
	let minScore = 0;

	vocab.forEach( ( [ p, sc ], id ) => {
		if ( skip.has( id ) || pieces.has( p ) ) {
			return;
		}

		pieces.set( p, { id, s: sc } );
		maxLen = Math.max( maxLen, [ ...p ].length );
		minScore = Math.min( minScore, sc );
	} );

	const unkScore = minScore - 10;
	const memo = new Map();

	function word( w ) {
		if ( memo.has( w ) ) {
			return memo.get( w );
		}

		const ch = [ ...w ];
		const n = ch.length;
		const best = new Float64Array( n + 1 ).fill( -Infinity );
		const from = new Int32Array( n + 1 ).fill( -1 );
		const tok = new Int32Array( n + 1 ).fill( -1 );
		best[ 0 ] = 0;

		for ( let i = 0; i < n; i++ ) {
			if ( best[ i ] === -Infinity ) {
				continue;
			}

			let any = false;
			let piece = '';

			for ( let j = i; j < Math.min( n, i + maxLen ); j++ ) {
				piece += ch[ j ];
				const hit = pieces.get( piece );

				if ( hit ) {
					any = any || j === i;
					const sc = best[ i ] + hit.s;

					if ( sc > best[ j + 1 ] ) {
						best[ j + 1 ] = sc;
						from[ j + 1 ] = i;
						tok[ j + 1 ] = hit.id;
					}
				}
			}

			if ( ! any && best[ i ] + unkScore > best[ i + 1 ] ) {
				best[ i + 1 ] = best[ i ] + unkScore;
				from[ i + 1 ] = i;
				tok[ i + 1 ] = unk;
			}
		}

		const ids = [];

		for ( let k = n; k > 0; k = from[ k ] ) {
			ids.push( tok[ k ] );
		}

		const out = ids.reverse().filter( ( id, k, a ) => ! ( id === unk && k > 0 && a[ k - 1 ] === unk ) );

		if ( memo.size < 50000 ) {
			memo.set( w, out );
		}

		return out;
	}

	return { word: ( w ) => word( SP + w ) };
}

export const wordsOf = ( text ) => String( text ).normalize( 'NFKC' ).split( /\s+/ ).filter( Boolean );

/** [ { ids, words } ]: chunks of <= max tokens; a short last chunk (< 120 words) is filled from before. */
export function chunk( tk, text, max = 510 ) {
	const per = wordsOf( text ).map( ( w ) => tk.word( w ).slice( 0, max ) );
	const out = [];
	let cur = [];
	let n = 0;

	per.forEach( ( ids, i ) => {
		if ( cur.length && cur.length + ids.length > max ) {
			out.push( { ids: cur, words: n, end: i } );
			cur = [];
			n = 0;
		}

		cur = cur.concat( ids );
		n++;
	} );

	if ( per.length ) {
		out.push( { ids: cur, words: n, end: per.length } );
	}

	const last = out[ out.length - 1 ];

	if ( out.length > 1 && last.words < 120 ) {
		let k = last.end - last.words;

		while ( k > 0 && per[ k - 1 ].length + last.ids.length <= max ) {
			k--;
			last.ids = per[ k ].concat( last.ids );
		}
	}

	return out.map( ( c ) => ( { ids: c.ids, words: c.words } ) );
}

/** The page's verdict from chunk results [ { p, words } ] (same rules as desklib_build.py). */
export function verdict( parts, meta ) {
	const tot = parts.reduce( ( s, c ) => s + c.words, 0 );

	if ( tot < meta.min_words ) {
		return { kind: 'short', pct: 0, words: tot };
	}

	const ai = parts.reduce( ( s, c ) => s + ( c.p > meta.t_hi ? c.words : 0 ), 0 );
	const unsure = parts.reduce( ( s, c ) => s + ( c.p > meta.t_lo && c.p <= meta.t_hi ? c.words : 0 ), 0 );

	if ( unsure * 2 > tot ) {
		return { kind: 'unsure', pct: 0, words: tot };
	}

	const pct = Math.round( ( 100 * ai ) / tot );

	return { kind: pct >= meta.doc_min_pct ? 'ai' : 'low', pct, words: tot };
}

/** files = { model: Uint8Array, tokenizer: JSON, meta: JSON }. Returns { check( text, onStep ) }. */
export async function makeDetector( ort, files ) {
	const tk = makeTokenizer( files.tokenizer );
	const meta = files.meta;
	const sess = await ort.InferenceSession.create( files.model, { graphOptimizationLevel: 'all' } );

	async function score( ids ) {
		// Always meta.seq (512) tokens, padded: the model was traced at that length.
		const n = ids.length + 2;
		const seq = meta.seq || n;
		const a = new BigInt64Array( seq ).fill( BigInt( meta.pad || 0 ) );
		const m = new BigInt64Array( seq );
		[ meta.cls, ...ids, meta.sep ].forEach( ( x, i ) => {
			a[ i ] = BigInt( x );
			m[ i ] = 1n;
		} );
		const feeds = {
			input_ids: new ort.Tensor( 'int64', a, [ 1, seq ] ),
			attention_mask: new ort.Tensor( 'int64', m, [ 1, seq ] ),
		};
		const out = await sess.run( feeds );
		const z = Number( out.logit.data[ 0 ] );

		return 1 / ( 1 + Math.exp( -z ) );
	}

	return {
		meta,
		chunks: ( text ) => chunk( tk, text, meta.max_tokens ),
		score,
		async check( text, onStep = () => {} ) {
			const cs = chunk( tk, text, meta.max_tokens );
			const tot = cs.reduce( ( s, c ) => s + c.words, 0 );

			if ( tot < meta.min_words ) {
				return verdict( cs.map( ( c ) => ( { p: 0, words: c.words } ) ), meta );
			}

			const parts = [];

			for ( const c of cs ) {
				parts.push( { p: await score( c.ids ), words: c.words } );
				onStep( parts.length, cs.length );
			}

			return { ...verdict( parts, meta ), parts };
		},
	};
}
