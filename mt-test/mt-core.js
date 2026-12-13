/**
 * Denwix on-device translation core (plagiarism checker, free translated-copy check).
 *
 * Opus-MT (Helsinki-NLP, Marian) models as ONNX (Xenova ports): encoder_model_quantized.onnx +
 * decoder_model_merged_quantized.onnx, run by ONNX Runtime (the caller passes its `ort`).
 * Shared by assets/plgmt/mt-worker.js (browser, onnxruntime-web) and the Actions test (onnxruntime-node).
 *
 * Tokenizer: the model's tokenizer.json (SentencePiece Unigram: Viterbi over the pieces' scores,
 * Metaspace "▁" before every word, </s> at the end). Decoding: greedy, with the decoder's key/value cache.
 */

const SP = '▁';

/**
 * The pieces of a SentencePiece model file (source.spm, protobuf ModelProto): [ [ piece, score, type ] ].
 * Field 1 of the model = one piece: 1 piece (string), 2 score (float), 3 type (1 normal, 2 unknown, 3 control,
 * 4 user defined, 5 byte, 6 unused).
 */
export function readSpm( buf ) {
	const b = buf instanceof Uint8Array ? buf : new Uint8Array( buf );
	const dv = new DataView( b.buffer, b.byteOffset, b.byteLength );
	const td = new TextDecoder();
	const out = [];
	let at = 0;

	const varint = () => {
		let x = 0, m = 1, c;

		do {
			c = b[ at++ ];
			x += ( c & 127 ) * m;
			m *= 128;
		} while ( c & 128 );

		return x;
	};
	const skip = ( wt ) => {
		if ( 0 === wt ) {
			varint();
		} else if ( 1 === wt ) {
			at += 8;
		} else if ( 2 === wt ) {
			const n = varint(); // read first: `at += varint()` would add to the old `at`
			at += n;
		} else if ( 5 === wt ) {
			at += 4;
		} else {
			throw new Error( 'spm' );
		}
	};

	while ( at < b.length ) {
		const key = varint();

		if ( 10 !== key ) { // not field 1, length-delimited
			skip( key & 7 );
			continue;
		}

		const len = varint();
		const end = at + len;
		let piece = '', score = 0, type = 1;

		while ( at < end ) {
			const k = varint();

			if ( 10 === k ) {
				const n = varint();
				piece = td.decode( b.subarray( at, at + n ) );
				at += n;
			} else if ( 21 === k ) {
				score = dv.getFloat32( at, true );
				at += 4;
			} else if ( 24 === k ) {
				type = varint();
			} else {
				skip( k & 7 );
			}
		}

		out.push( [ piece, score, type ] );
	}

	return out;
}

/**
 * SentencePiece Unigram tokenizer. Ids come from the model's tokenizer.json (Marian's vocab); the
 * segmentation follows the source language's own source.spm when it is given (as transformers'
 * MarianTokenizer does: its pieces and scores, then a vocab lookup, <unk> when the vocab lacks one).
 */
export function makeTokenizer( tj, spm ) {
	const vocab = tj.model.vocab; // [ [ piece, score ], ... ], index = token id
	const ids = new Map();

	vocab.forEach( ( [ p ], id ) => {
		if ( ! ids.has( p ) ) {
			ids.set( p, id );
		}
	} );

	const unkId = ids.has( '<unk>' ) ? ids.get( '<unk>' ) : 1;
	const pieces = new Map();
	let maxLen = 1;
	let minScore = 0;
	const add = ( p, sc, id ) => {
		if ( ! pieces.has( p ) ) {
			pieces.set( p, { id, s: sc } );
		}

		maxLen = Math.max( maxLen, [ ...p ].length );
		minScore = Math.min( minScore, sc );
	};

	if ( spm ) {
		readSpm( spm ).forEach( ( [ p, sc, type ] ) => {
			if ( 1 === type || 4 === type ) {
				add( p, sc, ids.has( p ) ? ids.get( p ) : unkId );
			}
		} );
	} else {
		vocab.forEach( ( [ p, sc ], id ) => add( p, sc, id ) );
	}

	const special = new Map( ( tj.added_tokens || [] ).map( ( t ) => [ t.content, t.id ] ) );
	const eos = special.has( '</s>' ) ? special.get( '</s>' ) : 0;
	const unk = special.has( '<unk>' ) ? special.get( '<unk>' ) : 1;
	const pad = special.has( '<pad>' ) ? special.get( '<pad>' ) : vocab.length - 1;
	const unkScore = minScore - 10;

	function word( w ) {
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

				if ( hit && hit.id !== pad && hit.id !== eos && ( spm || hit.id !== unk ) ) {
					any = any || j === i;
					const sc = best[ i ] + hit.s;

					if ( sc > best[ j + 1 ] ) {
						best[ j + 1 ] = sc;
						from[ j + 1 ] = i;
						tok[ j + 1 ] = hit.id;
					}
				}
			}

			// No piece starts with this character: it becomes <unk> on its own.
			if ( ! any ) {
				const sc = best[ i ] + unkScore;

				if ( sc > best[ i + 1 ] ) {
					best[ i + 1 ] = sc;
					from[ i + 1 ] = i;
					tok[ i + 1 ] = unk;
				}
			}
		}

		const ids = [];

		for ( let k = n; k > 0; k = from[ k ] ) {
			ids.push( tok[ k ] );
		}

		// SentencePiece joins a run of unknown characters into one <unk>.
		return ids.reverse().filter( ( id, k, a ) => ! ( id === unk && k > 0 && a[ k - 1 ] === unk ) );
	}

	return {
		eos, pad, unk,
		encode( text, max = 256 ) {
			const words = String( text ).normalize( 'NFKC' ).split( /\s+/ ).filter( Boolean );
			const ids = words.flatMap( ( w ) => word( SP + w ) ).slice( 0, max - 1 );
			ids.push( eos );
			return ids;
		},
		decode( ids ) {
			return ids.filter( ( id ) => id !== eos && id !== pad && id !== unk ).map( ( id ) => ( vocab[ id ] || [ '' ] )[ 0 ] ).join( '' ).split( SP ).join( ' ' ).trim();
		},
	};
}

/**
 * A translator for one model. files = { encoder, decoder: Uint8Array (ONNX), tokenizer, config: JSON }.
 * Returns { translate( texts[] ) -> Promise<string[]> }.
 */
export async function makeTranslator( ort, files, opts = {} ) {
	const so = { executionProviders: [ 'wasm' ], graphOptimizationLevel: 'all', ...( opts.session || {} ) };
	const enc = await ort.InferenceSession.create( files.encoder, so );
	const dec = await ort.InferenceSession.create( files.decoder, so );
	const tk = makeTokenizer( files.tokenizer, files.spm );
	const cfg = files.config;
	const start = cfg.decoder_start_token_id ?? tk.pad;
	const eos = cfg.eos_token_id ?? tk.eos;
	const heads = cfg.decoder_attention_heads;
	const dh = cfg.d_model / heads;
	const pastNames = dec.inputNames.filter( ( n ) => n.startsWith( 'past_key_values.' ) );
	const BATCH = opts.batch || 8;

	const i64 = ( arr, dims ) => new ort.Tensor( 'int64', BigInt64Array.from( arr, ( x ) => BigInt( x ) ), dims );

	async function batch( texts ) {
		const toks = texts.map( ( t ) => tk.encode( t ) );
		const B = toks.length;
		const S = Math.max( ...toks.map( ( t ) => t.length ) );
		const ids = [], mask = [];

		toks.forEach( ( t ) => {
			for ( let k = 0; k < S; k++ ) {
				ids.push( k < t.length ? t[ k ] : tk.pad );
				mask.push( k < t.length ? 1 : 0 );
			}
		} );

		const attn = i64( mask, [ B, S ] );
		const { last_hidden_state: hidden } = await enc.run( { input_ids: i64( ids, [ B, S ] ), attention_mask: attn } );
		const out = Array.from( { length: B }, () => [] );
		const done = new Uint8Array( B );
		let last = new Array( B ).fill( start );
		let past = null; // name -> tensor
		const maxSteps = Math.min( 256, Math.round( S * 2 ) + 10 );

		for ( let step = 0; step < maxSteps; step++ ) {
			const feeds = { input_ids: i64( last, [ B, 1 ] ), encoder_attention_mask: attn, encoder_hidden_states: hidden };

			if ( dec.inputNames.includes( 'use_cache_branch' ) ) {
				feeds.use_cache_branch = new ort.Tensor( 'bool', new Uint8Array( [ past ? 1 : 0 ] ), [ 1 ] );
			}

			for ( const n of pastNames ) {
				feeds[ n ] = past ? past[ n ] : new ort.Tensor( 'float32', new Float32Array( 0 ), [ B, heads, 0, dh ] );
			}

			const res = await dec.run( feeds );
			const logits = res.logits;
			const V = logits.dims[ 2 ];
			const data = logits.data;
			const next = [];

			for ( let b = 0; b < B; b++ ) {
				if ( done[ b ] ) {
					next.push( tk.pad );
					continue;
				}

				let best = -Infinity, arg = eos;
				const off = b * V; // dims [ B, 1, V ]

				for ( let v = 0; v < V; v++ ) {
					if ( v !== tk.pad && data[ off + v ] > best ) {
						best = data[ off + v ];
						arg = v;
					}
				}

				if ( arg === eos ) {
					done[ b ] = 1;
				} else {
					out[ b ].push( arg );
				}

				next.push( arg );
			}

			if ( done.every( Boolean ) ) {
				break;
			}

			// Decoder self-attention cache grows every step; the cross-attention cache is made once (step 0).
			const np = {};

			for ( const n of pastNames ) {
				const pres = res[ n.replace( 'past_key_values', 'present' ) ];
				np[ n ] = n.includes( '.encoder.' ) && past ? past[ n ] : pres;
			}

			past = np;
			last = next;
		}

		return out.map( ( o ) => tk.decode( o ) );
	}

	return {
		tokenizer: tk,
		async translate( texts, onBatch ) {
			const res = [];

			// Similar lengths together waste less padding.
			const order = texts.map( ( t, i ) => i ).sort( ( a, b ) => texts[ a ].length - texts[ b ].length );

			for ( let k = 0; k < order.length; k += BATCH ) {
				const part = order.slice( k, k + BATCH );
				const got = await batch( part.map( ( i ) => texts[ i ] ) );
				part.forEach( ( i, j ) => {
					res[ i ] = got[ j ];
				} );
				( onBatch || opts.onBatch )?.( Math.min( order.length, k + BATCH ), order.length );
			}

			return res;
		},
	};
}

/** Model files for a pair on Hugging Face (Xenova's ONNX ports of Helsinki-NLP Opus-MT). */
export const MT_FILES = [ 'onnx/encoder_model_quantized.onnx', 'onnx/decoder_model_merged_quantized.onnx', 'tokenizer.json', 'config.json', 'source.spm' ];
export const MT_PAIRS = [ 'es-en', 'de-en', 'fr-en', 'it-en', 'ar-en', 'en-es', 'en-de', 'en-fr', 'en-it', 'en-ar' ];
export const mtRepo = ( pair ) => 'Xenova/opus-mt-' + pair;
