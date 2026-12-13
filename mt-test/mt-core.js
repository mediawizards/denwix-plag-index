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

/** SentencePiece Unigram tokenizer from a Hugging Face tokenizer.json. */
export function makeTokenizer( tj ) {
	const vocab = tj.model.vocab; // [ [ piece, score ], ... ], index = token id
	const pieces = new Map();
	let maxLen = 1;
	let minScore = 0;

	vocab.forEach( ( [ p, s ], id ) => {
		if ( ! pieces.has( p ) ) {
			pieces.set( p, { id, s } );
		}

		maxLen = Math.max( maxLen, [ ...p ].length );
		minScore = Math.min( minScore, s );
	} );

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

				if ( hit && hit.id !== pad && hit.id !== eos && hit.id !== unk ) {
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
	const tk = makeTokenizer( files.tokenizer );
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
		async translate( texts ) {
			const res = [];

			// Similar lengths together waste less padding.
			const order = texts.map( ( t, i ) => i ).sort( ( a, b ) => texts[ a ].length - texts[ b ].length );

			for ( let k = 0; k < order.length; k += BATCH ) {
				const part = order.slice( k, k + BATCH );
				const got = await batch( part.map( ( i ) => texts[ i ] ) );
				part.forEach( ( i, j ) => {
					res[ i ] = got[ j ];
				} );
				opts.onBatch?.( Math.min( order.length, k + BATCH ), order.length );
			}

			return res;
		},
	};
}

/** Model files for a pair on Hugging Face (Xenova's ONNX ports of Helsinki-NLP Opus-MT). */
export const MT_FILES = [ 'onnx/encoder_model_quantized.onnx', 'onnx/decoder_model_merged_quantized.onnx', 'tokenizer.json', 'config.json' ];
export const MT_PAIRS = [ 'es-en', 'de-en', 'fr-en', 'it-en', 'ar-en', 'en-es', 'en-de', 'en-fr', 'en-it', 'en-ar' ];
export const mtRepo = ( pair ) => 'Xenova/opus-mt-' + pair;
