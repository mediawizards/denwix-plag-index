// denwix-plg-ai: helper worker for the Denwix plagiarism checker (Cloudflare Workers AI, free tier).
// GET  /pmc/PMC123   -> plain text of that PubMed Central OA article (latest version), from the NLM bucket on AWS.
// POST /             {"texts": [...]} (max 64 texts, 2000 chars each) -> {"dims": n, "vectors": [[...]]} (int8, scaled by 127).
// POST /tr           {"texts": [...] (max 16, 600 chars), "src": "es", "tgts": ["en","de"]} -> {"out": {"en": [...], "de": [...]}}
//                    m2m100 translation for the cross-language lookup. 503 {"quota":true} when the daily free quota is spent.
// POST /ai           {"text": "..."} -> {"p": 0..1, "ai": bool, "t": threshold, "chunks": [{"i","e","p"}]}
//                    AI-writing score: bge-m3 vectors of ~200-word chunks x logistic model (aidetect/model.json on Hugging Face).
const ORIGINS = [ 'https://denwix.com', 'http://127.0.0.1:9090' ];
const LANGS = [ 'en', 'es', 'de', 'fr', 'it', 'ar' ];
const MODEL_URL = 'https://huggingface.co/datasets/mediawizards01/denwix-plag-index/resolve/main/aidetect/model.json';
let MODEL = null, MODEL_AT = 0;

export default {
	async fetch( req, env ) {
		const origin = req.headers.get( 'Origin' ) || '';
		const cors = { 'Access-Control-Allow-Origin': ORIGINS.includes( origin ) ? origin : ORIGINS[ 0 ], 'Access-Control-Allow-Methods': 'GET, POST', 'Access-Control-Allow-Headers': 'Content-Type', 'Vary': 'Origin' };
		if ( 'OPTIONS' === req.method ) return new Response( null, { headers: cors } );
		const path = new URL( req.url ).pathname;
		const pm = 'GET' === req.method && path.match( /^\/pmc\/(PMC\d{1,9})$/ );
		if ( pm ) return pmcText( pm[ 1 ], cors );
		const em = 'GET' === req.method && path.match( /^\/epmc\/(PPR\d{1,9})$/ );
		if ( em ) return epmcText( em[ 1 ], cors );
		if ( 'POST' !== req.method ) return new Response( 'POST only', { status: 405, headers: cors } );
		let body;
		try { body = await req.json(); } catch ( e ) { return new Response( 'bad json', { status: 400, headers: cors } ); }
		try {
			if ( '/tr' === path ) return json( await translate( env, body ), cors );
			if ( '/ai' === path ) return json( await aiScore( env, body ), cors );
			const texts = Array.isArray( body && body.texts ) ? body.texts.slice( 0, 64 ).map( ( t ) => String( t ).slice( 0, 2000 ) ) : [];
			if ( ! texts.length ) return new Response( 'no texts', { status: 400, headers: cors } );
			const t0 = Date.now();
			const vectors = await embed( env, texts );
			return json( { dims: vectors[ 0 ].length, ms: Date.now() - t0, vectors }, cors );
		} catch ( e ) {
			const msg = String( e && e.message || e );
			// Free daily neurons used up (or the model is busy): the page simply skips this step.
			const quota = /quota|limit|neuron|429|capacity/i.test( msg );
			return json( { error: msg.slice( 0, 200 ), quota }, cors, quota ? 503 : 400 );
		}
	},
};

function json( o, cors, status = 200 ) {
	return new Response( JSON.stringify( o ), { status, headers: { ...cors, 'Content-Type': 'application/json', 'Cache-Control': 'no-store' } } );
}

async function embed( env, texts ) {
	const out = await env.AI.run( '@cf/baai/bge-m3', { text: texts } );
	return out.data.map( ( v ) => {
		const n = Math.hypot( ...v ) || 1;
		return v.map( ( x ) => Math.round( 127 * x / n ) );
	} );
}

async function translate( env, body ) {
	const src = String( body && body.src || '' );
	const texts = Array.isArray( body && body.texts ) ? body.texts.slice( 0, 16 ).map( ( t ) => String( t ).slice( 0, 600 ) ).filter( Boolean ) : [];
	const tgts = ( Array.isArray( body && body.tgts ) ? body.tgts : [] ).filter( ( l ) => LANGS.includes( l ) && l !== src ).slice( 0, 5 );
	if ( ! LANGS.includes( src ) || ! texts.length || ! tgts.length ) throw new Error( 'bad request' );
	// The free plan allows 50 subrequests per call: neighbouring sentences are joined into groups so
	// that at most 40 model runs are made. out[tgt][g] is the translation of group g (texts groups[g]).
	const per = Math.ceil( texts.length * tgts.length / 40 );
	const groups = [];
	for ( let i = 0; i < texts.length; i += per ) groups.push( Array.from( { length: Math.min( per, texts.length - i ) }, ( _, k ) => i + k ) );
	const out = {};
	await Promise.all( tgts.map( async ( tgt ) => {
		out[ tgt ] = await Promise.all( groups.map( async ( g ) => {
			const r = await env.AI.run( '@cf/meta/m2m100-1.2b', { text: g.map( ( k ) => texts[ k ] ).join( ' ' ), source_lang: src, target_lang: tgt } );
			return String( r && r.translated_text || '' );
		} ) );
	} ) );
	return { src, groups, out };
}

async function model() {
	if ( MODEL && Date.now() - MODEL_AT < 3600e3 ) return MODEL;
	const r = await fetch( MODEL_URL, { cf: { cacheTtl: 3600, cacheEverything: true } } );
	if ( ! r.ok ) throw new Error( 'model unavailable' );
	MODEL = await r.json();
	MODEL_AT = Date.now();
	return MODEL;
}

// Same chunking as train.py: ~200-word pieces (the model was trained on 150-400 word texts).
function chunks( text ) {
	const out = [];
	const re = /\S+/g;
	let m, n = 0, start = -1, end = 0;
	while ( ( m = re.exec( text ) ) ) {
		if ( start < 0 ) start = m.index;
		end = m.index + m[ 0 ].length;
		if ( ++n >= 200 ) { out.push( [ start, end ] ); n = 0; start = -1; }
	}
	if ( start >= 0 ) {
		if ( n < 80 && out.length ) out[ out.length - 1 ][ 1 ] = end; // short tail joins the last piece
		else out.push( [ start, end ] );
	}
	return out.slice( 0, 24 );
}

async function aiScore( env, body ) {
	const text = String( body && body.text || '' ).slice( 0, 60000 );
	const words = ( text.match( /\S+/g ) || [] ).length;
	if ( words < 80 ) throw new Error( 'too short' );
	const M = await model();
	const parts = chunks( text );
	const vecs = await embed( env, parts.map( ( [ i, e ] ) => text.slice( i, e ).slice( 0, 2000 ) ) );
	const sig = ( z ) => 1 / ( 1 + Math.exp( -z ) );
	const out = parts.map( ( [ i, e ], k ) => {
		let z = M.b;
		for ( let d = 0; d < M.w.length; d++ ) z += M.w[ d ] * vecs[ k ][ d ] / 127;
		return { i, e, z, p: sig( z - M.t ) };
	} );
	// Document verdict: word-weighted mean margin over the 1%-FPR threshold.
	let zs = 0, ws = 0;
	for ( const c of out ) { const w = c.e - c.i; zs += w * ( c.z - M.t ); ws += w; }
	const zm = zs / ws;
	return { p: sig( zm ), ai: zm > 0, t: M.t, version: M.trained, chunks: out.map( ( c ) => ( { i: c.i, e: c.e, p: Math.round( c.p * 1000 ) / 1000, ai: c.z > M.t } ) ) };
}

const S3 = 'https://pmc-oa-opendata.s3.amazonaws.com/';
async function pmcText( id, cors ) {
	const hit = await caches.default.match( S3 + id );
	if ( hit ) return withCors( hit, cors );
	const list = await ( await fetch( S3 + '?list-type=2&delimiter=/&prefix=' + id + '.' ) ).text();
	const vers = [ ...list.matchAll( /<Prefix>(PMC\d+\.(\d+))\/<\/Prefix>/g ) ].sort( ( a, b ) => b[ 2 ] - a[ 2 ] );
	if ( ! vers.length ) return new Response( 'not found', { status: 404, headers: cors } );
	const r = await fetch( S3 + vers[ 0 ][ 1 ] + '/' + vers[ 0 ][ 1 ] + '.txt' );
	if ( ! r.ok ) return new Response( 'not found', { status: 404, headers: cors } );
	const text = ( await r.text() ).slice( 0, 400000 );
	const res = new Response( text, { headers: { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'public, max-age=86400' } } );
	await caches.default.put( S3 + id, res.clone() );
	return withCors( res, cors );
}
// Europe PMC preprint full text (JATS XML from their REST API) -> plain body text, cached a day.
const EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest/';
async function epmcText( id, cors ) {
	const key = EPMC + id + '/fullTextXML';
	const hit = await caches.default.match( key );
	if ( hit ) return withCors( hit, cors );
	const r = await fetch( key );
	if ( ! r.ok ) return new Response( 'not found', { status: 404, headers: cors } );
	let xml = await r.text();
	const b = xml.indexOf( '<body' );
	xml = b >= 0 ? xml.slice( b, xml.indexOf( '</body>', b ) + 7 ) : '';
	const text = xml.replace( /<(xref|table-wrap|fig|disp-formula|inline-formula|ref-list)\b[^]*?<\/\1>/g, ' ' )
		.replace( /<[^>]+>/g, ' ' ).replace( /&lt;/g, '<' ).replace( /&gt;/g, '>' ).replace( /&quot;/g, '"' ).replace( /&#x?[0-9a-f]+;/gi, ' ' ).replace( /&amp;/g, '&' )
		.replace( /\s+/g, ' ' ).trim().slice( 0, 400000 );
	if ( ! text ) return new Response( 'not found', { status: 404, headers: cors } );
	const res = new Response( text, { headers: { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'public, max-age=86400' } } );
	await caches.default.put( key, res.clone() );
	return withCors( res, cors );
}
function withCors( r, cors ) {
	const out = new Response( r.body, r );
	for ( const [ k, v ] of Object.entries( cors ) ) out.headers.set( k, v );
	return out;
}
