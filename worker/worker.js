// denwix-plg-ai: helper worker for the Denwix plagiarism checker (Cloudflare Workers AI, free tier).
// GET  /pmc/PMC123   -> plain text of that PubMed Central OA article (latest version), from the NLM bucket on AWS.
// POST /             {"texts": [...]} (max 64 texts, 2000 chars each) -> {"dims": n, "vectors": [[...]]} (int8, scaled by 127).
// POST /tr           {"texts": [...] (max 16, 600 chars), "src": "es", "tgts": ["en","de"]} -> {"out": {"en": [...], "de": [...]}}
//                    m2m100 translation for the cross-language lookup. 503 {"quota":true} when the daily free quota is spent.
// POST /gen          {"key","model","prompt"} -> {"text"}   training data only (aidetect/gen.py), needs the GEN_KEY secret.
//                    Free Workers AI text models; the caller keeps a small nightly cap so the shared daily quota stays free.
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
			if ( '/tr' === path ) {
				const lim = await xlangAllowed( env, body );
				if ( lim ) return json( { error: 'limit', limit: lim }, cors );
				return json( await translate( env, body ), cors );
			}
			if ( '/ai' === path ) return json( await aiScore( env, body ), cors );
			if ( '/gen' === path ) return json( await gen( env, body ), cors );
			if ( path.startsWith( '/repo/' ) ) return json( await repo( env, path.slice( 6 ), body, req ), cors );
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

/*
 * Cross-language checks are for paid codes only, with a daily limit so the free Workers AI quota
 * (shared with the paraphrase step) is never used up: XL_PER_CODE checks per code, XL_PER_DAY in all.
 * One check = one random job id (several /tr calls); only its first call is counted.
 * Returns '' when allowed, else 'you' or 'day'.
 */
const XL_PER_CODE = 5;
const XL_PER_DAY = 40;
async function xlangAllowed( env, body ) {
	const code = String( body && body.code || '' ).trim();
	const job = String( body && body.job || '' );
	if ( code.length < 6 || ! /^[a-z0-9]{8,32}$/i.test( job ) ) return 'you';
	const db = env.REPO;
	if ( ! db ) return 'day';
	await schema( db );
	const day = new Date().toISOString().slice( 0, 10 );
	const kj = 'xj:' + day + ':' + job;
	const kc = 'xc:' + day + ':' + ( await sha256( 'denwix-xl|' + code.toUpperCase() ) ).slice( 0, 16 );
	const ka = 'xa:' + day;
	const q = await db.prepare( 'SELECT k, n FROM quota WHERE k IN (?, ?, ?)' ).bind( kj, kc, ka ).all();
	const used = Object.fromEntries( q.results.map( ( r ) => [ r.k, r.n ] ) );
	if ( used[ kj ] ) return '';
	if ( ( used[ kc ] || 0 ) >= XL_PER_CODE ) return 'you';
	if ( ( used[ ka ] || 0 ) >= XL_PER_DAY ) return 'day';
	const up = 'INSERT INTO quota (k, n) VALUES (?, 1) ON CONFLICT(k) DO UPDATE SET n = n + 1';
	await db.batch( [ db.prepare( up ).bind( kj ), db.prepare( up ).bind( kc ), db.prepare( up ).bind( ka ),
		db.prepare( 'DELETE FROM quota WHERE k NOT LIKE ?' ).bind( '%:' + day + '%' ) ] );
	return '';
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

const GEN_MODELS = [ '@cf/meta/llama-3.1-8b-instruct-fast', '@cf/meta/llama-3.2-3b-instruct', '@cf/mistralai/mistral-small-3.1-24b-instruct', '@cf/qwen/qwen3-30b-a3b-fp8', '@cf/google/gemma-3-12b-it' ];
async function gen( env, body ) {
	if ( ! env.GEN_KEY || String( body && body.key || '' ) !== env.GEN_KEY ) throw new Error( 'forbidden' );
	const m = String( body.model || '' );
	if ( ! GEN_MODELS.includes( m ) ) throw new Error( 'model not allowed' );
	const prompt = String( body.prompt || '' ).slice( 0, 6000 );
	const r = await env.AI.run( m, { messages: [ { role: 'user', content: prompt } ], max_tokens: 900, temperature: Math.min( 1.2, Math.max( 0.2, Number( body.temperature ) || 0.7 ) ) } );
	let text = String( r && ( r.response ?? r.choices?.[ 0 ]?.message?.content ) || '' );
	text = text.replace( /<think>[\s\S]*?<\/think>/g, '' ).trim();
	return { text, usage: r && r.usage };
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
/* ------------------------------------------------------------ student repository (D1, binding REPO)
 * Saved per document: day, language, word count, the fingerprints (52-bit numbers) and the SHA-256 of
 * its removal code. Never text, file name, IP or anything about the person.
 *   add   {fps: [hex16...], lang, words}  -> {id, code}
 *   match {fps: [hex16...], mine: [id...]} -> {docs: [{id, day, words, hits: [hex16...]}]}
 *   del   {code}                          -> {deleted: n}
 */
const REPO_SAVES_PER_DAY = 20; // per IP subnet; the subnet is kept hashed, only for today's count
const REPO_FP_PER_DAY = 90000; // all saves together (free D1: 100k rows written a day)
const REPO_MIN_WORDS = 150;
const REPO_MAX_DF = 50; // a fingerprint in this many saved documents is a stock phrase, not a copy

const h52 = ( hex ) => parseInt( String( hex ).slice( 0, 13 ), 16 );
const hex = ( n ) => n.toString( 16 ).padStart( 13, '0' );
async function sha256( s ) {
	const b = await crypto.subtle.digest( 'SHA-256', new TextEncoder().encode( s ) );
	return [ ...new Uint8Array( b ) ].map( ( x ) => x.toString( 16 ).padStart( 2, '0' ) ).join( '' );
}
function cleanFps( list, max ) {
	return [ ...new Set( ( Array.isArray( list ) ? list : [] ).filter( ( x ) => /^[0-9a-f]{13,16}$/.test( x ) ).map( h52 ) ) ].slice( 0, max );
}
let SCHEMA = false;
async function schema( db ) {
	if ( SCHEMA ) return;
	await db.batch( [
		db.prepare( 'CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT, lang TEXT, words INTEGER, nfp INTEGER, del TEXT)' ),
		db.prepare( 'CREATE TABLE IF NOT EXISTS fp (h INTEGER, doc INTEGER)' ),
		db.prepare( 'CREATE INDEX IF NOT EXISTS fp_h ON fp (h)' ),
		db.prepare( 'CREATE INDEX IF NOT EXISTS fp_doc ON fp (doc)' ),
		db.prepare( 'CREATE INDEX IF NOT EXISTS docs_del ON docs (del)' ),
		db.prepare( 'CREATE TABLE IF NOT EXISTS quota (k TEXT PRIMARY KEY, n INTEGER)' ),
	] );
	SCHEMA = true;
}

async function repo( env, op, body, req ) {
	const db = env.REPO;
	if ( ! db ) throw new Error( 'repository off' );
	await schema( db );
	const day = new Date().toISOString().slice( 0, 10 );

	if ( 'add' === op ) {
		const fps = cleanFps( body.fps, 3000 );
		const words = Math.max( 0, Math.min( 1e6, parseInt( body.words, 10 ) || 0 ) );
		const lang = /^[a-z]{2}$/.test( body.lang ) ? body.lang : 'xx';
		if ( words < REPO_MIN_WORDS || fps.length < 20 ) throw new Error( 'too short' );
		const ip = req.headers.get( 'CF-Connecting-IP' ) || '';
		const net = ip.includes( ':' ) ? ip.split( ':' ).slice( 0, 3 ).join( ':' ) : ip.split( '.' ).slice( 0, 3 ).join( '.' );
		const who = 'ip:' + day + ':' + ( await sha256( 'denwix-repo|' + net ) ).slice( 0, 16 );
		const all = 'all:' + day;
		const q = await db.prepare( 'SELECT k, n FROM quota WHERE k IN (?, ?)' ).bind( who, all ).all();
		const used = Object.fromEntries( q.results.map( ( r ) => [ r.k, r.n ] ) );
		if ( ( used[ who ] || 0 ) >= REPO_SAVES_PER_DAY ) return { error: 'limit', limit: 'you' };
		if ( ( used[ all ] || 0 ) + fps.length > REPO_FP_PER_DAY ) return { error: 'limit', limit: 'day' };
		const code = [ ...crypto.getRandomValues( new Uint8Array( 10 ) ) ].map( ( x ) => 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'[ x % 32 ] ).join( '' ).replace( /(.{5})(?=.)/g, '$1-' );
		const doc = await db.prepare( 'INSERT INTO docs (day, lang, words, nfp, del) VALUES (?, ?, ?, ?, ?) RETURNING id' )
			.bind( day, lang, words, fps.length, await sha256( code ) ).first();
		const st = [];
		for ( let i = 0; i < fps.length; i += 45 ) {
			const part = fps.slice( i, i + 45 );
			st.push( db.prepare( 'INSERT INTO fp (h, doc) VALUES ' + part.map( () => '(?, ?)' ).join( ', ' ) ).bind( ...part.flatMap( ( h ) => [ h, doc.id ] ) ) );
		}
		st.push( db.prepare( 'INSERT INTO quota (k, n) VALUES (?, 1) ON CONFLICT(k) DO UPDATE SET n = n + 1' ).bind( who ) );
		st.push( db.prepare( 'INSERT INTO quota (k, n) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET n = n + ?' ).bind( all, fps.length, fps.length ) );
		st.push( db.prepare( 'DELETE FROM quota WHERE k NOT LIKE ?' ).bind( '%:' + day + '%' ) ); // only today's counts are kept
		await db.batch( st );
		return { id: doc.id, code };
	}

	if ( 'match' === op ) {
		const fps = cleanFps( body.fps, 600 );
		const mine = new Set( ( Array.isArray( body.mine ) ? body.mine : [] ).map( Number ) );
		const by = new Map();
		for ( let i = 0; i < fps.length; i += 90 ) {
			const part = fps.slice( i, i + 90 );
			const r = await db.prepare( 'SELECT h, doc FROM fp WHERE h IN (' + part.map( () => '?' ).join( ',' ) + ')' ).bind( ...part ).all();
			const df = new Map();
			r.results.forEach( ( x ) => df.set( x.h, ( df.get( x.h ) || 0 ) + 1 ) );
			r.results.forEach( ( x ) => {
				if ( mine.has( x.doc ) || df.get( x.h ) >= REPO_MAX_DF ) return;
				if ( ! by.has( x.doc ) ) by.set( x.doc, new Set() );
				by.get( x.doc ).add( x.h );
			} );
		}
		const top = [ ...by ].filter( ( [ , s ] ) => s.size >= 3 ).sort( ( a, b ) => b[ 1 ].size - a[ 1 ].size ).slice( 0, 5 );
		if ( ! top.length ) return { docs: [] };
		const meta = await db.prepare( 'SELECT id, day, words FROM docs WHERE id IN (' + top.map( () => '?' ).join( ',' ) + ')' ).bind( ...top.map( ( t ) => t[ 0 ] ) ).all();
		const m = new Map( meta.results.map( ( x ) => [ x.id, x ] ) );
		return { docs: top.filter( ( t ) => m.has( t[ 0 ] ) ).map( ( [ id, s ] ) => ( { id, day: m.get( id ).day, words: m.get( id ).words, hits: [ ...s ].map( hex ) } ) ) };
	}

	if ( 'del' === op ) {
		const code = String( body.code || '' ).toUpperCase().replace( /[^A-Z0-9]/g, '' ).replace( /(.{5})(?=.)/g, '$1-' );
		const d = await db.prepare( 'SELECT id FROM docs WHERE del = ?' ).bind( await sha256( code ) ).first();
		if ( ! d ) return { deleted: 0 };
		await db.batch( [ db.prepare( 'DELETE FROM fp WHERE doc = ?' ).bind( d.id ), db.prepare( 'DELETE FROM docs WHERE id = ?' ).bind( d.id ) ] );
		return { deleted: 1, id: d.id };
	}
	throw new Error( 'unknown' );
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
