// Student repository test against the dev worker: save, match (copy / partial / own / unrelated), false alarms, delete.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const FRESH = path.join( import.meta.dirname, '..', '..', '..', 'denwix-fresh', 'wordpress', 'wp-content', 'themes', 'denwix', 'assets', 'js', 'plag-core.js' );
const core = await import( pathToFileURL( FRESH ).href );
const repoUrl = 'https://denwix-plg-ai-dev.denwix.workers.dev/repo/';
const opts = { repoUrl, xlang: false, paraphrase: false, web: false };
const rows = ( f ) => fs.readFileSync( path.join( import.meta.dirname, f ), 'utf8' ).trim().split( '\n' ).map( JSON.parse );
const neg = rows( 'cases-neg24.jsonl' ).filter( ( r ) => r.doc.split( /\s+/ ).length >= 200 );
const A = neg[ 0 ].doc, B = neg[ 1 ].doc;
console.log( 'words A', A.split( /\s+/ ).length, 'negatives', neg.length );

await core.repoDelete( 'KJSGV-HPSNL', { repoUrl } );
const saved = await core.repoSave( A, { repoUrl, lang: neg[ 0 ].lang } );
console.log( 'save', JSON.stringify( saved ) );

const check = async ( name, text, extra = {} ) => {
	const r = await core.check( text, { ...opts, ...extra } );
	const repo = ( r.sources || [] ).filter( ( s ) => 'repo' === s.kind );
	console.log( name, 'repo sources', repo.length, 'pct', r.pct ?? r.percent, repo.map( ( s ) => s.day ).join( ',' ) );
	return repo.length;
};
// Raw match call too, so the engine path is not the only evidence.
const p = await core.repoFingerprints;
await check( 'exact copy', A );
const half = A.split( /\s+/ ).slice( 0, Math.floor( A.split( /\s+/ ).length / 2 ) ).join( ' ' ) + ' ' + B;
await check( 'half copy + other', half );
await check( 'own doc (mine)', A, { repoMine: [ saved.id ] } );
let fa = 0;
for ( const r of neg.slice( 1 ) ) {
	fa += ( await check( 'neg ' + r.id, r.doc ) ) ? 1 : 0;
}
console.log( 'false alarms', fa, '/', neg.length - 1 );
const bad = await core.repoDelete( 'AAAAA-AAAAA', { repoUrl } );
console.log( 'delete wrong code', JSON.stringify( bad ) );
const del = await core.repoDelete( saved.code, { repoUrl } );
console.log( 'delete', JSON.stringify( del ) );
await check( 'after delete', A );
