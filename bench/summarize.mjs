// Turn results-old.json / results-new.json into a markdown table: report.md.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname( fileURLToPath( import.meta.url ) );
const KINDS = [ 'exact', 'hidden', 'look', 'swap', 'insert', 'delete' ];
const LANGS = [ 'en', 'es', 'de', 'fr', 'it', 'ar' ];
const runs = ( process.argv.length > 2 ? process.argv.slice( 2 ) : [ 'old', 'a', 'new' ] ).filter( ( n ) => existsSync( join( HERE, 'results-' + n + '.json' ) ) ).map( ( n ) => JSON.parse( readFileSync( join( HERE, 'results-' + n + '.json' ), 'utf8' ) ) );

const pc = ( x ) => ( null === x || Number.isNaN( x ) ? '-' : ( 100 * x ).toFixed( 1 ) );
const med = ( a ) => {
	if ( ! a.length ) return null;
	const s = [ ...a ].sort( ( x, y ) => x - y );
	return s[ Math.floor( s.length / 2 ) ];
};

function stats( rows ) {
	const ok = rows.filter( ( r ) => ! r.error );
	const pos = ok.filter( ( r ) => r.kind !== 'negative' );
	const neg = ok.filter( ( r ) => r.kind === 'negative' );
	const tp = ok.reduce( ( a, r ) => a + r.tp, 0 );
	const fp = ok.reduce( ( a, r ) => a + r.fp, 0 );
	const fn = ok.reduce( ( a, r ) => a + r.fn, 0 );
	const P = tp + fp ? tp / ( tp + fp ) : null;
	const R = tp + fn ? tp / ( tp + fn ) : null;
	const detected = pos.filter( ( r ) => r.recall >= 0.5 ).length;
	return {
		n: ok.length, errors: rows.length - ok.length, P, R, F1: P && R ? 2 * P * R / ( P + R ) : null,
		detect: pos.length ? detected / pos.length : null,
		fnr: pos.length ? 1 - detected / pos.length : null,
		attrib: pos.length ? pos.filter( ( r ) => r.attributed ).length / pos.length : null,
		fprAny: neg.length ? neg.filter( ( r ) => r.matchedPct > 0 ).length / neg.length : null,
		fpr5: neg.length ? neg.filter( ( r ) => r.matchedPct >= 5 ).length / neg.length : null,
		ms: med( ok.filter( ( r ) => ! r.cold ).map( ( r ) => r.ms ) ),
	};
}

let md = '# Plagiarism checker benchmark\n\n';
md += 'Corpus: ' + ( runs[ 0 ] ? runs[ 0 ].rows.length : 0 ) + ' documents (6 languages). Word-level precision/recall/F1 over all documents; a document counts as detected when at least half of the pasted passage is marked; FNR = 1 - detected; FPR = Denwix-only documents with any match (and with 5% or more).\n\n';
md += '## Overall\n\n| Engine | Docs | Errors | Precision | Recall | F1 | Detected | FNR | Right source (top 3) | FPR any | FPR ≥5% | Median ms (cached) | Peak RSS MB |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n';
for ( const r of runs ) {
	const s = stats( r.rows );
	md += `| ${ r.engine } | ${ s.n } | ${ s.errors } | ${ pc( s.P ) } | ${ pc( s.R ) } | ${ pc( s.F1 ) } | ${ pc( s.detect ) } | ${ pc( s.fnr ) } | ${ pc( s.attrib ) } | ${ pc( s.fprAny ) } | ${ pc( s.fpr5 ) } | ${ s.ms ?? '-' } | ${ r.peakRssMB } |\n`;
}

md += '\n## Recall by disguise (word level, %)\n\n| Engine | ' + KINDS.join( ' | ' ) + ' |\n|---|' + KINDS.map( () => '---' ).join( '|' ) + '|\n';
for ( const r of runs ) {
	md += '| ' + r.engine + ' | ' + KINDS.map( ( k ) => pc( stats( r.rows.filter( ( x ) => x.kind === k ) ).R ) ).join( ' | ' ) + ' |\n';
}

md += '\n## By language (F1 / detected / FPR any, %)\n\n| Engine | ' + LANGS.join( ' | ' ) + ' |\n|---|' + LANGS.map( () => '---' ).join( '|' ) + '|\n';
for ( const r of runs ) {
	md += '| ' + r.engine + ' | ' + LANGS.map( ( l ) => {
		const s = stats( r.rows.filter( ( x ) => x.lang === l ) );
		return pc( s.F1 ) + ' / ' + pc( s.detect ) + ' / ' + pc( s.fprAny );
	} ).join( ' | ' ) + ' |\n';
}

const neg = runs.flatMap( ( r ) => r.rows.filter( ( x ) => x.kind === 'negative' && x.matchedPct > 0 ).map( ( x ) => `${ r.engine } ${ x.id }: ${ x.matchedPct }% (${ x.topSource })` ) );
if ( neg.length ) md += '\n## False positives\n\n' + neg.map( ( l ) => '- ' + l ).join( '\n' ) + '\n';

writeFileSync( join( HERE, 'report.md' ), md );
console.log( md );
