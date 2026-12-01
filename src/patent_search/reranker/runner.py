"""Run development-only batch-reranking sessions; retain failures as empty rankings in results.json."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from patent_search.retrieval import load_corpus, sha256
from patent_search.settings import BM25_CONFIG
from patent_search.reranker.tools import checked_config
from patent_search.reranker.validation import invalid, strict_json, validate
from patent_search.reranker.candidates import snapshots


def project_path(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def development_queries(path, limit=0):
    queries = [strict_json(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not queries or any(not isinstance(q, dict) or q.get('split') != 'development' for q in queries):
        raise ValueError('Use a nonempty development-only query file; test or mixed files are refused')
    seen = set()
    for query in queries:
        qid = query.get('query_id')
        if (not isinstance(qid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', qid)
                or qid in seen or not isinstance(query.get('text'), str) or not query['text'].strip()
                or not isinstance(query.get('intent_id'), str) or not query['intent_id']
                or query.get('input_type') not in ('keywords', 'sentence')):
            raise ValueError('Invalid, duplicate, or unsafe development query')
        seen.add(qid)
    if limit < 0:
        raise ValueError('limit must be nonnegative')
    return queries[:limit] if limit else queries


def command(args, query, session):
    return [args.pi, '--provider', args.provider, '--model', args.model,
            '--thinking', args.thinking, '--print', '--session-dir', str(session),
            '--no-context-files', '--no-extensions', '--no-skills', '--no-prompt-templates',
            '-e', str(ROOT / 'src/patent_search/reranker/extension.mjs'), query['text']]


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', default='data/queries/development.jsonl')
    parser.add_argument('--corpus', default='data/corpus/patents.jsonl')
    parser.add_argument('--candidates', default='runs/development/baseline_candidates.json')
    parser.add_argument('--candidate-queries', default='data/queries/development.jsonl')
    parser.add_argument('--output', required=True)
    parser.add_argument('--provider', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--thinking', default='low', choices=['off', 'low', 'medium', 'high', 'xhigh', 'max'])
    parser.add_argument('--tool-budget', type=int, choices=[4, 8], required=True)
    parser.add_argument('--k1', type=float, default=BM25_CONFIG['k1'])
    parser.add_argument('--b', type=float, default=BM25_CONFIG['b'])
    parser.add_argument('--tokenizer', choices=['mixed', 'word'], default=BM25_CONFIG['tokenizer'])
    parser.add_argument('--pi', default=os.environ.get('PATENT_PI') or shutil.which('pi') or '/home/uos/.pi/agent/bin/pi')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--tool-timeout', type=int, default=300)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs and save a plan; never call Pi')
    args = parser.parse_args(argv)
    try:
        config = checked_config(args.k1, args.b, args.tokenizer)
        qfile, corpus, out = (project_path(value) for value in (args.queries, args.corpus, args.output))
        queries = development_queries(qfile, args.limit)
        if args.timeout <= 0 or args.tool_timeout <= 0:
            raise ValueError('Timeouts must be positive')
        if out.exists():
            raise ValueError('Use a new output directory; prior runs are never overwritten')
        records = {r['document_id']: r['raw'] for r in load_corpus(corpus)}
        corpus_hash, queries_hash = sha256(corpus), sha256(qfile)
        candidate_source = project_path(args.candidates)
        candidate_queries = project_path(args.candidate_queries)
        candidate_run = strict_json(candidate_source.read_text(encoding='utf-8'))
        if candidate_run['queries_sha256'] != sha256(candidate_queries):
            raise ValueError('Candidate query hash mismatch')
        fixed_candidates = snapshots(candidate_run, development_queries(candidate_queries), queries, records, corpus_hash, config)
        if not args.dry_run and not (shutil.which(args.pi) or Path(args.pi).is_file()):
            raise ValueError('Pi executable unavailable; supply --pi or run inside the course container')
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    sources = [*sorted((ROOT / 'src/patent_search/single_reader').glob('*.py')),
               *sorted((ROOT / 'src/patent_search/single_reader').glob('*.mjs')),
               *sorted((ROOT / 'src/patent_search/citation_reader').glob('*.py')),
               *sorted((ROOT / 'src/patent_search/citation_reader').glob('*.mjs')),
               *sorted((ROOT / 'src/patent_search/reranker').glob('*.py')),
               *sorted((ROOT / 'src/patent_search/reranker').glob('*.mjs')),
               ROOT / 'src/patent_search/retrieval.py', ROOT / 'src/patent_search/source_tools.py',
               ROOT / 'src/patent_search/settings.py']
    manifest = {'harness_version': 'v05a', 'status': 'prepared' if args.dry_run else 'running',
                'provider': args.provider, 'model': args.model, 'thinking': args.thinking,
                'tool_budget': args.tool_budget, 'bm25': config, 'source_queries': str(qfile),
                'query_source_sha256': queries_hash, 'corpus_path': str(corpus),
                'corpus_sha256': corpus_hash, 'corpus_documents': len(records),
                'code_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in sources},
                'test_set_used': False, 'accuracy_metrics_computed': False,
                'citation_contract': 'span_id_selection; harness resolves literal source offsets',
                'candidate_mode': 'fixed_BM25_top10_no_query_expansion',
                'candidate_source': str(candidate_source), 'candidate_source_sha256': sha256(candidate_source),
                'candidate_source_queries_sha256': sha256(candidate_queries), 'candidate_snapshots': {},
                'planned_queries': [{'query_id': q['query_id'], 'text': q['text']} for q in queries], 'runs': []}
    out.mkdir(parents=True)
    selected = out / 'selected_queries.jsonl'
    selected.write_text(''.join(json.dumps(q, ensure_ascii=False) + '\n' for q in queries), encoding='utf-8')
    manifest['selected_queries'] = str(selected)
    manifest['selected_queries_sha256'] = sha256(selected)
    for query in queries:
        path = out / (query['query_id'] + '.candidates.json')
        write_json(path, fixed_candidates[query['query_id']])
        manifest['candidate_snapshots'][query['query_id']] = {'path': str(path), 'sha256': sha256(path)}
    write_json(out / 'manifest.json', manifest)
    if args.dry_run:
        print(f'Prepared {len(queries)} development queries; no Pi execution: {out}')
        return 0
    run = {'method': 'pi_agent_v05a', 'config': {**config, 'top_k': 5, 'candidate_top_k': 10, 'tool_budget': args.tool_budget},
           'corpus_sha256': corpus_hash, 'corpus_documents': len(records),
           'queries_sha256': manifest['selected_queries_sha256'],
           'evaluation_status': 'unscored; all returned top5 judgments required; pooled Recall/nDCG must name their judgment scope', 'results': []}
    for query in queries:
        qid = query['query_id']
        session, logdir = out / 'sessions' / qid, out / 'logs' / qid
        session.mkdir(parents=True)
        logdir.mkdir(parents=True)
        answer, stderr = out / f'{qid}.answer.txt', out / f'{qid}.stderr.txt'
        env = os.environ.copy()
        env.update(PATENT_PYTHON=args.python, PATENT_CORPUS=str(corpus),
                   PATENT_TOOL_BUDGET=str(args.tool_budget), PATENT_BM25_K1=str(args.k1),
                   PATENT_BM25_B=str(args.b), PATENT_TOKENIZER=args.tokenizer,
                   PATENT_TOOL_TIMEOUT_MS=str(args.tool_timeout * 1000),
                   PI_PATENT_LOG_DIR=str(logdir), PI_PATENT_QUERY_ID=qid,
                   PATENT_CANDIDATES=manifest['candidate_snapshots'][qid]['path'])
        started = time.monotonic()
        failure, exit_code = None, None
        try:
            with answer.open('w', encoding='utf-8') as stdout, stderr.open('w', encoding='utf-8') as errors:
                process = subprocess.run(command(args, query, session), cwd=ROOT, env=env,
                                         stdin=subprocess.DEVNULL, stdout=stdout, stderr=errors,
                                         timeout=args.timeout, check=False)
            exit_code = process.returncode
            if exit_code != 0:
                failure = 'nonzero_exit'
        except subprocess.TimeoutExpired:
            failure, exit_code = 'timeout', 124
        except OSError as exc:
            failure = 'launch_error'
            stderr.write_text(str(exc), encoding='utf-8')
        logs = sorted(logdir.glob('*.jsonl'))
        if failure:
            validation = invalid('execution_failure', failure)
        else:
            try:
                if len(logs) != 1:
                    raise ValueError('Expected one isolated question log')
                events = [strict_json(line) for line in logs[0].read_text(encoding='utf-8').splitlines() if line.strip()]
                validation = validate(answer.read_text(encoding='utf-8'), events, records,
                                      corpus_hash, query, args.tool_budget, config,
                                      fixed_candidates[qid], manifest['candidate_snapshots'][qid]['sha256'])
            except (ValueError, TypeError, OSError) as exc:
                validation = invalid('invalid_trace', str(exc))
        resolved = validation.pop('resolved_answer', None)
        if resolved is not None:
            write_json(out / f'{qid}.resolved.json', resolved)
        write_json(out / f'{qid}.validation.json', validation)
        ranked = validation['ranked_document_ids']
        run['results'].append({'query_id': qid, 'intent_id': query['intent_id'],
                               'input_type': query['input_type'], 'query': query['text'],
                               'hits': [{'rank': i, 'document_id': doc} for i, doc in enumerate(ranked, 1)],
                               'validation_status': validation['status']})
        manifest['runs'].append({'query_id': qid, 'exit_code': exit_code, 'failure': failure,
                                 'elapsed_seconds': round(time.monotonic() - started, 3),
                                 'validation_status': validation['status'],
                                 'citation_status': validation['citations']['status'],
                                 'tool_execution_errors': validation.get('tool_execution_errors'),
                                 'assessed_candidates': validation.get('assessed_candidates'),
                                 'resolved_answer_path': str(out / f'{qid}.resolved.json') if resolved is not None else None,
                                 'answer_path': str(answer), 'log_paths': [str(p) for p in logs]})
        manifest['validation_counts'] = dict(Counter(r['validation_status'] for r in manifest['runs']))
        manifest['citation_validation_counts'] = dict(Counter(r['citation_status'] for r in manifest['runs']))
        manifest['citation_failure_rate'] = sum(r['citation_status'] != 'pass' for r in manifest['runs']) / len(manifest['runs'])
        manifest['failed_queries'] = sum(r['validation_status'] != 'valid' for r in manifest['runs'])
        manifest['failure_rate'] = manifest['failed_queries'] / len(manifest['runs'])
        write_json(out / 'results.json', run)
        write_json(out / 'manifest.json', manifest)
        print(json.dumps({'query_id': qid, 'completed': len(manifest['runs']),
                          'total': len(queries), 'validation': validation['status'],
                          'citations': validation['citations']['status'], 'returned': len(ranked),
                          'elapsed_seconds': manifest['runs'][-1]['elapsed_seconds']}), flush=True)
    manifest['status'] = 'completed'
    manifest['inputs_unchanged'] = (sha256(corpus) == corpus_hash and sha256(qfile) == queries_hash
                                    and sha256(candidate_source) == manifest['candidate_source_sha256']
                                    and sha256(candidate_queries) == manifest['candidate_source_queries_sha256'])
    if not manifest['inputs_unchanged']:
        manifest['status'] = 'invalidated_inputs_changed'
    write_json(out / 'manifest.json', manifest)
    print(out / 'manifest.json')
    return 0 if manifest['inputs_unchanged'] and not manifest['failed_queries'] else 1


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
