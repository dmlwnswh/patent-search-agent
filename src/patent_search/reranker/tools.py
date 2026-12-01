"""Fixed-candidate lookup and bounded batch reads; never load relevance labels."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from patent_search.retrieval import load_corpus, sha256
from patent_search.single_reader.tools import checked_config
from patent_search.citation_reader.evidence import evidence_spans

READ_CHARACTERS = 600
MAX_BATCH = 5
MAX_BYTES = 60000
FIELDS = ('abstract', 'claims')


def read_parameters(params, allowed):
    if not isinstance(params, dict) or set(params) - {'candidate_ids', 'fields', 'start'}:
        raise ValueError('Invalid batch arguments')
    ids, fields, start = params.get('candidate_ids'), params.get('fields', list(FIELDS)), params.get('start', 0)
    if (not isinstance(ids, list) or not 1 <= len(ids) <= MAX_BATCH
            or any(not isinstance(doc, str) or doc not in allowed for doc in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Require 1..5 unique fixed candidate handles (C01 etc.)')
    if (not isinstance(fields, list) or not 1 <= len(fields) <= 2
            or any(not isinstance(field, str) or field not in FIELDS for field in fields)
            or len(set(fields)) != len(fields) or type(start) is not int or start < 0):
        raise ValueError('Invalid fields or offset')
    return ids, fields, start


def batch_read(records, candidate_ids, params, corpus_hash):
    ids, fields, start = read_parameters(params, set(candidate_ids))
    documents = []
    for handle in ids:
        doc = candidate_ids[handle]
        raw = records[doc]
        reads = []
        for field in fields:
            source = raw.get(field, '')
            if start > len(source):
                raise ValueError('start exceeds source length')
            text = source[start:start + READ_CHARACTERS]
            read = {'document_id': doc, 'field': field, 'start': start, 'text': text,
                    'source_length': len(source),
                    'next_start': start + len(text) if start + len(text) < len(source) else None}
            read['evidence_spans'] = evidence_spans(read, corpus_hash)
            reads.append(read)
        documents.append({'candidate_id': handle, 'document_id': doc, 'title': raw.get('invention_title', ''), 'reads': reads})
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['candidates', 'read_batch'])
    parser.add_argument('params')
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--tokenizer', choices=['mixed', 'word'], default='mixed')
    args = parser.parse_args()
    try:
        config = checked_config(args.k1, args.b, args.tokenizer)
        cache = json.loads(args.candidates.read_text(encoding='utf-8'))
        if cache['bm25'] != config:
            raise ValueError('Candidate settings differ')
        params = json.loads(args.params)
        cache_hash = sha256(args.candidates)
        if args.action == 'candidates':
            if not isinstance(params, dict) or params:
                raise ValueError('get_candidates accepts no arguments')
            result = {**cache, 'candidate_sha256': cache_hash}
        else:
            allowed = {hit['candidate_id']: hit['document_id'] for hit in cache['hits']}
            read_parameters(params, allowed)
            records = {r['document_id']: r['raw'] for r in load_corpus(args.corpus)}
            corpus_hash = sha256(args.corpus)
            if corpus_hash != cache['corpus_sha256'] or len(records) != cache['corpus_documents']:
                raise ValueError('Candidate corpus changed')
            result = {'corpus_sha256': corpus_hash, 'corpus_documents': len(records),
                      'candidate_sha256': cache_hash,
                      'documents': batch_read(records, allowed, params, corpus_hash)}
        text = json.dumps(result, ensure_ascii=False)
        if len(text.encode('utf-8')) > MAX_BYTES:
            raise ValueError('Batch output too large; request fewer documents')
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    raise SystemExit(main())
