"""Configured single-reader tools; no relevance judgments or authoring references are loaded."""
import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from patent_search.source_tools import corpus_records, dispatch as original_dispatch
from patent_search.retrieval import BM25, sha256
from patent_search.settings import BM25_CONFIG, corpus_path


def checked_config(k1=1.2, b=0.75, tokenizer='mixed'):
    if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
        raise ValueError('Require finite k1 > 0 and 0 <= b <= 1')
    if tokenizer not in ('mixed', 'word'):
        raise ValueError('Invalid tokenizer')
    return {'k1': k1, 'b': b, 'tokenizer': tokenizer}


@lru_cache(maxsize=1)
def index(corpus, k1, b, tokenizer):
    return BM25(corpus_records(corpus), k1=k1, b=b, tokenizer=tokenizer)


def dispatch(action, params, corpus, config):
    config = checked_config(**config)
    if not isinstance(params, dict):
        raise ValueError('Tool arguments must be an object')
    records = corpus_records(corpus)
    metadata = {'corpus_sha256': sha256(corpus), 'corpus_documents': len(records)}
    if action == 'read':
        return {**original_dispatch(action, params, corpus), **metadata}
    if action != 'patent_search.retrieval':
        raise ValueError('Unknown action')
    query, top_k = params.get('query', ''), params.get('top_k', 5)
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 2000:
        raise ValueError('query must contain 1..2000 characters')
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError('top_k must be an integer in 1..10')
    return {**metadata, 'method': 'bm25', 'config': config, 'query': query,
            'hits': index(corpus, **config).search(query, top_k)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['patent_search.retrieval', 'read'])
    parser.add_argument('params')
    parser.add_argument('--corpus', type=Path, default=corpus_path())
    parser.add_argument('--k1', type=float, default=BM25_CONFIG['k1'])
    parser.add_argument('--b', type=float, default=BM25_CONFIG['b'])
    parser.add_argument('--tokenizer', choices=['mixed', 'word'], default=BM25_CONFIG['tokenizer'])
    args = parser.parse_args()
    try:
        result = dispatch(args.action, json.loads(args.params), args.corpus.resolve(),
                          checked_config(args.k1, args.b, args.tokenizer))
    except (ValueError, TypeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    raise SystemExit(main())
