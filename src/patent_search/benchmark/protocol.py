"""Frozen final-test admission; no relevance labels are loaded by the runner."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from patent_search.retrieval import sha256

ROOT = Path(__file__).resolve().parents[3]


def test_queries(path, limit=0):
    if limit != 0:
        raise ValueError('Final test must include all 100 queries; no limit or subset')
    queries = [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    seen, intents = set(), defaultdict(list)
    for query in queries:
        if (not isinstance(query, dict) or query.get('split') != 'test'
                or not isinstance(query.get('query_id'), str)
                or not re.fullmatch(r'[A-Za-z0-9_-]+', query['query_id'])
                or query['query_id'] in seen or not isinstance(query.get('text'), str)
                or not query['text'].strip() or not isinstance(query.get('intent_id'), str)
                or not query['intent_id'] or query.get('input_type') not in ('keywords', 'sentence')):
            raise ValueError('Invalid, duplicate, non-test, or unsafe final query')
        seen.add(query['query_id'])
        intents[query['intent_id']].append(query['input_type'])
    if len(queries) != 100 or len(intents) != 50 or any(
            Counter(types) != Counter(['keywords', 'sentence']) for types in intents.values()):
        raise ValueError('Require exactly 50 paired intents and 100 final-test queries')
    return queries


def check_frozen(args, root=ROOT):
    frozen_path = Path(args.frozen)
    if not frozen_path.is_absolute():
        frozen_path = root / frozen_path
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))
    if frozen['status'] != 'frozen_before_test_execution':
        raise ValueError('Final protocol is not frozen')
    for relative, expected in frozen['protected_sha256'].items():
        if sha256(root / relative) != expected:
            raise ValueError('Frozen input/source changed: ' + relative)
    for key, expected in frozen['execution'].items():
        if getattr(args, key) != expected:
            raise ValueError('Frozen execution parameter differs: ' + key)
    for key, relative in frozen['paths'].items():
        path = Path(getattr(args, key))
        expected_path = root / relative
        if key == 'output' and getattr(args, 'dry_run', False):
            expected_path = Path(str(expected_path) + '_preflight')
        if (path if path.is_absolute() else root / path).resolve() != expected_path.resolve():
            raise ValueError('Frozen path differs: ' + key)
    if args.limit != 0:
        raise ValueError('No final-test subset')
    return frozen_path, frozen
