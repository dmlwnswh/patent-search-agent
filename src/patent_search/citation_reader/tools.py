"""Single-reader retrieval with tool-generated literal citation spans for each read."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from patent_search.settings import BM25_CONFIG, corpus_path
from patent_search.single_reader.tools import checked_config, dispatch as dispatch_single_reader
from patent_search.citation_reader.evidence import evidence_spans


def dispatch(action, params, corpus, config):
    details = dispatch_single_reader(action, params, corpus, config)
    if action == 'read':
        details['evidence_spans'] = evidence_spans(details, details['corpus_sha256'])
    return details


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
