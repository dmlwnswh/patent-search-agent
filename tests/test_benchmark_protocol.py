"""Final-test boundaries and frozen configuration are enforced before model calls."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from patent_search.benchmark.protocol import check_frozen, test_queries
from patent_search.retrieval import sha256


class FinalProtocolTests(unittest.TestCase):
    def test_only_all_fifty_test_intents_with_both_variants_are_accepted(self):
        rows = [dict(query_id=f'T{i}_{kind}', intent_id=f'T{i}', split='test',
                     input_type=kind, text='synthetic')
                for i in range(50) for kind in ('keywords', 'sentence')]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'queries.jsonl'
            def save(values):
                path.write_text(''.join(json.dumps(r) + '\n' for r in values), encoding='utf-8')
            save(rows)
            self.assertEqual(len(test_queries(path)), 100)
            with self.assertRaises(ValueError): test_queries(path, 1)
            for changed in (rows[:-1], rows + [rows[0]],
                            [{**r, 'split': 'development'} for r in rows],
                            [{**r, 'input_type': 'keywords'} for r in rows]):
                save(changed)
                with self.assertRaises(ValueError): test_queries(path)

    def test_changed_model_path_or_protected_source_cannot_enter_final_test(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); source = root / 'source'; source.write_text('frozen')
            frozen = root / 'frozen.json'
            frozen.write_text(json.dumps(dict(status='frozen_before_test_execution',
                protected_sha256={'source': sha256(source)}, execution={'model': 'selected'},
                paths={'queries': 'queries.jsonl'})), encoding='utf-8')
            args = SimpleNamespace(frozen=str(frozen), model='selected', queries='queries.jsonl', limit=0)
            check_frozen(args, root)
            args.model = 'other'
            with self.assertRaises(ValueError): check_frozen(args, root)
            args.model = 'selected'; args.queries = 'other.jsonl'
            with self.assertRaises(ValueError): check_frozen(args, root)
            args.queries = 'queries.jsonl'; source.write_text('changed')
            with self.assertRaises(ValueError): check_frozen(args, root)


if __name__ == '__main__':
    unittest.main()
