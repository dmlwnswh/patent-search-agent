import json
import shutil
import tempfile
import unittest
from pathlib import Path

from patent_search.verify_results import ROOT, verify


class PublicResultsTests(unittest.TestCase):
    def test_experiments_reproduce_separate_scores_including_failures(self):
        expected = {'development': (20, 182, .62, .69),
                    'v1': (100, 830, .53, .59),
                    'v2': (100, 844, .64, .636)}
        for version, (queries, pairs, baseline, agent) in expected.items():
            with self.subTest(version=version):
                result = verify(version)
                self.assertEqual(result['queries'], queries)
                self.assertEqual(result['judged_pairs'], pairs)
                self.assertAlmostEqual(result['metrics']['baseline']['precision@5'], baseline)
                self.assertAlmostEqual(result['metrics']['batch_reranker']['precision@5'], agent)

    def test_changed_judgments_are_rejected_without_rebasing_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = Path('results/v2/manifest.json')
            manifest = json.loads((ROOT / manifest_path).read_text(encoding='utf-8'))
            for relative in [*manifest['artifacts_sha256'], manifest_path.as_posix()]:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, target)
            qrels = root / 'data/qrels/test_v2.csv'
            qrels.write_bytes(qrels.read_bytes().replace(b',2,AI:Codex', b',0,AI:Codex', 1))
            with self.assertRaisesRegex(ValueError, 'Published snapshot changed'):
                verify('v2', root)


if __name__ == '__main__':
    unittest.main()
