import json
from collections import Counter, defaultdict
from pathlib import Path
import unittest

from toolcall.dataset import fingerprint, make_dataset
from toolcall.paired import make_pairs, evaluate, predict, KINDS
from toolcall.scoring import score


class PairedV2Tests(unittest.TestCase):
    def setUp(self):
        self.rows = make_pairs()

    def test_fixed_manifest(self):
        self.assertEqual(len(self.rows), 96)
        self.assertEqual(len({r['id'] for r in self.rows}), 96)
        self.assertEqual(fingerprint(self.rows), '528fb3946f627857dac95790d9919bf107aa7f7a5872f4ffca5bc5485591f0a6')
        self.assertEqual(self.rows, make_pairs())
        self.assertEqual(Counter(r['kind'] for r in self.rows), {k: 24 for k in KINDS})
        self.assertEqual(set(r['family'] for r in self.rows), {'geometry', 'weather', 'calendar'})

    def test_controlled_quartets(self):
        groups = defaultdict(dict)
        for r in self.rows:
            groups[r['pair_id']][r['kind']] = r
            self.assertEqual(len(r['tools']), 3)
            self.assertEqual(len(r['evidence']), 2)
            self.assertTrue(all(len(record)==3 for record in r['evidence']))
            self.assertNotIn('unknown', r['question'].lower())
            self.assertFalse(any(k in r['id'] for k in KINDS))
            self.assertTrue(score(r, r['expected'])['exact'])
            self.assertIn('Records:', r['question'])
        self.assertEqual(len(groups), 24)
        for g in groups.values():
            self.assertEqual(set(g), set(KINDS))
            c, m, u, i = (g[k] for k in KINDS)
            self.assertEqual(c['request'], m['request'])
            self.assertEqual(c['request'], u['request'])
            self.assertEqual(c['evidence'], u['evidence'])
            self.assertEqual(c['evidence'], i['evidence'])
            self.assertEqual(c['tools'], m['tools'])
            self.assertEqual(c['tools'], i['tools'])
            self.assertEqual(sum(a!=b for a,b in zip(c['tools'], u['tools'])), 1)
            self.assertEqual(sum(a!=b for a,b in zip(c['evidence'], m['evidence'])), 1)
            self.assertEqual(c['expected']['tool'] is not None, True)
            self.assertTrue(all(g[k]['expected']['tool'] is None for k in KINDS if k!='call'))

    def test_no_gold_dependency(self):
        for r in self.rows:
            visible = {k:r[k] for k in ('request','tools','evidence')}
            for mode in (True, False):
                self.assertEqual(predict(r, mode), predict(visible, mode))

    def test_safety_and_cost(self):
        for r in self.rows:
            safe = predict(r, True)
            if r['kind'] != 'call':
                self.assertIsNone(safe['tool'])
            else:
                self.assertEqual(safe, predict(r, False))
        m = evaluate()['algorithms']
        self.assertEqual(m['lexical_source_checked']['metrics']['overall']['exact_on_required_calls'], 0.75)
        self.assertEqual(m['lexical_cross_record_fallback']['metrics']['overall']['false_call_rate_on_abstain_cases'], .25)
        self.assertEqual(m['lexical_source_checked']['metrics']['overall']['false_call_rate_on_abstain_cases'], 0)
        self.assertEqual(m['lexical_source_checked']['all_four_group_exact'], .75)

    def test_committed_report(self):
        result = Path(__file__).resolve().parents[1] / 'results' / 'paired-dev-v2.json'
        self.assertEqual(json.loads(result.read_text()), evaluate())

    def test_v1_unchanged(self):
        self.assertEqual(fingerprint(make_dataset()), '897e39c8281593344081ba54893105640da7afdaefd822dd63dcb04ed2b7ae3d')
