"""Regression checks for final-record tabulation and validation."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('final_records', Path(__file__).with_name('reproduce.py'))
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FinalRecordsTests(unittest.TestCase):
    def test_linear_percentile(self):
        self.assertEqual(MODULE.quantile([0, 10, 20, 30, 40], .25), 10)
        self.assertAlmostEqual(MODULE.quantile([0, 10, 20, 30, 40], .025), 1)

    def test_registry_and_census(self):
        registry = MODULE.record_integrity()
        self.assertEqual(registry['api_calls_recorded'], 49)
        self.assertEqual(registry['linked_api_records'], 98)
        census = MODULE.mechanism()
        self.assertEqual((census['source_rows'], census['forward_worlds'], census['paired_N_B_hit']), (160, 66, 52))

    def test_supplement_tables(self):
        rows = MODULE.branching()
        self.assertEqual(len(rows), 15)
        self.assertEqual(sum(r['omitted_edge_learned'] or 0 for r in rows), 24)
        timing = MODULE.request_order()
        self.assertEqual(len(timing['rows']), 8)
        self.assertEqual(timing['physical_order_1024'], {'successes': 8765, 'counterexamples': 0})

    def test_invalid_group_rejected(self):
        data = MODULE.read('inputs/c_complete_results.json')
        data['groups'][0]['paired_maps'] = 127
        with patch.object(MODULE, 'read', return_value=data):
            with self.assertRaisesRegex(ValueError, 'actor/map count mismatch'):
                MODULE.request_order()


if __name__ == '__main__':
    unittest.main()
