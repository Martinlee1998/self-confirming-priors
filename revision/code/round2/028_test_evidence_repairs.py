import unittest
import hashlib
import json
from zipfile import ZipFile
from evidence_repairs import counts, validate_full20, audit, HERE

class Regression(unittest.TestCase):
    def test_reverse_pair_cannot_credit_forward_strict_order(self):
        arm = {'first_hit_steps': {'A':1,'B':2}}
        reverse = counts(arm, {'pair':['B','A']})
        self.assertEqual(reverse['strict_A_before_B'],1)
        self.assertEqual(reverse['credited_probe_before_blocker'],0)
    def test_ties_and_missing_are_not_strict(self):
        for a,b in [(1,1),(None,2),(1,None),(None,None)]:
            self.assertEqual(counts({'first_hit_steps':{'A':a,'B':b}}, {'pair':['A','B']})['credited_probe_before_blocker'],0)
    def test_full20_inactive_mismatch_matters(self):
        reference = {str(i):i<10 for i in range(20)}
        candidate = dict(reference); candidate['19']=True
        self.assertEqual(validate_full20(reference,candidate)['matching'],19)
        self.assertFalse(validate_full20(reference,candidate)['full_match'])
        with self.assertRaises(AssertionError): validate_full20(dict(list(reference.items())[:10]),dict(list(reference.items())[:10]))
    def test_raw_direction_regression(self):
        self.assertEqual(audit()['raw_files'],320)
    def test_bundle_dependency_closure_and_hashes(self):
        with ZipFile(HERE/'raw_response_supplement_candidate.zip') as z:
            manifest = json.loads(z.read('MANIFEST.json'))
            self.assertEqual(manifest['unresolved'],[])
            self.assertEqual(len(manifest['archived_input_resolution']),18)
            for item in manifest['files']:
                self.assertEqual(hashlib.sha256(z.read(item['archive_path'])).hexdigest(), item['public_sha256'])
            for item in manifest['archived_input_resolution']:
                self.assertIn(item['archive_path'],z.namelist())
    def test_controller_stream_mapping(self):
        rows = {(r['controller'],r['stream'],r['direction']):r for r in audit()['rows']}
        self.assertEqual([rows[('2026081911',str(s),'forward')]['offers'] for s in (0,1)],[12,18])
        self.assertEqual([rows[('2026081913',str(s),'forward')]['offers'] for s in (0,1)],[21,15])

if __name__ == '__main__': unittest.main()
