"""Offline checks for archive selection and download verification."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('download_assets', Path(__file__).with_name('download_assets.py'))
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DownloadTests(unittest.TestCase):
    def fixture(self, root):
        payload = b'archive test bytes'
        path = root / 'example.zip'
        path.write_bytes(payload)
        asset = {'filename': path.name, 'bytes': len(payload),
                 'sha256': hashlib.sha256(payload).hexdigest()}
        return path, asset

    def test_r2_release_selection(self):
        with tempfile.TemporaryDirectory() as d, patch.object(MODULE, 'download') as get:
            with patch.object(MODULE.sys, 'argv', ['download_assets.py', '--r2', '--dest', d]):
                MODULE.main()
            self.assertEqual({call.args[0]['id'] for call in get.call_args_list},
                             {'five_weights', 'native_weights', 'sensitivity_weights',
                              'five_platform', 'five_records', 'native_records', 'lookahead'})
            self.assertEqual(get.call_count, 7)
            self.assertTrue(all(c.args[2].endswith('/v1.3.0/') for c in get.call_args_list))

    def test_replication_release_selection(self):
        with tempfile.TemporaryDirectory() as d, patch.object(MODULE, 'download') as get:
            with patch.object(MODULE.sys, 'argv', ['download_assets.py', '--replication', '--dest', d]):
                MODULE.main()
            self.assertEqual({c.args[0]['id'] for c in get.call_args_list},
                             {'replication_weights', 'demonstrations', 'imitation_records',
                              'crossed_records', 'stage_records', 'opening_records'})
            self.assertEqual(get.call_count, 6)
            self.assertTrue(all(c.args[2].endswith('/v1.4.0/') for c in get.call_args_list))

    def test_specific_ids_keep_original_release(self):
        with tempfile.TemporaryDirectory() as d, patch.object(MODULE, 'download') as get:
            args = ['download_assets.py', '--asset', 'five_weights', '--asset', 'ae_corrected',
                    '--asset', 'five_weights', '--dest', d]
            with patch.object(MODULE.sys, 'argv', args):
                MODULE.main()
            self.assertEqual(get.call_count, 2)
            self.assertTrue(get.call_args_list[0].args[2].endswith('/v1.3.0/'))
            self.assertTrue(get.call_args_list[1].args[2].endswith('/v1.2.0/'))

    def test_existing_verified_archive_needs_no_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, asset = self.fixture(root)
            with patch.object(MODULE, 'urlopen', side_effect=AssertionError('Network not expected')):
                MODULE.download(asset, root)
            self.assertTrue(path.is_file())

    def test_wrong_digest_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path, asset = self.fixture(Path(directory))
            asset['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                MODULE.verify(path, asset)

    def test_wrong_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path, asset = self.fixture(Path(directory))
            asset['bytes'] += 1
            with self.assertRaisesRegex(ValueError, 'size'):
                MODULE.verify(path, asset)

    def test_partial_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial = root / 'example.zip.part'
            partial.write_bytes(b'incomplete')
            with patch.object(MODULE, 'urlopen', side_effect=AssertionError('Network not expected')):
                with self.assertRaises(FileExistsError):
                    MODULE.download({'filename': 'example.zip'}, root)
            self.assertEqual(partial.read_bytes(), b'incomplete')


if __name__ == '__main__':
    unittest.main()
