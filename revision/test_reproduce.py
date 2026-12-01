"""Small packaging tests; these do not run experiments or require release assets."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile

SPEC = importlib.util.spec_from_file_location('release_reproduce', Path(__file__).with_name('reproduce.py'))
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ExtractionTests(unittest.TestCase):
    def test_extract_preserves_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / 'asset.zip', 'w') as archive:
                archive.writestr('experiment/data.json', '{"result": 1}')
            MODULE.extract(root / 'asset.zip', root / 'out')
            self.assertEqual((root / 'out/experiment/data.json').read_text(), '{"result": 1}')

    def test_rejects_parent_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / 'asset.zip', 'w') as archive:
                archive.writestr('../escaped.txt', 'no')
            with self.assertRaises(ValueError):
                MODULE.extract(root / 'asset.zip', root / 'out')
            self.assertFalse((root / 'escaped.txt').exists())

    def test_never_overwrites_an_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'out').mkdir()
            with zipfile.ZipFile(root / 'asset.zip', 'w'):
                pass
            with self.assertRaises(FileExistsError):
                MODULE.extract(root / 'asset.zip', root / 'out')

    def test_rejects_windows_absolute_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / 'asset.zip', 'w') as archive:
                archive.writestr('C:/escaped.txt', 'no')
            with self.assertRaises(ValueError):
                MODULE.extract(root / 'asset.zip', root / 'out')


if __name__ == '__main__':
    unittest.main()
