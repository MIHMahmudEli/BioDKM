"""A saved-evidence checkout may lawfully omit the manuscript and corpus."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from biodkm.config import repository_root

class PublicCheckoutTests(unittest.TestCase):
    def test_explicit_evidence_checkout_without_manuscript(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve()
            (root/'evidence_resolution').mkdir()
            (root/'configs').mkdir()
            with self.assertRaises(ValueError):repository_root(root)
            (root/'configs/primary_recorded.json').write_text('{}',encoding='utf-8')
            self.assertEqual(repository_root(root),root)
            self.assertFalse((root/'Paper/main.tex').exists())
            self.assertFalse((root/'data/pubmed_dataset.csv').exists())

    def test_discovery_from_nested_public_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve()
            (root/'evidence_resolution').mkdir()
            (root/'configs').mkdir()
            (root/'configs/primary_recorded.json').write_text('{}',encoding='utf-8')
            nested=root/'child';nested.mkdir()
            with patch.object(Path,'cwd',return_value=nested):self.assertEqual(repository_root(),root)

if __name__=='__main__':unittest.main()
