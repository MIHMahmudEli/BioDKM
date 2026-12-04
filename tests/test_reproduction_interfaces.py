"""Guards that keep reproduction outputs separate from preserved evidence."""
import os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from biodkm import cli,preprocessing
ROOT=Path(__file__).resolve().parents[1]

class ReproductionInterfaces(unittest.TestCase):
    def test_mesh_cli_refuses_outputs_inside_evidence(self):
        for command in ('reproduce-mesh','mesh-figures','umap-figures','prepare-text'):
            with self.subTest(command=command),self.assertRaises(ValueError):
                cli.main(['--root',str(ROOT),command,'--output-dir',str(ROOT/'data')])

    def test_explicit_stopwords_do_not_fall_back_to_user_resource(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'BIODKM_NLTK_DATA':folder}):
            with self.assertRaises(FileNotFoundError):preprocessing.english_stopwords()
            path=Path(folder)/'corpora/stopwords';path.mkdir(parents=True)
            (path/'english').write_text('the\nand\n',encoding='utf-8')
            self.assertEqual(preprocessing.english_stopwords(),frozenset(('the','and')))

if __name__=='__main__':unittest.main()
