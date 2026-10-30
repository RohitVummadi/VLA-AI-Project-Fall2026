import tempfile
import unittest
from pathlib import Path
from scripts.prepare_stock import prepare

class StockTests(unittest.TestCase):
    def test_stock_copy_changes_only_backend_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as d:
            repo=Path(d)/'repo'; out=Path(d)/'out'; out.mkdir()
            source=repo/'src/alpamayo1_5/test_inference.py'
            source.parent.mkdir(parents=True)
            text='model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16).to("cuda")\n'
            source.write_text(text)
            target=prepare(repo,out)
            self.assertEqual(source.read_text(),text)
            self.assertEqual(target.read_text(),text.replace('dtype=torch.bfloat16)', 'dtype=torch.bfloat16, attn_implementation="sdpa")'))
            with self.assertRaises(FileExistsError): prepare(repo,out)
            source.write_text('changed API')
            with self.assertRaises(ValueError): prepare(repo,out)
