import io
from pathlib import Path
import tempfile
import unittest
import zipfile
from scripts.check_publish import check

class PublishTests(unittest.TestCase):
    def test_nested_archive_credentials_block_upload(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with zipfile.ZipFile(root/'bundle.zip','w') as z:
                z.writestr('log.txt','hf_'+'a'*30)
            with self.assertRaises(ValueError): check(root)

    def test_weights_and_symlinks_block_upload(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); f=root/'weights.safetensors';f.write_text('fixture')
            with self.assertRaises(ValueError):check(root)
            f.unlink();(root/'link').symlink_to('/tmp')
            with self.assertRaises(ValueError):check(root)
