import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from sampling.decoded_cache import load_or_decode, FIELDS


class DecodedCacheTests(unittest.TestCase):
    def fixture(self):
        return dict(clip_id='a',t0_us=5100000,image_frames=np.ones((4,4,3,2,2),dtype=np.uint8),
            camera_indices=np.array([0,1,2,6]),ego_history_xyz=np.zeros((1,1,16,3),dtype=np.float32),
            ego_history_rot=np.zeros((1,1,16,3,3),dtype=np.float32),
            absolute_timestamps=np.tile(np.arange(4,dtype=np.int64),(4,1)),
            relative_timestamps=np.tile(np.arange(4,dtype=np.float32),(4,1)),
            ego_future_xyz=np.ones((1,1,64,3)))
    def test_hit_preserves_every_input_dtype_and_excludes_futures(self):
        calls=[]
        def loader(*args,**kw):calls.append(1);return self.fixture()
        with tempfile.TemporaryDirectory() as directory,patch.dict(sys.modules,{'torch':SimpleNamespace(from_numpy=lambda x:x)}):
            fresh,key,hit=load_or_decode(loader,'a',5100000,None,True,directory,{'revision':'one'})
            cached,other,hit2=load_or_decode(loader,'a',5100000,None,True,directory,{'revision':'one'})
            self.assertFalse(hit);self.assertTrue(hit2);self.assertEqual(key,other);self.assertEqual(len(calls),1)
            self.assertNotIn('ego_future_xyz',cached)
            for field in FIELDS:
                np.testing.assert_array_equal(fresh[field],cached[field]);self.assertEqual(fresh[field].dtype,cached[field].dtype)
            cached['image_frames'][...]=0
            again,_,_=load_or_decode(loader,'a',5100000,None,True,directory,{'revision':'one'})
            self.assertTrue(again['image_frames'].all())
    def test_revision_changes_and_corrupt_cache_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory,patch.dict(sys.modules,{'torch':SimpleNamespace(from_numpy=lambda x:x)}):
            loader=lambda *a,**k:self.fixture()
            _,key,_=load_or_decode(loader,'a',5100000,None,True,directory,{'revision':'one'})
            _,other,hit=load_or_decode(loader,'a',5100000,None,True,directory,{'revision':'two'})
            self.assertNotEqual(key,other);self.assertFalse(hit)
            (Path(directory)/(key+'.npz')).write_bytes(b'broken')
            with self.assertRaises(ValueError):load_or_decode(loader,'a',5100000,None,True,directory,{'revision':'one'})
