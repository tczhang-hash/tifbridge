"""Exercise the CLI, partial previews, immutable input checks and refusal paths."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from tifbridge import load_mesh, export, digests

HERE=Path(__file__).resolve().parent


class Review(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.src=self.root/'original'
        self.src.mkdir()
        y,x=np.indices((36,45),dtype='f4')
        self.truth=np.stack([20*x,20*y,120+x+y],axis=-1)
        self.data=self.truth.copy()
        self.data[6:10,10:12]=-1
        self.data[16:19,26:29]=-1
        self.data[24:26,10:13]=-1
        for i,ax in enumerate('xyz'):
            Image.fromarray(self.data[...,i]).save(self.src/(ax+'.tif'))
        (self.src/'meta.json').write_text(json.dumps(dict(type='seg',format='tifxyz',scale=[0.05,0.05],uuid='initial')))
        self.result=self.root/'selection'
        self.full=self.root/'full'
        self.fingerprint=digests(self.src)
        export(self.src,self.full)
        self.review=self.full/'review.json'

    def test_select(self):
        subprocess.run([sys.executable,'-B',HERE/'tifbridge.py',self.src,self.result,
                        '--review',self.review,'--only','3','1'],check=True,capture_output=True)
        report=json.loads((self.result/'review.json').read_text())
        clipped,md=load_mesh(self.result/report['uuid'])
        expected=self.truth.copy()
        expected[16:19,26:29]=-1
        np.testing.assert_array_equal(clipped.view('u4'),expected.view('u4'))
        self.assertEqual(report['selection'],[1,3])
        self.assertEqual(report['added'],14)
        self.assertEqual(report['retained_missing'],9)
        self.assertEqual([x['status'] for x in report['gaps']],['preview','deferred','preview'])
        self.assertEqual(digests(self.src),self.fingerprint)

    def test_unavailable(self):
        for receipt,cases in [(self.review,[]),(self.review,[1,1]),(self.review,[False]),(self.review,[4]),
                              (None,[1]),(self.review,None)]:
            with self.assertRaises(ValueError):
                export(self.src,self.result,receipt=receipt,cases=cases)
            self.assertFalse(self.result.exists())

    def test_changed_recomputation(self):
        from unittest.mock import patch
        from tifbridge import bridge
        def changed(a):
            out, doc = bridge(a)
            out[24,10,0] += 0.1  # drift even outside the selection
            return out, doc
        with patch('tifbridge.bridge', new=changed), self.assertRaisesRegex(ValueError,'geometry'):
            export(self.src,self.result,receipt=self.review,cases=[1])
        self.assertFalse(self.result.exists())

    def test_changed_viewer_copy(self):
        directory = self.full/json.loads(self.review.read_text())['uuid']
        out, _ = load_mesh(directory)
        out[6,10,1] += 0.1
        Image.fromarray(out[...,1].copy()).save(directory/'y.tif')
        with self.assertRaisesRegex(ValueError,'disk'):
            export(self.src,self.result,receipt=self.review,cases=[1])
        self.assertFalse(self.result.exists())

    def test_old_report(self):
        record = json.loads(self.review.read_text())
        del record['xyz_sha256']
        self.review.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'geometry'):
            export(self.src,self.result,receipt=self.review,cases=[1])

    def test_wrong_source(self):
        with (self.src/'meta.json').open('a') as f:f.write(' ')
        with self.assertRaisesRegex(ValueError,'source'):
            export(self.src,self.result,receipt=self.review,cases=[2])
        self.assertFalse(self.result.exists())

    def test_bad_report(self):
        source=json.loads(self.review.read_text())
        source['gaps'][0]['box'][0]+=1
        self.review.write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError,'candidate'):
            export(self.src,self.result,receipt=self.review,cases=[1])
        self.assertFalse(self.result.exists())

    def test_no_overwrite_or_nested_output(self):
        for path in [self.full,self.src/'child']:
            with self.assertRaises((FileExistsError,ValueError)):
                export(self.src,path,receipt=self.review,cases=[1])
        self.assertEqual(digests(self.src),self.fingerprint)

    def test_report_from_partial_preview(self):
        export(self.src,self.result,receipt=self.review,cases=[1,2])
        with self.assertRaisesRegex(ValueError,'candidate'):
            export(self.src,self.root/'nested',receipt=self.result/'review.json',cases=[1])


if __name__=='__main__':unittest.main()
