"""Synthetic check of label conversion, strict alignment and portable paths."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from convert_avenue_labels import convert_manifest_annotations
from vad_dataset import read_video_manifest

class TestConverter(unittest.TestCase):
    def test_exact_labels_and_rebase(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'source').mkdir(); (root/'gt').mkdir()
            frames=[]
            for i in range(3):
                p=root/f'{i}.png'; Image.new('RGB',(8,8)).save(p); frames.append('../'+p.name)
            src=root/'source'/'test.jsonl'; dst=root/'other'/'nested'/'test.jsonl'
            src.write_text(json.dumps({'video_id':'Avenue_test_001','dataset':'Avenue','frames':frames})+'\n')
            np.save(root/'gt'/'001.npy', [0,1,0])
            convert_manifest_annotations(src, root/'gt', root/'labels', dst)
            rec=read_video_manifest(dst, split='test', check_files=True, require_test_labels=True)[0]
            self.assertEqual(list(rec.labels),[0,1,0])
            np.save(root/'gt'/'001.npy',[0,1])
            with self.assertRaises(ValueError):
                convert_manifest_annotations(src,root/'gt',root/'labels',dst,overwrite=True)
            self.assertEqual(json.loads(dst.read_text())['labels'],[0,1,0])

if __name__=='__main__':
    unittest.main()
