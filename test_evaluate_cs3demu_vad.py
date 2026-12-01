"""Synthetic unit and integration tests; their AUCs are NOT benchmark results.

Run: python test_evaluate_cs3demu_vad.py
"""
from __future__ import annotations

from dataclasses import asdict, replace
import csv
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch

from evaluate_cs3demu_vad import (
    EvaluationConfig, calculate_detection_metrics, calculate_psnr,
    run_evaluation, select_visualization_indices,
)
from train_unified_vad import Config as TrainConfig, build_model


class TestVADScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_psnr_fixed_peak(self):
        z = torch.zeros(2,3,32,32)
        ones = torch.ones_like(z)
        pred = torch.stack([z[0],ones[0]])
        psnr,mse=calculate_psnr(pred,z)
        self.assertAlmostEqual(float(psnr[0]),120.0,places=4)
        self.assertAlmostEqual(float(mse[0]),0.0,places=6)
        self.assertAlmostEqual(float(psnr[1]),0.0,places=4)
        self.assertAlmostEqual(float(mse[1]),1.0,places=6)

    def test_detection_metrics(self):
        items=[]
        for i,(label,score) in enumerate([(0,0.1),(0,0.2),(1,0.7),(1,0.9)]):
            items.append(dict(eligible=True,label=label,anomaly_score=score,psnr=-score,
                              video_id='v1',frame_index=i))
        d=calculate_detection_metrics(items,(.01,.05))
        self.assertEqual(d['frame_auc'],1.0)
        self.assertEqual(d['eer_interpolated'],0.0)
        self.assertEqual(d['tpr_at_fpr_le_0.01'],1.0)
        items[0]['eligible']=False
        items[1]['eligible']=False
        self.assertIsNone(calculate_detection_metrics(items,(.05,))['frame_auc'])

    def test_visual_examples_balanced(self):
        selected=select_visualization_indices(tuple([0]*8+[1]*8),2,16,6)
        self.assertLessEqual(len(selected),6)
        self.assertTrue(any(i>=8 for i in selected))
        self.assertTrue(any(i<8 for i in selected))

    def make_data(self, root):
        rows=[]
        for k in range(3):
            vid=f'v{k}'
            folder=root/'frames'/vid
            folder.mkdir(parents=True)
            images=[]
            labels=[0,0,0,0,1,1,0,0] if k!=2 else [0]*8
            for t in range(8):
                arr=np.full((64,64,3),28+6*t+9*k,dtype=np.uint8)
                arr[15:30,5+t:20+t,1]=210
                if labels[t]:
                    arr[29:40,29:40,0]=240
                img=folder/f'{t:05d}.png'
                Image.fromarray(arr,'RGB').save(img)
                images.append(str(img))
            rows.append({'video_id':vid,'scene_id':f'scene{k%2}',
                         'dataset':'SyntheticOnly','frames':images,'labels':labels})
        manifest=root/'test.jsonl'
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        return manifest

    def make_checkpoint(self,root):
        cfg=TrainConfig(
            train_manifest=str(root/'train.jsonl'),val_manifest=str(root/'val.jsonl'),
            output_dir=str(root/'run'),image_size=64,clip_length=2,
            encoder_channels='8,16,24,32',decoder_channels='24,16,8,8',
            encoder_deformable=False,decoder_deformable=False,
            memory_dim=16,memory_capacity=4,top_k=2,amp=False,
        )
        torch.manual_seed(4)
        model=build_model(cfg)
        checkpoint=root/'best_model.pth'
        torch.save({'format_version':1,'epoch':0,'best_epoch':0,'best_val_loss':0.25,
                    'model_state_dict':model.state_dict(),'config':asdict(cfg)},checkpoint)
        return checkpoint

    def test_complete_inference_and_streaming(self):
        with tempfile.TemporaryDirectory(prefix='vad_eval_smoke_') as tmp:
            root=Path(tmp)
            manifest=self.make_data(root)
            ckpt=self.make_checkpoint(root)
            base=EvaluationConfig(checkpoint=str(ckpt),test_manifest=str(manifest),
                                  output_dir=str(root/'independent'),device='cpu',
                                  bootstrap=16,visualize_per_video=1,
                                  save_all_prediction_images=False)
            a=run_evaluation(base)
            self.assertEqual(a['n_videos'],3)
            self.assertEqual(a['n_total_frames'],24)
            self.assertEqual(a['n_scored_frames'],18)
            self.assertEqual(a['n_excluded_warmup_frames'],6)
            self.assertTrue(0<=a['frame_auc']<=1)
            self.assertEqual(a['n_videos_with_defined_auc'],2)
            csv_path=root/'independent'/'frame_scores.csv'
            with csv_path.open(encoding='utf-8',newline='') as stream:
                independent=list(csv.DictReader(stream))
            self.assertEqual(len(independent),24)
            self.assertEqual(sum(x['eligible']=='True' for x in independent),18)
            self.assertEqual(len({(x['video_id'],x['frame_index']) for x in independent}),24)
            self.assertEqual(independent[0]['psnr'],'')
            self.assertTrue((root/'independent'/'summary_metrics.json').is_file())
            self.assertTrue((root/'independent'/'pooled_roc.png').is_file())
            self.assertEqual(len(list((root/'independent'/'visualizations').rglob('*.png'))),3)
            self.assertTrue((root/'independent'/'per_scene_metrics.csv').is_file())

            b=run_evaluation(replace(base,mode='continuous',output_dir=str(root/'continuous'),
                                     visualize_per_video=0,output_timelines=False))
            self.assertEqual(b['n_scored_frames'],a['n_scored_frames'])
            with (root/'continuous'/'frame_scores.csv').open(newline='',encoding='utf-8') as f:
                continual=list(csv.DictReader(f))
            # First eligible target has observed exactly T frames in both modes.
            for vid in ('v0','v1','v2'):
                ia=next(v for v in independent if v['video_id']==vid and v['frame_index']=='2')
                ib=next(v for v in continual if v['video_id']==vid and v['frame_index']=='2')
                self.assertAlmostEqual(float(ia['psnr']),float(ib['psnr']),delta=1e-3)
            # Labels should never influence predictions or the PSNR scores.
            unlabeled=root/'test_unlabeled.jsonl'
            original=[json.loads(x) for x in manifest.read_text().splitlines()]
            for r in original:
                r.pop('labels')
            unlabeled.write_text(''.join(json.dumps(x)+'\n' for x in original))
            u=run_evaluation(replace(base,test_manifest=str(unlabeled),
                                     output_dir=str(root/'unlabeled'),allow_unlabeled=True,
                                     visualize_per_video=0,output_roc=False,output_timelines=False,
                                     bootstrap=0))
            self.assertIsNone(u['frame_auc'])
            with (root/'unlabeled'/'frame_scores.csv').open(newline='',encoding='utf-8') as f:
                unlabelled_rows=list(csv.DictReader(f))
            for lab,unlab in zip(independent,unlabelled_rows):
                self.assertEqual(lab['frame_index'],unlab['frame_index'])
                self.assertEqual(lab['psnr'],unlab['psnr'])
            print('PASS: matched frame coverage, no GT leakage, PSNR, ROC/EER, plots, checkpoint load, streaming.')


if __name__=='__main__':
    unittest.main(verbosity=2)
