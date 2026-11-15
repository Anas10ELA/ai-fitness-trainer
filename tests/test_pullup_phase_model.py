from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from offline_analysis.phase_model import (VERSION, PullupPhaseClassifier, build_phase_input,
                                         decode_probabilities, smooth_phase_predictions)
from offline_analysis.segmentation import PHASE_VOCAB
from scripts.predict_pullup_phases import predict_file
from scripts.train_dl_v4 import StandardScaler, WindowNet
from scripts.train_pullup_phases import phase_metrics, training_arrays, validate_partition


PARAMETERS = dict(target_hz=15., window=4, min_pose_score=.3, use_slope=True,
                  smooth_window=5, boundary_radius=1, boundary_factor=.5)


def pose(n=61, fps=30):
    kp=np.tile(np.arange(34,dtype=float).reshape(17,2)+50,(n,1,1))
    kp[:,7,0]+=np.arange(n)*.4
    kp[:,8,1]+=np.sin(np.arange(n)/5)*5
    return kp,np.ones((n,17)),np.arange(n)/fps,np.zeros(n,int)


class InputTests(unittest.TestCase):
    def test_fixed_clock_sampling_is_causal(self):
        kp,q,t,s=pose()
        batch=build_phase_input(kp,q,t,s,PARAMETERS)
        np.testing.assert_array_equal(batch.source_rows,np.arange(0,61,2))
        self.assertTrue(np.all(t[batch.source_rows]<=batch.seconds+1e-9))

    def test_slow_source_keeps_duplicates_without_future_frames(self):
        kp,q,t,s=pose(13,12)
        batch=build_phase_input(kp,q,t,s,PARAMETERS)
        self.assertEqual(len(batch.seconds),16)
        self.assertLess(len(np.unique(batch.source_rows)),len(batch.seconds))
        self.assertTrue(np.all(t[batch.source_rows]<=batch.seconds+1e-9))

    def test_future_changes_do_not_change_past_windows(self):
        kp,q,t,s=pose()
        first=build_phase_input(kp,q,t,s,PARAMETERS)
        kp[40:]*=3
        changed=build_phase_input(kp,q,t,s,PARAMETERS)
        np.testing.assert_allclose(first.windows[:20],changed.windows[:20])

    def test_cut_resets_left_padding(self):
        kp,q,t,s=pose(60)
        s[30:]=1
        together=build_phase_input(kp,q,t,s,PARAMETERS)
        alone=build_phase_input(kp[30:],q[30:],t[30:],np.zeros(30,int),PARAMETERS)
        np.testing.assert_allclose(together.windows[together.segments==1],alone.windows)

    def test_missing_arm_abstains_and_smoothing_does_not_bridge_it(self):
        kp,q,t,s=pose(15,15)
        q[5,[5,7,9,6,8,10]]=0
        batch=build_phase_input(kp,q,t,s,PARAMETERS)
        prob=np.zeros((len(batch.seconds),4));prob[:,1]=1
        decoded=decode_probabilities(batch,prob,PARAMETERS)
        self.assertEqual(decoded['smoothed_states'][5],-1)
        np.testing.assert_array_equal(smooth_phase_predictions(np.array([1,1,1,-1,2]),np.zeros(5,int),5),[1,1,1,-1,2])

    def test_invalid_shapes_and_probabilities_rejected(self):
        kp,q,t,s=pose()
        with self.assertRaises(ValueError):build_phase_input(kp[:,:16],q,t,s,PARAMETERS)
        batch=build_phase_input(kp,q,t,s,PARAMETERS)
        with self.assertRaises(ValueError):decode_probabilities(batch,np.ones((len(batch.seconds),4)),PARAMETERS)

    def test_raw_estimator_score_above_one_is_not_a_probability(self):
        kp,q,t,s=pose()
        a=build_phase_input(kp,q,t,s,PARAMETERS)
        b=build_phase_input(kp,q*1.2,t,s,PARAMETERS)
        np.testing.assert_array_equal(a.windows,b.windows)
        np.testing.assert_array_equal(a.valid_pose,b.valid_pose)
        with self.assertRaises(ValueError):build_phase_input(kp,-q,t,s,PARAMETERS)


class SplitAndMetricsTests(unittest.TestCase):
    def records(self):
        return [dict(video=str(i),group=str(i),raw_sha256=str(i),split=split)
                for i,split in enumerate(('train','validation','test'))]

    def test_groups_and_hashes_cannot_cross_splits(self):
        validate_partition(self.records())
        for key in ('group','raw_sha256'):
            records=self.records();records[2][key]=records[0][key]
            with self.subTest(key=key),self.assertRaises(ValueError):validate_partition(records)

    def test_missing_partition_and_duplicate_video_rejected(self):
        records=self.records()
        with self.assertRaises(ValueError):validate_partition(records[:2])
        records[2]['video']=records[0]['video']
        with self.assertRaises(ValueError):validate_partition(records)

    def test_unknown_predictions_count_as_misses(self):
        result=phase_metrics([0,1,2,3],[0,1,-1,0])
        self.assertEqual(result['accuracy'],.5)
        self.assertEqual(result['coverage'],.75)
        self.assertEqual(result['recall'],[1.,1.,0.,0.])
        self.assertEqual(result['confusion_true_by_predicted_then_unknown'][2][-1],1)

    def clips(self):
        batch=build_phase_input(*pose(40,15),PARAMETERS)
        return [dict(record=dict(group=str(i),split='train'),batch=batch,labels=np.tile(np.arange(4),10)) for i in range(2)]

    def test_training_arrays_exclude_test_sources(self):
        clips=self.clips()
        x,y,w=training_arrays(clips,PARAMETERS)
        self.assertEqual(len(x),80)
        self.assertAlmostEqual(float(w.mean()),1.)
        scaler=StandardScaler().fit(x)
        mean=scaler.mean_.copy()
        clips[1]['record']['split']='test'
        with self.assertRaises(ValueError):training_arrays(clips,PARAMETERS)
        np.testing.assert_array_equal(scaler.mean_,mean)


class CheckpointTests(unittest.TestCase):
    def checkpoint(self,path):
        torch.manual_seed(1)
        n=10*(PARAMETERS['window']+1)
        model=WindowNet(n,4,dropout=0.)
        checkpoint=dict(version=VERSION,production_ready=False,state_names=list(PHASE_VOCAB['pullup']),
                        parameters=PARAMETERS,model_state=model.state_dict(),
                        scaler_mean=np.zeros(n,np.float32),scaler_std=np.ones(n,np.float32))
        torch.save(checkpoint,path)
        return checkpoint

    def test_checkpoint_roundtrip_and_unlabelled_prediction(self):
        with TemporaryDirectory() as d:
            root=Path(d);path=root/'model.pt';self.checkpoint(path)
            model=PullupPhaseClassifier(path)
            batch,p,decoded=model.predict(*pose())
            self.assertEqual(p.shape,(31,4))
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-6)
            kp,q,t,s=pose()
            source=root/'unlabelled.npz'
            np.savez(source,keypoints=kp,scores=q,frame_ids=np.arange(len(kp)))
            report=predict_file(source,path,root/'prediction.npz',cfr_fps=30.)
            self.assertTrue(report['automatic_phase_prediction'])
            self.assertEqual(report['state_names'],list(PHASE_VOCAB['pullup']))
            with self.assertRaises(ValueError):predict_file(source,path,root/'prediction.npz',cfr_fps=30.)

    def test_wrong_model_schema_and_scaler_rejected(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'model.pt';base=self.checkpoint(path)
            for changes in (dict(version='dl_v4'),dict(state_names=['pu_down','pu_top']),
                            dict(scaler_std=np.zeros_like(base['scaler_std']))):
                torch.save({**base,**changes},path)
                with self.assertRaises(ValueError):PullupPhaseClassifier(path)


if __name__=='__main__':
    unittest.main()
