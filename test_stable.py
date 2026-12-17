"""Smoke tests for retrospective split, isolated history and ordinal gate."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from dataset import annotate,eligible,partition
from experts import classes
from stable_split import make_split
from temporal_features import weekly_history
from test_experts import fixture
import train_temporal as t

class StableTests(unittest.TestCase):
    def test_stable_gate_and_history(self):
        d=fixture();h,_=eligible(annotate(d));h,_=partition(h,['2026-06-16','2026-09-02','2026-09-22']);h=h[h.split.isin(['train','tune','calibration'])].copy();h['class']=classes(h.actual_work_h,[2,10]);m=make_split(h,candidates=8)
        self.assertEqual(m.groupby('group').split.nunique().max(),1)
        x=weekly_history(m,3,mode='train_only');z=m.copy();z.loc[z.split.ne('train'),'actual_work_h']*=1000
        np.testing.assert_array_equal(x,weekly_history(z,3,mode='train_only'))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);m[['row_id','group','split']].to_csv(p/'manifest.csv',index=False)
            a=t.parser().parse_args(['--output',str(p/'out'),'--embedding-cache',str(p/'cache'),'--split-manifest',str(p/'manifest.csv'),'--encoder','lsa','--dimensions','4','--threads','1','--classifier-epochs','2','--min-class-rows','5','--batch-size','24','--weeks','3','--hidden','8','--classifier-only','--arms','lstm'])
            with patch('train_temporal.load',return_value=d): t.run(a)
            r=pd.read_csv(a.output/'classifier_comparison.csv');self.assertEqual(set(r.split),{'tune','calibration'});self.assertEqual(r.arm.nunique(),5)
            self.assertTrue(r.macro_f1.between(0,1).all())
    def test_ordered_probability(self):
        r=np.array([[0.,0.],[2.,1.],[-1.,1.]],np.float32);p=t.probabilities(r,np.ones(3)/3,np.ones(3)/3)
        self.assertTrue((p>=0).all());np.testing.assert_allclose(p.sum(1),1)
if __name__=='__main__':unittest.main()
