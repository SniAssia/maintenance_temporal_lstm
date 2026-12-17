"""Synthetic fixtures verify software behavior, never real-world accuracy."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from temporal_features import weekly_history,HistoryScaler,NAMES
from temporal_models import TemporalModel,hours
from test_experts import fixture
from dataset import annotate,eligible,partition
import train_temporal

class TemporalTests(unittest.TestCase):
    def test_history_no_future(self):
        d=pd.DataFrame(dict(query_day=pd.to_datetime(["2026-05-04","2026-05-11","2026-05-11","2026-05-18","2026-05-25"]),
            group_finish=pd.to_datetime(["2026-05-05","2026-05-11","2026-05-15","2026-05-18","2026-05-25"]),
            split=["train","train","train","tune","test"],division="KS02",center=["A","A","B","A","A"],
            group=["g1","g2","g3","g4","g5"],team_size=1.,actual_work_h=[1.,5.,18.,2.,100.]))
        x=weekly_history(d,2,mode="rolling")
        self.assertEqual(x[0].sum(),0)
        self.assertAlmostEqual(x[1,-1,2],np.log1p(1),places=6)
        self.assertEqual(x[2,-1,len(NAMES)-1],0)
        self.assertEqual(x[2,-1,2*len(NAMES)-1],1)
        self.assertAlmostEqual(x[3,-1,2],np.log1p(5),places=6)
        changed=d.copy();changed.loc[4,"actual_work_h"]=10000
        np.testing.assert_array_equal(x,weekly_history(changed,2))
        changed=d.copy();changed.loc[1,"actual_work_h"]=999
        np.testing.assert_array_equal(x[:3],weekly_history(changed,2)[:3])
        self.assertEqual(weekly_history(d,2,mode="frozen")[4,-1,-1],1)
        self.assertTrue(np.isfinite(HistoryScaler().fit(x[:3]).transform(x)).all())
    def test_frozen_excludes_same_eval_period(self):
        d=pd.DataFrame(dict(query_day=pd.to_datetime(["2026-05-04","2026-05-11","2026-05-18"]),
            group_finish=pd.to_datetime(["2026-05-05","2026-05-11","2026-05-18"]),split=["train","tune","tune"],
            division="KS02",center="A",group=["a","b","c"],team_size=1.,actual_work_h=[1.,5.,18.]))
        self.assertEqual(weekly_history(d,2,mode="frozen")[2,-1,-1],0)
        self.assertEqual(weekly_history(d,2,mode="rolling")[2,-1,-1],1)
    def test_models_and_copy(self):
        torch.set_num_threads(1)
        cfg=dict(sizes=[3],numeric_dim=2,semantic_dims=[4]*3,weeks=3,history_dim=20,hidden=8)
        inp=[torch.zeros(5,1,dtype=torch.long),torch.ones(5,2),torch.zeros(5,3,20),*[torch.ones(5,4)]*3]
        for mode in ("static","stats","lstm"):
            m=TemporalModel(**cfg,mode=mode);m.eval()
            p=m(*inp);self.assertEqual(tuple(p.shape),(5,))
            specialist=TemporalModel(**cfg,mode=mode);specialist.load_state_dict(m.state_dict());specialist.eval()
            torch.testing.assert_close(p,specialist(*inp))
            specialist.freeze(True)
            self.assertTrue(all(not p.requires_grad for n,p in specialist.named_parameters() if not n.startswith("head.")))
            self.assertTrue(torch.all(hours(p,0)<=2))
            self.assertTrue(torch.all(hours(p,1)>=2))
            self.assertTrue(torch.all(hours(p,2)>=10))
            classifier=TemporalModel(**cfg,mode=mode,task="classifier")
            self.assertEqual(tuple(classifier(*inp).shape),(5,3))
    def test_full_smoke(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            a=train_temporal.parser().parse_args(["--output",str(p/"out"),"--data",str(p),"--embedding-cache",str(p/"cache"),
                "--encoder","lsa","--dimensions","4","--threads","1","--pretrain-epochs","2","--epochs","2",
                "--classifier-epochs","2","--freeze-epochs","1","--min-class-rows","5","--batch-size","24","--weeks","3",
                "--hidden","8","--arms","static","stats","lstm"])
            with patch("train_temporal.load",return_value=fixture()):train_temporal.run(a)
            ev=pd.read_csv(a.output/"comparison.csv")
            self.assertEqual(set(ev.split),{"tune","calibration"})
            self.assertIn("category_median_oracle",ev.arm.values)
            for mode in a.arms:
                for model in ("global","short","medium","long","classifier"):
                    self.assertTrue((a.output/f"{mode}_{model}.pt").is_file())
            self.assertTrue((a.output/"history_coverage.csv").is_file())
if __name__=="__main__":unittest.main()
