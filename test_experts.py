"""Small artificial fixtures only for software verification, not model evidence."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from expert_features import technical,structured,Tabular,channels,novelty
from experts import SharedExperts,classes,BalancedBatches,route,objective
import train_experts

def fixture():
    dates=pd.to_datetime(np.repeat(["2026-05-01","2026-07-01","2026-09-10","2026-10-01"],[120,42,42,42]))
    n=len(dates);i=np.arange(n);d=pd.DataFrame(dict(row_id=[str(j) for j in i],group=[f"G{j}" for j in i],
        division=np.where(i%2==0,"KS02","KD01"),center=np.where(i%2==0,"MEC","ELEC"),
        priority="2",order_type="PM01",control_key="PM01",work_type="M",ot_type="PM01",main_center="MEC",
        description=np.array(["inspection moteur","remplacement de 3 roulements convoyeur","reparation pompe 2.5 bar 3 h"])[i%3],
        ot_description=np.array(["maintenance moteur","maintenance convoyeur","maintenance pompe"])[i%3],
        location=np.array(["KS02-A-MOT","KD01-B-CV","KS02-C-POM"])[i%3],team_size=i%3+1.,
        actual_work_h=np.array([1.,5.,18.])[i%3],created=dates,actual_start=dates+pd.Timedelta(hours=8),
        actual_finish=dates+pd.Timedelta(hours=9),confirmed=True))
    d.loc[d.index[-1],"description"]="nouvelle operation"
    d.loc[d.index[-1],"location"]="NEW-X-ABC"
    return d

class Tests(unittest.TestCase):
    def test_features(self):
        d=fixture();c,n=structured(d)
        self.assertEqual(n.loc[1,"description_quantity"],3)
        self.assertEqual(n.loc[2,"description_bar"],2.5)
        self.assertNotIn("3 h",channels(d,"separate")["description"].iloc[2])
        d["actual_work_h"]*=100;d["planned_work_h"]=999
        cc,nn=structured(d)
        pd.testing.assert_frame_equal(c,cc);pd.testing.assert_frame_equal(n,nn)
        pre=Tabular().fit(c,n,np.arange(120));_,numbers=pre.transform(c,n)
        self.assertTrue(np.isfinite(numbers).all())
        self.assertTrue(novelty(d,np.arange(120))["unseen_both"][-1])
    def test_balanced(self):
        labels=np.repeat([0,1,2],[80,15,5]);sampler=BalancedBatches(labels,20,.5,42)
        self.assertEqual(len(list(sampler)),5)
        for batch in sampler:
            np.testing.assert_array_equal(np.bincount(labels[batch],minlength=3),sampler.counts)
        self.assertGreater(sampler.counts[2]/20,.05)
    def test_routing(self):
        self.assertEqual(classes([.1,2,2.1,10,10.1],[2,10]).tolist(),[0,0,1,1,2])
        model=SharedExperts([3],2,[4,4,4],[2,10]);c=torch.zeros(5,1,dtype=torch.long);n=torch.zeros(5,2)
        g,l,h=model(c,n,*[torch.zeros(5,4)]*3)
        self.assertTrue(torch.all(h[:,0]<=np.log1p(2)))
        self.assertTrue(torch.all(h[:,1]>=np.log1p(2)))
        self.assertTrue(torch.all(h[:,2]>=np.log1p(10)))
        p,hh,hard,soft=route(l.detach().numpy(),h.detach().numpy(),np.array([.8,.15,.05]),np.ones(3)/3)
        np.testing.assert_allclose(p.sum(1),1)
        np.testing.assert_allclose(soft,(p*hh).sum(1))
        loss=objective(g,l,h,torch.tensor([1.,5.,18.,1.,5.]),torch.tensor([0,1,2,0,1]),"specialized")
        loss.backward();self.assertTrue(all(x.grad is not None for x in model.heads.parameters()))
    def test_full_smoke(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as t:
            o=Path(t)
            a=Namespace(output=o/"out",data=o,cache=None,threads=1,seed=42,cutoffs=train_experts.DEFAULT_CUTOFFS,
                bounds=[2,10],adaptive_bounds=False,min_class_rows=5,ablations=True,encoder="lsa",embedding_cache=o/"cache",
                dimensions=4,dropout=.1,batch_size=24,balance_strength=.5,pretrain_epochs=2,epochs=2,freeze_epochs=1,patience=2,
                lr=.001,weight_decay=.0001,gate_weight=1.,arms=train_experts.ARMS,evaluate_test=True,reference=None,catboost_control=True,catboost_iterations=4)
            with patch("train_experts.load",return_value=fixture()):train_experts.run(a)
            ev=pd.read_csv(a.output/"evaluation.csv");self.assertIn("oracle",ev.method.values)
            self.assertEqual(len(pd.read_csv(a.output/"selection.csv")),9)
            self.assertEqual(len(set(ev.loc[(ev.split=="test") & (~ev.arm.isin(["global_median","catboost_control"])),"arm"])),1)
            self.assertTrue((a.output/"transfer_balanced.pt").is_file())
if __name__=="__main__":unittest.main()
