"""Retrospective distribution-matched split; NOT a future forecasting evaluation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

NAMES=np.array(['train','tune','calibration','test'])
RATIOS=np.array([.65,.15,.10,.10])

def make_split(frame,seed=42,candidates=48):
    d=frame.copy().reset_index(drop=True)
    if not d.row_id.is_unique: raise ValueError('Duplicate row IDs')
    if not d.groupby('group').division.nunique().eq(1).all(): raise ValueError('Group crosses divisions')
    d['quarter']=pd.to_datetime(d.query_day).dt.to_period('Q').astype(str)
    # Stratify candidate assignments by dominant class, division and quarter of creation.
    g=d.groupby('group',sort=True).agg(division=('division','first'),quarter=('quarter','first'),dominant=('class',lambda s:s.value_counts().sort_index().idxmax()))
    gi=pd.Index(g.index).get_indexer(d.group)
    strata=[np.array(v) for v in g.groupby(['division','quarter','dominant'],sort=True).indices.values()]
    # Select a split by distribution balance only; never use predictions/errors.
    # Each row contributes to class/quarter/division/center marginals and joint class strata.
    cols=[np.zeros(len(d),int),pd.factorize(d['class'])[0],pd.factorize(d.division)[0],pd.factorize(d.quarter)[0],pd.factorize(d.division.astype(str)+'|'+d.center.astype(str))[0],pd.factorize(d.division.astype(str)+'|'+d.quarter+'|'+d['class'].astype(str))[0]]
    mats=[]
    for code in cols:
        mat=np.zeros((len(g),int(code.max())+1),dtype=np.int32)
        np.add.at(mat,(gi,code),1);mats.append(mat)
    rng=np.random.default_rng(seed);best=None;best_score=np.inf
    for _ in range(candidates):
        a=np.empty(len(g),int)
        for ids in strata:
            ids=rng.permutation(ids); n=len(ids)
            # Stochastic rounding keeps tiny strata from always going to train.
            a[ids]=np.searchsorted(np.cumsum(RATIOS), (np.arange(n)+rng.random())/n,side='right')
        score=0.
        for mat in mats:
            total=mat.sum(0); observed=np.stack([mat[a==k].sum(0) for k in range(4)])
            score+=np.abs(observed-RATIOS[:,None]*total).sum()/total.sum()
        if score<best_score:best_score=score;best=a.copy()
    d['split']=NAMES[best[gi]]
    assert d.groupby('group').split.nunique().max()==1
    assert d.groupby('split')['class'].nunique().eq(3).all()
    return d.drop(columns='quarter')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('original_manifest',type=Path);p.add_argument('output',type=Path);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    d=pd.read_csv(a.original_manifest,dtype={'row_id':str,'group':str});d=d[d.split.isin(['train','tune','calibration'])]
    m=make_split(d,a.seed);a.output.parent.mkdir(parents=True,exist_ok=True)
    m[['row_id','group','split']].to_csv(a.output,index=False,compression='infer')
    print(pd.crosstab(m.split,m['class']));print(pd.crosstab(m.split,m.division));print('Groups:',m.groupby('split').group.nunique().to_dict())
if __name__=='__main__':main()
