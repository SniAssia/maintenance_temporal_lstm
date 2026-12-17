"""Point-in-time weekly history. Actual completion is a proxy for confirmation availability."""
import numpy as np
import pandas as pd
from experts import classes

NAMES=("log_operations","log_orders","log_mean_work","log_median_work",
       "short_fraction","medium_fraction","long_fraction","log_ops_per_order","log_mean_team","observed")
RANK={"train":0,"tune":1,"calibration":2,"test":3}
def week_start(v):
    d=pd.to_datetime(v).dt.normalize()
    return d-pd.to_timedelta(d.dt.dayofweek,unit="D")

def weekly_history(frame, weeks=8, bounds=(2,10), mode="rolling"):
    """Only fully completed prior weeks; no current OT, current week or future labels.
    Rolling permits earlier confirmed tune/cal labels for subsequent predictions.
    Test outcomes never enter history. Frozen excludes same-split evaluation labels.
    Input must use the purged chronological manifest; all categories contribute.
    """
    if weeks<1 or mode not in ("rolling","frozen","train_only"):raise ValueError("Invalid history options")
    d=frame.reset_index(drop=True).copy()
    d["rank"]=d.split.map(RANK)
    if d["rank"].isna().any():raise ValueError("Remove purged rows first")
    d["qweek"]=week_start(d.query_day);d["fweek"]=week_start(d.group_finish)
    if not (d.group_finish.ge(d.query_day).all() and d.query_day.notna().all()):
        raise ValueError("Invalid history chronology")
    d["category"]=classes(d.actual_work_h,bounds)
    for k in range(3):d[f"c{k}"]=(d.category==k).astype(float)
    d["division"]=d.division.fillna("").astype(str)
    d["center"]=d.center.fillna("").astype(str)
    features=np.zeros((len(d),weeks,2*len(NAMES)),np.float32)
    # A lookup per allowed source period; use only confirmed groups in the source.
    for rank in range(4):
        ids=np.flatnonzero(d["rank"].to_numpy()==rank)
        if not len(ids):continue
        last=0 if mode=="train_only" else min(rank,2) if mode=="rolling" else max(0,rank-1)
        src=d.loc[d["rank"].le(last)&d["rank"].lt(3)&d.group_finish.notna()]
        for level,keys in enumerate([["division","center"],["division"]]):
            agg=src.groupby(keys+["fweek"],dropna=False).agg(
                operations=("actual_work_h","size"),orders=("group","nunique"),
                mean_work=("actual_work_h","mean"),median_work=("actual_work_h","median"),
                short=("c0","mean"),medium=("c1","mean"),long=("c2","mean"),
                mean_team=("team_size","mean"))
            v=np.column_stack([np.log1p(agg.operations),np.log1p(agg.orders),
                np.log1p(agg.mean_work),np.log1p(agg.median_work),
                agg.short,agg.medium,agg.long,np.log1p(agg.operations/agg.orders),
                np.log1p(agg.mean_team),np.ones(len(agg))]).astype(np.float32)
            lookup=pd.DataFrame(v,index=agg.index)
            q=d.iloc[ids]
            start=level*len(NAMES)
            for j in range(weeks):
                # Week timestamps are Mondays, so previous weeks strictly precede query day.
                w=q.qweek-pd.Timedelta(weeks=weeks-j)
                ix=pd.MultiIndex.from_arrays([q[k].to_numpy() for k in keys]+[w.to_numpy()],names=agg.index.names)
                features[ids,j,start:start+len(NAMES)]=lookup.reindex(ix).fillna(0).to_numpy(np.float32)
    if not np.isfinite(features).all():raise ValueError("Nonfinite history")
    return features

class HistoryScaler:
    """Fit exclusively on training histories. Missing weeks stay zero, with mask."""
    def fit(self,x):
        self.mean=np.zeros((2,len(NAMES)-1),np.float32)
        self.scale=np.ones_like(self.mean)
        for k in range(2):
            block=x[:,:,k*len(NAMES):(k+1)*len(NAMES)]
            vals=block[:,:,:-1][block[:,:,-1]>0]
            if len(vals):
                self.mean[k]=vals.mean(0)
                self.scale[k]=np.maximum(vals.std(0),.001)
        return self
    def transform(self,x):
        x=x.copy()
        for k in range(2):
            block=x[:,:,k*len(NAMES):(k+1)*len(NAMES)]
            mask=block[:,:,-1:]>0
            block[:,:,:-1]=np.where(mask,np.clip((block[:,:,:-1]-self.mean[k])/self.scale[k],-10,10),0)
        return x
