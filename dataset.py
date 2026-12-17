"""Independent features and conservative group/time splitting."""
import numpy as np
import pandas as pd
from sap import CAT, features, string, norm
BASE=CAT+["team_size","description_length","description_words","ot_description_length","description_missing","word_replace","word_inspect","word_clean","word_check","word_repair","word_lubricate"]
CATS=CAT+["full_location","exact_description"]
def independent_features(d):
    x=features(d)[BASE].copy()
    x["full_location"]=string(d.location).replace("","__MISSING__")
    x["exact_description"]=string(d.description).map(norm).replace("","__MISSING__")
    return x
def annotate(d):
    d=d.copy().reset_index(drop=True)
    d["query_day"]=d.groupby("group").created.transform("min").dt.normalize()
    d["group_finish"]=d.groupby("group").actual_finish.transform("max").dt.normalize()
    return d
def eligible(d):
    masks={
      "confirmed":d.confirmed,
      "positive_actual_work":d.actual_work_h.gt(0)&np.isfinite(d.actual_work_h),
      "valid_execution_dates":d.actual_start.notna()&d.actual_finish.notna()&d.actual_finish.ge(d.actual_start),
      "known_creation_before_execution":d.query_day.notna()&d.query_day.le(d.actual_start.dt.normalize()),
      "known_completion":d.group_finish.notna(),
      "valid_team":d.team_size.gt(0)&np.isfinite(d.team_size),
    }
    ok=pd.Series(True,index=d.index); audit=[]
    for name,m in masks.items():
        before=int(ok.sum());ok &= m.fillna(False); audit.append(dict(filter=name,before=before,remaining=int(ok.sum()),removed=before-int(ok.sum())))
    return d.loc[ok].copy(),audit
def partition(h,cutoffs=None):
    # Global date boundaries by creation, strict label availability on training/tuning/calibration.
    if cutoffs:
        a,b,c=map(pd.Timestamp,cutoffs)
    else:
        dates=h.query_day.sort_values()
        a,b,c=[dates.iloc[int(len(dates)*q)] for q in (.65,.80,.90)]
    if not a<b<c: raise ValueError("Need three increasing date cutoffs")
    q=h.query_day; f=h.group_finish
    h=h.copy()
    h["split"]=np.select([q.lt(a)&f.lt(a),q.ge(a)&q.lt(b)&f.lt(b),q.ge(b)&q.lt(c)&f.lt(c),q.ge(c)],["train","tune","calibration","test"],default="purged")
    for name in ("train","tune","calibration","test"):
        if (h.split==name).sum()<30: raise ValueError(f"Too few {name} rows; supply --cutoffs YYYY-MM-DD YYYY-MM-DD YYYY-MM-DD")
    assert h.groupby("group").split.nunique().max()==1
    return h,[str(v.date()) for v in (a,b,c)]
