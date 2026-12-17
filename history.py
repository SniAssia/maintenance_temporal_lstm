"""Past completed OT statistics. Query time is OT creation day (conservative proxy)."""
import numpy as np
import pandas as pd
from sap import string, norm

KEYS={
 "location_text":["division","center","exact_text","location","team"],
 "prefix_signature":["division","center","description_signature","installation_prefix","team"],
 "center_text":["division","center","exact_text","team"],
 "center_signature":["division","center","description_signature","team"],
 "center_team":["division","center","team"],
 "site_type":["division","order_type","work_type"],
}
def keyframe(d,x):
    k=x.copy()
    k["exact_text"]=string(d.description).map(norm)
    k["location"]=string(d.location)
    k["team"]=d.team_size.fillna(-1).astype(str)
    return k
def make_key(k,cols):
    return k[cols].astype(str).agg("\x1f".join,axis=1)
def build_history(d,x,train_idx,out):
    k=keyframe(d,x)
    ref=d.index.isin(train_idx)
    tables={}
    for name,cols in KEYS.items():
        r=pd.DataFrame({"key":make_key(k,cols),"group":d.group,"available":d.group_finish,"y":d.actual_work_h}).loc[ref]
        r=r.dropna(subset=["available"]).groupby(["key","group"],as_index=False).agg(available=("available","max"),y=("y","median")).sort_values(["available","key","group"]).reset_index(drop=True)
        g=r.groupby("key",sort=False).y
        r["count"]=g.cumcount()+1
        r["median"]=g.expanding().median().reset_index(level=0,drop=True).reindex(r.index)
        r["mean"]=g.cumsum()/r["count"]
        r["recent"]=g.transform(lambda v:v.ewm(span=10,adjust=False).mean())
        tables[name]=r[["key","available","count","median","mean","recent"]]
        tables[name].to_pickle(out/f"history_{name}.pkl")
    return tables
def apply_history(d,x,tables):
    k=keyframe(d,x); h=pd.DataFrame(index=d.index)
    for name,cols in KEYS.items():
        q=pd.DataFrame({"key":make_key(k,cols),"asof":d.query_day,"ix":d.index},index=d.index).dropna(subset=["asof"]).sort_values("asof")
        t=tables[name]
        j=pd.merge_asof(q,t,left_on="asof",right_on="available",by="key",direction="backward",allow_exact_matches=False).set_index("ix")
        assert (j.loc[j.available.notna(),"available"]<j.loc[j.available.notna(),"asof"]).all()
        h[name+"_count"]=j["count"].reindex(h.index).fillna(0)
        for stat in ["median","mean","recent"]:
            h[name+"_"+stat]=j[stat].reindex(h.index)
        h[name+"_age_days"]=(j["asof"]-j["available"]).dt.days.reindex(h.index)
    return h
def reference_prediction(h):
    """Strong references only, at least 3 distinct OTs. No global fallback masquerading as evidence."""
    p=pd.Series(np.nan,index=h.index)
    for n in ["location_text","prefix_signature","center_text","center_signature"]:
        p=p.fillna(h[n+"_median"].where(h[n+"_count"].ge(3)))
    return p
