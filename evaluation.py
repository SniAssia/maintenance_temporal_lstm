"""Unweighted evaluation of real recorded work, with no planned-work comparison."""
import numpy as np
import pandas as pd

BANDS=["<=1h","1-2h","2-5h","5-10h","10-24h",">24h"]
EDGES=[0,1,2,5,10,24,np.inf]

def bands(y):
    return pd.cut(y,EDGES,labels=BANDS,include_lowest=True)

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    if not len(y): return {"n":0}
    if not np.isfinite(y).all() or not np.isfinite(p).all() or (y<=0).any():
        raise ValueError("Evaluation requires finite predictions and positive actual work")
    err=p-y; ae=np.abs(err); ape=ae/y
    sst=np.square(y-y.mean()).sum()
    return dict(n=len(y),mae=float(ae.mean()),rmse=float(np.sqrt(np.square(err).mean())),
        median_ae=float(np.median(ae)),wape_pct=float(100*ae.sum()/y.sum()),
        mape_pct=float(100*ape.mean()),median_ape_pct=float(100*np.median(ape)),
        bias=float(err.mean()),actual_mean=float(y.mean()),predicted_mean=float(p.mean()),
        actual_median=float(np.median(y)),predicted_median=float(np.median(p)),
        actual_total=float(y.sum()),predicted_total=float(p.sum()),
        r2=float(1-np.square(err).sum()/sst) if sst>0 else None,
        within_10_pct=float(100*np.mean(ape<=.1)),
        within_20_pct=float(100*np.mean(ape<=.2)),
        within_30_pct=float(100*np.mean(ape<=.3)),
        within_tolerance_pct=float(100*np.mean(ae<=np.maximum(.25,.2*y))),
        under_pct=float(100*np.mean(err<0)),over_pct=float(100*np.mean(err>0)))

def selection(y,p,macro_weight=.5):
    """Predeclared validation score; percentage units, lower is better."""
    all_m=metrics(y,p); cat=np.asarray(bands(y))
    by=[metrics(np.asarray(y)[cat==b],np.asarray(p)[cat==b])["wape_pct"]
        for b in BANDS if (cat==b).any()]
    macro=float(np.mean(by))
    return dict(score=(1-macro_weight)*all_m["wape_pct"]+macro_weight*macro,
                macro_band_wape_pct=macro,**all_m)

def baseline_predictions(train,fit_train,frame,ref):
    median=float(train.actual_work_h.median())
    fitmedian=float(fit_train.actual_work_h.median())
    division=frame.division.map(train.groupby("division").actual_work_h.median()).fillna(median).to_numpy()
    wc=frame[["division","center"]].merge(
        train.groupby(["division","center"],as_index=False).actual_work_h.agg(["median","size"]).reset_index(drop=True),
        on=["division","center"],how="left",sort=False,validate="many_to_one")
    wc_pred=np.where(wc["size"].fillna(0)>=3,wc["median"],division)
    h=np.asarray(ref,float)
    return dict(global_median=np.full(len(frame),median),fit_window_median=np.full(len(frame),fitmedian),
                division_median=division,center_median=wc_pred,
                history_or_center=np.where(np.isfinite(h),h,wc_pred),historical_median=h)

def prediction_table(frame,p,baselines):
    cols=["row_id","division","ot","operation","center","description","ot_description","location","actual_work_h"]
    result=frame[cols].copy()
    result["predicted_work_h"]=p
    for name,v in baselines.items(): result[name+"_h"]=v
    y=result.actual_work_h
    result["signed_error_h"]=p-y
    result["absolute_error_h"]=result.signed_error_h.abs()
    result["relative_error_pct"]=100*result.absolute_error_h/y
    result["workload_band"]=bands(y)
    result["historical_supported"]=np.isfinite(baselines["historical_median"])
    result["within_tolerance"]=result.absolute_error_h<=np.maximum(.25,.2*y)
    return result

def evaluation_rows(frame,p,baselines,arm,split,macro_weight=.5):
    y=frame.actual_work_h.to_numpy(); cat=np.asarray(bands(y))
    preds={"catboost":p,**baselines}
    groups=[("all","all",np.ones(len(y),bool))]
    groups += [("workload",b,cat==b) for b in BANDS]
    groups += [("division",s,frame.division.to_numpy()==s) for s in sorted(frame.division.unique())]
    hist=np.isfinite(baselines["historical_median"])
    groups += [("historical_support","supported",hist),("historical_support","unsupported",~hist)]
    rows=[]
    for kind,key,mask in groups:
        if not mask.any(): continue
        for method,pp in preds.items():
            pp=np.asarray(pp); valid=mask&np.isfinite(pp)
            if not valid.any(): continue
            r=metrics(y[valid],pp[valid]); base=metrics(y[valid],baselines["global_median"][valid])["mae"]
            rows.append(dict(arm=arm,split=split,group_type=kind,group=key,method=method,
                coverage_pct=float(100*valid.sum()/mask.sum()),baseline_mae=base,
                improvement_vs_global_median_pct=float(100*(1-r["mae"]/base)) if base>0 else None,**r))
    return rows
