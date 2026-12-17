"""Real-only independent workload regression with CatBoost native embedding features.
No GAN, no classifier, no residual correction. SAP estimate is evaluation-only.
"""
import argparse, json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostRegressor, Pool
from sap import load, metrics, dump_json
from dataset import annotate, eligible, partition, independent_features, CATS
from history import build_history, apply_history, reference_prediction
from text_encoder import TextEncoder, texts, MINILM

TARGET="actual_work_h"; EMB="description_embedding"; SEED=42
DEFAULT_CUTOFFS=["2026-06-16","2026-09-02","2026-09-22"]
def read_cache(path):
    # CSV avoids numpy 1/2 pickle incompatibility. Never deserialize untrusted files.
    if str(path).endswith((".csv",".csv.gz")):
        strings=["division","ot","operation","description","location","center","priority","order_type","control_key",
                 "system_status","ot_description","work_type","ot_type","main_center","installation_prefix","group","row_id","ot_match"]
        d=pd.read_csv(path,dtype={c:str for c in strings},keep_default_na=False,low_memory=False)
        for c in strings:
            if c in d:d[c]=d[c].fillna("").astype(str)
        for c in ["created","actual_start","actual_finish"]:
            d[c]=pd.to_datetime(d[c],format="mixed",errors="coerce")
        for c in ["team_size","planned_duration_h","planned_work_h","planned_work_proxy_h","work_baseline_h","actual_work_h","headcount","elapsed_h"]:
            if c in d:d[c]=pd.to_numeric(d[c],errors="coerce")
        for c in ["confirmed","same_day"]:
            if c in d:d[c]=d[c].astype(str).str.lower().eq("true")
        return d
    return pd.read_pickle(path)
def feature_matrices(base,hist,z):
    x=pd.concat([base,hist],axis=1)
    flat=pd.DataFrame(z,index=x.index,columns=[f"emb_{i:03d}" for i in range(z.shape[1])])
    native=x.copy();native[EMB]=list(z.astype(np.float32))
    mats={"plain":base,"history":x,"flattened":pd.concat([x,flat],axis=1),"native":native}
    for name,m in mats.items():
        forbidden={"planned_work_h","planned_duration_h","planned_work_proxy_h","work_baseline_h","planned_work_difference","actual_work_h","elapsed_h","actual_start","actual_finish"}
        assert not forbidden.intersection(m.columns),name
    return mats
def pool(x, y=None, weight=None):
    return Pool(x,label=y,weight=weight,cat_features=[c for c in CATS if c in x],
                embedding_features=[EMB] if EMB in x else [])
def decode(p,transform):
    p=np.asarray(p,dtype=float)
    return np.maximum(0,np.expm1(np.clip(p,-30,20)) if transform=="log" else p)
def encode(y,t):
    return np.log1p(y) if t=="log" else y
def configs(n):
    # Same deterministic parameter candidates for each arm; independent best selection.
    out=[dict(depth=4,lr=.005233466887124181,loss="Huber",delta=.5,transform="log",window=60,half=30,l2=24.503601709602755,random_strength=.8780652527270078),
         dict(depth=6,lr=.03,loss="Huber",delta=1.,transform="raw",window=0,half=90,l2=5.,random_strength=1.),
         dict(depth=5,lr=.03,loss="MAE",delta=1.,transform="log",window=0,half=0,l2=10.,random_strength=1.),
         dict(depth=6,lr=.02,loss="RMSE",delta=1.,transform="log",window=90,half=30,l2=10.,random_strength=.5)]
    rng=np.random.default_rng(SEED)
    while len(out)<n:
        out.append(dict(depth=int(rng.choice([4,5,6,7,8])),lr=float(np.exp(rng.uniform(np.log(.003),np.log(.1)))),
                        loss=str(rng.choice(["MAE","RMSE","Huber"])),delta=float(rng.choice([.25,.5,1.,2.])),
                        transform=str(rng.choice(["raw","log"])),window=int(rng.choice([0,30,60,90,180,365])),
                        half=int(rng.choice([0,30,60,90,180])),l2=float(np.exp(rng.uniform(0,np.log(30)))),
                        random_strength=float(np.exp(rng.uniform(np.log(.05),np.log(3))))))
    return out[:n]
def subset(tr,cfg):
    age=(tr.group_finish.max()-tr.group_finish).dt.days
    mask=age.le(cfg["window"]) if cfg["window"] else pd.Series(True,index=tr.index)
    d=tr.loc[mask].sort_values(["query_day","row_id"])
    if len(d)<30:return None,None
    w=np.maximum(.01,np.exp(-np.log(2)*age.loc[d.index].to_numpy()/cfg["half"])) if cfg["half"] else None
    return d,w
def fit(x,tr,va,cfg,it,pat,threads,full=False):
    d,w=subset(tr,cfg)
    if d is None:raise ValueError("Training window too small")
    t=time.perf_counter();trans=cfg["transform"]
    loss=cfg["loss"] if cfg["loss"]!="Huber" else f"Huber:delta={cfg['delta']}"
    kwargs=dict(iterations=it,depth=cfg["depth"],learning_rate=cfg["lr"],loss_function=loss,eval_metric="MAE",
        l2_leaf_reg=cfg["l2"],random_strength=cfg["random_strength"],random_seed=SEED,
        thread_count=threads,verbose=False,allow_writing_files=False,use_best_model=False,has_time=True,one_hot_max_size=8)
    if not full:kwargs.update(od_type="Iter",od_wait=pat)
    m=CatBoostRegressor(**kwargs)
    p=pool(x.loc[d.index],encode(d[TARGET],trans),w)
    v=pool(x.loc[va.index],encode(va[TARGET],trans))
    m.fit(p,eval_set=v)
    evaluated=m.tree_count_
    # Evaluate checkpoints in original hours, not only log scale.
    choices=[evaluated] if full else sorted(set([1,evaluated,max(1,m.get_best_iteration()+1)]+[k for k in (5,10,25,50,100,200,400,800,1200,1600,2000) if k<=evaluated]))
    score,n=min((metrics(va[TARGET],decode(m.predict(v,ntree_end=k),trans))["mae"],k) for k in choices)
    if n<evaluated:m.shrink(n)
    return m,dict(tune_mae=score,trees_evaluated=evaluated,trees_retained=n,training_rows=len(d),seconds=round(time.perf_counter()-t,2),full_training=full)
def pred(m,x,t):
    return decode(m.predict(pool(x)),t)
def report(d,p,ref):
    y=d[TARGET].to_numpy();p=np.asarray(p);b=d.planned_work_h.to_numpy()
    valid=np.isfinite(b)&(b>0)
    proxy=d.work_baseline_h.to_numpy();vp=np.isfinite(proxy)&(proxy>0)
    supported=np.isfinite(ref)
    r={"n":len(d),"all_actual":metrics(y,p),"raw_sap_n":int(valid.sum()),
       "raw_sap":metrics(y[valid],b[valid]) if valid.any() else None,
       "ai_on_raw_sap":metrics(y[valid],p[valid]) if valid.any() else None,
       "legacy_baseline_n":int(vp.sum()),"legacy_baseline":metrics(y[vp],proxy[vp]) if vp.any() else None,
       "ai_on_legacy_baseline":metrics(y[vp],p[vp]) if vp.any() else None,
       "historical_supported_n":int(supported.sum()),
       "historical_supported":metrics(y[supported],ref[supported]) if supported.any() else None,
       "ai_on_historical_supported":metrics(y[supported],p[supported]) if supported.any() else None}
    both=valid&supported
    r["matched_history_sap_n"]=int(both.sum())
    r["matched_history_sap"]={k:metrics(y[both],v[both]) for k,v in [("sap",b),("history",ref),("ai",p)]} if both.any() else None
    return r
def run(a):
    start=time.perf_counter();out=a.output
    if out.exists() and any(out.iterdir()):raise ValueError("Choose a new empty output directory")
    out.mkdir(parents=True,exist_ok=True)
    d=read_cache(a.cache) if a.cache else load(a.data,out)
    d=annotate(d); h,audit=eligible(d);h,cutoffs=partition(h,a.cutoffs)
    pd.DataFrame(audit).to_csv(out/"filter_audit.csv",index=False)
    h[["row_id","group","division","query_day","group_finish","split"]].to_csv(out/"split_manifest.csv.gz",index=False)
    stats=h.groupby(["division","split"]).actual_work_h.agg(["size","median","mean"])
    stats.to_csv(out/"split_by_division.csv");print("Split cutoffs",cutoffs,"\n",stats,flush=True)
    tr,va,cal,te=[h.loc[h.split.eq(s)].sort_values(["query_day","row_id"]) for s in ("train","tune","calibration","test")]
    # Only known, completed training OTs provide reference targets.
    x=independent_features(d)
    refs=build_history(d,x,tr.index,out);hist=apply_history(d,x,refs);ref=reference_prediction(hist)
    encoder=TextEncoder(a.encoder,a.dimensions,MINILM,a.threads).fit(texts(tr))
    encoder.save(out/"encoder.joblib")
    z=encoder.transform(texts(d))
    if not np.isfinite(z).all():raise ValueError("Non-finite embeddings")
    print("Embedding matrix",z.shape,flush=True)
    mats=feature_matrices(x,hist,z)
    trials=[]; best={};failures=[]
    candidates=configs(a.trials)
    for arm in a.arms:
        print("ARM",arm,"native feature:",EMB in mats[arm],flush=True)
        for i,cfg in enumerate(candidates,1):
            try:m,r=fit(mats[arm],tr,va,cfg,a.iterations,a.patience,a.threads)
            except ValueError as e:
                if str(e)!="Training window too small":raise
                failures.append({"arm":arm,"trial":i,"reason":str(e)});continue
            row={"arm":arm,"trial":i,**cfg,**r};trials.append(row)
            pd.DataFrame(trials).to_csv(out/"trials.csv",index=False)
            print(f"{arm} trial {i}/{a.trials}: MAE={r['tune_mae']:.4f} trees={r['trees_retained']}/{r['trees_evaluated']} ({r['seconds']}s)",flush=True)
            if arm not in best or r["tune_mae"]<best[arm]["tune_mae"]:
                best[arm]={"config":cfg.copy(),**r}
                m.save_model(str(out/f"{arm}.cbm"))
                dump_json(out/"best_by_arm.json",best)
        if arm not in best:raise RuntimeError(f"No successful candidate for {arm}")
        if a.full_iterations:
            m,r=fit(mats[arm],tr,va,best[arm]["config"],a.full_iterations,a.patience,a.threads,full=True)
            print("Full challenger",arm,r,flush=True)
            trials.append({"arm":arm,"trial":"full",**best[arm]["config"],**r})
            pd.DataFrame(trials).to_csv(out/"trials.csv",index=False)
            if r["tune_mae"]<best[arm]["tune_mae"]:
                best[arm]={"config":best[arm]["config"].copy(),**r};m.save_model(str(out/f"{arm}.cbm"))
            dump_json(out/"best_by_arm.json",best)
    selected=min(best,key=lambda k:best[k]["tune_mae"])
    # Model selection frozen before any calibration/test evaluation.
    dump_json(out/"selected_config.json",{"arm":selected,"encoder":a.encoder,"dimensions":int(z.shape[1]),"features":list(mats[selected]),"embedding_features":[EMB] if EMB in mats[selected] else [],**best[selected]})
    comparisons=[]; details={}
    for arm in best:
        m=CatBoostRegressor().load_model(str(out/f"{arm}.cbm"));transform=best[arm]["config"]["transform"]
        details[arm]={}
        for split,frame in [("calibration",cal),("test",te)]:
            p=pred(m,mats[arm].loc[frame.index],transform)
            rr=ref.loc[frame.index].to_numpy()
            r=report(frame,p,rr)
            r["per_division"]={}
            for site,g in frame.groupby("division"):
                ix=frame.index.get_indexer(g.index)
                r["per_division"][site]=report(g,p[ix],rr[ix])
            details[arm][split]=r
            q=frame[["row_id","division","ot","operation",TARGET,"planned_work_h","work_baseline_h"]].copy()
            q["predicted_work_h"]=p;q["historical_median_h"]=rr
            q.to_csv(out/f"{arm}_{split}_predictions.csv.gz",index=False)
            if split=="test":
                comparisons.append({"arm":arm,"selected_by_tune":arm==selected,"tune_mae":best[arm]["tune_mae"],
                    "test_mae":r["all_actual"]["mae"],"test_rmse":r["all_actual"]["rmse"],"test_n":r["n"],
                    "raw_sap_n":r["raw_sap_n"],"raw_sap_mae":r["raw_sap"]["mae"] if r["raw_sap"] else None,
                    "ai_matched_raw_sap_mae":r["ai_on_raw_sap"]["mae"] if r["ai_on_raw_sap"] else None,
                    "legacy_sap_mae":r["legacy_baseline"]["mae"] if r["legacy_baseline"] else None,
                    "ai_matched_legacy_mae":r["ai_on_legacy_baseline"]["mae"] if r["ai_on_legacy_baseline"] else None,
                    "trees":m.tree_count_})
        if arm==selected:
            m.save_model(str(out/"model.cbm"))
            if a.shap_samples:
                sample=te.sample(min(a.shap_samples,len(te)),random_state=SEED)
                try:
                    sh=m.get_feature_importance(pool(mats[arm].loc[sample.index]),type="ShapValues",thread_count=a.threads)
                    pd.Series(np.abs(sh[:,:-1]).mean(axis=0),index=mats[arm].columns,name="mean_abs_shap_raw_output").sort_values(ascending=False).to_csv(out/"shap_importance.csv")
                except Exception as e:
                    print("Optional SHAP failed:",e,flush=True);failures.append({"stage":"shap","reason":str(e)})
    df=pd.DataFrame(comparisons);df.to_csv(out/"comparison.csv",index=False)
    summary={"selected":selected,"best":best,"cutoffs":cutoffs,"split_counts":h.split.value_counts().to_dict(),"source_rows":len(d),
      "target":TARGET,"encoder":a.encoder,"dimensions":int(z.shape[1]),"comparison":comparisons,"metrics":details,
      "versions":{"python":platform.python_version(),"catboost":catboost.__version__,"numpy":np.__version__,"pandas":pd.__version__},
      "seconds":round(time.perf_counter()-start,2),"failures":failures,
      "limitations":["Only real confirmed positive recorded workload is the label, not verified execution duration.",
        "No initial estimate or its arithmetic derivatives in features or eligibility; team size and descriptions may indirectly reflect estimates.",
        "SAP estimates used after prediction only. Legacy baseline includes planned-duration-times-team fallback; raw SAP comparison separately reported.",
        "Native CatBoost KNN target-derived processing is internal: train/test boundaries enforced, but within-training point-in-time neighbor availability is not independently established.",
        "Explicit historical features use earlier completed training OTs only; finish day is a proxy for confirmation availability.",
        "LSA fits train only; MiniLM is frozen. History uses normalized/exact text keys, not semantic retrieval.",
        "Already examined chronological holdout is exploratory; fresh external validation required. No GAN, classifier, automatic SAP or V9 updates."]}
    dump_json(out/"summary.json",summary)
    print(df.to_string(index=False),flush=True)
    print("DONE",json.dumps({"selected":selected,"comparison":comparisons,"seconds":summary["seconds"]},default=str),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"));p.add_argument("--cache",type=Path)
    p.add_argument("--output",type=Path,default=Path("results_native"))
    p.add_argument("--encoder",choices=["lsa","minilm"],default="lsa");p.add_argument("--dimensions",type=int,default=48)
    p.add_argument("--arms",nargs="+",choices=["plain","history","flattened","native"],default=["plain","history","flattened","native"])
    p.add_argument("--trials",type=int,default=12,help="Matched search configurations per arm")
    p.add_argument("--iterations",type=int,default=1500);p.add_argument("--patience",type=int,default=200)
    p.add_argument("--full-iterations",type=int,default=2000);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--cutoffs",nargs=3,default=DEFAULT_CUTOFFS);p.add_argument("--shap-samples",type=int,default=200)
    a=p.parse_args()
    if min(a.trials,a.iterations,a.patience,a.threads,a.dimensions)<=0 or a.full_iterations<0 or a.shap_samples<0:p.error("Invalid configuration")
    if len(set(a.arms))!=len(a.arms):p.error("Duplicate arms")
    run(a)
if __name__=="__main__":main()
