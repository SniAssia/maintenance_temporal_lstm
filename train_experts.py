"""Real-data workload experts: separate embeddings, pretraining and balanced batches."""
import argparse, copy, json, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, log_loss, average_precision_score
from scipy.optimize import minimize_scalar
import joblib
from sap import load,dump_json
from dataset import annotate,eligible,partition
from train_native import read_cache,DEFAULT_CUTOFFS
from contextual import embeddings
from expert_features import structured,channels,Tabular,novelty
from experts import SharedExperts,classes,BalancedBatches,objective,route
from evaluation import metrics,selection,bands,BANDS

ARMS=["global","shared","transfer","balanced","transfer_balanced"]
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
def predict(model,ds,ids,batch):
    model.eval();g=[];l=[];h=[]
    with torch.no_grad():
        for data in DataLoader(torch.utils.data.Subset(ds,ids.tolist()),batch_size=batch):
            a,b,c=model(*data[:-2]);g.append(a.numpy());l.append(b.numpy());h.append(c.numpy())
    return np.concatenate(g),np.concatenate(l),np.concatenate(h)
def score(y,p):return selection(y,p)["score"]
def fit(model,ds,tr,va,y,labels,prior,a,arm,init=None):
    seed(a.seed)
    stage="global" if arm=="global" or arm.startswith("ablation_") else "specialized"
    balanced="balanced" in arm
    if init is not None:model.load_state_dict(init)
    freeze=a.freeze_epochs if init is not None else 0
    model.freeze(bool(freeze))
    optim=torch.optim.AdamW(model.parameters(),lr=a.lr if init is None else a.lr*.5,weight_decay=a.weight_decay)
    trainset=torch.utils.data.Subset(ds,tr.tolist())
    if balanced:
        sampler=BalancedBatches(labels[tr],a.batch_size,a.balance_strength,a.seed)
        loader=DataLoader(trainset,batch_sampler=sampler)
        sampled=sampler.counts/sampler.counts.sum()
        print(arm,"batch counts",sampler.counts.tolist(),flush=True)
    else:
        loader=DataLoader(trainset,batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
        sampled=prior.copy()
    best=None;best_score=float("inf");best_route=None;bad=0;trace=[]
    epochs=a.pretrain_epochs if stage=="global" else a.epochs
    for ep in range(epochs):
        if freeze and ep==freeze:
            model.freeze(False)
            # Give the fine-tuning stage its own patience budget.
            bad=0
        model.train()
        if ep<freeze:
            for mod in model.backbone():mod.eval()
        loss_sum=0.;n=0
        for data in loader:
            *inputs,yy,cc=data
            optim.zero_grad(set_to_none=True)
            g,l,h=model(*inputs)
            loss=objective(g,l,h,yy,cc,stage,a.gate_weight)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optim.step();loss_sum+=loss.item()*len(yy);n+=len(yy)
        g,l,h=predict(model,ds,va,a.batch_size)
        if stage=="global": candidates={"global":np.expm1(np.clip(g,0,20))}
        else:
            _,_,hard,soft=route(l,h,prior,sampled)
            candidates={"hard":hard,"soft":soft}
        vals={k:score(y[va],v) for k,v in candidates.items()}
        chosen=min(vals,key=vals.get);v=vals[chosen]
        trace.append(dict(arm=arm,epoch=ep+1,train_loss=loss_sum/n,selected_route=chosen,score=v,**{k+"_score":s for k,s in vals.items()}))
        if v<best_score-1e-6:
            best_score=v;best=copy.deepcopy(model.state_dict());best_route=chosen;bad=0
        else:bad+=1
        print(f"{arm} epoch {ep+1}/{epochs} loss={loss_sum/n:.4f} tune_score={v:.3f} ({chosen})",flush=True)
        if bad>=a.patience and ep>=freeze:break
    model.load_state_dict(best);model.freeze(False)
    return best,best_route,best_score,sampled,trace

def evaluate(model,ds,ids,y,labels,prior,sampled,temp,stage):
    g,l,h=predict(model,ds,ids,512)
    if stage=="global":return {"global":np.expm1(np.clip(g,0,20))},None,None
    p,hh,hard,soft=route(l,h,prior,sampled,temp)
    return {"hard":hard,"soft":soft,"oracle":hh[np.arange(len(ids)),labels[ids]]},p,hh

def group_rows(d,ids,y,p,nov,labels,arm,split,method):
    local=d.iloc[ids];yy=y[ids]
    groups=[("all","all",np.ones(len(ids),bool))]
    groups += [("workload",str(k),np.asarray(bands(yy))==k) for k in BANDS]
    groups += [("class",name,labels[ids]==k) for k,name in enumerate(["short","medium","long"])]
    groups += [("division",k,local.division.to_numpy()==k) for k in sorted(local.division.unique())]
    for k,mask in nov.items():
        groups += [("novelty",k,mask[ids]),("novelty","not_"+k,~mask[ids])]
        groups += [("novelty_long",k,mask[ids]&(labels[ids]==2))]
    return [dict(arm=arm,split=split,method=method,group_type=t,group=k,**metrics(yy[m],p[m])) for t,k,m in groups if m.any()]

def run(a):
    start=time.perf_counter();out=a.output
    if out.exists() and any(out.iterdir()):raise ValueError("Choose an empty output directory")
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads);seed(a.seed)
    d=annotate(read_cache(a.cache) if a.cache else load(a.data,out))
    h,audit=eligible(d);h,cutoffs=partition(h,a.cutoffs)
    pd.DataFrame(audit).to_csv(out/"filter_audit.csv",index=False)
    h=h[h.split.ne("purged")].sort_values(["query_day","row_id"]).reset_index(drop=True)
    tr,va,cal,te=[np.flatnonzero(h.split.eq(x)) for x in ["train","tune","calibration","test"]]
    y=h.actual_work_h.to_numpy(np.float32);bounds=list(a.bounds)
    # Thresholds derived from training only if explicitly requested.
    if a.adaptive_bounds:
        bounds=np.quantile(y[tr],[.65,.90]).tolist()
        if bounds[0]>=bounds[1]:raise ValueError("Quantile boundaries tied; specify --bounds")
    labels=classes(y,bounds)
    counts=np.bincount(labels[tr],minlength=3);prior=counts/counts.sum()
    if counts.min()<a.min_class_rows:raise ValueError(f"Training class counts {counts}; use broader --bounds or --adaptive-bounds")
    print("Training class counts",counts.tolist(),"bounds",bounds,"splits",h.split.value_counts().to_dict(),flush=True)
    manifest=h[["row_id","group","division","query_day","group_finish","split","actual_work_h"]].copy()
    manifest["class"]=labels;nov=novelty(h,tr)
    for k,v in nov.items():manifest[k]=v
    manifest.to_csv(out/"split_manifest.csv.gz",index=False)
    manifest.groupby(["split","class"]).actual_work_h.agg(["size","min","median","mean","max"]).to_csv(out/"class_distribution.csv")
    # Novelty flags never go into model features.
    cats,nums=structured(h,True);_,plain=structured(h,False)
    nums.describe().T.to_csv(out/"technical_feature_statistics.csv")
    pd.DataFrame({"train_nonmissing_fraction":nums.loc[tr].notna().mean(),
        "train_nonzero_fraction":nums.loc[tr].fillna(0).ne(0).mean()}).to_csv(out/"feature_coverage.csv")
    dump_json(out/"run_config.json",vars(a))
    # Separate, reusable cache channels. No fitting on evaluation data for LSA.
    sem={};embmeta={}
    modes=["separate"]+(["context"] if a.ablations else [])
    for mode in modes:
        for k,text in channels(h,mode).items():
            if k in sem:continue
            v,m=embeddings(text.iloc[tr],text,k,a.encoder,a.threads,a.embedding_cache,out,a.dimensions)
            sem[k]=v;embmeta[k]=m
    def make_data(keys,technical,name):
        numeric=nums if technical else plain
        prep=Tabular().fit(cats,numeric,tr)
        c,n=prep.transform(cats,numeric)
        joblib.dump(prep,out/f"preprocessing_{name}.joblib")
        ds=TensorDataset(torch.from_numpy(c),torch.from_numpy(n),*[torch.from_numpy(sem[k]) for k in keys],torch.from_numpy(y),torch.from_numpy(labels))
        config=dict(sizes=prep.sizes,numeric_dim=n.shape[1],semantic_dims=[sem[k].shape[1] for k in keys],bounds=bounds,dropout=a.dropout)
        return ds,config
    datasets={};configs={}
    datasets["full"],configs["full"]=make_data(["description","order","technical_context"],True,"full")
    variants={"global":"full","shared":"full","transfer":"full","balanced":"full","transfer_balanced":"full"}
    if a.ablations:
        for name,keys,technical in [("description",["description"],False),("context",["context"],False),
                ("separate",["description","order","technical_context"],False),("description_technical",["description"],True)]:
            datasets[name],configs[name]=make_data(keys,technical,name)
            variants["ablation_"+name]=name
    models={};trace=[];choices=[];global_state=None
    for arm,variant in variants.items():
        if arm not in a.arms and not arm.startswith("ablation_"):continue
        ds=datasets[variant];config=configs[variant];seed(a.seed);model=SharedExperts(**config)
        init=global_state if "transfer" in arm else None
        if "transfer" in arm and init is None:raise ValueError("Transfer requires global arm")
        state,method,v,sampled,logs=fit(model,ds,tr,va,y,labels,prior,a,arm,init)
        if arm=="global":global_state=state
        models[arm]=(variant,state,method,sampled)
        torch.save({"state_dict":state,"config":config,"variant":variant,"method":method,
                    "prior":prior.tolist(),"sampled":sampled.tolist(),"encoder":a.encoder},out/f"{arm}.pt")
        trace.extend(logs);choices.append(dict(arm=arm,variant=variant,tune_method=method,tune_score=v))
        pd.DataFrame(trace).to_csv(out/"training_curves.csv",index=False)
        pd.DataFrame(choices).to_csv(out/"selection.csv",index=False)
    selected=min(choices,key=lambda r:r["tune_score"])["arm"]
    # Model and route selected on tune only. Calibrate every gate for descriptive comparison.
    rows=[];class_rows=[];conf=[];calibrations={}
    splits=[("tune",va),("calibration",cal)]
    if a.evaluate_test:splits.append(("test",te))
    for arm,(variant,state,method,sampled) in models.items():
        model=SharedExperts(**configs[variant]);model.load_state_dict(state)
        ds=datasets[variant];stage="global" if method=="global" else "specialized"
        temp=1.
        if stage!="global":
            _,l,hp=predict(model,ds,cal,a.batch_size)
            def nll(logt):
                p,*_=route(l,hp,prior,sampled,np.exp(logt))
                return log_loss(labels[cal],p,labels=[0,1,2])
            temp=float(np.exp(minimize_scalar(nll,bounds=(-2,2),method="bounded").x))
            calibrations[arm]=dict(temperature=temp,uncalibrated_nll=nll(0.),calibrated_nll=nll(np.log(temp)))
        for split,ids in splits:
            if split=="test" and arm!=selected:continue
            # Calibration set scores are in-sample for temperature; tune shown without calibration.
            preds,probs,heads=evaluate(model,ds,ids,y,labels,prior,sampled,1. if split=="tune" else temp,stage)
            table=manifest.iloc[ids].copy()
            for m,p in preds.items():
                rows+=group_rows(h,ids,y,p,nov,labels,arm,split,m);table[m+"_h"]=p
            if probs is not None:
                cc=probs.argmax(1);rep=classification_report(labels[ids],cc,labels=[0,1,2],output_dict=True,zero_division=0)
                for k,name in enumerate(["short","medium","long"]):
                    class_rows.append(dict(arm=arm,split=split,category=name,**rep[str(k)],
                        average_precision=average_precision_score(labels[ids]==k,probs[:,k]) if np.any(labels[ids]==k) else None,
                        log_loss=log_loss(labels[ids],probs,labels=[0,1,2])))
                    table[name+"_probability"]=probs[:,k];table[name+"_expert_h"]=heads[:,k]
                for i,r in enumerate(confusion_matrix(labels[ids],cc,labels=[0,1,2])):
                    for j,n in enumerate(r):conf.append(dict(arm=arm,split=split,actual=i,predicted=j,n=int(n)))
                table["predicted_class"]=cc
            table.to_csv(out/f"{arm}_{split}_predictions.csv.gz",index=False)
        # Save calibration parameters with model metadata separately.
    for split,ids in splits:
        base=np.full(len(ids),np.median(y[tr]))
        rows+=group_rows(h,ids,y,base,nov,labels,"global_median",split,"median")
    if getattr(a,"catboost_control",False):
        from catboost import CatBoostRegressor,Pool
        x=pd.concat([cats,nums],axis=1)
        embcols=[]
        for k in ("description","order","technical_context"):
            col="embedding_"+k;x[col]=list(sem[k]);embcols.append(col)
        def cbpool(ids,with_y=False):
            return Pool(x.iloc[ids],label=np.log1p(y[ids]) if with_y else None,
                cat_features=list(cats.columns),embedding_features=embcols)
        cb=CatBoostRegressor(iterations=a.catboost_iterations,depth=5,learning_rate=.03,
            loss_function="Huber:delta=0.5",eval_metric="MAE",thread_count=a.threads,
            random_seed=a.seed,has_time=True,allow_writing_files=False,verbose=100)
        cb.fit(cbpool(tr,True),eval_set=cbpool(va,True),early_stopping_rounds=100,use_best_model=True)
        cb.save_model(str(out/"catboost_control.cbm"))
        for split,ids in splits:
            pp=np.expm1(np.clip(cb.predict(cbpool(ids)),0,20))
            rows+=group_rows(h,ids,y,pp,nov,labels,"catboost_control",split,"native")
            tab=manifest.iloc[ids].copy();tab["predicted_work_h"]=pp
            tab.to_csv(out/f"catboost_control_{split}_predictions.csv.gz",index=False)
    if a.reference:
        ref=pd.read_csv(a.reference,dtype={"row_id":str})
        if ref.row_id.duplicated().any():raise ValueError("Reference row_ids not unique")
        for split,ids in splits:
            p=h.iloc[ids].row_id.astype(str).map(ref.set_index("row_id").predicted_work_h).to_numpy(float)
            ok=np.isfinite(p)
            if "actual_work_h" in ref:
                yy=h.iloc[ids].row_id.astype(str).map(ref.set_index("row_id").actual_work_h).to_numpy(float)
                if not np.allclose(y[ids][ok],yy[ok],rtol=1e-5):raise ValueError("Reference target mismatch")
            if ok.any():
                rows+=group_rows(h,ids[ok],y,p[ok],nov,labels,"external_reference",split,"previous_model")
                # Same matched subset for the selected model, for fair comparison.
                variant,state,method,sampled=models[selected]
                m=SharedExperts(**configs[variant]);m.load_state_dict(state)
                pr,_,_=evaluate(m,datasets[variant],ids[ok],y,labels,prior,sampled,
                    1. if split=="tune" else calibrations.get(selected,{}).get("temperature",1.),
                    "global" if method=="global" else "specialized")
                rows+=group_rows(h,ids[ok],y,pr[method],nov,labels,selected+"_matched_reference",split,method)
    ev=pd.DataFrame(rows)
    ev.to_csv(out/"evaluation.csv",index=False)
    for typ,filename in [("all","comparison.csv"),("class","metrics_by_class.csv"),("workload","metrics_by_workload.csv"),
                        ("division","metrics_by_division.csv"),("novelty","metrics_by_novelty.csv"),("novelty_long","metrics_unseen_long.csv")]:
        ev.loc[ev.group_type.eq(typ)].to_csv(out/filename,index=False)
    pd.DataFrame(class_rows).to_csv(out/"classification.csv",index=False)
    pd.DataFrame(conf).to_csv(out/"confusion.csv",index=False)
    dump_json(out/"summary.json",dict(selected=selected,route=models[selected][2],selection=choices,
        class_bounds=bounds,training_class_counts=counts.tolist(),prior=prior.tolist(),cutoffs=cutoffs,
        calibration=calibrations,embedding=embmeta,configs=configs,seed=a.seed,seconds=time.perf_counter()-start,
        test_evaluated=a.evaluate_test,limitations=["Recorded work is not independently verified.",
        "Technical features are conservative French regex rules; absence of a match is not proof of absence.",
        "OT descriptions and operational fields assumed available before execution; verify snapshots.",
        "Balanced sampling repeats real rows; no new long-workload information.",
        "Soft routing averages expert point estimates, not necessarily the conditional median.",
        "Calibration metrics use fitted temperatures; only test is out-of-sample for calibration.",
        "Reused date boundaries are exploratory, not a fresh final holdout."]))
    print("Selected on tune:",selected,models[selected][2],flush=True)
    print(pd.DataFrame(rows).query("group_type=='all'")[["arm","split","method","n","mae","wape_pct"]].to_string(index=False))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"));p.add_argument("--cache",type=Path)
    p.add_argument("--output",type=Path,default=Path("results_shared_experts"))
    p.add_argument("--embedding-cache",type=Path,default=Path("embedding_cache"))
    p.add_argument("--encoder",choices=["minilm","lsa"],default="minilm")
    p.add_argument("--dimensions",type=int,default=32);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--cutoffs",nargs=3,default=DEFAULT_CUTOFFS);p.add_argument("--bounds",nargs=2,type=float,default=[2,10])
    p.add_argument("--adaptive-bounds",action="store_true");p.add_argument("--min-class-rows",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=256);p.add_argument("--balance-strength",type=float,default=.5)
    p.add_argument("--pretrain-epochs",type=int,default=30);p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--freeze-epochs",type=int,default=3);p.add_argument("--patience",type=int,default=6)
    p.add_argument("--lr",type=float,default=.001);p.add_argument("--weight-decay",type=float,default=.0001)
    p.add_argument("--dropout",type=float,default=.15);p.add_argument("--gate-weight",type=float,default=1.)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--ablations",action="store_true");p.add_argument("--evaluate-test",action="store_true")
    p.add_argument("--reference",type=Path,help="Optional prior prediction CSV(.gz), aligned by row_id")
    p.add_argument("--catboost-control",action="store_true",help="Optional same-input native CatBoost comparison")
    p.add_argument("--catboost-iterations",type=int,default=1500)
    a=p.parse_args()
    if not (0<a.bounds[0]<a.bounds[1] and 0<=a.balance_strength<=1 and a.batch_size>=3 and
        min(a.threads,a.pretrain_epochs,a.epochs,a.patience,a.min_class_rows,a.dimensions,a.catboost_iterations)>0 and
        0<=a.freeze_epochs<a.epochs and 0<=a.dropout<1 and a.lr>0 and a.gate_weight>0 and a.weight_decay>=0):
        p.error("Invalid configuration")
    run(a)
if __name__=="__main__":main()
