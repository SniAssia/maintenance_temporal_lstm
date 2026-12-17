"""Independent workload specialists with optional weekly LSTM context."""
import argparse, copy, json, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset,DataLoader,Subset
from sklearn.metrics import classification_report,confusion_matrix,f1_score,log_loss,average_precision_score
import joblib
from sap import load,dump_json
from dataset import annotate,eligible,partition
from train_native import read_cache,DEFAULT_CUTOFFS
from contextual import embeddings
from expert_features import structured,channels,Tabular,novelty
from experts import classes,BalancedBatches
from evaluation import metrics,selection
from train_experts import group_rows
from temporal_features import weekly_history,HistoryScaler,NAMES
from temporal_models import TemporalModel,hours

def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)

def predict(model,ds,ids,batch):
    model.eval();out=[]
    with torch.no_grad():
        for data in DataLoader(Subset(ds,ids.tolist()),batch_size=batch):
            out.append(model(*data[:-2]).numpy())
    return np.concatenate(out)

def ordinal_logits(raw):
    # Two ordered threshold logits: P(Y>0) >= P(Y>1).
    return torch.stack([raw[:,0],raw[:,0]-F.softplus(raw[:,1])],dim=1)

def probabilities(logits,prior,sampled):
    if logits.shape[1]==2:
        q=torch.sigmoid(ordinal_logits(torch.as_tensor(logits))).numpy()
        logits=np.log(np.maximum(np.column_stack([1-q[:,0],q[:,0]-q[:,1],q[:,1]]),1e-12))
    # Undo artificial class prevalence; not a correction for actual temporal drift.
    l=logits+np.log(np.maximum(prior,1e-12)/np.maximum(sampled,1e-12))
    l=l-l.max(axis=1,keepdims=True);p=np.exp(l);return p/p.sum(axis=1,keepdims=True)

def as_hours(raw,category,bounds):
    return hours(torch.as_tensor(raw),category,bounds).numpy()

def fit(model,ds,tr,va,y,labels,a,mode,name,prior,category=None,init=None):
    seed(a.seed)
    classifier=name=="classifier"
    if init is not None:model.load_state_dict(init)
    freeze=a.freeze_epochs if init is not None else 0
    model.freeze(freeze>0)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.specialist_lr if init is not None else a.lr,weight_decay=a.weight_decay)
    trainset=Subset(ds,tr.tolist())
    if classifier and a.balance_strength>0:
        sampler=BalancedBatches(labels[tr],a.batch_size,a.balance_strength,a.seed)
        loader=DataLoader(trainset,batch_sampler=sampler)
        sampled=sampler.counts/sampler.counts.sum()
        print(mode,name,"batch counts",sampler.counts.tolist(),flush=True)
    else:
        loader=DataLoader(trainset,batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
        sampled=prior.copy()
    best=None;best_score=float("inf");bad=0;trace=[]
    epochs=a.classifier_epochs if classifier else a.pretrain_epochs if category is None else a.epochs
    for ep in range(epochs):
        if freeze and ep==freeze:model.freeze(False);bad=0
        model.train()
        if ep<freeze:model.freeze_eval()
        total=0.;n=0
        for batch in loader:
            *inputs,yy,cc=batch
            optimizer.zero_grad(set_to_none=True)
            pred=model(*inputs)
            if classifier and getattr(a,"classifier_loss","multiclass")=="ordinal":
                targets=torch.stack([(cc>0).float(),(cc>1).float()],dim=1)
                loss=F.binary_cross_entropy_with_logits(ordinal_logits(pred),targets)
            else:loss=F.cross_entropy(pred,cc) if classifier else F.smooth_l1_loss(pred,torch.log1p(yy),beta=.5)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step();total+=loss.item()*len(yy);n+=len(yy)
        raw=predict(model,ds,va,a.batch_size)
        if classifier:
            p=probabilities(raw,prior,sampled)
            f1=f1_score(labels[va],p.argmax(1),labels=[0,1,2],average="macro",zero_division=0)
            value=1-f1;metric="1_minus_macro_f1"
        elif category is None:
            value=selection(y[va],as_hours(raw,None,a.bounds))["score"];metric="balanced_wape"
        else:
            value=metrics(y[va],as_hours(raw,category,a.bounds))["mae"];metric="category_mae_h"
        trace.append(dict(arm=mode,model=name,epoch=ep+1,loss=total/n,tune_metric=metric,tune_value=value))
        print(f"{mode}/{name} epoch {ep+1}/{epochs} loss={total/n:.4f} {metric}={value:.4f}",flush=True)
        if value<best_score-1e-7:
            best_score=value;best=copy.deepcopy(model.state_dict());bad=0
        else:bad+=1
        if ep>=freeze and bad>=a.patience:break
    model.load_state_dict(best);model.freeze(False)
    return best,sampled,trace

def run(a):
    start=time.perf_counter();out=a.output
    if out.exists() and any(out.iterdir()):raise ValueError("Choose an empty output directory")
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(a.threads);seed(a.seed)
    d=annotate(read_cache(a.cache) if a.cache else load(a.data,out))
    h,audit=eligible(d);h,cutoffs=partition(h,a.cutoffs)
    pd.DataFrame(audit).to_csv(out/"filter_audit.csv",index=False)
    h=h[h.split.ne("purged")].copy()
    if a.split_manifest:
        # Freeze the retrospective cohort. Original chronological test is NEVER used.
        h=h[h.split.isin(["train","tune","calibration"])].copy()
        m=pd.read_csv(a.split_manifest,dtype={"row_id":str,"group":str})
        if not m.row_id.is_unique or set(m.row_id)!=set(h.row_id):
            raise ValueError("Manifest IDs do not match the original eligible pre-test cohort. Use the same data/cache and original cutoffs.")
        m=m.set_index("row_id").reindex(h.row_id)
        if not np.array_equal(m.group.to_numpy(),h.group.to_numpy()):raise ValueError("Manifest group mismatch")
        if not m.split.isin(["train","tune","calibration","test"]).all():raise ValueError("Invalid manifest split")
        h["split"]=m.split.to_numpy()
        if h.groupby("group").split.nunique().max()!=1:raise ValueError("OT leakage between partitions")
        a.history_mode="train_only"
    h=h.sort_values(["query_day","row_id"]).reset_index(drop=True)
    tr,va,cal,te=[np.flatnonzero(h.split.eq(s)) for s in ("train","tune","calibration","test")]
    y=h.actual_work_h.to_numpy(np.float32);labels=classes(y,a.bounds)
    counts=np.bincount(labels[tr],minlength=3);prior=counts/counts.sum()
    tune_counts=np.bincount(labels[va],minlength=3)
    if counts.min()<a.min_class_rows or tune_counts.min()<1:raise ValueError(f"Insufficient class support: train {counts}, tune {tune_counts}")
    print("Training class counts",counts.tolist(),"tune",tune_counts.tolist(),"splits",h.split.value_counts().to_dict(),flush=True)
    manifest=h[["row_id","group","division","center","query_day","group_finish","split","actual_work_h"]].copy()
    manifest["class"]=labels;nov=novelty(h,tr)
    for k,v in nov.items():manifest[k]=v
    manifest.to_csv(out/"split_manifest.csv.gz",index=False)
    manifest.groupby(["split","class"]).actual_work_h.agg(["size","min","median","mean","max"]).to_csv(out/"class_distribution.csv")
    hist=weekly_history(h,a.weeks,a.bounds,a.history_mode)
    cover=[]
    for split,ids in (("train",tr),("tune",va),("calibration",cal),("test",te)):
        for level,name in enumerate(("center","division")):
            m=hist[ids,:,(level+1)*len(NAMES)-1]>0
            cover.append(dict(split=split,level=name,rows=len(ids),any_history=m.any(1).mean(),mean_observed_weeks=m.sum(1).mean()))
    pd.DataFrame(cover).to_csv(out/"history_coverage.csv",index=False)
    hs=HistoryScaler().fit(hist[tr]);hist=hs.transform(hist)
    joblib.dump(hs,out/"history_scaler.joblib")
    cats,nums=structured(h,True);prep=Tabular().fit(cats,nums,tr);c,n=prep.transform(cats,nums)
    joblib.dump(prep,out/"preprocessing.joblib")
    sem=[];embmeta={}
    for k,text in channels(h,"separate").items():
        v,m=embeddings(text.iloc[tr],text,k,a.encoder,a.threads,a.embedding_cache,out,a.dimensions)
        sem.append(v);embmeta[k]=m
    ds=TensorDataset(torch.from_numpy(c),torch.from_numpy(n),torch.from_numpy(hist),
        *[torch.from_numpy(v) for v in sem],torch.from_numpy(y),torch.from_numpy(labels))
    config=dict(sizes=prep.sizes,numeric_dim=n.shape[1],semantic_dims=[v.shape[1] for v in sem],
        weeks=a.weeks,history_dim=hist.shape[-1],dropout=a.dropout,hidden=a.hidden)
    if a.classifier_only:
        return classifier_experiment(a,ds,config,labels,prior,manifest,tr,va,cal,te)
    trace=[];models={};choices=[]
    names=("short","medium","long")
    for mode in a.arms:
        cfg={**config,"mode":mode}
        seed(a.seed);g=TemporalModel(**cfg)
        state,_,logs=fit(g,ds,tr,va,y,labels,a,mode,"global",prior)
        trace+=logs
        torch.save({"state_dict":state,"config":cfg,"task":"regression","bounds":a.bounds},out/f"{mode}_global.pt")
        specialists=[]
        for k,name in enumerate(names):
            m=TemporalModel(**cfg)
            st,_,logs=fit(m,ds,tr[labels[tr]==k],va[labels[va]==k],y,labels,a,mode,name,prior,k,state)
            trace+=logs;specialists.append(m)
            torch.save({"state_dict":st,"config":cfg,"task":"regression","category":k,"bounds":a.bounds},out/f"{mode}_{name}.pt")
        seed(a.seed);gate=TemporalModel(**cfg,task="classifier")
        if a.classifier_loss=="ordinal":gate.head=torch.nn.Linear(64,2)
        gs,sampled,logs=fit(gate,ds,tr,va,y,labels,a,mode,"classifier",prior)
        trace+=logs
        torch.save({"state_dict":gs,"config":cfg,"task":"classifier","classifier_loss":a.classifier_loss,"prior":prior.tolist(),"sampled":sampled.tolist(),"bounds":a.bounds},out/f"{mode}_classifier.pt")
        models[mode]=(g,specialists,gate,sampled)
        pred,_,_=infer(models[mode],ds,va,labels,a,prior)
        for method in ("global","hard","soft"):
            choices.append(dict(arm=mode,method=method,**selection(y[va],pred[method])))
        pd.DataFrame(trace).to_csv(out/"training_curves.csv",index=False)
        pd.DataFrame(choices).to_csv(out/"selection.csv",index=False)
    selected=min(choices,key=lambda r:r["score"])
    rows=[];class_rows=[];conf=[]
    splits=[("tune",va),("calibration",cal)]
    if a.evaluate_test:splits.append(("test",te))
    for split,ids in splits:
        for mode,model in models.items():
            if split=="test" and mode!=selected["arm"]:continue
            preds,p,heads=infer(model,ds,ids,labels,a,prior)
            tab=manifest.iloc[ids].copy()
            for method,pred in preds.items():
                # No retrospective oracle or alternate-route test evaluation by default.
                if split=="test" and method!=selected["method"]:continue
                rows+=group_rows(h,ids,y,pred,nov,labels,mode,split,method)
                tab[method+"_h"]=pred
            if split!="test" or selected["method"]!="global":
                cc=p.argmax(1);rep=classification_report(labels[ids],cc,labels=[0,1,2],output_dict=True,zero_division=0)
                for k,name in enumerate(names):
                    class_rows.append(dict(arm=mode,split=split,category=name,**rep[str(k)],
                        average_precision=average_precision_score(labels[ids]==k,p[:,k]) if np.any(labels[ids]==k) else None,
                        log_loss=log_loss(labels[ids],p,labels=[0,1,2])))
                    tab[name+"_probability"]=p[:,k];tab[name+"_expert_h"]=heads[:,k]
                for i,r in enumerate(confusion_matrix(labels[ids],cc,labels=[0,1,2])):
                    for j,v in enumerate(r):conf.append(dict(arm=mode,split=split,actual=i,predicted=j,n=int(v)))
                tab["predicted_class"]=cc
            tab.to_csv(out/f"{mode}_{split}_predictions.csv.gz",index=False)
        base=np.full(len(ids),np.median(y[tr]))
        rows+=group_rows(h,ids,y,base,nov,labels,"global_median",split,"median")
        if split!="test":
            med=np.array([np.median(y[tr][labels[tr]==k]) for k in range(3)])
            rows+=group_rows(h,ids,y,med[labels[ids]],nov,labels,"category_median_oracle",split,"oracle")
    ev=pd.DataFrame(rows);ev.to_csv(out/"evaluation.csv",index=False)
    for typ,file in [("all","comparison.csv"),("class","metrics_by_class.csv"),("workload","metrics_by_workload.csv"),
                     ("division","metrics_by_division.csv"),("novelty","metrics_by_novelty.csv"),("novelty_long","metrics_unseen_long.csv")]:
        ev.loc[ev.group_type.eq(typ)].to_csv(out/file,index=False)
    pd.DataFrame(class_rows).to_csv(out/"classification.csv",index=False)
    pd.DataFrame(conf).to_csv(out/"confusion.csv",index=False)
    dump_json(out/"summary.json",dict(selected=selected,cutoffs=cutoffs,training_class_counts=counts.tolist(),
        history_mode=a.history_mode,history_weeks=a.weeks,history_names=list(NAMES),config=config,embedding=embmeta,
        parameters=vars(a),test_evaluated=a.evaluate_test,seconds=time.perf_counter()-start,
        limitations=["Group actual finish proxies label availability; validate SAP confirmation timestamps.",
          "Completed eligible groups only; purged/unconfirmed rows excluded. No test targets in history.",
          "Rolling uses prior completed weeks within tune/calibration; frozen excludes same evaluation period; train_only excludes every held-out label from all histories.",
          "With split_manifest this is retrospective interpolation, not future forecasting; original chronological test excluded.",
          "No new current-OT structure from retrospective snapshots; historical ops/order counts use eligible rows.",
          "No explicit temporal fine-tuning stage: LSTM context is learned in global and specialist training.",
          "Static and temporal features assume snapshot fields available when OT created.",
          "No guaranteed correction of drift; all previous cutoffs are exploratory."]))
    print("Selected on tune:",selected["arm"],selected["method"],flush=True)
    print(ev.query("group_type=='all'")[["arm","split","method","n","mae","wape_pct"]].to_string(index=False))

def classifier_experiment(a,ds,config,labels,prior,manifest,tr,va,cal,te):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    variants={"natural":(0.,"multiclass"),"mild":(.25,"multiclass"),"balanced":(.5,"multiclass"),
              "ordinal_natural":(0.,"ordinal"),"ordinal_balanced":(.5,"ordinal")}
    results=[];details=[];conf=[];trace=[];models={};choices=[];subgroups=[]
    names=["short","medium","long"]
    def evaluate(key,gate,sampled,split,ids):
        p=probabilities(predict(gate,ds,ids,a.batch_size),prior,sampled);cc=p.argmax(1);actual=labels[ids]
        rep=classification_report(actual,cc,labels=[0,1,2],output_dict=True,zero_division=0)
        cm=confusion_matrix(actual,cc,labels=[0,1,2]);
        results.append(dict(arm=key,split=split,n=len(ids),accuracy=accuracy_score(actual,cc),macro_f1=f1_score(actual,cc,labels=[0,1,2],average="macro",zero_division=0),balanced_accuracy=balanced_accuracy_score(actual,cc),ordinal_error=np.mean(abs(actual-cc)),short_to_medium=int(cm[0,1]),short_to_long=int(cm[0,2]),long_to_short=int(cm[2,0]),log_loss=log_loss(actual,p,labels=[0,1,2])))
        for k,name in enumerate(names):details.append(dict(arm=key,split=split,category=name,**rep[str(k)]))
        for i,r in enumerate(cm):
            for j,v in enumerate(r):conf.append(dict(arm=key,split=split,actual=i,predicted=j,n=v))
        tab=manifest.iloc[ids].copy();tab["predicted_class"]=cc
        for k,name in enumerate(names):tab[name+"_probability"]=p[:,k]
        for field in ("division","center","unseen_description","unseen_combination"):
            for group,ix in tab.groupby(field,dropna=False).indices.items():
                true=actual[ix];pred=cc[ix]
                subgroups.append(dict(arm=key,split=split,group_type=field,group=str(group),n=len(ix),accuracy=accuracy_score(true,pred),macro_f1=f1_score(true,pred,labels=[0,1,2],average="macro",zero_division=0),short_n=int((true==0).sum()),medium_n=int((true==1).sum()),long_n=int((true==2).sum()),short_to_medium=int(((true==0)&(pred==1)).sum()),short_to_long=int(((true==0)&(pred==2)).sum())))
        tab.to_csv(a.output/f"{key}_{split}_classifier_predictions.csv.gz",index=False)
        return results[-1]["macro_f1"]
    for mode in a.arms:
        cfg={**config,"mode":mode}
        for variant in a.gate_variants:
            strength,loss=variants[variant];b=copy.copy(a);b.balance_strength=strength;b.classifier_loss=loss
            seed(a.seed);gate=TemporalModel(**cfg,task="classifier")
            if loss=="ordinal":gate.head=torch.nn.Linear(64,2)
            key=f"{mode}_{variant}";state,sampled,logs=fit(gate,ds,tr,va,ds.tensors[-2].numpy(),labels,b,key,"classifier",prior)
            trace+=logs
            torch.save(dict(state_dict=state,config=cfg,task="classifier",classifier_loss=loss,prior=prior.tolist(),sampled=sampled.tolist(),bounds=a.bounds),a.output/f"{key}_classifier.pt")
            score=evaluate(key,gate,sampled,"tune",va);choices.append((score,key));evaluate(key,gate,sampled,"calibration",cal);models[key]=(gate,sampled)
    selected=max(choices)[1]
    if a.evaluate_test:
        gate,sampled=models[selected];evaluate(selected,gate,sampled,"test",te)
    pd.DataFrame(results).to_csv(a.output/"classifier_comparison.csv",index=False)
    pd.DataFrame(subgroups).to_csv(a.output/"classifier_by_group.csv",index=False)
    base=[]
    for split,ids in [("tune",va),("calibration",cal)]+([("test",te)] if a.evaluate_test else []):
        actual=labels[ids];cc=np.full(len(ids),prior.argmax());base.append(dict(split=split,accuracy=accuracy_score(actual,cc),macro_f1=f1_score(actual,cc,labels=[0,1,2],average="macro",zero_division=0)))
    pd.DataFrame(base).to_csv(a.output/"majority_baseline.csv",index=False)
    pd.DataFrame(details).to_csv(a.output/"classification.csv",index=False)
    pd.DataFrame(conf).to_csv(a.output/"confusion.csv",index=False)
    pd.DataFrame(trace).to_csv(a.output/"training_curves.csv",index=False)
    dump_json(a.output/"classifier_summary.json",dict(selected=selected,parameters=vars(a),selection="validation macro F1",test_evaluated=a.evaluate_test))
    print(pd.DataFrame(results).to_string(index=False));print("Selected on tune:",selected)

def infer(bundle,ds,ids,labels,a,prior):
    g,specialists,gate,sampled=bundle
    p=probabilities(predict(gate,ds,ids,a.batch_size),prior,sampled)
    heads=np.column_stack([as_hours(predict(m,ds,ids,a.batch_size),k,a.bounds) for k,m in enumerate(specialists)])
    ii=np.arange(len(ids))
    return dict(global_=as_hours(predict(g,ds,ids,a.batch_size),None,a.bounds),
                hard=heads[ii,p.argmax(1)],soft=(p*heads).sum(1),oracle=heads[ii,labels[ids]]),p,heads

# Python reserves "global" in keyword arguments; expose the conventional output key.
_infer=infer
def infer(*args,**kwargs):
    pred,p,h=_infer(*args,**kwargs);pred["global"]=pred.pop("global_");return pred,p,h

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"));p.add_argument("--cache",type=Path)
    p.add_argument("--output",type=Path,default=Path("results_temporal_lstm"))
    p.add_argument("--embedding-cache",type=Path,default=Path("embedding_cache"))
    p.add_argument("--encoder",choices=["minilm","lsa"],default="minilm")
    p.add_argument("--dimensions",type=int,default=32);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--cutoffs",nargs=3,default=DEFAULT_CUTOFFS);p.add_argument("--bounds",nargs=2,type=float,default=[2,10])
    p.add_argument("--min-class-rows",type=int,default=100);p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--balance-strength",type=float,default=.5)
    p.add_argument("--pretrain-epochs",type=int,default=30);p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--classifier-epochs",type=int,default=30);p.add_argument("--freeze-epochs",type=int,default=3)
    p.add_argument("--patience",type=int,default=6);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--specialist-lr",type=float,default=.0003);p.add_argument("--weight-decay",type=float,default=.0001)
    p.add_argument("--dropout",type=float,default=.15);p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--weeks",type=int,default=8);p.add_argument("--history-mode",choices=["rolling","frozen","train_only"],default="rolling")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--arms",nargs="+",choices=["static","stats","lstm"],default=["lstm"])
    p.add_argument("--split-manifest",type=Path,help="Fixed retrospective group split; forces training-only histories")
    p.add_argument("--classifier-only",action="store_true")
    p.add_argument("--classifier-loss",choices=["multiclass","ordinal"],default="multiclass")
    p.add_argument("--gate-variants",nargs="+",choices=["natural","mild","balanced","ordinal_natural","ordinal_balanced"],default=["natural","mild","balanced","ordinal_natural","ordinal_balanced"])
    p.add_argument("--evaluate-test",action="store_true")
    return p

def main():
    p=parser();a=p.parse_args()
    if not (0<a.bounds[0]<a.bounds[1] and 0<=a.balance_strength<=1 and a.batch_size>=3 and
        min(a.threads,a.pretrain_epochs,a.epochs,a.classifier_epochs,a.patience,a.min_class_rows,a.dimensions,a.weeks,a.hidden)>0
        and 0<=a.freeze_epochs<a.epochs and 0<=a.dropout<1 and min(a.lr,a.specialist_lr)>0 and a.weight_decay>=0):
        p.error("Invalid configuration")
    run(a)
if __name__=="__main__":main()
