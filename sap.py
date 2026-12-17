"""SAP ingestion, normalization, features, grouped chronological split, and anomaly rules."""
import argparse, json, re, unicodedata, zipfile, io, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostRegressor, Pool
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED=42
DIV=r'\b(?:KS|KL|KM|KD)\d{2}\b'
def norm(x):
    s=unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+',' ',s).strip()
def col(d,*names):
    for n in names:
        if norm(n) in d: return d[norm(n)]
    return pd.Series(np.nan,index=d.index)
def string(s):
    return s.astype('string').fillna('').astype(str).str.strip().str.replace(r'^(\d+)\.0$',r'\1',regex=True)
def ident(s): return string(s).str.upper()
def num(s): return pd.to_numeric(string(s).str.replace(',','.',regex=False).str.replace(' ','',regex=False),errors='coerce')
def hours(v,u):
    factors=ident(u).map({'H':1,'HRE':1,'HR':1,'HOUR':1,'HOURS':1,'MIN':1/60,'MN':1/60,'S':1/3600})
    return num(v)*factors

def _numeric_cells(s):
    return s.map(lambda x: isinstance(x,(int,float,np.number)) and not isinstance(x,(bool,np.bool_)))

def _valid_serials(s, numeric, lower, upper, inclusive='both'):
    # Do not pass missing or invalid serials to pandas' floating-point date conversion.
    n=pd.to_numeric(s.loc[numeric],errors='coerce').astype('float64')
    return n.loc[n.notna() & n.between(lower,upper,inclusive=inclusive)]

def _serial_delta(n):
    # Bounds checked first: convert to integer nanoseconds without NaN sentinels.
    ns=np.rint(n.to_numpy(dtype='float64')*86_400_000_000_000).astype('int64')
    return pd.to_timedelta(ns,unit='ns')

def date(s):
    numeric=_numeric_cells(s)
    a=pd.to_datetime(s.where(~numeric),errors='coerce',dayfirst=True,format='mixed')
    valid=_valid_serials(s,numeric,20000,80000)
    if len(valid):
        a.loc[valid.index]=pd.Timestamp('1899-12-30')+_serial_delta(valid)
    return a.where(a.dt.year.between(1990,2100))

def timestamp(ds,ts):
    d=date(ds).dt.normalize(); raw=string(ts)
    sec=pd.to_timedelta(raw.where(raw.str.match(r'^\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?$')).map(lambda x: x+':00' if isinstance(x,str) and x.count(':')==1 else x),errors='coerce')
    numeric=_numeric_cells(ts)
    valid=_valid_serials(ts,numeric,0,1,inclusive='left')
    if len(valid):
        sec.loc[valid.index]=_serial_delta(valid)
    return d+sec.where(sec<pd.Timedelta(days=1))
def prefix(s): return ident(s).str.split('-').str[:4].str.join('-')
def division(d,label):
    explicit=ident(col(d,'Divis. planification','division','Division de planification'))
    loc=ident(col(d,'Poste technique')).str.extract(r'^((?:KS|KL|KM|KD)\d{2})(?:-|$)',expand=False).fillna('')
    names=set(re.findall(DIV,label.upper().replace('_',' ')))
    fallback=next(iter(names)) if len(names)==1 else ''
    return explicit.where(explicit.str.fullmatch(r'(?:KS|KL|KM|KD)\d{2}'),loc.where(loc.ne(''),fallback))

def sources(root):
    for p in sorted(Path(root).rglob('*')):
        if not p.is_file() or p.name.startswith(('~$','._')): continue
        if p.suffix.lower() in ('.xlsx','.xlsm'):
            yield str(p),p
        elif p.suffix.lower()=='.zip':
            with zipfile.ZipFile(p) as z:
                for name in sorted(z.namelist()):
                    if name.lower().endswith(('.xlsx','.xlsm')) and '__MACOSX' not in name and not Path(name).name.startswith(('~$','._')):
                        yield f'{p}!{name}',io.BytesIO(z.read(name))

def load(root,out):
    tables={k:[] for k in ('operation','order','center')}; audit=[]
    for label,source in sources(root):
        with pd.ExcelFile(source,engine='openpyxl') as book:
            for sheet in book.sheet_names:
                hdr=pd.read_excel(book,sheet_name=sheet,nrows=0); h=set(map(norm,hdr.columns))
                kind='operation' if {'ordre','operation','duree normale'}<=h else 'order' if {'ordre','cree le'}<=h else 'center' if {'code poste travail','nbre de personne'}<=h else None
                if not kind: continue
                d=pd.read_excel(book,sheet_name=sheet,dtype=object); d.columns=list(map(norm,d.columns)); div=division(d,label)
                if kind=='operation':
                    q=pd.DataFrame({'division':div,'ot':ident(col(d,'Ordre')),'operation':ident(col(d,'Opération')).str.zfill(4),'description':string(col(d,'Désignation opération')),'location':ident(col(d,'Poste technique')),'center':ident(col(d,'Poste de travail')),'priority':ident(col(d,'Priorité')),'order_type':ident(col(d,"Type d'ordre")),'control_key':ident(col(d,'Clé de pilotage')),'team_size':num(col(d,'Nombre')),'planned_duration_h':hours(col(d,'Durée normale'),col(d,'U. durée normale')),'planned_work_h':hours(col(d,'Travail'),col(d,'Unité de charge')),'actual_work_h':hours(col(d,'Travail réel'),col(d,'Unité de charge')),'actual_start':timestamp(col(d,"Date de début réelle d'exécution"),col(d,"Heure de début réelle d'exécution")),'actual_finish':timestamp(col(d,"Date de fin réelle d'exécution"),col(d,"Heure de fin réelle d'exécution")),'system_status':ident(col(d,'Statut système'))})
                elif kind=='order':
                    q=pd.DataFrame({'division':div,'ot':ident(col(d,'Ordre')),'ot_description':string(col(d,'Désignation')),'work_type':ident(col(d,'Type de travail')),'ot_type':ident(col(d,"Type d'ordre")),'created':date(col(d,'Créé le')),'main_center':ident(col(d,'Poste travail princ.'))})
                else:
                    q=pd.DataFrame({'division':div,'center':ident(col(d,'code Poste travail')),'headcount':num(col(d,'nbre de personne'))})
                q['source']=label+'#'+sheet; tables[kind].append(q); audit.append({'source':label,'sheet':sheet,'kind':kind,'rows':len(q),'divisions':','.join(sorted(set(div)-{''}))}); print(kind,label,sheet,len(q),flush=True)
    pd.DataFrame(audit).to_csv(out/'source_audit.csv',index=False)
    if not tables['operation']: raise ValueError('No operation workbook with required headers found')
    def dedup(kind,keys):
        if not tables[kind]: return None
        d=pd.concat(tables[kind],ignore_index=True); valid=d[keys].ne('').all(axis=1)&d[keys].notna().all(axis=1)
        if kind=='operation': valid &= d.operation.ne('0000')
        invalid=d.loc[~valid]; invalid.to_csv(out/f'{kind}_invalid_keys.csv',index=False)
        d=d.loc[valid].drop(columns='source').drop_duplicates()
        conflict=d.duplicated(keys,keep=False); d.loc[conflict].to_csv(out/f'{kind}_conflicting_keys.csv',index=False)
        print(kind,'invalid keys',len(invalid),'conflicting rows quarantined',int(conflict.sum()),flush=True)
        return d.loc[~conflict].copy()
    ot=dedup('order',['division','ot']); wc=dedup('center',['division','center'])
    # Planning division is authoritative in OT export; technical location can belong elsewhere.
    # Override only where the OT maps unambiguously to one planning division.
    if ot is not None:
        unique=ot.loc[~ot.ot.duplicated(keep=False)].set_index('ot').division
        for q in tables['operation']:
            mapped=q.ot.map(unique); changed=mapped.notna()&q.division.ne(mapped)
            if changed.any(): print('Planning division reconciled from OT:',int(changed.sum()),flush=True)
            q['division']=mapped.fillna(q.division)
    op=dedup('operation',['division','ot','operation'])
    if ot is not None: op=op.merge(ot,on=['division','ot'],how='left',validate='many_to_one',indicator='ot_match')
    else: op['ot_match']='left_only'
    if wc is not None: op=op.merge(wc,on=['division','center'],how='left',validate='many_to_one')
    for c in ['ot_description','work_type','ot_type','main_center']: 
        if c not in op: op[c]=''
    if 'headcount' not in op: op['headcount']=np.nan
    if 'created' not in op: op['created']=pd.NaT
    op['elapsed_h']=(op.actual_finish-op.actual_start).dt.total_seconds()/3600
    op['confirmed']=op.system_status.str.contains(r'\bCONF\b',regex=True,na=False)&~op.system_status.str.contains(r'\bCSUP\b',regex=True,na=False)
    op['same_day']=op.actual_start.dt.normalize().eq(op.actual_finish.dt.normalize())
    op['installation_prefix']=prefix(op.location)
    op['group']=op.division+'|'+op.ot
    op['planned_work_proxy_h']=op.planned_duration_h*op.team_size
    op['work_baseline_h']=op.planned_work_h.where(op.planned_work_h.gt(0),op.planned_work_proxy_h)
    op['row_id']=op.division+'|'+op.ot+'|'+op.operation
    op.to_pickle(out/'consolidated.pkl'); op.to_csv(out/'consolidated.csv.gz',index=False,compression='gzip')
    return op

CAT=['division','center','priority','order_type','control_key','installation_prefix','work_type','ot_type','main_center','description_signature','ot_signature']
NUM=['planned_duration_h','planned_work_h','team_size','planned_work_proxy_h','description_length','description_words','ot_description_length','description_missing','planned_work_difference','word_replace','word_inspect','word_clean','word_check','word_repair','word_lubricate']
# Headcount intentionally omitted from predictive features: latest snapshot may not reflect historical capacity.
def features(d):
    x=pd.DataFrame(index=d.index)
    for c in CAT[:-2]: x[c]=ident(d[c]).replace('','__MISSING__')
    for source,target in [('description','description_signature'),('ot_description','ot_signature')]:
        x[target]=string(d[source]).map(norm).str.replace(r'\b\d+\b',' NUM ',regex=True).str[:120].replace('','__MISSING__')
    for c in ['planned_duration_h','planned_work_h','team_size','planned_work_proxy_h']: x[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    text=string(d.description).map(norm)
    x['description_length']=text.str.len(); x['description_words']=text.str.split().str.len(); x['ot_description_length']=string(d.ot_description).str.len(); x['description_missing']=text.eq('').astype(int)
    x['planned_work_difference']=x.planned_work_h-x.planned_work_proxy_h
    for k,pattern in {'replace':'remplac|chang','inspect':'inspect|ronde','clean':'nettoy|lavage','check':'control|verifi','repair':'repar|remise','lubricate':'graiss|lubrif'}.items(): x['word_'+k]=text.str.contains(pattern,regex=True).astype(int)
    return x[CAT+NUM]

def split(d):
    # Chronological boundaries based on actual start, groups spanning boundaries excluded.
    starts=d.actual_start.sort_values(); a=starts.iloc[int(.70*len(starts))].normalize(); b=starts.iloc[int(.85*len(starts))].normalize()
    if a>=b: raise ValueError('Insufficient date range for chronological split')
    g=d.groupby('group').agg(lo=('actual_start','min'),hi=('actual_finish','max'))
    g['split']=np.select([g.hi.lt(a),g.lo.ge(a)&g.hi.lt(b),g.lo.ge(b)],['train','validation','test'],default='purged')
    return d.group.map(g.split),str(a.date()),str(b.date())

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'median_ae':float(median_absolute_error(y,p)),'bias':float(np.mean(p-y))}
def dump_json(path,obj): path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str))
def rule_flags(d):
    flags=pd.DataFrame(index=d.index)
    flags['missing_description']=string(d.description).eq('');flags['missing_center']=string(d.center).eq('');flags['missing_location']=string(d.location).eq('');flags['missing_priority']=~string(d.priority).isin(['1','2','3','4']);flags['invalid_duration']=~d.planned_duration_h.gt(0);flags['invalid_team']=~d.team_size.gt(0)|d.team_size.mod(1).ne(0);flags['team_exceeds_nominal']=d.headcount.gt(0)&d.team_size.gt(d.headcount);flags['work_mismatch']=d.planned_work_h.notna()&d.planned_work_proxy_h.notna()&(d.planned_work_h-d.planned_work_proxy_h).abs().gt(np.maximum(.1,.05*d.planned_work_h.abs()));flags['missing_headcount']=~d.headcount.gt(0)
    return flags

def anomaly_matrix(x,maps=None):
    if maps is None: maps={c:x[c].value_counts(normalize=True).to_dict() for c in CAT}
    z=x[NUM].copy().fillna(-1)
    for c in CAT: z[c+'_frequency']=x[c].map(maps[c]).fillna(0)
    return z,maps

def train_anomaly(d,x,out,threads):
    # Fit only on early completed examples; scores are unsupervised, not verified labels.
    h=d.loc[d.confirmed&d.actual_start.notna()&d.actual_finish.notna()&d.elapsed_h.gt(0)].copy();
    if len(h)<100: raise ValueError('Insufficient completed rows for anomaly reference')
    h['split'],c1,c2=split(h)
    ref=h.loc[h.split.eq('train')];
    if len(ref)<20: raise ValueError('Insufficient early reference rows')
    z,maps=anomaly_matrix(x.loc[ref.index]);model=IsolationForest(n_estimators=100,contamination=.02,max_samples=min(2048,len(z)),random_state=SEED,n_jobs=threads).fit(z)
    joblib.dump({'model':model,'maps':maps},out/'anomaly_model.joblib'); return {'reference_rows':len(ref),'cutoffs':[c1,c2],'contamination':.02,'meaning':'ranking, not verified anomaly labels'}

