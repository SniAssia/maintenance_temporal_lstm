"""Pre-outcome features only; technical dictionary is deliberately conservative."""
import re, unicodedata
import numpy as np
import pandas as pd
from contextual import clean_text, contextual_texts, embeddings, TIME, CLOCK
from sap import string, norm
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass

ACTIONS={"replacement":r"remplac|chang|depos|pose", "inspection":r"inspect|ronde|diagnostic|verifi|control",
"cleaning":r"nettoy|lavage|soufflag", "repair":r"repar|remise en etat|recondition",
"lubrication":r"graiss|lubrif", "dismantling":r"demont|depose", "assembly":r"montage|assembl",
"adjustment":r"reglag|align|calibr", "welding":r"soud", "testing":r"essai|test"}
COMPONENTS={"motor":r"moteur", "pump":r"pompe", "bearing":r"roulement|palier", "conveyor":r"convoyeur|bande transporteuse",
"valve":r"vanne|clapet|soupape", "gearbox":r"reducteur|engrenage", "belt":r"courroie|bande", "filter":r"filtre",
"cylinder":r"verin", "sensor":r"capteur|sonde", "cable":r"cable", "pipe":r"tuyau|tuyauterie|conduit",
"fan":r"ventilateur", "compressor":r"compresseur", "roller":r"rouleau|galet", "seal":r"joint|garniture",
"electrical":r"disjoncteur|contacteur|armoire", "shaft":r"arbre", "crusher":r"broyeur|concasseur"}
CAT=["division","center","priority","order_type","control_key","work_type","ot_type","main_center"]
def raw_text(v):
    return unicodedata.normalize("NFKD",str(v)).encode("ascii","ignore").decode().lower()
def technical(d):
    out={}
    for field in ("description","ot_description"):
        vals=string(d[field]).map(lambda x: TIME.sub(" ",CLOCK.sub(" ",raw_text(x))))
        for prefix,patterns in [("action",ACTIONS),("component",COMPONENTS)]:
            for key,pat in patterns.items():
                out[f"{field}_{prefix}_{key}"]=vals.str.contains(pat,regex=True).astype(float)
        # Only explicitly marked component counts, not arbitrary IDs/numbers.
        quantity=vals.str.extract(r"\b(\d+(?:[.,]\d+)?)\s*(?:x\s*)?(?:roulements?|moteurs?|pompes?|vannes?|rouleaux|galets?|filtres?|courroies?|pieces?|unites?)\b",expand=False)
        out[field+"_quantity"]=pd.to_numeric(quantity.str.replace(",",".",regex=False),errors="coerce")
        for unit,pat in {"mm":r"mm","cm":r"cm","kw":r"kw","bar":r"bar","kg":r"kg"}.items():
            v=vals.str.extract(r"\b(\d+(?:[.,]\d+)?)\s*"+pat+r"\b",expand=False)
            out[field+"_"+unit]=pd.to_numeric(v.str.replace(",",".",regex=False),errors="coerce")
        out[field+"_length"]=vals.str.len().astype(float)
        out[field+"_missing"]=vals.str.strip().eq("").astype(float)
    return pd.DataFrame(out,index=d.index)
def structured(d, use_technical=True):
    c=pd.DataFrame({k:string(d[k]).replace("","__MISSING__") for k in CAT},index=d.index)
    # Coarse hierarchy only; avoid exact equipment/description identifiers.
    loc=string(d.location).str.split("-")
    c["location_level2"]=loc.str[:2].str.join("-").replace("","__MISSING__")
    c["location_level3"]=loc.str[:3].str.join("-").replace("","__MISSING__")
    n=pd.DataFrame({"team_size":pd.to_numeric(d.team_size,errors="coerce"),
                    "location_depth":loc.str.len().astype(float)},index=d.index)
    if use_technical: n=pd.concat([n,technical(d)],axis=1)
    return c,n
def channels(d,mode):
    if mode=="description": return {"description":contextual_texts(d,"description")}
    if mode=="context": return {"context":contextual_texts(d,"context")}
    if mode=="separate":
        return {"description":contextual_texts(d,"description"),
                "order":string(d.ot_description).map(clean_text).replace("","__missing__"),
                "technical_context": ("poste technique: "+string(d.location).map(norm).replace("","inconnu")
                   +" | centre: "+string(d.center).map(norm).replace("","inconnu")
                   +" | type ordre: "+string(d.order_type).map(norm).replace("","inconnu")
                   +" | activite: "+string(d.work_type).map(norm).replace("","inconnu"))}
    raise ValueError(mode)
class Tabular:
    def fit(self,c,n,train):
        self.maps={}
        for col in c:
            counts=c.loc[train,col].value_counts()
            self.maps[col]={str(k):i+1 for i,k in enumerate(sorted(counts[counts>=2].index))}
        self.columns=list(n.columns)
        q=n.loc[train].replace([np.inf,-np.inf],np.nan)
        self.medians=q.median().fillna(0)
        self.scaler=StandardScaler().fit(q.fillna(self.medians))
        return self
    def transform(self,c,n):
        cats=np.column_stack([c[k].map(v).fillna(0).to_numpy(np.int64) for k,v in self.maps.items()])
        q=n[self.columns].replace([np.inf,-np.inf],np.nan)
        numbers=np.concatenate([np.clip(self.scaler.transform(q.fillna(self.medians)),-10,10),q.isna().to_numpy()],axis=1).astype(np.float32)
        return cats,numbers
    @property
    def sizes(self): return [len(v)+1 for v in self.maps.values()]
def novelty(d,train):
    out={}
    cols={"description":["description"],"installation":["location"],
          "combination":["description","ot_description","location","center","order_type","work_type","team_size"]}
    for name,cs in cols.items():
        vals=d[cs].astype(str).apply(lambda x:x.map(norm))
        if name in ("description","combination"):
            for c in set(cs)&{"description","ot_description"}: vals[c]=string(d[c]).map(clean_text)
        # tuple equality avoids hash collisions and missing descriptions counted separately
        keys=list(vals.itertuples(index=False,name=None))
        seen={keys[i] for i in train}
        out["unseen_"+name]=np.array([k not in seen for k in keys])
    out["unseen_both"]=out["unseen_description"]&out["unseen_installation"]
    return out
