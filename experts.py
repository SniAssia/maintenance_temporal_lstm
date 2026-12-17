"""Shared backbone and workload-specific heads. All batches contain real rows."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Sampler

def classes(y,bounds):
    return np.searchsorted(np.asarray(bounds),np.asarray(y),side="left").astype(np.int64)
def batch_counts(prior,batch,balanced,strength=.5):
    if balanced:
        q=(1-strength)*prior+strength*np.ones(3)/3
    else: q=prior
    raw=q*batch
    n=np.floor(raw).astype(int)
    for i in np.argsort(-(raw-n))[:batch-n.sum()]: n[i]+=1
    if balanced:
        for i in np.where(n==0)[0]:
            j=n.argmax();n[j]-=1;n[i]+=1
    return n

class BalancedBatches(Sampler):
    def __init__(self,labels,batch,strength,seed):
        self.ids=[np.flatnonzero(labels==i) for i in range(3)]
        if min(map(len,self.ids))==0: raise ValueError("Every category requires real training rows")
        self.prior=np.array([len(i) for i in self.ids])/len(labels)
        self.counts=batch_counts(self.prior,batch,True,strength)
        self.steps=math.ceil(len(labels)/batch); self.rng=np.random.default_rng(seed)
    def __len__(self): return self.steps
    def __iter__(self):
        # Cycle shuffled class pools, no replacement until each pool is exhausted.
        pools=[self.rng.permutation(i) for i in self.ids]; positions=[0]*3
        for _ in range(self.steps):
            batch=[]
            for k,n in enumerate(self.counts):
                while n:
                    rem=len(pools[k])-positions[k]
                    take=min(n,rem);batch.extend(pools[k][positions[k]:positions[k]+take])
                    positions[k]+=take;n-=take
                    if positions[k]==len(pools[k]):
                        pools[k]=self.rng.permutation(self.ids[k]);positions[k]=0
            yield self.rng.permutation(batch).tolist()

class SharedExperts(nn.Module):
    def __init__(self, sizes, numeric_dim, semantic_dims, bounds, dropout=.15):
        super().__init__()
        self.bounds=tuple(bounds)
        dims=[min(24,max(3,round(math.sqrt(n)))) for n in sizes]
        self.categories=nn.ModuleList([nn.Embedding(n,k,padding_idx=0) for n,k in zip(sizes,dims)])
        self.projections=nn.ModuleList([nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.GELU()) for n in semantic_dims])
        self.shared=nn.Sequential(nn.Linear(sum(dims)+numeric_dim+64*len(semantic_dims),256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,64),nn.GELU())
        self.global_head=nn.Linear(64,1)
        self.gate=nn.Linear(64,3)
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1)) for _ in range(3)])
    def encode(self,c,n,*sem):
        return self.shared(torch.cat([n]+[e(c[:,i]) for i,e in enumerate(self.categories)]+[p(x) for p,x in zip(self.projections,sem)],dim=1))
    def forward(self,c,n,*sem):
        h=self.encode(c,n,*sem)
        g=F.softplus(self.global_head(h)).squeeze(1) # log1p hours
        a,b=map(math.log1p,self.bounds)
        t=[head(h).squeeze(1) for head in self.heads]
        pred=torch.stack([a*torch.sigmoid(t[0]),a+(b-a)*torch.sigmoid(t[1]),b+F.softplus(t[2])],dim=1)
        return g,self.gate(h),pred
    def backbone(self): return [self.categories,self.projections,self.shared]
    def freeze(self,flag):
        for mod in self.backbone():
            for p in mod.parameters():p.requires_grad_(not flag)
def objective(g,logits,heads,y,labels,stage,gate_weight=1.):
    logy=torch.log1p(y)
    if stage=="global":return F.smooth_l1_loss(g,logy,beta=.5)
    selected=heads.gather(1,labels[:,None]).squeeze(1)
    return F.cross_entropy(logits,labels)*gate_weight+F.smooth_l1_loss(selected,logy,beta=.5)
def route(logits,heads,prior,sampled,temp=1.):
    # Prior shift correction is an approximation; calibrate on natural real frequencies.
    adj=logits+np.log(np.maximum(prior,1e-12)/np.maximum(sampled,1e-12))
    l=adj/temp;l=l-l.max(1,keepdims=True)
    probs=np.exp(l);probs/=probs.sum(1,keepdims=True)
    h=np.expm1(np.clip(heads,0,20))
    return probs,h, h[np.arange(len(h)),probs.argmax(1)],(probs*h).sum(1)
