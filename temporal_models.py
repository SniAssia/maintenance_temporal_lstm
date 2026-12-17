"""Hybrid operation encoder + LSTM, independent global/regression/classification models."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class TemporalModel(nn.Module):
    def __init__(self,sizes,numeric_dim,semantic_dims,weeks,history_dim,mode="lstm",dropout=.15,hidden=64,task="regression"):
        super().__init__()
        self.mode=mode;self.task=task
        dims=[min(24,max(3,round(math.sqrt(n)))) for n in sizes]
        self.categories=nn.ModuleList([nn.Embedding(n,k,padding_idx=0) for n,k in zip(sizes,dims)])
        self.projections=nn.ModuleList([nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.GELU()) for n in semantic_dims])
        self.static=nn.Sequential(nn.Linear(sum(dims)+numeric_dim+64*len(semantic_dims),256),
            nn.LayerNorm(256),nn.GELU(),nn.Dropout(dropout),nn.Linear(256,128),nn.LayerNorm(128),nn.GELU())
        if mode=="lstm":
            self.temporal=nn.LSTM(history_dim,hidden,batch_first=True)
        elif mode=="stats":
            # Same weekly inputs as LSTM; no recurrence.
            self.temporal=nn.Sequential(nn.Flatten(),nn.Linear(weeks*history_dim,hidden),nn.LayerNorm(hidden),nn.GELU())
        elif mode!="static":raise ValueError(mode)
        self.fusion=nn.Sequential(nn.Linear(128+(0 if mode=="static" else hidden),128),nn.LayerNorm(128),
            nn.GELU(),nn.Dropout(dropout),nn.Linear(128,64),nn.GELU())
        self.head=nn.Linear(64,3 if task=="classifier" else 1)
    def encode(self,c,n,h,*sem):
        x=self.static(torch.cat([n]+[e(c[:,i]) for i,e in enumerate(self.categories)]+
                                 [p(s) for p,s in zip(self.projections,sem)],dim=1))
        if self.mode=="lstm":_,(state,_)=self.temporal(h);x=torch.cat([x,state[-1]],1)
        elif self.mode=="stats":x=torch.cat([x,self.temporal(h)],1)
        return self.fusion(x)
    def forward(self,c,n,h,*sem):
        out=self.head(self.encode(c,n,h,*sem))
        return out if self.task=="classifier" else F.softplus(out.squeeze(1))
    def freeze(self,flag):
        for name,p in self.named_parameters():
            p.requires_grad_(not flag or name.startswith("head."))
    def freeze_eval(self):
        for name,mod in self.named_children():
            if name!="head":mod.eval()

def hours(x,category=None,bounds=(2,10)):
    p=torch.expm1(torch.clamp(x,0,20))
    if category==0:return p.clamp(0,bounds[0])
    if category==1:return p.clamp(bounds[0],bounds[1])
    if category==2:return p.clamp(min=bounds[1])
    return p
