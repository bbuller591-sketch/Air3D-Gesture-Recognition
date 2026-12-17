"""Shared training definitions extracted from the original experiment scripts.
Requires separately prepared IPN HandS video manifests and landmark caches.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
RGB = ROOT / "experiments/rgb_suite_2026_11_24"
CACHE = ROOT / "experiments/temporal_suite_2026_11_24/frame_cache_mphands"
WIN = 128

def pose_feats(coords):
    p=coords.astype(np.float32)
    present=np.any(p!=0,axis=1)
    x=p.reshape(-1,21,2)
    wrist=x[:,0:1,:]
    centered=x-wrist
    scale=(np.max(x,axis=1)-np.min(x,axis=1))
    norm=np.maximum(scale.max(axis=1),.06)
    centered=centered/norm[:,None,None]
    centered[~present]=0
    moving=np.zeros_like(p)
    moving[1:]=p[1:]-p[:-1]
    moving[1:][~(present[1:]&present[:-1])]=0
    delta_centered=np.zeros_like(centered)
    delta_centered[1:]=centered[1:]-centered[:-1]
    delta_centered[1:][~(present[1:]&present[:-1])]=0
    out=np.concatenate([p,moving,centered.reshape(-1,42),delta_centered.reshape(-1,42),
                        present.astype(np.float32)[:,None]],axis=1)
    if out.shape[1]!=169:raise RuntimeError(out.shape)
    return out

class CausalBlock(nn.Module):
    def __init__(self,ci,co,d):
        super().__init__()
        self.d=d
        self.c1=nn.Conv1d(ci,co,kernel_size=3,dilation=d)
        self.c2=nn.Conv1d(co,co,kernel_size=3,dilation=d)
        self.n1=nn.LayerNorm(co);self.n2=nn.LayerNorm(co)
        self.skip=nn.Conv1d(ci,co,1) if ci!=co else nn.Identity()
        self.drop=nn.Dropout(.1)
    def forward(self,x):
        z=self.c1(F.pad(x,(self.d*2,0)))
        z=self.drop(F.gelu(self.n1(z.transpose(1,2)))).transpose(1,2)
        z=self.c2(F.pad(z,(self.d*2,0)))
        z=self.n2(z.transpose(1,2)).transpose(1,2)
        return F.gelu(z+self.skip(x))

class Net(nn.Module):
 def __init__(self,kind):
  super().__init__(); self.kind=kind; h=96
  self.proj=nn.Sequential(nn.LayerNorm(169),nn.Linear(169,h),nn.GELU(),nn.Dropout(.1))
  if kind=='gru':
   self.gru=nn.GRU(h,h,2,batch_first=True,dropout=.1)
  else:
   ds=[1,2,4,8] if kind=='tcn' else [1,2,4,8,16]
   self.tcn=nn.Sequential(*(CausalBlock(h,h,d) for d in ds))
   if kind=='multi': self.fuse=nn.Sequential(nn.Linear(h*2,h),nn.LayerNorm(h),nn.GELU())
  self.head=nn.Linear(h,15); self.boundary=nn.Linear(h,2)
 def forward(self,x):
  z=self.proj(x)
  if self.kind=='gru': a=self.gru(z)[0]
  else:
   a=self.tcn(z.transpose(1,2)).transpose(1,2)
   if self.kind=='multi': a=self.fuse(torch.cat([z,a],-1))
  return self.head(a),self.boundary(a)

class Crops(Dataset):
 def __init__(self,d):
  self.d=list(d.values()); self.ix=[]
  for k,(_,y,_,_) in enumerate(self.d):
   starts=list(range(0,max(1,len(y)-WIN+1),64)); end=max(0,len(y)-WIN)
   if starts[-1]!=end: starts.append(end)
   self.ix.extend((k,s) for s in starts)
 def __len__(self):return len(self.ix)
 def __getitem__(self,i):
  k,s=self.ix[i]; x,y,_,_=self.d[k]; n=min(WIN,len(y)-s)
  a=np.zeros((WIN,169),np.float32); a[:n]=x[s:s+n]
  b=np.full(WIN,-100,np.int64); b[:n]=y[s:s+n]
  # actual frame label transitions, not invented core-action labels
  on=np.zeros((WIN,2),np.float32)
  cur=y[s:s+n]; prev=y[max(0,s-1):s+n-1] if s else np.r_[0,cur[:-1]]
  nxt=np.r_[cur[1:],y[s+n] if s+n<len(y) else 0]
  on[:n,0]=(cur!=prev)&(cur!=0); on[:n,1]=(cur!=nxt)&(cur!=0)
  return torch.from_numpy(a),torch.from_numpy(b),torch.from_numpy(on)
