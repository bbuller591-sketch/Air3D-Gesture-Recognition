"""Shared development-only manifest, causal features and model definitions."""
from pathlib import Path
import sys, json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
OLD = ROOT/'experiments/ppt_online_2026_11_25'
sys.path[:0] = [str(OLD), str(ROOT)]
from train_suite import Net, CausalBlock, pose_feats, CACHE, RGB, WIN

TRAIN, VAL = [sorted(p.stem for p in (RGB/'continuous_rgb_features'/split).glob('*.npz'))
              for split in ('train','val')]
def subjects(videos):
    return {v.split('_#')[0] for v in videos}
assert (len(TRAIN),len(VAL),len(subjects(TRAIN)),len(subjects(VAL))) == (120,28,30,7)
assert subjects(TRAIN).isdisjoint(subjects(VAL))

def dump(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)

def features(raw, carry):
    if not carry:
        return pose_feats(raw)
    valid=np.any(raw!=0,axis=1)
    idx=np.arange(len(raw))
    previous=np.maximum.accumulate(np.where(valid,idx,-1))
    gap=idx-previous
    keep=(~valid)&(previous>=0)&(gap<=2)
    padded=raw.copy()
    padded[keep]=raw[previous[keep]]
    x=pose_feats(padded)
    x[~valid,42:84]=0
    x[~valid,126:168]=0
    x[keep,-1]=.5**gap[keep]
    return x

def read_video(name,fresh=False):
    assert name in (VAL if fresh else TRAIN+VAL)
    path=(D/'fresh_mp15_val' if fresh else CACHE)/(name+'.npz')
    with np.load(path,allow_pickle=False) as z:
        x=z['X'] if fresh else z['X'][::2]
        y=(z['y'] if fresh else z['y'][::2]).reshape(-1).astype(np.int64)
        frames=np.arange(1,2*len(y),2)
        if fresh:
            assert np.array_equal(z['end_frames'],frames)
    assert x.shape==(len(y),42) and np.isfinite(x).all() and np.all((0<=y)&(y<15))
    return x.astype(np.float32,copy=False),y,frames

class TwoStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1=Net('tcn')
        self.project=nn.Sequential(nn.LayerNorm(18), nn.Linear(18,64), nn.GELU(), nn.Dropout(.1))
        self.refine=nn.Sequential(*(CausalBlock(64,64,d) for d in (1,2,4,8)))
        self.head=nn.Linear(64,15)

    def forward(self,x):
        first,boundary=self.stage1(x)
        cond=torch.cat([first.softmax(-1),boundary.sigmoid(),x[:,:,-1:]],dim=-1)
        h=self.refine(self.project(cond).transpose(1,2)).transpose(1,2)
        return self.head(h),boundary,first

def model(kind):
    return TwoStage() if kind=='M2' else Net('tcn')

@torch.inference_mode()
def infer(net, data):
    net.eval()
    prob={}
    for name,(x,y,fr) in data.items():
        t=torch.from_numpy(x).to(next(net.parameters()).device)
        logits=net(F.pad(t,(0,0,WIN-1,0))[None])[0][0,WIN-1:]
        prob[name]=logits.float().softmax(-1).cpu().numpy()
    return prob

def val_data(carry,fresh=True):
    out={}
    for n in VAL:
        x,y,f=read_video(n,fresh)
        out[n]=(features(x,carry),y,f)
    return out
