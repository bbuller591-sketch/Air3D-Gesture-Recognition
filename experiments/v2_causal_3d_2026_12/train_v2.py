"""Train on the 120 development training videos with epoch-level recovery."""
import random, os
from common import *
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score
from train_suite import Crops

class AugmentedCrops(Dataset):
    def __init__(self,raw):
        self.videos=list(raw.values())
        self.crops=[]
        self.positive=self.visible_positive=self.dropped_positive=0
        for k,(x,y,f) in enumerate(self.videos):
            last=max(0,len(y)-WIN)
            starts=list(range(0,last+1,64))
            if starts[-1]!=last:
                starts.append(last)
            self.crops.extend((k,start) for start in starts)

    def __len__(self):
        return len(self.crops)

    def __getitem__(self,i):
        k,start=self.crops[i]
        raw,labels,_=self.videos[k]
        n=min(len(labels),WIN)
        speed=np.random.uniform(.85,1.15) if np.random.rand()<.5 else 1.
        speed=min(speed,(len(labels)-1)/max(n-1,1))
        start=min(start,len(labels)-1-int(round((n-1)*speed)))
        relative=np.arange(-1,n+1)
        indices=start+np.rint(relative*speed).astype(int)
        sequence=labels[np.clip(indices,0,len(labels)-1)].copy()
        sequence[(indices<0)|(indices>=len(labels))]=0
        target=sequence[1:-1]
        coords=raw[indices[1:-1]].copy()
        valid=np.any(coords!=0,axis=1)
        points=coords.reshape(n,21,2)
        points[valid]=((points[valid]-.5)*np.random.uniform(.85,1.15)+.5+
                       np.random.uniform(-.08,.08,size=2)+
                       np.random.normal(0,.012,size=points[valid].shape))
        # Uniform random starts; expected extra loss ~10% of originally present frames.
        starts=np.flatnonzero(np.random.random(n)<.078)
        missing=np.zeros(n,dtype=bool)
        previous_end=-2
        for anchor in starts:
            if anchor>previous_end+1:
                previous_end=min(n-1,anchor+int(np.random.random()<.5))
                missing[anchor:previous_end+1]=True
        positive=(target>0)
        self.positive+=int(positive.sum())
        self.visible_positive+=int((positive&valid).sum())
        self.dropped_positive+=int((positive&valid&missing).sum())
        coords[missing]=0
        x=np.zeros((WIN,169),np.float32)
        y=np.full(WIN,-100,np.int64)
        b=np.zeros((WIN,2),np.float32)
        x[:n]=features(coords,True)
        y[:n]=target
        b[:n,0]=(target!=0)&(target!=sequence[:-2])
        b[:n,1]=(target!=0)&(target!=sequence[2:])
        return x,y,b

def atomic_torch(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def train(kind,seed):
    out=D/'runs'/f'{kind}_s{seed}'
    out.mkdir(parents=True,exist_ok=True)
    best_path=out/'best_model.pt'
    if (out/'summary.json').exists():
        return best_path
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    raw={n:read_video(n) for n in TRAIN}
    cnt=np.bincount(np.concatenate([v[1] for v in raw.values()]),minlength=15)
    assert np.all(cnt>0)
    if kind=='M0':
        ds=Crops({n:(features(x,False),y,f,None) for n,(x,y,f) in raw.items()})
    else:
        ds=AugmentedCrops(raw)
    # Keep original MPHands validation checkpoint criterion for all trained models.
    val=val_data(carry=kind!='M0',fresh=False)
    loader=DataLoader(ds,batch_size=64,shuffle=True,num_workers=0,pin_memory=True)
    net=model(kind).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    weights=torch.tensor(np.clip(np.sqrt(cnt.max()/cnt),1,10),dtype=torch.float32,device='cuda')
    pos_weight=torch.tensor([8.,8.],device='cuda')
    hist=[]
    best=-1.
    bad=0
    state_path=out/'epoch.pt'
    if state_path.exists():
        st=torch.load(state_path,map_location='cpu',weights_only=False)
        net.load_state_dict(st['net'])
        opt.load_state_dict(st['optimizer'])
        hist,best,bad=st['history'],st['best'],st['bad']
        np.random.set_state(st['numpy'])
        torch.set_rng_state(st['torch'])
        torch.cuda.set_rng_state(st['cuda'])
        # Restore the winning weights if a subsequent epoch was interrupted.
        atomic_torch(st['best_weights'],best_path)
    for ep in range(len(hist)+1,17):
        if bad>=4:
            break
        net.train()
        losses=[]
        if kind!="M0":
            ds.positive=ds.visible_positive=ds.dropped_positive=0
        for x,y,b in loader:
            x,y,b=x.cuda(),y.cuda(),b.cuda()
            mask=y!=-100
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs=net(x)
                logits,bound=outputs[:2]
                def ce(h):
                    return F.cross_entropy(h.float().reshape(-1,15),y.reshape(-1),weight=weights,ignore_index=-100)
                loss=ce(logits)+.15*F.binary_cross_entropy_with_logits(bound.float()[mask],b[mask],pos_weight=pos_weight)
                if kind=='M2':
                    lp=logits.float().log_softmax(-1)
                    valid_pair=mask[:,1:]&mask[:,:-1]
                    tmse=(lp[:,1:]-lp[:,:-1]).abs().clamp(max=4).square()[valid_pair].mean()
                    loss=loss+.5*ce(outputs[2])+.15*tmse
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5)
            opt.step()
            losses.append(loss.detach())
        pred=infer(net,val)
        yref=np.concatenate([v[1] for v in val.values()])
        yh=np.concatenate(list(pred.values())).argmax(1)
        f1=float(f1_score(yref,yh,labels=list(range(15)),average='macro',zero_division=0))
        hist.append(dict(epoch=ep,loss=torch.stack(losses).mean().item(),macro_frame_f1=f1))
        if kind!='M0':
            hist[-1].update(positive=ds.positive,visible_positive=ds.visible_positive,dropped_positive=ds.dropped_positive)
        print('TRAIN',kind,seed,hist[-1],flush=True)
        if f1>best:
            best,bad=f1,0
            atomic_torch(net.state_dict(),best_path)
        else:
            bad+=1
        atomic_torch(dict(net=net.state_dict(),optimizer=opt.state_dict(),history=hist,best=best,bad=bad,
                          best_weights=torch.load(best_path,map_location='cpu',weights_only=True),
                          numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),state_path)
    dump(out/'summary.json',dict(kind=kind,seed=seed,history=hist,best=best,subjects=30,
                                 train_videos=120,params=sum(p.numel() for p in net.parameters())))
    return best_path
