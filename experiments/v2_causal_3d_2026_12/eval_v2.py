"""Event metrics on the 28 whitelisted validation videos, following the project matcher."""
from collections import Counter
from pathlib import Path
import zipfile
from common import *
from src.reliability_gate import GateConfig, ReliabilityGate
from src.dual_semantic_gate import DualSemanticGate
from scripts.evaluate_command_events import read_segments

CORE={1,2,5,6,7,8,9,12,13}
COLS=range(1,15)
FAST=GateConfig(enter_threshold=.60,exit_threshold=.40,no_gesture_threshold=.30,
                min_margin=0.,confirm_frames=3,release_frames=3,cooldown_frames=12,
                min_quality=.5,require_no_gesture_rearm=False)

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,u in enumerate(a,1):
        curr=[i]
        for j,v in enumerate(b,1):
            curr.append(min(prev[j]+1,curr[-1]+1,prev[j-1]+(u!=v)))
        prev=curr
    return prev[-1]

def annotations():
    with zipfile.ZipFile(ROOT/'data/raw/IPN_HandS_annotations.zip') as z:
        names=z.namelist()
        return {v:sorted(read_segments(z,names,v),key=lambda g:g['start']) for v in VAL}

def gate_events(prob,data,kind):
    events={}
    for v in VAL:
        gate=DualSemanticGate() if kind=='dual' else ReliabilityGate(FAST)
        x,y,fr=data[v]
        assert prob[v].shape==(len(fr),15)
        events[v]=[]
        for p,f,q in zip(prob[v],fr,x[:,-1]):
            e=gate.update(p,int(f),float(q))
            if e['triggered']:
                events[v].append([e['frame_idx'],e['class_id']])
    return events

def evaluate(events,ann,tol):
    total_frames=sum(max(s['end'] for s in ann[v]) for v in VAL)
    tallies={c:Counter() for c in COLS}
    fp_type=Counter(dict(dup_same_cls=0,wrong_cls=0,in_NOG=0))
    delay=[]
    ed=Counter()
    video_la={"all":[],"core":[]}
    transitions={k:dict(gt=0,tp=0) for k in ('held_to_oneshot','held_to_swipe_zoom','held_to_oneshot_any_gap')}
    detail={}
    for v in VAL:
        gt=[s for s in ann[v] if s['class_id']]
        matched=set()
        match_rows=[]
        errors=[]
        for s in gt:
            tallies[s['class_id']]['gt']+=1
        for frame,c in events[v]:
            tallies[c]['pred']+=1
            candidates=[(frame-s['start'],i) for i,s in enumerate(gt)
                        if s['class_id']==c and i not in matched and s['start']<=frame<=s['end']+tol]
            if candidates:
                latency,i=min(candidates)
                matched.add(i)
                tallies[c]['tp']+=1
                delay.append(1000*latency/30)
                match_rows.append([frame,c,gt[i]['start'],gt[i]['end']])
            else:
                current=[s['class_id'] for s in gt if s['start']<=frame<=s['end']]
                cause='dup_same_cls' if c in current else 'wrong_cls' if current else 'in_NOG'
                fp_type[cause]+=1
                errors.append([frame,c,cause])
        for i in range(1,len(gt)):
            s=gt[i]
            if gt[i-1]['class_id'] in (1,2) and s['class_id']>=3:
                keys=['held_to_oneshot_any_gap']
                if s['start']-gt[i-1]['end']-1<=36:
                    keys.append('held_to_oneshot')
                    if s['class_id'] in (7,8,12,13):
                        keys.append('held_to_swipe_zoom')
                for k in keys:
                    transitions[k]['gt']+=1
                    transitions[k]['tp']+=int(i in matched)
        for label,classes in [('all',set(COLS)),('core',CORE)]:
            ref=[s['class_id'] for s in gt if s['class_id'] in classes]
            hyp=[c for _,c in events[v] if c in classes]
            dist=edit_distance(ref,hyp)
            assert len(ref)>0
            video_la[label].append(1-dist/len(ref))
            ed[label]+=dist
            ed[label+'_gt']+=len(ref)
        detail[v]=dict(matches=match_rows,fp=errors)
    per={}
    for c,a in tallies.items():
        tp,n,m=a['tp'],a['pred'],a['gt']
        per[c]=dict(gt=m,tp=tp,fp=n-tp,fn=m-tp,precision=tp/max(1,n),recall=tp/max(1,m),f1=2*tp/max(1,n+m))
    sums={k:sum(a[k] for a in per.values()) for k in ('tp','fp','fn','gt')}
    tp,fp,fn=sums['tp'],sums['fp'],sums['fn']
    assert sums['gt']==728 and fp==sum(fp_type.values())
    summary=dict(tolerance=tol,**sums,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                 micro_f1=2*tp/max(1,2*tp+fp+fn),macro14=np.mean([a['f1'] for a in per.values()]),
                 macro9=np.mean([per[c]['f1'] for c in CORE]),duration_min=total_frames/1800,
                 fp_min=fp/(total_frames/1800),**fp_type,median_ms=np.median(delay),p90_ms=np.percentile(delay,90),
                 la14=np.mean(video_la['all']),la9=np.mean(video_la['core']),
                 la14_pooled=1-ed['all']/ed['all_gt'],la9_pooled=1-ed['core']/ed['core_gt'])
    return dict(summary=summary,per_class=per,transitions=transitions,details=detail)

def run_eval(kind,seed,carry,gate,checkpoint):
    out=D/'eval'/f'{kind}_s{seed}_carry{int(carry)}_{gate}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():
        return
    net=model(kind).cuda()
    net.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True))
    data=val_data(carry)
    prob=infer(net,data)
    events=gate_events(prob,data,gate)
    ann=annotations()
    results=[evaluate(events,ann,t) for t in [0,36]]
    if (kind,seed,carry,gate)==('M0',42,False,'original'):
        import subprocess
        preds=out/'reference_predictions.npz'
        frames=np.concatenate([data[v][2] for v in VAL])
        np.savez_compressed(preds,probabilities=np.concatenate([prob[v] for v in VAL]),
            y=np.concatenate([data[v][1] for v in VAL]),video_ids=np.concatenate([np.repeat(v,len(data[v][2])) for v in VAL]),
            start_frames=np.maximum(1,frames-254),end_frames=frames,window_size=[128],
            quality_scores=np.concatenate([data[v][0][:,-1] for v in VAL]))
        for r in results:
            m=r['summary']
            ref_path=out/f"reference_tol{m['tolerance']}.json"
            subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_command_events.py'),
                '--predictions-npz',str(preds),'--annotations-zip',str(ROOT/'data/raw/IPN_HandS_annotations.zip'),
                '--output-json',str(ref_path),'--stride','2','--enter-threshold','.60','--exit-threshold','.40',
                '--no-gesture-threshold','.30','--min-margin','0','--confirm-frames','3','--release-frames','3',
                '--cooldown-frames','12','--min-quality','.5','--rearm-mode','release','--post-tolerance',str(m['tolerance'])],
                check=True,stdout=subprocess.DEVNULL)
            ref=json.loads(ref_path.read_text())
            assert all(m[k]==ref[k] for k in ('tp','fp','fn'))
            assert np.isclose(m['median_ms'],ref['latency_ms_median'])
            expected={(a['video'],a['class_id'],a['trigger_frame'],a['gt_start'],a['gt_end']) for a in ref['matches']}
            actual={(v,c,f,s,e) for v,row in r['details'].items() for f,c,s,e in row['matches']}
            assert actual==expected
    dump(out/'events.json',events)
    dump(out/'summary.json',dict(kind=kind,seed=seed,carry=carry,gate=gate,
                                 checkpoint=str(checkpoint),results=results))
    print('EVAL',out.name,[round(r['summary']['micro_f1'],4) for r in results],flush=True)
