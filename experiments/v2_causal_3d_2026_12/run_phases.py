"""Phase-specific entry points. All GPU execution must occur inside an active Slurm step."""
import argparse, os, socket
from common import *
from eval_v2 import run_eval, DualSemanticGate
from train_v2 import train

def unit_tests(net):
    net.eval()
    g=torch.Generator(device='cuda').manual_seed(20261201)
    x=torch.randn((3,128,169),generator=g,device='cuda')
    stats=[]
    with torch.inference_mode():
        ref=net(x)
        for t in (0,1,7,31,63,95,120,126):
            changed=x.clone()
            changed[:,t+1:]=torch.randn(changed[:,t+1:].shape,generator=g,device='cuda')*5
            result=net(changed)
            err=[float((a[:,:t+1]-b[:,:t+1]).abs().max()) for a,b in zip(result,ref)]
            assert max(err)<1e-6, (t,err)
            assert float((result[0][:,t+1:]-ref[0][:,t+1:]).abs().max())>1e-6
            stats.append(dict(t=t,max_abs=err))
    raw=np.zeros((10,42),np.float32)
    raw[1]=np.linspace(.1,.8,42)
    raw[5]=raw[1]+.03
    feat=features(raw,True)
    np.testing.assert_array_equal(feat[:,-1],[0,1,.5,.25,0,1,.5,.25,0,0])
    np.testing.assert_array_equal(feat[2,:42],feat[1,:42])
    assert not feat[[2,3,6,7],42:84].any() and not feat[[2,3,6,7],126:168].any()
    for t in range(9):
        altered=raw.copy()
        altered[t+1:]=.8
        np.testing.assert_array_equal(features(altered,True)[:t+1],feat[:t+1])
    def decode(ids):
        gate=DualSemanticGate()
        return [gate.update(np.eye(15)[c],1+2*i) for i,c in enumerate(ids)]
    events=decode([1]*16+[0]*8+[1]*12+[7]*9+[0]*9+[7]*8)
    assert [e['class_id'] for e in events if e['triggered']]==[1,7,7]
    assert [e['event_type'] for e in events if e['triggered']]==['start','one_shot','one_shot']
    assert all(e['active_class']==1 for e in events[2:38])
    released=decode([2]*5+[0]*9+[2]*7)
    assert [e['class_id'] for e in released if e['triggered']]==[2,2]
    dump(D/'causality_tests.json',dict(prefix_checks=stats,threshold=1e-6,
          max_error=max(max(s['max_abs']) for s in stats),heads=['stage2','boundary1','stage1'],
          batch=3,window=128,carry_prefix=True,held_keep_and_preemption=True,oneshot_rearm=True))

def select():
    rows=[json.loads(f.read_text()) for f in sorted((D/'eval').glob('*_s42_*/summary.json'))]
    assert len(rows)==8
    win=max(rows,key=lambda r:(r['results'][0]['summary']['micro_f1'],
                              -r['results'][0]['summary']['fp_min'],
                              r['results'][0]['summary']['macro9']))
    cfg={k:win[k] for k in ('kind','carry','gate')}
    dump(D/'selection.json',dict(**cfg,criterion='highest seed42 strict micro event F1; ties by lower FP/min then higher core macro F1',seed=42))
    return cfg

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['1','2','3'])
    phase=ap.parse_args().phase
    assert os.environ.get('SLURM_JOB_ID') and socket.gethostname().split('.')[0]!='remote compute node'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name()
    print('DEVICE',socket.gethostname(),os.getenv('SLURM_JOB_ID'),torch.cuda.get_device_name(),flush=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    base=OLD/'runs/tcn_15fps_s42_aux1/best_model.pt'
    if phase=='1':
        assert (D/'mediapipe_complexity_audit.json').exists()
        run_eval('M0',42,False,'original',base)
    if phase=='2':
        assert (D/'eval/M0_s42_carry0_original/summary.json').exists()
        for carry,gate in [(True,'original'),(False,'dual'),(True,'dual')]:
            run_eval('M0',42,carry,gate,base)
    if phase=='3':
        assert (D/'eval/M0_s42_carry1_dual/summary.json').exists()
        for kind in ('M1','M2'):
            ckpt=train(kind,42)
            for gate in ('original','dual'):
                run_eval(kind,42,True,gate,ckpt)
        net=model('M2').cuda()
        net.load_state_dict(torch.load(ckpt,map_location='cuda',weights_only=True))
        unit_tests(net)
        winner=select()
        for seed in (123,2026):
            ckpt=train(winner['kind'],seed)
            run_eval(winner['kind'],seed,winner['carry'],winner['gate'],ckpt)
