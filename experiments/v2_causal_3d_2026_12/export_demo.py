import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import time, shutil
sys.path.insert(0,str(RGB/'onnx_vendor'))
import onnx, onnxruntime as ort
from src.dual_semantic_gate import DualSemanticGate
from src.reliability_gate import ReliabilityGate
from eval_v2 import FAST
out=D/'export';out.mkdir(exist_ok=True)
web=ROOT/'outputs/ipn_hands_viewer/air3d_live'
(web/'models').mkdir(parents=True,exist_ok=True)
if not (web/'assets').exists(): (web/'assets').symlink_to('../live/assets',target_is_directory=True)
torch.set_num_threads(1)
class Last(nn.Module):
    def __init__(self,net):
        super().__init__();self.net=net
    def forward(self,x): return self.net(x)[0][:,-1]
raw,y,fr=read_video(VAL[0],True)
results={}
probs={}
for kind,seed,checkpoint in [('M1',2026,D/'runs/M1_s2026/best_model.pt'),('M0',42,OLD/'runs/tcn_15fps_s42_aux1/best_model.pt')]:
    net=model(kind).cpu().eval()
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    wrapper=Last(net).eval()
    path=out/f'{kind.lower()}_15fps_s{seed}.onnx'
    x=torch.zeros(1,128,169)
    torch.onnx.export(wrapper,x,str(path),opset_version=17,dynamo=False,input_names=['pose'],output_names=['logits'])
    onnx.checker.check_model(onnx.load(str(path)))
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    ses=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
    feat=features(raw,kind=='M1')
    errors=[]
    rng=np.random.default_rng(42)
    inputs=[rng.normal(0,.2,(1,128,169)).astype('float32') for _ in range(5)]
    for t in [0,10,127,500,len(raw)-1]:
        window=np.zeros((1,128,169),np.float32)
        cut=feat[max(0,t-127):t+1];window[0,-len(cut):]=cut
        inputs.append(window)
    with torch.inference_mode():
        for a in inputs: errors.append(float(np.max(np.abs(wrapper(torch.from_numpy(a)).numpy()-ses.run(None,{'pose':a})[0]))))
        logits=net(torch.from_numpy(feat)[None])[0][0].numpy()
    for _ in range(30):ses.run(None,{'pose':inputs[-1]})
    times=[]
    for _ in range(1000):
        start=time.perf_counter();ses.run(None,{'pose':inputs[-1]});times.append((time.perf_counter()-start)*1000)
    assert max(errors)<1e-3
    results[kind]=dict(max_abs_error=max(errors),cases=len(errors),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),iterations=1000,bytes=path.stat().st_size)
    shutil.copyfile(path,web/'models'/path.name)
    p=np.exp(logits-logits.max(1,keepdims=True));probs[kind]=p/p.sum(1,keepdims=True)
feat=features(raw,True);gate=DualSemanticGate();events=[]
baseline=ReliabilityGate(FAST);events0=[]
for p,f,q,p0,q0 in zip(probs['M1'],fr,feat[:,-1],probs['M0'],features(raw,False)[:,-1]):
    e=gate.update(p,int(f),float(q))
    if e['triggered']:events.append([e['frame_idx'],e['class_id']])
    e=baseline.update(p0,int(f),float(q0))
    if e['triggered']:events0.append([e['frame_idx'],e['class_id']])
dump(out/'parity_input.json',dict(video=VAL[0],raw=raw.tolist(),frames=fr.tolist(),features=feat.tolist(),baseline_features=features(raw,False).tolist(),prob=probs['M1'].tolist(),baseline_prob=probs['M0'].tolist(),events=events,baseline_events=events0))
dump(out/'onnx_benchmark.json',results)
print(results,flush=True)
