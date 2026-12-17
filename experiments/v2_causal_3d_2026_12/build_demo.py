from pathlib import Path
D=Path(__file__).resolve().parent;ROOT=D.parents[1]
old=(ROOT/'outputs/ipn_hands_viewer/ppt_live/index.html').read_text()
script=old.split('<script>')[1].split('</script>')[0]
script=script.replace('"use strict";','''import {PoseFeatures,DualGate,LegacyGate,OneEuro} from './logic.mjs';
import {view,action} from './scene.mjs';
window.demo={ready:false,samples:0,errors:[],mp_ms:0,ort_ms:0};
''')
script=script.replace("file:'baseline.onnx',fps:5","file:'models/m1_15fps_s2026.onnx',fps:15")
script=script.replace("现有 5FPS TCN（基线）","M1 推荐 · 保持＋双门控")
script=script.replace('function features(pts)', 'function unusedFeatures(pts)')
start=script.index('function gateStep(');end=script.index('function draw(',start)
script=script[:start]+'''
let featurePipe,decoder,carryCount=0,filters,dragPoint=null;
function features(pts){const raw=new Float32Array(42);if(pts)for(let i=0;i<21;i++){raw[2*i]=pts[i].x;raw[2*i+1]=pts[i].y;}
const x=featurePipe.update(raw);if(x[168]>0&&x[168]<1)carryCount++;$('carry').textContent=carryCount;return x;}
function gateStep(p,found,t){const e=decoder.update(p,Math.round(t*30),history.at(-1)[168]);gate.active=e.active_class??-1;
$('state').textContent=e.triggered?'ONE-SHOT / START':gate.active===1?'HELD: P1F 探针中':gate.active===2?'HELD: P2F 旋转中':decoder.last!==null&&Math.round(t*30)-decoder.last<12?'COOLDOWN':'IDLE';
return e.triggered?{id:e.class_id,confidence:e.confidence,time_s:t}:null;}
function record(e){events.push({...e,gesture:names[e.id],model:cfg.id,source:mode});let row=document.createElement('div');row.className='event';row.textContent=e.time_s.toFixed(2)+'s · '+names[e.id];$('log').prepend(row);while($('log').children.length>100)$('log').lastChild.remove();if($('enable').checked)action(e.id);}
''' +script[end:]
start=script.index('function pointer(');end=script.index('let resultPromise',start)
script=script[:start]+'''
function pointer(pts){
 if(!$('enable').checked||!pts||![1,2].includes(gate.active)){view.laser=null;dragPoint=null;filters=[new OneEuro(),new OneEuro()];return;}
 const x=filters[0].update($('mirror').checked?1-pts[8].x:pts[8].x,sampleTime),y=filters[1].update(pts[8].y,sampleTime);
 view.laser=gate.active===1?[x,y]:null;
 if(gate.active===2&&dragPoint){view.yaw+=(x-dragPoint[0])*4;view.pitch+=(y-dragPoint[1])*4;}
 dragPoint=[x,y];
}
''' +script[end:]
script=script.replace('function reset(){','function reset(){featurePipe=new PoseFeatures(cfg.id!==\'m0\');decoder=cfg.id===\'m0\'?new LegacyGate():new DualGate();carryCount=0;filters=[new OneEuro(),new OneEuro()];dragPoint=null;')
script=script.replace('let ctx=c.getContext(\'2d\');ctx.clearRect','let ctx=c.getContext(\'2d\');ctx.clearRect')
script=script.replace("ctx.fillStyle='#50e5f3';", """ctx.beginPath();for(const chain of [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[0,17]]){ctx.moveTo(xs[chain[0]],ys[chain[0]]);for(const k of chain.slice(1))ctx.lineTo(xs[k],ys[k]);}ctx.stroke();ctx.fillStyle='#50e5f3';""")
script=script.replace('await detector.send({image:v});await resultPromise;', "const start=performance.now();await detector.send({image:v});window.demo.mp_ms=performance.now()-start-window.demo.ort_ms;$('mpms').textContent=window.demo.mp_ms.toFixed(1)+' ms';await resultPromise;")
script=script.replace('samples++;let top=',"window.demo.ort_ms=performance.now()-t0;window.demo.samples=++samples;let top=")
start=script.index('async function models()');end=script.index('async function loadModel',start)
script=script[:start]+"""async function models(){configs=[base,{...base,id:'m0',file:'models/m0_15fps_s42.onnx',label:'M0 旧基线＋旧门控'}];$('model').replaceChildren(...configs.map(c=>{const o=document.createElement('option');o.value=c.id;o.textContent=c.label;return o;}));}
""" +script[end:]
script=script.replace("$('status').textContent='模型就绪';","$('status').textContent='模型就绪';window.demo.ready=true;")
script=script.replace("ort.env.wasm.numThreads=1;","ort.env.wasm.numThreads=1;")
script=script.replace("}boot();", """}$('complexity').onchange=async()=>{await prepare();detector.setOptions({modelComplexity:Number($('complexity').value)});$('status').textContent='模型就绪';};boot();""")
# Original presenter helpers are removed from the new app.
a=script.index('const slides=');b=script.index('function reset()',a)
script=script[:a]+"function renderSlide(){} function clearInk(){}\n"+script[b:]
script=script.replace("$('reset').onclick=reset","$('reset').onclick=()=>{reset();action(9)}")
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Air-3D Inspector</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf2f3;color:#162b37;font:14px 'Inter',Arial,sans-serif}header{padding:24px 3vw;background:#132b37;color:#eef9fa;display:flex;align-items:baseline;gap:24px}h1{margin:0;font-size:28px;font-weight:500;letter-spacing:-1px}header span{color:#a4c2ca}main{padding:22px 3vw;display:grid;grid-template-columns:minmax(320px,420px) 1fr;gap:22px}.panel{background:white;padding:18px;border:1px solid #d3dfe2;margin-bottom:16px;border-radius:10px}h2{font-size:16px;margin:0 0 14px}.actions{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin:12px 0}button,select{font:inherit;padding:9px;border:1px solid #b8cdd2;border-radius:5px;background:#fff;color:#193643;cursor:pointer}input[type=file]{max-width:230px}#view{position:relative;aspect-ratio:4/3;background:#102431;border-radius:6px;overflow:hidden}video,#overlay{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}#overlay{pointer-events:none}.kv{display:flex;justify-content:space-between;border-bottom:1px solid #edf1f2;padding:8px 0}.sub{font-size:12px;color:#607580;line-height:1.7}.prob{display:flex;gap:8px;margin:8px 0}.prob span:first-child{width:45px}.bar{flex:1;background:#edf2f4}.bar i{display:block;height:8px;background:#208b98}.prob span:last-child{width:48px}.event{padding:6px;border-bottom:1px solid #edf2f4}.log{max-height:160px;overflow:auto}#scene{display:block;width:100%;height:540px;border-radius:8px;touch-action:none}#state{color:#187b77}#sceneinfo{margin-top:12px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.cards p{line-height:1.7;margin:0;font-size:13px}.cards b{display:block;color:#176776}#hidden{display:none}@media(max-width:900px){main{grid-template-columns:1fr}#scene{height:400px}}
</style><header><h1>Air-3D Inspector</h1><span>手势交互检视台</span></header><main><section>
<div class="panel"><h2>输入与模型</h2><select id="model"></select><div id="modelinfo" class="sub"></div>
<div class="actions"><button id="cam" disabled>本地摄像头</button><button id="stop">停止</button><button id="reset">重置</button></div><label>本地视频 <input id="file" type="file" accept="video/*" disabled></label>
<div class="actions"><label><input id="mirror" type="checkbox">镜像预览</label><select id="complexity"><option value="0">MediaPipe Lite</option><option value="1">MediaPipe Full</option></select></div>
<div id="view"><video id="video" muted playsinline></video><canvas id="overlay"></canvas></div><p id="status" class="sub">加载模型…</p><p class="sub">镜像仅作用于预览和指针。模型始终接收原始图像坐标，TLT/TRT 沿训练图像左右方向。视频按 15FPS 时间戳逐帧回放。</p></div>
<div class="panel"><h2>运行诊断</h2><div class="kv">状态<strong id="state">IDLE</strong></div><div class="kv">实际端到端速度<strong id="speed">—</strong></div><div class="kv">MediaPipe<strong id="mpms">—</strong></div><div class="kv">ONNX<strong id="lat">—</strong></div><div class="kv">补帧计数<strong id="carry">0</strong></div><div class="kv">预测<strong id="pred">—</strong></div><div class="kv">置信度<strong id="conf">—</strong></div><div class="kv">手部检测<strong id="hand">—</strong></div><div class="kv">输入时间<strong id="timestamp">—</strong></div><div id="probs"></div></div></section>
<section><div class="panel"><div class="actions"><label><input id="enable" type="checkbox">允许手势控制 3D</label><button data-action="9">重置视角</button></div><canvas id="scene"></canvas><div id="sceneinfo"></div><div class="actions"><button data-action="7">上一个模型</button><button data-action="8">下一个模型</button><button data-action="5">切换材质</button><button data-action="12">拉近</button><button data-action="13">推远</button></div><p class="sub">鼠标拖拽旋转，滚轮缩放。摄像头数据仅在浏览器本地处理。</p></div>
<div class="panel cards"><p><b>P1F / P2F</b>单指探针 / 双指旋转<br>持续保持手势控制</p><p><b>TLT / TRT · TUP / TDN</b>左右甩动切换模型<br>上下甩动切换材质</p><p><b>ZIN / ZOT · OP2</b>缩放手势拉近 / 推远<br>连续张开两次重置视角</p></div>
<div class="panel"><h2>事件日志</h2><div class="actions"><button id="save">导出 JSON</button><button id="clearlog">清空</button></div><div id="log" class="log"></div><div id="classes" class="sub"></div></div></section></main><div id="hidden"><div id="laser"></div><div id="slide"></div><div id="content"></div><canvas id="ink"></canvas><button id="reload"></button></div><link rel="icon" href="data:,">
<script src="./assets/ort/ort.min.js"></script><script src="./assets/hands/hands.js"></script>'''
(ROOT/'outputs/ipn_hands_viewer/air3d_live/index.html').write_text(html+'<script type="module">'+script+'</script></html>')
