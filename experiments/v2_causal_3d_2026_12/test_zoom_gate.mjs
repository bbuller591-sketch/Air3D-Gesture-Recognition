import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {DualGate,LegacyGate} from '../../browser_demo/air3d_live/logic.mjs';
const page=fs.readFileSync(new URL('../../browser_demo/air3d_live/index.html',import.meta.url),'utf8');
const scene=fs.readFileSync(new URL('../../browser_demo/air3d_live/scene.mjs',import.meta.url),'utf8');
const functions=page.slice(page.indexOf('function gateStep('),page.indexOf('function draw('));
const action=scene.slice(scene.indexOf('export function action('),scene.indexOf('let drag =')).replace('export ','');
const elements={};
function element(){return {textContent:'',checked:true,children:[],prepend(row){this.children.unshift(row);}};}
const $=id=>elements[id]??=(element());
const names=['NOG','P1F','P2F','C1F','C2F','TUP','TDN','TLT','TRT','OP2','2C1','2C2','ZIN','ZOT','GRB'];
function setup(){
 const c={$,names,decoder:new DualGate(),history:[new Float32Array(169)],gate:{},cfg:{id:'baseline'},events:[],mode:'test',view:{target:1,model:0,material:0},document:{createElement:element},performance:{now:()=>0}};
 c.history[0][168]=1;
 vm.createContext(c);vm.runInContext(action+functions,c);
 return c;
}
function probability(id,confidence=.9){const p=Array(15).fill((1-confidence)/14);p[id]=confidence;return p;}
function update(c,id,time,confidence=.9){c.p=probability(id,confidence);c.t=time;vm.runInContext('var e=gateStep(p,true,t);if(e)record(e);',c);}
let c=setup();
$('enable').checked=true;
update(c,12,0);update(c,12,1/15);
assert.equal(c.view.target,1);assert($('state').textContent.includes('2/3'));
update(c,12,2/15);assert.equal(c.view.target,1.28);assert.equal(c.events.length,1);
for(let i=3;i<12;i++)update(c,12,i/15);
assert.equal(c.events.length,1);
for(let i=12;i<15;i++)update(c,0,i/15);
for(let i=15;i<18;i++)update(c,13,i/15);
assert(Math.abs(c.view.target-1)<1e-12);assert.equal(c.events.length,2);
c=setup();$('enable').checked=false;
for(let i=0;i<3;i++)update(c,12,i/15);
assert.equal(c.events.length,1);assert.equal(c.view.target,1);assert($('triggerHint').textContent.includes('允许手势控制'));
c=setup();$('enable').checked=true;
for(let i=0;i<4;i++)update(c,12,i/15,.5);
assert.equal(c.events.length,0);assert($('triggerHint').textContent.includes('65%'));
c=setup();c.history[0][168]=.25;
for(let i=0;i<4;i++)update(c,12,i/15);
assert.equal(c.events.length,0);assert($('triggerHint').textContent.includes('质量不足'));
const result={passed:true,three_frame_confirmation:true,zin_zoom_factor:1.28,zot_reverses_zoom:true,held_oneshot_latch:true,disabled_control_hint:true,low_confidence_hint:true,low_quality_hint:true};
fs.writeFileSync(new URL('./export/zoom_gate_checks.json',import.meta.url),JSON.stringify(result,null,2));
console.log(result);
