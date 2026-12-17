// Self-contained synthetic smoke test for the public browser logic.
// Dataset-derived landmark fixtures are intentionally not distributed.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {PoseFeatures,DualGate,OneEuro} from '../../browser_demo/air3d_live/logic.mjs';

function hand(offset=0){
  const out=[];
  for(let i=0;i<21;i++){
    const finger=Math.floor(i/4);
    out.push(0.25+0.025*(i%4)+offset,0.18+0.045*finger+offset*0.5);
  }
  return out;
}
const missing=Array(42).fill(0);
const feature=new PoseFeatures(true);
const f0=feature.update(hand(0));
const f1=feature.update(hand(0.01));
const gap1=feature.update(missing);
const gap2=feature.update(missing);
const gap3=feature.update(missing);
assert.equal(f0.length,169);assert.equal(f1.length,169);
assert.equal(f0[168],1);assert.equal(f1[168],1);
assert(Array.from(f1.slice(42,84)).some(x=>Math.abs(x)>0));
assert.equal(gap1[168],0.5);assert.equal(gap2[168],0.25);assert.equal(gap3[168],0);
assert(Array.from(gap1.slice(42,84)).every(x=>x===0));
assert(Array.from(gap1.slice(126,168)).every(x=>x===0));
const noCarry=new PoseFeatures(false);noCarry.update(hand());const noCarryGap=noCarry.update(missing);
assert.equal(noCarryGap[168],0);assert(Array.from(noCarryGap.slice(0,42)).every(x=>x===0));

const gate=new DualGate();
const prob=cls=>{const p=Array(15).fill(0.1/14);p[cls]=0.9;return p;};
const a=gate.update(prob(12),0,1);
const b=gate.update(prob(12),2,1);
const c=gate.update(prob(12),4,1);
assert.equal(a.triggered,false);assert.equal(b.triggered,false);
assert.equal(c.triggered,true);assert.equal(c.class_id,12);
const euro=new OneEuro();
assert.equal(euro.update(0.2,0),0.2);
const filtered=euro.update(0.8,1/15);
assert(filtered>0.2&&filtered<0.8);
const result={passed:true,fixture:'synthetic',feature_dim:169,carry_presence:[gap1[168],gap2[168],gap3[168]],
  missing_velocity_zero:true,no_carry_path:true,three_frame_confirmation:true,one_euro_filter:true};
fs.writeFileSync(new URL('./export/js_parity_check.json',import.meta.url),JSON.stringify(result,null,2)+'\n');
console.log(result);
