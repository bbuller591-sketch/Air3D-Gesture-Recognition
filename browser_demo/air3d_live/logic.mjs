export class PoseFeatures {
 constructor(carry=true){Object.assign(this,{carry,last:null,gap:0,previous:null,center:null});}
 update(raw){
  let p=Float32Array.from(raw),valid=p.some(x=>x!==0),presence=0;
  if(valid){this.last=p.slice();this.gap=0;presence=1;}
  else if(++this.gap<=2&&this.carry&&this.last){p=this.last.slice();presence=.5**this.gap;}
  const visible=p.some(x=>x!==0),c=new Float32Array(42),out=new Float32Array(169);
  if(visible){
   let xs=[],ys=[];for(let i=0;i<21;i++){xs.push(p[2*i]);ys.push(p[2*i+1]);}
   const scale=Math.max(.06,Math.fround(Math.max(...xs)-Math.min(...xs)),Math.fround(Math.max(...ys)-Math.min(...ys)));
   for(let i=0;i<42;i++)c[i]=Math.fround(Math.fround(p[i]-p[i%2])/scale);
  }
  out.set(p);out.set(c,84);
  if(valid&&this.previous)for(let i=0;i<42;i++){out[42+i]=p[i]-this.previous[i];out[126+i]=c[i]-this.center[i];}
  out[168]=presence;this.previous=visible?p:null;this.center=visible?c:null;return out;
 }
}
export class DualGate {
 constructor(){Object.assign(this,{active_class:null,low:0,candidate:null,streak:0,last:null});}
 update(input,frame,q=1){
  const sum=input.reduce((a,b)=>a+b,0),p=Array.from(input,x=>x/sum),top=p.indexOf(Math.max(...p)),held=c=>c===1||c===2;
  if(this.active_class!==null){this.low=p[this.active_class]<.35||q<=0?this.low+1:0;if(this.low>=(held(this.active_class)?9:3)){this.active_class=null;this.low=0;}}
  const can=top!==0&&p[top]>=.65&&q>=.5&&(this.active_class===null||(held(this.active_class)&&top!==this.active_class));
  if(can){this.streak=top===this.candidate?this.streak+1:1;this.candidate=top;}else{this.candidate=null;this.streak=0;}
  const cooled=this.last===null||frame-this.last>=12,triggered=this.streak>=3&&cooled;
  if(triggered){this.active_class=top;this.last=frame;this.low=this.streak=0;this.candidate=null;}
  return {triggered,class_id:top,frame_idx:frame,confidence:p[top],active_class:this.active_class,armed:this.active_class===null&&cooled};
 }
}
export class LegacyGate {
 constructor(){Object.assign(this,{active_class:null,low:0,candidate:null,streak:0,last:null,armed:true});}
 update(p,frame,q=1){
  const top=p.indexOf(Math.max(...p));
  if(this.active_class!==null){this.low=p[this.active_class]<.4||q<.5?this.low+1:0;if(this.low>=3){this.active_class=null;this.low=0;this.armed=true;}}
  if(!this.armed||this.active_class!==null){this.candidate=null;this.streak=0;return {triggered:false,active_class:this.active_class};}
  if(top===0||p[top]<.6||q<.5){this.candidate=null;this.streak=0;return {triggered:false,active_class:null};}
  this.streak=top===this.candidate?this.streak+1:1;this.candidate=top;
  const triggered=this.streak>=3&&(this.last===null||frame-this.last>=12);
  if(triggered){this.active_class=top;this.armed=false;this.low=0;this.last=frame;this.candidate=null;this.streak=0;}
  return {triggered,class_id:top,frame_idx:frame,confidence:p[top],active_class:this.active_class};
 }
}
export class OneEuro {
 constructor(minCutoff=1,beta=.02,dCutoff=1){Object.assign(this,{minCutoff,beta,dCutoff,t:null});}
 update(value,time){
  if(this.t===null){this.t=time;this.raw=this.value=value;this.derivative=0;return value;}
  const dt=Math.max(1e-6,time-this.t),alpha=c=>1/(1+1/(2*Math.PI*c*dt));
  this.derivative+=alpha(this.dCutoff)*((value-this.raw)/dt-this.derivative);
  this.value+=alpha(this.minCutoff+this.beta*Math.abs(this.derivative))*(value-this.value);
  this.raw=value;this.t=time;return this.value;
 }
}
