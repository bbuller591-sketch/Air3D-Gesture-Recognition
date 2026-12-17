import {spawn} from 'node:child_process';
import fs from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import assert from 'node:assert/strict';
const delay=t=>new Promise(r=>setTimeout(r,t));
const profile=fs.mkdtempSync(join(tmpdir(),'air3d-recorder-'));
const browser=spawn('/usr/bin/google-chrome',[
 '--headless=new','--no-sandbox','--disable-dev-shm-usage',
 '--use-angle=swiftshader','--enable-unsafe-swiftshader',
 '--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows',
 '--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream',
 '--autoplay-policy=no-user-gesture-required',
 '--remote-debugging-port=18769','--remote-allow-origins=*',
 '--user-data-dir='+profile,'about:blank'
],{stdio:'ignore'});
let ws;
const errors=[],responses=[];
try {
 let tab;
 for(let i=0;i<80;i++){
  try{tab=(await(await fetch('http://127.0.0.1:18769/json/list')).json()).find(t=>t.type==='page');if(tab)break;}catch{}
  await delay(200);
 }
 assert(tab,'Chrome DevTools page did not start');
 ws=new WebSocket(tab.webSocketDebuggerUrl);
 await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});
 let seq=0;const pending=new Map();
 ws.onmessage=event=>{
  const msg=JSON.parse(event.data);
  if(msg.id&&pending.has(msg.id)){const [resolve,reject]=pending.get(msg.id);pending.delete(msg.id);msg.error?reject(msg.error):resolve(msg.result);}
  if(msg.method==='Runtime.exceptionThrown')errors.push(msg.params.exceptionDetails);
  if(msg.method==='Runtime.consoleAPICalled'&&msg.params.type==='error')errors.push(msg.params.args);
  if(msg.method==='Network.responseReceived')responses.push({url:msg.params.response.url,status:msg.params.response.status});
 };
 const call=(method,params={})=>new Promise((resolve,reject)=>{
  const id=++seq;const timer=setTimeout(()=>reject(Error(method+' timeout')),30000);
  pending.set(id,[value=>{clearTimeout(timer);resolve(value);},error=>{clearTimeout(timer);reject(error);}]);
  ws.send(JSON.stringify({id,method,params}));
 });
 const js=async expression=>{
  const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
  if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
 };
 await call('Runtime.enable');await call('Page.enable');await call('Network.enable');
 await call('Network.setCacheDisabled',{cacheDisabled:true});
 await call('Page.bringToFront');
 await call('Emulation.setFocusEmulationEnabled',{enabled:true});
 await call('Page.navigate',{url:'http://127.0.0.1:18766/air3d_live/'});
 await call('Page.bringToFront');
 for(let i=0;i<120;i++){await delay(250);if(await js('window.demo?.ready'))break;}
 assert(await js('window.demo?.ready'),await js("document.getElementById('status').textContent"));
 const cameraStarted=await js("(async()=>{document.getElementById('enable').click();document.getElementById('cam').click();return true;})()");
 assert(cameraStarted);
 for(let i=0;i<80;i++){
  await delay(250);
  if(await js("(()=>{const v=document.getElementById('video');return !!v.srcObject&&v.readyState>=2&&!v.paused;})()"))break;
 }
 const camera=await js("(()=>{const v=document.getElementById('video');return {readyState:v.readyState,paused:v.paused,hasStream:!!v.srcObject,width:v.videoWidth,height:v.videoHeight};})()");
 assert(camera.hasStream&&!camera.paused&&camera.width>0,JSON.stringify(camera));
 await js("document.getElementById('recStart').click();true");
 for(let i=0;i<120;i++){
  await delay(250);
  if(await js('window.demo.recordingFrameCount>=30'))break;
 }
 const recording=await js("({recording:window.demo.recording,status:document.getElementById('recStatus').textContent,timer:document.getElementById('recTimer').textContent,frames:window.demo.recordingFrameCount,hookCalls:window.demo.recorderHookCalls,recorderState:window.demo.recorderState,frameTime:window.demo.recordingFrameTimeMs,visibility:document.visibilityState,focus:document.hasFocus(),track:window.demo.recorderTrack,trackState:window.demo.captureTrackState,trackEnded:window.demo.recorderTrackEnded,manual:window.demo.recorderManualCapture,preview:document.getElementById('recPreviewSlot').contains(document.querySelector('#recPreviewSlot canvas')),sourceStatus:document.getElementById('status').textContent,videoPaused:document.getElementById('video').paused,videoReadyState:document.getElementById('video').readyState,videoTracks:document.getElementById('video').srcObject?.getVideoTracks().map(t=>({state:t.readyState,enabled:t.enabled,muted:t.muted})),recorderError:window.demo.recorderError,pauseEvent:window.demo.recorderVideoPauseEvent})");
 if(recording.track)delete recording.track.deviceId;
 console.log('RECORDING',JSON.stringify(recording));
 assert(recording.recording,JSON.stringify(recording));
 assert(recording.frames>=30,JSON.stringify(recording));
 await js("document.getElementById('recStop').click();true");
 for(let i=0;i<60;i++){
  await delay(250);
  if(await js("!!window.demo.recordingResult?.bytes"))break;
 }
 const result=await js("({result:window.demo.recordingResult,status:document.getElementById('recStatus').textContent,downloadDisabled:document.getElementById('recDownload').disabled,sceneFrames:window.demo?.samples})");
 const media=await js("(async()=>{const b=window.demo.recordingBlob;if(!b)throw Error('recording Blob missing');const u=URL.createObjectURL(b);const v=document.createElement('video');v.preload='metadata';v.src=u;await new Promise((resolve,reject)=>{v.onloadedmetadata=resolve;v.onerror=()=>reject(Error('recorded video metadata decode failed'));});await v.play();await new Promise(r=>setTimeout(r,700));const m={duration:Number.isFinite(v.duration)?v.duration:null,readyState:v.readyState,currentTime:v.currentTime,width:v.videoWidth,height:v.videoHeight};v.pause();URL.revokeObjectURL(u);return m;})()");
 if(result.result?.trackSettings)delete result.result.trackSettings.deviceId;
 if(result.result?.fileName)result.result.fileName='air3d-smoke-test.webm';
 assert(media.width===960&&media.height===540&&media.readyState>=2,JSON.stringify(media));
 assert(result.result?.bytes>10000,JSON.stringify(result));
 assert.equal(result.result.width,960);assert.equal(result.result.height,540);
 assert(result.result.mimeType.includes('webm')||result.result.mimeType.includes('mp4'));
 assert.equal(result.downloadDisabled,false);
 assert.equal(errors.length,0,JSON.stringify(errors));
 assert(responses.filter(r=>!r.url.endsWith('/favicon.ico')).every(r=>r.status===200||r.status===206||r.status===304),JSON.stringify(responses.filter(r=>r.status>=400)));
 const summary={passed:true,camera,recording,result,media,errors,resources:responses.length};
 fs.writeFileSync(new URL('./export/recorder_smoke_result.json',import.meta.url),JSON.stringify(summary,null,2));
 console.log(JSON.stringify(summary,null,2));
}catch(error){
 fs.writeFileSync(new URL('./export/recorder_smoke_result.json',import.meta.url),JSON.stringify({passed:false,error:String(error),errors,responses},null,2));
 throw error;
}finally{
 ws?.close();browser.kill('SIGTERM');await delay(600);fs.rmSync(profile,{recursive:true,force:true});
}
