const $=id=>document.getElementById(id),v=$('v'),view=$('view'),g=view.getContext('2d'),buf=document.createElement('canvas'),ctx=buf.getContext('2d',{willReadFrequently:true}),crop=document.createElement('canvas');
buf.width=buf.height=640;
let pose,obj,mp,net,links,loading,token=0,url,historyQ=[],kf=[],zones=[],lastZone=-10,last=-1,alarm=-1,log=[],clock=0;
async function init(){
 ort.env.wasm.numThreads=1;
 ort.env.wasm.wasmPaths=new URL('./',location.href).href;
 let {PoseLandmarker,FilesetResolver}=await import('./vision_bundle.mjs');
 links=PoseLandmarker.POSE_CONNECTIONS;
 net=await (await fetch('model.json')).json();
 pose=await ort.InferenceSession.create('./yolo11n-pose.onnx',{executionProviders:['wasm']});
 obj=await ort.InferenceSession.create('./yolo11n.onnx',{executionProviders:['wasm']});
 mp=await PoseLandmarker.createFromOptions(await FilesetResolver.forVisionTasks(new URL('./',location.href).href.replace(/\/$/,'')),{baseOptions:{modelAssetPath:'./pose_landmarker_lite.task'},runningMode:'IMAGE',numPoses:1,minPoseDetectionConfidence:.4,minPosePresenceConfidence:.4});
}
function tensor(){
 let w=view.width,h=view.height,r=640/Math.max(w,h),a=(640-w*r)/2,b=(640-h*r)/2;
 ctx.fillStyle='#727272';ctx.fillRect(0,0,640,640);ctx.drawImage(view,a,b,w*r,h*r);
 let px=ctx.getImageData(0,0,640,640).data,n=640*640,x=new Float32Array(3*n);
 for(let i=0;i<n;i++)for(let j=0;j<3;j++)x[i+j*n]=px[i*4+j]/255;
 return {input:new ort.Tensor('float32',x,[1,3,640,640]),r,a,b}
}
function iou(u,v){
 let w=Math.max(0,Math.min(u.x+u.w,v.x+v.w)-Math.max(u.x,v.x)),h=Math.max(0,Math.min(u.y+u.h,v.y+v.h)-Math.max(u.y,v.y));
 return w*h/(u.w*u.h+v.w*v.h-w*h)
}
async function detect(session,{input,r,a,b},classes){
 let y=(await session.run({[session.inputNames[0]]:input}))[session.outputNames[0]],n=y.dims[2],d=y.data,list=[];
 for(let k of classes)for(let i=0;i<n;i++){
 let conf=d[(k+4)*n+i];if(conf<.30)continue;
 let w=d[2*n+i]/r,h=d[3*n+i]/r,x=(d[i]-a)/r-w/2,y=(d[n+i]-b)/r-h/2;
 if(w>5&&h>5)list.push({k,x,y,w,h,conf})}
 let kept=[];for(let u of list.sort((a,b)=>b.conf-a.conf)){if(!kept.some(v=>iou(u,v)>.45))kept.push(u);if(kept.length>=8)break}
 return kept
}
function landmark(box,t){
 let {x,y,w,h}=box,pad=.15*Math.max(w,h),l=Math.max(0,Math.round(x-pad)),u=Math.max(0,Math.round(y-pad));
 crop.width=Math.max(1,Math.min(view.width,Math.round(x+w+pad))-l);crop.height=Math.max(1,Math.min(view.height,Math.round(y+h+pad))-u);
 crop.getContext('2d').drawImage(view,-l,-u);
 let a=mp.detect(crop).landmarks[0];if(!a)return;
 let m=a.map(z=>z.visibility>=.45&&z.x>=0&&z.x<=1&&z.y>=0&&z.y<=1),p=a.map(z=>[l+z.x*crop.width,u+z.y*crop.height]);
 let sides=[11,12].filter(i=>m[i]&&m[i+12]);if(!sides.length)return;
 p=smooth(kf,t,p,m,Math.max(w,h));
 let center=k=>mul(sides.map(i=>p[i+k]).reduce(add),1/sides.length),s=center(0),hip=center(12),c=mul(add(s,hip),.5);
 g.lineWidth=3;g.strokeStyle='#39f3d3';g.fillStyle='white';
 for(let {start:i,end:j} of links)if(m[i]&&m[j]){g.beginPath();g.moveTo(...p[i]);g.lineTo(...p[j]);g.stroke()}
 p.forEach((a,i)=>{if(m[i]){g.beginPath();g.arc(...a,3,0,7);g.fill()}});
 return {t,p,m,s,h:hip,c,box}
}
function assess(row){
 let {t,p,m,s,h,c,box}=row,angle=Math.atan2(Math.abs(s[0]-h[0]),Math.abs(s[1]-h[1]))*180/Math.PI;
 let inside=(z,v)=>v[0]>=z.x&&v[0]<=z.x+z.w&&v[1]>=z.y&&v[1]<=z.y+z.h;
 let zone=zones.find(z=>inside(z,s)&&inside(z,h)),bent=[23,24].some(i=>{
 if(!m[i]||!m[i+2]||!m[i+4])return false;
 let a=sub(p[i],p[i+2]),b=sub(p[i+4],p[i+2]);return (a[0]*b[0]+a[1]*b[1])/(len(a)*len(b))>Math.cos(130*Math.PI/180)});
 let prev=historyQ.at(-1),sit=bent&&angle<32&&zones.some(z=>inside(z,h));
 row.since=sit?prev?.since??t:null;row.angle=angle;
 let recent=historyQ.filter(r=>t-r.t<=.65),ref=recent.filter(r=>t-r.t>=.11).at(-1);
 row.down=ref?(c[1]-ref.c[1])/Math.max(12,dist(ref.s,ref.h))/(t-ref.t):0;
 let burst=row.down>1.65&&recent.some(r=>t-r.t<=.42&&t-r.t>=.045&&r.down>1.65);
 let drop=Math.max(0,...recent.filter(r=>t-r.t>=.12).map(r=>Math.max(s[1]-r.s[1],h[1]-r.h[1])/r.box.h));
 let prepared=historyQ.some(r=>t-r.t<=1.4&&r.since!=null&&r.t-r.since>=.32);
 let exit=recent.some(r=>r.zone&&r.rest&&c[1]>r.zone.y+r.zone.h&&(c[1]-r.c[1])>.32*dist(r.s,r.h));
 row.zone=zone;row.rest=!!zone&&angle>=47&&!burst&&(prepared||prev?.rest);
 historyQ.push(row);historyQ=historyQ.filter(r=>t-r.t<=2.25);
 let x=features(historyQ,t),prob=x?score(net,x):null;
 let turn=angle>=45&&recent.some(r=>angle-r.angle>=22);
 if(exit||(burst&&drop>=.18&&(turn||prob>=.8)&&!(zone&&prepared)))alarm=t+3;
 let label=t<alarm?'疑似跌倒，請確認':burst||drop>.2?'快速下降，請確認':row.rest?'疑似在家具上休息':angle>=45?'低姿態，請確認':prob==null?'收集姿態中':prob>=.8?'分數偏高，請確認':'未見明顯跌倒';
 $('angle').textContent=angle.toFixed(1)+'°';$('prob').textContent=prob==null?'—':prob.toFixed(3);$('points').textContent=m.filter(Boolean).length+' / 33';
 return [label,angle.toFixed(2),prob??'',drop.toFixed(3),row.down.toFixed(3)]
}
function reset(){historyQ=[];kf=[];for(let k of ['points','prob','angle'])$(k).textContent='—'}
async function frame(t,id){
 let x=tensor(),people=await detect(pose,x,[0]);if(id!==token)return;
 if(t-lastZone>=.55){let found=await detect(obj,x,[57,59]);if(id!==token)return;zones=found;lastZone=t}
 let prev=historyQ.at(-1);
 if(prev&&(t-prev.t>.65||iou(prev.box,people[0]||prev.box)<.08))reset();
 let r=people.length===1&&landmark(people[0],t),data;
 if(!r){reset();data=[people.length>1?'多人入鏡，暫停判讀':'未取得清楚姿態','','','','']}else data=assess(r);
 if(t<alarm)data[0]='疑似跌倒，請確認';
 $('status').textContent=data[0];$('status').className=t<alarm?'red':'';
 let names=[...new Set(zones.map(z=>z.k===57?'沙發':'床'))].join('、')||'未偵測到沙發或床';
 $('scene').textContent=names;g.strokeStyle='#ffcc40';g.lineWidth=3;for(let z of zones)g.strokeRect(z.x,z.y,z.w,z.h);
 log.push([t.toFixed(3),...data,names].join(','));if(log.length>20000)log.shift();$('csv').disabled=false;
}
function halt(){token++;v.pause();v.srcObject?.getTracks().forEach(t=>t.stop());v.srcObject=null;v.removeAttribute('src');if(url)URL.revokeObjectURL(url);url=null}
function stop(){halt();$('msg').textContent='已停止，畫面保留最後分析結果。'}
$('stop').onclick=stop;window.addEventListener('pagehide',halt);
async function start(file){
 halt();let id=token;reset();zones=[];lastZone=-10;alarm=-1;last=-1;log=[];$('csv').disabled=true;
 $('status').className='';$('status').textContent='準備中';$('scene').textContent='—';g.clearRect(0,0,view.width,view.height);$('hint').hidden=false;$('hint').textContent='正在載入模型…';$('msg').textContent='請稍候，首次載入需要一些時間。';
 try{
 if(file)v.src=url=URL.createObjectURL(file);
 else{let stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:$('facing').value},width:{ideal:960}},audio:false});if(id!==token){stream.getTracks().forEach(x=>x.stop());return}v.srcObject=stream}
 await (loading??=init().catch(e=>{loading=null;throw e}));if(id!==token)return;
 await v.play();if(file)v.pause();if(id!==token)return;
 let ratio=Math.min(1,960/Math.max(v.videoWidth,v.videoHeight));view.width=Math.round(v.videoWidth*ratio);view.height=Math.round(v.videoHeight*ratio);
 $('hint').hidden=true;$('msg').textContent='分析中 · 請保持鏡頭固定';clock=performance.now();
 if(file&&Number.isFinite(v.duration)){
 for(let i=0;id===token&&i/12<v.duration;i++){
 let t=i/12;
 await new Promise((resolve,reject)=>{
 let timer=setTimeout(()=>{v.onseeked=null;reject(Error("影片讀取逾時"))},12000);
 v.onseeked=()=>{clearTimeout(timer);v.onseeked=null;resolve()};v.currentTime=t});
 if(id!==token)return;
 $('msg').textContent='影片分析中 '+t.toFixed(1)+' / '+v.duration.toFixed(1)+' 秒';
 g.drawImage(v,0,0,view.width,view.height);await frame(t,id)
 }
 }else{if(file)await v.play();
 while(id===token&&!v.ended){
 if(v.readyState>=2&&v.currentTime!==last){
 last=v.currentTime;g.drawImage(v,0,0,view.width,view.height);
 await frame(file?last:(performance.now()-clock)/1000,id)}
 await new Promise(requestAnimationFrame)}}
 if(id===token){halt();$('msg').textContent='影片結束，可下載 CSV。'}
 }catch(e){if(id!==token)return;halt();$('status').textContent='無法啟動';$('hint').hidden=false;$('hint').textContent='請檢查權限、影片格式及模型檔案';$('msg').textContent=String(e);console.error(e)}
}
$('start').onclick=()=>start(null);$('file').onchange=e=>{let f=e.target.files[0];if(f)start(f);e.target.value=''};
$('csv').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufefftime_s,status,tilt_deg,fall_score,drop_ratio,down_torso_per_s,furniture\n'+log.join('\n')],{type:'text/csv'}));a.download='pose.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)}
