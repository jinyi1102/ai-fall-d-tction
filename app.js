const $=id=>document.getElementById(id),v=$('v'),view=$('view'),g=view.getContext('2d'),buf=document.createElement('canvas'),ctx=buf.getContext('2d',{willReadFrequently:true}),crop=document.createElement('canvas'),raw=document.createElement('canvas');
buf.width=buf.height=640;
let pose,obj,mp,net,links,loading,token=0,url,tracks=new Map(),nextID=1,zones=[],manual=null,items=[],lastZone=-10,last=-1,log=[],eventLog=[],objectLog=[],clock=0,active=false,picking=false,corners=[],recorder=null,videoBlob=null;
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
const COCO='person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush'.split('|');
const YLINK=[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
async function detect(session,{input,r,a,b},isPose){
 let y=(await session.run({[session.inputNames[0]]:input}))[session.outputNames[0]],n=y.dims[2],d=y.data,list=[];
 if(y.dims[1] !== (isPose?56:84))throw Error('Unexpected YOLO tensor '+y.dims);
 for(let i=0;i<n;i++){
  let k=0,conf=d[4*n+i];
  if(!isPose)for(let j=1;j<80;j++)if(d[(j+4)*n+i]>conf){conf=d[(j+4)*n+i];k=j}
  if(conf<(isPose?.22:.30)||(!isPose&&k===0))continue;
  let w=d[2*n+i]/r,h=d[3*n+i]/r,x=(d[i]-a)/r-w/2,y=(d[n+i]-b)/r-h/2;
  let right=Math.min(view.width,x+w),bottom=Math.min(view.height,y+h);x=Math.max(0,x);y=Math.max(0,y);w=right-x;h=bottom-y;
  if(w<12||h<12)continue;
  let box={k,x,y,w,h,conf};
  if(isPose){box.p=Array.from({length:17},(_,j)=>[(d[(5+3*j)*n+i]-a)/r,(d[(6+3*j)*n+i]-b)/r]);box.m=Array.from({length:17},(_,j)=>d[(7+3*j)*n+i]>=.45)}
  list.push(box);
 }
 let kept=[];for(let u of list.sort((a,b)=>b.conf-a.conf)){if(!kept.some(v=>u.k===v.k&&iou(u,v)>.45))kept.push(u);if(kept.length>=(isPose?12:40))break}
 return kept;
}
function state(){return {kf:[],base:[],support:[],seq:[],last:-Infinity}}
function centerBox(b){return [b.x+b.w/2,b.y+b.h/2]}
function associate(people,t){
 for(let [id,tr] of tracks)if(t-tr.seen>3)tracks.delete(id);
 let candidates=[];
 for(let b of people)for(let tr of tracks.values()){
  let overlap=iou(b,tr.box),d=dist(centerBox(b),centerBox(tr.box))/Math.max(b.h,b.w,tr.box.h,tr.box.w);
  if(t-tr.seen<=.75&&(overlap>=.08||d<=.55))candidates.push({b,tr,cost:1-overlap+d});
 }
 let assigned=new Map(),used=new Set();
 for(let {b,tr} of candidates.sort((a,b)=>a.cost-b.cost))if(!assigned.has(b)&&!used.has(tr.id)){assigned.set(b,tr);used.add(tr.id)}
 return people.map(b=>{
  let tr=assigned.get(b);
  if(!tr){tr={id:nextID++,mp:state(),yo:state(),alarm:-1};tracks.set(tr.id,tr)}
  tr.box=b;tr.seen=t;return tr;
 });
}
function poseRow(box,t,p,m,st,source){
 let shoulders=source==='MediaPipe'?[11,12]:[5,6],hips=source==='MediaPipe'?[23,24]:[11,12],sides=[0,1].filter(i=>m[shoulders[i]]&&m[hips[i]]);
 if(!sides.length)return null;
 if(t-st.last>.30){st.kf=[];st.base=[];st.support=[];st.seq=[]}
 st.last=t;p=smooth(st.kf,t,p,m,Math.max(box.w,box.h));
 let center=indices=>mul(sides.map(i=>p[indices[i]]).reduce(add),1/sides.length),s=center(shoulders),h=center(hips),c=mul(add(s,h),.5);
 return {t,p,m,s,h,c,box,joints:source==='MediaPipe'?[[23,25,27,15],[24,26,28,16]]:[[11,13,15,9],[12,14,16,10]]};
}
function landmark(box,t,st){
 let {x,y,w,h}=box,pad=.15*Math.max(w,h),l=Math.max(0,Math.round(x-pad)),u=Math.max(0,Math.round(y-pad));
 crop.width=Math.max(1,Math.min(view.width,Math.round(x+w+pad))-l);crop.height=Math.max(1,Math.min(view.height,Math.round(y+h+pad))-u);
 crop.getContext('2d').drawImage(raw,-l,-u);
 let a=mp.detect(crop).landmarks[0];if(!a)return null;
 let m=a.map(z=>z.visibility>=.45&&z.x>=0&&z.x<=1&&z.y>=0&&z.y<=1),p=a.map(z=>[l+z.x*crop.width,u+z.y*crop.height]);
 return poseRow(box,t,p,m,st,'MediaPipe');
}
function skeleton(row,source){
 if(!row)return;let {p,m}=row;
 g.lineWidth=3;g.strokeStyle=source==='MediaPipe'?'#39f3d3':'#9cafff';g.fillStyle='white';
 for(let [i,j] of (source==='MediaPipe'?links.map(z=>[z.start,z.end]):YLINK))if(m[i]&&m[j]){g.beginPath();g.moveTo(...p[i]);g.lineTo(...p[j]);g.stroke()}
 p.forEach((a,i)=>{if(m[i]){g.beginPath();g.arc(...a,3,0,7);g.fill()}});
}
function assess(row,st){
 let base=baseStep(st.base,row),zone=nearestSupport(manual===null?zones:manual,row.c),rule=supportStep(st.support,row,base,zone);
 return {base,rule,zone};
}
function classify(tr,t){
 let box=tr.box,mrow=landmark(box,t,tr.mp),yrow=poseRow(box,t,box.p,box.m,tr.yo,'YOLO');
 let m=mrow?assess(mrow,tr.mp):null,y=yrow?assess(yrow,tr.yo):null,prob=null;
 if(mrow){
  let q=tr.mp.seq;if(q.length&&t-q.at(-1).t>.25)q.length=0;q.push(mrow);while(q.length&&t-q[0].t>2.25)q.shift();
  let x=features(q,t);if(x)prob=score(net,x);
 }
 let chosen=m||y,source=m?'MediaPipe':y?'YOLO':'';
 if(m&&y&&((m.base.label==='ACQUIRING'&&y.base.label!=='ACQUIRING')||(m.base.label==='UNCERTAIN'&&(m.base.knee===null||m.base.wrist===null)&&['FALL','LYING_DOWN'].includes(y.base.label)))){chosen=y;source='YOLO'}
 skeleton(mrow||yrow,mrow?'MediaPipe':'YOLO');
 let label='POSE UNCERTAIN',base={},rule={},zone=null;
 if(chosen){({base,rule,zone}=chosen);label=fuseBehavior(rule,prob,base.tilt,base.drop);
  if(label==='SOFA_REST'&&zone?.k===59)label='BED_REST';
  if(label==='FALL'&&t>=tr.alarm){tr.alarm=t+3;eventLog.push([t.toFixed(3),tr.id,source,base.tilt.toFixed(2),base.drop.toFixed(3),rule.reason])}
 }
 if(t<tr.alarm)label='FALL';
 return {id:tr.id,box,label,source,prob,base,rule,zone,points:mrow?mrow.m.filter(Boolean).length:0};
}
function drawBehavior(d){
 let {id,label,box}=d,urgent=label==='FALL',warning=['UNCERTAIN','LOW POSE','CHECK_AFTER_FALL','POSE UNCERTAIN','ACQUIRING'].includes(label),color=urgent?'#dc2626':warning?'#f59e0b':'#079669';
 g.strokeStyle=color;g.lineWidth=urgent?5:3;g.strokeRect(box.x,box.y,box.w,box.h);
 let text='ID '+id+' | '+label+' | '+(behaviorNames[label]||label),size=Math.max(12,Math.min(19,view.width/38));
 g.font='bold '+size+'px system-ui';g.textBaseline='middle';
 let w=Math.min(view.width-4,g.measureText(text).width+12),x=Math.max(2,Math.min(box.x,view.width-w-2)),y=Math.max(2,box.y-size-12);
 g.fillStyle=color;g.fillRect(x,y,w,size+10);g.fillStyle=warning?'#152018':'#fff';g.fillText(text,x+6,y+(size+10)/2,w-12);
}
function drawObject(z){
 let color=z.k===57||z.k===59?'#ffcc40':'#7fbbfa';
 g.strokeStyle=color;g.lineWidth=2;g.strokeRect(z.x,z.y,z.w,z.h);g.font='13px system-ui';g.fillStyle=color;g.textBaseline='bottom';g.fillText((z.manual?'manual ': '')+COCO[z.k]+' '+z.conf.toFixed(2),z.x,Math.max(15,z.y));
}
function recordRows(d,t){
 const {id,label,source,prob,base,rule,zone,points}=d;
 log.push([t.toFixed(3),id,label,source,points,base.tilt?.toFixed(2)??'',prob?.toFixed(5)??'',base.drop?.toFixed(3)??'',rule.down?.toFixed(3)??'',rule.reason??'',base.knee?.toFixed(1)??'',base.prepared==null?'':+base.prepared,rule.inside?COCO[zone?.k]:'']);
 if(log.length>50000)log.shift();
}
async function frame(t,id){
 raw.width=view.width;raw.height=view.height;raw.getContext('2d').drawImage(view,0,0);
 let x=tensor(),people=await detect(pose,x,true);if(id!==token)return;
 if(t-lastZone>=.4){
  items=await detect(obj,x,false);if(id!==token)return;
  for(let z of items)objectLog.push([t.toFixed(3),COCO[z.k],z.conf.toFixed(4),z.x.toFixed(1),z.y.toFixed(1),(z.x+z.w).toFixed(1),(z.y+z.h).toFixed(1)]);
  for(let k of [57,59]){let found=items.filter(z=>z.k===k).map(z=>({...z,seen:t}));if(found.length)zones=[...zones.filter(z=>z.k!==k),...found]}
  lastZone=t;
 }
 zones=zones.filter(z=>t-z.seen<=2);
 for(let z of [...items.filter(z=>![57,59].includes(z.k)),...(manual===null?zones:manual)])drawObject(z);
 let results=associate(people,t).map(tr=>classify(tr,t));
 for(let d of results){drawBehavior(d);recordRows(d,t)}
 let worst=results.find(d=>d.label==='FALL')||results.find(d=>d.label==='CHECK_AFTER_FALL')||results[0],label=worst?.label||'POSE UNCERTAIN';
 $('status').textContent=results.length?(behaviorNames[label]||label)+' · '+label+' (ID '+worst.id+')':'未取得清楚姿態';
 $('status').className=label==='FALL'?'red':['UNCERTAIN','LOW POSE','CHECK_AFTER_FALL','POSE UNCERTAIN','ACQUIRING'].includes(label)?'amber':'';
 $('angle').textContent=worst?.base.tilt!=null?worst.base.tilt.toFixed(1)+'°':'—';
 $('prob').textContent=worst?.prob!=null?worst.prob.toFixed(3):'—';
 $('points').textContent=worst?worst.points+' / 33 · '+worst.source:'—';
 $('scene').textContent=[...new Set(items.map(z=>COCO[z.k]).concat((manual===null?zones:manual).map(z=>COCO[z.k])))].join('、')||'—';
 $('people').textContent=results.map(d=>'ID '+d.id+': '+d.label).join('  ·  ')||'—';
 $('events').textContent=eventLog.length;
 for(let k of ['csv','eventCsv','objectCsv'])$(k).disabled=false;
}
function halt(){token++;active=false;picking=false;corners=[];finishRecording();v.pause();v.srcObject?.getTracks().forEach(t=>t.stop());v.srcObject=null;v.removeAttribute('src');if(url)URL.revokeObjectURL(url);url=null}
function stop(){halt();$('msg').textContent='已停止，畫面保留最後分析結果。'}
$('stop').onclick=stop;window.addEventListener('pagehide',halt);
async function start(file){
 halt();recorder=null;$("record").textContent="錄製分析畫面";let id=token;tracks.clear();nextID=1;zones=[];manual=null;items=[];lastZone=-10;last=-1;log=[];eventLog=[];objectLog=[];videoBlob=null;for(let k of ['csv','eventCsv','objectCsv','saveVideo'])$(k).disabled=true;for(let k of ['points','prob','angle','people'])$(k).textContent='—';$('events').textContent='0';
 $('status').className='';$('status').textContent='準備中';$('scene').textContent='—';g.clearRect(0,0,view.width,view.height);$('hint').hidden=false;$('hint').textContent='正在載入模型…';$('msg').textContent='請稍候，首次載入需要一些時間。';
 try{
 if(file)v.src=url=URL.createObjectURL(file);
 else{let stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:$('facing').value},width:{ideal:960}},audio:false});if(id!==token){stream.getTracks().forEach(x=>x.stop());return}v.srcObject=stream}
 await (loading??=init().catch(e=>{loading=null;throw e}));if(id!==token)return;
 await v.play();if(file)v.pause();if(id!==token)return;
 let ratio=Math.min(1,960/Math.max(v.videoWidth,v.videoHeight));view.width=Math.round(v.videoWidth*ratio);view.height=Math.round(v.videoHeight*ratio);
 $('hint').hidden=true;$('msg').textContent='分析中 · 請保持鏡頭固定';clock=performance.now();active=true;
 if(file&&Number.isFinite(v.duration)){
 for(let i=0;id===token&&i/12<v.duration;i++){
 let t=i/12;while(picking&&id===token)await new Promise(requestAnimationFrame);if(id!==token)return;
 if(Math.abs(v.currentTime-t)>.001||v.readyState<2)await new Promise((resolve,reject)=>{
 let timer=setTimeout(()=>{v.onseeked=null;reject(Error("影片讀取逾時"))},12000);
 v.onseeked=()=>{clearTimeout(timer);v.onseeked=null;resolve()};v.currentTime=t});
 if(id!==token)return;
 $('msg').textContent='影片分析中 '+t.toFixed(1)+' / '+v.duration.toFixed(1)+' 秒';
 g.drawImage(v,0,0,view.width,view.height);await frame(t,id)
 }
 }else{if(file)await v.play();
 while(id===token&&!v.ended){
 if(!picking&&v.readyState>=2&&v.currentTime!==last){
 last=v.currentTime;g.drawImage(v,0,0,view.width,view.height);
 await frame(last,id)}
 await new Promise(requestAnimationFrame)}}
 if(id===token){halt();$('msg').textContent='影片結束，可下載 CSV。'}
 }catch(e){if(id!==token)return;halt();$('status').textContent='無法啟動';$('hint').hidden=false;$('hint').textContent='請檢查權限、影片格式及模型檔案';$('msg').textContent=String(e);console.error(e)}
}
$('start').onclick=()=>start(null);$('file').onchange=e=>{let f=e.target.files[0];if(f)start(f);e.target.value=''};
function download(name,blob){let a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)}
function saveCsv(name,header,rows){download(name,new Blob(['\ufeff'+header+'\n'+rows.map(r=>r.join(',')).join('\n')],{type:'text/csv'}))}
$('csv').onclick=()=>saveCsv('pose_metrics.csv','time_s,track_id,label,pose_source,visible_mp_points,tilt_deg,p_fall,max_drop_fraction,down_C,decision_reason,knee_angle_deg,preparation_seen,support',log);
$('eventCsv').onclick=()=>saveCsv('fall_events.csv','time_s,track_id,pose_source,tilt_deg,max_drop_fraction,decision_reason',eventLog);
$('objectCsv').onclick=()=>saveCsv('objects.csv','time_s,object,confidence,x1,y1,x2,y2',objectLog);
$('pick').onclick=()=>{if(!active||!raw.width)return;picking=true;corners=[];$('msg').textContent='點選沙發或床的兩個對角';};
$('auto').onclick=()=>{manual=null;picking=false;corners=[];$('msg').textContent='使用 YOLO 自動區域'};
view.addEventListener('click',e=>{
 if(!picking)return;
 let r=view.getBoundingClientRect(),scale=Math.min(r.width/view.width,r.height/view.height),x=(e.clientX-r.left-(r.width-view.width*scale)/2)/scale,y=(e.clientY-r.top-(r.height-view.height*scale)/2)/scale;
 if(x<0||x>view.width||y<0||y>view.height)return;
 corners.push([x,y]);g.fillStyle='yellow';g.fillRect(x-4,y-4,8,8);
 if(corners.length===2){let [[x1,y1],[x2,y2]]=corners,w=Math.abs(x2-x1),h=Math.abs(y2-y1);
  if(w<10||h<10){corners=[];$('msg').textContent='區域太小，請再選兩點';return}
  manual=[{k:Number($('supportKind').value),x:Math.min(x1,x2),y:Math.min(y1,y2),w,h,conf:1,manual:true}];picking=false;corners=[];drawObject(manual[0]);$('msg').textContent='已設定手動區域';
 }
});
function finishRecording(){if(recorder&&recorder.state!=='inactive')recorder.stop()}
$('record').onclick=()=>{
 if(recorder&&recorder.state!=='inactive'){finishRecording();return}
 if(!active||!view.captureStream||!window.MediaRecorder){$('msg').textContent='目前瀏覽器不支援錄製，或尚未開始分析';return}
 try{
  let stream=view.captureStream(12),chunks=[],r=new MediaRecorder(stream);recorder=r;videoBlob=null;$('saveVideo').disabled=true;
  r.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
  r.onstop=()=>{stream.getTracks().forEach(t=>t.stop());if(recorder!==r)return;videoBlob=new Blob(chunks,{type:r.mimeType});$('saveVideo').disabled=!videoBlob.size;$('record').textContent='錄製分析畫面'};
  r.start(1000);$('record').textContent='停止錄製';
 }catch(e){$('msg').textContent=String(e)}
};
$('saveVideo').onclick=()=>{if(videoBlob)download('analysis.'+(videoBlob.type.includes('mp4')?'mp4':'webm'),videoBlob)};
