// Colab B2/B3 rule port. All positions are image pixels, times are seconds.
const behaviorNames={
 NORMAL:'正常活動', ACQUIRING:'收集姿態中', LYING_DOWN:'主動躺下',
 SOFA_REST:'沙發休息', BED_REST:'床上休息', FALL:'疑似跌倒',
 CHECK_AFTER_FALL:'跌倒後待確認', UNCERTAIN:'不確定，請確認',
 'LOW POSE':'低姿態，請確認', 'POSE UNCERTAIN':'姿態不清楚', MULTIPLE:'多人入鏡，暫停判讀'
};
function preparation(p,m,h,joints=[[23,25,27,15],[24,26,28,16]]){
 let angles=[],near=[];
 for(const [a,b,c,d] of joints){
  if(m[a]&&m[b]&&m[c]){
   let u=sub(p[a],p[b]),v=sub(p[c],p[b]),n=len(u)*len(v);
   if(n>1e-6)angles.push(Math.acos(clip((u[0]*v[0]+u[1]*v[1])/n,1))*180/Math.PI);
  }
  if(m[a]&&m[b]&&m[d])near.push(p[d][1]>=p[a][1]&&dist(p[d],p[b])<=.32*h);
 }
 return [angles.length?Math.min(...angles):null,near.length?near.some(Boolean):null];
}
function baseStep(q,r){
 let {t,s,h,box,p,m}=r;
 while(q.length&&t-q[0].t>1.6)q.shift();
 let tilt=Math.atan2(Math.abs(s[0]-h[0]),Math.max(Math.abs(s[1]-h[1]),1e-6))*180/Math.PI,
 aspect=box.w/box.h,low=tilt>=45||aspect>=1;
 let [knee,wrist]=preparation(p,m,box.h,r.joints);
 let recent=q.filter(a=>t-a.t>=.12&&t-a.t<=.65),rapid=false,drop=0;
 for(let a of recent){
  let d=Math.max(s[1]-a.s[1],h[1]-a.h[1])/a.height;
  drop=Math.max(drop,d);
  let turned=tilt>=45&&tilt-a.tilt>=22,flattened=box.h<=.72*a.height&&aspect>=.78&&aspect>=1.35*a.aspect;
  if(d>=.20&&(turned||flattened))rapid=true;
 }
 let started=null,last=null,prepared=false,possible=false;
 for(let a of q){
  if(!a.preparing){started=last=null;continue}
  if(t-a.t>=.15)possible=true;
  if(last===null||a.t-last>.20)started=a.t;
  last=a.t;
  if(t-a.t>=.15&&a.t-started>=.12)prepared=true;
 }
 let observed=knee!==null&&wrist!==null,prev=q.at(-1)?.label,label;
 if((low||rapid)&&(prepared||prev==='LYING_DOWN'))label='LYING_DOWN';
 else if(rapid)label=observed&&recent.some(a=>a.observed)&&!possible?'FALL':'UNCERTAIN';
 else if(low)label=prev==='UNCERTAIN'?'UNCERTAIN':'LOW POSE';
 else label=recent.length?'NORMAL':'ACQUIRING';
 q.push({t,s,h,height:box.h,tilt,aspect,observed,preparing:tilt<=35&&knee!==null&&knee<=125&&wrist===true,label});
 return {label,tilt,drop,knee,wrist,prepared};
}
function nearestSupport(zones,c){
 const cost=z=>Math.max(z.x-c[0],0,c[0]-z.x-z.w)**2+Math.max(z.y-c[1],0,c[1]-z.y-z.h)**2;
 return zones.reduce((a,b)=>!a||cost(b)<cost(a)?b:a,null);
}
function supportStep(q,r,b,z){
 let {t,s,h,c,p,m}=r,{tilt:angle,knee,prepared,label:base}=b;
 if(q.length&&t-q.at(-1).t>.30)q.length=0;
 while(q.length&&t-q[0].t>2)q.shift();
 let scale=Math.max(12,dist(s,h)),prev=q.at(-1),ref=[...q].reverse().find(a=>t-a.t>=.11);
 let speed=null,down=0;
 if(ref&&t-ref.t<=.38){let denom=ref.scale*(t-ref.t);speed=dist(c,ref.c)/denom;down=(c[1]-ref.c[1])/denom}
 let within=(p,margin=0)=>!!z&&p[0]>=z.x-margin&&p[0]<=z.x+z.w+margin&&p[1]>=z.y-margin&&p[1]<=z.y+z.h+margin;
 let inside=within(c)&&within(h,.12*scale)&&within(s,.12*scale),flat=angle>=47,seated=within(h)&&angle<32&&knee!==null&&knee<130;
 let row={t,c,scale,inside,flat,seated,down,angle,rest:false,alarm:false};
 let recent=q.filter(a=>t-a.t<=.65),seatedBefore=q.some(a=>t-a.t<=1.4&&a.seated&&a.sitDuration>=.32);
 row.sitDuration=seated&&prev?.seated?prev.sitDuration+t-prev.t:0;
 let supported=recent.filter(a=>a.rest||a.sitDuration>=.32);
 let exit=!!z&&!inside&&c[1]>z.y+z.h&&supported.some(a=>(c[1]-a.c[1])/a.scale>.32);
 let fast=down>1.65||recent.some(a=>a.down>1.65);
 let evidence=recent.filter(a=>t-a.t<=.42&&a.down>1.65);if(down>1.65)evidence.push(row);
 let burst=evidence.length>=2&&evidence.at(-1).t-evidence[0].t>=.045;
 let approach=!!z&&within(h,.18*scale)&&within(c,.45*scale)&&c[1]<=z.y+z.h;
 let steady=inside&&flat&&speed!==null&&speed<.42;
 row.steady=steady;row.stillSince=steady&&prev?.steady?prev.stillSince:t;
 let controlled=prepared||seatedBefore||base==='LYING_DOWN',lastRest=!!prev?.rest;
 let locked=!!prev?.alarm&&(flat||angle>32||!['NORMAL','ACQUIRING'].includes(base));
 let label=base,reason='base';
 if(exit){label='FALL';reason='sofa_exit_drop'}
 else if(locked){label='CHECK_AFTER_FALL';reason='prior_fall'}
 else if((inside||approach)&&(flat||['FALL','UNCERTAIN','LYING_DOWN','LOW POSE'].includes(base))){
  if(burst&&!controlled&&(base==='FALL'||(flat&&recent.some(a=>a.angle<32)))){label='FALL';reason='rapid_unprepared'}
  else if(fast&&!lastRest){label='UNCERTAIN';reason='fast_on_sofa'}
  else if(inside&&flat&&(controlled||lastRest||(steady&&t-row.stillSince>=.45))){label='SOFA_REST';reason=controlled?'controlled':'stable_on_sofa'}
  else{label='UNCERTAIN';reason='verify_sofa'}
 }
 if(label==='FALL'&&reason==='base'&&!burst){label='UNCERTAIN';reason='no_sustained_drop'}
 if(reason==='base'&&burst)reason='motion_burst';
 row.rest=label==='SOFA_REST';row.alarm=label==='FALL'||locked;q.push(row);
 return {label,reason,inside,down,speed};
}
function fuseBehavior(rule,prob,angle,drop){
 let {label,reason}=rule;
 if(['sofa_exit_drop','prior_fall','rapid_unprepared'].includes(reason))return label;
 if(label==='SOFA_REST')return label;
 if(['fast_on_sofa','verify_sofa','no_sustained_drop'].includes(reason))return 'UNCERTAIN';
 if(prob!==null&&prob>=.80&&(angle>=40||drop>=.18)){
  if(reason==='motion_burst'&&drop>=.18&&label!=='LYING_DOWN')return 'FALL';
  if(!['NORMAL','LYING_DOWN','FALL'].includes(label))return 'UNCERTAIN';
 }
 return label;
}
