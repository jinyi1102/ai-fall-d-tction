const sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length,
 sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),
 mul=(a,k)=>a.map(x=>x*k),len=a=>Math.hypot(...a),dist=(a,b)=>len(sub(a,b)),
 clip=(a,k)=>Math.min(k,Math.max(-k,a)),seq=n=>Array.from({length:n},(_,i)=>i);
function smooth(state,t,p,m,size){
 return p.map((z,i)=>{
 if(!m[i])return z;
 const old=state[i],dt=t-old?.t;
 let x=z,v=[0,0],a=(.015*size)**2,b=0,c=(1.5*size)**2;
 if(dt>0&&dt<=.3){
 const q=(10*size)**2,A=old.a+2*dt*old.b+dt*dt*old.c+dt**4*q/4,B=old.b+dt*old.c+dt**3*q/2,C=old.c+dt*dt*q,R=A+(.012*size)**2;
 x=add(old.x,mul(old.v,dt));let e=sub(z,x);
 v=add(old.v,mul(e,B/R));x=add(x,mul(e,A/R));a=A-A*A/R;b=B-A*B/R;c=C-B*B/R
 }
 state[i]={t,x,v,a,b,c};return x})
}
function features(history,t){
 if(!history.length||t-history[0].t<23/12-.045)return;
 let q=[];
 for(let j=23;j>=0;j--){
 let target=t-j/12,d=r=>Math.abs(r.t-target),r=history.reduce((a,b)=>d(a)<=d(b)?a:b);
 if(d(r)>.105)return;q.push(r)}
 if(mean(q.flatMap(r=>[11,12,23,24].map(i=>+r.m[i])))<.72)return;
 let sizes=q.map(r=>dist(r.s,r.h)).sort((a,b)=>a-b),scale=Math.max(12,(sizes[11]+sizes[12])/2);
 return q.map(({p,m,c},j)=>{
 let prev=q[j-1],vel=[-1,0,25,26].map(i=>!prev?[0,0]:i<0?mul(sub(c,prev.c),12/scale):m[i]&&prev.m[i]?mul(sub(p[i],prev.p[i]),12/scale):[0,0]);
 return [...p.flatMap((v,i)=>m[i]?mul(sub(v,c),1/scale):[0,0]),...m.map(Number),...vel.flat(),...vel.map(len),...mul(sub(c,q[0].c),1/scale)].map(x=>clip(x,10))})
}
function score(p,x){
 const linear=(a,w)=>{let y=Array(w[0].length).fill(0);for(let i=0;i<a.length;i++)for(let j=0;j<y.length;j++)y[j]+=a[i]*w[i][j];return y},
 norm=a=>{let u=mean(a),b=a.map(x=>x-u);return mul(b,1/Math.sqrt(mean(b.map(x=>x*x))+1e-5))},
 soft=a=>{let m=Math.max(...a),z=a.map(v=>Math.exp(v-m));return mul(z,1/sum(z))};
 let base=x.map((a,t)=>linear(a.map((v,i)=>clip((v-p.mu[i])/p.sd[i],6)),p.embed).map((v,i)=>v+(i%2?Math.cos:Math.sin)(t/10000**((i-i%2)/32))));
 let qkv=base.map(a=>linear(norm(a),p.qkv));
 let z=base.map((a,t)=>{
 let mix=Array(32).fill(0);
 for(let h=0;h<32;h+=8){
 let weights=soft(qkv.map(k=>{let s=0;for(let j=h;j<h+8;j++)s+=qkv[t][j]*k[32+j];return s/Math.sqrt(8)}));
 qkv.forEach((v,i)=>{for(let j=h;j<h+8;j++)mix[j]+=weights[i]*v[j+64]})}
 let r=add(a,linear(mix,p.out));
 return norm(add(r,linear(linear(norm(r),p.ff).map(v=>Math.max(0,v)),p.proj)))});
 return soft(add(linear(mul(z.reduce(add),1/z.length),p.cls),p.bias))[1]
}
