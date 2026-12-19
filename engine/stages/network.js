// Stage "network": XOR truth table, a 2-2-1 network with weights, forward-pass values per example, recap, backprop teaser (ML, Line by Line part 14).
// SPEC.sp: ev [{x:[a,b],s:[..],h:[..],y,tin,ts,th,ty}], res [4 chip times], term [2 lines], tab [4 times], scenes, at
(function(){
const IN=[[130,345],[130,435]],HD=[[360,345],[360,435]],OU=[[590,390]],R=25;
const W1=[[1,1],[1,1]],W2=[1,-2],B1=[0,-1];
function dot(x,y,r,col,a,glow=8){if(a<=0)return;C.save();C.globalAlpha*=a;C.beginPath();C.arc(x,y,r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=glow;C.fill();C.restore();}
function edge(p,q,col,a,w=1.8){if(a<=0)return;C.save();C.globalAlpha*=a;C.strokeStyle=col;C.lineWidth=w;C.beginPath();C.moveTo(p[0]+R,p[1]+(q[1]-p[1])*.0);C.lineTo(q[0]-R,q[1]);C.stroke();C.restore();}
function pulse(p,q,u,col,a){if(u<=0||u>=1)return;dot(lerp(p[0]+R,q[0]-R,u),lerp(p[1],q[1],u),5,col,a,10);}
function node(p,col,a,label,o={}){if(a<=0)return;C.save();C.globalAlpha*=a;C.beginPath();C.arc(p[0],p[1],R,0,7);C.fillStyle='#0b1017';C.fill();C.lineWidth=2.4;C.strokeStyle=col;C.stroke();C.restore();txt(label,p[0],p[1]+1,{size:o.size||19,w:700,color:o.color||K.white,a:a*(o.ta??1)});}
function wlab(p,q,t,s,col,a){if(a<=0)return;const x=lerp(p[0]+R,q[0]-R,t),y=lerp(p[1],q[1],t);C.save();C.globalAlpha*=a;rr(x-12,y-11,24,22,5);C.fillStyle='#0b1017';C.fill();C.lineWidth=1.3;C.strokeStyle=hexA(col,.8);C.stroke();C.restore();txt(s,x,y+1,{size:13,w:700,color:col,a});}
const fmt=v=>v<0?'\u2212'+(-v):''+v;
// drawNet: g = alpha, t* = reveal times, cur = example currently shown (or null), back = reverse flow (teaser)
function drawNet(T,g,o){
  const {tw1,tb1,tw2,trelu,ex,back,t0}=o;
  const e1=g*prog(T,tw1,tw1+.7),e2=g*prog(T,tw2,tw2+.7);
  // edges
  IN.forEach((p,i)=>HD.forEach((q,j)=>edge(p,q,hexA(K.x,.55),e1)));
  HD.forEach((p,i)=>edge(p,OU[0],hexA(K.seen,.6),e2));
  IN.forEach((p,i)=>HD.forEach((q,j)=>wlab(p,q,i==j?.3:.7,fmt(W1[i][j]),K.x,e1*prog(T,tw1+.4,tw1+.9))));
  HD.forEach((p,i)=>wlab(p,OU[0],.45,fmt(W2[i]),K.seen,e2*prog(T,tw2+.4,tw2+.9)));
  // biases
  HD.forEach((p,j)=>{const b=g*prog(T,tb1+j*.3,tb1+j*.3+.5);if(b<=0)return;boxLabel('b '+fmt(B1[j]),p[0],p[1]-(j?-41:46),{a:b,color:K.need,size:13,pad:16});});
  // flow pulses (explaining lines 6 and 8, and backprop teaser)
  if(o.pulses)o.pulses.forEach(([ta,kind])=>{const u=prog(T,ta,ta+.9);if(kind=='in')IN.forEach(p=>HD.forEach(q=>pulse(p,q,u,K.x,g)));else if(kind=='hd')HD.forEach(p=>pulse(p,OU[0],u,K.seen,g));});
  if(back&&T>t0+1.2){const u=((T-t0-1.2)*.5)%1;HD.forEach(p=>pulse(OU[0],p,u,K.bad,g));IN.forEach(p=>HD.forEach(q=>pulse(q,p,(u+.5)%1,K.bad,g)));}
  // nodes + values
  const L=(i,k)=>ex?ex.v[k][i]:null;
  IN.forEach((p,i)=>node(p,K.x,g,ex&&ex.v.x?fmt(ex.v.x[i]):'x'+(i+1)));
  HD.forEach((p,j)=>{let lab='h'+(j+1),col=K.seen;if(ex){if(ex.v.h)lab=fmt(ex.v.h[j]),col=K.ok;else if(ex.v.s)lab=fmt(ex.v.s[j]),col=K.need;}node(p,col,g,lab);});
  node(OU[0],K.ok,g,ex&&ex.v.y!=null?fmt(ex.v.y):'y');
  const lg=g*prog(T,tw1,tw1+.5);
  [['inputs',130],['hidden',360],['output',590]].forEach(([n,x])=>txt(n,x,503,{size:12,w:600,color:K.dim,a:lg}));
  // relu tag on hidden nodes
  const rl=g*prog(T,trelu,trelu+.5);if(rl>0)HD.forEach(p=>boxLabel('relu',p[0]+52,p[1],{a:rl,color:K.ok,size:12,pad:14}));
}
STAGES.network=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35),EV=D.ev;
  let a=sc('main');if(a>0){
    // ---- XOR truth table
    const pt=a*(1-prog(T,A.l3-.5,A.l3-.1));
    if(pt>0){const rows=[[0,0,0],[0,1,1],[1,0,1],[1,1,0]];
      txt('x1',250,300,{size:15,w:700,color:K.x,a:pt*prog(T,A.task,A.task+.4)});txt('x2',330,300,{size:15,w:700,color:K.x,a:pt*prog(T,A.task,A.task+.4)});txt('XOR',470,300,{size:15,w:700,color:K.ok,a:pt*prog(T,A.task,A.task+.4)});
      rows.forEach((r,i)=>{const q=clamp(pop(T,D.tab[i],.3,1.6));if(q<=0)return;const y=345+i*46;C.save();C.globalAlpha*=pt;C.translate(360,y);C.scale(q,q);C.translate(-360,-y);
        rr(210,y-19,300,38,8);C.fillStyle=hexA(r[2]?K.ok:K.dim,.1);C.fill();C.lineWidth=1.6;C.strokeStyle=hexA(r[2]?K.ok:K.dim,.8);C.stroke();C.restore();
        txt(''+r[0],250,y+1,{size:22,w:700,color:K.white,a:pt*clamp(q)});txt(''+r[1],330,y+1,{size:22,w:700,color:K.white,a:pt*clamp(q)});txt('\u2192',400,y+1,{size:20,color:K.dim,a:pt*clamp(q)});txt(''+r[2],470,y+1,{size:22,w:700,color:r[2]?K.ok:K.white,a:pt*clamp(q)});});
      txt('no single line separates them',360,545,{size:15,w:700,color:K.white,a:pt*prog(T,A.noline,A.noline+.4)});}
    // ---- the network
    const pn=a*prog(T,A.l3-.3,A.l3+.3);
    if(pn>0){let cur=null;EV.forEach(e=>{if(T>=e.tin)cur=e;});
      let ex=null;if(cur){const v={x:cur.x};if(T>=cur.ts)v.s=cur.s;if(T>=cur.th)v.h=cur.h;if(T>=cur.ty)v.y=cur.y;ex={v};}
      drawNet(T,pn,{tw1:A.l3,tb1:A.l4,tw2:A.l5,trelu:A.l7,ex,pulses:[[A.l6,'in'],[A.l8,'hd'],...EV.flatMap(e=>[[e.ts-.9,'in'],[e.ty-.9,'hd']])]});
      // no-bend note
      const nb=pn*prog(T,A.nobend,A.nobend+.4)*(1-prog(T,A.nobend+4.2,A.nobend+4.6));
      if(nb>0)boxLabel('without relu: y = 2, wrong',360,300,{a:nb,color:K.bad,size:14,pad:22});
      // four results as chips
      D.res.forEach((t,i)=>{const q=prog(T,t,t+.35);if(q<=0)return;const x=cellX(4,i,138,12),e=D.evx[i];boxLabel(`${e.x[0]} ${e.x[1]} \u2192 ${e.y}`,x,274,{a:pn*q,color:K.ok,size:15,pad:20});});}
    // terminal
    const ta=a*prog(T,A.run,A.run+.5);
    if(ta>0)terminal(60,516,600,84,'',[{text:'$ python part-14-forward-pass.py',size:11,color:K.dim,w:500},
      {text:D.term[0],size:15,w:700,color:K.white,a:prog(T,A.allfour-.5,A.allfour+.3)},{text:D.term[1],size:15,w:700,color:K.white,a:prog(T,A.allfour,A.allfour+.4)}],{a:ta,lh:21});
  }
  a=sc('recap');if(a>0){const rows=[['X @ W1 + b1','weights and a bias',K.x,A.r1],['relu','the bend',K.ok,A.r2],['@ W2','again, next layer',K.seen,A.r3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*80;if(g<=0)return;boxLabel(n,170,y,{a:a*g,color:col,size:19,pad:26});txt('\u2192',320,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,350,y,{f:'IN',size:19,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    drawNet(T,a,{tw1:t0-9,tb1:t0-9,tw2:t0-9,trelu:t0-9,ex:null,back:true,t0});
    txt('the error flows backwards',360,574,{size:15,w:700,color:K.white,a:a*prog(T,t0+3,t0+3.6)});}
};
})();
