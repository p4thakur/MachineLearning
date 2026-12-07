// Stage "linefit": fit y = w*x + b with gradient descent (ML, Line by Line part 01).
// Data in SPEC.lf (written by build.py from a real run):
//   xs, ys, trace [[w,b,loss] per step 0..N], boom [[w,b,loss]...] (lr too big), N
//   scenes {hook,task,guess,numpy,main,teaser: [t0,t1]}
//   steps  [{t0,t1,s0,s1,log}]   which training step is shown over time (main line + readouts)
//   right  [{t,mode}]            right-panel mode inside "main": state | bowl | curve | term | loop
//   at {...}                     named times for entrances (see build.py)
(function(){
const fmt=(v,d=2)=>{if(Math.abs(v-Math.round(v))<1e-9&&Math.abs(v)>=1)return String(Math.round(v));const s=(Math.abs(v)<5e-3&&d<=2?0:v).toFixed(d);return s==='-0.00'?'0.00':s;};
function stepNow(D,T){let s=0;for(const g of D.steps){if(T<g.t0)break;const u=eIO(prog(T,g.t0,g.t1));s=g.log?Math.exp(lerp(Math.log(g.s0+1),Math.log(g.s1+1),u))-1:lerp(g.s0,g.s1,u);}return s;}
function wbAt(tr,s){s=clamp(s,0,tr.length-1);const i=Math.floor(s),j=Math.min(i+1,tr.length-1),f=s-i;return[lerp(tr[i][0],tr[j][0],f),lerp(tr[i][1],tr[j][1],f),lerp(tr[i][2],tr[j][2],f)];}
const lossF=(D,w,b)=>D.xs.reduce((a,x,i)=>a+(w*x+b-D.ys[i])**2,0)/D.xs.length;
const on=(T,t)=>t!=null&&T>=t;
// ---------- plot ----------
function plot(D,T,G,o){const {x0,y0,x1,y1}=G,px=x=>lerp(x0,x1,x/5),py=y=>lerp(y1,y0,(y-o.ymin)/(o.ymax-o.ymin));C.save();C.globalAlpha*=o.a??1;
  C.strokeStyle=hexA(K.white,.75);C.lineWidth=1.6;C.beginPath();C.moveTo(x0,y0-6);C.lineTo(x0,y1);C.lineTo(x1+8,y1);C.stroke();
  C.fillStyle=hexA(K.white,.75);C.beginPath();C.moveTo(x1+14,y1);C.lineTo(x1+6,y1-4);C.lineTo(x1+6,y1+4);C.fill();
  [1,2,3,4,5].forEach(v=>txt(String(v),px(v),y1+16,{size:12,color:K.dim}));[o.ymin<0?0:null,4,8,12].forEach(v=>{if(v==null)return;txt(String(v),x0-14,py(v),{size:12,color:K.dim});C.fillStyle=hexA(K.white,.05);C.fillRect(x0+1,py(v),x1-x0,1);});
  txt('x',x1+8,y1+16,{size:13,w:700,color:K.x});txt('y',x0,y0-16,{size:13,w:700,color:K.white});
  C.save();C.beginPath();C.rect(x0,y0-10,x1-x0+10,y1-y0+10);C.clip();
  // line + errors + predictions
  if(o.line){const [w,b]=o.line,la=o.lineA??1;C.save();C.globalAlpha*=la;
    if(o.err)D.xs.forEach((x,i)=>{const p=w*x+b,ea=o.err;C.strokeStyle=hexA(K.bad,.9*ea);C.lineWidth=3;C.beginPath();C.moveTo(px(x),py(p));C.lineTo(px(x),py(D.ys[i]));C.stroke();
      if(o.errLab)txt(fmt(p-D.ys[i],Math.abs(p-D.ys[i])<.1?2:1),px(x)+(i<2?-24:24),py((p+D.ys[i])/2),{size:12,w:700,color:K.bad,a:o.errLab});});
    C.strokeStyle=K.need;C.lineWidth=3.5;C.shadowColor=hexA(K.need,.5);C.shadowBlur=10;C.beginPath();C.moveTo(px(0),py(b));C.lineTo(px(5.6),py(w*5.6+b));C.stroke();C.shadowBlur=0;
    if(o.pred)D.xs.forEach(x=>{C.beginPath();C.arc(px(x),py(w*x+b),6,0,7);C.fillStyle=K.panel;C.fill();C.lineWidth=2.5;C.strokeStyle=hexA(K.need,o.pred);C.stroke();});C.restore();}
  C.restore();
  // points
  D.xs.forEach((x,i)=>{const q=o.ptsAt?pop(T,o.ptsAt+i*.35,.4,2.2):1;if(q<=0)return;const r=9*q;C.beginPath();C.arc(px(x),py(D.ys[i]),r,0,7);C.fillStyle=K.x;C.shadowColor=hexA(K.x,.6);C.shadowBlur=12;C.fill();C.shadowBlur=0;
    if(o.ptLab)txt(`(${x}, ${D.ys[i]})`,px(x)-30,py(D.ys[i])-4,{size:11,color:K.dim,a:clamp(q)*o.ptLab});});
  C.restore();return{px,py};}
// ---------- right panels ----------
function table(D,T,x,y,w,b,A){const cols=[['x',K.x,i=>D.xs[i],0],['y',K.white,i=>D.ys[i],0],['p',K.need,i=>w*D.xs[i]+b,A.colP],['err',K.bad,i=>w*D.xs[i]+b-D.ys[i],A.colErr]];
  cols.forEach(([h,c,f,t0],j)=>{const a=t0==null?0:(t0===0?1:prog(T,t0,t0+.4));if(a<=0)return;const cx=x+28+j*62;txt(h,cx,y,{size:14,w:700,color:c,a});
    D.xs.forEach((_,i)=>{const v=f(i),s=Number.isInteger(v)?String(v):fmt(v,Math.abs(v)<10?2:1);txt(s,cx,y+30+i*28,{f:'IN',size:16,w:600,color:c,a:a*(h==='x'||h==='y'?.95:1)});});});
  C.fillStyle=hexA(K.white,.15);C.fillRect(x+4,y+14,240,1);}
function chip(label,val,x,y,c,a){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x,y-17,116,34,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+106,y+1,{f:'IN',size:16,w:700,color:K.white,align:'right'});C.restore();}
function bowl(D,T,G,w,b,a,arrowAt){const {x0,y0,x1,y1}=G,wmin=-.5,wmax=4.5,L=v=>lossF(D,v,b),lmax=L(-.5)*1.02,px=v=>lerp(x0,x1,(v-wmin)/(wmax-wmin)),py=l=>lerp(y1,y0,clamp(l/lmax,0,1.05));
  C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.6);C.lineWidth=1.4;C.beginPath();C.moveTo(x0,y0);C.lineTo(x0,y1);C.lineTo(x1,y1);C.stroke();
  txt('loss',x0+6,y0-12,{size:12,color:K.dim,align:'left'});txt('w',x1-4,y1+14,{size:13,w:700,color:K.need});
  C.strokeStyle=K.x;C.lineWidth=2.5;C.beginPath();for(let i=0;i<=80;i++){const v=lerp(wmin,wmax,i/80),yy=py(L(v));i?C.lineTo(px(v),yy):C.moveTo(px(v),yy);}C.stroke();
  const wc=clamp(w,wmin,wmax),slope=2*D.xs.reduce((s,x,i)=>s+(wc*x+b-D.ys[i])*x,0)/D.xs.length,lx=.45;
  C.strokeStyle=hexA(K.seen,.9);C.lineWidth=2;C.setLineDash([5,4]);C.beginPath();C.moveTo(px(wc-lx),py(L(wc)-slope*lx));C.lineTo(px(wc+lx),py(L(wc)+slope*lx));C.stroke();C.setLineDash([]);
  C.beginPath();C.arc(px(wc),py(L(wc))-8,8,0,7);C.fillStyle=K.need;C.shadowColor=hexA(K.need,.6);C.shadowBlur=12;C.fill();C.shadowBlur=0;
  if(arrowAt!=null){const q=prog(T,arrowAt,arrowAt+.5);if(q>0&&Math.abs(slope)>.5){const dir=-Math.sign(slope),ax=px(wc)+dir*18,ay=py(L(wc))-28;C.save();C.globalAlpha*=q;C.strokeStyle=K.ok;C.lineWidth=2.5;C.beginPath();C.moveTo(ax,ay);C.lineTo(ax+dir*44*q,ay+10*q);C.stroke();
    C.fillStyle=K.ok;C.beginPath();const hx=ax+dir*44*q,hy=ay+10*q;C.moveTo(hx+dir*8,hy+2);C.lineTo(hx-dir*2,hy-6);C.lineTo(hx,hy+8);C.fill();txt('downhill',ax+dir*30,ay-14,{size:12,w:700,color:K.ok});C.restore();}}
  C.restore();return slope;}
function lossCurve(D,T,G,s,a){const {x0,y0,x1,y1}=G,N=D.N,lx=v=>lerp(x0,x1,Math.log10(v+1)/Math.log10(N+1)),lmin=-4,lmax=2,ly=l=>lerp(y1,y0,(Math.log10(Math.max(l,1e-4))-lmin)/(lmax-lmin));
  C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.6);C.lineWidth=1.4;C.beginPath();C.moveTo(x0,y0);C.lineTo(x0,y1);C.lineTo(x1,y1);C.stroke();
  txt('loss',x0+6,y0-12,{size:12,color:K.dim,align:'left'});txt('step',(x0+x1)/2,y1+30,{size:12,color:K.dim});
  [[1,'1'],[10,'10'],[100,'100'],[1000,'1000']].forEach(([v,l])=>{if(v<=N)txt(l,lx(v),y1+14,{size:11,color:K.dim});});[[100,'100'],[1,'1'],[.01,'0.01'],[.0001,'']].forEach(([v,l])=>l&&txt(l,x0-6,ly(v),{size:11,color:K.dim,align:'right'}));
  C.strokeStyle=K.bad;C.lineWidth=2.5;C.beginPath();const n=Math.max(1,Math.floor(s));for(let i=0;i<=n;i++){const yy=ly(D.trace[i][2]);i?C.lineTo(lx(i),yy):C.moveTo(lx(i),yy);}C.stroke();
  const L=wbAt(D.trace,s)[2];C.beginPath();C.arc(lx(s),ly(L),5,0,7);C.fillStyle=K.bad;C.fill();C.restore();}
function stepBox(T,s,N,x,y,a){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x,y,170,34,8);C.fillStyle='#0b1017';C.fill();C.lineWidth=1.6;C.strokeStyle=hexA(K.white,.85);C.stroke();txt(`step ${Math.round(s)} / ${N}`,x+85,y+18,{size:16,w:700,color:K.white});C.restore();}
// ---------- scenes ----------
STAGES.linefit=(T)=>{const D=SPEC.lf,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35);
  // HOOK: training replay
  let a=sc('hook');if(a>0){const s=stepNow(D,T),[w,b]=wbAt(D.trace,s);plot(D,T,{x0:90,y0:300,x1:380,y1:570},{ymin:0,ymax:12,line:[w,b],err:.8,pred:1,a});
    lossCurve(D,T,{x0:450,y0:310,x1:650,y1:560},Math.max(s,0),a);stepBox(T,s,D.N,90,256,a);}
  // TASK: points, model, parameters
  a=sc('task');if(a>0){plot(D,T,{x0:90,y0:300,x1:380,y1:570},{ymin:0,ymax:12,ptsAt:A.pts,ptLab:1,a});
    const qe=prog(T,A.model,A.model+.5);if(qe>0){txt('y =',410,360,{f:'IN',size:30,w:600,color:K.white,a:a*qe,align:'left'});txt('w',466,360,{f:'IN',size:30,w:800,color:K.need,a:a*qe,align:'left'});txt('· x +',494,360,{f:'IN',size:30,w:600,color:K.white,a:a*qe,align:'left'});txt('b',578,360,{f:'IN',size:30,w:800,color:K.seen,a:a*qe,align:'left'});}
    const qp=prog(T,A.params,A.params+.5);if(qp>0){chip('w','?',420,440,K.need,a*qp);chip('b','?',540,440,K.seen,a*qp);txt('parameters',540,490,{size:15,w:600,color:K.dim,a:a*qp});}}
  // GUESS: grid of tries -> exponential blow-up -> downhill
  a=sc('guess');if(a>0){const g1=Math.min(1,1-prog(T,A.mult-.3,A.mult)),g2=Math.min(prog(T,A.mult,A.mult+.4),1-prog(T,A.slope-.3,A.slope)),g3=prog(T,A.slope,A.slope+.4);
    if(g1>0){const n=20,cs=12,x0=110,y0=285,fill=prog(T,S.guess[0]+.4,A.mult-.6),k=Math.floor(fill*n*n);C.save();C.globalAlpha*=a*g1;
      for(let i=0;i<n*n;i++){const r=Math.floor(i/n),c=i%n;C.fillStyle=i<k?hexA(K.need,.75):hexA(K.white,.08);C.fillRect(x0+c*cs,y0+r*cs,cs-3,cs-3);}
      txt('w →',x0+n*cs/2,y0+n*cs+16,{size:13,color:K.need});txt('b',x0-16,y0+n*cs/2,{size:13,color:K.seen});
      txt(Math.round(fill*10000).toLocaleString('en-US'),510,380,{f:'IN',size:46,w:800,color:K.white});txt('lines to test',510,420,{size:16,color:K.dim});C.restore();}
    if(g2>0){C.save();C.globalAlpha*=a*g2;const rows=[['1 parameter','100',K.white],['2 parameters','10,000',K.white],['3 parameters','1,000,000',K.need],['1 million params','2,000,000-digit number',K.bad]];
      rows.forEach(([l,v,c],i)=>{const q=prog(T,A.mult+.2+i*.55,A.mult+.6+i*.55);txt(l,90,300+i*68,{size:17,w:600,color:K.dim,align:'left',a:q});txt(v,640,300+i*68,{f:'IN',size:i===3?20:26,w:800,color:c,align:'right',a:q});});C.restore();}
    if(g3>0){bowl(D,T,{x0:150,y0:300,x1:570,y1:570},lerp(-.3,1.98,eIO(prog(T,A.slope+.2,A.slope+3))),.5,a*g3,A.slope+.3);}}
  // NUMPY: elementwise math on a whole array
  a=sc('numpy');if(a>0){const vals=[1,2,3,4],q=prog(T,S.numpy[0]+.6,S.numpy[0]+1.6);C.save();C.globalAlpha*=a;
    txt('numpy',360,300,{f:'M',size:30,w:700,color:K.white});
    vals.forEach((v,i)=>{const x=150+i*58;rr(x-24,370,48,48,9);C.fillStyle=hexA(K.x,.15);C.fill();C.strokeStyle=K.x;C.lineWidth=2;C.stroke();txt(String(v),x,395,{f:'IN',size:22,w:700,color:K.x});
      const x2=470+i*58,qq=prog(T,S.numpy[0]+1.2+i*.15,S.numpy[0]+1.6+i*.15);rr(x2-24,370,48,48,9);C.fillStyle=hexA(K.need,.15*qq);C.fill();C.strokeStyle=hexA(K.need,qq);C.stroke();txt(String(v*2),x2,395,{f:'IN',size:22,w:700,color:K.need,a:qq});});
    txt('× 2',390,395,{f:'IN',size:22,w:700,color:K.white,a:q});txt('one line of code, every element at once',360,480,{size:15,color:K.dim,a:q});C.restore();}
  // MAIN: plot left, panel right
  a=sc('main');if(a>0){const s=stepNow(D,T),[w,b,L]=wbAt(D.trace,s),lineA=prog(T,A.wb,A.wb+.5),predA=prog(T,A.colP,A.colP+.4),errA=prog(T,A.colErr,A.colErr+.4);
    const errLab=Math.min(prog(T,A.s1,A.s1+.4),1-prog(T,A.shrink,A.shrink+.4));
    plot(D,T,{x0:90,y0:305,x1:370,y1:570},{ymin:0,ymax:12,ptLab:0,line:lineA>0?[w,b]:null,lineA,pred:predA,err:errA,errLab,a});
    stepBox(T,s,D.N,90,258,a*prog(T,A.loop,A.loop+.4));
    let mode='state',mt=-1;D.right.forEach(r=>{if(T>=r.t){mode=r.mode;mt=r.t;}});const ma=a*prog(T,mt,mt+.35);const RX=420;
    if(mode==='state'){table(D,T,RX,300,w,b,A);const vy=470;chip('w',fmt(w),RX,vy,K.need,ma*prog(T,A.wb,A.wb+.4));chip('b',fmt(b),RX+124,vy,K.seen,ma*prog(T,A.wb,A.wb+.4));chip('lr','0.05',RX,vy+44,K.ok,ma*prog(T,A.lr,A.lr+.4));
      if(A.lossChip!=null)chip('loss',fmt(L,L<10?2:1),RX+124,vy+44,K.bad,ma*prog(T,A.lossChip,A.lossChip+.4)*(T<A.lossChip?0:1));
      if(!(A.lossChip!=null&&T>=A.lossChip)){} }
    if(mode==='bowl'){const sl=bowl(D,T,{x0:RX+10,y0:300,x1:RX+240,y1:470},w,b,ma,A.update);chip('dw',fmt(2*D.xs.reduce((q,x,i)=>q+(w*x+b-D.ys[i])*x,0)/4,1),RX,510,K.need,ma);chip('db',fmt(2*D.xs.reduce((q,x,i)=>q+(w*x+b-D.ys[i]),0)/4,1),RX+124,510,K.seen,ma);
      if(T>=A.mse){txt('loss = mean(err²)',RX+125,555,{size:14,w:600,color:K.bad,a:ma*prog(T,A.mse,A.mse+.4)});}}
    if(mode==='run'){const g=D.grad1;table(D,T,RX,300,w,b,{colP:0,colErr:0});
      chip('loss',fmt(L,L<10?2:1),RX,470,K.bad,ma*prog(T,A.loss41,A.loss41+.4));chip('w',fmt(w),RX+124,470,K.need,ma*prog(T,A.loss41,A.loss41+.4));
      const gd=ma*prog(T,A.dw,A.dw+.4)*(1-prog(T,A.jump+.8,A.jump+1.2)),bb=ma*prog(T,A.jump+1,A.jump+1.4);
      chip('dw',String(g[0]),RX,514,K.need,gd);chip('db',String(g[1]),RX+124,514,K.seen,gd);chip('b',fmt(b),RX+124,514,K.seen,bb);}
    if(mode==='curve'){lossCurve(D,T,{x0:RX+30,y0:300,x1:RX+240,y1:520},s,ma);chip('loss',L<1e-3?L.toExponential(0):fmt(L,L<.1?3:2),RX+60,560,K.bad,ma);}
    if(mode==='term'){const tq=prog(T,mt+.5,mt+.9);terminal(RX-10,262,250,96,'',[{text:'$ python gd_reel.py',color:K.dim,size:15},{text:tq>0?'2.0 1.0':'',color:K.white,size:22,w:700}],{a:ma,lh:38});
      const ck=A.check;[[1,3],[4,9]].forEach(([x,y],i)=>{const q=prog(T,ck[i],ck[i]+.4);txt(`2·${x} + 1 = ${y}`,RX+20,410+i*44,{f:'IN',size:20,w:600,color:K.white,align:'left',a:ma*q});txt('✓',RX+220,410+i*44,{size:22,w:800,color:K.ok,a:ma*q});});
      const qf=prog(T,A.fits,A.fits+.4);txt('y = 2x + 1',RX+115,530,{f:'IN',size:26,w:800,color:K.ok,a:ma*qf});}
    if(mode==='loop'){const names=['prediction','error','gradient','step'],cols=[K.need,K.bad,K.seen,K.ok],cx=RX+120,cy=430,r=95;C.save();C.globalAlpha*=ma;
      C.strokeStyle=hexA(K.white,.25);C.lineWidth=2;C.beginPath();C.arc(cx,cy,r-18,0,7);C.stroke();const spin=(T-mt)*1.2;
      C.beginPath();C.arc(cx+Math.cos(spin-Math.PI/2)*(r-18),cy+Math.sin(spin-Math.PI/2)*(r-18),5,0,7);C.fillStyle=K.white;C.fill();
      names.forEach((n,i)=>{const an=-Math.PI/2+i*Math.PI/2,q=prog(T,mt+.2+i*.35,mt+.5+i*.35);boxLabel(n,cx+Math.cos(an)*(r-18),cy+Math.sin(an)*(r-18),{a:q,color:cols[i],size:13});});C.restore();}}
  // TEASER: learning rate too big
  a=sc('teaser');if(a>0){const u=prog(T,S.teaser[0]+.5,S.teaser[1]-.5)*(D.boom.length-1),[w,b,L]=wbAt(D.boom,u);
    plot(D,T,{x0:90,y0:305,x1:370,y1:570},{ymin:0,ymax:12,line:[w,b],err:.8,a});chip('lr','0.2',420,300,K.bad,a);
    txt('loss',540,380,{size:16,color:K.dim,a});const ri=Math.round(u),Lr=D.boom[ri][2],qb=pop(T,S.teaser[0]+.5+ri*(S.teaser[1]-S.teaser[0]-1)/(D.boom.length-1)-.25,.3,2.5);txt(Math.round(Lr).toLocaleString('en-US'),540,430,{f:'IN',size:(30+ri*3)*lerp(.85,1,clamp(qb,0,1.2)),w:800,color:K.bad,a});txt(`step ${ri}`,540,480,{size:15,color:K.dim,a});}
};
})();
