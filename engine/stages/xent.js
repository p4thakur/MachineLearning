// Stage "xent": cross-entropy loss (ML, Line by Line part 07) + k-nearest-neighbors teaser.
// SPEC.sp: X, y, trace [[w0,w1,b]]*201, c0 [6] (step-1 costs), c1 [6] (step-200 costs), loss0, loss1, term,
//   ce {yes:[[p,l]], no:[[p,l]], q:[[q,l]], sq:[[q,l]], marks:[[q,l,label,dx,dy,col]], sqmark:[q,l,label]},
//   tan {curve:[[z,l]], pt:[z,l], tan:[[z,l],[z,l]], label}, knn {pts:[[x,y,cls]], q:[x,y], order:[idx], votes:[...]}, scenes, at
(function(){
function chipW(label,val,x,y,c,a,w=190,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:16,w:700,color:col||K.white,align:'right'});C.restore();}
const PL={x0:70,x1:430,y0:258,y1:512,u:48};
const px=x=>PL.x0+PL.u*x,py=y=>PL.y1-PL.u*y;
const sig=z=>1/(1+Math.exp(-z));
const CL=y=>y?K.need:K.x;
function axes(a){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(PL.x0,PL.y0-4);C.lineTo(PL.x0,PL.y1);C.lineTo(PL.x1,PL.y1);C.stroke();C.restore();}
function shade(w0,w1,b,a){if(a<=0)return;C.save();C.beginPath();C.rect(PL.x0,PL.y0,PL.x1-PL.x0,PL.y1-PL.y0);C.clip();
  for(let cx=PL.x0;cx<PL.x1;cx+=12)for(let cy=PL.y0;cy<PL.y1;cy+=12){const p=sig(w0*((cx+6-PL.x0)/PL.u)+w1*((PL.y1-cy-6)/PL.u)+b),al=.34*Math.abs(p-.5)*2*a;if(al<.01)continue;C.globalAlpha=al;C.fillStyle=p>.5?K.need:K.x;C.fillRect(cx,cy,12,12);}
  C.restore();}
function dot(x,y,r,col,a){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=10;C.fill();C.restore();}
// generic curve plot
const G={X0:110,X1:620,Y0:272,Y1:482,YM:5};
const gx=p=>G.X0+p*(G.X1-G.X0),gy=l=>G.Y1-Math.min(l,G.YM+.4)/G.YM*(G.Y1-G.Y0);
function gaxes(a,xl,yl){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(G.X0,G.Y0-12);C.lineTo(G.X0,G.Y1);C.lineTo(G.X1+10,G.Y1);C.stroke();C.restore();
  txt(yl,G.X0+8,G.Y0-8,{size:13,w:700,color:K.dim,align:'left',a});txt(xl,365,G.Y1+30,{size:13,w:700,color:K.dim,a});
  txt('0',G.X0,G.Y1+12,{size:12,color:K.dim,a});txt('1',G.X1,G.Y1+12,{size:12,color:K.dim,a});
  [1,2,3,4,5].forEach(v=>txt(String(v),G.X0-10,gy(v),{size:12,w:700,color:K.dim,align:'right',a:a*.8}));}
function gcurve(pts,q,col,a,wd){if(a<=0||q<=0)return;C.save();C.globalAlpha*=a;C.strokeStyle=col;C.lineWidth=wd||3.4;C.shadowColor=hexA(col,.5);C.shadowBlur=8;
  C.beginPath();C.rect(G.X0,G.Y0-14,G.X1-G.X0+14,G.Y1-G.Y0+16);C.clip();C.beginPath();const n=Math.floor(q*(pts.length-1));
  for(let i=0;i<=n;i++){const [p,l]=pts[i];i?C.lineTo(gx(p),gy(l)):C.moveTo(gx(p),gy(l));}C.stroke();C.restore();}
function gmark(p,l,col,a){C.save();C.globalAlpha*=a;C.beginPath();C.arc(gx(p),gy(l),8,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=10;C.fill();C.restore();}
function bars(D,a,T,T0,Tj){if(a<=0)return;const BY=412,H=84;
  const m=clamp((T-Tj)/1.2),e=m*m*(3-2*m);
  C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.35);C.lineWidth=1.2;C.beginPath();C.moveTo(70,BY);C.lineTo(650,BY);C.stroke();C.restore();
  txt('cost',92,BY-H-8,{size:13,w:700,color:K.bad,a});
  D.y.forEach((yy,i)=>{const cx=360+(i-2.5)*92,q=clamp(pop(T0,.0+i*.06,.3,1.4));if(q<=0)return;
    const c=D.c0[i]*(1-e)+D.c1[i]*e,h=H*c/.75;
    C.save();C.globalAlpha*=a*q;rr(cx-15,BY-h,30,Math.max(h,2),4);C.fillStyle=hexA(K.bad,.5);C.fill();C.strokeStyle=K.bad;C.lineWidth=1.5;C.stroke();C.restore();
    txt(c.toFixed(2),cx,BY+17,{size:13,w:700,color:K.bad,a:a*q});txt('y '+yy,cx,BY+35,{size:13,w:700,color:CL(yy),a:a*q});});}
STAGES.xent=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35),tr=D.trace,E=D.ce;
  const inw=(t0,t1)=>prog(T,t0,t0+.35)*(1-prog(T,t1-.35,t1));
  let a=sc('main');if(a>0){
    const hook=T<A.task;
    const cv1=inw(0,A.l1),pl=Math.max(inw(A.l1,A.l7),inw(A.l8,A.run)),cv2=inw(A.l7,A.l8),bar=inw(A.run,A.last),cv3=inw(A.last,A.slope),cv4=inw(A.slope,S.recap[0]);
    const k=T>=A.jump?200:0,st=tr[T<A.jump?0:200];
    // ---- hook + task: squared error is too gentle
    if(cv1>0){const s=a*cv1;gaxes(s,'chance given to the true answer','cost');
      gcurve(E.q,prog(T,.6,3.2),K.ok,s);
      if(T>=A.task){gcurve(E.sq,prog(T,A.task+.3,A.task+1.6),K.bad,s,3);
        const m=prog(T,A.task+1.8,A.task+2.3);if(m>0){gmark(.01,.98,K.bad,s*m);txt('squared error: 0.98',gx(.12),gy(.98)-6,{size:15,w:800,color:K.bad,a:s*m,align:'left'});}
        const g=prog(T,A.never,A.never+.5);if(g>0)txt('never above 1',gx(.62),gy(1)-16,{size:14,w:700,color:K.bad,a:s*g});
        const g2=prog(T,A.gentle,A.gentle+.5);if(g2>0)boxLabel('too gentle',gx(.7),gy(2.6),{a:s*g2,color:K.bad,size:18});}
      else txt('cross entropy',gx(.3),gy(2.4),{size:16,w:800,color:K.ok,a:s*prog(T,2.6,3.2),align:'left'});}
    // ---- code walk: plane with the six points
    if(pl>0){const s=a*pl;axes(s);
      shade(st[0],st[1],st[2],s*(T>=A.jump?1:0));
      D.X.forEach(([x,y],i)=>{const q=clamp(pop(T,A.l2+.3+i*.1,.3,1.5));if(q>0)dot(x,y,8*q,CL(D.y[i]),s);});
      const ca=s*prog(T,A.l4,A.l4+.4);
      chipW('w1','0.00',555,345,K.x,ca);chipW('w2','0.00',555,390,K.x,ca);chipW('b','0.00',555,435,K.need,ca);
      chipW('step','0 / 200',555,300,K.seen,s*prog(T,A.l5,A.l5+.4));
      const sa=s*prog(T,A.l6,A.l6+.4);if(sa>0)txt('p = sigmoid(score)',555,262,{size:13,w:800,color:K.seen,a:sa});}
    // ---- line 7: the two halves of the loss
    if(cv2>0){const s=a*cv2;gaxes(s,'chance p the model gives','cost');
      gcurve(E.yes,prog(T,A.half1,A.half1+1.4),K.need,s);gcurve(E.no,prog(T,A.half2,A.half2+1.4),K.x,s);
      txt('yes point: -log(p)',gx(.04),gy(3.9),{size:15,w:800,color:K.need,a:s*prog(T,A.half1+.8,A.half1+1.4),align:'left'});
      txt('no point: -log(1 - p)',gx(.96),gy(3.9),{size:15,w:800,color:K.x,a:s*prog(T,A.half2+.8,A.half2+1.4),align:'right'});
      const e=prog(T,A.either,A.either+.5);if(e>0)boxLabel('-log(chance of the true answer)',365,gy(1.6),{a:s*e,color:K.ok,size:16});
      const m=prog(T,A.dmean,A.dmean+.5);if(m>0)boxLabel('.mean() = average of 6',365,gy(.6),{a:s*m,color:K.seen,size:15});}
    // line 8 tag + loss chip while the plane is hidden is handled in bars
    // ---- run: bars of costs
    if(bar>0){const s=a*bar;bars(D,s,T,T-A.run,A.jump);
      const l=T<A.jump?D.loss0:D.loss1;
      chipW('loss (mean)',l.toFixed(2),360,300,K.bad,s*prog(T,A.avg,A.avg+.4),210);
      txt('step '+(T<A.jump?1:200)+' / 200',360,262,{size:15,w:700,color:K.seen,a:s});
      const g=prog(T,A.guessing,A.guessing+.5)*(T<A.jump?1:0);if(g>0)txt('only guessing: -log(0.5) = 0.69',360,510,{size:16,w:800,color:K.ok,a:s*g});
      const f=prog(T,A.fall,A.fall+.5);if(f>0&&T>=A.jump)txt('loss fell: 0.69 → 0.08',360,510,{size:16,w:800,color:K.ok,a:s*f});}
    // ---- the three costs
    if(cv3>0){const s=a*cv3;gaxes(s,'chance given to the true answer (yes)','cost');
      gcurve(E.q,1,K.ok,s);gcurve(E.sq,prog(T,A.sq,A.sq+1),K.bad,s,3);
      [[A.c09,0],[A.c05,1],[A.c001,2]].forEach(([t0,i])=>{const [q,l,lab,dx,dy,col]=E.marks[i],m=prog(T,t0,t0+.4);if(m<=0)return;gmark(q,l,K[col],s*m);txt(lab,gx(q)+dx,gy(l)+dy,{size:15,w:800,color:K[col],a:s*m,align:'left'});});
      const m=prog(T,A.sq,A.sq+.5);if(m>0){const [q,l,lab]=D.sqmark;gmark(q,l,K.bad,s*m);txt(lab,gx(q)+14,gy(l)+4,{size:14,w:800,color:K.bad,a:s*m,align:'left'});}
      const f=prog(T,A.ce5,A.ce5+.5);if(f>0)boxLabel('almost 5x more',gx(.55),gy(3.3),{a:s*f,color:K.ok,size:18});
      const ta=prog(T,A.last,A.last+.5);if(ta>0)terminal(70,528,580,62,'',[{text:'$ python part-07-cross-entropy.py',size:12,color:K.dim,w:500},{text:D.term,size:15,w:700,color:K.white}],{a:s*ta,lh:24});}
    // ---- the slope is p - y
    if(cv4>0){const s=a*cv4,Z=D.tan,zx=z=>G.X0+(z+4)/8*(G.X1-G.X0);
      C.save();C.globalAlpha*=s;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(G.X0,G.Y0-12);C.lineTo(G.X0,G.Y1);C.lineTo(G.X1+10,G.Y1);C.stroke();C.restore();
      txt('cost of a yes point',G.X0+8,G.Y0-8,{size:13,w:700,color:K.dim,align:'left',a:s});txt('score z',365,G.Y1+30,{size:13,w:700,color:K.dim,a:s});
      [-4,0,4].forEach(z=>txt(String(z),zx(z),G.Y1+12,{size:12,w:700,color:K.dim,a:s}));
      C.save();C.globalAlpha*=s;C.strokeStyle=K.ok;C.lineWidth=3.4;C.shadowColor=hexA(K.ok,.5);C.shadowBlur=8;C.beginPath();
      const n=Math.floor(prog(T,A.slope,A.slope+1.2)*(Z.curve.length-1));for(let i=0;i<=n;i++){const [z,l]=Z.curve[i];i?C.lineTo(zx(z),gy(l)):C.moveTo(zx(z),gy(l));}C.stroke();C.restore();
      const m=prog(T,A.exactly,A.exactly+.5);if(m>0){const [z,l]=Z.pt;C.save();C.globalAlpha*=s*m;C.beginPath();C.arc(zx(z),gy(l),8,0,7);C.fillStyle=K.need;C.fill();
        C.strokeStyle=K.need;C.lineWidth=3;C.beginPath();C.moveTo(zx(Z.tan[0][0]),gy(Z.tan[0][1]));C.lineTo(zx(Z.tan[1][0]),gy(Z.tan[1][1]));C.stroke();C.restore();
        boxLabel('slope = p - y',zx(Z.pt[0])+110,gy(Z.pt[1])-40,{a:s*m,color:K.need,size:18});}
      const e=prog(T,A.alongw,A.alongw+.5);if(e>0)boxLabel('err = p - y: the gradient',365,gy(4.3),{a:s*e,color:K.ok,size:17});}
  }
  a=sc('recap');if(a>0){const rows=[['score','X @ w + b',K.x,A.rs],['squeeze','the sigmoid: a chance 0..1',K.seen,A.rq],['charge','-log(true answer\'s chance)',K.bad,A.rc],['nudge','weights against p - y',K.ok,A.rn]];
    rows.forEach(([n,c,col,t],i)=>{const q=prog(T,t,t+.5),y=290+i*70;if(q<=0)return;boxLabel(n,150,y,{a:a*q,color:col,size:19,pad:26});txt('→',260,y,{size:24,w:700,color:K.dim,a:a*q});txt(c,290,y,{f:'IN',size:17,w:700,color:K.white,a:a*q,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],N=D.knn,P=[70,430,258,512,48];
    const kx=x=>70+48*x,ky=y=>512-48*y;
    C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(70,254);C.lineTo(70,512);C.lineTo(430,512);C.stroke();C.restore();
    const [qx,qy]=N.q,rad=prog(T,A.circle,A.circle+3)*N.r*48;
    if(rad>0){C.save();C.globalAlpha*=a;C.beginPath();C.arc(kx(qx),ky(qy),rad,0,7);C.fillStyle=hexA(K.seen,.12);C.fill();C.strokeStyle=K.seen;C.lineWidth=2.2;C.stroke();C.restore();}
    N.pts.forEach(([x,y,c],i)=>{const q=clamp(pop(T,t0+.2+i*.08,.3,1.5));if(q<=0)return;const d=Math.hypot(x-qx,y-qy)*48,inn=rad>=d;C.save();C.globalAlpha*=a*q;C.beginPath();C.arc(kx(x),ky(y),inn?10:8,0,7);C.fillStyle=CL(c);C.shadowColor=hexA(CL(c),.6);C.shadowBlur=inn?16:8;C.fill();if(inn){C.strokeStyle=K.white;C.lineWidth=2;C.stroke();}C.restore();});
    const qq=prog(T,t0+.9,t0+1.4);C.save();C.globalAlpha*=a*qq;C.beginPath();C.arc(kx(qx),ky(qy),9,0,7);C.fillStyle=K.white;C.fill();C.restore();txt('?',kx(qx)+16,ky(qy)-14,{size:20,w:800,color:K.white,a:a*qq});
    chipW('neighbors voting',N.votes,555,330,K.ok,a*prog(T,A.circle+3,A.circle+3.5),210);
    txt('k nearest neighbors',360,556,{size:15,w:700,color:K.ok,a:a*prog(T,t0+6,t0+7)});}
};
})();
