// Stage "logistic": logistic regression + sigmoid (ML, Line by Line part 06) + cross-entropy teaser.
// SPEC.sp: X [[x,y]]*6, y [0/1]*6, trace [[w0,w1,b]]*201, pfinal [6], step1 {p,err}, calc [3 strings], term [2 strings],
//   sig [[z,p]] marks, tz {curve:[[p,loss]], marks:[[p,loss,label]]}, scenes, at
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
function boundary(w0,w1,b,a,wd){if(a<=0||Math.abs(w0)+Math.abs(w1)<1e-6)return;let A1,B1;const xr=(PL.x1-PL.x0)/PL.u,yr=(PL.y1-PL.y0)/PL.u;
  if(Math.abs(w1)>Math.abs(w0)){A1=[0,-b/w1];B1=[xr,-(w0*xr+b)/w1];}else{A1=[-b/w0,0];B1=[-(w1*yr+b)/w0,yr];}
  C.save();C.globalAlpha*=a;C.beginPath();C.rect(PL.x0,PL.y0,PL.x1-PL.x0,PL.y1-PL.y0);C.clip();C.strokeStyle=K.ok;C.lineWidth=wd||3;C.shadowColor=hexA(K.ok,.55);C.shadowBlur=8;
  const dx=B1[0]-A1[0],dy=B1[1]-A1[1];C.beginPath();C.moveTo(px(A1[0]-dx*2),py(A1[1]-dy*2));C.lineTo(px(B1[0]+dx*2),py(B1[1]+dy*2));C.stroke();C.restore();}
function dot(x,y,r,col,a){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=10;C.fill();C.restore();}
function bars(D,a,errA,T0){if(a<=0)return;const BY=372,H=104,p=D.step1.p,er=D.step1.err;
  txt('p',92,BY-H*.5,{size:13,w:700,color:K.seen,a:a});
  C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.35);C.lineWidth=1.2;C.beginPath();C.moveTo(70,BY);C.lineTo(650,BY);C.stroke();C.restore();
  D.y.forEach((yy,i)=>{const cx=360+(i-2.5)*92,q=clamp(pop(T0,.0+i*.06,.3,1.4));if(q<=0)return;
    C.save();C.globalAlpha*=a*q;rr(cx-15,BY-H*p[i],30,H*p[i],4);C.fillStyle=hexA(K.seen,.55);C.fill();C.strokeStyle=K.seen;C.lineWidth=1.5;C.stroke();
    C.strokeStyle=CL(yy);C.lineWidth=4;C.beginPath();C.moveTo(cx-26,BY-H*yy);C.lineTo(cx+26,BY-H*yy);C.stroke();
    const ea=errA;if(ea>0){C.globalAlpha*=ea;C.strokeStyle=K.bad;C.lineWidth=2;C.setLineDash([4,3]);C.beginPath();C.moveTo(cx+30,BY-H*p[i]);C.lineTo(cx+30,BY-H*yy);C.stroke();C.setLineDash([]);}
    C.restore();
    txt('p '+p[i].toFixed(2),cx,BY+17,{size:13,w:700,color:K.seen,a:a*q});txt('y '+yy,cx,BY+35,{size:13,w:700,color:CL(yy),a:a*q});
    txt('err '+(er[i]>0?'+':'-')+Math.abs(er[i]).toFixed(2),cx,BY+53,{size:13,w:700,color:K.bad,a:a*q*errA});});}
STAGES.logistic=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35),tr=D.trace;
  const inw=(t0,t1)=>prog(T,t0,t0+.35)*(1-prog(T,t1-.35,t1));
  let a=sc('main');if(a>0){
    const hook=T<A.task;
    const sigA=inw(A.l6,A.l7),bars1=inw(A.l7,A.l8),bars2=inw(A.run,A.jump);
    const plotA=a*(1-Math.max(sigA,bars1,bars2));
    // state of the model
    let k=0;if(hook)k=200;else if(T>=A.jump){const u=prog(T,A.jump+.2,A.wts);k=Math.round(200*Math.pow(u,2.2));}
    const st=tr[k],lineA=hook?(1-prog(T,A.task-.6,A.task)):(k>0?1:0);
    axes(plotA*prog(T,.2,.6));
    shade(st[0],st[1],st[2],plotA*lineA*prog(T,hook?1.2:0,hook?2.2:.01));
    boundary(st[0],st[1],st[2],plotA*lineA*prog(T,hook?1.4:0,hook?2.2:.01),T>=A.halfline?4.5:3);
    D.X.forEach(([x,y],i)=>{const q=clamp(pop(T,.3+i*.1,.3,1.5));if(q>0)dot(x,y,8*q,CL(D.y[i]),plotA);});
    // legend
    const la=prog(T,A.task,A.task+.4)*(1-prog(T,A.l1,A.l1+.4));
    if(la>0){dot(0,0,0,K.x,0);C.save();C.globalAlpha*=plotA*la;C.beginPath();C.arc(PL.x0+18,PL.y0+14,6,0,7);C.fillStyle=K.x;C.fill();C.beginPath();C.arc(PL.x0+18,PL.y0+38,6,0,7);C.fillStyle=K.need;C.fill();C.restore();
      txt('class 0 = no',PL.x0+30,PL.y0+15,{size:13,w:700,color:K.x,align:'left',a:plotA*la});txt('class 1 = yes',PL.x0+30,PL.y0+39,{size:13,w:700,color:K.need,align:'left',a:plotA*la});}
    // plain line fails
    const fa=prog(T,A.plain,A.plain+.4)*(1-prog(T,A.l1-.2,A.l1));
    if(fa>0){txt('a line says: -5 ... 40',552,300,{size:14,w:700,color:K.bad,a:plotA*fa});txt('we need: 0 ... 1',552,330,{size:14,w:700,color:K.ok,a:plotA*prog(T,A.need01,A.need01+.4)*fa});}
    // right column chips
    const ca=plotA*prog(T,A.l4,A.l4+.4);
    chipW('w1',st[0].toFixed(2),555,345,K.x,ca);chipW('w2',st[1].toFixed(2),555,390,K.x,ca);chipW('b',st[2].toFixed(2),555,435,K.need,ca);
    chipW('step',k+' / 200',555,300,K.seen,plotA*prog(T,A.l5,A.l5+.4));
    // probability labels + terminal
    D.pfinal.forEach((p,i)=>{const t0=A.pt[i],q=prog(T,t0,t0+.35);if(q>0)txt(p.toFixed(2),px(D.X[i][0]),py(D.X[i][1])-20,{size:14,w:700,color:CL(D.y[i]),a:plotA*q});});
    const ha=prog(T,A.halfline,A.halfline+.4);if(ha>0){const s=D.tr_fin;const yy=2.6,xx=-(s[1]*yy+s[2])/s[0];boxLabel('p = 0.5',px(xx)+62,py(yy),{a:plotA*ha,color:K.ok,size:14});}
    const ta=prog(T,A.wts,A.wts+.5);
    if(ta>0)terminal(70,528,580,62,'',[{text:'$ python part-06-logistic-regression.py',size:12,color:K.dim,w:500},{text:D.term,size:15,w:700,color:K.white}],{a:plotA*ta,lh:24});
    // sigmoid scene
    if(sigA>0){const s=a*sigA,sx=z=>360+z*41,sp=p=>485-p*190;
      C.save();C.globalAlpha*=s;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(100,sp(1)-14);C.lineTo(100,485);C.lineTo(630,485);C.stroke();
      C.setLineDash([4,4]);C.strokeStyle=hexA(K.white,.25);[1,.5].forEach(v=>{C.beginPath();C.moveTo(100,sp(v));C.lineTo(630,sp(v));C.stroke();});C.setLineDash([]);C.restore();
      [0,.5,1].forEach(v=>txt(String(v),86,sp(v),{size:12,w:700,color:K.dim,align:'right',a:s}));[-4,0,4].forEach(z=>txt(String(z),sx(z),500,{size:12,w:700,color:K.dim,a:s}));
      txt('score z',618,500,{size:12,w:700,color:K.dim,align:'right',a:s});
      txt('score z = X @ w + b',235,268,{size:17,w:800,color:K.x,a:s*prog(T,A.xw,A.xw+.4)});
      const cq=prog(T,A.squeeze,A.squeeze+1.3);
      if(cq>0){C.save();C.globalAlpha*=s;C.strokeStyle=K.seen;C.lineWidth=3.4;C.shadowColor=hexA(K.seen,.5);C.shadowBlur=8;C.beginPath();const n=Math.floor(cq*100);for(let i=0;i<=n;i++){const z=-6+12*i/100;i?C.lineTo(sx(z),sp(sig(z))):C.moveTo(sx(z),sp(sig(z)));}C.stroke();C.restore();
        txt('sigmoid',sx(-3.2),sp(.9),{size:15,w:700,color:K.seen,a:s*prog(T,A.squeeze+1,A.squeeze+1.6)});}
      D.sigm.forEach(([z,p,t0,lab,dx,dy],i)=>{const q=prog(T,A[t0],A[t0]+.4);if(q<=0)return;C.save();C.globalAlpha*=s*q;C.beginPath();C.arc(sx(z),sp(p),8,0,7);C.fillStyle=K.ok;C.shadowColor=hexA(K.ok,.6);C.shadowBlur=10;C.fill();C.restore();
        txt(lab,sx(z)+dx,sp(p)+dy,{size:15,w:800,color:K.ok,a:s*q});});}
    // error bars scenes
    if(bars1>0)bars(D,a*bars1,prog(T,A.howfar,A.howfar+.5),T-A.l7);
    if(bars2>0){bars(D,a*bars2,prog(T,A.errs,A.errs+.5),T-A.run);
      const ra=a*bars2;if(prog(T,A.col1,A.col1+.3)>0){C.save();C.globalAlpha*=ra;rr(60,466,560,104,10);C.fillStyle='#0a0e14';C.fill();C.lineWidth=1.4;C.strokeStyle=hexA(K.white,.6);C.stroke();C.restore();
        [[A.col1,K.need],[A.col2,K.need],[A.cancel,K.x]].forEach(([t0,col],i)=>txt(D.calc[i],82,490+i*30,{size:14,w:700,color:col,align:'left',a:ra*prog(T,t0,t0+.4)}));}}
  }
  a=sc('recap');if(a>0){const rows=[['score','X @ w + b',K.x,A.rs],['squeeze','the sigmoid: a chance 0..1',K.seen,A.rq],['nudge','weights against p - y',K.ok,A.rn]];
    rows.forEach(([n,c,col,t],i)=>{const q=prog(T,t,t+.5),y=320+i*80;if(q<=0)return;boxLabel(n,150,y,{a:a*q,color:col,size:19,pad:26});txt('→',260,y,{size:24,w:700,color:K.dim,a:a*q});txt(c,290,y,{f:'IN',size:i==1?17:19,w:700,color:K.white,a:a*q,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],Z=D.tz,X0=120,X1=610,Y0=290,Y1=490,tx=p=>X0+p*(X1-X0),ty=l=>Y1-l/4.7*(Y1-Y0);
    C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(X0,Y0-10);C.lineTo(X0,Y1);C.lineTo(X1+10,Y1);C.stroke();C.restore();
    txt('cost',X0+8,Y0-20,{size:13,w:700,color:K.dim,align:'left',a});txt('chance given to the true answer (yes)',365,Y1+22,{size:13,w:700,color:K.dim,a});
    txt('0',X0,Y1+10,{size:12,color:K.dim,a});txt('1',X1,Y1+10,{size:12,color:K.dim,a});
    const cq=prog(T,t0+.3,t0+3);C.save();C.globalAlpha*=a;C.strokeStyle=K.bad;C.lineWidth=3.4;C.shadowColor=hexA(K.bad,.5);C.shadowBlur=8;C.beginPath();C.rect(X0,Y0-12,X1-X0+12,Y1-Y0+14);C.clip();C.beginPath();
    const n=Math.floor((1-cq)*(Z.curve.length-1));Z.curve.forEach(([p,l],i)=>{if(i<n)return;i==n?C.moveTo(tx(p),ty(l)):C.lineTo(tx(p),ty(l));});C.stroke();C.restore();
    Z.marks.forEach(([p,l,lab,dx,dy,col],i)=>{const q=prog(T,A.confident-0.2+i*.0,A.confident+.4);const tt=t0+3.2+i*1.1,qq=prog(T,tt,tt+.4);if(qq<=0)return;C.save();C.globalAlpha*=a*qq;C.beginPath();C.arc(tx(p),ty(l),8,0,7);C.fillStyle=K[col];C.shadowColor=hexA(K[col],.6);C.shadowBlur=10;C.fill();C.restore();txt(lab,tx(p)+dx,ty(l)+dy,{size:14,w:800,color:K[col],a:a*qq,align:'left'});});
    txt('cross entropy: a confident wrong answer costs far more',360,556,{size:15,w:700,color:K.ok,a:a*prog(T,t0+7,t0+8)});}
};
})();
