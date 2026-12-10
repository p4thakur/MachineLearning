// Stage "ridge": L2 regularization (ML, Line by Line part 05) + logistic teaser.
// SPEC.sp: x,y,tr,te, runs[{lam,wmax,seen,new,p,curve}], lines[4], F (8x6), scenes, at, tz {pts:[[x,y,c]], ang:[a0,a1]}
(function(){
function f2(v){if(Math.abs(v)<.005)return'0.00';return String(+Math.abs(v).toFixed(2));}
function chipW(label,val,x,y,c,a,w=140,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+10,y+1,{size:13,w:700,color:c,align:'left'});txt(val,x+w/2-9,y+1,{f:'IN',size:15,w:700,color:col||K.white,align:'right'});C.restore();}
const P={x0:80,x1:640,y0:285,y1:445};
const px=x=>lerp(P.x0+16,P.x1-16,(x+.3)/7.6),py=y=>lerp(P.y1,P.y0,y/17);
const COL=()=>[K.bad,K.need,K.ok,K.seen];
function axes(a){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(P.x0,P.y0-6);C.lineTo(P.x0,P.y1);C.lineTo(P.x1,P.y1);C.stroke();C.restore();}
function curve(cv,frac,col,w,a){if(a<=0||frac<=0)return;const n=Math.floor(clamp(frac)*(cv.length-1));C.save();C.globalAlpha*=a;C.beginPath();C.rect(P.x0,P.y0-6,P.x1-P.x0,P.y1-P.y0+6);C.clip();
  C.strokeStyle=col;C.lineWidth=w;C.shadowColor=hexA(col,.5);C.shadowBlur=8;C.beginPath();cv.slice(0,n+1).forEach(([x,y],i)=>i?C.lineTo(px(x),py(y)):C.moveTo(px(x),py(y)));C.stroke();C.restore();}
function dot(x,y,r,col,ring,a){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);if(ring){C.fillStyle=K.panel;C.fill();C.lineWidth=3;C.strokeStyle=col;C.stroke();}else{C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=10;C.fill();}C.restore();}
function grid(vals,cx,y0,cw,ch,col,a,labels){if(a<=0)return;const R=vals.length,Cn=vals[0].length,x0=cx-Cn*cw/2;C.save();C.globalAlpha*=a;
  if(labels)labels.forEach((l,j)=>txt(l,x0+j*cw+cw/2,y0-9,{size:12,w:700,color:K.dim}));
  vals.forEach((row,i)=>row.forEach((v,j)=>{rr(x0+j*cw+2,y0+i*ch+2,cw-4,ch-4,4);C.fillStyle=hexA(col,.08+.8*clamp(Math.abs(v)));C.fill();}));C.restore();}
STAGES.ridge=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35),R=D.runs;
  let a=sc('main');if(a>0){
    const hook=T<A.task;
    const gA=prog(T,A.l5,A.l5+.4)*(1-prog(T,A.loop-.2,A.loop+.2)),eA=prog(T,A.eyeW,A.eyeW+.4)*(1-prog(T,A.solveL-.2,A.solveL+.2));
    const pa=a*(1-Math.max(gA,eA));
    axes(pa*prog(T,.2,.6));
    D.x.forEach((x,i)=>{const isTe=D.te.includes(i);const q=hook?clamp(pop(T,.3+i*.1,.3,1.5)):clamp(pop(T,A.task+.3+i*.15,.35,1.5));
      if(q<=0)return;if(isTe)dot(x,D.y[i],8*q,K.bad,true,pa);else dot(x,D.y[i],8*q,K.x,false,pa);});
    // hook: wild curve calms
    if(hook){const m=eIO(prog(T,3.2,6.2)),cv=R[0].curve.map((p,j)=>[p[0],lerp(p[1],R[2].curve[j][1],m)]);
      curve(cv,prog(T,.8,3.0),m<.5?K.bad:K.ok,3,pa);
      chipW('penalty λ',m<.05?'0':'1',360,466,K.seen,pa*prog(T,3,3.5),230);}
    // ghost of last time's wild curve
    const gh=prog(T,A.same,A.same+.8)*(1-prog(T,A.vander-.2,A.vander+.2));
    if(!hook&&gh>0){curve(R[0].curve,prog(T,A.same,A.same+2.2),K.bad,3,pa*gh);
      txt('last time: test error 20.53',360,505,{size:16,w:700,color:K.bad,a:pa*gh*prog(T,A.same+1.5,A.same+2.2)});}
    // vander grid + identity grid
    grid(D.F,360,308,46,16.5,K.x,a*gA,['x⁵','x⁴','x³','x²','x¹','x⁰']);
    if(gA>0.01)txt('8 rows (points) × 6 columns (powers)',360,448,{size:14,w:700,color:K.dim,a:a*gA});
    const I6=[0,1,2,3,4,5].map(i=>[0,1,2,3,4,5].map(j=>i==j?1:0));
    grid(I6,360,296,52,24,K.need,a*eA);
    if(eA>0.01){const ad=prog(T,A.adding,A.adding+.5);txt('λ × this adds a price to every weight',360,448,{size:14,w:700,color:K.need,a:a*eA*(.5+.5*ad)});}
    // runs
    const k=T<A.r1?0:T<A.r2?1:T<A.r3?2:3,rs=[A.r0,A.r1,A.r2,A.r3];
    if(!hook&&T>=A.r0-.3){
      R.forEach((r,i)=>{if(i>k)return;const cur=i==k;curve(r.curve,cur?prog(T,rs[i]+.3,rs[i]+2):1,COL()[i],cur?3.4:2,pa*(cur?1:.28));});
      const na=prog(T,A.r0,A.r0+.4);
      const showW=T>=[A.w0,A.w1,A.w2,A.w3][k],showS=T>=[A.s0,A.s1,A.s2,A.s3][k],showN=T>=[A.n0,A.n1,A.n2,A.n3][k];
      const pk=k>0&&!showW?k-1:k,ps=k>0&&!showS?k-1:k,pn=k>0&&!showN?k-1:k;
      chipW('λ',String(R[k].lam),115,466,COL()[k],a*na,100);
      chipW('max |w|',R[pk].wmax.toFixed(1),265,466,K.need,a*na,150);
      chipW('seen',f2(R[ps].seen),415,466,K.x,a*na,130);
      chipW('new',f2(R[pn].new),565,466,K.bad,a*na,140);}
    // terminal with all 4 lines
    const tq=prog(T,A.prnt,A.prnt+.5);
    if(tq>0){C.save();C.globalAlpha*=a*tq;rr(70,508,580,94,10);C.fillStyle='#0a0e14';C.fill();C.lineWidth=1.4;C.strokeStyle=hexA(K.white,.6);C.stroke();
      const cx=[240,350,470,590],hd=['λ','max |w|','seen','new'];txt('$ python',96,519,{size:12,color:K.dim,align:'left'});hd.forEach((h,j)=>txt(h,cx[j],519,{size:12,color:K.dim,align:'right'}));
      D.lines.forEach((l,i)=>{const t0=[A.n0,A.n1,A.n2,A.n3][i]+.8,ly=538+i*17;
        l.split(' ').forEach((v,j)=>txt(v,cx[j],ly,{f:'IN',size:15,w:700,color:i==2&&T>A.best?K.ok:K.white,a:prog(T,t0,t0+.4),align:'right'}));});
      const ba=prog(T,A.best,A.best+.5);if(ba>0){C.save();C.globalAlpha*=ba;rr(88,538+2*17-9,544,18,5);C.strokeStyle=K.ok;C.lineWidth=2;C.stroke();C.restore();}
      C.restore();}
    // verdict
    const va=prog(T,A.best,A.best+.5)*(1-prog(T,A.recap-.4,A.recap));
    if(va>0){C.save();C.globalAlpha*=a*va;txt('best λ = best TEST score, not best training score',360,491,{size:16,w:800,color:K.ok});C.restore();}
    const ta=prog(T,A.r3,A.r3+.4)*(1-prog(T,A.best-.2,A.best));
    if(ta>0){C.save();C.globalAlpha*=a*ta;txt('price too high: the curve cannot bend',360,491,{size:16,w:800,color:K.seen});C.restore();}
  }
  a=sc('recap');if(a>0){const rows=[['add','λ × identity to the matrix',K.need,A.rh],['effect','big weights cost more',K.x,A.rf],['pick','the λ with the lowest new error',K.ok,A.rc]];
    rows.forEach(([n,c,col,t],i)=>{const q=prog(T,t,t+.5),y=320+i*80;if(q<=0)return;boxLabel(n,150,y,{a:a*q,color:col,size:19,pad:26});txt('→',260,y,{size:24,w:700,color:K.dim,a:a*q});txt(c,290,y,{f:'IN',size:i==2?17:19,w:700,color:K.white,a:a*q,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],Z=D.tz,cx=360,cy=365,sx=22,sy=22;
    C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.35);C.lineWidth=1.2;rr(100,282,520,170,8);C.stroke();C.restore();
    Z.pts.forEach(([x,y,c],i)=>{const q=clamp(pop(T,t0+.1+i*.1,.3,1.5));if(q<=0)return;C.save();C.globalAlpha*=a;C.beginPath();C.arc(cx+x*sx,cy-y*sy,8*q,0,7);C.fillStyle=c?K.need:K.x;C.shadowColor=hexA(c?K.need:K.x,.6);C.shadowBlur=10;C.fill();C.restore();});
    const u=eIO(prog(T,t0+2,t0+7)),ang=lerp(Z.ang[0],Z.ang[1],u),dx=Math.cos(ang),dy=Math.sin(ang);
    C.save();C.globalAlpha*=a*prog(T,t0+1.8,t0+2.4);C.strokeStyle=K.ok;C.lineWidth=3;C.shadowColor=hexA(K.ok,.5);C.shadowBlur=8;C.beginPath();C.rect(100,282,520,170);C.clip();C.beginPath();C.moveTo(cx-dx*260,cy+dy*260);C.lineTo(cx+dx*260,cy-dy*260);C.stroke();C.restore();
    const sa=a*prog(T,t0+4.5,t0+5.5);
    if(sa>0){C.save();C.globalAlpha*=sa;rr(215,470,290,80,8);C.fillStyle='#0a0e14';C.fill();C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.2;C.stroke();
      C.strokeStyle=K.seen;C.lineWidth=3;C.beginPath();for(let i=0;i<=60;i++){const z=(i/60-.5)*12,s=1/(1+Math.exp(-z)),X=230+i/60*260,Y=540-s*58;i?C.lineTo(X,Y):C.moveTo(X,Y);}C.stroke();C.restore();
      txt('sigmoid: score → yes / no',360,562,{size:15,w:700,color:K.seen,a:sa});}
    txt('yes or no: a rotating line + a sigmoid',360,590,{size:16,w:700,color:K.ok,a:a*prog(T,t0+5.5,t0+6.5)});}
};
})();
