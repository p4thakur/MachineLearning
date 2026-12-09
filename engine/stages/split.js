// Stage "split": train/test split + overfitting (ML, Line by Line part 04).
// SPEC.sp: x, y, tr, te, fit1 {curve,p,seen,new}, fit5 {...}, lines [str,str], scenes {main,recap,teaser:[t0,t1]},
//   at {named times}, ridge {lams, curves}
(function(){
function f2(v){if(Math.abs(v)<.005)return'0.00';return String(+Math.abs(v).toFixed(2));}
function chipW(label,val,x,y,c,a,w=170,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:16,w:700,color:col||K.white,align:'right'});C.restore();}
const P={x0:80,x1:640,y0:285,y1:445};
const px=x=>lerp(P.x0+16,P.x1-16,(x+.3)/7.6),py=y=>lerp(P.y1,P.y0,y/17);
function axes(a){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(P.x0,P.y0-6);C.lineTo(P.x0,P.y1);C.lineTo(P.x1,P.y1);C.stroke();C.restore();}
function curve(cv,frac,col,w,a,dash){if(a<=0||frac<=0)return;const n=Math.floor(clamp(frac)*(cv.length-1));C.save();C.globalAlpha*=a;C.beginPath();C.rect(P.x0,P.y0-6,P.x1-P.x0,P.y1-P.y0+6);C.clip();
  C.strokeStyle=col;C.lineWidth=w;C.shadowColor=hexA(col,.5);C.shadowBlur=8;if(dash)C.setLineDash(dash);C.beginPath();cv.slice(0,n+1).forEach(([x,y],i)=>i?C.lineTo(px(x),py(y)):C.moveTo(px(x),py(y)));C.stroke();C.restore();}
function dot(x,y,r,col,ring,a){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);if(ring){C.fillStyle=K.panel;C.fill();C.lineWidth=3;C.strokeStyle=col;C.stroke();}else{C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=10;C.fill();}C.restore();}
function seg(x,y0,y1,col,a){if(a<=0)return;C.save();C.globalAlpha*=a;C.strokeStyle=col;C.lineWidth=3;C.beginPath();C.moveTo(px(x),py(y0));C.lineTo(px(x),py(y1));C.stroke();C.restore();}
STAGES.split=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35);
  let a=sc('main');if(a>0){
    const hook=T<A.task;
    axes(a*prog(T,.2,.6));
    const hookA=hook?(1-prog(T,A.task-.6,A.task)):0;
    // points
    D.x.forEach((x,i)=>{const isTe=D.te.includes(i);const q=hook?clamp(pop(T,.3+i*.1,.3,1.5)):clamp(pop(T,A.task+.3+i*.15,.35,1.5));
      if(q<=0)return;const holdA=hook?1:prog(T,A.hold,A.hold+.5);
      if(isTe&&holdA>0.01)dot(x,D.y[i],8*q,K.bad,true,a);else dot(x,D.y[i],8*q,K.x,false,a);});
    // hook: the final picture
    if(hookA>0){curve(D.fit5.curve,prog(T,.8,3.2),K.need,3,a*hookA);
      D.te.forEach(i=>seg(D.x[i],D.y[i],D.fit5.p[i],K.bad,a*hookA*prog(T,3.4,3.8)));
      txt('train error 0.00  ✓',360,478,{size:15,w:700,color:K.ok,a:a*hookA*prog(T,3.2,3.6)});}
    // legend after the hold-back
    const la=prog(T,A.train,A.train+.4)*(1-prog(T,A.imp,A.imp+.4));
    if(la>0){C.save();C.globalAlpha*=a*la;C.beginPath();C.arc(P.x0+30,P.y0+2,7,0,7);C.fillStyle=K.x;C.fill();txt('train (6)',P.x0+44,P.y0+3,{size:14,w:700,color:K.x,align:'left'});
      C.beginPath();C.arc(P.x0+150,P.y0+2,7,0,7);C.fillStyle=K.panel;C.fill();C.lineWidth=3;C.strokeStyle=K.bad;C.stroke();txt('test (2): hidden',P.x0+164,P.y0+3,{size:14,w:700,color:K.bad,align:'left'});C.restore();}
    // test x labels
    const ta=prog(T,A.testpts,A.testpts+.4)*(1-prog(T,A.imp,A.imp+.4));
    if(ta>0)D.te.forEach(i=>txt('x = '+D.x[i],px(D.x[i]),py(D.y[i])-24,{size:13,w:700,color:K.bad,a:a*ta}));
    // degree 1
    const g1=prog(T,A.d1,A.d1+1.4),gh=1-.75*prog(T,A.d5,A.d5+.5);
    if(!hook){curve(D.fit1.curve,g1,K.ok,3,a*gh);
      const e1=prog(T,A.trainE,A.trainE+.5)*(1-prog(T,A.testE-.2,A.testE+.2));
      D.tr.forEach(i=>seg(D.x[i],D.y[i],D.fit1.p[i],K.x,a*e1));
      const e2=prog(T,A.testE,A.testE+.5)*(1-prog(T,A.d5,A.d5+.5));
      D.te.forEach(i=>seg(D.x[i],D.y[i],D.fit1.p[i],K.bad,a*e2));
      // degree 5
      curve(D.fit5.curve,prog(T,A.d5+.5,A.d5+3.0),K.need,3,a);
      const e3=prog(T,A.look,A.look+.5);
      D.te.forEach((i,k)=>seg(D.x[i],D.y[i],D.fit5.p[i],K.bad,a*e3));
      const t2=prog(T,A.x2,A.x2+.4)*(1-prog(T,A.x5,A.x5));if(t2>0)txt('true 6, curve 1.9',px(D.x[2])+80,py(D.y[2])-6,{size:14,w:700,color:K.bad,a:a*t2});
      const t5=prog(T,A.x5,A.x5+.4);if(t5>0)txt('true 9, curve 13.9',px(D.x[5])-90,py(D.fit5.p[5])-12,{size:14,w:700,color:K.bad,a:a*t5});}
    // chips
    const deg=T<A.d5?1:5;
    if(!hook){
      const da=prog(T,A.d1,A.d1+.4);chipW('degree',String(deg),130,475,K.need,a*da,150);
      const trShow=T<A.d5?D.fit1.seen:(T<A.zero?D.fit1.seen:D.fit5.seen),teShow=T<A.terr?D.fit1.new:D.fit5.new;
      chipW('seen err',f2(trShow),310,475,K.x,a*prog(T,A.trainE,A.trainE+.4),170);
      chipW('new err',f2(teShow),520,475,K.bad,a*prog(T,A.testE,A.testE+.4),190);
      const ma=prog(T,A.five,A.five+.5)*(1-prog(T,A.over-.3,A.over));
      if(ma>0){C.save();C.globalAlpha*=a*ma;txt('5× worse than the line',500,503,{size:14,w:700,color:K.bad});C.restore();}
    }
    // terminal
    const tq=prog(T,A.prnt,A.prnt+.5);
    if(tq>0){C.save();C.globalAlpha*=a*tq;rr(70,518,580,76,10);C.fillStyle='#0a0e14';C.fill();C.lineWidth=1.4;C.strokeStyle=hexA(K.white,.6);C.stroke();
      txt('$ python',96,533,{size:13,color:K.dim,align:'left'});
      txt(D.lines[0].replace(/ /g,'    '),100,555,{f:'IN',size:17,w:700,color:K.white,a:prog(T,A.testE+.8,A.testE+1.2),align:'left'});
      txt(D.lines[1].replace(/ /g,'    '),100,578,{f:'IN',size:17,w:700,color:K.white,a:prog(T,A.terr+.8,A.terr+1.2),align:'left'});
      C.restore();}
    // verdict
    const va=prog(T,A.over,A.over+.5)*(1-prog(T,A.recap-.4,A.recap));
    if(va>0){C.save();C.globalAlpha*=a*va;txt('overfitting: it memorized the noise',360,503,{size:19,w:800,color:K.bad});C.restore();}
  }
  a=sc('recap');if(a>0){const rows=[['hold back','2 test points',K.bad,A.rh],['fit','on the other 6',K.need,A.rf],['compare','seen err vs new err',K.seen,A.rc],['verdict','tiny seen, big new = memorized',K.ok,A.rm]];
    rows.forEach(([n,c,col,t],i)=>{const q=prog(T,t,t+.5),y=310+i*72;if(q<=0)return;boxLabel(n,170,y,{a:a*q,color:col,size:19,pad:26});txt('→',290,y,{size:24,w:700,color:K.dim,a:a*q});txt(c,325,y,{f:'IN',size:i==3?17:21,w:700,color:K.white,a:a*q,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],R=D.ridge;axes(a);
    D.x.forEach((x,i)=>dot(x,D.y[i],8*clamp(pop(T,t0+.1+i*.08,.3,1.5)),D.te.includes(i)?K.x:K.x,false,a));
    const u=eIO(prog(T,t0+1.5,t0+7.5)),k=u*(R.curves.length-1),i0=Math.floor(k),i1=Math.min(i0+1,R.curves.length-1),f=k-i0;
    const cv=R.curves[i0].map((p,j)=>[p[0],lerp(p[1],R.curves[i1][j][1],f)]);
    curve(cv,1,K.need,3,a*prog(T,t0+.3,t0+1));
    const lam=Math.exp(lerp(Math.log(R.lams[i0]),Math.log(R.lams[i1]),f));
    chipW('penalty λ',u<.02?'0':(lam<.01?lam.toExponential(0):f2(lam)),360,478,K.seen,a*prog(T,t0+1,t0+1.5),230);
    txt('a penalty on big weights calms the curve',360,520,{size:16,w:700,color:K.ok,a:a*prog(T,t0+5,t0+6)});}
};
})();
