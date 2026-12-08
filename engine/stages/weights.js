// Stage "weights": gradient descent with a weight VECTOR (ML, Line by Line part 03).
// SPEC.wt: X (4x3), y, N, trace [[w1,w2,w3,loss] per step 0..N], grad0 [3], lr,
//   scenes {main,recap,teaser:[t0,t1]}, at {...named times}, run [{t0,t1,s0,s1,log}], poly {pts,curve,newpt}
(function(){
const MI=v=>(v<0?'−':'')+Math.abs(v);
function f2(v){if(Math.abs(v)<.005)return'0';return (v<0?'\u2212':'')+String(+Math.abs(v).toFixed(2));}
function f1(v){return (v<0?'−':'')+String(+Math.abs(v).toFixed(1));}
function chipW(label,val,x,y,c,a,w=130,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:15,w:700,color:col||K.white,align:'right'});C.restore();}
function stepNow(D,T){let s=0;for(const g of D.run){if(T<g.t0)break;const u=eIO(prog(T,g.t0,g.t1));s=g.log?Math.exp(lerp(Math.log(g.s0+1),Math.log(g.s1+1),u))-1:lerp(g.s0,g.s1,u);}return s;}
function at(tr,s){s=clamp(s,0,tr.length-1);const i=Math.floor(s),j=Math.min(i+1,tr.length-1),f=s-i;return tr[i].map((v,k)=>lerp(v,tr[j][k],f));}
const CX=[100,170,240],YC=330,PC=420,EC=510,ROW=i=>305+i*28;
STAGES.weights=(T)=>{const D=SPEC.wt,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35);
  let a=sc('main');if(a>0){
    const hook=T<A.task;
    let s=hook?(Math.exp(lerp(0,Math.log(D.N+1),eIO(clamp((T-.6)/(A.task-1.6)))))-1):stepNow(D,T);
    const cur=at(D.trace,s),w=cur.slice(0,3),L=cur[3];
    const barsA=hook?(1-prog(T,A.task-.5,A.task)):prog(T,A.wnot,A.wnot+.5);
    const tabA=prog(T,A.task,A.task+.4);
    // ---- table ----
    if(tabA>0){
      CX.forEach((x,j)=>{txt('x'+'₁₂₃'[j],x,275,{size:15,w:700,color:K.x,a:a*tabA});});
      const ya=prog(T,A.answers,A.answers+.4),pa=prog(T,A.errT,A.errT+.4),ea=prog(T,A.sub,A.sub+.4);
      txt('y',YC,275,{size:15,w:700,color:K.white,a:a*ya});txt('p = X@w',PC,275,{size:15,w:700,color:K.need,a:a*pa});txt('err',EC,275,{size:15,w:700,color:K.bad,a:a*ea});
      C.fillStyle=hexA(K.white,.15);C.fillRect(70,288,570,1);
      D.X.forEach((r,i)=>{const q=pop(T,A.task+.3+i*.2,.35,1.5);r.forEach((v,j)=>txt(String(v),CX[j],ROW(i),{f:'IN',size:17,w:600,color:K.x,a:a*clamp(q)}));
        txt(String(D.y[i]),YC,ROW(i),{f:'IN',size:17,w:700,color:K.white,a:a*ya});
        const p=r.reduce((u,v,j)=>u+v*w[j],0),e=p-D.y[i];
        txt(f2(p),PC,ROW(i),{f:'IN',size:17,w:600,color:K.need,a:a*pa});txt(f2(e),EC,ROW(i),{f:'IN',size:17,w:700,color:K.bad,a:a*ea});});
      // outline on the first row
      const rq=prog(T,A.row0,A.row0+.3)*(1-prog(T,A.row0+3.2,A.row0+3.6));
      if(rq>0){C.save();C.globalAlpha*=a*rq;rr(66,ROW(0)-15,290,30,7);C.lineWidth=2;C.strokeStyle=K.white;C.stroke();C.restore();}
      // outline on the whole feature block while X.T is explained
      const fq=prog(T,A.flip,A.flip+.3)*(1-prog(T,A.flip+6,A.flip+6.4));
      if(fq>0){C.save();C.globalAlpha*=a*fq;rr(66,262,230,150,9);C.lineWidth=2;C.strokeStyle=K.seen;C.stroke();C.restore();
        txt('X.T: 3 rows = 3 features',181,422,{size:13,w:700,color:K.seen,a:a*fq});}
      // first-row check
      const ck=prog(T,A.check,A.check+.4)*(1-prog(T,A.negT-.3,A.negT));
      if(ck>0){C.save();C.globalAlpha*=a*ck;rr(66,ROW(0)-15,290,30,7);C.lineWidth=2;C.strokeStyle=K.ok;C.stroke();C.restore();txt('1·2 + 0·(−1) + 2·3 = 8 ✓',480,414,{f:'IN',size:15,w:700,color:K.ok,a:a*ck});}
    }
    // ---- weight bars ----
    if(barsA>0){const z=520,u=26;C.save();C.globalAlpha*=a*barsA;
      C.fillStyle=hexA(K.white,.35);C.fillRect(70,z,200,1.5);
      const ta=prog(T,A.done+1.2,A.done+1.8);
      w.forEach((v,j)=>{const x=CX[j],h=-v*u,y0=h>0?z-h:z,hh=Math.abs(h);const col=(T>=A.negT&&j===1)?K.bad:K.need;
        C.fillStyle=hexA(col,.85);C.shadowColor=hexA(col,.5);C.shadowBlur=10;C.beginPath();C.roundRect(x-18,hh<2?z-1:Math.min(z,z+h),36,Math.max(hh,2),4);C.fill();C.shadowBlur=0;
        const vy=v>=0?z-v*u-13:z-v*u+13;txt(f2(v),x,vy,{f:'IN',size:15,w:700,color:K.white});
        txt('w'+'₁₂₃'[j],x,578,{size:15,w:700,color:col});
        if(ta>0){const ty=z-D.target[j]*u;C.save();C.globalAlpha*=ta;C.strokeStyle=K.ok;C.lineWidth=2;C.setLineDash([4,3]);C.beginPath();C.moveTo(x-26,ty);C.lineTo(x+26,ty);C.stroke();C.setLineDash([]);C.restore();}});
      if(ta>0)txt('target',292,z-D.target[0]*u-2,{size:12,w:700,color:K.ok,a:ta,align:'left'});
      C.restore();}
    // ---- right-hand readouts ----
    const RX=500;
    const sa=hook?barsA:prog(T,A.loop,A.loop+.4);
    if(sa>0){C.save();C.globalAlpha*=a*sa;rr(RX-84,432,168,32,8);C.fillStyle='#0b1017';C.fill();C.lineWidth=1.6;C.strokeStyle=hexA(K.white,.85);C.stroke();txt(`step ${Math.round(s)} / ${D.N}`,RX,449,{f:'IN',size:15,w:700,color:K.white});C.restore();}
    const la=hook?barsA:prog(T,A.lossT,A.lossT+.4);
    chipW('loss',L<.005?'0':(L<10?f2(L):f1(L)),RX,484,K.bad,a*la,168);
    const ga=prog(T,A.gradT,A.gradT+.4)*(1-prog(T,A.check,A.check+.3));
    if(ga>0){const g=D.grad0;C.save();C.globalAlpha*=a*ga;rr(RX-150,508,300,32,8);C.fillStyle=hexA(K.seen,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(K.seen,.8);C.stroke();
      txt('grad',RX-138,525,{size:14,w:700,color:K.seen,align:'left'});g.forEach((v,j)=>txt(f1(v),RX-48+j*68,525,{f:'IN',size:15,w:700,color:K.white,a:prog(T,A.gradT+.3+j*.25,A.gradT+.6+j*.25)}));C.restore();}
    const tq=prog(T,A.prnt,A.prnt+.5);
    if(tq>0){const fa=prog(T,A.done+1.2,A.done+1.6);C.save();C.globalAlpha*=a*tq;rr(RX-150,548,300,40,10);C.fillStyle='#0a0e14';C.fill();C.lineWidth=1.4;C.strokeStyle=hexA(K.white,.6);C.stroke();
      if(fa<=0)txt('$ python',RX-100,568,{size:14,color:K.dim});txt(D.printed,RX,568,{f:'IN',size:19,w:700,color:K.white,a:fa});C.restore();}
  }
  a=sc('recap');if(a>0){const rows=[['predict','X @ w',K.need,A.rp],['error','− y',K.bad,A.rs],['gradient','X.T @ err',K.seen,A.rf],['step','w -= lr · grad',K.ok,A.rst]];
    rows.forEach(([n,c,col,t],i)=>{const q=prog(T,t,t+.5),y=300+i*70;if(q<=0)return;boxLabel(n,170,y,{a:a*q,color:col,size:19,pad:26});txt('→',290,y,{size:24,w:700,color:K.dim,a:a*q});txt(c,330,y,{f:'IN',size:24,w:700,color:K.white,a:a*q,align:'left'});});
    txt('one gradient per weight',360,580,{size:17,w:700,color:K.ok,a:a*prog(T,A.rf+.8,A.rf+1.3)});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],P=D.poly,x0=80,x1=640,y0=300,y1=560,px=x=>lerp(x0,x1,x/6),py=y=>lerp(y1,y0,(y+2)/10);
    C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.6);C.lineWidth=1.4;C.beginPath();C.moveTo(x0,y0-6);C.lineTo(x0,y1);C.lineTo(x1,y1);C.stroke();
    const cq=prog(T,t0+.6,t0+3.4),n=Math.floor(cq*(P.curve.length-1));
    C.save();C.beginPath();C.rect(x0,y0-6,x1-x0,y1-y0+6);C.clip();C.strokeStyle=K.need;C.lineWidth=3;C.shadowColor=hexA(K.need,.5);C.shadowBlur=8;C.beginPath();P.curve.slice(0,n+1).forEach(([x,y],i)=>i?C.lineTo(px(x),py(y)):C.moveTo(px(x),py(y)));C.stroke();C.restore();
    P.pts.forEach(([x,y],i)=>{const q=pop(T,t0+.2+i*.12,.3,2);if(q>0){C.beginPath();C.arc(px(x),py(y),8*clamp(q),0,7);C.fillStyle=K.x;C.shadowColor=hexA(K.x,.6);C.shadowBlur=10;C.fill();C.shadowBlur=0;}});
    txt('every training point: fit ✓',360,586,{size:14,w:700,color:K.ok,a:prog(T,t0+3.4,t0+3.9)});
    const nq=prog(T,t0+4.2,t0+4.8);if(nq>0){const [nx,ny]=P.newpt,cv=P.newcurve;C.save();C.globalAlpha*=nq;C.beginPath();C.arc(px(nx),py(ny),9,0,7);C.fillStyle=K.panel;C.fill();C.lineWidth=3;C.strokeStyle=K.bad;C.stroke();
      C.strokeStyle=hexA(K.bad,.9);C.lineWidth=3;C.beginPath();C.moveTo(px(nx),py(ny));C.lineTo(px(nx),py(cv));C.stroke();txt('new point: way off',px(nx)-70,py(ny)-26,{size:14,w:700,color:K.bad});C.restore();}
    C.restore();}
};
})();
