// Stage "minibatch": 8 row dots, mini-batch pick, line + loss curves full-batch vs mini-batch, recap, momentum/ravine teaser (ML, Line by Line part 18).
// SPEC.sp: v {X[8], y[8], first[2], err[2], w1, b1, loss0, lf[5], lm[5], wm, bm, wf, bf}, term[2], scenes, at
(function(){
const f2=v=>(Math.round(v*100)/100).toFixed(2);
STAGES.minibatch=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  let a=sc('main');if(a>0){
    // ---- row dots
    const ra=a*P(A.task);
    for(let i=0;i<8;i++){const x=cellX(8,i,70,6),y=298,q=clamp(pop(T,A.task+.1+i*.12,.3,1.5));if(ra*q<=0)continue;
      const inB=T>=A.pick&&T<A.step1End&&V.first.includes(i),
            inB2=T>=A.l9&&T<A.pick&&false;
      C.save();C.globalAlpha*=ra*q;C.beginPath();C.arc(x,y,inB?20:16,0,7);C.fillStyle=hexA(inB?K.ok:K.x,inB?.9:.3);C.shadowColor=hexA(K.ok,.7);C.shadowBlur=inB?16:0;C.fill();C.restore();
      txt(String(i),x,y+1,{size:15,w:700,color:K.white,a:ra*q});
      const la=ra*P(A.l2+.3*i/8+.2);
      txt('x '+(i/4),x,y+31,{size:11,w:600,color:K.dim,a:la});
      txt('y '+(2*i/4+1),x,y+45,{size:11,w:600,color:K.dim,a:ra*P(A.l3+.2)});}
        const fullA=a*P(A.until)*(1-P(A.l1-.2));if(fullA>0){boxLabel('every step used all 8 rows',360,548,{a:fullA*(1-P(A.sgdName-.4)),color:K.bad,size:14,pad:22});
      boxLabel('a step on 2 rows: a mini-batch (SGD)',360,548,{a:fullA*P(A.sgdName),color:K.ok,size:14,pad:22});}
    // ---- plot (line fit)
    const pa=a*P(A.l6);
    const PX0=70,PX1=340,PY0=394,PY1=478,px=x=>lerp(PX0,PX1,x/2),py=y=>lerp(PY1,PY0,(y-0)/5);
    if(pa>0){C.save();C.globalAlpha*=pa;C.strokeStyle=hexA(K.white,.7);C.lineWidth=1.4;C.beginPath();C.moveTo(PX0,PY0-4);C.lineTo(PX0,PY1);C.lineTo(PX1+6,PY1);C.stroke();C.restore();
      V.X.forEach((x,i)=>{C.save();C.globalAlpha*=pa;C.beginPath();C.arc(px(x),py(V.y[i]),4.5,0,7);C.fillStyle=K.x;C.fill();C.restore();});
      let w=0,b=0;if(T>=A.step1)(w=V.w1,b=V.b1);
      if(T>=A.runBs2){const q=eIO(prog(T,A.runBs2,A.runBs2+3));w=lerp(w,V.wm,q);b=lerp(b,V.bm,q);}
      C.save();C.globalAlpha*=pa;C.strokeStyle=K.ok;C.lineWidth=3;C.shadowColor=hexA(K.ok,.5);C.shadowBlur=8;C.beginPath();C.moveTo(px(0),py(b));C.lineTo(px(1.9),py(w*1.9+b));C.stroke();C.restore();
      boxLabel(`w ${f2(w)}   b ${f2(b)}`,205,374,{a:pa,color:K.ok,size:13,pad:18});}
    // ---- first step: batch errors
    const sa=a*P(A.errs)*(1-P(A.runBs2-.3));
    if(sa>0){boxLabel(`rows ${V.first[0]}, ${V.first[1]}:  err ${V.err[0]}, ${V.err[1]}`,360,520,{a:sa*(1-P(A.avgW)),color:K.bad,size:13,pad:20});
      boxLabel('(err \u00d7 X).mean = \u22122  \u2192  w = 0.20',360,520,{a:sa*P(A.avgW)*(1-P(A.avgB)),color:K.need,size:13,pad:20});
      boxLabel('err.mean = \u22122.5  \u2192  b = 0.25',360,520,{a:sa*P(A.avgB),color:K.need,size:13,pad:20});}
    // ---- epoch / batch-size chips
    const ea=a*P(A.l4);if(ea>0){boxLabel('bs = 8: all rows',130,568,{a:ea*(1-P(A.runBs2-.3)),color:K.x,size:12,pad:14});boxLabel('bs = 2: mini-batch',310,568,{a:ea*(1-P(A.runBs2-.3)),color:K.ok,size:12,pad:14});}
    const ep=a*P(A.l7)*(1-P(A.runBs2-.3));if(ep>0)boxLabel('5 epochs = 5 passes',555,568,{a:ep,color:K.need,size:12,pad:14});
            // ---- loss curves
    const ca=a*P(A.runBs2-.2);
    if(ca>0){const X0=440,X1=670,Y0=394,Y1=478,cx=e=>lerp(X0,X1,e/5),cy=l=>lerp(Y1,Y0,Math.min(l,9)/9);
      C.save();C.globalAlpha*=ca;C.strokeStyle=hexA(K.white,.7);C.lineWidth=1.4;C.beginPath();C.moveTo(X0,Y0-4);C.lineTo(X0,Y1);C.lineTo(X1+6,Y1);C.stroke();
      [0,3,6,9].forEach(v=>txt(String(v),X0-12,cy(v),{size:10,color:K.dim}));[0,1,2,3,4,5].forEach(e=>txt(String(e),cx(e),Y1+12,{size:10,color:K.dim}));
      txt('loss by epoch',X0+10,Y0-14,{size:12,w:700,color:K.bad,align:'left'});
      const draw=(arr,col,t0,t1)=>{const e=prog(T,t0,t1)*5;if(e<=0)return;C.beginPath();C.moveTo(cx(0),cy(V.loss0));
        for(let k=1;k<=5;k++){if(e>=k)C.lineTo(cx(k),cy(arr[k-1]));else{const f=e-(k-1);C.lineTo(cx(k-1+f),cy(lerp(k==1?V.loss0:arr[k-2],arr[k-1],f)));break;}}
        C.strokeStyle=col;C.lineWidth=3;C.stroke();};
      draw(V.lm,K.ok,A.runBs2+.5,A.runBs2+3.5);draw(V.lf,K.x,A.runBs8,A.runBs8+3);C.restore();
      boxLabel('bs 8',X1-30,Y0+2,{a:ca*P(A.runBs8),color:K.x,size:11,pad:12});boxLabel('bs 2',X1-30,Y0+24,{a:ca*P(A.runBs2+.5),color:K.ok,size:11,pad:12});}
        // ---- terminal
    const tr=a*P(A.printout);
    if(tr>0)terminal(60,497,600,84,'',[{text:'$ python part-18-mini-batches.py',size:11,color:K.dim,w:500},
      {text:D.term[0],size:16,w:700,color:K.white,a:P(A.out8)},{text:D.term[1],size:16,w:700,color:K.white,a:P(A.out2)}],{a:tr,lh:24});
  }
  a=sc('recap');if(a>0){const rows=[['shuffle','R N G dot permutation',K.seen,A.r1],['a few rows','k = order[i : i + bs]',K.x,A.r2],['step on their average','.mean()',K.need,A.r3],['many cheap steps','beat a few big ones',K.ok,A.r4]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=310+i*72;if(g<=0)return;boxLabel(n,190,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',340,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,364,y,{f:'IN',size:17,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],cx0=360,cy0=420;
    for(let k=1;k<=4;k++){C.save();C.globalAlpha*=a*P(t0+.2);C.beginPath();C.ellipse(cx0,cy0,k*45,k*15,0,0,7);C.strokeStyle=hexA(K.x,.35);C.lineWidth=1.5;C.stroke();C.restore();}
    // plain steps zigzag, momentum glides
    const zz=prog(T,t0+1,t0+4);if(zz>0){C.save();C.globalAlpha*=a;C.beginPath();const n=Math.floor(zz*10);
      for(let i=0;i<=n;i++){const x=cx0-170+i*34,y=cy0+(i%2?28:-28)*(1-i/12);i?C.lineTo(x,y):C.moveTo(x,y);}C.strokeStyle=K.bad;C.lineWidth=3;C.stroke();C.restore();}
    const gl=prog(T,t0+2.5,t0+5.5);if(gl>0){C.save();C.globalAlpha*=a;C.beginPath();const n=Math.floor(gl*40);
      for(let i=0;i<=n;i++){const x=cx0-170+i*340/40,y=cy0+Math.sin(i/6)*14*(1-i/40);i?C.lineTo(x,y):C.moveTo(x,y);}C.strokeStyle=K.ok;C.lineWidth=3;C.stroke();
      const x=cx0-170+n*340/40,y=cy0+Math.sin(n/6)*14*(1-n/40);C.beginPath();C.arc(x,y,9,0,7);C.fillStyle=K.ok;C.shadowColor=hexA(K.ok,.7);C.shadowBlur=14;C.fill();C.restore();}
    txt('a ball in a ravine',360,288,{size:17,w:700,color:K.white,a:a*P(t0+.4)});
    txt('plain steps zigzag',200,520,{size:15,w:700,color:K.bad,a:a*P(t0+2)});txt('momentum glides',520,520,{size:15,w:700,color:K.ok,a:a*P(t0+3.5)});
    txt('momentum and Adam',360,566,{size:17,w:700,color:K.white,a:a*P(t0+5)});}
};
})();
