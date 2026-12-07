// Stage "lrates": the same line trained with three learning rates (ML, Line by Line part 02).
// SPEC.lr: xs, ys, N (steps), lrs[3], tags[3], runs[3] = [[w,b,loss] per step 0..N],
//   scenes {cols,recap,teaser:[t0,t1]}, seg[3] = [{t0,t1,s0,s1}] (which step each run shows over time),
//   at {...} named times (see build.py)
(function(){
const COL=[()=>K.x,()=>K.ok,()=>K.bad];
function num(v){const a=Math.abs(v);if(a>=1e6)return v.toExponential(2).replace('e+','e');if(a>=1000)return Math.round(v).toLocaleString('en-US');if(a>=100)return String(Math.round(v));if(a>=10)return v.toFixed(1);if(a<.01&&a>0)return v.toFixed(4);return v.toFixed(a<1?3:2).replace(/0+$/,'').replace(/\.$/,'');}
function stepOf(D,i,T){let s=0;for(const g of D.seg[i]){if(T<g.t0)break;s=lerp(g.s0,g.s1,eIO(prog(T,g.t0,g.t1)));}return s;}
function at(tr,s){s=clamp(s,0,tr.length-1);const i=Math.floor(s),j=Math.min(i+1,tr.length-1),f=s-i;return[lerp(tr[i][0],tr[j][0],f),lerp(tr[i][1],tr[j][1],f),lerp(tr[i][2],tr[j][2],f)];}
function chipW(label,val,x,y,c,a,w=130){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-17,w,34,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:15,w:700,color:K.white,align:'right'});C.restore();}
function mini(D,T,cx,w,b,o){const x0=cx-80,x1=cx+80,y0=326,y1=432,px=x=>lerp(x0,x1,x/5),py=y=>lerp(y1,y0,y/12);C.save();C.globalAlpha*=o.a;
  C.strokeStyle=hexA(K.white,.7);C.lineWidth=1.4;C.beginPath();C.moveTo(x0,y0-4);C.lineTo(x0,y1);C.lineTo(x1+6,y1);C.stroke();
  [1,2,3,4].forEach(v=>txt(String(v),px(v),y1+12,{size:11,color:K.dim}));
  C.save();C.beginPath();C.rect(x0,y0-4,x1-x0+6,y1-y0+4);C.clip();
  if(o.line>0){C.save();C.globalAlpha*=o.line;C.strokeStyle=o.c;C.lineWidth=3;C.shadowColor=hexA(o.c,.5);C.shadowBlur=8;C.beginPath();C.moveTo(px(0),py(b));C.lineTo(px(5.2),py(w*5.2+b));C.stroke();C.restore();}
  C.restore();
  D.xs.forEach((x,i)=>{const q=o.pts?pop(T,o.pts+i*.3,.4,2.2):1;if(q<=0)return;C.beginPath();C.arc(px(x),py(D.ys[i]),6*q,0,7);C.fillStyle=K.x;C.shadowColor=hexA(K.x,.6);C.shadowBlur=8;C.fill();C.shadowBlur=0;});
  C.restore();}
STAGES.lrates=(T)=>{const D=SPEC.lr,S=D.scenes,A=D.at,N=D.N,sc=k=>win(T,S[k],.35);
  let a=sc('cols');if(a>0){
    const hook=T<A.task, lineA=hook?1-prog(T,A.task-.4,A.task):prog(T,A.inside,A.inside+.4);
    const ptsAt=T<A.task?0:A.pts;
    D.lrs.forEach((lr,i)=>{const cx=140+i*220,col=COL[i](),tr=D.runs[i];
      const chipA=hook?prog(T,.3+i*.2,.7+i*.2):(i===0?prog(T,A.l1,A.l1+.4):i===1?prog(T,A.l2,A.l2+.4):prog(T,A.l3,A.l3+.4));
      const runT=hook?(T-.6)/(A.task-1.2):0;
      let s=hook?20*eIO(clamp(runT)):stepOf(D,i,T);
      if(hook){s=Math.min(s,20);}
      const [w,b,L]=at(tr,s);
      const turn=hook?1:(T<A.sm?1:T<A.mid?(i===0?1:.4):T<A.big?(i===1?1:(i===0?.75:.4)):1);
      const alpha=a*(hook?1:Math.max(.5,turn));
      chipW('lr',String(lr),cx,292,col,a*chipA);
      const tagA=hook?0:prog(T,D.tagT[i],D.tagT[i]+.4);txt(D.tags[i],cx,319,{size:13,w:700,color:col,a:a*tagA});
      mini(D,T,cx,w,b,{a:alpha*(hook?1:(T<A.task?0:1)),c:col,line:lineA,pts:T<A.task?0:A.pts});
      if(hook)mini(D,T,cx,w,b,{a:0,c:col,line:0});
      // step bar ∝ lr (between "scaled by L R" and the first run), then the step counter in its place
      const bq=prog(T,A.scaled,A.scaled+.5)*(1-prog(T,A.sm-.4,A.sm));
      if(bq>0){const bw=Math.max(3,lr/.2*150);C.save();C.globalAlpha*=a*bq;C.fillStyle=hexA(col,.85);rr(cx-75,447,bw,6,3);C.fill();txt('step size ∝ L R',cx,466,{size:11,color:K.dim});C.restore();}
      const ca=hook?1:prog(T,A.inner,A.inner+.4)*(1-bq);
      if(ca>0)txt(`step ${Math.round(s)} / ${N}`,cx,462,{size:13,w:600,color:K.white,a:a*ca});
      if(T>=A.sm||hook){const q=hook?1:prog(T,A.sm,A.sm+.4);chipW('loss',num(L),cx,488,K.bad,a*q);chipW('w',num(w),cx,524,K.need,a*q);}
      // terminal result
      const tq=hook?0:prog(T,A.prnt,A.prnt+.5);if(tq>0){const fa=prog(T,D.doneT[i],D.doneT[i]+.4);C.save();C.globalAlpha*=a*tq;rr(cx-90,552,180,40,10);C.fillStyle='#0a0e14';C.fill();C.lineWidth=1.4;C.strokeStyle=hexA(K.white,.6);C.stroke();
        txt(`${lr} ${D.printed[i]}`,cx,573,{f:'IN',size:17,w:700,color:K.white,a:fa});if(fa<=0)txt('$ python',cx-50,573,{size:13,color:K.dim,a:.8});C.restore();}
    });
  }
  a=sc('recap');if(a>0){const rows=[['0.001','too small','crawls',K.x,A.tsmall],['0.05','just right','lands',K.ok,A.tright],['0.2','too big','explodes',K.bad,A.tbig]];
    rows.forEach(([lr,tag,res,col,t],i)=>{const q=prog(T,t,t+.5),y=345+i*78;if(q<=0)return;chipW('lr',lr,160,y,col,a*q);txt('→',262,y,{size:26,w:700,color:K.dim,a:a*q});txt(tag,400,y,{size:21,w:700,color:col,a:a*q});txt(res,560,y,{f:'IN',size:22,w:800,color:K.white,a:a*q});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    txt('before: one number',200,310,{size:15,color:K.dim,a:a*prog(T,t0+.3,t0+.8)});
    const q0=pop(T,t0+.5,.4,2);if(q0>0){boxLabel('w',200,360,{a:a*clamp(q0),color:K.need,size:22});}
    txt('part 3: a whole vector',470,310,{size:15,color:K.dim,a:a*prog(T,t0+1.6,t0+2.1)});
    ['w₁','w₂','w₃','w₄'].forEach((n,i)=>{const q=pop(T,t0+2+i*.3,.4,2);if(q>0)boxLabel(n,400+i*62-0,360,{a:a*clamp(q),color:K.need,size:20,pad:14});});
    const qa=prog(T,t0+3.6,t0+4.2);txt('many features → many weights',360,450,{size:19,w:700,color:K.ok,a:a*qa});}
};
})();
