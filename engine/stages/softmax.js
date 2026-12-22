// Stage "softmax": scores -> exp -> probabilities as three bar columns (ML, Line by Line part 17) + big-score trick + mini-batch teaser.
// SPEC.sp: v {z[3], e[3], esum, p[3]}, term [3 lines], scenes, at
(function(){
const NM=['cat','dog','bird'],CL=[K.x,K.need,K.seen],RY=[330,382,434];
const f2=v=>(Math.round(v*100)/100).toFixed(2);
STAGES.softmax=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  let a=sc('main');if(a>0){
    const X1=104,X2=290,X3=480,Y0=290;
    // row names
    const na=a*P(A.task);
    NM.forEach((n,i)=>txt(n,50,RY[i],{size:15,w:700,color:CL[i],a:na*clamp(pop(T,A.task+.2+i*.3,.3,1.5)),align:'left'}));
    // column 1: scores
    const c1=a*P(A.scoresShow-.2);
    if(c1>0){txt('score z',X1+40,Y0,{size:14,w:700,color:K.dim,a:c1});
      V.z.forEach((v,i)=>{const q=prog(T,A.zt[i],A.zt[i]+.5);if(q<=0)return;C.save();C.globalAlpha*=c1*q;rr(X1,RY[i]-12,Math.max(2,v*35*q),24,5);C.fillStyle=hexA(CL[i],.8);C.fill();C.restore();
        txt(String(v),X1+Math.max(2,v*35)+8,RY[i],{size:15,w:700,color:K.white,a:c1*q,align:'left'});});
      const sa=c1*P(A.addThree)*(1-P(A.l4-.3));if(sa>0)boxLabel('sum = 3, not 1',X1+50,476,{a:sa,color:K.bad,size:13,pad:16});}
    // column 2: exp
    const c2=a*P(A.l4);
    if(c2>0){txt('e = np.exp(z)',X2+60,Y0,{size:14,w:700,color:K.dim,a:c2});
      txt('\u2192',X1+168,RY[1],{size:24,w:700,color:K.dim,a:c2});
      V.e.forEach((v,i)=>{const q=prog(T,A.l4+.4+i*.25,A.l4+1+i*.25);if(q<=0)return;C.save();C.globalAlpha*=c2*q;rr(X2,RY[i]-12,v*14*q,24,5);C.fillStyle=hexA(CL[i],.8);C.fill();C.restore();
        const lb=P(A.ex[i]);txt(f2(v),X2+v*14+8,RY[i],{size:15,w:700,color:K.white,a:c2*lb,align:'left'});});
      const sa=c2*P(A.total)*(1-P(A.divide-.1));if(sa>0)boxLabel('sum = '+f2(V.esum),X2+60,476,{a:sa,color:K.need,size:13,pad:16});}
    // column 3: probabilities
    const c3=a*P(A.l5);
    if(c3>0){txt('p = e / e.sum()',X3+60,Y0,{size:14,w:700,color:K.dim,a:c3});
      txt('\u2192',X2+168,RY[1],{size:24,w:700,color:K.dim,a:c3});
      V.p.forEach((v,i)=>{const q=prog(T,A.l5+.4+i*.25,A.l5+1+i*.25);if(q<=0)return;C.save();C.globalAlpha*=c3*q;rr(X3,RY[i]-12,v*150*q,24,5);C.fillStyle=hexA(CL[i],.8);C.fill();C.restore();
        txt(f2(v),X3+v*150+8,RY[i],{size:15,w:700,color:K.white,a:c3*P(A.pv[i]),align:'left'});});
      const sa=c3*P(A.addOne)*(1-P(A.bird9-.2));if(sa>0)boxLabel('0.67 + 0.24 + 0.09 = 1',X3+70,476,{a:sa,color:K.ok,size:13,pad:16});
      const ba=c3*P(A.bird9)*(1-P(A.same-.2));if(ba>0)boxLabel('bird: score 0, still 9%',X3+70,476,{a:ba,color:K.seen,size:13,pad:16});}
    // winner ring
    const wa=a*P(A.printCat);if(wa>0){C.save();C.globalAlpha*=wa;rr(46,RY[0]-20,610,40,8);C.lineWidth=2;C.strokeStyle=K.ok;C.stroke();C.restore();}
    // big-score trick
    const ta=a*P(A.big)*(1-P(A.run-.2));
    if(ta>0){boxLabel('np.exp(1002) = inf   inf / inf = nan',X2+50,540,{a:ta,color:K.bad,size:14,pad:22});
      boxLabel('subtract the biggest: 0, \u22121, \u22122',X2+50,508,{a:ta*P(A.sub),color:K.ok,size:14,pad:22});}
    const sa2=a*P(A.same);if(sa2>0)boxLabel('1002, 1001, 1000 gives the same chances',X2+50,476,{a:sa2,color:K.ok,size:13,pad:18});
    // terminal
    const tr=a*P(A.run);
    if(tr>0)terminal(60,497,600,104,'',[{text:'$ python part-17-softmax.py',size:11,color:K.dim,w:500},
      {text:D.term[0],size:15,w:700,color:K.white,a:P(A.addOne)},{text:D.term[1],size:15,w:700,color:K.white,a:P(A.printCat)},{text:D.term[2],size:15,w:700,color:K.white,a:P(A.same)}],{a:tr,lh:20});
  }
  a=sc('recap');if(a>0){const rows=[['np.exp(z)','every score positive, big ones count most',K.need,A.r1],['e / e.sum()','divide by the total',K.x,A.r2],['p','chances that add to one',K.ok,A.r3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=330+i*80;if(g<=0)return;boxLabel(n,160,y,{a:a*g,color:col,size:18,pad:26});txt('\u2192',260,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,284,y,{f:'IN',size:16,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],cur=Math.floor(Math.max(0,T-t0-1.6)/1.0)%4,on=T>t0+1.6;
    txt('all rows, every step',200,288,{size:14,w:700,color:K.dim,a:a*P(t0+.2)*(1-P(t0+1.6))});
    for(let i=0;i<12;i++){const x=110+(i%6)*100,y=360+Math.floor(i/6)*70,q=clamp(pop(T,t0+.3+i*.06,.3,1.5)),hit=on&&Math.floor(i/3)==cur;
      C.save();C.globalAlpha*=a*q;C.beginPath();C.arc(x,y,hit?17:12,0,7);C.fillStyle=hexA(hit?K.ok:K.x,hit?.9:.35);C.shadowColor=hexA(K.ok,.6);C.shadowBlur=hit?14:0;C.fill();C.restore();}
    txt('a small handful at a time',360,480,{size:18,w:700,color:K.ok,a:a*P(t0+1.8)});
    if(on)boxLabel(`mini-batch ${cur+1} / 4`,360,530,{a:a,color:K.white,size:14,pad:22});
    txt('mini-batches',360,288,{size:18,w:700,color:K.ok,a:a*P(t0+1.6)});}
};
})();
