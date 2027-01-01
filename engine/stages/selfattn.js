// Stage "selfattn": 5 tokens, three 2x2 matrices Wq/Wk/Wv, Q/K/V rows, scores -> weights with arcs, mix of V vs part-23 mix, terminal, transformer-block teaser (ML, Line by Line part 24).
// SPEC.sp: v {words[5], E, Q, K, V [5][2], s[4], w[4], out[2], old[2]}, term [str], scenes, at
(function(){
STAGES.selfattn=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  const TY=276,CW=56,cx=i=>360+(i-2)*100,f2=v=>(Math.round(v*100)/100).toString();
  const chip=(s,x,y,col,al,w=CW)=>{const t=tw(s,13,'M',600);boxLabel(s,x,y,{a:al,color:col,size:13,pad:Math.max(8,w-t),w:600});};
  const vec=r=>'('+r[0]+', '+r[1]+')';
  const LX=46,RQ=394,RK=416,RV=438,RS=462,RW=484;
  const mats=[['W q','1 0 / 0 1','identity',K.need,A.l3,150],['W k','0 1 / 1 0','swap',K.x,A.l4,360],['W v','1 0 / 0 2','double 2nd',K.ok,A.l5,570]];
  let a=sc('main');if(a>0){
    // token row + E
    const ta=a*P(A.text5);
    if(ta>0){V.words.forEach((n,i)=>chip(n,cx(i),TY,i==4?K.need:K.x,ta*P(A.text5+.1+i*.12)));}
    const va=a*P(A.l2);
    if(va>0){V.E.forEach((r,i)=>txt(vec(r),cx(i),TY+28,{size:14,w:700,color:i==4?K.need:K.white,a:va*P(A.l2+.2+i*.12)}));
      txt('E',LX,TY+28,{size:12,w:700,color:K.dim,a:va,align:'left'});}
    // three roles (before the matrices)
    const ra=a*P(A.roles)*(1-P(A.l3-.2));
    if(ra>0){[['query','to ask',K.need],['key','to be matched',K.x],['value','to hand over',K.ok]].forEach(([n,c,col],i)=>{const g=prog(T,A.roles+i*.9,A.roles+i*.9+.4);if(g<=0)return;
      boxLabel(n+': '+c,150+i*210,346,{a:ra*g,color:col,size:14,pad:16});});}
    // matrices
    mats.forEach(([n,m,c,col,t0,x])=>{const g=a*P(t0);if(g<=0)return;const out=(1-P(A.l6+.2))*0+1;
      C.save();C.globalAlpha*=g;rr(x-62,326,124,42,9);C.fillStyle=hexA(col,.16);C.fill();C.strokeStyle=col;C.lineWidth=2;C.stroke();C.restore();
      txt(n,x-40,342,{size:15,w:800,color:col,a:g});txt(m,x+18,342,{size:13,w:700,color:K.white,a:g,f:'M'});txt(c,x,360,{size:11,w:600,color:K.dim,a:g});});
    // Q K V rows
    const qa=a*P(A.l6);
    if(qa>0){[['Q',V.Q,K.need,RQ,A.l6+.3],['K',V.K,K.x,RK,A.l6+.9],['V',V.V,K.ok,RV,A.l6+1.5]].forEach(([n,M,col,y,t0])=>{const g=prog(T,t0,t0+.4);if(g<=0)return;
      txt(n,LX,y,{size:16,w:800,color:col,a:qa*g,align:'left'});M.forEach((r,i)=>txt(vec(r),cx(i),y,{size:14,w:700,color:i==4&&n=='Q'?K.need:K.white,a:qa*g}));});}
    // query box on Q[4], keys bracket on K[:4]
    const ba=a*P(A.l7)*(1-P(A.mix-.2));
    if(ba>0){C.save();C.globalAlpha*=ba;rr(cx(4)-40,RQ-14,80,28,6);C.strokeStyle=K.need;C.lineWidth=2.2;C.stroke();
      rr(cx(0)-40,RK-14,cx(3)-cx(0)+80,28,6);C.strokeStyle=K.x;C.stroke();C.restore();}
    // keys explanation
    const ka=a*P(A.step1)*(1-P(A.soft-.2));
    if(ka>0){const T0=[A.k0,A.k1,A.k3];[0,1,3].forEach((i,j)=>{if(T>=T0[j]&&T<T0[j]+1.6){const g=Math.min(1,prog(T,T0[j],T0[j]+.3));C.save();C.globalAlpha*=ka*g;rr(cx(i)-36,RK-14,72,28,6);C.fillStyle=hexA(K.x,.28);C.fill();C.restore();}});}
    // score row
    const sa=a*P(A.l7);
    if(sa>0){txt('score',LX,RS,{size:12,w:700,color:K.dim,a:sa,align:'left'});
      if(T<A.sc)txt('Q[4] @ K[:4].T: one score per word',360,RS,{size:12,w:600,color:K.need,a:sa});
      V.s.forEach((v,i)=>{const g=prog(T,A.sc+i*.35,A.sc+i*.35+.4);if(g<=0)return;txt(String(v),cx(i),RS,{size:18,w:700,color:K.white,a:sa*g});});}
    // weight row + bars + arcs
    const wa=a*P(A.l9);
    if(wa>0){txt('weight',LX,RW,{size:12,w:700,color:K.dim,a:wa,align:'left'});
      if(T<A.w0)txt('np.exp, then e / e.sum()',360,RW,{size:12,w:600,color:K.ok,a:wa});
      const T0=[A.w0,A.w1,A.w2,A.w3];
      V.w.forEach((v,i)=>{const g=prog(T,T0[i],T0[i]+.5);if(g<=0)return;
        txt(f2(v),cx(i),RW,{size:18,w:700,color:K.ok,a:wa*g});
        C.save();C.globalAlpha*=wa*g;C.strokeStyle=hexA(K.ok,.85);C.lineWidth=1.5+v*12;C.beginPath();C.moveTo(cx(4),TY-18);C.quadraticCurveTo((cx(4)+cx(i))/2,TY-30-(4-i)*5,cx(i),TY-18);C.stroke();C.restore();});}
    // mix of values
    const oa=a*P(A.mix);
    if(oa>0){boxLabel('out = w @ V = ('+f2(V.out[0])+', '+f2(V.out[1])+')',230,510,{a:oa,color:K.seen,size:14,pad:16});}
    const la=a*P(A.last);
    if(la>0)boxLabel('part 23 (E): ('+f2(V.old[0])+', '+f2(V.old[1])+')',560,510,{a:la,color:K.dim,size:11,pad:10});
    // terminal
    const tr=a*P(A.l11);
    if(tr>0)terminal(60,532,600,64,'',[{text:'$ python part-24-self-attention.py',size:11,color:K.dim,w:500},{text:D.term[0],size:16,w:700,color:K.ok,a:P(A.l11+.4)}],{a:tr,lh:22});
  }
  a=sc('recap');if(a>0){const rows=[['query','asks, matched against keys',K.need,A.rc1],['key','makes the weights',K.x,A.rc1+1.2],['value','is what gets mixed',K.ok,A.rc2]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*70;if(g<=0)return;boxLabel(n,150,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',276,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,300,y,{f:'IN',size:17,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    txt('one word is not enough',360,290,{size:16,w:700,color:K.white,a:a*P(t0+.2)});
    [['attention',K.need],['small network',K.x],['+ input',K.ok]].forEach(([n,col],i)=>{const g=prog(T,t0+1.2+i*.8,t0+1.7+i*.8),x=130+i*230;if(g<=0)return;
      C.save();C.globalAlpha*=a*g;rr(x-80,340,160,70,10);C.fillStyle=hexA(col,.2);C.fill();C.strokeStyle=col;C.lineWidth=2.4;C.stroke();C.restore();
      txt(n,x,375,{size:17,w:800,color:col,a:a*g});if(i<2)txt('\u2192',x+115,375,{size:24,w:700,color:K.dim,a:a*g});});
    txt('part 25: the transformer block',360,470,{size:15,w:700,color:K.need,a:a*P(t0+4)});}
};
})();
