// Stage "attention": 5 tokens with 2-number vectors, r looks back at 4 words: score -> exp -> weight, arcs sized by weight, mixed row, terminal, Q/K/V teaser (ML, Line by Line part 23).
// SPEC.sp: v {words[5], E[5][2], s[4], e[4], esum, w[4], out[2]}, term [str], scenes, at
(function(){
STAGES.attention=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  const TY=274,CW=56,cx=i=>360+(i-2)*100,f2=v=>(Math.round(v*100)/100).toString(),f1=v=>(Math.round(v*10)/10).toString();
  const chip=(s,x,y,col,al,w=CW)=>{const t=tw(s,13,'M',600);boxLabel(s,x,y,{a:al,color:col,size:13,pad:Math.max(8,w-t),w:600});};
  const RY={s:372,e:408,w:444},LX=46;
  let a=sc('main');if(a>0){
    // ---- token row
    const ta=a*P(A.text5);
    if(ta>0){V.words.forEach((n,i)=>chip(n,cx(i),TY,i==4?K.need:K.x,ta*P(A.text5+.1+i*.12)));}
    // ---- vectors
    const va=a*P(A.l3);
    if(va>0){V.E.forEach((r,i)=>txt('('+r[0]+', '+r[1]+')',cx(i),TY+34,{size:14,w:700,color:i==4?K.need:K.white,a:va*P(A.l3+.2+i*.12)}));
      txt('E',LX,TY+34,{size:12,w:700,color:K.dim,a:va,align:'left'});}
    // ---- query outline on r
    const qa=a*P(A.l4)*(1-P(A.l6-.2));
    if(qa>0){C.save();C.globalAlpha*=qa;rr(cx(4)-CW/2-4,TY-16,CW+8,66,8);C.strokeStyle=K.need;C.lineWidth=2.4;C.stroke();C.restore();
      boxLabel('q = r, the query',cx(4)-30,TY+72,{a:qa,color:K.need,size:12,pad:14});}
    // ---- X bracket over the four earlier words
    const xa=a*P(A.l5);
    if(xa>0){const x0=cx(0)-CW/2,x1=cx(3)+CW/2,y=TY+52;C.save();C.globalAlpha*=xa*(1-P(A.l9+.6));C.strokeStyle=K.x;C.lineWidth=2.4;C.beginPath();C.moveTo(x0,y-6);C.lineTo(x0,y);C.lineTo(x1,y);C.lineTo(x1,y-6);C.stroke();C.restore();
      boxLabel('X = the 4 words before r',(x0+x1)/2,y+22,{a:xa*(1-P(A.l6-.2)),color:K.x,size:12,pad:14});}
    // ---- score row
    const sa=a*P(A.l6);
    if(sa>0){txt('score',LX,RY.s,{size:12,w:700,color:K.dim,a:sa,align:'left'});
      const T0=[A.sc0,A.sc1,A.sc2,A.sc3];
      V.s.forEach((v,i)=>{const g=prog(T,T0[i],T0[i]+.4);if(g<=0)return;
        if(T>=T0[i]&&T<T0[i]+1.8){C.save();C.globalAlpha*=sa*g;rr(cx(i)-34,RY.s-14,68,28,6);C.fillStyle=hexA(K.need,.2);C.fill();C.restore();}
        txt(String(v),cx(i),RY.s,{size:18,w:700,color:K.white,a:sa*g});});
      if(T<A.sc0&&T<A.l7)txt('X @ q: a dot product per word',360,RY.s,{size:12,w:600,color:K.need,a:sa});}
    // ---- exp row
    const ea=a*P(A.l7);
    if(ea>0){txt('exp',LX,RY.e,{size:12,w:700,color:K.dim,a:ea,align:'left'});
      const T0=[A.ex0,A.ex1,A.ex2,A.ex3];
      V.e.forEach((v,i)=>{const g=prog(T,T0[i],T0[i]+.4);if(g<=0)return;txt(f1(v),cx(i),RY.e,{size:18,w:700,color:K.white,a:ea*g});});
      if(T<A.ex0&&T<A.l8)txt('np.exp(s): all positive',360,RY.e,{size:12,w:600,color:K.need,a:ea});
      const sm=ea*P(A.tot)*(1-P(A.wts-.2));if(sm>0)boxLabel('total '+f1(V.esum),600,RY.e,{a:sm,color:K.need,size:12,pad:12});}
    // ---- weight row + bars + arcs
    const wa=a*P(A.l8);
    if(wa>0){txt('weight',LX,RY.w,{size:12,w:700,color:K.dim,a:wa,align:'left'});
      const T0=[A.w0,A.w1,A.w2,A.w3];
      if(T<A.w0&&T<A.l9)txt('e / e.sum(): they add up to 1',360,RY.w,{size:12,w:600,color:K.ok,a:wa});
      V.w.forEach((v,i)=>{const g=prog(T,T0[i],T0[i]+.5);if(g<=0)return;
        txt(f2(v),cx(i),RY.w,{size:18,w:700,color:K.ok,a:wa*g});
        rr(cx(i)-34,RY.w+18,Math.max(2,68*v*g*1.6),8,4);C.save();C.globalAlpha*=wa*g;C.fillStyle=hexA(K.ok,.8);C.fill();C.restore();
        C.save();C.globalAlpha*=wa*g;C.strokeStyle=hexA(K.ok,.85);C.lineWidth=1.5+v*12;C.beginPath();C.moveTo(cx(4),TY-18);C.quadraticCurveTo((cx(4)+cx(i))/2,TY-30-(4-i)*5,cx(i),TY-18);C.stroke();C.restore();});
      const hot=T>=A.most&&T<A.mix?prog(T,A.most,A.most+.3):0;
      if(hot>0){C.save();C.globalAlpha*=wa*hot;rr(cx(3)-36,RY.w-16,72,50,7);C.strokeStyle=K.ok;C.lineWidth=2.2;C.stroke();C.restore();}}
    // ---- mixed row
    const oa=a*P(A.mix);
    if(oa>0){boxLabel('new r = w @ X = ('+f2(V.out[0])+', '+f2(V.out[1])+')',360,492,{a:oa,color:K.seen,size:14,pad:20});}
    // ---- terminal
    const tr=a*P(A.l10);
    if(tr>0)terminal(60,528,600,74,'',[{text:'$ python part-23-attention.py',size:11,color:K.dim,w:500},{text:D.term[0],size:16,w:700,color:K.ok,a:P(A.l10+.4)}],{a:tr,lh:26});
  }
  a=sc('recap');if(a>0){const rows=[['score','each word, with a dot product',K.x,A.rc1],['softmax','scores into weights',K.need,A.rc2],['mix','the words, by those weights',K.ok,A.rc3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*70;if(g<=0)return;boxLabel(n,150,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',276,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,300,y,{f:'IN',size:17,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    txt('same vector, question and answer',360,290,{size:16,w:700,color:K.white,a:a*P(t0+.2)});
    [['Q','query',K.need],['K','key',K.x],['V','value',K.ok]].forEach(([l,n,col],i)=>{const g=prog(T,t0+1+i*.5,t0+1.5+i*.5),x=190+i*170;if(g<=0)return;
      C.save();C.globalAlpha*=a*g;rr(x-40,330,80,80,10);C.fillStyle=hexA(col,.2);C.fill();C.strokeStyle=col;C.lineWidth=2.4;C.stroke();C.restore();
      txt(l,x,370,{size:34,w:800,color:col,a:a*g});txt(n,x,432,{size:14,w:700,color:K.white,a:a*g});});
    txt('three matrices: self-attention',360,500,{size:15,w:700,color:K.need,a:a*P(t0+3)});}
};
})();
