// Stage "block": transformer block flow x -> attention -> (+) -> small network -> (+) -> out, with shortcut arcs, value lines, terminal, next-token teaser (ML, Line by Line part 25).
// SPEC.sp: v {x[2], a[2], x1[2], z[2], h[2], m[2], x2[2], w[4]}, term [str], scenes, at
(function(){
STAGES.block=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  const f2=v=>(Math.round(v*100)/100).toString(),vec=r=>'('+f2(r[0])+', '+f2(r[1])+')';
  const FY=335,XX=80,AX=205,P1=315,MX=425,P2=535,OX=635;
  // which node is busy: [start, node]
  const act=[[A.l8,'att'],[A.l12,'add1'],[A.l13,'mlp'],[A.l14,'add2'],[A.l15,'out'],[A.st1,'att'],[A.st2,'add1'],[A.st3,'mlp'],[A.st4,'add2'],[A.recap,'none']];
  let cur='none';act.forEach(([t,n])=>{if(T>=t)cur=n;});
  const node=(n)=>cur===n;
  const box=(cx,label,sub,col,g,on)=>{C.save();C.globalAlpha*=g;rr(cx-52,FY-28,104,56,10);C.fillStyle=hexA(col,on?.34:.14);C.fill();C.strokeStyle=col;C.lineWidth=on?3.4:2;C.stroke();C.restore();
    txt(label,cx,FY-8,{size:15,w:800,color:col,a:g});txt(sub,cx,FY+12,{size:11,w:600,color:K.dim,a:g});};
  const plus=(cx,g,on)=>{C.save();C.globalAlpha*=g;C.beginPath();C.arc(cx,FY,15,0,7);C.fillStyle=hexA(K.ok,on?.4:.15);C.fill();C.strokeStyle=K.ok;C.lineWidth=on?3.4:2;C.stroke();C.restore();txt('+',cx,FY+1,{size:22,w:800,color:K.ok,a:g});};
  const arrow=(x0,x1,g)=>{C.save();C.globalAlpha*=g;C.strokeStyle=K.dim;C.lineWidth=1.6;C.beginPath();C.moveTo(x0,FY);C.lineTo(x1,FY);C.stroke();C.beginPath();C.moveTo(x1,FY);C.lineTo(x1-7,FY-4);C.lineTo(x1-7,FY+4);C.closePath();C.fillStyle=K.dim;C.fill();C.restore();};
  const skip=(x0,x1,g,on)=>{C.save();C.globalAlpha*=g;C.strokeStyle=on?K.ok:hexA(K.ok,.7);C.lineWidth=on?3:2;C.setLineDash([6,5]);C.beginPath();C.moveTo(x0,FY);C.bezierCurveTo(x0,FY-62,x1,FY-62,x1,FY-16);C.stroke();C.restore();
    txt('shortcut',(x0+x1)/2,FY-56,{size:11,w:700,color:K.ok,a:g});};
  let a=sc('main');if(a>0){
    const xa=a*P(A.task);if(xa>0){boxLabel('x = r',XX,FY,{a:xa,color:K.need,size:15,pad:14});}
    const aa=a*P(A.l3);if(aa>0){box(AX,'attention','W k, W v',K.x,aa,node('att'));arrow(XX+30,AX-54,aa);}
    const ma=a*P(A.l5);if(ma>0){box(MX,'small net','W1, relu, W2',K.seen,ma,node('mlp'));arrow(P1+15,MX-54,ma);}
    const p1=a*P(A.l12);if(p1>0){arrow(AX+54,P1-16,p1);plus(P1,p1,node('add1'));skip(120,P1,p1,node('add1'));}
    const p2=a*P(A.l14);if(p2>0){arrow(MX+54,P2-16,p2);plus(P2,p2,node('add2'));skip(360,P2,p2,node('add2'));}
    const oa=a*P(A.l15);if(oa>0){arrow(P2+16,OX-34,oa);boxLabel('out',OX,FY,{a:oa,color:K.white,size:15,pad:14});}
    if(a*P(A.st1)>0){const wa=a*P(A.st1)*(1-P(A.st2-.2));if(wa>0)txt('weights '+V.w.map(f2).join('  '),AX,FY+48,{size:11,w:700,color:K.x,a:wa});}
    // value lines
    const rows=[[A.l7,'x = E[4]',vec(V.x),K.need],[A.st1,'a = w @ V',vec(V.a),K.x],[A.st2,'x + a',vec(V.x1),K.ok],[A.st3,'x @ W1, relu',vec(V.z)+' -> '+vec(V.h),K.seen],[A.times,'h @ W2',vec(V.m),K.seen],[A.st4,'x + h @ W2',vec(V.x2),K.ok]];
    rows.forEach(([t0,n,v,col],i)=>{const g=a*prog(T,t0,t0+.4);if(g<=0)return;const y=408+i*19;txt(n,70,y,{size:12,w:700,color:col,a:g,align:'left'});txt('= '+v,214,y,{size:13,w:700,color:K.white,a:g,align:'left'});});
    const tr=a*P(A.l15);
    if(tr>0)terminal(60,532,600,64,'',[{text:'$ python part-25-transformer-block.py',size:11,color:K.dim,w:500},{text:D.term[0],size:16,w:700,color:K.ok,a:P(A.l15+.4)}],{a:tr,lh:22});
  }
  a=sc('recap');if(a>0){const rows=[['attention','looks at the words before',K.x,A.rc1],['small network','thinks about what it found',K.seen,A.rc2],['shortcut +','adds onto its own input',K.ok,A.rc3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*70;if(g<=0)return;boxLabel(n,170,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',310,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,334,y,{f:'IN',size:16,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    txt('a vector is not a word yet',360,290,{size:16,w:700,color:K.white,a:a*P(t0+.2)});
    const g0=prog(T,t0+1,t0+1.5);if(g0>0)boxLabel(vec(V.x2),130,400,{a:a*g0,color:K.ok,size:16,pad:18});
    const g1=prog(T,t0+2,t0+2.5);if(g1>0){txt('\u2192',215,400,{size:24,w:700,color:K.dim,a:a*g1});
      [['cat',.55],['dog',.3],['bird',.15]].forEach(([n,p],i)=>{const y=350+i*40,gg=g1*prog(T,t0+2.2+i*.3,t0+2.7+i*.3);C.save();C.globalAlpha*=a*gg;rr(320,y-11,p*260,22,5);C.fillStyle=hexA(K.x,.7);C.fill();C.restore();txt(n,300,y,{size:14,w:700,color:K.white,a:a*gg,align:'right'});});}
    const g2=prog(T,t0+4,t0+4.5);if(g2>0)boxLabel('temperature',560,400,{a:a*g2,color:K.bad,size:14,pad:16});
    txt('part 26: next-token prediction',360,490,{size:15,w:700,color:K.need,a:a*P(t0+5)});}
};
})();
