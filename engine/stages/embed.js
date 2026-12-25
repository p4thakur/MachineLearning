// Stage "embed": 4 words as points on a plane, pairs pulled together, table E + distance chips, terminal, BPE teaser (ML, Line by Line part 20).
// SPEC.sp: v {E:[31][4][2] (state after each step), names[4], pairs}, term[2], scenes, at
(function(){
const CL=[K.x,K.x,K.seen,K.seen],SIDE=[1,-1,-1,1];
const f2=v=>{const r=Math.round(v*100)/100;return (r<0?'':'\u2007')+r.toFixed(2).replace('-0.00','0.00');};
STAGES.embed=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  const CX=190,CY=385,SC=70,px=x=>CX+x*SC,py=y=>CY-y*SC;
  let a=sc('main');if(a>0){
    // training progress u: 0..1 = step one (eased), then up to 30 steps
    let u=eIO(prog(T,A.catmoves,A.fifth-.2));if(T>=A.every)u=1+29*prog(T,A.every,A.after);
    const m=Math.min(Math.floor(u),30),f=u-m,E0=V.E[m],E1=V.E[Math.min(m+1,30)];
    const pos=i=>[lerp(E0[i][0],E1[i][0],f),lerp(E0[i][1],E1[i][1],f)];
    const dist=(i,j)=>{const p=pos(i),q=pos(j);return Math.hypot(p[0]-q[0],p[1]-q[1]);};
    // ---- plane
    const pa=a*P(A.task);
    if(pa>0){C.save();C.globalAlpha*=pa;C.strokeStyle=hexA(K.white,.22);C.lineWidth=1;C.beginPath();C.moveTo(px(-1.35),CY);C.lineTo(px(1.35),CY);C.moveTo(CX,py(-1.35));C.lineTo(CX,py(1.35));C.stroke();C.restore();}
    // trails
    for(let i=0;i<4;i++){if(m<1&&f<=0)break;C.save();C.globalAlpha*=a*.5;C.strokeStyle=CL[i];C.lineWidth=1.6;C.beginPath();C.moveTo(px(V.E[0][i][0]),py(V.E[0][i][1]));
      for(let k=1;k<=m;k++)C.lineTo(px(V.E[k][i][0]),py(V.E[k][i][1]));const p=pos(i);C.lineTo(px(p[0]),py(p[1]));C.stroke();C.restore();}
    // pair links
    [[0,1,A.pairsTog],[2,3,A.kq]].forEach(([i,j,t])=>{const g=a*P(t);if(g<=0)return;const p=pos(i),q=pos(j);C.save();C.globalAlpha*=g;C.strokeStyle=hexA(K.white,.6);C.lineWidth=1.6;C.setLineDash([5,5]);
      C.beginPath();C.moveTo(px(p[0]),py(p[1]));C.lineTo(px(q[0]),py(q[1]));C.stroke();C.restore();});
    // dots
    for(let i=0;i<4;i++){const q=clamp(pop(T,A.words+.25+i*.5,.3,1.6)),p=pos(i);if(q<=0)continue;const x=px(p[0]),y=py(p[1]);
      C.save();C.globalAlpha*=a*q;C.beginPath();C.arc(x,y,9,0,7);C.fillStyle=hexA(CL[i],.9);C.shadowColor=hexA(CL[i],.7);C.shadowBlur=10;C.fill();C.restore();
      txt(V.names[i],x+SIDE[i]*14,y,{size:14,w:700,color:K.white,a:a*q,align:SIDE[i]>0?'left':'right'});}
    // step counter
    const ca=a*P(A.l6);if(ca>0)boxLabel(`step ${Math.min(30,Math.round(u))} / 30`,150,292,{a:ca,color:K.white,size:12,pad:16});
    // ---- table E
    const ta=a*P(A.l2);
    if(ta>0){txt('E',360,292,{size:15,w:700,color:K.dim,a:ta,align:'left'});txt('one row per word',405,292,{size:12,w:500,color:K.dim,a:ta,align:'left'});
      for(let i=0;i<4;i++){const g=P(A.rows[i]);if(g<=0)continue;const p=pos(i),y=322+i*28;
        txt(V.names[i],360,y,{size:15,w:700,color:CL[i],a:ta*g,align:'left'});txt(`[${f2(p[0])} ${f2(p[1])}]`,440,y,{size:15,w:600,color:K.white,a:ta*g,align:'left'});}}
    // ---- distances
    const da=a*P(A.l5);
    if(da>0){boxLabel(`cat-dog ${dist(0,1).toFixed(2)}`,440,444,{a:da,color:K.x,size:13,pad:18});boxLabel(`cat-king ${dist(0,2).toFixed(2)}`,590,444,{a:da,color:K.need,size:13,pad:18});}
    // ---- explanation chip
    const ch=[[A.task,A.words,'points that mean nothing yet',K.white],[A.pull,A.l1,'can the pairs pull the points into place?',K.white],
      [A.gap,A.catmoves,'diff = cat - dog = (1, -1)',K.need],[A.catmoves,A.dogmoves,'cat: (1, 0) -> (0.9, 0.1)',K.x],[A.dogmoves,A.fifth,'dog: (0, 1) -> (0.1, 0.9)',K.x],
      [A.fifth,A.every,'gap 1.41 -> 1.13: a fifth closer',K.ok],[A.every,A.after,'each step shrinks the gap by a fifth',K.ok],
      [A.after,A.printout,'cat, dog at (0.5, 0.5)  king, queen at (-0.5, -0.5)',K.ok]];
    ch.forEach(([t0,t1,s,c])=>{const w=prog(T,t0,t0+.3)*(1-prog(T,t1-.3,t1));if(w>0)boxLabel(s,360,476,{a:a*w,color:c,size:13,pad:20});});
    // ---- terminal
    const tr=a*P(A.d1);
    if(tr>0)terminal(60,497,600,104,'',[{text:'$ python part-20-embeddings.py',size:11,color:K.dim,w:500},
      {text:D.term[0],size:16,w:700,color:K.x,a:P(A.d1)},{text:D.term[1],size:16,w:700,color:K.ok,a:P(A.printout)}],{a:tr,lh:24});
  }
  a=sc('recap');if(a>0){const rows=[['embedding','one vector per word',K.x,A.r1],['training','pulls partners closer',K.ok,A.r2]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=340+i*84;if(g<=0)return;boxLabel(n,170,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',300,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,324,y,{f:'IN',size:17,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    const ST=[['l','o','w','_','l','o','w','e','r'],['lo','w','_','lo','w','e','r'],['low','_','low','e','r']];
    txt('text \u2192 tokens',360,285,{size:18,w:700,color:K.white,a:a*P(t0+.2)});
    const k=T<t0+2.6?0:T<t0+4.4?1:2,fade=k==0?1:prog(T,k==1?t0+2.6:t0+4.4,(k==1?t0+2.6:t0+4.4)+.35);
    const row=ST[k],ws=row.map(s=>Math.max(38,s.length*14+22)),tot=ws.reduce((x,y)=>x+y,0)+(row.length-1)*6;let x=360-tot/2;
    row.forEach((s,i)=>{const col=s.length>1?K.ok:K.x;boxLabel(s,x+ws[i]/2,400,{a:a*P(t0+.5)*(s.length>1?fade:1),color:col,size:17,pad:ws[i]-s.length*10});x+=ws[i]+6;});
    txt(k==0?'letters':k==1?'merge the common pair':'merge again',360,470,{size:16,w:700,color:K.need,a:a*P(t0+1)});}
};
})();
