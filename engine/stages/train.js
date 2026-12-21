// Stage "train": XOR training. Row chips (want vs y), 2-2-1 net with weights, first-step tables (d y, gates, d s), weight step, loss curve over 100 steps, recap, softmax teaser (ML, Line by Line part 16).
// SPEC.sp: v {y0,dy,loss0,gates,ds,W1n,b1n,W2n,loss1}, tr {loss[0..100], y[0..100][4]}, seg [[t,step],...] (step vs time), term, scenes, at
(function(){
const IN=[[130,360],[130,440]],HD=[[360,360],[360,440]],OU=[[590,400]],R=23;
function edge(p,q,col,a,w=1.8){if(a<=0)return;C.save();C.globalAlpha*=a;C.strokeStyle=col;C.lineWidth=w;C.beginPath();C.moveTo(p[0]+R,p[1]);C.lineTo(q[0]-R,q[1]);C.stroke();C.restore();}
function node(p,col,a,label,size){if(a<=0)return;C.save();C.globalAlpha*=a;C.beginPath();C.arc(p[0],p[1],R,0,7);C.fillStyle='#0b1017';C.fill();C.lineWidth=2.4;C.strokeStyle=col;C.stroke();C.restore();txt(label,p[0],p[1]+1,{size:size||17,w:700,color:K.white,a});}
function wlab(p,q,t,s,col,a){if(a<=0)return;const x=lerp(p[0]+R,q[0]-R,t),y=lerp(p[1],q[1],t),w=tw(s,12,'M',700)+12;C.save();C.globalAlpha*=a;rr(x-w/2,y-10,w,20,5);C.fillStyle='#0b1017';C.fill();C.lineWidth=1.3;C.strokeStyle=hexA(col,.8);C.stroke();C.restore();txt(s,x,y+1,{size:12,w:700,color:col,a});}
const fmt=v=>{const r=Math.round(v*100)/100,s=Math.abs(r).toString();return r<0?'\u2212'+s:s;};
const ROWS=[[0,0],[0,1],[1,0],[1,1]],TG=[0,1,1,0];
function stepAt(D,T){let s=0;const g=D.seg;for(let i=0;i<g.length;i++){if(T<g[i][0])break;if(i+1<g.length)s=lerp(g[i][1],g[i+1][1],eIO(prog(T,g[i][0],g[i+1][0])));else s=g[i][1];}return s;}
function interp(arr,s){s=clamp(s,0,arr.length-1);const i=Math.floor(s),j=Math.min(i+1,arr.length-1),f=s-i;return Array.isArray(arr[i])?arr[i].map((v,k)=>lerp(v,arr[j][k],f)):lerp(arr[i],arr[j],f);}
function netDraw(T,g,o){const A=o.at,E1=g*prog(T,A.l4,A.l4+.6),E2=g*prog(T,A.l6,A.l6+.6);
  IN.forEach(p=>HD.forEach(q=>edge(p,q,hexA(K.x,.55),E1)));HD.forEach(p=>edge(p,OU[0],hexA(K.seen,.6),E2));
  const W1=o.W1,W2=o.W2,B1=o.b1,ch=o.changed;
  IN.forEach((p,i)=>HD.forEach((q,j)=>wlab(p,q,i==j?.3:.7,fmt(W1[i][j]),ch?K.ok:K.x,E1*prog(T,A.l4+.3,A.l4+.8))));
  HD.forEach((p,j)=>wlab(p,OU[0],.45,fmt(W2[j]),ch?K.ok:K.seen,E2*prog(T,A.l6+.3,A.l6+.8)));
  HD.forEach((p,j)=>{const b=g*prog(T,A.l5+j*.3,A.l5+j*.3+.5);if(b<=0)return;boxLabel('b '+fmt(B1[j]),p[0],p[1]+(j?47:-47),{a:b,color:ch?K.ok:K.need,size:12,pad:14});});
  IN.forEach((p,i)=>node(p,K.x,g*prog(T,A.l2,A.l2+.4),'x'+(i+1)));
  HD.forEach(p=>node(p,K.seen,E1,'h'));node(OU[0],K.ok,E2,'y');
  const lg=g*prog(T,A.l4,A.l4+.5);[['inputs',130],['hidden',360],['output',590]].forEach(([n,x])=>txt(n,x,510,{size:12,w:600,color:K.dim,a:lg}));}
STAGES.train=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  let a=sc('main');if(a>0){
    const step=stepAt(D,T);
    const running=T>=A.letrun;
    // ---- row chips: input -> y (want t)
    const chipsA=a*P(A.task+1.5);
    if(chipsA>0){ROWS.forEach((r,i)=>{let yv=null;
        if(T>=A.yShow[i])yv=V.y0[i];
        if(T>=A.afterStep)yv=V.y1[i];
        if(running)yv=interp(D.tr.y,step)[i];
        const err=yv==null?0:Math.abs(yv-TG[i]),col=yv==null?K.dim:(err<.2?K.ok:K.bad);
        const lab=yv==null?`${r[0]} ${r[1]} \u2192 ?`:`${r[0]} ${r[1]} \u2192 ${(Math.round(yv*100)/100).toFixed(2).replace(/^-0\.00$/,'0.00')}`;
        boxLabel(lab,cellX(4,i,138,12),282,{a:chipsA*clamp(pop(T,A.task+1.5+i*.25,.3,1.5)),color:col,size:14,pad:16});
        txt('want '+TG[i],cellX(4,i,138,12),306,{size:12,w:600,color:K.dim,a:chipsA*P(A.l3)});});}
    // ---- the network (hidden while the gate table and the loss curve are shown)
    const showNet=1-P(A.gates-.4)*(1-P(A.addup-.2))-P(A.letrun-.4);
    const afterStep=T>=A.w1b;
    const na=a*clamp(showNet)*P(A.l4-.3);
    if(na>0){netDraw(T,na,{at:A,W1:afterStep?V.W1n:[[1,1],[1,1]],b1:afterStep?V.b1n:[0,-1],W2:afterStep?V.W2n:[3,-2],changed:afterStep});
      const k=na*P(A.same);if(k>0&&!afterStep)boxLabel('same start as part 15',360,325,{a:k*(1-P(A.l7)),color:K.dim,size:12,pad:16});}
    // loop badge (line 7)
    const lp=a*P(A.l7);if(lp>0)boxLabel('for _ in range(100):  repeat 100 times',360,548,{a:lp*(1-P(A.l8)),color:K.need,size:14,pad:22});
    // errors + loss
    const dyA=a*P(A.dyIs);if(dyA>0&&!running&&T<A.gates)boxLabel('d y = '+V.dy.join(', ')+'     loss = '+V.loss0,360,548,{a:dyA*(1-P(A.gates-.3)),color:K.bad,size:14,pad:24});
    // ---- gate table
    const gA=a*P(A.gates-.3)*(1-P(A.addup-.1));
    if(gA>0){const x0=[130,250,370,490,610],hy=335;
      ['row','gate 1','gate 2','d s 1','d s 2'].forEach((h,i)=>txt(h,x0[i],hy,{size:13,w:700,color:K.dim,a:gA}));
      ROWS.forEach((r,i)=>{const y=372+i*34,tt=[A.row1,A.rows23,A.rows23,A.row4][i];const q=P(tt-.1);
        txt(`${r[0]} ${r[1]}`,x0[0],y,{size:17,w:700,color:K.white,a:gA*q});
        [0,1].forEach(j=>{const open=V.gates[i][j];const bx=x0[1+j];if(q<=0)return;C.save();C.globalAlpha*=gA*q;rr(bx-38,y-13,76,26,6);C.fillStyle=hexA(open?K.ok:K.bad,.12);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(open?K.ok:K.bad,.85);C.stroke();C.restore();txt(open?'open':'closed',bx,y+1,{size:13,w:700,color:open?K.ok:K.bad,a:gA*q});
          txt(fmt(V.ds[i][j]),x0[3+j],y+1,{size:17,w:700,color:V.ds[i][j]==0?K.dim:K.bad,a:gA*P(A.dsIs+.4+j*.0)*q});});});}
    // ---- step note
    const sn=a*P(A.addup)*(1-P(A.letrun-.3));if(sn>0&&!running){boxLabel('add up the blame, take a small step',360,548,{a:sn*(1-P(A.lossfalls-.2)),color:K.ok,size:14,pad:22});}
    const l1=a*P(A.lossfalls)*(1-P(A.letrun-.3));if(l1>0)boxLabel('loss: 6 \u2192 0.94 in one step',360,548,{a:l1,color:K.ok,size:15,pad:26});
    // ---- loss curve
    const cA=a*P(A.letrun);
    if(cA>0){const X0=110,X1=650,Y0=360,Y1=468,px=s=>lerp(X0,X1,s/100),py=l=>lerp(Y1,Y0,Math.min(l,6)/6);
      C.save();C.globalAlpha*=cA;C.strokeStyle=hexA(K.white,.7);C.lineWidth=1.4;C.beginPath();C.moveTo(X0,Y0-6);C.lineTo(X0,Y1);C.lineTo(X1+6,Y1);C.stroke();
      [0,2,4,6].forEach(v=>txt(String(v),X0-14,py(v),{size:11,color:K.dim}));[0,25,50,75,100].forEach(s=>txt(String(s),px(s),Y1+14,{size:11,color:K.dim}));
      txt('step',X1-10,Y1+28,{size:11,color:K.dim});txt('loss',X0+8,Y0-14,{size:12,w:700,color:K.bad,align:'left'});
      C.beginPath();const n=Math.floor(step);for(let i=0;i<=n;i++){const x=px(i),y=py(D.tr.loss[i]);i?C.lineTo(x,y):C.moveTo(x,y);}
      if(step>n&&n<100){C.lineTo(px(step),py(interp(D.tr.loss,step)));}
      C.strokeStyle=K.bad;C.lineWidth=3;C.shadowColor=hexA(K.bad,.5);C.shadowBlur=8;C.stroke();C.shadowBlur=0;
      const L=interp(D.tr.loss,step);C.beginPath();C.arc(px(step),py(L),6,0,7);C.fillStyle=K.bad;C.fill();C.restore();
      boxLabel(`step ${Math.round(step)} / 100`,250,332,{a:cA,color:K.white,size:14,pad:20});
      boxLabel('loss '+(L<.001?'0.000':L<.1?L.toFixed(3):L.toFixed(2)),470,332,{a:cA,color:K.bad,size:14,pad:20});}
    // ---- terminal
    const ta=a*P(A.letrun);
    if(ta>0)terminal(60,516,600,84,'',[{text:'$ python part-16-training-xor.py',size:11,color:K.dim,w:500},
      {text:D.term[0],size:16,w:700,color:K.white,a:P(A.finalShow)}],{a:ta,lh:24});
  }
  a=sc('recap');if(a>0){const rows=[['forward pass','y for all four rows',K.x,A.r1],['d y = y \u2212 t','the error',K.bad,A.r2],['d s, gates','the blame',K.need,A.r3],['W \u2212= 0.02 \u00d7 \u2026','a small step',K.ok,A.r4],['\u00d7 100','the loop',K.seen,A.r5]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=292+i*60;if(g<=0)return;boxLabel(n,200,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',372,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,400,y,{f:'IN',size:18,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],sco=[2,1,.1],pr=[.659,.242,.099],names=['cat','dog','bird'],cols=[K.x,K.need,K.seen];
    txt('scores',200,288,{size:15,w:700,color:K.dim,a:a*P(t0+.4)});txt('probabilities',520,288,{size:15,w:700,color:K.dim,a:a*P(t0+2.4)});
    sco.forEach((v,i)=>{const y=330+i*66,q=prog(T,t0+.6+i*.3,t0+1.2+i*.3),q2=prog(T,t0+2.6+i*.3,t0+3.4+i*.3);
      txt(names[i],60,y,{size:15,w:700,color:cols[i],a:a*q,align:'left'});
      C.save();C.globalAlpha*=a*q;rr(120,y-13,v/2*120*q,26,6);C.fillStyle=hexA(cols[i],.8);C.fill();C.restore();txt(String(v),130+v/2*120,y,{size:13,w:700,color:K.white,a:a*q,align:'left'});
      txt('\u2192',372,y,{size:22,w:700,color:K.dim,a:a*q2});
      C.save();C.globalAlpha*=a*q2;rr(420,y-13,pr[i]*220*q2,26,6);C.fillStyle=hexA(cols[i],.8);C.fill();C.restore();txt(pr[i].toFixed(2).slice(1),430+pr[i]*220,y,{size:13,w:700,color:K.white,a:a*q2,align:'left'});});
    txt('softmax: scores become probabilities',360,556,{size:16,w:700,color:K.white,a:a*P(t0+4)});}
};
})();
