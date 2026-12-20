// Stage "backprop": 2-2-1 network, one example (0,1) -> target 1, forward values, blame flowing back (dy, dh, gate, ds), weight steps, recap, training teaser (ML, Line by Line part 15).
// SPEC.sp: v (all values used), t (event times), scenes, term
(function(){
const IN=[[130,345],[130,435]],HD=[[360,345],[360,435]],OU=[[590,390]],R=25;
function edge(p,q,col,a,w=1.8){if(a<=0)return;C.save();C.globalAlpha*=a;C.strokeStyle=col;C.lineWidth=w;C.beginPath();C.moveTo(p[0]+R,p[1]);C.lineTo(q[0]-R,q[1]);C.stroke();C.restore();}
function dot(x,y,r,col,a){if(a<=0)return;C.save();C.globalAlpha*=a;C.beginPath();C.arc(x,y,r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=10;C.fill();C.restore();}
function pulse(p,q,u,col,a){if(u<=0||u>=1)return;dot(lerp(p[0]+R,q[0]-R,u),lerp(p[1],q[1],u),5,col,a);}
function node(p,col,a,label,size){if(a<=0)return;C.save();C.globalAlpha*=a;C.beginPath();C.arc(p[0],p[1],R,0,7);C.fillStyle='#0b1017';C.fill();C.lineWidth=2.4;C.strokeStyle=col;C.stroke();C.restore();txt(label,p[0],p[1]+1,{size:size||19,w:700,color:K.white,a});}
function wlab(p,q,t,s,col,a){if(a<=0)return;const x=lerp(p[0]+R,q[0]-R,t),y=lerp(p[1],q[1],t),w=tw(s,13,'M',700)+14;C.save();C.globalAlpha*=a;rr(x-w/2,y-11,w,22,5);C.fillStyle='#0b1017';C.fill();C.lineWidth=1.3;C.strokeStyle=hexA(col,.8);C.stroke();C.restore();txt(s,x,y+1,{size:13,w:700,color:col,a});}
const fmt=v=>{const s=(Math.abs(v)).toString();return v<0?'\u2212'+s:s;};
// weight label that changes value at time tc
function wv(T,tc,a0,a1){return T>=tc?a1:a0;}
function drawNet(T,g,o){
  const A=o.at||{},E1=g*prog(T,A.l3??-9,(A.l3??-9)+.6),E2=g*prog(T,A.l5??-9,(A.l5??-9)+.6),X=o.x;
  IN.forEach(p=>HD.forEach(q=>edge(p,q,hexA(K.x,.55),E1)));
  HD.forEach(p=>edge(p,OU[0],hexA(K.seen,.6),E2));
  const nw=A.stepW1??1e9,nb=A.stepB1??1e9,n2=A.stepW2??1e9;
  IN.forEach((p,i)=>HD.forEach((q,j)=>{const ch=(i==1&&j==0&&T>=nw);const val=ch?0.7:1;wlab(p,q,i==j?.3:.7,fmt(val),ch?K.ok:K.x,E1*prog(T,(A.l3??-9)+.3,(A.l3??-9)+.8));}));
  HD.forEach((p,i)=>{const ch=(i==0&&T>=n2);wlab(p,OU[0],.45,fmt(i?-2:(ch?2.9:3)),ch?K.ok:K.seen,E2*prog(T,(A.l5??-9)+.3,(A.l5??-9)+.8));});
  HD.forEach((p,j)=>{const b=g*prog(T,(A.l4??-9)+j*.3,(A.l4??-9)+j*.3+.5);if(b<=0)return;const ch=(j==0&&T>=nb);boxLabel('b '+fmt(j?-1:(ch?-0.3:0)),p[0],p[1]-(j?-46:46),{a:b,color:ch?K.ok:K.need,size:13,pad:16});});
  // pulses
  (o.pulses||[]).forEach(([ta,kind])=>{const u=prog(T,ta,ta+.9);if(kind=='in')IN.forEach(p=>HD.forEach(q=>pulse(p,q,u,K.x,g)));else if(kind=='hd')HD.forEach(p=>pulse(p,OU[0],u,K.seen,g));
    else if(kind=='bk1')HD.forEach(p=>pulse(OU[0],p,u,K.bad,g));else if(kind=='bk2'){pulse(HD[0],IN[0],u,K.bad,g);pulse(HD[0],IN[1],u,K.bad,g);}});
  // nodes
  const V=o.v||{};
  IN.forEach((p,i)=>node(p,K.x,g*prog(T,A.l2??-9,(A.l2??-9)+.4),T>=(A.l2??1e9)?fmt(X[i]):'x'+(i+1)));
  HD.forEach((p,j)=>{let lab='h'+(j+1),col=K.seen;if(V.hh){lab=fmt(V.hh[j]);col=K.ok;}else if(V.s){lab=fmt(V.s[j]);col=K.need;}node(p,col,g*prog(T,A.l3??-9,(A.l3??-9)+.4),lab);});
  node(OU[0],V.y!=null?K.ok:K.seen,g*prog(T,A.l3??-9,(A.l3??-9)+.4),V.y!=null?fmt(V.y):'y');
  const lg=g*prog(T,A.l3??-9,(A.l3??-9)+.5);
  [['inputs',130],['hidden',360],['output',590]].forEach(([n,x])=>txt(n,x,503,{size:12,w:600,color:K.dim,a:lg}));
}
STAGES.backprop=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  let a=sc('main');if(a>0){
    const sh=(t)=>T>=t;
    const V={};if(sh(A.sShow))V.s=D.v.s;if(sh(A.hShow))V.hh=D.v.h;if(sh(A.yShow))V.y=D.v.y;if(sh(A.y2Show)){V.s=D.v.s2;V.hh=D.v.h2;V.y=D.v.y2;}
    drawNet(T,a,{at:A,x:D.v.x,v:V,pulses:[[A.l6,'in'],[A.l8,'hd'],[A.bk1,'bk1'],[A.bk2,'bk2'],[A.again,'in'],[A.again+.9,'hd']]});
    // task: example + target
    const pe=a*P(A.task)*(1-P(A.l3));
    if(pe>0){boxLabel('example: switches 0 and 1',360,300,{a:pe,color:K.x,size:15,pad:24});boxLabel('right answer: 1',360,350,{a:pe,color:K.ok,size:15,pad:24});
      txt('which way should every weight move?',360,420,{size:15,w:700,color:K.white,a:pe*P(A.task+4)});}
    const tg=a*P(A.l9)*1;if(tg>0)boxLabel('target 1',OU[0][0],OU[0][1]-R-24,{a:tg,color:K.ok,size:13,pad:16});
    // big weights note
    const bn=a*P(A.big)*(1-P(A.big+3));if(bn>0)boxLabel('3 is much too big',360,300,{a:bn,color:K.bad,size:14,pad:22});
    // dy
    const dy=a*P(A.dy);if(dy>0)boxLabel('d y = '+fmt(D.v.dy),OU[0][0],OU[0][1]+R+26,{a:dy,color:K.bad,size:15,pad:18});
    const bl=a*P(A.blame)*(1-P(A.blame+3.2));if(bl>0)boxLabel('blame starts here',360,300,{a:bl,color:K.bad,size:14,pad:22});
    // dh / ds boxes at hidden nodes
    HD.forEach((p,j)=>{const x=p[0]+64,yy=p[1]+(j?32:-32);
      const gate=a*P(j?A.gateF:A.gateT);
      const ds=a*P(j?A.ds1:A.ds0);
      if(sh(j?A.ds1:A.ds0)){boxLabel('d s = '+fmt(D.v.ds[j]),x,yy,{a:ds,color:K.bad,size:14,pad:16});}
      else{const dh=a*P(j?A.dh1:A.dh0);if(dh>0)boxLabel('d h = '+fmt(D.v.dh[j]),x,yy,{a:dh,color:K.bad,size:14,pad:16});}
      if(gate>0)boxLabel(j?'gate closed':'gate open',p[0]-78,p[1]+(j?-0:-0)+(j?60:-60),{a:gate,color:j?K.bad:K.ok,size:12,pad:12});});
    // step note

    const cmp=a*P(A.before);if(cmp>0)boxLabel('y: 3  \u2192  1.16',360,300,{a:cmp,color:K.ok,size:16,pad:26});
    // terminal
    const ta=a*P(A.run);
    if(ta>0)terminal(60,516,600,84,'',[{text:'$ python part-15-backpropagation.py',size:11,color:K.dim,w:500},
      {text:D.term[0],size:15,w:700,color:K.white,a:P(A.yShow)},{text:D.term[1],size:15,w:700,color:K.white,a:P(A.y2Show)}],{a:ta,lh:21});
  }
  a=sc('recap');if(a>0){const rows=[['d y = y \u2212 1','error at the output',K.bad,A.r1],['d h = d y \u00d7 W2','blame flows back',K.bad,A.r2],['\u00d7 (s > 0)','stopped at closed gates',K.need,A.r3],['W \u2212= 0.05 \u00d7 blame','a small step each',K.ok,A.r4]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=300+i*70;if(g<=0)return;boxLabel(n,200,y,{a:a*g,color:col,size:17,pad:26});txt('\u2192',372,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,400,y,{f:'IN',size:18,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    drawNet(T,a,{at:{l3:t0-9,l4:t0-9,l5:t0-9,l2:t0-9},x:[0,1],v:{},pulses:[]});
    const rows=['0 0 \u2192 0','0 1 \u2192 1','1 0 \u2192 1','1 1 \u2192 0'];const k=Math.floor(Math.max(0,T-t0-1)/1.1)%4;
    rows.forEach((r,i)=>boxLabel(r,cellX(4,i,138,12),290,{a:a*P(t0+.6+i*.3),color:i==k&&T>t0+1?K.ok:K.dim,size:15,pad:20}));
    const u=((T-t0-1)*.6)%1;if(T>t0+1){HD.forEach(p=>pulse(OU[0],p,u,K.bad,a));IN.forEach(p=>HD.forEach(q=>pulse(q,p,(u+.5)%1,K.bad,a)));}
    txt('the same step, on every row',360,574,{size:15,w:700,color:K.white,a:a*P(t0+3)});}
};
})();
