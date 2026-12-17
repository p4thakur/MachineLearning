// Stage "perceptron": one neuron nudging its line after each mistake (ML, Line by Line part 12) + activation-function teaser.
// SPEC.sp: X [[x,y]]*6, y [+-1]*6, ev [{i,tc,tu|null,s,t,w:[..],b,mis}] (check time, update time), p2 (second pass start), term [..], scenes, at
(function(){
function chipW(label,val,x,y,c,a,w=190,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:15,w:700,color:col||K.white,align:'right'});C.restore();}
const PL={x0:80,y1:500,u:40};
const px=x=>PL.x0+PL.u*x,py=y=>PL.y1-PL.u*y,XM=7,YM=6.3;
const CL=y=>y>0?K.need:K.x;
function axes(a){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(PL.x0,py(YM));C.lineTo(PL.x0,PL.y1);C.lineTo(px(XM),PL.y1);C.stroke();C.restore();}
function dot(x,y,r,col,a,glow=10){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=glow;C.fill();C.restore();}
function ring(x,y,r,col,a){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);C.lineWidth=2.6;C.strokeStyle=col;C.stroke();C.restore();}
// line w0*x + w1*y + b = 0, clipped to the plot box; returns [[x,y],[x,y]] or null
function clip(w,b){const [a,c]=w;if(Math.abs(a)<1e-9&&Math.abs(c)<1e-9)return null;const pts=[];
  if(Math.abs(c)>1e-9){[0,XM].forEach(x=>{const y=-(a*x+b)/c;if(y>=0&&y<=YM)pts.push([x,y]);});}
  if(Math.abs(a)>1e-9){[0,YM].forEach(y=>{const x=-(c*y+b)/a;if(x>=0&&x<=XM)pts.push([x,y]);});}
  return pts.length>=2?[pts[0],pts[pts.length-1]]:null;}
STAGES.perceptron=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35),EV=D.ev;
  let a=sc('main');if(a>0){
    axes(a*prog(T,A.task,A.task+.5));
    // state of (w,b): last update before T, eased from the previous one
    let w=[0,0],b=0,wp=[0,0],bp=0,tu=-9;EV.forEach(e=>{if(e.tu!==null&&T>=e.tu){wp=w;bp=b;w=e.w;b=e.b;tu=e.tu;}});
    const f=eIO(prog(T,tu,tu+.7)),wv=[lerp(wp[0],w[0],f),lerp(wp[1],w[1],f)],bv=lerp(bp,b,f);
    const fin=T>=A.fin,okc=fin?K.ok:K.white;
    // the line + its w arrow
    const seg=clip(wv,bv),la=prog(T,A.l4,A.l4+.5);
    if(seg&&la>0){C.save();C.globalAlpha*=a*la;C.strokeStyle=okc;C.lineWidth=3.2;C.shadowColor=hexA(okc,.5);C.shadowBlur=fin?12:6;C.beginPath();C.moveTo(px(seg[0][0]),py(seg[0][1]));C.lineTo(px(seg[1][0]),py(seg[1][1]));C.stroke();C.restore();
      const mx=(seg[0][0]+seg[1][0])/2,my=(seg[0][1]+seg[1][1])/2,n=Math.hypot(wv[0],wv[1]),dx=wv[0]/n*38,dy=-wv[1]/n*38,x0=px(mx),y0=py(my);
      C.save();C.globalAlpha*=a*la;C.strokeStyle=K.seen;C.fillStyle=K.seen;C.lineWidth=2.6;C.beginPath();C.moveTo(x0,y0);C.lineTo(x0+dx,y0+dy);C.stroke();
      const an=Math.atan2(dy,dx);C.beginPath();C.moveTo(x0+dx,y0+dy);C.lineTo(x0+dx-9*Math.cos(an-.45),y0+dy-9*Math.sin(an-.45));C.lineTo(x0+dx-9*Math.cos(an+.45),y0+dy-9*Math.sin(an+.45));C.closePath();C.fill();C.restore();
      txt('w',x0+dx*1.35,y0+dy*1.35,{size:15,w:800,color:K.seen,a:a*la});}
    if(!seg&&T>=A.l4&&tu<0)txt("w = 0, b = 0: no line yet",px(4.2),py(2.2),{size:13,w:700,color:K.dim,a:a*la});
    // points
    const labT=A.lab;
    D.X.forEach(([x,y],i)=>{const pq=clamp(pop(T,A.task+.2+i*.12,.3,1.5));if(pq<=0)return;const lc=i%2?A.lab2:A.lab;
      const col=mix(K.white,CL(D.y[i]),prog(T,i%2?A.lab2:A.lab,(i%2?A.lab2:A.lab)+.5));dot(x,y,8*pq,col,a);});
    // answer tags beside the points once known
    D.X.forEach(([x,y],i)=>{const g=prog(T,i%2?A.lab2:A.lab,(i%2?A.lab2:A.lab)+.5)*(1-prog(T,A.l5,A.l5+.5));if(g>0)txt(D.y[i]>0?'+1':'-1',px(x)+15,py(y)-13,{size:13,w:700,color:CL(D.y[i]),a:a*g});});
    // the point being checked: ring (red = mistake, green = right) + score chip values
    let cur=-1;EV.forEach((e,k)=>{if(T>=e.tc)cur=k;});
    const e=cur>=0?EV[cur]:null,nextTc=cur+1<EV.length?EV[cur+1].tc:A.p2;
    if(e&&T<A.p2){const g=prog(T,e.tc,e.tc+.3),col=e.mis?K.bad:K.ok,pu=1+.12*Math.sin((T-e.tc)*9);
      ring(D.X[e.i][0],D.X[e.i][1],14*pu,col,a*g);
      // verdict chips
      const vis=a*g*(1-prog(T,A.fin-.4,A.fin));
      chipW('point',`(${D.X[e.i][0]}, ${D.X[e.i][1]})  answer ${e.t>0?'+1':'-1'}`,555,345,CL(e.t),vis,200,K.white);
      chipW('score',''+e.s,555,390,K.seen,vis*prog(T,e.ts,e.ts+.3),200,K.white);
      chipW(e.mis?'mistake':'right',e.mis?'nudge':'keep',555,435,col,vis*prog(T,e.tv,e.tv+.3),200,col);}
    // second pass: rings sweep green
    D.X.forEach(([x,y],i)=>{const t0=A.p2+i*.16,g=prog(T,t0,t0+.2)*(1-prog(T,t0+.5,t0+.8));if(g>0&&T<A.fin)ring(x,y,14,K.ok,a*g);});
    if(T>=A.p2&&T<A.fin)chipW('pass 2','no mistakes',555,435,K.ok,a*prog(T,A.p2,A.p2+.3)*(1-prog(T,A.fin-.4,A.fin)),200,K.ok);
    // w / b / mistakes chips
    const vA=a*prog(T,A.l4,A.l4+.4),fo=1-prog(T,A.fin-.2,A.fin+.3);
    const wS=`${(+w[0].toFixed(0))}, ${(+w[1].toFixed(0))}`;
    chipW('w',`(${(+wv[0].toFixed(1))}, ${(+wv[1].toFixed(1))})`,555,300,K.seen,vA*fo,200,K.white);
    chipW('b',''+(+bv.toFixed(1)),555,480,K.ok,vA*fo*prog(T,A.l4+.2,A.l4+.6),200,K.white);
    let mis=0;EV.forEach(q=>{if(q.tu!==null&&T>=q.tu)mis++;});
    chipW('mistakes',''+mis,555,525,K.bad,a*fo*prog(T,A.run,A.run+.4),200,K.white);
    // epoch tag
    if(T>=A.l5&&T<A.fin)txt(T>=A.p2?"epoch 2 / 2":"epoch 1 / 2",px(5.6),py(.5),{size:14,w:700,color:K.dim,a:a*prog(T,A.l5,A.l5+.4)});
    // final signs
    if(fin){D.X.forEach(([x,y],i)=>{const g=prog(T,A.fin+.2+i*.15,A.fin+.5+i*.15);if(g>0){ring(x,y,13,K.ok,a*g);}});}
    // terminal
    const ta=prog(T,A.fin,A.fin+.5);
    if(ta>0)terminal(60,532,600,68,'',[{text:'$ python part-12-perceptron.py',size:11,color:K.dim,w:500},{text:D.term[0],size:15,w:700,color:K.white}],{a:a*ta,lh:24});
  }
  a=sc('recap');if(a>0){const rows=[['score','x @ w + b',K.seen,A.r1],['compare','the sign with the answer',K.ok,A.r2],['nudge','w and b after a mistake',K.need,A.r3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*80;if(g<=0)return;boxLabel(n,150,y,{a:a*g,color:col,size:19,pad:26});txt('→',260,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,290,y,{f:'IN',size:19,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    txt('activation functions',360,170,{size:16,w:700,color:K.ok,a:a*prog(T,t0+.2,t0+.8)});
    const panels=[{cx:190,name:'ReLU',col:K.ok,f:x=>Math.max(0,x),u:34,t:t0+.8},{cx:530,name:'sigmoid',col:K.need,f:x=>1/(1+Math.exp(-2*x)),u:100,t:t0+1.6}];
    panels.forEach(P=>{const g=prog(T,P.t-.5,P.t),by=470,ux=34;if(g<=0)return;
      C.save();C.globalAlpha*=a*g;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(P.cx-110,by);C.lineTo(P.cx+110,by);C.moveTo(P.cx,by-175);C.lineTo(P.cx,by+60);C.stroke();
      // the straight score line (dim) and the bent curve
      C.strokeStyle=hexA(K.white,.35);C.setLineDash([5,4]);C.beginPath();C.moveTo(P.cx-3*ux,by+3*ux);C.lineTo(P.cx+3*ux,by-3*ux);C.stroke();C.setLineDash([]);
      const prg=eIO(prog(T,P.t,P.t+1.6));C.strokeStyle=P.col;C.lineWidth=3.4;C.shadowColor=hexA(P.col,.5);C.shadowBlur=10;C.beginPath();
      for(let k=0;k<=60;k++){const x=-3+6*k/60;if((k/60)>prg)break;const X_=P.cx+x*ux,Y_=by-P.f(x)*P.u*(P.name=='ReLU'?1:1.0)*(P.name=='ReLU'?ux/34:1);k?C.lineTo(X_,Y_):C.moveTo(X_,Y_);}C.stroke();C.restore();
      boxLabel(P.name,P.cx,by+88,{a:a*g,color:P.col,size:17,pad:26});});
    txt('the same score, bent',360,586,{size:15,w:700,color:K.white,a:a*prog(T,t0+3,t0+3.6)});}
};
})();
