// Stage "activation": ReLU + sigmoid bending six scores, flat vs bent stacks (ML, Line by Line part 13) + forward-pass teaser.
// SPEC.sp: z [6], zt [6 chip times], ev [{ts,tr,tg,z,r,g}], fl [6 times], bt [6 times], flat [6], bent [6], term [3 lines], scenes, at
(function(){
const by=395,ZC=z=>z>0?K.need:K.x;
function dot(x,y,r,col,a,glow=8){if(a<=0)return;C.save();C.globalAlpha*=a;C.beginPath();C.arc(x,y,r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=glow;C.fill();C.restore();}
function axes(cx,a,xl,xr,yt,yb){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(cx+xl,by);C.lineTo(cx+xr,by);C.moveTo(cx,by-yt);C.lineTo(cx,by+yb);C.stroke();C.restore();}
function curve(cx,f,ux,uy,col,a,p,zl=-5,zr=5){if(a<=0||p<=0)return;C.save();C.globalAlpha*=a;C.strokeStyle=col;C.lineWidth=3.4;C.shadowColor=hexA(col,.5);C.shadowBlur=10;C.beginPath();
  for(let k=0;k<=80;k++){if(k/80>p)break;const z=zl+(zr-zl)*k/80;const X=cx+z*ux,Y=by-f(z)*uy;k?C.lineTo(X,Y):C.moveTo(X,Y);}C.stroke();C.restore();}
function dashed(cx,f,ux,uy,col,a,zl,zr){if(a<=0)return;C.save();C.globalAlpha*=a;C.strokeStyle=hexA(col,.55);C.lineWidth=2;C.setLineDash([6,5]);C.beginPath();
  for(let k=0;k<=60;k++){const z=zl+(zr-zl)*k/60;const X=cx+z*ux,Y=by-f(z)*uy;k?C.lineTo(X,Y):C.moveTo(X,Y);}C.stroke();C.restore();}
const relu=z=>Math.max(0,z),sig=z=>1/(1+Math.exp(-z));
STAGES.activation=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35),EV=D.ev;
  let a=sc('main');if(a>0){
    // ---- phase 1: the six scores + "straight + straight = straight"
    const p1=a*(1-prog(T,A.l3-.4,A.l3));
    if(p1>0){D.z.forEach((v,i)=>{const q=clamp(pop(T,D.zt[i],.3,1.6));if(q<=0)return;const x=cellX(6,i,86,8),y=335;C.save();C.globalAlpha*=p1;C.translate(x,y);C.scale(q,q);
        rr(-43,-28,86,56,10);C.fillStyle=hexA(ZC(v),.12);C.fill();C.lineWidth=1.8;C.strokeStyle=hexA(ZC(v),.85);C.stroke();C.restore();
        txt(''+v,x,y+1,{size:26,w:700,color:ZC(v),a:p1*clamp(q)});});
      txt('six scores from part 12',360,392,{size:14,w:600,color:K.dim,a:p1*prog(T,A.sc,A.sc+.5)});
      const g=p1*prog(T,A.stack,A.stack+.5);if(g>0){const seg=(x,y,dx,dy,col)=>{C.save();C.globalAlpha*=g;C.strokeStyle=col;C.lineWidth=4;C.lineCap='round';C.beginPath();C.moveTo(x-dx,y+dy);C.lineTo(x+dx,y-dy);C.stroke();C.restore();};
        seg(150,490,24,12,K.x);txt('+',215,490,{size:28,w:700,color:K.white,a:g});seg(280,490,24,24,K.seen);txt('=',345,490,{size:28,w:700,color:K.white,a:g});seg(410,490,24,34,K.ok);
        txt('still one straight line',540,490,{size:15,w:700,color:K.white,a:g*prog(T,A.bend-.3,A.bend+.3)});}}
    // ---- phase 2: ReLU and sigmoid panels
    const pa=a*prog(T,A.l3-.2,A.l3+.4)*(1-prog(T,A.st-.5,A.st));
    if(pa>0){const ux=24,P=[{cx:190,name:'ReLU',col:K.ok,f:relu,uy:20,t0:A.l3,key:'tr',lab:z=>`relu(${z}) = ${relu(z)}`},
                              {cx:530,name:'sigmoid',col:K.need,f:sig,uy:100,t0:A.l5,key:'tg',lab:z=>`sigmoid(${z}) = ${sig(z).toFixed(2)}`}];
      P.forEach(Q=>{axes(Q.cx,pa,-125,128,Q.name=='ReLU'?110:105,10);
        if(Q.name=='sigmoid'){C.save();C.globalAlpha*=pa*.5;C.strokeStyle=hexA(K.white,.35);C.setLineDash([4,4]);C.lineWidth=1;C.beginPath();C.moveTo(Q.cx-125,by-100);C.lineTo(Q.cx+125,by-100);C.stroke();C.restore();txt('1',Q.cx-136,by-100,{size:12,color:K.dim,a:pa});}
        // the straight score line (dim)
        C.save();C.globalAlpha*=pa*prog(T,Q.t0,Q.t0+.5);C.strokeStyle=hexA(K.white,.3);C.setLineDash([5,4]);C.lineWidth=1.5;C.beginPath();C.moveTo(Q.cx-3*ux,by+3*(Q.name=='ReLU'?Q.uy:34));C.lineTo(Q.cx+3*ux,by-3*(Q.name=='ReLU'?Q.uy:34));C.stroke();C.restore();
        curve(Q.cx,Q.f,ux,Q.uy,Q.col,pa,eIO(prog(T,Q.t0+.2,Q.t0+1.8)));
        D.z.forEach((v,i)=>{const e=EV[i],lift=eOut(prog(T,e[Q.key],e[Q.key]+.5)),x=Q.cx+v*ux,yv=by-Q.f(v)*Q.uy*lift;
          const g=pa*prog(T,A.l2+.3+i*.1,A.l2+.7+i*.1);
          if(lift>0){C.save();C.globalAlpha*=pa*.5;C.strokeStyle=hexA(ZC(v),.8);C.setLineDash([3,3]);C.beginPath();C.moveTo(x,by);C.lineTo(x,yv);C.stroke();C.restore();}
          dot(x,yv,6.5,ZC(v),g);});
        // current score chip
        let cur=-1;EV.forEach((e,i)=>{if(T>=e[Q.key]-.05)cur=i;});
        if(cur>=0){const e=EV[cur],g=pa*prog(T,e[Q.key],e[Q.key]+.25);boxLabel(Q.lab(e.z),Q.cx,452,{a:g,color:Q.col,size:14,pad:22});
          const x=Q.cx+e.z*ux,y=by-Q.f(e.z)*Q.uy;C.save();C.globalAlpha*=g;C.beginPath();C.arc(x,y,12,0,7);C.lineWidth=2.4;C.strokeStyle=Q.col;C.stroke();C.restore();}
        boxLabel(Q.name,Q.cx,490,{a:pa*prog(T,Q.t0,Q.t0+.4),color:Q.col,size:17,pad:26});});}
    // ---- phase 3: flat vs bent
    const pb=a*prog(T,A.st-.2,A.st+.4);
    if(pb>0){const ux=22,uy=4,Q=[{cx:190,name:'flat = 3 * (2 * z)',col:K.seen,f:z=>6*z,vals:D.flat,tt:D.fl},{cx:530,name:'bent = 3 * relu(2 * z)',col:K.ok,f:z=>6*Math.max(0,z),vals:D.bent,tt:D.bt}];
      Q.forEach(P=>{axes(P.cx,pb,-90,130,135,85);
        dashed(P.cx,P.f,ux,uy,P.col,pb*prog(T,P.tt[0],P.tt[0]+.6),-3,5);
        D.z.forEach((v,i)=>{const q=clamp(pop(T,P.tt[i],.3,1.6));if(q<=0)return;const x=P.cx+v*ux,y=by-P.vals[i]*uy;dot(x,y,6.5*q,ZC(v),pb);
          txt(''+P.vals[i],x+(v>0?-4:4),y+(P.vals[i]>=0?-14:14),{size:11,w:700,color:K.white,a:pb*clamp(q),align:v>0?'right':'left'});});
        boxLabel(P.name,P.cx,490,{a:pb,color:P.col,size:14,pad:22});});
    }
    // terminal
    const ta=a*prog(T,A.run,A.run+.5);
    if(ta>0)terminal(60,516,600,84,'',[{text:'$ python part-13-activation-functions.py',size:11,color:K.dim,w:500},
      {text:D.term[0],size:15,w:700,color:K.white,a:prog(T,A.st-.1,A.st+.3)},{text:D.term[1],size:15,w:700,color:K.white,a:prog(T,A.every,A.every+.3)}],{a:ta,lh:21});
  }
  a=sc('recap');if(a>0){const rows=[['ReLU','cuts the negatives',K.ok,A.r1],['sigmoid','squeezes into 0 to 1',K.need,A.r2],['either','puts a bend in the score',K.seen,A.r3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*80;if(g<=0)return;boxLabel(n,150,y,{a:a*g,color:col,size:19,pad:26});txt('→',250,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,280,y,{f:'IN',size:19,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    const In=[[150,350],[150,470]],Hd=[[360,320],[360,400],[360,480]],Ou=[[570,400]];
    const edges=[];In.forEach(p=>Hd.forEach(q=>edges.push([p,q])));Hd.forEach(p=>Ou.forEach(q=>edges.push([p,q])));
    const ge=a*prog(T,t0+.3,t0+1.2);
    edges.forEach(([p,q])=>{C.save();C.globalAlpha*=ge;C.strokeStyle=hexA(K.white,.28);C.lineWidth=1.5;C.beginPath();C.moveTo(p[0],p[1]);C.lineTo(q[0],q[1]);C.stroke();C.restore();});
    edges.forEach(([p,q],i)=>{const u=((T-t0-1.4)*.55+i*.13)%1;if(T>t0+1.4){const x=lerp(p[0],q[0],u),y=lerp(p[1],q[1],u);dot(x,y,4.5,i<6?K.x:K.need,ge);}});
    [In,Hd,Ou].forEach((L,li)=>L.forEach(([x,y])=>{const c=li==0?K.x:li==1?K.seen:K.ok;C.save();C.globalAlpha*=ge;C.beginPath();C.arc(x,y,19,0,7);C.fillStyle='#0b1017';C.fill();C.lineWidth=2.4;C.strokeStyle=c;C.stroke();C.restore();}));
    txt('forward pass',360,292,{size:18,w:700,color:K.ok,a:a*prog(T,t0+.2,t0+.8)});
    txt('inputs',150,520,{size:13,w:600,color:K.dim,a:ge});txt('hidden',360,520,{size:13,w:600,color:K.dim,a:ge});txt('output',570,520,{size:13,w:600,color:K.dim,a:ge});
    txt('a tiny network solves XOR',360,574,{size:15,w:700,color:K.white,a:a*prog(T,t0+3,t0+3.6)});}
};
})();
