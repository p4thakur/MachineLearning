// Stage "knn": k nearest neighbors (ML, Line by Line part 08) + k-means teaser.
// SPEC.sp: X [[x,y]]*6, y [0/1]*6, q [x,y], d [6], near [3], R (radius 2), term, km {pts, states:[{c:[[x,y]*2],a:[0/1...]}]}, scenes, at
(function(){
function chipW(label,val,x,y,c,a,w=190,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:16,w:700,color:col||K.white,align:'right'});C.restore();}
const PL={x0:80,y1:516,u:50};
const px=x=>PL.x0+PL.u*x,py=y=>PL.y1-PL.u*y;
const CL=y=>y?K.need:K.x;
function axes(a){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(PL.x0,py(6.3));C.lineTo(PL.x0,PL.y1);C.lineTo(px(7),PL.y1);C.stroke();C.restore();}
function dot(x,y,r,col,a,glow=10){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=glow;C.fill();C.restore();}
function ring(x,y,r,col,a){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);C.lineWidth=2.4;C.strokeStyle=col;C.stroke();C.restore();}
function star(x,y,r,col,a){C.save();C.globalAlpha*=a;C.translate(px(x),py(y));C.beginPath();for(let i=0;i<10;i++){const rr_=i%2?r*.45:r,an=-Math.PI/2+i*Math.PI/5;C.lineTo(Math.cos(an)*rr_,Math.sin(an)*rr_);}C.closePath();C.fillStyle=col;C.shadowColor=hexA(col,.7);C.shadowBlur=12;C.fill();C.lineWidth=2;C.strokeStyle=K.white;C.stroke();C.restore();}
STAGES.knn=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35),q=D.q;
  let a=sc('main');if(a>0){
    const hook=T<A.task;
    axes(a*prog(T,.2,.6));
    // radius of the circle (units): grows to 2 while "a circle of radius two", shrinks to 1 for k = 1
    let R=D.R*eIO(prog(T,A.circle,A.circle+1.6));const k1=T>=A.kmat;if(k1)R=lerp(D.R,D.d1,eIO(prog(T,A.kmat+.2,A.kmat+1.2)));
    const rd=R>0.02;
    if(rd){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(q[0]),py(q[1]),R*PL.u,0,7);C.fillStyle=hexA(K.ok,.10);C.fill();C.lineWidth=2.6;C.strokeStyle=K.ok;C.shadowColor=hexA(K.ok,.5);C.shadowBlur=10;C.stroke();C.restore();}
    // distance lines
    const xm=prog(T,A.xmq,A.xmq+.5),fade=1-.7*prog(T,A.l7,A.l7+.5);
    D.X.forEach(([x,y],i)=>{const g=prog(T,A.xmq+i*.12,A.xmq+i*.12+.5);if(g<=0)return;
      C.save();C.globalAlpha*=a*g*fade*(1-.5*(rd?1:0));C.setLineDash([5,4]);C.strokeStyle=hexA(K.white,.65);C.lineWidth=1.4;C.beginPath();C.moveTo(px(q[0]),py(q[1]));C.lineTo(lerp(px(q[0]),px(x),g),lerp(py(q[1]),py(y),g));C.stroke();C.setLineDash([]);C.restore();
      const la=prog(T,A.rt+i*.18,A.rt+i*.18+.4);if(la>0){const ddx=px(x)-px(q[0]),ddy=py(y)-py(q[1]),L=Math.hypot(ddx,ddy);let nx=-ddy/L,ny=ddx/L;if(ny>0){nx=-nx;ny=-ny;}const mx=px(q[0])+ddx*.55+nx*13,my=py(q[1])+ddy*.55+ny*13;const off=[0,0];txt(D.d[i].toFixed(2),mx,my,{size:13,w:700,color:K.seen,a:a*la});}});
    // points
    D.X.forEach(([x,y],i)=>{const pq=clamp(pop(T,.3+i*.1,.3,1.5));if(pq<=0)return;const known=hook||T>=A.l3;
      dot(x,y,8*pq,known?CL(D.y[i]):K.white,a);
      if(D.d[i]<=R+1e-6&&rd)ring(x,y,13,K.ok,a*prog(T,A.circle,A.circle+.5));});
    // rank labels after arg sort
    D.near.forEach((i,r)=>{const t0=A.pos+r*.45,g=prog(T,t0,t0+.3);if(g<=0||T>=A.circle)return;txt('#'+(r+1),px(D.X[i][0])+16,py(D.X[i][1])-14,{size:15,w:800,color:K.ok,a:a*g});});
    // query point: white "?" until the label is known, then yellow (yes) / blue (no when k = 1)
    const qa=hook?prog(T,.9,1.4):prog(T,A.l4-.2,A.l4+.3),yesA=prog(T,A.label,A.label+.5),noA=prog(T,A.kmat+.8,A.kmat+1.3);
    let qc=K.white;if(yesA>0)qc=mix(K.white,K.need,yesA);if(noA>0)qc=mix(K.need,K.x,noA);
    const pu=hook?1+.12*Math.sin(T*6):1;
    if(qa>0){C.save();C.globalAlpha*=a*qa;C.translate(px(q[0]),py(q[1]));C.rotate(Math.PI/4);C.fillStyle=qc;C.shadowColor=hexA(qc,.7);C.shadowBlur=14;C.fillRect(-9*pu,-9*pu,18*pu,18*pu);C.lineWidth=2;C.strokeStyle='#0b1017';C.strokeRect(-9*pu,-9*pu,18*pu,18*pu);C.restore();
      txt(yesA>0?(noA>0?'no':'yes'):'?',px(q[0])+16,py(q[1])+24,{size:yesA>0?17:18,w:800,color:qc,a:a*qa});}
    // legend
    const la=prog(T,A.task,A.task+.4)*(1-prog(T,A.l1,A.l1+.4));
    if(la>0){C.save();C.globalAlpha*=a*la;C.beginPath();C.arc(PL.x0+270,PL.y1-210,6,0,7);C.fillStyle=K.x;C.fill();C.beginPath();C.arc(PL.x0+270,PL.y1-186,6,0,7);C.fillStyle=K.need;C.fill();C.restore();
      txt('class 0 = no',PL.x0+282,PL.y1-209,{size:13,w:700,color:K.x,align:'left',a:a*la});txt('class 1 = yes',PL.x0+282,PL.y1-185,{size:13,w:700,color:K.need,align:'left',a:a*la});}
    // right column chips
    const nOf=k1&&T>=A.kmat+.6?'[2]':D.nearS,vOf=k1&&T>=A.kmat+.6?'[1 0]':D.votesS,lOf=k1&&T>=A.kmat+.6?'0':'1';
    chipW('k',k1&&T>=A.kmat+.4?'1':'3',555,300,K.seen,a*prog(T,A.l5,A.l5+.4));
    chipW('near',nOf,555,345,K.ok,a*prog(T,A.keep,A.keep+.4));
    chipW('votes',vOf,555,390,K.need,a*prog(T,A.votes,A.votes+.4));
    chipW('label',lOf+(lOf=='1'?'  yes':'  no'),555,435,lOf=='1'?K.need:K.x,a*prog(T,A.label,A.label+.4));
    // terminal
    const ta=prog(T,A.run,A.run+.5);
    if(ta>0)terminal(60,532,600,68,'',[{text:'$ python part-08-k-nearest-neighbors.py',size:11,color:K.dim,w:500},{text:D.term,size:15,w:700,color:K.white}],{a:a*ta,lh:24});
  }
  a=sc('recap');if(a>0){const rows=[['measure','distance to every point',K.seen,A.rs],['sort','find the k closest',K.ok,A.rq],['vote','count, take the biggest',K.need,A.rn]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*80;if(g<=0)return;boxLabel(n,150,y,{a:a*g,color:col,size:19,pad:26});txt('→',260,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,290,y,{f:'IN',size:19,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],km=D.km,st=km.states,n=st.length,per=1.7,T0=t0+1.2;
    axes(a*prog(T,t0+.2,t0+.6));
    const u=Math.max(0,(T-T0)/per),i=Math.min(n-1,Math.floor(u)),f=eIO(prog(u-i,.35,1)),j=Math.max(0,i-1);
    // assignment colours switch when the centers arrive; before the first move all points are grey
    km.pts.forEach(([x,y],pI)=>{const gq=clamp(pop(T,t0+.3+pI*.06,.3,1.5));if(gq<=0)return;const started=T>=T0;let col=K.dim;if(started){col=st[i].a[pI]?K.need:K.x;}dot(x,y,7*gq,col,a);});
    if(T>=t0+.9)st[0].c.forEach((c0,ci)=>{const from=st[j].c[ci],to=st[i].c[ci],cx=i==0?c0[0]:lerp(from[0],to[0],f),cy=i==0?c0[1]:lerp(from[1],to[1],f);star(cx,cy,14*clamp(pop(T,t0+.9,.35,1.6)),ci?K.need:K.x,a);});
    txt('k-means: no labels, centers jump',360,556,{size:15,w:700,color:K.ok,a:a*prog(T,T0+1,T0+2)});}
};
})();
