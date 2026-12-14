// Stage "kmeans": k-means clustering (ML, Line by Line part 09) + decision-tree teaser.
// SPEC.sp: X [[x,y]]*8, a1, a2 (assignments after step 1 / 2), c0 (start centers), c1, c2 (centers after step 1 / 2),
//          d0 [2] distances of point 0, term [3 lines], scenes, at
(function(){
function chipW(label,val,x,y,c,a,w=210,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:15,w:700,color:col||K.white,align:'right'});C.restore();}
const PL={x0:70,y1:495,u:44};
const px=x=>PL.x0+PL.u*x,py=y=>PL.y1-PL.u*y;
function axes(a){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(PL.x0,py(6));C.lineTo(PL.x0,PL.y1);C.lineTo(px(7),PL.y1);C.stroke();C.restore();}
function dot(x,y,r,col,a,glow=10){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=glow;C.fill();C.restore();}
function star(x,y,r,col,a){C.save();C.globalAlpha*=a;C.translate(px(x),py(y));C.beginPath();for(let i=0;i<10;i++){const rr_=i%2?r*.45:r,an=-Math.PI/2+i*Math.PI/5;C.lineTo(Math.cos(an)*rr_,Math.sin(an)*rr_);}C.closePath();C.fillStyle=col;C.shadowColor=hexA(col,.7);C.shadowBlur=12;C.fill();C.lineWidth=2;C.strokeStyle=K.white;C.stroke();C.restore();}
const CC=[K.x,K.need];
const bump=(T,a,b,f=.4)=>prog(T,a,a+f)*(1-prog(T,b,b+f));
STAGES.kmeans=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35);
  let a=sc('main');if(a>0){
    const hook=T<A.task;
    axes(a*prog(T,.2,.6));
    // center positions: start -> step 1 (line nine) -> back to start (replay) -> step 1 -> step 2
    const K1=[A.l9+.3,A.both],K2=A.s2c;
    const cpos=ci=>{const g=(arr)=>arr[ci];
      const kx=[{t:0,v:D.c0[ci][0]},{t:K1[0],v:D.c1[ci][0],g:1.1},{t:A.run,v:D.c0[ci][0],g:.9},{t:K1[1],v:D.c1[ci][0],g:1.2},{t:K2,v:D.c2[ci][0],g:1.2}];
      const ky=[{t:0,v:D.c0[ci][1]},{t:K1[0],v:D.c1[ci][1],g:1.1},{t:A.run,v:D.c0[ci][1],g:.9},{t:K1[1],v:D.c1[ci][1],g:1.2},{t:K2,v:D.c2[ci][1],g:1.2}];
      return [kv(kx,T),kv(ky,T)];};
    const cp=[cpos(0),cpos(1)];
    // assignments over time (null = unlabelled grey/white)
    const seq=[{t:0,a:D.a2},{t:A.task,a:null},{t:A.l8+.4,a:D.a1},{t:A.run,a:null},{t:A.asg+.3,a:D.a1},{t:A.s2+.3,a:D.a2}];
    let k=0;seq.forEach((s,i)=>{if(T>=s.t)k=i;});const cur=seq[k],prv=seq[Math.max(0,k-1)],sw=k==0?1:eOut(prog(T,cur.t,cur.t+.5));
    const base=T>=A.l2?K.white:K.dim;
    const colOf=(s,i)=>s.a?CC[s.a[i]]:base;
    // current assignment (for link lines)
    const asgNow=cur.a||prv.a;
    // lines from every point to both centers (line six/seven)
    const allA=bump(T,A.l6,A.l8+.4,.5);
    D.X.forEach(([x,y],i)=>{
      if(allA>0)cp.forEach((c,ci)=>{C.save();C.globalAlpha*=a*allA*.55;C.setLineDash([5,4]);C.strokeStyle=hexA(CC[ci],.8);C.lineWidth=1.2;C.beginPath();C.moveTo(px(x),py(y));C.lineTo(px(c[0]),py(c[1]));C.stroke();C.setLineDash([]);C.restore();});
      // link to assigned center in the windows where the pick is shown
      const lk=Math.max(bump(T,A.l8+.4,A.l9+.3,.4),bump(T,A.asg+.3,A.c0,.4),bump(T,A.s2+.3,A.s2c,.4));
      if(lk>0&&asgNow){const c=cp[asgNow[i]];C.save();C.globalAlpha*=a*lk*.8;C.strokeStyle=CC[asgNow[i]];C.lineWidth=1.8;C.beginPath();C.moveTo(px(x),py(y));C.lineTo(px(c[0]),py(c[1]));C.stroke();C.restore();}});
    // point 0 distances during "the first point"
    const fp=bump(T,A.first,A.asg,.4);
    if(fp>0){const [x,y]=D.X[0];cp.forEach((c,ci)=>{C.save();C.globalAlpha*=a*fp;C.setLineDash([5,4]);C.strokeStyle=CC[ci];C.lineWidth=2.2;C.beginPath();C.moveTo(px(x),py(y));C.lineTo(px(c[0]),py(c[1]));C.stroke();C.setLineDash([]);C.restore();
      const mx=lerp(px(x),px(c[0]),.5)+(ci?16:-16),my=lerp(py(y),py(c[1]),.5);txt(D.d0[ci].toFixed(2),mx,my,{size:15,w:800,color:CC[ci],a:a*fp*prog(T,A.first+.5+ci*.9,A.first+.9+ci*.9)});});}
    // points
    D.X.forEach(([x,y],i)=>{const pq=clamp(pop(T,.3+i*.08,.3,1.5));if(pq<=0)return;
      const col=cur.a||prv.a?mix(colOf(prv,i),colOf(cur,i),sw):base;
      dot(x,y,7.5*pq*(fp>0&&i==0?1+.3*fp:1),k==0?colOf(cur,i):col,a);});
    // centers
    const ca=prog(T,A.l4,A.l4+.4);
    if(ca>0)cp.forEach((c,ci)=>star(c[0],c[1],15*clamp(pop(T,A.l4,.35,1.6)),CC[ci],a));
    // legend
    const lg=prog(T,A.task,A.task+.4)*(1-prog(T,A.l1,A.l1+.4));
    if(lg>0)txt('no labels: all points look alike',PL.x0+200,py(.5)-18,{size:13,w:700,color:K.white,a:a*lg});
    // chips
    const step=T<A.first?0:T<A.s2?1:T<A.s34?2:T<A.s34+1.6?3:4;
    chipW('k','2',555,285,K.seen,a*prog(T,A.l3,A.l3+.4));
    chipW('step',step+' / 4',555,323,K.ok,a*prog(T,A.l5,A.l5+.4));
    chipW('d','8 x 2 table',555,361,K.x,a*prog(T,A.l7,A.l7+.4));
    const aS=T>=A.s2+.3?D.a2:D.a1;
    chipW('a',aS.join(' '),555,399,K.need,a*prog(T,A.l8,A.l8+.4));
    const cs=T>=K2?D.c2:T>=A.both?D.c1:null,cf=(c)=>c.map(v=>+v.toFixed(2).replace(/0+$/,'')).join(', ');
    const f2=v=>Math.abs(v-4.625)<1e-6?'4.62':(Math.round(v*100)/100).toString();
    chipW('c0',cs?'('+f2(cs[0][0])+', '+f2(cs[0][1])+')':'(0.8, 4.6)',555,437,K.x,a*prog(T,A.l4,A.l4+.4));
    chipW('c1',cs?'('+f2(cs[1][0])+', '+f2(cs[1][1])+')':'(5.2, 0.8)',555,475,K.need,a*prog(T,A.l4,A.l4+.4));
    // terminal
    const ta=prog(T,A.fin,A.fin+.5);
    if(ta>0)terminal(60,516,600,84,'',[{text:'$ python part-09-k-means.py',size:11,color:K.dim,w:500},{text:D.term[0],size:15,w:700,color:K.white},{text:D.term[1],size:15,w:700,color:K.white}],{a:a*ta,lh:22});
  }
  a=sc('recap');if(a>0){const rows=[['measure','distance to every center',K.seen,A.rs],['arg min','closest center per point',K.ok,A.rq],['mean','move centers, repeat',K.need,A.rn]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*80;if(g<=0)return;boxLabel(n,150,y,{a:a*g,color:col,size:19,pad:26});txt('→',260,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,290,y,{f:'IN',size:19,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],T0=t0+1.4,P=D.tree.pts,cut=D.tree.cut;
    axes(a*prog(T,t0+.2,t0+.6));
    const sweep=eIO(prog(T,T0,T0+1.6));
    const sx=lerp(.5,cut,sweep);
    P.forEach(([x,y],i)=>{const gq=clamp(pop(T,t0+.3+i*.06,.3,1.5));if(gq<=0)return;const known=T>=T0+1.6;dot(x,y,7*gq,known?(x<cut?K.x:K.need):K.white,a);});
    if(T>=T0){C.save();C.globalAlpha*=a*prog(T,T0,T0+.3);C.strokeStyle=K.ok;C.lineWidth=2.6;C.shadowColor=hexA(K.ok,.6);C.shadowBlur=10;C.beginPath();C.moveTo(px(sx),py(6));C.lineTo(px(sx),PL.y1);C.stroke();C.restore();}
    const ta=prog(T,T0+1.8,T0+2.4);
    if(ta>0){boxLabel('x < '+cut+' ?',500,300,{a:a*ta,color:K.ok,size:17,pad:26});
      C.save();C.globalAlpha*=a*ta;C.strokeStyle=K.dim;C.lineWidth=1.6;C.beginPath();C.moveTo(480,316);C.lineTo(440,370);C.moveTo(520,316);C.lineTo(560,370);C.stroke();C.restore();
      boxLabel('yes: blue',440,385,{a:a*ta,color:K.x,size:14});boxLabel('no: orange',560,385,{a:a*ta,color:K.need,size:14});}
    txt('decision tree: cut, then cut again',360,556,{size:15,w:700,color:K.ok,a:a*prog(T,T0+1,T0+2)});}
};
})();
