// Stage "ravine": contour ravine + three optimizer paths (plain / momentum / adam), loss printout, recap, embeddings teaser (ML, Line by Line part 19).
// SPEC.sp: v {paths:{plain,momentum,adam} each 21 [x,y], loss0, lr:{...}}, term[3], scenes, at
(function(){
const NM=['plain','momentum','adam'],CL={plain:K.bad,momentum:K.need,adam:K.ok};
STAGES.ravine=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  const PX0=70,PX1=650,CY=360,SY=66,px=x=>lerp(PX0,PX1,x/10.5),py=y=>CY-y*SY;
  let a=sc('main');if(a>0){
    // ---- ravine contours
    const ra=a*P(A.task);
    if(ra>0){C.save();C.beginPath();C.rect(PX0-4,CY-SY*1.15,PX1-PX0+14,SY*2.3);C.clip();
      [2,8,20,45,80].forEach((c,i)=>{C.beginPath();C.ellipse(px(0),CY,Math.sqrt(2*c)*(PX1-PX0)/10.5,Math.sqrt(2*c/20)*SY,0,0,7);C.strokeStyle=hexA(K.x,(.55-.07*i)*ra);C.lineWidth=1.5;C.stroke();});
      C.restore();
      C.save();C.globalAlpha*=ra;C.strokeStyle=hexA(K.white,.35);C.lineWidth=1;C.setLineDash([4,5]);C.beginPath();C.moveTo(PX0,CY);C.lineTo(PX1+6,CY);C.stroke();C.restore();
      txt('flat along',470,CY-SY*1.1+4,{size:11,w:600,color:K.dim,a:ra});txt('steep across',PX0+44,CY-SY*1.1+4,{size:11,w:600,color:K.dim,a:ra});
      txt('minimum',px(0)+30,CY+SY*1.08,{size:11,w:600,color:K.dim,a:ra});
      // start dot
      const q=clamp(pop(T,A.task+.3,.35,1.7));C.save();C.globalAlpha*=ra*q;C.beginPath();C.arc(px(10),py(1),7,0,7);C.fillStyle=K.white;C.fill();C.restore();
      boxLabel('start (10, 1)  loss 60',px(10)-92,py(1)-2,{a:ra*P(A.start),color:K.white,size:12,pad:16});}
    // ---- the three optimizers (chips)
    const ca=a*P(A.l2);
    if(ca>0)NM.forEach((n,i)=>boxLabel(`${n}  L R ${V.lr[n]}`,140+i*220,482,{a:ca*P(A.nm[i]),color:CL[n],size:12,pad:16}));
    // ---- slope arrow at the start (line 5)
    const sa=a*P(A.l5)*(1-P(A.l6-.1));
    if(sa>0){const x0=px(10),y0=py(1),x1=px(10-0.45),y1=py(1-0.9);C.save();C.globalAlpha*=sa;C.strokeStyle=K.need;C.lineWidth=3;C.beginPath();C.moveTo(x0,y0);C.lineTo(x1,y1);C.stroke();
      const an=Math.atan2(y1-y0,x1-x0);C.beginPath();C.moveTo(x1,y1);C.lineTo(x1-10*Math.cos(an-.45),y1-10*Math.sin(an-.45));C.lineTo(x1-10*Math.cos(an+.45),y1-10*Math.sin(an+.45));C.closePath();C.fillStyle=K.need;C.fill();C.restore();
      boxLabel('d = (10, 20): steep in y, gentle in x',420,454,{a:sa,color:K.need,size:12,pad:18});}
    // ---- paths
    const nAt=n=>{ // how many steps of each path are drawn at T
      const u=prog(T,A.after,A.after+3.2)*20;
      if(n=='plain')return Math.max(u,prog(T,A.plain1,A.plain1+1.2)+prog(T,A.plain2,A.plain2+1.0));
      if(n=='momentum')return Math.max(u,prog(T,A.mom1,A.mom1+1.2)+prog(T,A.mom2,A.mom2+1.0));
      return Math.max(u,prog(T,A.adam1,A.adam1+1.2));};
    NM.forEach(n=>{const k=nAt(n);if(k<=0)return;const pts=V.paths[n];C.save();C.beginPath();C.rect(PX0-6,CY-SY*1.12,PX1-PX0+16,SY*2.24);C.clip();C.globalAlpha*=a;
      C.beginPath();C.moveTo(px(pts[0][0]),py(pts[0][1]));const m=Math.floor(k);
      for(let i=1;i<=m&&i<pts.length;i++)C.lineTo(px(pts[i][0]),py(pts[i][1]));
      let ex=pts[Math.min(m,20)][0],ey=pts[Math.min(m,20)][1];
      if(m<20){const f=k-m;ex=lerp(pts[m][0],pts[m+1][0],f);ey=lerp(pts[m][1],pts[m+1][1],f);C.lineTo(px(ex),py(ey));}
      C.strokeStyle=CL[n];C.lineWidth=2.6;C.shadowColor=hexA(CL[n],.5);C.shadowBlur=6;C.stroke();
      C.beginPath();C.arc(px(ex),py(ey),5.5,0,7);C.fillStyle=CL[n];C.fill();C.restore();});
    // ---- explanation chip under the plot
    const ch=[[A.plainProb,A.remember,'steep across: small steps, crawl along',K.bad],[A.remember,A.l1,'what if the ball remembered?',K.white],
      [A.l8,A.l11,'slopes that agree add up, flips cancel',K.need],[A.l11,A.div,'v: avg slope   s: avg slope squared',K.ok],[A.div,A.l15,'step = v / \u221as: same size everywhere',K.ok],
      [A.plain1,A.flip,'plain: d = (10, 20)  p = (9.1, \u22120.8)',K.bad],[A.flip,A.mom1,'y flips sign: \u22120.8, then +0.64',K.bad],
      [A.mom1,A.mom2,'momentum: v = d  p = (9.6, 0.2)',K.need],[A.mom2,A.adam1,'v for x: 16.6 > slope 9.6',K.need],
      [A.adam1,A.after,'adam: v / \u221as = (1, 1)  p = (9.2, 0.2)',K.ok]];
    ch.forEach(([t0,t1,s,c])=>{const w=prog(T,t0,t0+.3)*(1-prog(T,t1-.3,t1));if(w>0)boxLabel(s,360,454,{a:a*w,color:c,size:13,pad:20});});
    // ---- terminal
    const tr=a*P(A.printout);
    if(tr>0)terminal(60,497,600,104,'',[{text:'$ python part-19-momentum-adam.py',size:11,color:K.dim,w:500},
      {text:D.term[0],size:15,w:700,color:K.bad,a:P(A.outP)},{text:D.term[1],size:15,w:700,color:K.need,a:P(A.outM)},{text:D.term[2],size:15,w:700,color:K.ok,a:P(A.outA)}],{a:tr,lh:22});
  }
  a=sc('recap');if(a>0){const rows=[['momentum','v adds up the slopes',K.need,A.r1],['Adam','v / \u221as, same size steps',K.ok,A.r2],['both','glide where plain zigzags',K.white,A.r3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=310+i*72;if(g<=0)return;boxLabel(n,170,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',300,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,324,y,{f:'IN',size:17,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],mv=eIO(prog(T,t0+1.2,t0+4.5));
    const W_=[['king',[-200,-90],[-55,-50]],['queen',[170,80],[55,-50]],['man',[-170,95],[-55,40]],['woman',[200,-70],[55,40]],['cat',[10,-100],[-130,95]],['dog',[-60,85],[130,95]]];
    txt('words as vectors',360,285,{size:18,w:700,color:K.white,a:a*P(t0+.2)});
    W_.forEach(([n,s0,s1],i)=>{const q=clamp(pop(T,t0+.3+i*.12,.3,1.5)),x=360+lerp(s0[0],s1[0],mv),y=430+lerp(s0[1],s1[1],mv),col=i<4?K.x:K.seen;
      C.save();C.globalAlpha*=a*q;C.beginPath();C.arc(x,y,9,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.7);C.shadowBlur=10;C.fill();C.restore();txt(n,x,y-20,{size:13,w:700,color:K.white,a:a*q});});
    txt('moving closer as they train',360,566,{size:16,w:700,color:K.ok,a:a*P(t0+2.5)});}
};
})();
