// Stage "bigram": text row, 4x4 count table (counts -> chances), generated text, terminal, attention teaser (ML, Line by Line part 22).
// SPEC.sp: v {vocab[4], ids[13], C[4][4], P[4][4], out[6], outRow[6], outCol[6], pairsAt:[[pair idx]x5]}, term, scenes, at
(function(){
STAGES.bigram=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  const TY=274,CW=40,G=4,tx0=360-(13*CW+12*G)/2+CW/2,tcx=i=>tx0+i*(CW+G);
  const chip=(s,x,y,col,al,w=CW)=>{const t=tw(s,12,'M',600);boxLabel(s,x,y,{a:al,color:col,size:12,pad:w-t,w:600});};
  const COLX=[232,314,396,478],HY=350,ROWY=i=>378+i*26,LX=176;
  const vn=V.vocab;
  let a=sc('main');if(a>0){
    // ---- text row
    const ra=a*P(A.text13);
    if(ra>0){
      V.ids.forEach((id,i)=>chip(vn[id],tcx(i),TY,K.x,ra*clamp(P(A.text13+.1+i*.08)+0)));
      // pair brackets for the counting events
      const evT=[A.ev1,A.ev1b,A.ev2,A.ev3,A.ev4,A.write],cols=[K.ok,K.need,K.x,K.seen,K.bad];
      for(let e=0;e<5;e++){if(T>=evT[e]&&T<evT[e+1]){const al=ra*prog(T,evT[e],evT[e]+.25)*(1-prog(T,evT[e+1]-.25,evT[e+1]));
        V.pairsAt[e].forEach(i=>{const x0=tcx(i)-CW/2,x1=tcx(i+1)+CW/2,y=TY+22;C.save();C.globalAlpha*=al;C.strokeStyle=cols[e];C.lineWidth=2.4;C.beginPath();C.moveTo(x0,y-5);C.lineTo(x0,y);C.lineTo(x1,y);C.lineTo(x1,y-5);C.stroke();C.restore();});}}
    }
    // ---- table
    const ta=a*P(A.l5);
    if(ta>0){
      txt('next token \u2192',(COLX[0]+COLX[3])/2,HY-24,{size:11,w:600,color:K.dim,a:ta});
      vn.forEach((n,j)=>txt(n,COLX[j],HY,{size:14,w:700,color:K.x,a:ta*P(A.l5+.2+j*.08)}));
      vn.forEach((n,i)=>{txt(n,LX,ROWY(i),{size:14,w:700,color:K.seen,a:ta*P(A.l5+.2+i*.08),align:'right'});});
      txt('from',LX-30,HY,{size:11,w:600,color:K.dim,a:ta,align:'right'});
      // row highlight during writing
      const cuR=(()=>{let r=-1;A.gen.forEach((t,k)=>{if(T>=t)r=k;});return r;})();
      const ev=[[0,1,A.ev1],[0,2,A.ev1b],[1,0,A.ev2],[2,3,A.ev3],[3,1,A.ev4]];
      const chT=[A.ch0,A.ch1,A.write,A.write];
      for(let i=0;i<4;i++)for(let j=0;j<4;j++){
        let c=0;ev.forEach(([r,q,t])=>{if(r==i&&q==j)c=Math.round(V.C[i][j]*prog(T,t,t+.5+.25*V.C[i][j]));});
        const isCh=T>=chT[i],g=prog(T,chT[i],chT[i]+.5);
        let s=String(c),col=c>0?K.white:hexA(K.white,.3);
        if(isCh){const p=V.P[i][j];s=String(p);col=p>0?K.ok:hexA(K.white,.3);}
        const hit=cuR>=0&&cuR<5&&V.outRow[cuR]==i&&V.outCol[cuR]==j&&T>=A.gen[cuR]+.2;
        const hot=ev.some(([r,q,t])=>r==i&&q==j&&T>=t&&T<t+1.5);
        if(hit||hot){C.save();C.globalAlpha*=ta;rr(COLX[j]-34,ROWY(i)-12,68,24,5);C.fillStyle=hexA(hit?K.ok:K.need,.2);C.fill();C.restore();}
        txt(s,COLX[j],ROWY(i),{size:isCh?16:17,w:700,color:col,a:ta*P(A.l5+.4+(i*4+j)*.03)});
      }
      // current row outline
      if(cuR>=0&&cuR<5){const r=V.outRow[cuR];C.save();C.globalAlpha*=ta*prog(T,A.gen[cuR],A.gen[cuR]+.25);rr(LX-72,ROWY(r)-14,COLX[3]-LX+112,28,6);C.strokeStyle=K.need;C.lineWidth=2;C.stroke();C.restore();}
      // label chance / count
      const lab=T>=A.write?'':T>=A.ch0?'each row adds up to 1':T>=A.l6?'one tally per pair':'';
      if(lab)txt(lab,(COLX[0]+COLX[3])/2,ROWY(3)+24,{size:11,w:600,color:T>=A.ch0?K.ok:K.need,a:ta});
    }
    // ---- explanation chip
    const ch=[[A.task,A.trick,'text: 13 tokens from part 21',K.white],[A.trick,A.can,'which token comes right after?',K.need],
      [A.l4,A.l5,'words -> row numbers',K.x],[A.l5,A.l6,'C: 4x4 tally table, all zeros',K.x],[A.l6,A.l8,'row = token now, column = next token',K.need],
      [A.l8,A.l9,'counts / row total = chances',K.ok],[A.l13,A.l14,'draw the next token by chance',K.ok]];
    ch.forEach(([t0,t1,s,c])=>{const w=prog(T,t0,t0+.3)*(1-prog(T,t1-.3,t1));if(w>0)boxLabel(s,360,TY+38,{a:a*w,color:c,size:13,pad:20});});
    // ---- generated text
    const ga=a*P(A.write);
    if(ga>0){txt('writes:',104,506,{size:12,w:700,color:K.dim,a:ga,align:'left'});
      V.out.forEach((w,k)=>{const g=prog(T,A.gen[k],A.gen[k]+.35);if(g<=0)return;chip(w,196+k*62,506,K.ok,ga*g,52);});}
    // ---- terminal
    const tr=a*P(A.printout);
    if(tr>0)terminal(60,528,600,74,'',[{text:'$ python part-22-bigram-model.py',size:11,color:K.dim,w:500},{text:D.term,size:16,w:700,color:K.ok,a:P(A.printout)}],{a:tr,lh:26});
  }
  a=sc('recap');if(a>0){const rows=[['count','which token follows which',K.x,A.rc1],['turn','counts into chances',K.need,A.rc2],['draw','the next token, again',K.ok,A.rc3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*70;if(g<=0)return;boxLabel(n,150,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',270,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,294,y,{f:'IN',size:17,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    const N=['low','_','low','e','r'],x=i=>360+(i-2)*100,y=350,W=[.1,.05,.3,.45,0];
    txt('a bigram looks one token back',360,280,{size:16,w:700,color:K.white,a:a*P(t0+.2)});
    N.forEach((n,i)=>{const g=P(t0+.5+i*.1);chip(n,x(i),y,i==4?K.need:K.x,a*g,64);});
    // arrows from the last token to every earlier one, with weight bars
    W.slice(0,4).forEach((w,i)=>{const g=prog(T,t0+2+i*.25,t0+2.6+i*.25);if(g<=0)return;
      C.save();C.globalAlpha*=a*g;C.strokeStyle=K.ok;C.lineWidth=1.5+w*7;C.beginPath();C.moveTo(x(4),y+20);C.quadraticCurveTo((x(4)+x(i))/2,y+80+(4-i)*12,x(i),y+20);C.stroke();C.restore();
      rr(x(i)-14,y+100,28,10+w*120*g,4);C.save();C.globalAlpha*=a*g;C.fillStyle=hexA(K.ok,.75);C.fill();C.restore();});
    txt('attention: look at every word before it',360,578,{size:15,w:700,color:K.need,a:a*P(t0+2.4)});}
};
})();
