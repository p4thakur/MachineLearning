// Stage "bayes": naive Bayes spam filter (ML, Line by Line part 11) + perceptron teaser.
// SPEC.sp: X [6][4], y [6], words [4], sc [spam counts], hc [ham counts], sp1/hp1 (+1), sp/hp (probs strings), scores {s,h,gap,ps,hs}, term [..], scenes, at
(function(){
function chipW(label,val,x,y,c,a,w=210,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:13,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:15,w:700,color:col||K.white,align:'right'});C.restore();}
const CX=[250,330,410,490],RY=i=>304+i*25,NEWY=458,SPY=492,HAY=518;
function stateAt(ts,ss,T){let s=0,t0=-9;ts.forEach((t,i)=>{if(T>=t){s=ss[i];t0=t;}});return [s,t0];}
STAGES.bayes=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35);
  let a=sc('main');if(a>0){
    // column bands for "free" and "lunch" (line seven .. the new email)
    const band=prog(T,A.l7,A.l7+.4)*(1-prog(T,A.fin,A.fin+.4));
    if(band>0)[0,3].forEach(j=>{C.save();C.globalAlpha*=a*band;rr(CX[j]-33,262,66,272,10);C.lineWidth=2;C.strokeStyle=K.ok;C.stroke();C.fillStyle=hexA(K.ok,.06);C.fill();C.restore();});
    // headers
    const hd=prog(T,A.dict,A.dict+.5);
    D.words.forEach((w,j)=>txt(w,CX[j],280,{size:14,w:700,color:K.white,a:a*hd}));
    txt('class',590,280,{size:14,w:700,color:K.dim,a:a*hd});
    // rows
    D.X.forEach((r,i)=>{const pq=clamp(pop(T,A.task+.2+i*.12,.3,1.5));if(pq<=0)return;
      const cls=D.y[i],col=cls?K.need:K.x,tag=prog(T,A.lab+(i%3)*.5,A.lab+(i%3)*.5+.4);
      const ym=cls?prog(T,A.ymask,A.ymask+.4)*(1-prog(T,A.yz,A.yz+.3)*.0):prog(T,A.yz,A.yz+.4);
      C.save();C.globalAlpha*=a;rr(60,RY(i)-12,600,24,7);C.fillStyle=hexA(col,.13*ym*tag);C.fill();C.restore();
      txt('email '+(i+1),100,RY(i),{size:13,w:600,color:K.dim,a:a*pq,align:'center'});
      r.forEach((v,j)=>{C.save();C.globalAlpha*=a*pq;const s=v?1:.75;rr(CX[j]-12,RY(i)-10,24,20,5);C.fillStyle=v?hexA(K.white,.9):hexA(K.white,.06);C.fill();C.restore();
        txt(''+v,CX[j],RY(i)+1,{size:14,w:700,color:v?K.bg:K.dim,a:a*pq});});
      if(tag>0)txt(cls?'spam':'ham',590,RY(i),{size:14,w:700,color:col,a:a*tag});});
    // new email row
    const nw=prog(T,A.newm,A.newm+.5);
    if(nw>0){C.save();C.globalAlpha*=a*nw;C.strokeStyle=hexA(K.white,.35);C.lineWidth=1.2;C.beginPath();C.moveTo(70,442);C.lineTo(650,442);C.stroke();C.restore();
      txt('new',100,NEWY,{size:13,w:700,color:K.ok,a:a*nw});
      [1,0,0,1].forEach((v,j)=>{C.save();C.globalAlpha*=a*nw;rr(CX[j]-13,NEWY-11,26,22,5);C.fillStyle=v?hexA(K.ok,.9):hexA(K.white,.06);C.fill();C.restore();txt(''+v,CX[j],NEWY+1,{size:14,w:700,color:v?K.bg:K.dim,a:a*nw});});
      txt('spam?',590,NEWY,{size:14,w:700,color:K.ok,a:a*nw});}
    // count / +1 / probability rows
    const rowsDef=[{y:SPY,name:'spam',col:K.need,ts:[A.axis,A.plus1,A.divide,A.insp,A.addone,A.divs],c:[D.sc,D.sp1,D.sp],pl:'ps'},
                   {y:HAY,name:'ham',col:K.x,ts:[A.l6,A.l6+.8,A.l6+1.6,A.inham,A.addone2,A.divham],c:[D.hc,D.hp1,D.hp],pl:'ph'}];
    rowsDef.forEach(R=>{const [st,t0]=stateAt(R.ts,[1,2,3,1,2,3],T);if(st==0)return;const fo=1-prog(T,A.fin,A.fin+.3);const q=clamp(pop(T,t0,.3,1.6)),vis=Math.max(q,0);
      const lab=['','count','+ 1','÷ 10'][st];
      txt(R.name+': '+lab,60,R.y,{size:12,w:700,color:R.col,a:a*fo,align:'left'});
      D.words.forEach((w,j)=>{const v=R.c[st-1][j],isP=st==3;const hot=(T>=A.asspam&&T<A.fin&&(j==0||j==3))?1:0;
        C.save();C.globalAlpha*=a*fo;C.translate(CX[j],R.y);C.scale(.8+.2*vis,.8+.2*vis);C.translate(-CX[j],-R.y);
        rr(CX[j]-28,R.y-12,56,24,6);C.fillStyle=hexA(R.col,.14+.14*hot);C.fill();C.lineWidth=1.3;C.strokeStyle=hexA(R.col,.8);C.stroke();
        txt(''+v,CX[j],R.y+1,{f:'IN',size:14,w:700,color:isP?K.white:R.col});C.restore();});});
    // score chips
    const cA=a*(1-prog(T,A.fin,A.fin+.4));
    chipW('prior  log 0.5','-0.69',360,583,K.seen,cA*prog(T,A.prior,A.prior+.4),300,K.white);
    const lg=T>=A.inlogs;
    chipW(lg?'s  (log score)':'spam  .5 x .4 x .2',lg?''+D.scores.s:''+D.scores.ps,210,549,K.need,cA*prog(T,A.asspam,A.asspam+.4),290,K.white);
    chipW(lg?'h  (log score)':'ham  .5 x .1 x .3',lg?''+D.scores.h:''+D.scores.hs,510,549,K.x,cA*prog(T,A.asham,A.asham+.4),290,K.white);
    // gap chip overlays the prior chip position
    if(T>=A.gap){C.save();C.globalAlpha*=cA;rr(210,567,300,32,8);C.fillStyle=K.bg;C.fill();C.restore();chipW('gap  h - s',''+D.scores.gap,360,583,K.ok,cA*prog(T,A.gap,A.gap+.4),300,K.ok);}
    // terminal
    const ta=prog(T,A.fin,A.fin+.5);
    if(ta>0)terminal(60,505,600,90,'',[{text:'$ python part-11-naive-bayes.py',size:11,color:K.dim,w:500},{text:D.term[0],size:17,w:700,color:K.white},{text:'chance the email is spam',size:12,w:500,color:K.dim}],{a:a*ta,lh:22});
  }
  a=sc('recap');if(a>0){const rows=[['count','words in spam and in ham',K.seen,A.r1],['+ 1','no word has zero chance',K.x,A.r2],['log','add, never multiply',K.ok,A.r3],['compare','the bigger score wins',K.need,A.r4]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=300+i*75;if(g<=0)return;boxLabel(n,140,y,{a:a*g,color:col,size:19,pad:26});txt('→',250,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,280,y,{f:'IN',size:18,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],T0=t0+1.4;
    const gx=x=>130+x*90,gy=y=>520-y*80;
    txt('one neuron: the perceptron',360,170,{size:16,w:700,color:K.ok,a:a*prog(T,t0+.2,t0+.8)});
    C.save();C.globalAlpha*=a*prog(T,t0+.2,t0+.7);C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(gx(0),gy(4.4));C.lineTo(gx(0),gy(0));C.lineTo(gx(6),gy(0));C.stroke();C.restore();
    const pts=[[1,1,0],[2,1.8,0],[1.4,2.6,0],[3.8,3.2,1],[4.6,2.2,1],[3.2,4,1]];
    pts.forEach(([x,y,c],i)=>{const q=clamp(pop(T,t0+.4+i*.12,.3,1.5));if(q<=0)return;C.save();C.globalAlpha*=a;C.beginPath();C.arc(gx(x),gy(y),8*q,0,7);C.fillStyle=c?K.need:K.x;C.shadowColor=hexA(c?K.need:K.x,.6);C.shadowBlur=10;C.fill();C.restore();});
    // line nudges: angle in degrees, through (3,2.4)
    const ang=kv([{t:0,v:-5},{t:T0+.5,v:-5},{t:T0+1.2,v:35,g:.8},{t:T0+2.2,v:70,g:.8},{t:T0+3.2,v:-50,g:.8}],T),la=a*prog(T,T0,T0+.4);
    const r=ang*Math.PI/180,dx=Math.cos(r)*2.2,dy=Math.sin(r)*2.2,cx=3,cy=2.1,done=T>=T0+3.5;
    C.save();C.globalAlpha*=la;C.strokeStyle=done?K.ok:K.white;C.lineWidth=3;C.shadowColor=hexA(done?K.ok:K.white,.5);C.shadowBlur=done?10:0;C.beginPath();C.moveTo(gx(cx-dx),gy(cy-dy));C.lineTo(gx(cx+dx),gy(cy+dy));C.stroke();C.restore();
    const w1=prog(T,T0+.6,T0+1)*(1-prog(T,T0+1.6,T0+1.9)),w2=prog(T,T0+1.8,T0+2.1)*(1-prog(T,T0+2.8,T0+3.1));
    boxLabel('wrong answer → nudge w',360,575,{a:a*Math.max(w1,w2),color:K.bad,size:16,pad:28});
    boxLabel('weights nudged after every mistake',360,575,{a:a*prog(T,T0+3.4,T0+3.9),color:K.ok,size:16,pad:28});}
};
})();
