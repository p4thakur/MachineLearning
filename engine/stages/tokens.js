// Stage "tokens": a row of text pieces, pair bracket, pair-count chips, merge animation, terminal, bigram teaser (ML, Line by Line part 21).
// SPEC.sp: v {states:[[str]x3], src:[[[old idx]]x2], pairs:[[ [name,count]... ]x2], seq:[8 pair names], seqAt:[idx of left piece x8]}, term, scenes, at
(function(){
const rowLayout=(toks)=>{const ws=toks.map(s=>Math.max(40,s.length*17+22)),G=6,tot=ws.reduce((x,y)=>x+y,0)+(toks.length-1)*G;let x=360-tot/2;
  return toks.map((s,i)=>{const r={s,w:ws[i],x:x+ws[i]/2};x+=ws[i]+G;return r;});};
STAGES.tokens=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,V=D.v,sc=k=>win(T,S[k],.35),P=a=>prog(T,a,a+.4);
  const ROWY=300,L=V.states.map(rowLayout);
  const box=(r,y,col,al,sc_=1)=>{if(al<=0)return;C.save();C.globalAlpha*=al;C.translate(r.x,y);C.scale(sc_,sc_);boxLabel(r.s,0,0,{color:col,size:19,pad:r.w-r.s.length*11.4,w:700});C.restore();};
  let a=sc('main');if(a>0){
    const M1=A.glue1,M2=A.glue2,D1=.9;
    // which merge is in progress: k = number of finished merges, mp = progress of the running one
    let k=0,mp=0;if(T>=M1){k=1;mp=eIO(prog(T,M1,M1+D1));}if(T>=M2){k=2;mp=eIO(prog(T,M2,M2+D1));}
    // ---- token row
    const ra=a*P(A.l2);
    if(ra>0){const rowA=a*pop(T,A.l2+.2,.4,1.2);
      const cur=L[k],prev=k>0?L[k-1]:null,src=k>0?V.src[k-1]:null;
      if(!prev)cur.forEach((r,i)=>box(r,ROWY,K.x,rowA*clamp(P(A.l2+.15+i*.12)+0)));
      else cur.forEach((r,i)=>{const sr=src[i];
        if(sr.length==1){const o=prev[sr[0]];box({s:r.s,w:r.w,x:lerp(o.x,r.x,mp)},ROWY,r.s.length>1?K.ok:K.x,rowA);}
        else{sr.forEach(j=>{const o=prev[j];box({s:o.s,w:o.w,x:lerp(o.x,r.x,mp)},ROWY,K.need,rowA*(1-mp));});
             box(r,ROWY,K.ok,rowA*mp,.85+.15*mp);}});
      // pair bracket (step 1: walks through the eight pairs, step 2: sits on the winner)
      const drawBr=(l,i,col,al)=>{const x0=l[i].x-l[i].w/2,x1=l[i+1].x+l[i+1].w/2,y=ROWY+27;C.save();C.globalAlpha*=al;C.strokeStyle=col;C.lineWidth=2.4;C.beginPath();C.moveTo(x0,y-5);C.lineTo(x0,y);C.lineTo(x1,y);C.lineTo(x1,y-5);C.stroke();C.restore();};
      if(k==0){const ts=A.seq;let cu=-1;ts.forEach((t,i)=>{if(T>=t)cu=i;});
        if(cu>=0&&T<A.glue1-.3){const best=V.seq[cu]=="l o";drawBr(L[0],V.seqAt[cu],best?K.ok:K.need,rowA*(T<A.tie?1:0));}
        if(T>=A.tie&&T<M1+.1){const al=rowA*(1-prog(T,M1,M1+.3));[0,4].forEach(i=>drawBr(L[0],i,K.ok,al));}}
      if(k==1&&mp>=1&&T>=A.s2pairs&&T<M2+.1){const al=rowA*P(A.s2pairs)*(1-prog(T,M2,M2+.3));[0,3].forEach(i=>drawBr(L[1],i,K.ok,al));}
    }
    // ---- merge counter
    const ca=a*P(A.l3);if(ca>0)boxLabel(`merge ${T>=M2?2:T>=M1?1:0} / 2`,120,262,{a:ca,color:K.white,size:12,pad:16});
    // pieces count
    const pa=a*P(A.l2+.6);if(pa>0){const n=T>=M2+.5?5:T>=M1+.5?7:9;boxLabel(`${n} pieces`,600,262,{a:pa,color:K.white,size:12,pad:16});}
    // ---- pair count chips
    // step 1: counts grow while the eight pairs are named
    {const ch=V.pairs[0],al=a*(1-prog(T,M1,M1+.3));
      ch.forEach(([n,c],i)=>{const first=V.seq.indexOf(n),g=P(A.seq[first]);if(g<=0||al<=0)return;
        let cnt=0;V.seq.forEach((s,j)=>{if(s==n&&T>=A.seq[j])cnt++;});
        const isb=T>=A.tie&&n=="l o";const cx=[190,360,530][i%3],cy=364+Math.floor(i/3)*34;
        boxLabel(`${n.replace(' ','\u00b7')}  x${cnt}`,cx,cy,{a:al*g,color:isb?K.ok:(cnt>1?K.need:K.white),size:14,pad:22,w:isb?800:600});});}
    // step 2
    {const ch=V.pairs[1],al=a*P(A.s2pairs)*(1-prog(T,M2,M2+.3));
      if(al>0)ch.forEach(([n,c],i)=>{const cx=[190,360,530][i%3],cy=364+Math.floor(i/3)*34,isb=T>=A.s2best&&n=="lo w";
        boxLabel(`${n.replace(' ','\u00b7')}  x${c}`,cx,cy,{a:al*P(A.s2pairs+i*.08),color:isb?K.ok:(c>1?K.need:K.white),size:14,pad:22,w:isb?800:600});});}
    // ---- explanation chip
    const ch=[[A.task,A.trick,'text: low_lower, 9 letters',K.white],[A.trick,A.can,'glue the most common pair into one piece',K.need],
      [A.l4,A.l5,'every piece + its right neighbour',K.need],[A.l5,A.l6,'distinct pairs and their counts',K.x],[A.l6,A.l7,'best = the pair with the biggest count',K.ok],
      [A.l8,A.l11,'out: the new, merged list',K.x],[A.l11,A.l14,'match: glue and jump 2, else copy',K.ok],
      [A.tie,A.glue1,'tie: argmax takes the first, l o',K.ok],[A.glue1,A.step2,'9 pieces -> 7: lo w _ lo w e r',K.ok],
      [A.s2pairs,A.glue2,'6 pairs: lo w shows up 2 times',K.need],[A.glue2,A.printout,'7 pieces -> 5: low _ low e r',K.ok],[A.printout,A.recap,'low is one piece, one row in the table',K.ok]];
    ch.forEach(([t0,t1,s,c])=>{const w=prog(T,t0,t0+.3)*(1-prog(T,t1-.3,t1));if(w>0)boxLabel(s,360,452,{a:a*w,color:c,size:13,pad:20});});
    // ---- terminal
    const tr=a*P(A.printout);
    if(tr>0)terminal(60,497,600,104,'',[{text:'$ python part-21-tokenization.py',size:11,color:K.dim,w:500},{text:D.term,size:16,w:700,color:K.ok,a:P(A.printout)}],{a:tr,lh:30});
  }
  a=sc('recap');if(a>0){const rows=[['count','the pairs',K.x,A.rc1],['glue','the most common',K.ok,A.rc2],['repeat','until done',K.need,A.rc3]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*70;if(g<=0)return;boxLabel(n,170,y,{a:a*g,color:col,size:16,pad:24});txt('\u2192',300,y,{size:22,w:700,color:K.dim,a:a*g});txt(c,324,y,{f:'IN',size:17,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0];
    const N=['low','_','e','r'],cnt=[[0,1,1,0],[1,0,0,0],[0,0,0,1],[0,0,0,0]];
    txt('which token comes next?',360,286,{size:16,w:700,color:K.white,a:a*P(t0+.2)});
    const cw=84,ch_=34,x0=360-2*cw+cw/2-10,y0=356;
    N.forEach((n,i)=>{txt(n,x0+i*cw,y0-34,{size:15,w:700,color:K.x,a:a*P(t0+.5)});txt(n,x0-cw+8,y0+i*ch_,{size:15,w:700,color:K.seen,a:a*P(t0+.5),align:'right'});});
    cnt.forEach((row,i)=>row.forEach((c,j)=>{const g=P(t0+.8+(i*4+j)*.05);if(g<=0)return;const hit=c>0;
      txt(String(c),x0+j*cw,y0+i*ch_,{size:18,w:700,color:hit?K.ok:hexA(K.white,.35),a:a*g});}));
    const out=['low','_','low','e','r'],n=Math.floor(prog(T,t0+3,t0+5.5)*(out.length+.99));
    out.slice(0,n).forEach((s,i)=>{const x=360-110+i*55;boxLabel(s,x,505,{a:a,color:K.ok,size:15,pad:18});});
    txt('a table of counts writes text',360,546,{size:15,w:700,color:K.need,a:a*P(t0+2.6)});}
};
})();
