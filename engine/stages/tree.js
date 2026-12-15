// Stage "tree": decision tree, best first cut by Gini (ML, Line by Line part 10) + naive-Bayes teaser.
// SPEC.sp: X [[x,y]]*8, y [0/1]*8, cuts {key:{t,nl,gl,nr,gr,g}}, bars [{f,t,g}]*13, best {f,t,g}, term [3 lines], scenes, at
(function(){
function chipW(label,val,x,y,c,a,w=210,col){if(a<=0)return;C.save();C.globalAlpha*=a;rr(x-w/2,y-16,w,32,8);C.fillStyle=hexA(c,.10);C.fill();C.lineWidth=1.5;C.strokeStyle=hexA(c,.8);C.stroke();
  txt(label,x-w/2+12,y+1,{size:14,w:700,color:c,align:'left'});txt(val,x+w/2-10,y+1,{f:'IN',size:15,w:700,color:col||K.white,align:'right'});C.restore();}
const PL={x0:70,y1:495,u:44};
const px=x=>PL.x0+PL.u*x,py=y=>PL.y1-PL.u*(y*.85);
function axes(a){C.save();C.globalAlpha*=a;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.4;C.beginPath();C.moveTo(PL.x0,py(5.5));C.lineTo(PL.x0,PL.y1);C.lineTo(px(6),PL.y1);C.stroke();C.restore();}
function dot(x,y,r,col,a,glow=10){C.save();C.globalAlpha*=a;C.beginPath();C.arc(px(x),py(y),r,0,7);C.fillStyle=col;C.shadowColor=hexA(col,.6);C.shadowBlur=glow;C.fill();C.restore();}
const CC=[K.x,K.need];
STAGES.tree=(T)=>{const D=SPEC.sp,S=D.scenes,A=D.at,sc=k=>win(T,S[k],.35);
  let a=sc('main');if(a>0){
    axes(a*prog(T,.2,.6));
    // cut position over time
    const c3=D.cuts['3'],c4=D.cuts['4'],c25=D.cuts['2.5'];
    const cx=kv([{t:0,v:3},{t:A.cmp,v:3},{t:A.cmp+.4,v:4,g:.8},{t:A.c25,v:2.5,g:.9},{t:A.thirteen,v:3,g:.9}],T);
    const cutOn=Math.max(prog(T,A.l10,A.l10+.4),0)*(T<A.l10?0:1)*(1-prog(T,A.recap-.2,A.recap));
    const cur=T>=A.thirteen?c3:T>=A.c25?c25:T>=A.cmp+.4?c4:c3;
    const cutLive=T>=A.l10&&T<A.thirteen+1.5||T>=A.fin;
    // left shading (mask) during lines ten/eleven and the run
    if(T>=A.l10){const sh=prog(T,A.l10,A.l10+.4);C.save();C.globalAlpha*=a*sh*.9;C.fillStyle=hexA(K.x,.10);C.fillRect(px(0),py(5.5),px(cx)-px(0),PL.y1-py(5.5));
      const flip=prog(T,A.tilde,A.tilde+.4)*(1-prog(T,A.l12,A.l12+.4));C.fillStyle=hexA(K.need,.12*flip);C.fillRect(px(cx),py(5.5),px(6)-px(cx),PL.y1-py(5.5));C.restore();
      C.save();C.globalAlpha*=a*sh;C.strokeStyle=T>=A.fin?K.ok:K.white;C.lineWidth=2.6;C.shadowColor=hexA(K.ok,.5);C.shadowBlur=T>=A.fin?10:0;C.beginPath();C.moveTo(px(cx),py(5.5));C.lineTo(px(cx),PL.y1);C.stroke();C.restore();
      const ml=prog(T,A.l10+.4,A.l10+.8)*(1-prog(T,A.l12-.3,A.l12));
      txt('m = True',px(cx)/2+px(0)/2,py(5.4),{size:14,w:700,color:K.x,a:a*ml});
      txt(prog(T,A.tilde,A.tilde+.4)>.5?'~m = True':'m = False',(px(cx)+px(6))/2,py(5.4),{size:14,w:700,color:prog(T,A.tilde,A.tilde+.4)>.5?K.need:K.dim,a:a*ml});}
    // candidate ticks on the x axis (line nine)
    const tk=prog(T,A.l9,A.l9+.5)*(1-prog(T,A.l10,A.l10+.4));
    if(tk>0)D.X.forEach(([x,y],i)=>{C.save();C.globalAlpha*=a*tk*prog(T,A.l9+.3+i*.12,A.l9+.5+i*.12);C.strokeStyle=K.ok;C.lineWidth=2;C.beginPath();C.moveTo(px(x),PL.y1-8);C.lineTo(px(x),PL.y1+8);C.stroke();C.restore();});
    // points
    D.X.forEach(([x,y],i)=>{const pq=clamp(pop(T,.3+i*.08,.3,1.5));if(pq<=0)return;
      const col=T<A.task?K.white:T<A.task+.6?mix(K.white,CC[D.y[i]],prog(T,A.task,A.task+.6)):CC[D.y[i]];
      const stray=(i==1)?1+.35*(prog(T,A.stray,A.stray+.3)*(1-prog(T,A.stray+1.6,A.stray+1.9))):1;
      dot(x,y,7.5*pq*stray,col,a);});
    // legend
    const lg=prog(T,A.task+.8,A.task+1.2)*(1-prog(T,A.l1,A.l1+.4));
    if(lg>0){txt('blue: class 0    orange: class 1',px(3),PL.y1+30,{size:13,w:700,color:K.white,a:a*lg});}
    // chips
    const cs=cur,bc=prog(T,A.thirteen,A.thirteen+.5)*(1-prog(T,A.fin,A.fin+.4)),ca=a*(1-bc);
    chipW('gini(all)','0.5',555,285,K.seen,ca*prog(T,A.half,A.half+.4));
    const done=T>=A.fin;
    chipW('best',done?'(0.2, 0, 3)':'(1, 0, 0)',555,323,K.ok,ca*prog(T,A.l7,A.l7+.4),210,done?K.ok:K.white);
    chipW('cut','x <= '+(cx>=3.5?'4':cx<2.75?'2.5':'3'),555,361,K.x,ca*prog(T,A.cut3,A.cut3+.4));
    chipW('left',cs.nl+' pts, '+cs.gl,555,399,K.x,ca*prog(T,A.left,A.left+.4));
    chipW('right',cs.nr+' pts, '+cs.gr,555,437,K.need,ca*prog(T,A.right,A.right+.4));
    chipW('score',''+cs.g,555,475,K.ok,ca*prog(T,A.wtd,A.wtd+.4),210,K.ok);
    // bar chart of all 13 cuts
    if(bc>0){const bx=400,by=465,bw=15,gap=4;
      txt('score of every cut',bx+125,285,{size:13,w:700,color:K.white,a:a*bc});
      D.bars.forEach((b,i)=>{const gq=prog(T,A.thirteen+.2+i*.08,A.thirteen+.6+i*.08),h=b.g*340*gq,isb=b.f==D.best.f&&b.t==D.best.t;
        C.save();C.globalAlpha*=a*bc;rr(bx+i*(bw+gap),by-h,bw,Math.max(h,1),3);C.fillStyle=isb?K.ok:hexA(K.white,.35);C.fill();C.restore();});
      C.save();C.globalAlpha*=a*bc;C.strokeStyle=hexA(K.white,.5);C.lineWidth=1.2;C.beginPath();C.moveTo(bx-4,by);C.lineTo(bx+13*(bw+gap),by);C.stroke();C.restore();
      txt('x cuts',bx+8*(bw+gap)/2,by+16,{size:12,w:700,color:K.dim,a:a*bc});txt('y cuts',bx+8*(bw+gap)+5*(bw+gap)/2,by+16,{size:12,w:700,color:K.dim,a:a*bc});
}
    // terminal
    const ta=prog(T,A.fin,A.fin+.5);
    if(ta>0)terminal(60,516,600,84,'',[{text:'$ python part-10-decision-tree.py',size:11,color:K.dim,w:500},{text:D.term[0],size:15,w:700,color:K.white},{text:'score  feature  threshold',size:12,w:500,color:K.dim}],{a:a*ta,lh:22});
  }
  a=sc('recap');if(a>0){const rows=[['gini','how mixed a group is',K.seen,A.rs],['mask','left or right of the cut',K.x,A.rq],['min','smallest weighted score wins',K.ok,A.rn]];
    rows.forEach(([n,c,col,t],i)=>{const g=prog(T,t,t+.5),y=320+i*80;if(g<=0)return;boxLabel(n,150,y,{a:a*g,color:col,size:19,pad:26});txt('→',260,y,{size:24,w:700,color:K.dim,a:a*g});txt(c,290,y,{f:'IN',size:19,w:700,color:K.white,a:a*g,align:'left'});});}
  a=sc('teaser');if(a>0){const t0=S.teaser[0],T0=t0+1.2;
    const rows=[['free',3,0],['win',2,0],['meeting',0,3],['lunch',1,3]];
    txt('word',130,230,{size:14,w:700,color:K.dim,a:a*prog(T,t0+.2,t0+.6)});txt('spam',330,230,{size:14,w:700,color:K.need,a:a*prog(T,t0+.2,t0+.6)});txt('not spam',500,230,{size:14,w:700,color:K.x,a:a*prog(T,t0+.2,t0+.6)});
    rows.forEach(([w,s,h],i)=>{const y=275+i*58,g=prog(T,t0+.4+i*.25,t0+.8+i*.25);if(g<=0)return;boxLabel(w,130,y,{a:a*g,color:K.white,size:17,pad:24});
      for(let j=0;j<s;j++){const q=prog(T,T0+i*.3+j*.15,T0+.3+i*.3+j*.15);C.save();C.globalAlpha*=a*q;rr(290+j*30,y-12,24,24,5);C.fillStyle=K.need;C.fill();C.restore();}
      for(let j=0;j<h;j++){const q=prog(T,T0+i*.3+j*.15,T0+.3+i*.3+j*.15);C.save();C.globalAlpha*=a*q;rr(470+j*30,y-12,24,24,5);C.fillStyle=K.x;C.fill();C.restore();}});
    const ta=prog(T,T0+2,T0+2.6);
    if(ta>0){boxLabel('counts → probabilities',360,540,{a:a*ta,color:K.ok,size:18,pad:30});}
    txt('naive Bayes: a spam filter',360,170,{size:16,w:700,color:K.ok,a:a*prog(T,t0+.2,t0+.8)});}
};
})();
