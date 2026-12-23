'use strict';
let startNode=9,endNode=10,bridgePoints=[],bridgeRecall=1;
const gridCache=new Map();
function subgrid(L,T,pin){
  if(L===4)return exactFour(T,pin);
  if(!gridCache.has(L))gridCache.set(L,new SpinWorld(L,2,T,0));
  const g=gridCache.get(L);
  g.T=T;g.source=pin;g.dist=g.distances();
  return g.scaleNet();
}
function drawBridge(){

  const T=+$('bridgeT').value,J=+$('bridgeJ').value,L=+$('bridgeL').value;
  const [c,w,h]=canvas('bridgeCanvas');
  const a=L*(L/2)+L-1,b=L*(L/2),ca=subgrid(L,T,startNode),cb=subgrid(L,T,b);
  const link=tanh(J/T),product=ca[a]*link*cb[endNode];
  const side=min(w*.386,h*.90),pitch=side/L;
  const gap=min(w*.14,140),offset=w/2-gap/2-side;
  bridgePoints=[];
  for(let panel=0;panel<2;panel++){
    const here=[];
    for(let i=0;i<L*L;i++){
      const row=Math.floor(i/L),col=i%L;
      const x=offset+(col+.5)*pitch+panel*(gap+side);
      const y=h/2-side/2+(row+.5)*pitch;
      here.push([x,y]);
      if(row>0)path(c,[[x,y-pitch],[x,y]],'#bbb8ad',min(2,pitch*.1));
      if(col>0)path(c,[[x-pitch,y],[x,y]],'#bbb8ad',min(2,pitch*.1));
    }
    bridgePoints.push(here);
  }
  const ends=[bridgePoints[0][a],bridgePoints[1][b]];
  const y=ends[0][1];
  if(!J)c.setLineDash([4,5]);
  path(c,ends,J===0?'#8a8983':J>0?'#e73918':'#141413',1.6+abs(J)*1.4);
  c.setLineDash([]);
  label(c,J===0?'断开':'J = '+J.toFixed(2),w/2,y-20,'#211f1c','center',(w<540?'10':'13')+'px Menlo,monospace');
  for(let panel=0;panel<2;panel++){
    bridgePoints[panel].forEach(([x,y],i)=>{
      const field=panel===0?ca[i]:cb[i]*ca[a]*link;
      const color=blend('#e4e2dc',field<0?'#171715':'#e73918',abs(field));
      const rad=pitch*(.168+.146*abs(field));
      circle(c,x,y,rad,color);
      if(i===(panel===0?a:b))circle(c,x,y,pitch*.35,null,'#77756e',1.1);
      if(i===(panel===0?startNode:endNode)){
        circle(c,x,y,pitch*.412,null,'#171716',1.1);
        if(pitch>24)label(c,panel?'j':'i',x,y,abs(field)>.47?'white':'#171714','center','italic '+min(24,rad*1.4)+'px Georgia');
      }
    });
  }
  set('bridgeText','A '+(startNode+1)+' → B '+(endNode+1));
  set('bridgeMethod',L===4?'枚举 65,536 个区内构型':'标度 GNN · 分区推断');
  set('toggleBridge',J?'断开桥':'接回桥');
  set('bridgeJText',J.toFixed(2));set('bridgeTText',T.toFixed(2));
  set('legA',ca[a].toFixed(4));set('legB',cb[endNode].toFixed(4));
  set('legLink',link.toFixed(4));set('legTotal',product.toFixed(4));
  range($('bridgeJ'));range($('bridgeT'));
}
function bridgeEvents(){
  $('bridgeL').onchange=()=>{
    const L=+$('bridgeL').value;
    startNode=L*L/2+1;endNode=L*L/2+L-2;drawBridge();
  };
  $('bridgeJ').oninput=$('bridgeT').oninput=drawBridge;
  function coupling(j){$('bridgeJ').value=j;drawBridge();}
  $('toggleBridge').onclick=()=>{
    let value=+$('bridgeJ').value;
    if(value)bridgeRecall=value;
    coupling(value?0:bridgeRecall);
  };
  $('negative').onclick=()=>coupling(-1);
  $('zero').onclick=()=>coupling(0);
  $('positive').onclick=()=>coupling(1);
  $('bridgeCanvas').onclick=ev=>{
    const box=$('bridgeCanvas').getBoundingClientRect();
    const onLeft=ev.clientX-box.left<box.width/2;
    const deltas=bridgePoints[onLeft?0:1].map(([x,y])=>Math.hypot(ev.clientX-box.left-x,ev.clientY-box.top-y));
    const index=deltas.indexOf(min(...deltas));
    if(min(...deltas)>box.width*.26/(+$('bridgeL').value))return;
    if(onLeft)startNode=index;else endNode=index;
    drawBridge();
  };
  $('bridgeCanvas').onkeydown=ev=>{
    const n=Number($('bridgeL').value)**2;
    if(['ArrowLeft','ArrowRight'].includes(ev.key))startNode=(startNode+(ev.key==='ArrowLeft'?-1:1)+n)%n;
    else if(['ArrowUp','ArrowDown'].includes(ev.key))endNode=(endNode+(ev.key==='ArrowUp'?-1:1)+n)%n;
    else return;
    ev.preventDefault();drawBridge();
  };
}
