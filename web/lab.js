'use strict';
const $=s=>document.getElementById(s);
const set=(k,v)=>{$(k).textContent=v;};
let reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
let world,playing=!reduced,mode='spins',tool='pin',prediction=[],hover=-1,heat=0,marker=-1,section='cover';
const Tc=[0,0,2.2691853142,4.512,6.68];
const spinLegend=$('leftLegend').innerHTML;
function blend(color,other,t){
  let x=parseInt(color.slice(1),16),y=parseInt(other.slice(1),16),result=[];
  for(let sh of [16,8,0])result.push(Math.round(((x>>sh)&255)*(1-t)+((y>>sh)&255)*t));
  return 'rgb('+result.join(',')+')';
}
function canvas(name){
  const el=$(name),r=el.getBoundingClientRect(),scale=min(3,window.devicePixelRatio||1);
  let w=r.width,h=r.height;
  if(!w||!h)return [el.getContext('2d'),0,0];
  if(el.width!==Math.round(w*scale)||el.height!==Math.round(h*scale)){
    el.width=Math.round(w*scale);el.height=Math.round(h*scale);
  }
  const ctx=el.getContext('2d');
  ctx.setTransform(scale,0,0,scale,0,0);ctx.clearRect(0,0,w,h);
  return [ctx,w,h];
}
function circle(c,x,y,r,fill,stroke,line=1){
  c.beginPath();c.arc(x,y,r,0,Math.PI*2);
  if(fill){c.fillStyle=fill;c.fill();}
  if(stroke){c.lineWidth=line;c.strokeStyle=stroke;c.stroke();}
}
function path(c,pts,color,width=1){
  c.strokeStyle=color;c.lineWidth=width;c.beginPath();
  pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();
}
function label(c,text,x,y,color='#63615b',align='center',font='11px Menlo,monospace'){
  c.fillStyle=color;c.font=font;c.textAlign=align;c.textBaseline='middle';c.fillText(text,x,y);
}
function press(id,chosen){
  $(id).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===chosen)));
}
function range(el){el.style.setProperty('--progress',((+el.value-el.min)/(el.max-el.min)*100)+'%');}
function sliceBase(){return +$('slice').value*world.L**2;}
function coords(index){
  let pieces=[];
  for(let i=0;i<world.d;i++){
    pieces.unshift(index%world.L);index=Math.floor(index/world.L);
  }
  return '('+pieces.join(', ')+')';
}
function layout(w,h){
  const side=min(w,h)*.90,cell=side/world.L;
  return {cell,x0:(w-side+cell)/2,y0:(h-side+cell)/2};
}
const heatPlates = new WeakMap();
function bakeTone(el, field, base, side, stamp){
  let cached=heatPlates.get(el);
  if(cached&&cached.stamp===stamp&&cached.base===base&&cached.field===field)return cached.texture;
  const texture=cached?.texture||document.createElement('canvas');
  const pixels=el.clientWidth>315?432:240;
  if(texture.width!==pixels){texture.width=pixels;texture.height=pixels;}
  const pen=texture.getContext('2d'),img=pen.createImageData(pixels,pixels);
  const scale=side/pixels;
  const palette=[[244,242,233],[237,212,183],[248,161,119],[239,94,49],[184,38,15]];
  const map=new Uint8Array(3*1025);
  for(let i=0;i<1025;i++){
    const z=i/256,s=min(3,Math.floor(z));
    for(let j=0;j<3;j++)map[3*i+j]=Math.round(palette[s][j]+(palette[s+1][j]-palette[s][j])*(z-s));
  }
  const isEst=field===world.hits;
  const divide=isEst?world.count:1;
  for(let y=0,p=0;y<pixels;y++){
    const t=(y+.5)*scale-.5,y0=Math.floor(t),fy=t-y0;
    const j=base+((y0+side)%side)*side,l=base+((y0+1)%side)*side;
    for(let x=0;x<pixels;x++,p+=4){
      const r=(x+.5)*scale-.5,x0=Math.floor(r),fx=r-x0;
      const i=(x0+side)%side,k=(x0+1)%side;
      const val=((field[j+i]*(1-fx)+field[j+k]*fx)*(1-fy)+(field[l+i]*(1-fx)+field[l+k]*fx)*fy)/divide;
      const level=min(1024,max(0,Math.round(val*1024)));
      // Fine contour overprint; all pointers and exports address the original sites.
      const gx=((field[j+k]-field[j+i])*(1-fy)+(field[l+k]-field[l+i])*fy)/divide;
      const gy=((field[l+i]-field[j+i])*(1-fx)+(field[l+k]-field[j+k])*fx)/divide;
      const width=scale*Math.sqrt(gx*gx+gy*gy);
      const offset=abs(val*12-Math.round(val*12))/12;
      const factor=val>.04&&width>.00004?1-.22*max(0,1-offset/width):1;
      img.data[p]=map[level*3]*factor;
      img.data[p+1]=map[level*3+1]*factor;
      img.data[p+2]=map[level*3+2]*factor;
      img.data[p+3]=255;
    }
  }
  pen.putImageData(img,0,0);
  heatPlates.set(el,{field,stamp,base,texture});
  return texture;
}
function latticeDraw(name){
  const [c,w,h]=canvas(name);if(!w)return;
  const {cell,x0,y0}=layout(w,h),L=world.L,base=sliceBase();
  const spin=name==='left'&&mode==='spins';
  const pin=world.states[world.source];
  const selected=hover>=0?hover:marker;
  const side=L*cell,edge=x0-cell/2,top=y0-cell/2;
  const cuts=[];
  const dark='#1f1d1b',orange='#dc391c';
  if(!spin){
    const left=name==='left';
    const texture=bakeTone($(name),left?world.hits:prediction,base,L,left?world.count:0);
    c.drawImage(texture,edge,top,side,side);
  }
  c.lineWidth=.75;
  c.strokeStyle='#a39f95';
  const corner=min(11,w*.034);
  for(let a of [-1,1])for(let b of [-1,1]){
    const x=w*.5+a*(side/2+3),y=h*.5+b*(side/2+3);
    path(c,[[x-a*corner,y],[x,y],[x,y-b*corner]],'#5a5953',.8);
  }
  if(spin||tool==='cut'){
    c.beginPath();
    for(let row=0;row<L;row++)for(let col=0;col<L;col++){
      const k=base+row*L+col,x=x0+col*cell,y=y0+row*cell;
      const link=(ix,dx,dy)=>{
        if(world.active[ix]){c.moveTo(x,y);c.lineTo(x+dx,y+dy);}
        else cuts.push([x+dx/2,y+dy/2]);
      };
      if(col<L-1)link((world.d-1)*world.n+k,cell,0);
      if(row<L-1)link((world.d-2)*world.n+k,0,cell);
    }
    c.lineWidth=tool==='cut'?max(.8,cell*.061):max(.45,cell*.018);
    c.strokeStyle=tool==='cut'?'#38372d80':'#2a241d27';c.stroke();
  }
  if(tool==='cut'){
    for(const [x,y] of cuts){
      const a=min(5,cell*.16);
      circle(c,x,y,a+1,'#faf9f5');
      path(c,[[x-a,y-a],[x+a,y+a]],dark,1.15);
      path(c,[[x+a,y-a],[x-a,y+a]],dark,1.15);
    }
  }
  c.lineCap='round';
  for(let row=0;row<L;row++)for(let col=0;col<L;col++){
    const k=base+row*L+col,x=x0+col*cell,y=y0+row*cell;
    const anchor=k===world.source;
    if(spin){
      const s=world.states[k]*pin,ink=s>0?orange:dark;
      const dx=cell*.12*s,dy=cell*.236;
      c.lineWidth=max(1,cell*(tool==='cut'?.09:.135));
      c.strokeStyle=ink;c.beginPath();c.moveTo(x-dx,y+dy);c.lineTo(x+dx,y-dy);c.stroke();
      if(cell>25)circle(c,x+dx,y-dy,max(1,cell*.027),'#f9f2df');
    }else if(cell>7){
      circle(c,x,y,max(.55,min(cell*.035,1.35)),tool==='cut'?dark:'#1806005c');
    }
    if(anchor){
      const r=max(4,cell*.364);
      circle(c,x,y,r,'#f9f8f5',dark,max(1.25,cell*.047));
      circle(c,x,y,r*.51,dark);
    }
    if(k===selected&&!anchor)circle(c,x,y,max(3,cell*.415),null,'#131311',1.25);
  }
}
function render(){
  if(!world)return;
  latticeDraw('left');latticeDraw('right');
  let mae=0;
  for(let i=0;i<world.n;i++)mae+=abs(prediction[i]-world.hits[i]/world.count);
  set('coord',coords(world.source));set('mag',world.mag.toFixed(3));set('mae',(mae/(world.n-1)).toFixed(4));
  set('sampleCount',world.count.toLocaleString('zh-CN')+' 次测量');
  const i=hover>=0?hover:marker;
  set('inspect',i<0?(tool==='cut'?'点击两点间的连线或断口':'移到格点，比较两种响应'):
    coords(i)+'　采样 '+(world.hits[i]/world.count).toFixed(3)+'　预测 '+prediction[i].toFixed(3));
  const [c,w,h]=canvas('spark');
  if(w>0){
    const points=world.history.map((m,i)=>[i*w/max(40,world.history.length-1),h-2-m*(h-4)]);
    path(c,points,'#c5361a',1.7);
  }
}
function solve(){
  const s=$('solver').value;
  const tic=performance.now();
  prediction=s==='scale'?world.scaleNet():world.bp(s==='neural',s==='bp'?64:12);
  const ms=performance.now()-tic;
  $('latency').innerHTML=(ms<.05?'&lt;0.05':ms.toFixed(2))+' <small>ms</small>';
  set('modelTag',{scale:'标度 GNN',neural:'神经 BP',bp:'信念传播'}[s]);
  set('missing','已断开 '+(world.active.length-world.from.length/2)+' 条边');
  set('latticeCount','当前晶格有 '+world.n.toLocaleString('zh-CN')+' 个格点。');
  set('tempText',world.T.toFixed(2));set('dropText',Math.round(world.drop*100)+'%');
  set('hint',tool==='cut'?'点选相邻格点的中点。叉号表示断口。可在当前切面剪断和接回非跨界连接。':
      '周期边界，零外场。临界参照取无断键晶格。'+(world.d>2?'当前显示二维切面，计算覆盖全图。':''));
  set('question',world.d===2?'切到「平均响应」，再把温度从低调到高。观察右图变亮的范围怎样收缩。零外场下，固定点的条件均值等于两点关联。':
      '试试切换不同切面。神经 BP 只看 12 跳以内的邻居，超出范围的格点可能预测为零，即使它和固定点仍然有关联。');
  ['temp','drop'].forEach(id=>range($(id)));render();
}
function updateSlice(){
  $('slices').hidden=world.d===2;
  $('slice').replaceChildren(...Array.from({length:world.L**(world.d-2)},(_,i)=>new Option(world.d===4?'切面 '+Math.floor(i/world.L)+','+(i%world.L):'切面 '+i,i)));
  $('slice').value=String(Math.floor(world.source/world.L**2));
}
function init(dim=2,L=16){
  window.clearTimeout(heat);
  marker=hover=-1;
  const dims={2:[4,8,12,16,24,32,64],3:[4,6,8,12],4:[4,6,8]};
  $('size').replaceChildren(...dims[dim].map(l=>new Option(l+' × '+l+(dim===3?' × '+l:dim===4?' × '+l+' × '+l:''),l)));
  $('size').value=String(L);
  $('solver').options[0].disabled=dim!==2;
  if(dim!==2&&$('solver').value==='scale')$('solver').value='neural';
  $('temp').max=String([0,0,4.6,8,11][dim]);
  set('critical','临界参照 '+Tc[dim].toFixed(3));
  press('dimensions',$('dimensions').querySelector('[data-dim="'+dim+'"]'));
  world=new SpinWorld(L,dim,+$('temp').value,+$('drop').value/100);
  updateSlice();solve();
}
function setT(t){
  clearTimeout(heat);
  $('temp').value=t;
  world.T=+t;world.configure();solve();
}
function updateHeat(){
  world.T=+$('temp').value;
  world.setDrop(+$('drop').value/100);solve();
}
function changePoint(k){
  if(tool==='pin'){
    world.pin(k);
  }else{
    world.active[k]=!world.active[k];world.rebuild();
  }
  solve();
}
function pick(el,ev,doEdit){
  const r=el.getBoundingClientRect(),{x0,y0,cell}=layout(r.width,r.height);
  const x=(ev.clientX-r.left-x0)/cell,y=(ev.clientY-r.top-y0)/cell,L=world.L;
  const a=Math.round(x),b=Math.round(y);
  if(a<0||b<0||a>=L||b>=L)return;
  hover=sliceBase()+a+b*L;
  if(doEdit){
    if(tool==='pin')changePoint(hover);
    else{
      const horizontal=abs(x-a)>abs(y-b);
      const col=horizontal?Math.floor(x):a,row=horizontal?b:Math.floor(y);
      if(col<0||row<0||col>=L-(horizontal?1:0)||row>=L-(horizontal?0:1))return;
      const axis=horizontal?world.d-1:world.d-2;
      changePoint(axis*world.n+sliceBase()+col+row*L);
    }
  }else render();
}
for(const el of [$('left'),$('right')]){
  el.addEventListener('click',ev=>pick(el,ev,true));
  el.addEventListener('pointermove',ev=>{if(ev.pointerType!=='touch')pick(el,ev,false);});
  el.addEventListener('pointerleave',()=>{hover=-1;render();});
  el.addEventListener('blur',()=>{marker=-1;render();});
  el.addEventListener('keydown',ev=>{
    const L=world.L;
    const offsets={ArrowLeft:-1,ArrowRight:1,ArrowDown:L,ArrowUp:-L};
    if(!(ev.key in offsets)&&!['Enter',' '].includes(ev.key))return;
    ev.preventDefault();hover=-1;
    if(marker<0)marker=sliceBase()+world.source%(L*L);
    if(ev.key in offsets){
      marker=sliceBase()+(marker-sliceBase()+L*L+offsets[ev.key])%(L*L);
      render();
    }else changePoint(tool==='cut'?(world.d-1)*world.n+marker:marker);
  });
}
function pauseState(){
  set('pauseText',playing?'暂停演化':'继续演化');
  $('pause').firstElementChild.classList.toggle('play',!playing);
  set('runState',playing?'实时采样':'采样暂停');
  $('runState').classList.toggle('stopped',!playing);
}
$('pause').onclick=()=>{playing=!playing;pauseState();};
$('more').onclick=()=>{
  // A micro-batch keeps a large 4D canvas responsive. Abort on a new configuration.
  let current=world.hits,remaining=512;
  $('more').disabled=true;
  function advance(){
    if(remaining===0||world.hits!==current){
      $('more').disabled=false;set('more','+ 512 次');return;
    }
    const batch=world.n>1024?8:64;
    world.step(batch);remaining-=batch;set('more','余 '+remaining);render();
    requestAnimationFrame(advance);
  }
  advance();
};
$('export').onclick=()=>{
  const {L,d,n,T,seed,source,states,hits,count,active}=world;
  const columns=['node','L','dim','T','graph_seed','source','measurements','solver','spin','fk_hits','predicted'];
  for(let axis=0;axis<d;axis++)columns.push('axis_'+axis);
  const lines=[columns.join(',')];
  for(let i=0;i<n;i++){
    const row=[i,L,d,T,seed,source,count,$('solver').value,states[i]*states[source],hits[i],prediction[i]];
    for(let k=0;k<d;k++)row.push(Number(active[k*n+i]));
    lines.push(row.join(','));
  }
  const url=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download='isinglab_'+d+'d_'+L+'_n'+count+'.csv';
  a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
function display(button){
  mode=button.dataset.mode;press('displayMode',button);
  $('leftLegend').innerHTML=mode==='spins'?spinLegend:$('right').nextElementSibling.innerHTML;
  render();
}
$('reset').onclick=()=>{
  $('temp').value=2.27;$('drop').value=5;$('solver').value='scale';tool='pin';
  press('toolSwitch',$('toolSwitch').firstElementChild);display($('displayMode').firstElementChild);
  init();playing=!reduced;pauseState();
};
$('displayMode').querySelectorAll('button').forEach(b=>b.onclick=()=>display(b));
$('toolSwitch').querySelectorAll('button').forEach(b=>b.onclick=()=>{tool=b.dataset.tool;press('toolSwitch',b);solve();});
$('dimensions').querySelectorAll('button').forEach(b=>b.onclick=()=>{
  const d=+b.dataset.dim;
  if(d===world.d)return;
  $('temp').max=11;$('temp').value=Tc[d].toFixed(2);
  $('solver').value=d===2?'scale':'neural';init(d,[0,0,16,8,4][d]);
});
$('size').onchange=()=>init(world.d,+$('size').value);
$('slice').onchange=()=>{marker=hover=-1;render();};
$('pinSlice').onclick=()=>{updateSlice();render();};
$('solver').onchange=solve;
$('cold').onclick=()=>setT(Tc[world.d]*.65);
$('warm').onclick=()=>setT(Tc[world.d]*1.55);
$('critical').onclick=()=>setT(Tc[world.d]);
$('shuffle').onclick=()=>{world.seed+=337;world.setDrop(world.drop);solve();};
for(const id of ['temp','drop']){
  $(id).oninput=()=>{
    range($(id));set('tempText',(+$('temp').value).toFixed(2));set('dropText',$('drop').value+'%');
    clearTimeout(heat);
    heat=setTimeout(()=>{
      if(id==='temp'){world.T=+$('temp').value;world.configure();solve();}
      else updateHeat();
    },65);
  };
}

const karate=ISING_DATA.karate,TRUE=new Set(karate.true);
let revealed=false;
function getRun(i=+$('netTemp').value){
  return karate.runs[i+'_'+$('netM').value+'_'+$('netAlgo').value];
}
function stats(v){
  const tp=v.edges.filter(x=>TRUE.has(x)).length;
  return {tp,fp:v.edges.length-tp,fn:TRUE.size-tp,F:2*tp/(v.edges.length+TRUE.size)};
}
let focus=-1,points=[],revealRatio=0,tween=null;
function drawGraph(){
  const [c,w,h]=canvas('graph'),run=getRun(),pred=new Set(run.edges);
  const N=karate.xy.length,r=min(11.8,w/36,h/33);
  if(!w)return;
  const nw=min(w-5*r,h*1.64), nh=h-5*r;
  const angle=i=>2*Math.PI*i/N-Math.PI/2;
  points=karate.xy.map(([x,y],i)=>{
    const t=angle(i),s=revealRatio;
    return [w/2+Math.cos(t)*nw*.454*(1-s)+(x-.5)*nw*s,
            h/2+Math.sin(t)*nh*.483*(1-s)+(y-.5)*nh*s];
  });
  if(revealRatio>.35){
    // Prevent a pair of labels at a hub from running into each other on narrow screens.
    for(let pass=0;pass<12;pass++)for(let i=0;i<N;i++)for(let j=0;j<i;j++){
      const dx=points[i][0]-points[j][0],dy=points[i][1]-points[j][1],dd=Math.hypot(dx,dy);
      if(dd<r*2.6&&dd>0){
        const k=(r*2.6-dd)/dd*.5;
        points[i][0]+=dx*k;points[j][0]-=dx*k;points[i][1]+=dy*k;points[j][1]-=dy*k;
      }
    }
  }
  const neighbors=new Set();
  let order=Array.from(new Set([...pred,...(revealed?TRUE:[])]));
  const correct=k=>pred.has(k)&&TRUE.has(k);
  order.sort((a,b)=>Number(correct(a))-Number(correct(b)));
  // Before revealing the true topology, keep the IDs evenly spaced on an ellipse.
  if(revealRatio<.99){
    c.globalAlpha=.6*(1-revealRatio);
    c.strokeStyle='#a8a49a';c.lineWidth=.7;
    c.beginPath();c.ellipse(w/2,h/2,nw*.454,nh*.483,0,0,2*Math.PI);c.stroke();
    c.globalAlpha=1;
  }
  for(const ix of order){
    const [i,j]=karate.all[ix],on=focus<0||i===focus||j===focus;
    if(focus===i)neighbors.add(j);
    if(focus===j)neighbors.add(i);
    const color=!revealed?(on&&focus>=0?'#e33112':'#242420'):correct(ix)?'#1a1a18':pred.has(ix)?'#c43618':'#d84423';
    c.globalAlpha=on?(focus<0?(order.length>150?.23:revealed&&!correct(ix)?.98:.56):.96):.052;
    if(revealed&&!pred.has(ix))c.setLineDash([3,4]);
    const [x1,y1]=points[i],[x2,y2]=points[j];
    const bend=(1-revealRatio)*.78+.058;
    c.beginPath();c.moveTo(x1,y1);
    c.quadraticCurveTo((x1+x2+((w-x1-x2)*bend))*.5,(y1+y2+((h-y1-y2)*bend))*.5,x2,y2);
    c.lineWidth=focus===-1?(revealed&&!correct(ix)?1.75:.94):1.7;
    c.strokeStyle=color;c.stroke();c.setLineDash([]);
  }
  c.globalAlpha=1;
  for(let i=0;i<N;i++){
    const [x,y]=points[i],t=angle(i);
    c.globalAlpha=focus<0||focus===i||neighbors.has(i)?1:.35;
    if(revealRatio>.5){
      circle(c,x,y,r,focus===i?'#e13918':'#f8f8f6',focus===i?'#e13918':'#171714',1.);
      label(c,String(i+1),x,y+.25,focus===i?'white':'#171714','center','500 '+max(8,r*.9)+'px Menlo, monospace');
    }else{
      circle(c,x,y,max(3.1,r*.38),focus===i?'#e73918':'#171715','#f8f8f6',.7);
      const offset=r*1.52;
      label(c,String(i+1).padStart(2,'0'),x+Math.cos(t)*offset,y+Math.sin(t)*offset,focus===i?'#e73918':'#514f48','center','500 '+max(8,r*.9)+'px Menlo, monospace');
    }
  }
  c.globalAlpha=1;
  set('nodeInfo',focus<0?'点选成员，查看相邻的人':'成员 '+(focus+1)+' · 推断邻居 '+run.edges.filter(e=>karate.all[e].includes(focus)).length+' 人');
  set('networkTitle',revealed?'核对关系':'推断的关系');
  set('reveal',revealed?'隐藏真实关系':'揭晓真实关系');
  $('graphLegend').innerHTML=revealed?
  '<span><i class="line"></i>命中</span><span><i class="line extra"></i>误连</span><span><i class="line missing"></i>漏连</span>':'<span>34 名成员　·　真实边已隐藏</span>';
  const s=stats(run);
  set('nEdges',run.edges.length);set('quality',revealed?[s.tp,s.fp,s.fn].join(' / '):'—');
  set('fScore',revealed?s.F.toFixed(3):'—');
  set('responseError',revealed?run.error.toFixed(3):'—');
  set('graphInfo',revealed?'78 条真边　·　AP '+run.ap.toFixed(3):'Zachary, 1977');
  const temp=+$('netTemp').value;
  set('netTempText',karate.temps[temp].toFixed(1));range($('netTemp'));
  set('methodNote',$('netAlgo').value==='prefix'?'前 75% 快照用于排序。留出一段间隔，再用剩余快照选边。假定温度与单位耦合已知。':'将全部快照输入模型。只保留分数不低于 0.5 的边，真实边数未知。');
  const [cc,cw,ch]=canvas('curve');
  if(!revealed){
    for(let i=0;i<4;i++)path(cc,[[0,25+i*33],[cw,25+i*33]],'#d3d2ce',.6);
    label(cc,'揭晓后查看各温度的 F1',cw/2,ch/2,'#626059','center','13px sans-serif');return;
  }
  const curve=karate.temps.map((t,i)=>[17+i*(cw-36)/7,ch-23-(ch-46)*stats(getRun(i)).F]);
  for(const a of [0,.5,1]){
    const y=ch-23-a*(ch-46);path(cc,[[9,y],[cw-10,y]],'#d3d2ce');
  }
  path(cc,curve,'#252521',1.3);
  curve.forEach(([x,y],i)=>{
    circle(cc,x,y,temp===i?5:2.75,temp===i?'#e73918':'#252521');
    label(cc,''+karate.temps[i],x,ch-8,'#575650','center','10px Menlo,monospace');
  });
  label(cc,s.F.toFixed(2),curve[temp][0],curve[temp][1]-13,'#bf3014');
}
function revealGraph(){
  if(tween)cancelAnimationFrame(tween);
  revealed=!revealed;focus=-1;
  const from=revealRatio,to=revealed?1:0;
  if(reduced){revealRatio=to;drawGraph();return;}
  const start=performance.now();
  function animate(ts){
    const u=max(0,min(1,(ts-start)/810)),q=u*u*(3-2*u);
    revealRatio=from+(to-from)*q;drawGraph();
    if(u<1)tween=requestAnimationFrame(animate);
  }
  drawGraph();tween=requestAnimationFrame(animate);
}
$('graph').onclick=ev=>{
  const r=$('graph').getBoundingClientRect();
  const distances=points.map(([x,y])=>Math.hypot(ev.clientX-r.left-x,ev.clientY-r.top-y));
  const index=distances.indexOf(min(...distances));
  focus=distances[index]<19&&focus!==index?index:-1;drawGraph();
};
$('graph').onkeydown=ev=>{
  if(ev.key==='Escape')focus=-1;
  else if(ev.key==='ArrowRight')focus=(focus+1)%34;
  else if(ev.key==='ArrowLeft')focus=(focus+33)%34;
  else return;
  drawGraph();
};
$('reveal').onclick=revealGraph;
for(const k of ['netTemp','netM','netAlgo'])$(k).oninput=drawGraph;
$('curve').onclick=ev=>{
  const box=$('curve').getBoundingClientRect();
  $('netTemp').value=max(0,min(7,Math.round((ev.clientX-box.left-17)*7/(box.width-36))));
  drawGraph();
};
function bars(element,data){
  const peak=max(...data.map(d=>d[1]));
  $(element).className='bars';
  $(element).innerHTML=data.map(([name,v])=>'<div class="bar '+(v===Math.min(...data.map(x=>x[1]))?'best':'')+'"><span>'+name+'</span><i style="width:'+100*v/peak+'%"></i><b>'+v.toFixed(4)+'</b></div>').join('');
}
function phaseChart(mx=-1){

  const [c,w,h]=canvas('phase');
  const k=+$('observable').value,t=ISING_DATA.phase,colors=['#9e9889','#191918','#dd3417'];
  const values=Object.values(t).flat().map(row=>row[k]);
  const top=max(...values)*1.05,low=min(0,...values)*1.05;
  const X=x=>42+(w-57)*(x-1.5)/2.5,Y=y=>h-34-(y-low)*(h-75)/(top-low);
  for(let i=0;i<5;i++){
    let y=low+(top-low)*i/4;
    path(c,[[42,Y(y)],[w-10,Y(y)]],'#dad9d2');
    label(c,y.toFixed(top>3?1:2),34,Y(y),'#637273','right');
  }
  for(const x of [1.5,2,2.5,3,3.5,4])label(c,x.toFixed(1),X(x),h-16);
  c.setLineDash([4,4]);path(c,[[X(Tc[2]),Y(0)],[X(Tc[2]),Y(top)]],'#b2aea4');c.setLineDash([]);
  let j=-1;
  if(mx>=0){
    const xs=t[8].map(row=>abs(X(row[0])-mx));j=xs.indexOf(min(...xs));
    const x=X(t[8][j][0]);path(c,[[x,Y(0)],[x,Y(top)]],'#34332c',1);
  }
  for(const [i,L] of [8,16,32].entries()){
    const points=t[L].map(row=>[X(row[0]),Y(row[k])]);
    path(c,points,colors[i],2);
    points.forEach(([x,y],ix)=>circle(c,x,y,ix===j?5:2.5,colors[i],'#fff',1));
    const x=8+i*(w-12)/3;
    label(c,'L='+L+(j<0?'':' '+t[L][j][k].toFixed(3)),x,10,colors[i],'left','11px Menlo,monospace');
  }
  if(j>=0)label(c,'T = '+t[8][j][0].toFixed(3),w/2,28,'#34332c');
}
function archive(){

  phaseChart();
  const s=ISING_DATA.study;
  bars('controlsChart',[['普通 GNN',s.base_plain_fixed],['未训练标度先验',s.prior],['距离 + GNN',s.distance],
        ['标度 + 全图统计',s.scale_global],['标度 + 端点度数',s.degree],['标度 + 消息传递',s.scale]]);
  const d=ISING_DATA.dimension[$('dimStudy').value];
  bars('dimChart',[['二维训练 · 12 层',d.base_recurrent_fixed],['三维微调 · 12 层',d.tuned_recurrent_fixed],
    ['混合训练 · 12 层',d.mixed_recurrent_fixed],['二维训练 · 扩展',d.base_recurrent_extended],
    ['三维微调 · 扩展',d.tuned_recurrent_extended],['混合训练 · 扩展',d.mixed_recurrent_extended]]);
  const models={majority:'多数票',history:'历史偏好',low_rank:'低秩',logistic:'逻辑回归',Ising_L1:'稀疏 Ising',GNN_graph_PL:'GNN 选边'};
  $('voteTable').innerHTML='<tr><th>模型</th><th>准确率</th><th>对数损失</th></tr>'+
    Object.entries(models).map(([key,title])=>'<tr><td>'+title+'</td><td>'+(ISING_DATA.vote.accuracy[key]*100).toFixed(2)+'%</td><td>'+ISING_DATA.vote.nll[key].toFixed(4)+'</td></tr>').join('');
  const [ctx,w,h]=canvas('votesHeat'),v=ISING_DATA.voteGraph,N=v.length;
  for(let i=0;i<N;i++)for(let j=0;j<N;j++){
    ctx.fillStyle=blend('#f1efe9',v[i][j]>0?'#de3b16':'#181819',min(1,abs(v[i][j])*7));
    ctx.fillRect(i*w/N,j*h/N,Math.ceil(w/N),Math.ceil(h/N));
  }
}
$('phase').onpointermove=ev=>phaseChart(ev.clientX-$('phase').getBoundingClientRect().left);
$('phase').onpointerleave=()=>phaseChart();
$('observable').onchange=()=>phaseChart();
$('dimStudy').onchange=archive;
$('guideBtn').onclick=()=>$('guide').showModal();
$('closeGuide').onclick=()=>$('guide').close();
const articles=[...document.querySelectorAll('main>.page')];
let samplingVisible=false;
function detectChapter(){
  const threshold=innerHeight*.35;
  let current='cover';
  for(const chapter of articles)if(chapter.getBoundingClientRect().top<threshold)current=chapter.id;
  if(window.scrollY>0&&innerHeight+window.scrollY>=document.documentElement.scrollHeight-1)current='archive';
  if(section!==current){
    section=current;
    document.querySelectorAll('nav a').forEach(a=>{
      const selected=a.hash==='#'+section;
      a.classList.toggle('current',selected);
      if(selected)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');
    });
  }
  document.querySelector('.mast').classList.toggle('reading',current!=='cover');
}
function repaint(){render();drawGraph();drawBridge();archive();detectChapter();}
init();bridgeEvents();pauseState();repaint();
motionPreference.addEventListener('change',event=>{
  reduced=event.matches;
  if(reduced){
    playing=false;pauseState();
    if(tween)cancelAnimationFrame(tween);
    revealRatio=revealed?1:0;drawGraph();
  }
});
const spinObserver=new IntersectionObserver(entries=>{samplingVisible=entries[0].isIntersecting;});
spinObserver.observe($('left'));
let scrolling=false;
window.addEventListener('scroll',()=>{
  if(!scrolling){
    scrolling=true;
    requestAnimationFrame(()=>{scrolling=false;detectChapter();});
  }
},{passive:true});
function jumpToSection(id,instant=false){
  const dest=$(id);
  if(dest)dest.scrollIntoView({behavior:instant||reduced?'instant':'smooth',block:'start'});
}
for(const a of document.querySelectorAll('a[href^="#"]')){
  a.addEventListener('click',ev=>{
    if(ev.ctrlKey||ev.metaKey||ev.shiftKey||ev.altKey)return;
    ev.preventDefault();
    const id=a.getAttribute("href").slice(1);
    if(window.self===window.top&&location.hash!=='#'+id)history.pushState(null,'','#'+id);
    jumpToSection(id);
  });
}
window.addEventListener('hashchange',()=>jumpToSection(location.hash.slice(1)));
window.addEventListener('pageshow',()=>{if(location.hash&&$(location.hash.slice(1)))jumpToSection(location.hash.slice(1),true);});
window.addEventListener('resize',repaint);
if(document.fonts)document.fonts.ready.then(repaint);
document.getElementById('guide').addEventListener('click',event=>{
  const box=event.currentTarget.getBoundingClientRect();
  if(event.clientX<box.left||event.clientY<box.top)event.currentTarget.close();
});
$('coverT').addEventListener('change',()=>{if(world.d!==2)init();setT(+$('coverT').value);});
setInterval(()=>{
  if(playing&&!document.hidden&&samplingVisible&&!$('guide').open){
    world.step(world.n>=1024?5:10);render();
  }
},145);
