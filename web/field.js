// Cover plate. A soft height field formed from the local magnetization of a
// second, unbroken Ising lattice. Its projection is a print, not a data plot.
'use strict';
class FieldPlate {
  constructor(canvas){
    this.canvas=canvas;
    this.ctx=canvas.getContext('2d');

    this.m=72;
    this.sim=new SpinWorld(this.m,2,2.27,0,1776);
    this.noise=rng32(3617118);
    this.color=new Float32Array(this.m*this.m);
    this.work=new Float32Array(this.color.length);
    this.goal=new Float32Array(this.color.length);
    this.theta=0;
    this.angle=0;
    this.pitch=0;
    this.offset=0;
    this.t=0;
    this.pointer=null;
    this.redraw=true;
    this.thermo(2.27);
    this.makeDots();
    this.resize();
    this.events();
  }
  makeDots(){
    // A constant grid indexed in the material's coordinates, so there is no
    // time-dependent glitter. Delicate ink dries into irregular grain at the hem.
    const random=this.noise;
    this.nx=300;this.ny=238;
    const n=this.nx*this.ny;
    this.a=new Float32Array(n*5);

    for(let j=0,l=0;j<this.ny;j++)for(let i=0;i<this.nx;i++,l+=5){
      this.a[l]=i/(this.nx-1)*2-1;
      this.a[l+1]=j/(this.ny-1)*2-1;
      this.a[l+2]=random();
      this.a[l+3]=random()-.5;
      this.a[l+4]=random()-.5;
    }
  }
  thermo(temp){
    this.T=temp;
    const s=this.sim;
    s.T=temp;s.pBond=-Math.expm1(-2/temp);
    for(let i=0;i<10;i++)s.sweep();
    this.compute();
    if(!this.t)this.color.set(this.goal);
    this.redraw=true;
  }
  compute(){
    const s=this.sim,side=this.m,raw=s.states;
    const sign=raw.reduce((a,v)=>a+v,0)<0?-1:1;
    for(let l=0;l<raw.length;l++) this.goal[l]=raw[l]*sign;
    // Periodic separable low-pass filter. Large domains lift the fabric.
    for(let pass=0;pass<4;pass++){
      const src=pass%2?this.work:this.goal, dst=pass%2?this.goal:this.work;
      for(let j=0,l=0;j<side;j++)for(let i=0;i<side;i++,l++){
        const a=pass%2?j:i,k=pass%2?side:1;
        const lft=a===0?l+(side-1)*k:l-k;
        const rgt=a===side-1?l-(side-1)*k:l+k;
        dst[l]=(src[lft]+src[rgt]+2*src[l])*.25;
      }
    }
  }
  resize(){
    const box=this.canvas.getBoundingClientRect();
    this.w=box.width;this.h=box.height;
    this.res=Math.max(1,Math.min(2,window.devicePixelRatio||1,Math.sqrt(2400000/(this.w*this.h))));
    if(this.w>1&&this.h>1){
      this.canvas.width=Math.round(this.w*this.res);
      this.canvas.height=Math.round(this.h*this.res);
      this.image=this.ctx.createImageData(this.canvas.width,this.canvas.height);
      this.bits=new Uint32Array(this.image.data.buffer);
      this.redraw=true;
      this.draw();
    }
  }
  events(){
    const c=this.canvas;
    c.addEventListener('pointerdown',e=>{
      if(e.button!==0)return;
      const rect=c.getBoundingClientRect();
      this.ripple={x:e.clientX-rect.left,y:e.clientY-rect.top,at:this.t};
      this.pointer={x:e.clientX,y:e.clientY,origin:this.angle,bend:this.pitch};
      c.setPointerCapture(e.pointerId);
      c.classList.add('held');
    });
    c.addEventListener('pointermove',e=>{
      const box=c.getBoundingClientRect();
      let px=(e.clientX-box.left)/box.width-.5;
      if(this.pointer){
        this.angle=this.pointer.origin+3.2*(e.clientX-this.pointer.x)/this.w;
        this.pitch=max(-.38,min(.38,this.pointer.bend+(e.clientY-this.pointer.y)/this.h*.8));
        this.redraw=true;
      }else{
        this.offset=px*.19;
      }
    });
    c.addEventListener('lostpointercapture',()=>{this.pointer=null;c.classList.remove('held');});
    c.addEventListener('pointerleave',()=>{this.offset=0;});
    c.addEventListener('keydown',e=>{
      if(!['ArrowLeft','ArrowRight','Home'].includes(e.key))return;
      e.preventDefault();
      this.angle=e.key==='Home'?0:this.angle+(e.key==='ArrowLeft'?-.15:.15);
      if(e.key==='Home')this.pitch=0;
      this.redraw=true;
    });
  }
  tick(now,animate){
    if(!this.w||!this.h)return;
    const delay=this.w<700?48:32;
    if(!this.redraw&&(!animate||now-this.last<delay))return;
    const dt=Math.min(80,now-(this.last||now));
    this.last=now;
    const rate=animate?.14:1;
    this.theta+=(this.angle+(animate?this.offset:0)-this.theta)*(animate?.12:1);
    if(animate){
      this.t+=dt/1000;
      if(this.t>=(this.sweepAt||.65)){
        this.sweepAt=this.t+.56;
        this.sim.sweep();
        this.compute();
      }
    }
    for(let i=0;i<this.color.length;i++)this.color[i]+=(this.goal[i]-this.color[i])*rate;
    this.draw();
    this.redraw=Boolean(abs(this.theta-this.angle)>0.002&&this.pointer);
  }
  draw(){
    const c=this.ctx,W=this.w,H=this.h,nx=this.nx,ny=this.ny,a=this.a;
    if(W<2||H<2)return;
    const {sin,cos,sqrt}=Math;
    const t=this.t,turn=this.theta+sin(t*.19)*.045,ct=cos(turn),st=sin(turn);
    const mobile=matchMedia('(max-width:760px), (max-aspect-ratio:9/10)').matches;
    const center=W*(mobile?.476:.574),base=H*.48,S=mobile?min(W*.495,H*.762):min(W*.406,H*.633),size=S/465,side=this.m;
    const temp=this.T;
    const bristle=max(.04,min(1,(temp-1.3)/2.2));
    const disorder=max(0,min(1,(temp-1.97)/2));
    const bitmap=this.image.data,columns=this.image.width,lines=this.image.height,dpr=this.res;
    this.bits.fill(0xfff6f8f8);
    const cs=this.color;
    const ripple=this.ripple,age=ripple?t-ripple.at:10;
    const strength=age>0&&age<1.5?Math.sin(Math.PI*age/1.5)*(1.5-age):0;
    // Rotate a 2D membrane in object space. Shear and two travelling folds
    // turn a planar spin field into a legible silhouette.
    for(let index=0,l=0;index<nx*ny;index++,l+=5){
      const u=a[l],v=a[l+1];
      const sx=(u+1)*.5*(side-1),sy=(v+1)*.5*(side-1);
      const x0=min(side-2,sx|0),y0=min(side-2,sy|0);
      const i=x0+y0*side,du=sx-x0,dv=sy-y0;
      const mag=(cs[i]*(1-du)+cs[i+1]*du)*(1-dv)+(cs[i+side]*(1-du)+cs[i+side+1]*du)*dv;
      const Xw=u*(.92+.105*cos(v*2.3))+.12*sin(v*3.7+t*.28);
      const Zw=v*.86+.12*sin(3*u-1+t*.23);
      const L=.39*sin(u*3.8-v*1.85-.8+t*.36)+.22*cos(v*3.6+u*1.7+t*.33)
            +.13*sin(6*u+3*v+t*.29)+.035*cos(10*v-u*3.3-t*.21);
      const alt=(.6+.4*bristle)*L+.14*mag+.28*u+.066*v;
      const px=ct*Xw-st*Zw,pz=st*Xw+ct*Zw;
      const seed=a[l+2],edge=max(abs(u),abs(v));
      const cloud=seed>.962,fray=cloud?(seed-.962)*3300:0;
      const jitter=.45+disorder*7+fray*bristle+max(0,edge-.87)*32;
      const lens=1+.095*pz;
      const x=center+S*(px*.92-.34*pz+.09*alt)*lens+size*jitter*a[l+3];
      let y=base+S*(pz*(.435+this.pitch)+px*.08-alt*.74)*lens+size*jitter*a[l+4];
      if(strength){
        const dist=sqrt((x-ripple.x)**2+(y-ripple.y)**2)/S;
        const front=dist-age*.77;
        y+=S*.056*strength*Math.sin(front*33)*Math.exp(-front*front*34);
      }

      // A subpixel ink stamp, accumulated directly into an opaque bitmap.
      // This retains overlapping ink at grazing angles without a 70k-arc path.
      const margin=mobile?1:min(1,max(0,(x/W-.156)/.145));
      const fall=min(1,(1-edge)*8+.12)*margin;
      if(fall<=0)continue;
      const tone=.53+.18*mag+.27*cos(v*4.8+u*3.5+t*.28)+.13*u+.1*a[l+3];
      const red=mag<-.21;
      const wt=(red?.98:.91)*(cloud?.64:.92)*(.55+.45*fall)*margin;
      const rad=max(.24,(.29+.24*seed+.49*tone)*size*(red?1.22:1.)*(.63+.37*fall)*(cloud?.86:1))*dpr;
      const cx=x*dpr-.5,cy=y*dpr-.5,lim=rad+.52;
      if(cx<lim||cy<lim||cx>=columns-lim||cy>=lines-lim)continue;
      const r=red?232:12,g=red?51:12,bl=red?20:13;
      const alpha=wt*min(1,(rad+.05)*1.38);
      for(let yy=Math.ceil(cy-lim);yy<=cy+lim;yy++){
        const yy2=(yy-cy)*(yy-cy);
        for(let xx=Math.ceil(cx-lim);xx<=cx+lim;xx++){
          const distance=(xx-cx)*(xx-cx)+yy2;
          if(distance>lim*lim)continue;
          const v=alpha*min(1,lim-sqrt(distance)),p=(yy*columns+xx)*4;
          bitmap[p]+=(r-bitmap[p])*v;
          bitmap[p+1]+=(g-bitmap[p+1])*v;
          bitmap[p+2]+=(bl-bitmap[p+2])*v;
        }
      }
    }
    c.putImageData(this.image,0,0);
  }
}
