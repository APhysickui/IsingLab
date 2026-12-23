// No network access. 0-based row-major indexing agrees with isinglab.graph.
const {exp,log,tanh,sinh,abs,min,max,pow}=Math;
const softplus=x=>max(0,x)+Math.log1p(exp(-abs(x)));
function dense(weights,key,x,activation='identity') {
  return weights[key+'.weight'].map((r,i)=>{
    let s=weights[key+'.bias'][i];
    for(let j=0;j<r.length;j++) s+=r[j]*x[j];
    return activation==='silu'?s/(1+exp(-s)):activation==='tanh'?tanh(s):s;
  });
}
function rng32(seed){
  let a=seed|0;
  return ()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);
    t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;};
}
class SpinWorld {
  constructor(L=16,d=2,T=2.22,drop=.05,seed=413){
    Object.assign(this,{L,d,T,drop,seed,n:L**d});
    this.source=Math.floor(L/2)*(L+1);
    this.rng=rng32(9271+seed);
    this.states=new Int8Array(this.n);
    this.mark=new Int32Array(this.n);
    this.queue=new Int32Array(this.n);
    this.serial=0;
    this.edges=[];
    for(let axis=d-1;axis>=0;axis--){
      const a=L**axis;
      for(let i=0;i<this.n;i++) this.edges.push([i,Math.floor(i/a)%L===L-1?i-a*(L-1):i+a]);
    }
    this.setDrop(drop);
  }
  setDrop(p){
    this.drop=p;const rand=rng32(this.seed);
    this.active=this.edges.map(()=>rand()>=p);
    this.rebuild();
  }
  rebuild(){
    this.neigh=Array.from({length:this.n},()=>[]);
    this.from=[];this.to=[];
    for(let e=0;e<this.edges.length;e++){
      if(!this.active[e])continue;
      const [a,b]=this.edges[e];
      this.neigh[a].push(b);this.neigh[b].push(a);
      this.from.push(a,b);this.to.push(b,a);
    }
    this.configure();
  }
  distances(){
    const d=new Int32Array(this.n).fill(-1);
    const queue=[this.source];d[this.source]=0;
    for(let k=0;k<queue.length;k++){
      const i=queue[k];
      for(const j of this.neigh[i]) if(d[j]<0){d[j]=d[i]+1;queue.push(j);}
    }
    return d;
  }
  configure(){
    this.pBond=-Math.expm1(-2/this.T);
    this.dist=this.distances();
    for(let i=0;i<this.n;i++) this.states[i]=this.rng()<.5?1:-1;
    this.resetStats();
    // Local heat-bath sweeps decorrelate small clusters, followed by Wolff steps.
    for(let i=0;i<26;i++) this.sweep();
    for(let j=0;j<128;j++) this.cluster(Math.floor(this.rng()*this.n),true);
    this.step(64);
  }
  pin(i){
    this.source=i;this.dist=this.distances();this.resetStats();this.step(64);
  }
  resetStats(){
    this.count=0;this.hits=new Int32Array(this.n);this.history=[];
  }
  sweep(){
    for(let i=0;i<this.n;i++){
      let f=0;
      for(const j of this.neigh[i]) f+=this.states[j];
      this.states[i]=this.rng()<(1+tanh(f/this.T))/2?1:-1;
    }
  }
  cluster(start,flip){
    // One unbiased Wolff update, or an independent FK connectivity measurement.
    if(this.serial>=2147483600){this.mark.fill(0);this.serial=0;}
    const serial=++this.serial;
    const sign=this.states[start];
    this.queue[0]=start;this.mark[start]=serial;
    let size=1;
    for(let k=0;k<size;k++){
      const i=this.queue[k];
      for(const j of this.neigh[i]){
        if(this.mark[j]!==serial&&this.states[j]===sign&&this.rng()<this.pBond){
          this.mark[j]=serial;this.queue[size++]=j;
        }
      }
    }
    for(let k=0;k<size;k++){
      const i=this.queue[k];
      if(flip)this.states[i]*=-1;else this.hits[i]++;
    }
    return size;
  }
  step(steps=4){
    for(let i=0;i<steps;i++){
      this.cluster(Math.floor(this.rng()*this.n),true);
      this.cluster(this.source,false);this.count++;
      if(this.count%16===0)this.sweep();
    }
    let sum=0;
    for(const x of this.states)sum+=x;
    this.mag=abs(sum/this.n);this.history.push(this.mag);
    if(this.history.length>160)this.history.shift();
  }
  scaleNet(){
    if(this.d!==2)throw Error('ScaleNet 只用于二维');
    const P=ISING_DATA.scale;
    const [a,b]=P.thermal.map(softplus);
    const m=this.from.length,K=1/this.T;
    const p=1-m/(4*this.n);
    const eff=K*exp(-p*(a+b*p));
    const logq=4*log(sinh(2*eff));
    const v=logq>=0?-Math.expm1(-logq):logq;
    const deg=this.neigh.map(n=>n.length/4);
    let h=deg.map(x=>dense(P,'node',[x,x*K,x*K/(K+1e-6)],'tanh'));
    for(let k=0;k<3;k++){
      h=this.neigh.map((nb,i)=>{
        const z=new Array(h[i].length).fill(0);
        for(const j of nb)for(let r=0;r<z.length;r++)z[r]+=h[j][r]*K/4;
        return dense(P,'update',h[i].concat(z),'tanh');
      });
    }
    return Array.from(this.dist,(r,i)=>{
      if(r<0)return 0;
      if(r===0)return 1;
      const x=[1/r,r/this.L,tanh(r*v),v,p,K].concat(h[i].map((v,j)=>(v+h[this.source][j])*.5));
      const [u,z]=dense(P,'head.2',dense(P,'head.0',x,'silu'));
      const c=.32*exp(1.65*tanh(u));
      const val=pow(max(1e-24,softplus(r*v/c)*c/r),.25);
      return min(1,max(0,val*(1+.65*tanh(z)*(.25/r+2-deg[i]-deg[this.source]))));
    });
  }
  bp(neural=false,steps=12){
    const P=ISING_DATA.nbp,K=1/this.T,pin=this.source;
    const m=this.from.length;
    const deg=this.neigh.map(x=>x.length/4),known=this.neigh.map(x=>x.includes(pin)?.25:0);
    const w=new Float64Array(m),u=new Float64Array(m);
    const f=new Float64Array(this.n),sum=new Float64Array(this.n);
    for(let i=0;i<m;i++){
      const a=this.from[i],b=this.to[i];
      const x=[K,deg[a],deg[b],2*K*deg[a],2*K*deg[b],known[a],known[b]];
      const g=neural?dense(P,'gate.2',dense(P,'gate.0',x,'silu'))[0]:0;
      w[i]=tanh(K*exp(.8*tanh(g)));
      u[i]=a===pin?K:0;
    }
    const temp=new Float64Array(m);
    for(let r=0;r<steps;r++){
      f.fill(0);
      for(let i=0;i<m;i++) f[this.to[i]]+=u[i];
      if(r===steps-1)break;
      for(let i=0;i<m;i++){
        const z=w[i]*tanh(f[this.from[i]]-u[i^1]);
        temp[i]=this.from[i]===pin?K:Math.atanh(max(-.99999,min(.99999,z)));
      }
      u.set(temp);
    }
    for(let i=0;i<m;i++)sum[this.to[i]]+=abs(u[i]);
    return Array.from(f,(v,i)=>{
      if(i===pin)return 1;
      const x=[deg[i],2*K*deg[i],known[i],abs(v),sum[i]];
      const g=neural&&known[i]!==deg[i]?dense(P,'readout.2',dense(P,'readout.0',x,'silu'))[0]:0;
      return tanh(v*exp(.9*tanh(g)));
    });
  }
}

// 4x4 on a periodic torus. Group configurations by energy once and translate
// the origin to answer a new source in O(16) using lattice symmetry.
let spectrum=null;
function exactFour(T,source){
  if(!spectrum){
    spectrum=new Map();
    for(let mask=0;mask<65536;mask++){
      const spin=i=>((mask>>i)&1)*2-1;
      let e=0;
      for(let i=0;i<16;i++){
        const right=i%4===3?i-3:i+1,down=(i+4)%16;
        e-=spin(i)*(spin(right)+spin(down));
      }
      if(!spectrum.has(e))spectrum.set(e,new Int32Array(16));
      const bin=spectrum.get(e);
      for(let i=0;i<16;i++)bin[i]+=spin(0)*spin(i);
    }
  }
  const a=new Float64Array(16);
  for(const [E,count] of spectrum){
    const w=exp(-(E+32)/T);
    for(let i=0;i<16;i++)a[i]+=w*count[i];
  }
  return Array.from(a,(_,i)=>{
    const dx=(i%4+4-source%4)%4,dy=(Math.floor(i/4)+4-Math.floor(source/4))%4;
    return a[4*dy+dx]/a[0];
  });
}
