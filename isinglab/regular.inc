/* Specialise NeuralBP to 4-regular, homogeneous J=1, zero field.
 * Every proposal uses the same exterior and order when scoring old and new.
 * table = corrected tanh(K), indexed by number of known neighbours on each end.
 */
extern "C" void regular(int n,const int *nbr,double k,int width,int depth,const double *table,
 int samples,int warm,int b,int ar,uint64_t seed,int8_t *out,double *info,
 const int8_t *forced,const int *seq,double local){
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0,1);
    std::uniform_int_distribution<int> site(0,n-1);
    std::vector<int8_t> s(n),candidate(n);
    std::vector<int> order(n),rev(4*n),known(n),index(n);
    std::vector<double> u(4*n),tmp(4*n),w(4*n),base(n),total(n),prob(n);
    for(int i=0;i<n;i++){
        s[i]=U(rng)<.5?1:-1;
        for(int j=i*4;j<i*4+4;j++){
            int z=nbr[j];
            for(int a=z*4;a<z*4+4;a++) if(nbr[a]==i) rev[j]=a;
        }
    }
    auto field=[&](int i,const std::vector<int8_t>& state){
        int val=0;
        for(int e=4*i;e<4*i+4;e++) val+=state[nbr[e]];
        return val;
    };
    auto evaluate=[&](const std::vector<int8_t>& state,int left,int end){
        // The unknown suffix has graph indices >= left. u[e] is incoming to i.
        for(int a=left;a<b;a++){
            int i=order[a],sum=0,c=0;
            for(int e=i*4;e<i*4+4;e++){
                int j=nbr[e];
                if(index[j]<left){sum+=state[j]; c++;}
                u[e]=0;
            }
            known[i]=c;
            base[i]=sum*k;
            total[i]=base[i];
        }
        for(int a=left;a<b;a++){
            int i=order[a];
            for(int e=i*4;e<i*4+4;e++) if(index[nbr[e]]>=left)
                w[e]=table[known[nbr[e]]*5+known[i]];
        }
        for(int it=1;it<depth;it++){
            for(int a=left;a<b;a++){
                int i=order[a];
                for(int e=i*4;e<i*4+4;e++){
                    int j=nbr[e];
                    if(index[j]<left) continue;
                    double z=w[e]*std::tanh(total[j]-u[rev[e]]);
                    tmp[e]=std::atanh(std::max(-.99999,std::min(.99999,z)));
                }
            }
            for(int a=left;a<b;a++){
                int i=order[a];
                double f=base[i];
                for(int e=i*4;e<i*4+4;e++) if(index[nbr[e]]>=left) {
                    u[e]=tmp[e];f+=u[e];
                }
                total[i]=f;
            }
        }
        for(int a=left;a<end;a++){
            int i=order[a];
            double f=total[i],scale=1;
            if(known[i]<4){
                double af=k*known[i];
                for(int e=i*4;e<i*4+4;e++) af+=std::abs(u[e]);
                double val=table[25+7*width];
                for(int h=0;h<width;h++){
                    const double *r=table+25+7*h;
                    double v=r[0]+2*k*r[1]+.25*known[i]*r[2]+std::abs(f)*r[3]+af*r[4]+r[5];
                    val+=r[6]*(v/(1+std::exp(-v)));
                }
                scale=std::exp(.9*std::tanh(val));
            }
            prob[i]=std::max(.000001,std::min(.999999,1/(1+std::exp(-2*f*scale))));
        }
    };
    for(int step=0;step<(forced?1:samples+warm);step++){
        if(!forced && U(rng)<local){
            for(int i=0;i<n;i++){
                int v=site(rng);
                s[v]=U(rng)<1/(1+std::exp(-2*k*field(v,s)))?1:-1;
            }
        } else {
            if(forced){
                std::copy(seq,seq+b,order.begin());
                std::copy(forced,forced+n,s.begin());
            } else {
                // Choose connected blocks by randomised BFS, without looking at spins.
                std::fill(index.begin(),index.end(),-1);
                order[0]=site(rng);index[order[0]]=0;
                int last=1;
                for(int a=0;a<last && last<b;a++){
                    int i=order[a],r=site(rng)%4;
                    for(int t=0;t<4 && last<b;t++){
                        int j=nbr[4*i+(t+r)%4];
                        if(index[j]<0){index[j]=last;order[last++]=j;}
                    }
                }
                // Handle disconnected 4-regular graphs as well.
                for(int i=0;last<b && i<n;i++) if(index[i]<0) order[last++]=i;
                if(ar) std::shuffle(order.begin(),order.begin()+b,rng);
            }
            std::fill(index.begin(),index.end(),-1);
            for(int i=0;i<b;i++) index[order[i]]=i;
            candidate=s;
            double q0=0,q1=0,logratio=0;
            for(int a=0;a<b;){
                int end=ar?a+1:b;
                evaluate(s,a,end);
                for(int l=a;l<end;l++){
                    int i=order[l];
                    q0+=std::log(s[i]>0?prob[i]:1-prob[i]);
                }
                if(ar && a>0) evaluate(candidate,a,end);
                for(int l=a;l<end;l++){
                    int i=order[l];
                    int value=forced?forced[n+i]:(U(rng)<prob[i]?1:-1);
                    q1+=std::log(value>0?prob[i]:1-prob[i]);
                    logratio+=k*(value-candidate[i])*field(i,candidate);
                    candidate[i]=value;
                }
                a=end;
            }
            info[0]+=1;
            info[2]=q1;info[3]=q0;info[4]=logratio;
            if(std::log(U(rng))<logratio+q0-q1){
                info[1]+=1;s.swap(candidate);
            }
        }
        if(!forced && step>=warm) std::memcpy(out+(int64_t)(step-warm)*n,s.data(),n);
    }
}
