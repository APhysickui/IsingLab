/* Optional accelerated reference chains. No external libraries. */
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <cstring>

extern "C" void chain(int n, const int *p, const int *nbr, const double *w, const double *h,
  double beta, int mode, int warm, int thin, int num, uint64_t seed, int8_t *s,
  int8_t *out, int source, double *connections, const int* colors, int ncolors, double *work) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(0,1);
    std::uniform_int_distribution<int> site(0,n-1);
    std::vector<int> items(n),marks(n,0),order(n);
    std::iota(order.begin(),order.end(),0);
    std::vector<double> q(p[n]);
    for(int j=0;j<p[n];j++) q[j]=-std::expm1(-2*beta*w[j]);
    int serial=0;
    auto cluster=[&](int root, bool flip){
        ++serial;
        marks[root]=serial;
        items[0]=root;
        int size=1;
        for(int k=0;k<size;k++){
            int i=items[k];
            for(int j=p[i];j<p[i+1];j++){
                int v=nbr[j];
                if(marks[v]!=serial && s[v]==s[i] && unif(rng)<q[j]){
                    marks[v]=serial;
                    items[size++]=v;
                }
            }
        }
        for(int k=0;k<size;k++){
            int v=items[k];
            if(flip) s[v]=-s[v]; else connections[v]+=1;
        }
        return size;
    };
    auto update=[&](int i){
        double field=h[i];
        for(int j=p[i];j<p[i+1];j++) field+=w[j]*s[nbr[j]];
        if(mode==0){
            double de=2*beta*s[i]*field;
            if(de<=0 || unif(rng)<std::exp(-de)) s[i]=-s[i];
        } else s[i]=(unif(rng)<1./(1.+std::exp(-2*beta*field)))?1:-1;
    };
    // Record after a fixed number of updates. A state-dependent number of
    // flips before each measurement would change the stationary law.
    for(int k=0, t=1;t<=warm+thin*num;t++){
        if(mode==2) *work+=cluster(site(rng),true);
        else if(mode==3){
            for(int c=0;c<ncolors;c++)
                for(int i=0;i<n;i++) if(colors[i]==c) update(i);
            *work+=n;
        } else {
            if(mode==0){
                // With replacement, plus a lazy move to break periodicity at zero field.
                for(int i=0;i<n;i++) if(unif(rng)<0.95) update(site(rng));
            } else {
                std::shuffle(order.begin(),order.end(),rng);
                for(auto i:order) update(i);
            }
            *work+=n;
        }
        if(t>warm && (t-warm)%thin==0){
            if(out) std::memcpy(out+(int64_t)k*n,s,n);
            if(source>=0) cluster(source,false);
            ++k;
        }
    }
}
#include "regular.inc"
