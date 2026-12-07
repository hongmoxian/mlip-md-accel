#include <array>
#include <vector>
#include <new>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdint>

using Vec = std::array<double,3>;
using IVec = std::array<int,3>;
struct Pair {int i,j; IVec image; Vec shift;};
struct State {std::vector<Pair> pairs; std::vector<Vec> reference;};
extern "C" void* pool_new(){return new (std::nothrow) State();}
extern "C" void pool_delete(void* o){delete static_cast<State*>(o);}
static int wrap(int z, int n){int v=z%n;return v<0?v+n:v;}
static double distance2(const double* x,const int i,const int j,const Vec& s){
    double xx=(x[3*j]-x[3*i])+s[0], yy=(x[3*j+1]-x[3*i+1])+s[1], zz=(x[3*j+2]-x[3*i+2])+s[2];
    return xx*xx+yy*yy+zz*zz;
}
extern "C" long pool_prepare(void* v, int n, const double* x,const double* h,const double* inv,double cutoff,double extra) try {
    if (!v) return -1;
    auto& q=*static_cast<State*>(v);
    double d1=0,d2=0,amplitude=0;
    if(int(q.reference.size())==n){
        for(int i=0;i<n;i++){
            double norm2=0;
            for(int k=0;k<3;k++){double dx=(x[3*i+k]-q.reference[i][k]);norm2+=dx*dx;amplitude=std::max(amplitude,std::abs(x[3*i+k]));}
            const double d=std::sqrt(norm2);if(d>d1){d2=d1;d1=d;}else if(d>d2){d2=d;}
        }
        if(d1+d2+128*std::numeric_limits<double>::epsilon()*(1.0+cutoff+extra+amplitude)<extra)
            return long(q.pairs.size());
    }
    const double radius=cutoff+extra;
    // Fractional extent of a Cartesian sphere in the three reciprocal directions.
    IVec nb{},span{};
    Vec fracspan{};
    for(int a=0;a<3;a++){
        double norm=0;for(int b=0;b<3;b++)norm+=inv[3*b+a]*inv[3*b+a];
        fracspan[a]=radius*std::sqrt(norm);
        if(!(fracspan[a]>0)||fracspan[a]>4096)return -1;
        nb[a]=std::max(1,int(std::min(1000000.,std::floor(1.0/fracspan[a]))));
    }
    while(double(nb[0])*nb[1]*nb[2]>std::max(64.,8.*n)){
        int a=std::max_element(nb.begin(),nb.end())-nb.begin();nb[a]=std::max(1,nb[a]/2);
    }
    for(int a=0;a<3;a++)span[a]=std::max(1,int(std::ceil(fracspan[a]*nb[a]+2e-14)));
    auto binid=[&](int a,int b,int c){return (a*nb[1]+b)*nb[2]+c;};
    std::vector<int> head(nb[0]*nb[1]*nb[2],-1),next(n);
    std::vector<IVec> image(n),bin(n);
    for(int i=0;i<n;i++){
        for(int a=0;a<3;a++){
            double s=x[3*i]*inv[a]+x[3*i+1]*inv[3+a]+x[3*i+2]*inv[6+a];
            if(!std::isfinite(s)||std::abs(s)>500000000)return -1;
            image[i][a]=int(std::floor(s));bin[i][a]=std::min(nb[a]-1,int((s-image[i][a])*nb[a]));
        }
        int k=binid(bin[i][0],bin[i][1],bin[i][2]);next[i]=head[k];head[k]=i;
    }
    q.pairs.clear();q.reference.resize(n);
    for(int i=0;i<n;i++)for(int a=0;a<3;a++)q.reference[i][a]=x[3*i+a];
    for(int i=0;i<n;i++){
        for(int a=-span[0];a<=span[0];a++)for(int b=-span[1];b<=span[1];b++)for(int c=-span[2];c<=span[2];c++){
            IVec raw={bin[i][0]+a,bin[i][1]+b,bin[i][2]+c};
            IVec w={wrap(raw[0],nb[0]),wrap(raw[1],nb[1]),wrap(raw[2],nb[2])};
            IVec rel={(raw[0]-w[0])/nb[0],(raw[1]-w[1])/nb[1],(raw[2]-w[2])/nb[2]};
            for(int j=head[binid(w[0],w[1],w[2])];j>=0;j=next[j]){
                if(j<i)continue;
                IVec s={rel[0]+image[i][0]-image[j][0],rel[1]+image[i][1]-image[j][1],rel[2]+image[i][2]-image[j][2]};
                if(i==j && !(s>IVec{0,0,0}))continue;
                Vec t{};for(int m=0;m<3;m++)t[m]=s[0]*h[m]+s[1]*h[m+3]+s[2]*h[m+6];
                if(distance2(x,i,j,t)<radius*radius)q.pairs.push_back({i,j,s,t});
            }
        }
    }
    return long(q.pairs.size());
} catch (const std::bad_alloc&) {
    return -1;
}
extern "C" long pool_emit(void* v,const double* x,double r,int64_t* ij,double* shift,int64_t* unit,long cap){
    long e=0;auto& q=*static_cast<State*>(v);
    for(const auto& p:q.pairs){
        if(distance2(x,p.i,p.j,p.shift)>=r*r)continue;
        ij[e]=p.i;ij[cap+e]=p.j;ij[e+1]=p.j;ij[cap+e+1]=p.i;
        for(int a=0;a<3;a++){
            shift[3*e+a]=p.shift[a];shift[3*(e+1)+a]=-p.shift[a];
            unit[3*e+a]=p.image[a];unit[3*(e+1)+a]=-p.image[a];
        }
        e+=2;
    }
    return e;
}
