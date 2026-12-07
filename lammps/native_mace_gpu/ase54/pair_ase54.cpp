#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "pair.h"
#include "utils.h"
#include "update.h"
#include <Python.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>
#include <string>

using namespace LAMMPS_NS;
using Vec=std::array<double,3>;
using Mat=std::array<double,9>;
struct ImageEdge { int sender; std::array<int,3> image; };
struct Descriptor { double cutoff; int64_t ns; cudaGraphExec_t graph; double* geometry; int* meta; double* result; };
extern "C" int covered(size_t,const double*,const double*,double,double,double);

static void gpu(cudaError_t e) {
  if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<typename T> class Pinned {
 public:
  T* p=nullptr;
  ~Pinned(){ if(p) cudaFreeHost(p); }
  void resize(size_t count) {
    T* next=nullptr;
    gpu(cudaMallocHost(reinterpret_cast<void**>(&next),count*sizeof(T)));
    if(p) gpu(cudaFreeHost(p));
    p=next;
  }
};
static Vec transform(const double* x,const Mat& m) {
  return {x[0]*m[0]+x[1]*m[3]+x[2]*m[6],
          x[0]*m[1]+x[1]*m[4]+x[2]*m[7],x[0]*m[2]+x[1]*m[5]+x[2]*m[8]};
}
static double norm2(const Vec& v){return v[0]*v[0]+v[1]*v[1]+v[2]*v[2];}
class ASE54 : public Pair {
  Descriptor b{};
  int n=0;
  int64_t cap=0,captures=0,macro_builds=0,calls=0;
  double outer_skin=0.65;
  int macro_cap=0,width=0;
  bool configured=false;
  std::string model, symbols;
  Pinned<double> coords,output;
  Pinned<int> topology;
  std::vector<int> types,species,seen;
  std::vector<Vec> macro_fractional;
  Mat macro_cell{},macro_inv{};
  std::vector<double> macro_ref;
  std::vector<std::vector<ImageEdge>> macro;
  cudaStream_t stream=nullptr;

  template<typename... Args> void python(const char* name,const char* fmt,Args... args) {
    if(!Py_IsInitialized()) Py_Initialize();
    auto gil=PyGILState_Ensure();
    auto module=PyImport_ImportModule("ase54_graph");
    auto func=module?PyObject_GetAttrString(module,name):nullptr;
    auto ret=func?PyObject_CallFunction(func,fmt,args...):nullptr;
    bool ok=ret!=nullptr;
    if(!ok) PyErr_Print();
    Py_XDECREF(ret); Py_XDECREF(func); Py_XDECREF(module);
    PyGILState_Release(gil);
    if(!ok) error->all(FLERR,"ase54 Python operation failed: {}",name);
  }
  static unsigned long long addr(const void* p){return reinterpret_cast<uintptr_t>(p);}
  Mat cell() const {
    const auto h=domain->h;
    return {h[0],0,0,h[5],h[1],0,h[4],h[3],h[2]};
  }
  Mat inverse() const {
    const auto h=domain->h_inv;
    return {h[0],0,0,h[5],h[1],0,h[4],h[3],h[2]};
  }
  void gather(const Mat& h,bool starting) {
    if(atom->nlocal!=n || atom->natoms!=n) error->all(FLERR,"ase54 atom count changed");
    std::fill(seen.begin(),seen.end(),0);
    for(int i=0;i<n;++i) {
      auto t=atom->tag[i]-1;
      if(t<0 || t>=n || seen[t]++) error->all(FLERR,"ase54 needs unique dense atom IDs");
      if(starting) types[t]=atom->type[i];
      if(types[t]!=atom->type[i]) error->all(FLERR,"ase54 atom species changed");
      for(int k=0;k<3;++k){
        double x=atom->x[i][k];
        if(!std::isfinite(x)) error->all(FLERR,"ase54 nonfinite coordinates");
        coords.p[3*t+k]=x;
      }
    }
    std::copy(h.begin(),h.end(),coords.p+3*n);
  }
  bool valid(const Mat& h,const Mat& inv,const Mat& old,const Mat& old_inv,
             const std::vector<double>& original,const std::vector<Vec>& frac,double buffer) const {
    if(original.empty()) return false;
    double reciprocal=0;
    for(int k=0;k<3;++k)
      reciprocal=std::max(reciprocal,inv[k]*inv[k]+inv[k+3]*inv[k+3]+inv[k+6]*inv[k+6]);
    double half_height=0.5/std::sqrt(reciprocal);
    if(h==old) return covered(n,coords.p,original.data(),b.cutoff,buffer,half_height);
    // Lower bound on the smallest singular value of H_ref^-1 H.
    Mat dh; for(int k=0;k<9;++k) dh[k]=h[k]-old[k];
    double strain2=0;
    for(int k=0;k<3;++k) strain2+=norm2(transform(old_inv.data()+3*k,dh));
    double first=0,second=0,scale=1;
    for(int i=0;i<n;++i){
      Vec aff=transform(frac[i].data(),h),d;
      for(int k=0;k<3;++k){d[k]=coords.p[3*i+k]-aff[k];scale=std::max(scale,std::abs(coords.p[3*i+k])+std::abs(aff[k]));}
      double dd=norm2(d);
      if(dd>=first){second=first;first=dd;}else second=std::max(second,dd);
    }
    double guard=256*std::numeric_limits<double>::epsilon()*(scale+b.cutoff+buffer)
                 *(1+std::sqrt(reciprocal)*(*std::max_element(h.begin(),h.end())));
    return std::sqrt(first)+guard<half_height &&
      (1-std::sqrt(strain2))*(b.cutoff+buffer)-std::sqrt(first)-std::sqrt(second)>b.cutoff+guard;
  }
  void remember(const Mat& h,const Mat& inv,Mat& old,Mat& old_inv,
                std::vector<double>& x,std::vector<Vec>& frac) {
    old=h;old_inv=inv;
    x.assign(coords.p,coords.p+3*n);frac.resize(n);
    for(int i=0;i<n;++i) frac[i]=transform(coords.p+3*i,inv);
  }

  void build_macro(const Mat& h,const Mat& inv) {
    if(list->inum != n) error->all(FLERR,"ase54 candidate list misses owned atoms");
    for(auto& row:macro) row.clear();
    const double r2=std::pow(b.cutoff+outer_skin,2);
    for(int ii=0;ii<list->inum;++ii) {
      int i=list->ilist[ii],r=atom->tag[i]-1;
      for(int jj=0;jj<list->numneigh[i];++jj){
        int j=list->firstneigh[i][jj]&NEIGHMASK,s=atom->tag[j]-1;
        if(s<0 || s>=n) error->all(FLERR,"ase54 invalid neighbor tag");
        Vec d,shift;
        for(int k=0;k<3;++k){d[k]=atom->x[i][k]-atom->x[j][k];shift[k]=coords.p[3*s+k]-atom->x[j][k];}
        if(norm2(d)>=r2) continue;
        Vec unit=transform(shift.data(),inv);
        ImageEdge edge{s,{int(std::llround(unit[0])),int(std::llround(unit[1])),int(std::llround(unit[2]))}};
        macro[r*b.ns+species[s]].push_back(edge);
      }
    }
    remember(h,inv,macro_cell,macro_inv,macro_ref,macro_fractional);
    ++macro_builds;
  }
  size_t meta_size() const {return size_t(4)*macro_cap+macro.size()+1;}
  bool pack_macro(const Mat& h,int& active) {
    size_t total=0,longest=1;
    for(const auto& row:macro){total+=row.size(); longest=std::max(longest,row.size());}
    if(total>size_t(std::numeric_limits<int>::max()/5)) error->all(FLERR,"ase54 candidate list is too large");
    bool resized=!macro_cap || total>size_t(macro_cap) || longest>size_t(width);
    if(resized) {
      macro_cap=std::max(macro_cap,int(total+std::max<size_t>(128,total/4)));
      width=1;while(size_t(width)<longest)width*=2;
      topology.resize(meta_size());
    }
    auto src=topology.p,u0=src+macro_cap,u1=u0+macro_cap,u2=u1+macro_cap,off=u2+macro_cap;
    int j=0;active=0;
    for(size_t g=0;g<macro.size();++g) {
      off[g]=j;
      const double* xr=coords.p+3*(g/b.ns);
      for(const auto& e:macro[g]){
        src[j]=e.sender;u0[j]=e.image[0];u1[j]=e.image[1];u2[j]=e.image[2];
        if(!b.graph){
          const double *xs=coords.p+3*e.sender;
          Vec d{xr[0]-xs[0]+u0[j]*h[0]+u1[j]*h[3]+u2[j]*h[6],
                xr[1]-xs[1]+u1[j]*h[4]+u2[j]*h[7],xr[2]-xs[2]+u2[j]*h[8]};
          active+=norm2(d)<(b.cutoff+1.e-12)*(b.cutoff+1.e-12);
        }
        ++j;
      }
    }
    off[macro.size()]=j;
    return resized;
  }
  void capture(){
    python("capture","KiiiiKK",addr(&b),n,int(cap),macro_cap,width,addr(coords.p),addr(topology.p));
    ++captures;
  }
  void evaluate() {
    gpu(cudaMemcpyAsync(b.geometry,coords.p,(3*n+9)*sizeof(double),cudaMemcpyHostToDevice,stream));
    gpu(cudaGraphLaunch(b.graph,stream));
    gpu(cudaMemcpyAsync(output.p,b.result,(3*n+8)*sizeof(double),cudaMemcpyDeviceToHost,stream));
    gpu(cudaStreamSynchronize(stream));
  }
 public:
  ASE54(LAMMPS* l):Pair(l) {
    manybody_flag=1;one_coeff=1;single_enable=0;restartinfo=0;no_virial_fdotr_compute=1;
  }
  ~ASE54() override {
    if(configured && Py_IsInitialized()) {
      // During unwinding, preserve the original LAMMPS exception.
      try { python("release","K",addr(&b)); }
      catch (const std::exception& e) { std::fprintf(stderr,"ase54 cleanup: %s\n",e.what()); }
    }
    if(stream) cudaStreamDestroy(stream);
    if(allocated){memory->destroy(setflag);memory->destroy(cutsq);}
    if(calls) utils::logmesg(lmp,"ASE54 calls {} captures {} outer_updates {} capacity {}\n",
                             calls,captures,macro_builds,cap);
  }
  void settings(int argc,char** argv) override {
    if(argc>1) error->all(FLERR,"ase54 accepts optional neighbor skin");
    if(argc) outer_skin=utils::numeric(FLERR,argv[0],false,lmp);
    if(!(outer_skin>0 && std::isfinite(outer_skin))) error->all(FLERR,"ase54 skin must be finite and positive");
  }
  void coeff(int argc,char** argv) override {
    if(configured || argc!=3+atom->ntypes || std::string(argv[0])!="*" || std::string(argv[1])!="*")
      error->all(FLERR,"ase54 expects pair_coeff * * checkpoint element1 ...");
    if(comm->nprocs!=1 || !atom->tag_enable || !domain->xperiodic || !domain->yperiodic || !domain->zperiodic ||
       atom->natoms<1 || atom->natoms>std::numeric_limits<int>::max()/3 || atom->natoms!=atom->nlocal)
      error->all(FLERR,"ase54 needs a fully periodic single-rank system with dense IDs");
    n=atom->nlocal;model=argv[2];
    for(int k=3;k<argc;++k){if(k>3) symbols+=" ";symbols+=argv[k];}
    seen.resize(n);types.resize(n);species.resize(n);
    coords.resize(3*n+9);output.resize(3*n+8);gather(cell(),true);
    python("configure","KssiKKK",addr(&b),model.c_str(),symbols.c_str(),n,addr(coords.p),addr(types.data()),addr(species.data()));
    configured=true;
    macro.resize(n*b.ns);
    gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    allocated=1;int k=atom->ntypes+1;
    memory->create(setflag,k,k,"ase54:setflag");memory->create(cutsq,k,k,"ase54:cutsq");
    for(int i=1;i<k;++i) for(int j=i;j<k;++j) setflag[i][j]=1;
  }
  void init_style() override {
    if (domain->dimension != 3 || std::string(update->unit_style) != "metal")
      error->all(FLERR,"ase54 requires a three-dimensional cell and metal units");
    const bool has_exclusions = neighbor->nex_type || neighbor->nex_group || neighbor->nex_mol;
    if (atom->molecular != Atom::ATOMIC || has_exclusions || neighbor->includegroup)
      error->all(FLERR,"ase54 needs an atomic system and a full, unexcluded neighbor list");
    neighbor->add_request(this,NeighConst::REQ_FULL);
  }
  double init_one(int,int) override {return b.cutoff+outer_skin;}
  void compute(int eflag,int vflag) override {
    ev_init(eflag,vflag);
    if(eflag_atom || vflag_atom) error->all(FLERR,"ase54 supports global energy and virial only");
    const Mat h=cell(),inv=inverse();
    gather(h,false);
    if(!valid(h,inv,macro_cell,macro_inv,macro_ref,macro_fractional,outer_skin)){
      build_macro(h,inv);
      int active=0;
      bool resized=pack_macro(h,active);
      if(!b.graph) cap=std::max<int64_t>(32,((int64_t(active)+31)/32)*32);
      if(resized || !b.graph) capture();
      else gpu(cudaMemcpyAsync(b.meta,topology.p,meta_size()*sizeof(int),cudaMemcpyHostToDevice,stream));
    }
    evaluate();
    int needed=int(output.p[7+3*n]);
    if(needed>cap) {
      // No partial result has been consumed. Grow and replay at the same geometry.
      int64_t wanted=int64_t(needed)+std::max(32,needed/48);
      cap=((wanted+31)/32)*32;
      capture();
      evaluate();
      if(output.p[7+3*n]!=needed) error->all(FLERR,"ase54 edge count changed during replay");
    }
    if(eflag_global)eng_vdwl+=output.p[0];
    if(vflag_global)for(int k=0;k<6;++k)virial[k]+=output.p[k+1];
    for(int i=0;i<n;++i){
      const auto t=atom->tag[i]-1;
      for(int k=0;k<3;++k)atom->f[i][k]+=output.p[7+3*t+k];
    }
    ++calls;
  }
};
void register_ase54(){Force::pair_styles().set_plugin("ase54",[](LAMMPS* l)->Pair*{return new ASE54(l);});}
