"""FP64 scalar/vector MACE convolution, specialized from the installed checkpoint."""
from dataclasses import dataclass
from unittest.mock import patch
from torch.autograd.function import once_differentiable
import cupy as cp
import numpy as np
import torch


@dataclass
class Coupling:
    xoff:int
    xdim:int
    yoff:int
    ydim:int
    ooff:int
    odim:int
    terms:list


def couplings(tp):
    """Recover the exact coefficient convention of the frozen e3nn tensor product."""
    paths=[]
    ii,yy,oo=tp.irreps_in1,tp.irreps_in2,tp.irreps_out
    xs,ys,outs=ii.slices(),yy.slices(),oo.slices()
    assert str(ii)=="128x0e+128x1o" and yy.dim==16 and len(tp.instructions)==10
    for p,ins in enumerate(tp.instructions):
        i,j,k=ins.i_in1,ins.i_in2,ins.i_out
        assert k==p and ins.connection_mode=="uvu" and ins.path_shape==(128,1) and ins.has_weight
        xd,yd,od=ii[i].ir.dim,yy[j].ir.dim,oo[k].ir.dim
        count=xd*yd
        def zeros(dim):return torch.zeros((count,dim),device="cuda",dtype=torch.float64)
        x,y,w=zeros(ii.dim),zeros(yy.dim),zeros(tp.weight_numel)
        row=torch.arange(count,device='cuda')
        x[row,xs[i].start+row//yd]=1.
        y[row,ys[j].start+row%yd]=1.
        w[:,p*128]=1.
        v=tp(x,y,w)[:,outs[k].start:outs[k].start+od].detach().cpu().numpy().reshape(xd,yd,od)
        terms=[(int(a),int(b),int(c),float(v[a,b,c])) for a,b,c in zip(*np.nonzero(v))]
        assert terms
        paths.append(Coupling(xs[i].start,xd,ys[j].start,yd,outs[k].start,od,terms))
    return paths


def add_expr(entries):
    return " + ".join(entries) or "0.0"


def source(paths):
    header="""
    __device__ __forceinline__ double warp_sum(double z){
      for(int off=16;off;off/=2) z+=__shfl_down_sync(0xffffffff,z,off);
      return z;
    }
    """
    fargs="const double* x,const double* y,const double* w,const long long* send,const long long* order,const long long* offsets,double* out"
    bargs="const double* x,const double* y,const double* w,const long long* send,const long long* recv,const double* grad,double* dx,double* dy,double* dw"
    xwidth=512;outwidth=sum(128*p.odim for p in paths);weightwidth=128*len(paths)
    flist=[];blist=[]
    for n,p in enumerate(paths):
        f=[f"case {n}: {{",f"double acc[{p.odim}]={{}};",
           "for(int s=begin+warp;s<end;s+=4){int e=order[s];int src=send[e];",
           f"double ww=w[e*{weightwidth}+{128*n}+ch];"]
        for a in range(p.xdim):f.append(f"double a{a}=x[src*{xwidth}+{p.xoff}+ch*{p.xdim}+{a}];")
        for k in range(p.odim):
            expr=add_expr([f"({v:.17g})*a{a}*y[e*16+{p.yoff+b}]" for a,b,c,v in p.terms if c==k])
            f.append(f"acc[{k}]+=ww*({expr});")
        f.append("}")
        for k in range(p.odim):f.append(f"buf[{k}][threadIdx.x]=acc[{k}];")
        f.append("__syncthreads(); if(warp==0){")
        for k in range(p.odim):
            f.append(f"out[dst*{outwidth}+{p.ooff}+ch*{p.odim}+{k}]=buf[{k}][lane]+buf[{k}][32+lane]+buf[{k}][64+lane]+buf[{k}][96+lane];")
        f.append("} break;}")
        flist.extend(f)
        bb=["{",f"double ww=w[e*{weightwidth}+{128*n}+ch];"]
        for k in range(p.odim):bb.append(f"double g{k}=grad[dst*{outwidth}+{p.ooff}+ch*{p.odim}+{k}];")
        for a in range(p.xdim):
            featidx=a if p.xdim==1 else 1+a
            expr=add_expr([f"({v:.17g})*g{c}*yy[{p.yoff+b}]" for aa,b,c,v in p.terms if aa==a])
            bb.extend([f"double t{a}={expr};",f"gx[{featidx}]+=ww*t{a};"])
        expr=add_expr([f"t{a}*xx[{a if p.xdim==1 else 1+a}]" for a in range(p.xdim)])
        bb.append(f"dw[e*{weightwidth}+{128*n}+ch]={expr};")
        for b in range(p.ydim):
            expr=add_expr([f"({v:.17g})*xx[{a if p.xdim==1 else 1+a}]*g{c}" for a,bb_,c,v in p.terms if bb_==b])
            bb.append(f"gy[{p.yoff+b}]+=ww*({expr});")
        bb.append("}");blist.extend(bb)
    forward=('extern "C" __global__ void medium_forward('+fargs+'){\n'
             'int dst=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32,ch=32*blockIdx.z+lane;\n'
             'int begin=offsets[dst],end=offsets[dst+1]; __shared__ double buf[7][128];\n'
             'switch(blockIdx.y){\n'+'\n'.join(flist)+'\n}}\n')
    back=[f'extern "C" __global__ void medium_warp({bargs},int edges){{',
          f"int lane=threadIdx.x%32,warp=threadIdx.x/32; int e=blockIdx.x*4+warp;if(e>=edges)return;",
          'int src=send[e],dst=recv[e];double yy[16],gy[16]={};',
          '#pragma unroll','for(int k=0;k<16;k++)yy[k]=y[e*16+k];','for(int ch=lane;ch<128;ch+=32){',
          'double xx[4]={x[src*512+ch],x[src*512+128+ch*3],x[src*512+129+ch*3],x[src*512+130+ch*3]};double gx[4]={};']
    back+=blist
    back+=['atomicAdd(dx+src*512+ch,gx[0]);',
           '#pragma unroll','for(int a=0;a<3;a++)atomicAdd(dx+src*512+128+ch*3+a,gx[1+a]);','}']
    back.append('for(int j=0;j<16;j++){double z=warp_sum(gy[j]);if(lane==0)dy[16*e+j]=z;}')
    return '\n'.join([header, forward, *back, '}'])


class VectorSenderProduct(torch.nn.Module):
    def __init__(self,tp,layout):
        super().__init__()
        self.layout=layout
        self.paths=couplings(tp)
        self.width=tp.irreps_out.dim
        self.module=cp.RawModule(code=source(self.paths),options=('--std=c++14',))
        self.f=self.module.get_function('medium_forward')
        self.b=self.module.get_function('medium_warp')

    def forward(self,x,y,w,ij):
        return Message.apply(x.contiguous(),y.contiguous(),w.contiguous(),ij[0].contiguous(),ij[1].contiguous(),self)


def launch(kernel,grid,tensors,extra=()):
    args=tuple(np.uint64(t.data_ptr()) for t in tensors)+extra
    kernel(grid,(128,),args,stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream))


class Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,y,w,send,recv,plan):
        assert x.shape[1]==512 and w.shape==(len(send),1280) and y.shape==(len(send),16)
        assert x.dtype==w.dtype==y.dtype==torch.float64
        out=x.new_empty((x.shape[0],plan.width))
        launch(plan.f,(x.shape[0],len(plan.paths),4),(x,y,w,send,plan.layout.order,plan.layout.receiver_offsets,out))
        ctx.save_for_backward(x,y,w,send,recv);ctx.plan=plan
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        x,y,w,send,recv=ctx.saved_tensors;plan=ctx.plan
        dx=torch.zeros_like(x);dy=torch.empty_like(y);dw=torch.empty_like(w)
        if len(send):
            blocks=(len(send)+3)//4
            launch(plan.b,(blocks,),(x,y,w,send,recv,grad.contiguous(),dx,dy,dw),(np.int32(len(send)),))
        return dx,dy,dw,None,None,None


def install_node_linears(model,stack):
    """Group rectangular channel projections by matrix size across angular components."""
    targets=[p.linear for p in model.products]+[model.interactions[1].linear_up,model.interactions[1].linear]
    for layer in targets:
        assert not layer.bias_numel
        groups={};pos=0
        inslices,outslices=layer.irreps_in.slices(),layer.irreps_out.slices()
        outputs=set()
        for ins in layer.instructions:
            i,j=ins.i_in,ins.i_out
            ni,ir=layer.irreps_in[i];no,orr=layer.irreps_out[j];d=ir.dim
            assert ir==orr and (ni,no)==ins.path_shape and j not in outputs
            outputs.add(j)
            w=layer.weight.detach().reshape(-1)[pos:pos+ni*no].view(ni,no)*float(ins.path_weight);pos+=ni*no
            groups.setdefault((ni,no),[]).append((inslices[i],j,d,w))
        assert len(outputs)==len(outslices) and pos==layer.weight.numel()
        bundles=[]
        for (ni,no),members in groups.items():
            ws=torch.stack([w for _,_,d,w in members for _ in range(d)]).contiguous()
            bundles.append((ni,no,[(s,j,d) for s,j,d,_ in members],ws))
        def forward(x,bl=bundles,nout=len(outslices)):
            if len(bl)==1 and len(bl[0][2])==1 and bl[0][2][0][2]==1:return x@bl[0][3][0]
            out=[None]*nout;n=x.shape[0]
            for ni,no,members,w in bl:
                chunks=[x[:,s].reshape(n,ni,d).permute(2,0,1) for s,_,d in members]
                packed=torch.cat(chunks,dim=0) if len(chunks)>1 else chunks[0].contiguous()
                projs=torch.bmm(packed,w);offset=0
                for _,j,d in members:
                    out[j]=projs[offset:offset+d].permute(1,2,0).reshape(n,no*d);offset+=d
            return torch.cat(out,dim=1) if len(out)>1 else out[0]
        stack.enter_context(patch.object(layer,'forward',forward))
