"""Build a contiguous exact MACE graph from grouped periodic candidate images."""
import triton
import triton.language as tl


@triton.jit
def select(GEO, MACRO, RANK, COUNTS, n: tl.constexpr, ns: tl.constexpr,
           mcap: tl.constexpr, cut2: tl.constexpr, width: tl.constexpr):
    group = tl.program_id(0)
    start = tl.load(MACRO + 4*mcap + group)
    stop = tl.load(MACRO + 4*mcap + group+1)
    j = start + tl.arange(0,width)
    ok = j<stop
    sender = tl.load(MACRO+j,ok,0)
    img0 = tl.load(MACRO+mcap+j,ok,0).to(tl.float64)
    img1 = tl.load(MACRO+2*mcap+j,ok,0).to(tl.float64)
    img2 = tl.load(MACRO+3*mcap+j,ok,0).to(tl.float64)
    r2=tl.full((width,),0,tl.float64)
    for k in tl.static_range(3):
        shift=img0*tl.load(GEO+3*n+k)+img1*tl.load(GEO+3*n+3+k)+img2*tl.load(GEO+3*n+6+k)
        d=(tl.load(GEO+3*(group//ns)+k)-tl.load(GEO+3*sender+k,ok,0.))+shift
        r2+=d*d
    keep=ok & (r2<cut2)
    rank=tl.cumsum(keep.to(tl.int32),axis=0)-1
    tl.store(RANK+j,tl.where(keep,rank,-1),ok)
    tl.store(COUNTS+group,tl.sum(keep.to(tl.int32),axis=0))


@triton.jit
def offsets(COUNTS, GOFF, ROFF, TOTAL, groups: tl.constexpr, ns: tl.constexpr,
            cap: tl.constexpr, width: tl.constexpr):
    i=tl.arange(0,width)
    v=tl.load(COUNTS+i,i<groups,0)
    prefix=tl.cumsum(v,axis=0)-v
    total=tl.sum(v,axis=0)
    base=tl.where(total<=cap,prefix,0)
    tl.store(GOFF+i,base,i<groups)
    tl.store(ROFF+i//ns,base,(i<groups)&(i%ns==0))
    tl.store(GOFF+groups,cap)
    tl.store(ROFF+groups//ns,cap)
    tl.store(TOTAL,total)


@triton.jit
def scatter(GEO, MACRO, RANK, GOFF, TOTAL, EDGE, GROUP, SHIFT, UNIT, n:tl.constexpr,
            ns:tl.constexpr,mcap:tl.constexpr,cap:tl.constexpr,width:tl.constexpr):
    g=tl.program_id(0)
    start=tl.load(MACRO+4*mcap+g)
    stop=tl.load(MACRO+4*mcap+g+1)
    j=start+tl.arange(0,width)
    rank=tl.load(RANK+j,j<stop,-1)
    valid=(rank>=0)&(tl.load(TOTAL)<=cap)
    z=tl.load(GOFF+g).to(tl.int32)+rank
    src=tl.load(MACRO+j,valid,0)
    tl.store(EDGE+z,src,valid)
    tl.store(EDGE+cap+z,g//ns,valid)
    tl.store(GROUP+z,g,valid)
    a=tl.load(MACRO+mcap+j,valid,0);b=tl.load(MACRO+2*mcap+j,valid,0);c=tl.load(MACRO+3*mcap+j,valid,0)
    tl.store(UNIT+3*z,a,valid);tl.store(UNIT+3*z+1,b,valid);tl.store(UNIT+3*z+2,c,valid)
    for k in tl.static_range(3):
        shift=a.to(tl.float64)*tl.load(GEO+3*n+k)+b.to(tl.float64)*tl.load(GEO+3*n+3+k)+c.to(tl.float64)*tl.load(GEO+3*n+6+k)
        tl.store(SHIFT+3*z+k,shift,valid)


@triton.jit
def pad(GEO,TOTAL,EDGE,GROUP,SHIFT,UNIT,n:tl.constexpr,ns:tl.constexpr,
        cap:tl.constexpr,rc:tl.constexpr,width:tl.constexpr):
    z=tl.program_id(0)*width+tl.arange(0,width)
    total=tl.load(TOTAL)
    mask=(z<cap)&((z>=total)|(total>cap))
    far=tl.ceil((2*rc+1)/tl.load(GEO+3*n))+1
    tl.store(EDGE+z,n-1,mask);tl.store(EDGE+cap+z,n-1,mask)
    tl.store(GROUP+z,n*ns-1,mask)
    for k in tl.static_range(3):
        tl.store(UNIT+3*z+k,far if k==0 else 0.,mask)
        tl.store(SHIFT+3*z+k,far*tl.load(GEO+3*n+k),mask)
