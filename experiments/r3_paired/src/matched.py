"""R3. Fit functions never receive clean X or eigenvalues. FP64 only."""
from dataclasses import dataclass
from time import perf_counter_ns
import math
import numpy as np
import torch
import cheb_stein_v8 as cs
import poly_rie_kernels as kr
from design import ARMS, APPLY, PROFILES, FIXED, trial_seed, digest

def change_matrix():
    # Columns are T_i(t) T_j(T4(t)), i=0..3, j=0..3, plus T4(T4(t)).
    v=np.zeros((17,17))
    for k in range(17):
        j,i=divmod(k,4)
        v[4*j+i,k]+=0.5
        v[abs(4*j-i),k]+=0.5
    w=np.linalg.inv(v)
    if not np.array_equal(v@w,np.eye(17)):
        raise ArithmeticError("coefficient transform")
    return w
TRANSFORM=change_matrix()

def ps6(y,g,scale,blocks,special=None):
    """Six full-width internal matrix products. T0..T4 followed by blocked Clenshaw.
    The same real GPU symmetric kernels as the four-product evaluator are used.
    Set special explicitly only in the parity tests.
    """
    fast=(y.is_cuda and y.dtype==torch.float64) if special is None else special
    r=2.0/(scale*scale)
    if fast:
        t=kr._gpu_lincomb3(-1.,r,g,0.,g,0.,g)
        t2=kr.gpu_sym_syrk(t,alpha=2.,diag_shift=-1.)
        t3=kr._gpu_lincomb3(0.,2.,kr.gpu_sym_commuting_product(t,t2),-1.,t,0.,t)
        t4=kr.gpu_sym_syrk(t2,alpha=2.,diag_shift=-1.)
        product=kr.gpu_sym_commuting_product
    else:
        t=r*g
        t.diagonal().sub_(1.)
        t2=2.*(t@t)
        t2.diagonal().sub_(1.)
        t3=2.*(t@t2)-t
        t4=2.*(t2@t2)
        t4.diagonal().sub_(1.)
        product=torch.mm
    def combine(j,a,x,b,z,offset=0.):
        c0,c1,c2,c3=map(float,blocks[4*j:4*j+4])
        if fast:
            return kr._gpu_lincomb5(c0+offset,c1,t,c2,t2,c3,t3,a,x,b,z)
        val=c1*t+c2*t2+c3*t3
        val.add_(x,alpha=a)
        if b: val.add_(z,alpha=b)
        val.diagonal().add_(c0+offset)
        return val
    top=float(blocks[16])
    b3=combine(3,2*top,t4,0.,t4)
    b2=combine(2,2.,product(t4,b3),0.,t,-top)
    b1=combine(1,2.,product(t4,b2),-1.,b3)
    gain=combine(0,1.,product(t4,b1),-1.,b2)
    return kr._gpu_sym_right_matmul(gain,y) if fast else gain@y

def padded(c):
    return np.pad(c,(0,17-len(c)))
def sync(device):
    if device.type=="cuda":torch.cuda.synchronize(device)
def sq(x):
    return float(torch.linalg.vector_norm(x).square())/len(x)
def rel(a,b):
    return math.sqrt(sq(a-b)/max(sq(b),1e-300))

def parity(device):
    # Compare all individual basis columns and an arbitrary linear combination
    # against the independent three-term recurrence on non-diagonal matrices.
    err=[]
    for dt in [torch.float64,torch.complex128]:
        y=torch.randn((47,79),device=device,dtype=dt,
                      generator=torch.Generator(device=device).manual_seed(2718))/math.sqrt(79)
        g=cs.form_gram(y)
        scale=1.04*float(torch.linalg.matrix_norm(y,ord=2))
        t=g*(2./scale**2)
        t.diagonal().sub_(1.)
        basis=[y,t@y]
        for _ in range(2,17):basis.append(2.*(t@basis[-1])-basis[-2])
        for k in range(17):
            err.append(rel(ps6(y,g,scale,TRANSFORM[:,k]),basis[k]))
        c=np.arange(17.)-6.5
        err.append(rel(ps6(y,g,scale,TRANSFORM@c),sum(float(a)*b for a,b in zip(c,basis))))
    if not np.isfinite(err).all() or max(err)>1e-10:
        raise ArithmeticError(f"PS6 validation failed: {max(err)}")
    return dict(count=len(err),max_rel=max(err))

def synthetic(spec,seed,device):
    n,N=spec["n"],spec["N"]
    dt=torch.float64 if spec["beta"]==1 else torch.complex128
    rng=torch.Generator(device=device).manual_seed(seed)
    def haar(nrow):
        u,r=torch.linalg.qr(torch.randn((nrow,n),dtype=dt,device=device,generator=rng),mode="reduced")
        z=r.diagonal()
        return u*(z/z.abs().clamp_min(1e-30))
    prof=np.array(PROFILES[spec["prior"]])
    bounds=np.r_[0.,np.cumsum(prof[:,2])]
    u=(np.arange(n)+.5)/n
    idx=np.searchsorted(bounds[1:],u)
    a,b,w=prof[idx].T
    s=a+(b-a)*(u-bounds[idx])/w
    s=s/np.sqrt(np.mean(s*s))
    left=haar(n)
    right=haar(N)
    x=(left*torch.as_tensor(s,dtype=dt,device=device))@right.mH
    del left,right
    gen=torch.Generator(device=device).manual_seed(seed+1)
    def real():
        return torch.randn((n,N),dtype=torch.float64,device=device,generator=gen)
    z=real() if spec["beta"]==1 else torch.complex(real(),real())
    y=x+z*math.sqrt(spec["v"]/(N*spec["beta"]))
    return x,y

@dataclass
class State:
    gram: torch.Tensor
    system: cs.System
    halves: tuple
    info: dict

def calibrate(y,v,seed,q,need_halves=True,diagnose=False):
    n,N=map(int,y.shape)
    beta=2 if y.is_complex() else 1
    g=cs.form_gram(y)
    edge,_,_=cs.estimate_edge_lanczos(g,seed+2,width=2,steps=8,margin=1.025)
    probes=cs.probes(n,q,g.dtype,g.device,seed+3)
    tau,u,w,B,retries=cs.probe_recurrence_gram(g,probes,edge,16,sentinel=1.02,max_restarts=3)
    mom=cs.moments_from_gram_recurrence(tau,u,w,n,q)
    def build(h):
        return cs.build_system(h,B,v,(n,N),beta,use_ustat=True,use_ridge=True,
                               kappa_v=.35,finite_n_ridge=True)
    full=build(mom)
    halves=tuple(build(h) for h in mom.halves) if need_halves else ()
    info={}
    if diagnose:
        ridge=1e-12+0.35*v*v*(1/q+1/n)/n*np.arange(17.)**2
        if not np.allclose(np.diag(full.gram-full.bulk_gram),ridge,rtol=1e-10,atol=3e-15):
            raise ArithmeticError("ridge mismatch")
        info=dict(initial_edge=edge,B=B,retries=retries,
                  min_raw_eig=mom.min_raw_eig,psd_clamped=mom.psd_clamped,
                  cond=float(np.linalg.cond(full.gram)),ridge=ridge.tolist(),
                  gram=full.gram.tolist(),rhs=full.rhs.tolist(),tau_sha=digest(tau.tobytes()))
    return State(g,full,halves,info)

@dataclass
class Choice:
    coef: np.ndarray
    fit: object
    blocks: object
    products: int
    family: str

def choose(st,arm):
    h=st.system
    if arm=="P16":
        c=h.solve(16)[0]
        return Choice(c,None,TRANSFORM@c,6,"P16")
    if arm=="C16": f=cs.realize(h,"C16")
    elif arm=="P12": f=cs.realize(h,"p12")
    elif arm=="Auto": f,_=cs.select(h,st.halves)
    else:raise ValueError(arm)
    return Choice(padded(f.coef),f,None,max(0,cs.TIER[f.family]),f.family)

def apply_choice(y,st,c):
    if c.blocks is not None:
        return ps6(y,st.gram,st.system.scale,c.blocks)
    return cs.apply(y,c.fit,gram=st.gram)
def end_to_end(y,v,seed,q,arm):
    st=calibrate(y,v,seed,q,need_halves=(arm=="Auto"))
    return apply_choice(y,st,choose(st,arm))

def timing(y,v,seed,q,st,fits,spec):
    """Separate wall-clock scopes; each timed invocation waits for all GPU work."""
    dev=y.device
    order=np.random.default_rng(seed+4)
    samples={}
    for scope,arms in [("apply",APPLY),("total",ARMS)]:
        def task(a):
            if scope=="apply":return apply_choice(y,st,fits[a])
            return end_to_end(y,v,seed,q,a)
        ms={a:[] for a in arms}
        orders=[]
        max_rel=0.
        for k in range(-spec["warm"],spec["reps"]):
            seq=list(map(str,order.permutation(arms)))
            if k>=0:orders.append(seq)
            for a in seq:
                sync(dev)
                t=perf_counter_ns()
                yy=task(a)
                sync(dev)
                elapsed=(perf_counter_ns()-t)*1e-6
                if k>=0:ms[a].append(elapsed)
                if k==-1 and scope=="total":
                    check=rel(yy,apply_choice(y,st,fits[a]))
                    if not np.isfinite(check) or check>1e-7:
                        raise ArithmeticError(f"fresh and shared outputs disagree: {a} {check}")
                    max_rel=max(max_rel,check)
                del yy
        samples[scope]=dict(ms=ms,order=orders,rerun_rel=max_rel)
    return samples

def monitor(c):
    if c.fit is None:return dict(family="P16",products=6)
    f=c.fit
    return dict(family=f.family,products=c.products,screen=f.screened_family,
                adjusted=bool(f.fallback),early=bool(f.short_circuited),
                backend=f.graph.get("backend","none"),vp_evaluations=int(f.graph.get("evaluations",0)),
                shift=float(f.graph.get("shift",0.0)),graph=f.graph)

def exact_diagnostic(y,x,st,spec):
    # Eigenspectrum and truth enter only the scoring stage, after all choices and timing.
    h=st.system
    n,N=y.shape
    eig=torch.linalg.eigvalsh(st.gram).cpu().numpy()
    s=np.sqrt(np.maximum(eig,0.))
    mom=cs.exact_moments(s,h.scale,16)
    exact=cs.build_system(mom,h.scale,spec["v"],(n,N),spec["beta"],
                          use_ustat=True,kappa_v=.35,q_eff_override=float(spec["Q"]))
    if not np.allclose(exact.gram-exact.bulk_gram,h.gram-h.bulk_gram,rtol=1e-10,atol=5e-15):
        raise ArithmeticError("exact and probe ridge mismatch")
    c=exact.solve(16)[0]
    out=ps6(y,st.gram,h.scale,TRANSFORM@c)
    return dict(mse=sq(out-x),smax=float(s[-1]),covered=bool(s[-1]<=h.scale),
                ridge_q=spec["Q"],coef=c.tolist(),min_eval=float(eig[0]))

def as_python(a):
    if isinstance(a,(np.generic,)):return a.item()
    if isinstance(a,np.ndarray):return a.tolist()
    if isinstance(a,dict):return {k:as_python(v) for k,v in a.items()}
    if isinstance(a,(list,tuple)):return list(map(as_python,a))
    return a

@torch.no_grad()
def trial(spec,j,device):
    seed=trial_seed(spec,j)
    v=spec["v"]
    q=spec["Q"]
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    x,y=synthetic(spec,seed,device)
    st=calibrate(y,v,seed,q,diagnose=True)
    h=st.system
    fits={a:choose(st,a) for a in ARMS}
    small=fits["C16"]
    fits["C16via6"]=Choice(small.coef,None,TRANSFORM@small.coef,6,"C16via6")
    # Time before the clean matrix or eigenspectrum are used in diagnostics.
    tm=timing(y,v,seed,q,st,fits,spec) if j<spec["timed"] else None
    target,r=h.solve(16)
    def gap(c):
        return float(np.linalg.norm(r@(c-target))**2)
    p12star=padded(h.solve(12)[0])
    ref=apply_choice(y,st,fits["P16"])
    err0=ref-x
    base=sq(err0)
    methods={}
    for a in ARMS:
        f=fits[a]
        z=apply_choice(y,st,f) if a!="P16" else ref
        d=z-ref
        # Use an independent rearrangement of the squared norm for the cross term.
        cross=2.*float(torch.vdot(err0.reshape(-1),d.reshape(-1)).real)/len(x)
        displacement=sq(d)
        chosen_gap=gap(f.coef)
        value=sq(z-x)
        control=z if a=="P16" else ps6(y,st.gram,h.scale,TRANSFORM@f.coef)
        mismatch=rel(z,control)
        methods[a]=dict(**monitor(f),coef=f.coef.tolist(),mse=value,delta=value-base,
                        score_gap=chosen_gap,score_direct=h.score(f.coef,True)-h.score(target,True),
                        displacement=displacement,cross=cross,metric_shift=displacement-chosen_gap,
                        circuit_rel=mismatch,mse_via6=sq(control-x))
        del z,d,control
    del ref,err0
    _,scores=cs.screen(h,st.halves)
    exact=exact_diagnostic(y,x,st,spec) if j<spec["exact"] else None
    peak=None
    if device.type=="cuda":
        sync(device)
        peak=dict(allocated=int(torch.cuda.max_memory_allocated(device)),
                  reserved=int(torch.cuda.max_memory_reserved(device)))
    data=dict(case=spec["label"],draw=j,seed=seed,
              dimensions=list(y.shape),noise_power=sq(y-x),signal_power=sq(x),
              sample_sha=digest(y[::max(1,len(y)//24),::max(1,y.shape[1]//24)].contiguous().cpu().numpy().tobytes()),
              calibration=st.info,cv={str(k):float(vv) for k,vv in scores.items()},
              gap_free12=gap(p12star),methods=methods,timing=tm,peak_bytes=peak,exact=exact)
    return as_python(data)
