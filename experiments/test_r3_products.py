"""Exact rational and floating-point checks for four- and five-product degree-16 circuits."""
from fractions import Fraction as F
import json
from math import comb
from pathlib import Path
import random
import numpy as np
from numpy.polynomial import chebyshev as ch
from five_math import COL, exact_minimum, divide, cubic, compile5, scalar

def check(ok,why):
    if not ok:raise AssertionError(why)

def cheb_exact(p):
    w=p[:]
    v=[F(0)]*17
    for i in range(16,-1,-1):
        v[i]=F(w[i])/COL[i][-1]
        for j,k in enumerate(COL[i]):w[j]-=k*v[i]
    check(not any(w),"basis transformation")
    return v

def add_square(p,q,k):
    for i,x in enumerate(q):
        for j,y in enumerate(q):p[i+j]+=k*x*y

def check_membership():
    counts={}
    def test(p,n,name):
        c=cheb_exact(p)
        a=exact_minimum(c)
        check(a["minimum"]==n,(name,a))
        counts[name]=counts.get(name,0)+1
    def example(d,n,name):
        p=[F(0)]*16+[F(1)]
        for k,value in d.items():p[k]=F(value)
        test(p,n,name)
    example({},4,"monomial")
    example({7:1},5,"seventh")
    example({6:1,5:1},5,"inconsistent_constant")
    example({6:1,5:1,3:-1},4,"positive_linear_root")
    example({6:1,5:1,3:1},5,"negative_linear_root")
    example({6:1},4,"identically_zero")
    # Choose q8=y^8-y^3/2 so A=1, B=2*d3, C=d5*d6.
    for d5,d6,d3,n,name in [(1,1,-1,4,"positive_double"),(1,1,1,5,"negative_double"),
                            (1,1,0,5,"nonreal"),(1,-1,2,4,"opposite_sign"),
                            (1,0,1,5,"zero_and_negative"),(1,0,-1,4,"zero_and_positive")]:
        p=[F(0)]*17
        add_square(p,[F(0)]*3+[F(-1,2)]+[F(0)]*4+[F(1)],1)
        for i,a in [(3,d3),(5,d5),(6,d6)]:p[i]+=a
        test(p,n,name)
    rng=random.Random(1176)
    rand=lambda:F(rng.randint(-9,9),rng.randint(1,7))
    for k in range(96):
        q=[rand() for _ in range(7)]+[F(0),F(1)]
        s=F(0) if k%3==0 else (rand() or F(1,2))
        d=[F(0),rand(),rand(),F(0),s]
        h=rand()
        lead=rand() or F(2)
        a=[F(0)]*17
        add_square(a,q,1)
        add_square(a,d,-1)
        for j,c in enumerate(q):a[j]+=s*s*c
        for j in (0,1,2,4):a[j]+=rand()
        p=[lead*sum(comb(i,j)*h**(i-j)*a[i] for i in range(j,17)) for j in range(17)]
        test(p,4,"constructed_s_zero" if not s else "constructed_s_nonzero")
        p[7]+=F(1,73)
        test(p,5,"shifted_seventh_perturbation")
    return counts

def check_cubic():
    n=0
    for degree in [None,*range(15)]:
        a=[F(0)]*16+[F(1)]
        if degree is not None:a[degree]=F(1)
        for b in map(F,[0,1,-1,2,-3,F(1,3)]):
            d=cubic(a,b)
            for z in map(F,[0,1,-1,2,-4,F(3,7)]):
                q,r=divide(a,b,z)
                check(r[3]==sum(t*z**i for i,t in enumerate(d)),"cubic coefficient")
                check(q[11]==0 and q[12]==1,"centered quotient")
                w=r+[F(0)]*13
                for i,c in enumerate(q):
                    w[i+4]+=c
                    w[i+2]+=b*c
                    w[i+1]+=z*c
                check(w==a,"division identity")
                n+=1
    return n

def check_compiler():
    def example(terms):
        p=[F(0)]*16+[F(1)]
        for i,v in terms.items():p[i]=F(v)
        return np.array(cheb_exact(p),float)
    c=example({7:1})
    check(compile5(c)["program"][2]==1,"second quartic is necessary")
    # a12=0 and 4*a14=10 force the third choice b=-1.
    t=example({14:F(5,2),7:1})
    check(compile5(t)["program"][2]==-1,"third quartic is necessary")
    c0=np.zeros(17)
    check(compile5(c0)["reason"]=="lower_degree" and exact_minimum(c0)["minimum"] is None,"degree guard")
    check(compile5(example({15:80}))["reason"]=="large_shift","centering guard")
    rng=np.random.default_rng(751)
    xs=rng.uniform(-1.,1.,1024)
    dev=[]
    examples=[c,t,example({}),example({6:1,5:1}),*rng.normal(size=(96,17))]
    for c in examples:
        orig=c.copy()
        out=compile5(c)
        check(np.array_equal(c,orig),"immutable")
        prog=out["program"]
        if prog is None:
            check(out["products"]==6,"fallback")
            continue
        truth=ch.chebval(xs,c)
        dev.append(float(np.max(abs(scalar(prog,xs)-truth))/np.max(abs(truth))))
        check(out["products"]==5 and dev[-1]<2e-8,"independent off-grid accuracy")
    check(len(dev)>=4,"successful examples")
    return dict(attempted=len(examples),accepted=len(dev),fallback=len(examples)-len(dev),
                independent_points=len(xs),maximum_scaled_error=max(dev),explicit_guards=2)

def run():
    return dict(status="PASS",scope="Constructed exact rational identities and floating point checks only.",
                exact_membership=check_membership(),exact_quotients=check_cubic(),compiler=check_compiler())

if __name__=="__main__":
    ans=run()
    target=Path(__file__).resolve().parents[1]/"paper"/"ieee_access_final"/"audit"/"r3_products.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes((json.dumps(ans,indent=2,allow_nan=False)+"\n").encode())
    print(ans)
