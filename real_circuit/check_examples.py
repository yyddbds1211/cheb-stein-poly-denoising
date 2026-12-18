"""Exact algebraic checks for the Appendix A-E degree-16 realization examples (Python 3.10+).
Optional argument: path to the unpacked reproducibility directory for archived circuit checks.
"""
from fractions import Fraction as F
from math import comb
from pathlib import Path
from random import Random
import hashlib,sys,json
from real_five import compile5, evaluate, translate, power_from_chebyshev

def poly(coeff):
    return [F(coeff.get(j,0)) for j in range(17)]
def pad(c):
    return list(c)+[F(0)]*(17-len(c))
def add(*p):
    return [sum(values) for values in zip(*p,strict=True)]
def neg(p):return [-v for v in p]
def mul(p,q):
    out=poly({})
    for i,u in enumerate(p):
        for j,v in enumerate(q):
            if u and v:
                assert i+j<17
                out[i+j]+=u*v
    return out
def scale(a,p):return [a*v for v in p]
def as_cheb(target):
    t=poly({1:1}); cols=[poly({0:1}),t]
    for j in range(2,17):
        cols.append(add(scale(2,mul(t,cols[-1])),neg(cols[-2])))
    a=target.copy();c=poly({})
    for j in range(16,-1,-1):
        c[j]=a[j]/cols[j][j]
        a=add(a,neg(scale(c[j],cols[j])))
    assert not any(a)
    return c
def audit(p):
    c=compile5(p)
    q,D,L=map(pad,(c.q,c.D,c.L4))
    assert q[8]==D[4]==1 and not q[7] and not D[0]
    assert len(c.q)==9 and len(c.D)==len(c.L4)==5
    # Construct the proposed polynomial exactly and undo normalization.
    P=add(mul(add(q,D),add(q,neg(D))),q,L)
    assert scale(c.scale,translate(P,c.h))==p
    return c,P
def shift_check(c,P):
    # B' has odd degree. Check the identity at 17 distinct rational origins.
    # At any origin r, subtract x B'(r) from the second factor to enforce
    # its missing linear term. The defect is x B'(r) times the first factor.
    # Each x coefficient has degree <=16 in r, so the 17 checks are exact.
    q,D,L=map(pad,(c.q,c.D,c.L4))
    A=add(q,neg(D));B=add(q,D)
    assert B[8]==1 and not any(B[9:])
    for r in map(F,range(-8,9)):
        a,b,z,low=[translate(f,r) for f in (A,B,q,L)]
        a0,b0=a[0],b[0]
        derivative=sum(i*B[i]*r**(i-1) for i in range(1,9))
        assert b[1]==derivative
        a[0]=b[0]=b[1]=F(0)
        Y=poly({k:z[k] for k in range(5,9)})
        u=add(a,neg(Y));v=add(b,neg(Y))
        assert not u[0] and not any(u[5:]) and not any(v[:2]+v[5:])
        assert v[4]-u[4]==2
        # Correct the constants using the shared part Y plus a degree-4 term.
        rem=add(low,z,neg(Y),scale(b0,u),scale(a0,v),poly({0:a0*b0,1:a0*derivative}))
        assert not any(rem[5:])
        candidate=add(mul(a,b),scale(1+a0+b0,Y),rem)
        assert translate(P,r)==add(candidate,mul(a,poly({1:derivative})))

def check_templates():
    # In Types 1/2 and formula (13), w1=0 and -2*w3*w2=1.
    # Put u=w3 and clear denominators; u cannot be zero. The seventh term
    # fixes w4=-ell/(2u), the fifth fixes w2=-1/(2u), so the sixth
    # equation multiplied by 2u^2 is 2u^4+ell. Check this polynomial identity.
    for ell in (0,1):
        for u in map(F,[-3,-2,-1,1,2,3]):
            w4=-ell/(2*u);w2=-1/(2*u)
            assert -2*w4*u==ell and -2*u*w2==1
            assert 2*u*u*(2*w4*w2+u*u)==2*u**4+ell
    # With ell=1, exact compatibility over the complex numbers can be checked
    # in Q[u]/(2u^4+1) by choosing w4=w2=u^3. Here and below arrays are
    # polynomials in u, not polynomials in the gain variable.
    def reduce4(f):
        f=f[:]
        for j in range(16,3,-1):
            f[j-4]-=f[j]/2
            f[j]=F(0)
        return f
    u=poly({1:1});u3=poly({3:1})
    assert reduce4(scale(-2,mul(u,u3)))==poly({0:1})
    assert not any(reduce4(add(scale(2,mul(u3,u3)),mul(u,u))))
    # Type 3 has no free eighth-degree correction. For both targets
    # w4=0, w3=0 then leave the fifth coefficient zero regardless of w1,w2.
    w4=w3=F(0)
    assert -w4*w4==0 and -w3*w3==0 and -2*(w4*1+w3*1)!=1
    return dict(elimination="w3 != 0 and 2*w3^4 = -ell",
                scope="Printed, unshifted, s=4 and p=0, exact coefficient matching only.",
                P0="No complex solution for (13), Types 1, 2 or 3.",
                P1="No real solution. Type 3 also fails over C.")
def main():
    assert __debug__,"Do not use Python -O."
    g0=poly({16:1,5:1});g1=poly({16:1,7:1,5:1})
    cases={'P0':g0,'P1':g1,'negative_sign':poly({16:1,6:1,5:1,3:-1}),
           'positive_sign':poly({16:1,6:1,5:1,3:1}),'zero_branch':poly({16:1,3:1}),
           'old_divisor_example':poly({16:1,7:1,3:-1})}
    expected=[4,5,4,5,4,5]
    # The first circuit is evaluable with y^2,y^4,y^8 and a final product.
    c0,_=audit(g0);c1,_=audit(g1)
    assert c0.D==(0,F(-1,2),0,0,1) and c0.L4==(0,0,F(1,4),0,0)
    assert c1.D==(0,F(-9,16),F(-1,8),F(-1,2),1)
    assert c1.L4==(0,0,F(81,256),F(9,64),F(37,64))
    # The previous quartic method is another valid construction for P1.
    Q=poly({12:1,10:-1,8:1,6:-1,4:1,3:1,2:-1,0:1})
    assert add(mul(Q,poly({4:1,2:1})),poly({2:-1}))==g1
    assert [Q[9],Q[6],Q[3]]==[0,-1,1]
    rng=Random(260323143)
    def scalar():return F(rng.randint(-8,8),rng.randint(1,8))
    powers=[poly({16:1,j:1}) for j in range(17)]
    targets=list(cases.values())+powers+[[scalar() for _ in range(16)]+[scalar() or F(-2)] for _ in range(256)]
    shifts=0
    for j,p in enumerate(targets):
        circuit,P=audit(p)
        if j<32:shift_check(circuit,P);shifts+=1
        t=scalar()
        count=[]
        def counted(a,b):
            count.append(1)
            return a*b
        assert evaluate(circuit,t,F(1),counted)==sum(v*t**k for k,v in enumerate(p))
        assert len(count)==5
    for j in range(32):
        cc=[scalar() for _ in range(16)]+[scalar() or F(1)]
        p=power_from_chebyshev(cc)
        assert as_cheb(p)==cc
        c,_=audit(p)
        assert c==compile5(cc,'chebyshev')
    result={'status':'PASS','arithmetic':'exact rational polynomial identities',
            'power_targets':len(targets),'five_product_evaluations':len(targets),
            'chebyshev_targets':32,'shifted_type1_polynomial_checks':shifts,
            'origins_per_shift_identity':17,'unshifted':check_templates(),
            'previous_quartic_P1':'Q*(y^4+y^2)-y^2 with r^3-r-1=0',
            'scope':'Exact rational identity checks for the Appendix A-E examples.'}
    if len(sys.argv)>1:
        folder=Path(sys.argv[1]).resolve()/'experiments'
        assert hashlib.sha256((folder/'five_math.py').read_bytes()).hexdigest()=='0828f82c65a59293e2c2ac64a7cc016eb5ad43b195f5350d1748c2a10f22c3a3'
        sys.path.insert(0,str(folder))
        from five_math import exact_minimum
        import numpy as np
        result['archive']={k:exact_minimum(as_cheb(p)) for k,p in cases.items()}
        assert [v['minimum'] for v in result['archive'].values()]==expected
        # Exact non-diagonal square matrices, including negative leading terms.
        nm=0
        for n in (2,3,4):
            I=np.eye(n,dtype=object)
            for p in list(cases.values())+targets[-5:]:
                M=np.array([[scalar() for i in range(n)] for j in range(n)],dtype=object)
                count=[]
                def mm(x,y):
                    count.append(1)
                    return x@y
                out=evaluate(compile5(p),M,I,mm)
                horner=p[-1]*I
                for a in p[-2::-1]:horner=horner@M+a*I
                assert len(count)==5 and np.array_equal(out,horner)
                nm+=1
        result['exact_matrix_products_vs_horner']={'cases':nm,'products_per_case':5}
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
