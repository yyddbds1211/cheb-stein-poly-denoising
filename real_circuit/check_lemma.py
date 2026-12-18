"""Exact rational checks for Lemma A.2 and the cancellation example in Appendix A-E."""
from fractions import Fraction as F
import random, json

def sq(a,k):
    return sum((v*a[k-i] for i,v in enumerate(a) if 0<=k-i<len(a)),F(0))

def kernel(p,s,kappa=F(1)):
    assert s in (3,4) and len(p)==4*s+1 and p[-1] and kappa>0
    lead=F(p[-1])
    P=[F(u)/lead for u in p]
    q=[F(0)]*(2*s)+[F(1)]
    for k in range(4*s-1,2*s-1,-1):
        q[k-2*s]=(P[k]-sq(q,k))/2
    R=[P[k]-sq(q,k) for k in range(2*s+1)]
    D=[F(0)]*s+[kappa]
    for k in range(2*s-1,s,-1):
        D[k-s]=(kappa**2*q[k]-R[k]-sq(D,k))/(2*kappa)
    L=[sq(D,k)-kappa**2*q[k]+R[k] for k in range(2*s+1)]
    assert all(v==0 for v in L[s+1:])
    return lead,q,D,L[:s+1]

def eval_program(p,x):
    count=0
    def mm(a,b):
        nonlocal count
        count+=1
        return a*b
    n=len(p)-1
    s=4 if n==16 else 3
    base=[F(1),x]
    for i in range(2,s+1):base.append(mm(base[-1],x))
    def lin(u):
        assert len(u)<=len(base)
        return sum((a*b for a,b in zip(u,base)),F(0))
    if n<12:
        # Paterson--Stockmeyer in blocks of three, with the first
        # coefficient times the leading power of its block included.
        j=max(0,(n-1)//3)*3
        z=lin(p[j:])
        for i in range(j-3,-1,-3):
            z=mm(base[3],z)+lin(p[i:i+3])
    else:
        j=n-4*s
        a,q,D,L=kernel(p[j:],s)
        Q=mm(base[s],lin(q[s:]))+lin(q[:s])
        W=lin(D)
        z=a*(mm(Q-W,Q+W)+Q+lin(L))
        if j:z=mm(base[j],z)+lin(p[:j])
    return z,count

def main():
    rng=random.Random(20261213)
    counts={}
    cases=0
    # 17 distinct points certify each polynomial identity through degree 16.
    for n in range(17):
        for sign in (1,-1):
            for it in range(5):
                p=[F(rng.randrange(-11,12),rng.randrange(1,5)) for _ in range(n)]+[F(sign*rng.randrange(1,12),rng.randrange(1,5))]
                for i in range(-8,9):
                    x=F(i,7)
                    y,c=eval_program(p,x)
                    assert y==sum(a*x**j for j,a in enumerate(p))
                    assert c<=5 and (n!=12 or c==4)
                counts[n]=c
                cases+=1
    assert eval_program([F(0)],F(3))[0]==0
    for e in (1,5,14,45):
        a=F(1,2**e)
        p=[F(0)]*17
        p[7],p[16]=F(1),a
        for r in (F(1),F(2),F(128)):
            _,q,D,L=kernel(p,4,r)
            assert q==[F(0)]*8+[F(1)]
            assert D[1]==-1/(16*a**3*r**5)
            assert a*L[2]==a*sq(D,2)==1/(256*a**5*r**10)
    print(json.dumps(dict(status='PASS',nonzero_targets=cases,zero_checked=True,
         rational_points_per_target=17,products=counts,cancellation_cases=12)))
if __name__=='__main__': main()
