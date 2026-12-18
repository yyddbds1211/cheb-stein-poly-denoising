"""Root-free five-product realization for real polynomials of exact degree sixteen.

Accepts real coefficients in increasing power or first-kind Chebyshev order and
computes circuit parameters in exact rational arithmetic.
"""
from fractions import Fraction as F
from math import comb
from typing import NamedTuple

def translate(a, h):
    """Coefficients of p(t+h)."""
    return [sum(a[i]*comb(i,j)*h**(i-j) for i in range(j,len(a))) for j in range(len(a))]

def power_from_chebyshev(c):
    """Use T0=1, T1=t, T(k+1)=2t T(k)-T(k-1)."""
    a, b = [F(1)], [F(0), F(1)]
    p=[F(0)]*len(c)
    for x in c:
        for i,v in enumerate(a):p[i]+=F(x)*v
        d=[F(0)]+[2*v for v in b]
        for j,v in enumerate(a):d[j]-=v
        a,b=b,d
    return p

class Circuit(NamedTuple):
    scale:F
    h:F
    q:tuple
    D:tuple
    L4:tuple

def compile5(coefficients, basis="power"):
    """Compile p(t) = scale*((q-D)(q+D)+q+L4) with y=t+h."""
    p=[F(x) for x in coefficients]
    if basis=='chebyshev':p=power_from_chebyshev(p)
    elif basis!='power':raise ValueError("basis must be power or chebyshev")
    if len(p)!=17 or not p[16]:raise ValueError("expected exact degree sixteen")
    a=p[16]
    h=p[15]/(16*a)
    P=[v/a for v in translate(p,-h)]
    if P[15] or P[16]!=1:raise ArithmeticError("failed to center")
    def square(c,k):
        return sum((c[i]*c[k-i] for i in range(max(0,k-len(c)+1),min(k+1,len(c)))),F(0))
    q=[F(0)]*8+[F(1)]
    for k in range(14,7,-1):
        q[k-8]=(P[k]-square(q,k))/2
    d=[P[j]-square(q,j) for j in range(8)]
    u3=(q[7]-d[7])/2
    u2=(q[6]-d[6]-u3*u3)/2
    u1=(q[5]-d[5]-2*u3*u2)/2
    D=[F(0),u1,u2,u3,F(1)]
    L=[d[j]-q[j]+square(D,j) for j in range(5)]
    return Circuit(a,h,tuple(q),tuple(D),tuple(L))

def evaluate(c,T,I,product,scalar=lambda x:x):
    """Set I to the identity and product(A,B) to matrix multiplication.
    Use scalar=float for ordinary float64 arrays. Scalar products, linear
    combinations and the identity are free in the manuscript's cost model.
    """
    a,h,q,D,L=c
    y=T+scalar(h)*I
    y2=product(y,y)
    y3=product(y2,y)
    y4=product(y2,y2)
    basis=(I,y,y2,y3,y4)
    def low(coef):
        return sum((scalar(coef[k])*basis[k] for k in range(1,5)),scalar(coef[0])*I)
    Q=product(y4,y4+scalar(q[6])*y2+scalar(q[5])*y)+low(q)
    W=low(D)
    return scalar(a)*(product(Q-W,Q+W)+Q+low(L))
