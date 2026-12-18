"""Exact rational membership test and floating-point compiler for degree-16 circuits.
Coefficient vectors are indexed in first-kind Chebyshev order starting from degree zero.
"""
from fractions import Fraction as Fr
from math import comb
import numpy as np
from numpy.polynomial import chebyshev as cheb

def power_columns():
    columns=[[1],[0,1]]
    for k in range(2,17):
        u=[0]+[2*x for x in columns[-1]]
        for i,t in enumerate(columns[-2]):u[i]-=t
        columns.append(u)
    return columns

COL=power_columns()
def exact_minimum(coeff):
    """Exact rational arithmetic for binary64 inputs, with a separate lower-degree flag."""
    if len(coeff)!=17:raise ValueError("17 Chebyshev coefficients required")
    p=[Fr(0)]*17
    for a,col in zip(coeff,COL):
        q=Fr(a) if isinstance(a,(Fr,int)) else Fr.from_float(float(a))
        for i,v in enumerate(col):p[i]+=q*v
    degree=max((i for i,v in enumerate(p) if v),default=0)
    if degree!=16:return dict(degree=degree,minimum=None,test="outside_exact_degree_16")
    h=p[15]/(16*p[16])
    # a(y) = p(y-h)/p[16], with no rounding of the shift.
    hp=[(-h)**k for k in range(17)]
    a=[sum(comb(k,j)*p[k]*hp[k-j] for k in range(j,17))/p[16] for j in range(17)]
    if a[15] or a[16]!=1:raise ArithmeticError("centering")
    q=[Fr(0)]*8+[Fr(1)]
    def residual(i):return a[i]-sum(q[j]*q[i-j] for j in range(max(0,i-8),min(i,8)+1))
    for k in range(14,7,-1):q[k-8]=residual(k)/2
    def result(n,msg):return dict(degree=degree,minimum=n,test=msg)
    if residual(7):return result(5,"nonzero_seventh_residual")
    d6,d5,d3=map(residual,[6,5,3])
    if not d6 and not d5:return result(4,"s_zero")
    A=q[6]*q[5]-2*q[3]
    B=2*d3-q[6]*d5-q[5]*d6
    C=d6*d5
    # A positive root exists iff the discriminant is nonnegative and
    # the real roots have opposite signs or positive sum. Include degenerate cases.
    if A:pos=(B*B-4*A*C>=0 and (C*A<0 or B*A<0))
    elif B:pos=(C*B<0)
    else:pos=not C
    return result(4,"positive_square") if pos else result(5,"no_positive_square")

def cubic(a,b):
    """Powers z^0..z^3 of the coefficient of y^3 modulo y^4+b*y^2+z*y.
    Requires centered monic input of exact degree 16.
    """
    return [a[3]-b*a[5]+b**2*a[7]-b**3*a[9]+b**4*a[11]-b**5*a[13],
            -a[6]+2*b*a[8]-3*b**2*a[10]+4*b**3*a[12]-5*b**4*a[14]+6*b**5,
            a[9]-3*b*a[11]+6*b**2*a[13],
            -a[12]+4*b*a[14]-10*b*b]

def divide(a,b,z):
    u=a.copy()
    for k in range(len(a)-1,3,-1):
        u[k-2]-=b*u[k]
        u[k-3]-=z*u[k]
    return u[4:],u[:4]

def roots(ascending):
    a,b,c,d=map(np.longdouble,ascending)
    if not d:return []
    vals=np.roots(np.asarray([d,c,b,a],dtype=np.float64))
    real=[]
    for w in vals:
        if abs(w.imag)>1e-8*max(1.,abs(w.real)):continue
        z=np.longdouble(w.real)
        for _ in range(3):
            r=((d*z+c)*z+b)*z+a
            g=(3*d*z+2*c)*z+b
            if g==0 or r==0:break
            q=z-r/g
            if abs(((d*q+c)*q+b)*q+a)>abs(r):break
            z=q
        if np.isfinite(z) and z not in real:real.append(z)
    return sorted(real,key=lambda v:(abs(v),v))

def candidate(q,h,lead,b,z1,z2,r1,r2):
    r=q[6]/2+1
    l=q[6]/2-1
    a=(r*q[5]-q[3])/2
    f=q[5]-a
    # Ordered program for five products. r1 and r2 are quadratic remainders.
    return list(map(float,[h,lead,b,z1,z2,r,a,l,f,q[4]-r*l,q[2]-a*f,q[1],q[0],*r2[:3],*r1[:3]]))

def scalar(program,t):
    h,lead,b,z1,z2,r,a,l,f,k4,k2,k1,k0,i0,i1,i2,j0,j1,j2=program
    y=t+h
    y2=y*y
    y4=y2*y2
    q8=(y4+r*y2+a*y)*(y4+l*y2+f*y)+k4*y4+k2*y2+k1*y+k0
    q12=q8*(y4+z2*y)+i2*y2+i1*y+i0
    return lead*(q12*(y4+b*y2+z1*y)+j2*y2+j1*y+j0)

GRID=np.cos(np.arange(129)*np.pi/128)
V=cheb.chebvander(GRID,16)
POW=np.zeros((17,17),np.longdouble)
for _j,_col in enumerate(COL):POW[:len(_col),_j]=_col
BIN=np.array([[comb(k,j) for k in range(17)] for j in range(17)],np.longdouble)
EXP=np.maximum(0,np.arange(17)[None,:]-np.arange(17)[:,None])
THRESHOLD=1e-9
def compile5(coeff):
    """Try immutable input coefficients. No perturbation or higher-degree substitution.
    Reject unstable scalar representations. A None program instructs the caller to
    use the six-product Chebyshev evaluator on exactly the original coefficients.
    """
    c=np.asarray(coeff,dtype=np.float64)
    if c.shape!=(17,) or not np.isfinite(c).all():raise ValueError("invalid P16 vector")
    def failure(reason,attempts=0):
        return dict(program=None,products=6,reason=reason,tried=attempts,grid_rel=None)
    if c[-1]==0:return failure("lower_degree")
    tried=0
    with np.errstate(invalid="raise",over="raise",divide="raise",under="ignore"):
        try:
            p=POW@c.astype(np.longdouble)
            lead=p[16]
            h=p[15]/(16*lead)
            if abs(h)>4:return failure("large_shift")
            powers=(-h)**np.arange(17)
            a=(BIN*powers[EXP])@(p/lead)
            a[15]=0
            a[16]=1
            ref=V@c
            norm=max(float(np.max(np.abs(ref))),1e-300)
            for b in (0,1,-1):
                for z1 in roots(cubic(a,b)):
                    q12,r1=divide(a,b,z1)
                    for z2 in roots([q12[3],-q12[6],q12[9],-1]):
                        tried+=1
                        q,r2=divide(q12,0,z2)
                        model=candidate(q,h,lead,b,z1,z2,r1,r2)
                        if not np.isfinite(model).all():continue
                        dev=float(np.max(np.abs(scalar(model,GRID)-ref)))/norm
                        if dev<=THRESHOLD:
                            return dict(program=model,products=5,reason="grid_pass",
                                        tried=tried,grid_rel=dev)
            return failure("no_accepted_factorization",tried)
        except (ArithmeticError, np.linalg.LinAlgError,ValueError):
            return failure("floating_point_exception",tried)
