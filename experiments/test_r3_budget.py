"""Algebraic checks for product-budget polynomial families and excess fitting loss identities."""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import json
import numpy as np
from numpy.polynomial import chebyshev as ch

def check(ok,msg):
    if not ok: raise AssertionError(msg)

def moment_identity():
    # In the eigenbasis the weights of a normalized probe are nonnegative and sum to one.
    # Let the scale depend on the same weights, then use exact rational arithmetic.
    x=[F(0),F(1,7),F(1,3),F(2,3),F(4,5),F(1)]
    cases=0
    for row in [[1,3,0,4,2,5],[6,1,4,5,2,0],[0,1,1,2,0,0],[1,1,1,1,1,1]]:
        w=[F(j,sum(row)) for j in row]
        moments=[sum(z*(u**r) for z,u in zip(w,x)) for r in range(34)]
        a=2/(1+moments[1]/2)  # 2/Bhat^2
        t=[a*u-1 for u in x]
        modes=[[F(1)]*len(x),t]
        coeff=[[F(1)],[-F(1),a]]
        for k in range(2,34):
            modes.append([2*b*s-v for b,s,v in zip(t,modes[-1],modes[-2])])
            r=[F(0)]*(k+1)
            for j,c in enumerate(coeff[-1]):
                r[j]-=2*c
                r[j+1]+=2*a*c
            for j,c in enumerate(coeff[-2]):r[j]-=c
            coeff.append(r)
        for order,p in enumerate(coeff):
            lhs=sum(c*moments[j] for j,c in enumerate(p))
            rhs=sum(z*u for z,u in zip(w,modes[order]))
            check(lhs==rhs,('probe moments',row,order))
            cases+=1
        for j,k in [(0,0),(0,16),(4,12),(12,15),(16,16)]:
            lhs=sum(c*d*moments[i+h+1] for i,c in enumerate(coeff[j]) for h,d in enumerate(coeff[k]))
            rhs=sum(z*u*b*s for z,u,b,s in zip(w,x,modes[j],modes[k]))
            check(lhs==rhs,('probe Gram',row,j,k))
            cases+=1
    return cases

def circuit_space(gen):
    # Map a fixed set of nonlinear coordinates to the five linear columns in the theorem.
    x=np.cos(np.pi*np.arange(17)/16.)
    y=x+gen.uniform(-.08,.08)
    b=gen.normal(size=7)*.06
    h,t,u=gen.normal(size=3)*.08
    g=y**8+np.polynomial.polynomial.polyval(y,b)
    dz=h*y**4+t*y**2+u*y
    vals=np.column_stack([(g-dz)*(g+dz)+h*h*g,np.ones_like(y),y,y*y,y**4])
    return np.linalg.solve(ch.chebvander(x,16),vals)

def same_fit(seed=20261212):
    gen=np.random.default_rng(seed)
    worst={}
    counts=Counter()
    def match(key,left,right):
        delta=abs(float(left)-float(right))/(1.+max(abs(float(left)),abs(float(right))))
        worst[key]=max(worst.get(key,0.),delta)
        check(delta<5e-10,(key,delta,left,right))
    def squared(z):return float(np.vdot(z,z).real)
    for beta in [1,2]:
        def sample(*shape):
            a=gen.standard_normal(shape)
            if beta==2:a=(a+1j*gen.standard_normal(shape))/np.sqrt(2)
            return a
        for j in range(32):
            n=27+j%5
            N=n if j%2 else n+9
            Q=(2,4,8,16)[(j//2)%4]
            U=np.linalg.qr(sample(n,n))[0]
            V=np.linalg.qr(sample(N,n))[0]
            s=np.cos(np.pi*(np.arange(n)+.48)/(2*n))
            Y=(U*s)@V.conj().T
            clean=.72*Y+.15*sample(n,N)/np.sqrt(N)
            # Freeze a scale after seeing the probes. No conditional unbiasedness is presumed.
            symbols=[1.,-1.] if beta==1 else [1.,-1.,1j,-1j]
            probes=gen.choice(symbols,size=(n,Q))
            w=(np.abs(U.conj().T@probes)**2).sum(axis=1)/(n*Q)
            B=1+.025*abs(float(w@(s*s)-np.mean(s*s)))
            T=ch.chebvander(2*s*s/(B*B)-1,16)
            W=s[:,None]*T
            gram=W.T@(w[:,None]*W)
            eps=1e-12 if j%3 else .01
            penalty=eps+.35*.1**2*np.arange(17)**2/n*(1/Q+1/n)
            G=gram+np.diag(penalty)
            R=np.linalg.cholesky(G).T
            L=circuit_space(gen)
            # Designed right sides exercise both branches. They do not use clean.
            rhs=G@(L@np.array([.4,.5,.1,.1,.01])) if j%4<2 else gram[0]+.03*gen.standard_normal(17)
            c16=np.linalg.solve(G,rhs)
            c12=np.pad(np.linalg.solve(G[:13,:13],rhs[:13]),(0,4))
            trial=c12.copy()
            if (j//4)%2:trial[12]+=.004*(-1)**j
            fit=L@np.linalg.lstsq(R@L,R@c16,rcond=None)[0]
            gap=lambda c:squared(R@(c-c16))
            score=lambda c:c@G@c-2*rhs@c
            adjustment=squared(R@(trial-c12))
            match('fallback_orthogonality',gap(trial),gap(c12)+adjustment)
            match('adjusted_score',score(trial)-score(c12),adjustment)
            keep=fit if gap(fit)<gap(trial) else trial
            check(gap(keep)<=gap(c12)+adjustment+1e-10,'selection inequality')
            counts['kept_circuit' if keep is fit else 'kept_twelve']+=1
            counts['complex' if beta==2 else 'real']+=1
            # Row errors from matrix products, independent of the fitted metric.
            def output(c):return (U*(W@c))@V.conj().T
            residual=output(c16)-clean
            for c in [fit,trial,keep]:
                H=output(c)
                change=H-output(c16)
                u=squared(change)/n
                cross=2*np.vdot(change,residual).real/n
                diff=(squared(H-clean)-squared(residual))/n
                D=gap(c)
                match('finite_error',diff,D+(u-D)+cross)
                match('fitted_distance',score(c)-score(c16),D)
                unpen=lambda z:z@gram@z-2*rhs@z
                match('penalty_correction',unpen(c)-unpen(c16),D+penalty@(c16**2-c**2))
                counts['error_identities']+=1
            # A finite weighted projection analogue with a prescribed nonlinear response.
            response=s*np.exp(-s*s)*np.cos(14*s)
            p=np.linalg.lstsq(W,response,rcond=None)[0]
            low=np.pad(np.linalg.lstsq(W[:,:13],response,rcond=None)[0],(0,4))
            family=L@np.linalg.lstsq(W@L,response,rcond=None)[0]
            loss=lambda c:squared(W@c-response)/n
            match('nested_projection',loss(low)-loss(p),squared(W@(low-p))/n)
            d=min(loss(low),loss(family))-loss(p)
            check(-1e-12<=d<=loss(low)-loss(p)+1e-12,'nested bound')
            counts['finite_projections']+=1
    check(min(counts['kept_circuit'],counts['kept_twelve'])>0,'both branches')
    return dict(seed=seed,counts=dict(counts),max_scaled_residual=worst)

def run():
    return dict(status='PASS',scope='Algebra only, with constructed inputs. No empirical claims or asymptotic tests.',
                exact_rational_checks=moment_identity(),**same_fit())

if __name__=='__main__':
    answers=run()
    target=Path(__file__).resolve().parents[1]/'paper'/'ieee_access_final'/'audit'/'r3_budget.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes((json.dumps(answers,indent=2,allow_nan=False)+'\n').encode())
    print(answers)
