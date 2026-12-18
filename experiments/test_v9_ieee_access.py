"""Small-matrix algebraic checks for the Chebyshev-Stein divergence identity and probe variance bounds."""
from itertools import product
import numpy as np
from numpy.polynomial import chebyshev as ch,polynomial as pl
from math import sqrt
from bind_v9_ieee_access import FINAL,dump,require

SEED=20261211

def operators(j):
    u=np.arange(j+1)
    c=2.-(u==0)
    h=u[:,None]+u[None,:]
    K=(c[:,None]*c[None,:])*((h<j)+.5*(h==j))
    if j==0: K[0,0]=1
    d=j*(2.-(u==0)-(u==j))
    return d,K

def delta(s,B,N,beta,j):
    t=2*(s/B)**2-1
    tau=ch.chebvander(t,j).mean(0)
    d,K=operators(j)
    return (1-len(t)/N)*tau[-1]+(2-beta)/N*(d@tau)+len(t)/N*tau@K@tau

def divided(t,j):
    # T_j and (1+t)T_j computed as functions, independently of the integer coefficients.
    T=ch.Chebyshev.basis(j)
    phi=T*(ch.Chebyshev([1,1]))
    x,y=np.broadcast_arrays(t[:,None],t[None,:])
    z=(x==y)
    D=np.zeros_like(x)
    D[z]=phi.deriv()(x[z])
    D[~z]=(phi(x[~z])-phi(y[~z]))/(x[~z]-y[~z])
    return T(t), (1+t)*T.deriv()(t), D

def probe_checks(gen):
    # Exhaust the probe alphabet. Enumerating every ordered tuple includes repeats of a vector.
    max_mean,max_variance,max_dd,max_cov=0.,0.,0.,0.
    tests=0
    for beta,C,cq in [(1,[1,-1],2),(2,[1,-1],2),(2,[1,-1,1j,-1j],1)]:
        n,N=3,5
        g=n/N
        m=gen.standard_normal((n,n))
        if beta==2: m=m+1j*gen.standard_normal((n,n))
        U=np.linalg.qr(m)[0]
        probes=np.array(list(product(C,repeat=n)))
        z=np.abs(probes@U.conj())**2
        w=z-1
        cov=w.T@w/len(w)
        max_cov=max(max_cov,np.linalg.eigvalsh(cov)[-1]/cq)
        for t in (np.array([-1.,-.375,.625]),np.array([-1.,-1.,.875]),np.array([-1.,.5,.5])):
            eta=1-t.max()
            s=np.sqrt(.5*(t+1))
            v=.45
            V=ch.chebvander(t,16)
            for Q in (2,3):
                indices=np.indices((len(probes),)*Q).reshape(Q,-1)
                for j in (0,1,2,3,4,8,12,16):
                    d,K=operators(j)
                    F=V[:,:j+1]
                    T,H,D=divided(t,j)
                    max_dd=max(max_dd,np.max(np.abs(D-F@K@F.T)),np.max(np.abs(H-F@d)))
                    b=(1-g)*T+(2-beta)*H/N+2*g*D.mean(axis=1)
                    exact=v*v*(b@cov@b/(Q*n*n)+2*g*g*np.trace(cov@D@cov@D.T)/(Q*(Q-1)*n**4))
                    tau=z@F/n
                    first=(1-g)*tau[:,-1]+(2-beta)*(tau@d)/N
                    pair=tau@K@tau.T
                    score=first[indices].mean(axis=0)
                    for i in range(Q):
                        for h in range(Q):
                            if i!=h: score+=g/(Q*(Q-1))*pair[indices[i],indices[h]]
                    avg=score.mean()
                    observed=np.var(v*score)
                    max_mean=max(max_mean,abs(avg-delta(s,1.,N,beta,j)))
                    max_variance=max(max_variance,abs(observed-exact))
                    R=j*sqrt((2-eta)/eta)
                    L=1+R
                    a=1-g+(2-beta)*R/N+2*g*L
                    bound=cq*v*v*a*a/(Q*n)+2*cq**2*v*v*g*g*L*L/(Q*(Q-1)*n*n)
                    require(observed<=bound+2e-12 and (j!=0 or observed<1e-24),'one-sided variance')
                    tests+=1
    require(max_dd<3e-11 and max_cov<1+1e-12 and max_mean<1e-11 and max_variance<1e-11,'variance identities')
    return dict(cases=tests,max_mean_error=float(max_mean),max_variance_error=float(max_variance),
                max_algebra_error=float(max_dd),largest_covariance_norm_over_cq=float(max_cov))

def differential_checks(gen):
    # Differentiate the matrix recurrence directly, one real coordinate at a time.
    err=0.
    tests=0
    for n,N in ((3,3),(3,5),(4,6)):
        for beta in (1,2):
            def mat(n):
                x=gen.standard_normal((n,n))
                if beta==2:x=x+1j*gen.standard_normal((n,n))
                return np.linalg.qr(x)[0]
            for s in (np.linspace(0.,1,n),np.asarray([0.,.6,.6]+[0.]*(n-3)),np.zeros(n)):
                Y=(mat(n)*s)@mat(N)[:,:n].conj().T
                B=1.
                Z=2*(Y@Y.conj().T)/(B**2)-np.eye(n)
                tr=np.zeros(17)
                for r,k in product(range(n),range(N)):
                    for h in ([1,1j] if beta==2 else [1]):
                        dY=np.zeros_like(Y)
                        dY[r,k]=h
                        dZ=2*(dY@Y.conj().T+Y@dY.conj().T)/(B**2)
                        A=[Y,Z@Y]
                        dA=[dY,Z@dY+dZ@Y]
                        for j in range(2,17):
                            dA.append(2*Z@dA[-1]+2*dZ@A[-1]-dA[-2])
                            A.append(2*Z@A[-1]-A[-2])
                        tr+=[np.real(np.conj(h)*p[r,k]) for p in dA]
                pred=np.array([delta(s,B,N,beta,j) for j in range(17)])
                err=max(err,np.max(np.abs(tr/(n*N*beta)-pred)))
                tests+=17
    require(err<5e-9,'finite divergence')
    return dict(cases=tests,max_absolute=float(err))

def solver_checks(gen):
    # SVD-free analytic derivatives evaluated against re-solved central differences.
    t=np.cos(np.pi*np.arange(17)/16)
    V=ch.chebvander(t,16)
    def feat(z):
        y=t+z[0]
        q=y**8+pl.polyval(y,z[1:8])
        s,h,u=z[8:]
        d=s*y**4+h*y**2+u*y
        F=np.stack([q*q-d*d+s*s*q,y**0,y,y*y,y**4],axis=1)
        jac=np.zeros((11,17,5))
        jac[0,:,1:]=np.stack([0*y,1+0*y,2*y,4*y**3],axis=1)
        jac[0,:,0]=(2*q+s*s)*(8*y**7+pl.polyval(y,pl.polyder(z[1:8])))-2*d*(4*s*y**3+2*h*y+u)
        for k in range(7):jac[k+1,:,0]=(2*q+s*s)*y**k
        jac[8,:,0]=-2*d*y**4+2*s*q
        jac[9,:,0]=-2*d*y*y
        jac[10,:,0]=-2*d*y
        return F,jac
    err=gap=0.
    for _ in range(14):
        X=gen.normal(size=(30,17))/np.sqrt(30)
        R=np.linalg.cholesky(X.T@X+.1*np.eye(17)).T
        v=gen.normal(size=17)
        target=R@v
        W=R@np.linalg.inv(V)
        z=gen.normal(scale=.15,size=11)
        def res(z):
            F,_=feat(z)
            A=W@F
            return A@np.linalg.lstsq(A,target,rcond=None)[0]-target
        F,J=feat(z)
        A=W@F
        U,H=np.linalg.qr(A,mode='reduced')
        alpha=np.linalg.solve(H,U.T@target)
        r=A@alpha-target
        q=np.linalg.solve(V,F@alpha)
        objective=lambda c:np.linalg.norm(R@c)**2-2*(R@c)@target
        gap=max(gap,abs(objective(q)-objective(v)-r@r))
        for k,unit in enumerate(np.eye(11)):
            D=W@J[k]
            analytic=(np.eye(17)-U@U.T)@D@alpha-U@np.linalg.solve(H.T,D.T@r)
            eps=1e-6
            direct=(res(z+eps*unit)-res(z-eps*unit))/(2*eps)
            err=max(err,np.linalg.norm(analytic-direct)/max(np.linalg.norm(direct),1.))
    require(err<4e-7 and gap<1e-10,'variable projection')
    return dict(derivatives=14*11,largest_scaled_error=float(err),cholesky_abs=float(gap))

def families(gen):
    # Assemble arbitrary centered monic polynomials of degrees 8, 10, and 12.
    largest=0.
    trials=0
    def octic(c):
        r=c[6]/2+1
        ell=c[6]/2-1
        a=(r*c[5]-c[3])/2
        b=c[5]-a
        p=pl.polymul([0,a,r,0,1],[0,b,ell,0,1])
        p[[0,1,2,4]]=c[[0,1,2,4]]
        return p
    for d in (8,10,12):
        for _ in range(120):
            coef=np.r_[gen.normal(scale=.5,size=d-1),0.,1.]
            if d==8:
                approx=octic(coef)
            else:
                if d==12:
                    roots=np.roots([1,-coef[9],coef[6],-coef[3]])
                    r=min([t.real for t in roots if abs(t.imag)<1.e-10],key=abs)
                    divisor=[0,r,0,0,1]
                else:divisor=[0,0,1]
                quo,rem=pl.polydiv(coef,divisor)
                approx=pl.polyadd(pl.polymul(octic(quo),divisor),rem[:3])
            largest=max(largest,np.max(np.abs(approx-coef)))
            trials+=1
    require(largest<2.e-11,'circuit realization')
    return dict(cases=trials,maximum=float(largest))

def streaming(gen):
    largest=0.
    series=0.
    for _ in range(10):
        n,N=6,9
        Y=gen.normal(size=(n,N))+1j*gen.normal(size=(n,N))
        u=gen.normal(size=n)+1j*gen.normal(size=n)
        u/=np.linalg.norm(u)
        P=np.outer(u,u.conj())
        G=Y@Y.conj().T
        Z=Y-P@Y
        diff=Z@Z.conj().T-(G-P@G-G@P+(u.conj()@G@u)*P)
        largest=max(largest,np.max(np.abs(diff)))
        B=2.
        s=gen.uniform(0,B,size=n)
        tau=ch.chebvander(2*(s/B)**2-1,16).mean(0)
        for d in (1,4,8,16):
            for f in (1.02,1.1,1.3,1.5,2.):
                x=B*f
                w=2*f*f-1
                r=w-sqrt(w*w-1)
                err_bound=4*r**(d+1)/(B**2*sqrt(w*w-1)*(1-r))
                est=-2*(1+2*sum(tau[j]*r**j for j in range(1,d+1)))/(B**2*sqrt(w*w-1))
                exact=np.mean(1/(s*s-x*x))
                series=max(series,abs(est-exact)-err_bound)
    require(largest<2.e-12 and series<1.e-13,'streaming equations')
    return dict(gram_error=float(largest),excess_over_bound=float(series))

def product_law():
    # Pure algebra in the interior of the band. No empirical observations.
    err=0.
    cases=0
    for v in (.002,.02,.1,.2,1.,2.,10.):
        lo,hi=0.,1./3
        for j in range(80):
            u=(lo+hi)/2
            if v*u*(1-u)**2+3*u<1:lo=u
            else:hi=u
        edge=(lo+hi)/2
        zero=2/(v+sqrt(v*v+4*v))
        require(0<edge<zero and v*zero<1 and v*zero**2<1,'product edge and simple zero')
        for u in np.linspace(edge,zero,41)[1:-1]:
            gain=(1-v*u)/(1+v*u*u)
            x=(1/u+v*u)**2/(1+u)*(1-v*u*u/(1-v*u))
            s=sqrt(x)
            a=s*(1-gain)/(2*v)
            xi=complex(a,-sqrt(u-a*a))
            w=s-v*xi
            gx=xi/w
            residuals=(w*w*gx-1-w**4*gx**3,w*xi*(1-xi**2)-1,
                       abs(1-xi**2)**2-u*(1+u)/(1-v*u),
                       s-2*a*(1/u+v*u)/(1+u),s*gain-2*w.real+s)
            err=max(err,max(abs(t) for t in residuals))
            cases+=1
    require(err<5e-11,'square Gaussian product law')
    return dict(interior_cases=cases,max_abs_residual=err)

def run():
    rng=np.random.default_rng(SEED)
    return dict(seed=SEED,divergence=differential_checks(rng),probes=probe_checks(rng),
                circuits=families(rng),solver=solver_checks(rng),streaming=streaming(rng),product=product_law())

if __name__=='__main__':
    report=run()
    dump(FINAL/'audit/algebra.json',report)
    print(report)
