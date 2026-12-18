"""Algebraic checks for the degree-16 four-product parameterization and Jacobian rank."""
from fractions import Fraction
from pathlib import Path
import json
import numpy as np
from numpy.polynomial import Polynomial as Poly
from numpy.polynomial import chebyshev as cheb

def run():
    seed=20261212
    rng=np.random.default_rng(seed)
    nodes=np.cos(np.arange(17)*np.pi/16)
    V=cheb.chebvander(nodes,16)
    worst={}
    def check(key,x,y,tol=5e-10):
        e=float(np.linalg.norm(x-y)/max(1,np.linalg.norm(x),np.linalg.norm(y)))
        worst[key]=max(worst.get(key,0.),e)
        if not e<=tol:raise ArithmeticError((key,e))
    def features(theta):
        h,*_=theta
        t=nodes+h
        q=t**8+np.polynomial.polynomial.polyval(t,theta[1:8])
        s,u,w=theta[-3:]
        delta=s*t**4+u*t*t+w*t
        return np.stack([q*q-delta**2+s*s*q,t**0,t,t*t,t**4],axis=1)
    def coeff(z):
        return np.linalg.solve(V,features(z[:11])@z[11:])
    # Explicit regular point in the proof. Complex step differentiates the coefficient map.
    pt=np.zeros(16)
    pt[4]=pt[8]=pt[11]=1
    jac=np.stack([np.imag(coeff(pt+1j*1e-24*v))/1e-24 for v in np.eye(16)],axis=1)
    rank=int(np.linalg.matrix_rank(jac))
    if jac.shape!=(17,16) or rank!=16:raise ValueError("rank at regular point")
    nfit=64
    for _ in range(nfit):
        theta=.15*rng.normal(size=11)
        Phi=features(theta)
        M=rng.normal(size=(24,17))
        G=M.T@M/len(M)+.3*np.eye(17)
        R=np.linalg.cholesky(G).T
        target=rng.normal(size=17)
        b=R@target
        D=R@np.linalg.solve(V,Phi)
        Q,H=np.linalg.qr(D,mode="reduced")
        weights=np.linalg.solve(H,Q.T@b)
        c=coeff(np.r_[theta,weights])
        proj=(np.eye(17)-Q@Q.T)@b
        check("reduced_residual",R@(c-target),-proj)
        check("weights",weights,np.linalg.lstsq(D,b,rcond=None)[0])
        check("gram_loss",(c-target)@G@(c-target),proj@proj)
        # Centered monic coefficient of y^7, independent of the five readouts.
        q=Poly([*theta[1:8],0.,1.])
        s,u,w=theta[8:]
        delta=Poly([0.,w,u,0.,s])
        gain=q*q-delta*delta+s*s*q
        b0,b1,b2,b3,b4,b5,b6=theta[1:8]
        check("forced_coefficient",gain.coef[7],2*(b1*b6+b2*b5+b3*b4))
        # Fix a feasible high block and solve conditionally, without assuming real feasibility below.
        shift=c-target
        low=np.linalg.solve(R[:7,:7],-R[:7,7:]@shift[7:])
        candidate=np.r_[low,shift[7:]]
        check("conditional_stationarity",(G@candidate)[:7],np.zeros(7))
        check("conditional_direct",low,np.linalg.lstsq(R[:,:7],-R[:,7:]@shift[7:],rcond=None)[0])
        check("conditional_residual",R@candidate,np.r_[np.zeros(7),R[7:,7:]@shift[7:]])
        check("unchanged_high_powers",cheb.cheb2poly(target+candidate)[7:],cheb.cheb2poly(c)[7:])
    nc=0
    for n,N in [(7,7),(11,17),(16,32),(37,37)]:
        for _ in range(4):
            Y=rng.normal(size=(n,N))
            lam,U=np.linalg.eigh(Y@Y.T)
            gain=lambda a:1/(1+a)
            W=U*np.sqrt(gain(lam))
            ref=(W@W.T)@Y
            check("two_dense_products",ref,U@(gain(lam)[:,None]*(U.T@Y)))
            L,d,Vt=np.linalg.svd(Y,full_matrices=False)
            check("svd_reconstruction",ref,(L*(d*gain(d*d)))@Vt)
            budget=3*n*n*N
            middle=budget+(Fraction(4,3)+2+1)*n**3
            if not budget+4*n**3<middle<budget+5*n**3:raise ArithmeticError('product ordering')
            nc+=1
    return dict(status="PASS",scope="Algebra on constructed examples, no timings or new data.",
                seed=seed,regular_point_jacobian=list(jac.shape),rank=rank,
                coefficient_trials=nfit,reference_trials=nc,maximum_scaled_errors=worst)
if __name__=="__main__":
    result=run()
    target=Path(__file__).resolve().parents[1]/"paper/ieee_access_final/audit/r31_coordinates.json"
    target.parent.mkdir(exist_ok=True,parents=True)
    target.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print(result)
