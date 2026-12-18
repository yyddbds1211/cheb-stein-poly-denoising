"""Algebraic equivalence checks for shifted Chebyshev four-product realizations."""
from fractions import Fraction as F
from pathlib import Path
import json, zipfile
import numpy as np

def weights(a,b,c,d,L):
    # a + b*y + c*y^2 + d*y^4 with y=L*z, in 1,z,T2(z),T4(z).
    return (a+c*L**2/2+3*d*L**4/8,b*L,c*L**2/2+d*L**4/2,d*L**4/8)

def circuit(t,g,shifted=True):
    """Scalar grid or a real square symmetric matrix with spectrum in [-1,1]."""
    I=np.eye(t.shape[0],dtype=t.dtype) if t.ndim==2 else t.dtype.type(1)
    def prod(a,b):return a@b if t.ndim==2 else a*b
    L=1+abs(g['shift'])
    y=t+I*g['shift']
    if shifted:
        z=y/L
        e2=2*prod(z,z)-I
        e4=2*prod(e2,e2)-I
    else:
        z=y
        e2=prod(z,z)
        e4=prod(e2,e2)
    def lin(a,b,c,d):
        if shifted:a,b,c,d=weights(a,b,c,d,L)
        return a*I+b*z+c*e2+d*e4
    r,l,m,n=g['factors']
    q=prod(lin(0,m,r,1),lin(0,n,l,1))+lin(*g['readout8'])
    s,t1,u=g['delta']
    delta=lin(0,u,t1,s)
    return g['leading']*(prod(q-delta,q+delta)+s*s*q)+lin(*g['affine'])

def main(root):
    summary=[]
    grid=np.linspace(-1.,1.,4097)
    matrix=np.array([[.25,.20,-.11],[.20,-.03,.51],[-.11,.51,.25]])
    eig,V=np.linalg.eigh(matrix)
    assert max(abs(eig))<1
    fcheck=0
    for name in sorted(root.glob('R3-paired-1*.zip')):
        with zipfile.ZipFile(name) as arc:
            for key in sorted(x for x in arc.namelist() if x.startswith('rows/') and x.endswith('.json')):
                v=json.loads(arc.read(key))['methods']['C16']
                g=v['graph']
                assert g['degree']==16
                h=g['shift']
                r,l,m,n=g['factors']
                s,t,u=g['delta']
                # Verify each of five linear combinations in exact rational arithmetic.
                for row in [(0,m,r,1),(0,n,l,1),g['readout8'],(0,u,t,s),g['affine']]:
                    a,b,c,d=map(F,row)
                    L=1+abs(F(h))
                    w,x,y,z=weights(a,b,c,d,L)
                    assert (w-y+z,x,2*y-8*z,8*z)==(a,b*L,c*L**2,d*L**4)
                    fcheck+=1
                ref=np.polynomial.chebyshev.chebval(grid,v['coef'])
                ref_m=(V*np.polynomial.chebyshev.chebval(eig,v['coef']))@V.T
                row={'id':Path(key).stem,'h':h,'factor_product':m*n,'quadratic_readout':g['readout8'][2],
                     'quadratic_sum':m*n+g['readout8'][2]}
                for b,desc in [(False,'power'),(True,'shifted')]:
                    pred=circuit(grid,g,b)
                    y=circuit(matrix,g,b)
                    row[desc]=float(np.max(np.abs(pred-ref))/np.max(np.abs(ref)))
                    row['matrix_'+desc]=float(np.linalg.norm(y-ref_m)/np.linalg.norm(ref_m))
                    assert np.isfinite(pred).all() and np.isfinite(y).all()
                summary.append(row)
    assert len(summary)==112 and fcheck==560
    bad,=[r for r in summary if r['id']=='probe-45-006']
    assert round(bad['h'],3)==-.176 and round(bad['quadratic_sum'])==-1545
    assert all(round(abs(bad[k])*1e-12,2)==1.17 for k in ('factor_product','quadratic_readout'))
    return {'scope':'FP64 CPU diagnostic. No TF32 or GPU inference. Both evaluations use the same graph. The scalar metric divides the largest absolute grid error by the largest absolute value of the saved Chebyshev series on 4097 equally spaced points. The matrix metric is relative Frobenius error on one fixed 3 by 3 symmetric matrix.',
            'graphs':len(summary),'exact_linear_changes':fcheck,'probe-45-006':bad,
            'maxima':{k:max(r[k] for r in summary) for k in ('power','shifted','matrix_power','matrix_shifted')},
            'medians':{k:float(np.median([r[k] for r in summary])) for k in ('power','shifted','matrix_power','matrix_shifted')}}
if __name__=='__main__':
    print(json.dumps(main(Path(__file__).resolve().parent/'r3_paired'/'results'),indent=2,allow_nan=False))
