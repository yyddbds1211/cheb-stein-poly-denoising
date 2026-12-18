"""Frozen R3 design. This module and verify_results.py do not require CUDA."""
from pathlib import Path
from hashlib import sha256
import json

REV = "R3-paired-1"
ROOT = Path(__file__).resolve().parent
ORIGINAL = ("cheb_stein_v8", "cheb_stein_rie", "poly_rie_kernels", "paper_circuits",
            "bench_large_scale_gpu","bench_large_scale_phase2_gpu")
FILES = tuple(n+".py" for n in (*ORIGINAL,"design","matched","run_pairs","verify_results"))
PROFILES = {
    "asymmetric": [(0.12,0.30,0.55), (0.85,1.08,0.32), (2.15,2.55,0.13)],
    "equal_two_band": [(0.18,0.38,0.50), (1.35,1.65,0.50)],
    "near_low_rank": [(0.01,0.09,0.95), (0.50,1.50,0.05)],
    "narrow": [(0.90,1.10,1.0)]
}
ARMS = ("P16","C16","P12","Auto")
# Apply a fixed C16 solution using six products for a numerical and timing check.
APPLY = ARMS + ("C16via6",)
FIXED = dict(base_seed=2026121200, FP="float64 or complex128", tf32=False,
             degree=16, kappa=0.35, epsilon=1e-12, width=2, steps=8,
             margin=1.025, sentinel=1.02, expand=1.08, retries=3,
             eps_tier=1e-3, eps_deg=5e-4, eps_vp=5e-4, vp_fev=80,
             vp_starts=2, vp_tol=1e-9, numerical_alert=1e-7, threads=4,
             exact_ridge="use the same Q as the probe fit")
def digest(b):
    return sha256(b).hexdigest()
def dump(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",",":"))+"\n").encode("utf-8")
def sources():
    return {n:digest((ROOT/n).read_bytes()) for n in FILES}
def plan(suite):
    specs = []
    def add(i, prior, n, N, v, beta=1, Q=8, draws=32, timed=4, exact=4, warm=2, reps=7):
        specs.append(dict(id=i, label=f"{suite}-{i:02d}", prior=prior, n=n, N=N, v=v, beta=beta,
                          Q=Q, draws=draws, timed=timed, exact=exact, warm=warm, reps=reps))
    if suite=="smoke":
        add(0,"asymmetric",256,256,0.10,draws=2,timed=1,exact=2,warm=1,reps=2)
        add(1,"near_low_rank",192,288,0.10,2,draws=2,timed=1,exact=2,warm=1,reps=2)
    elif suite=="core":
        for j,p in enumerate(PROFILES):
            for k,v in enumerate((0.01,0.10,0.50)):
                add(10+3*j+k,p,3072,3072,v)
        for j,p in enumerate(("asymmetric","near_low_rank")):
            for beta in (1,2):
                add(22+2*j+beta-1,p,2048,3072,0.10,beta,draws=24)
    elif suite=="large":
        for j,p in enumerate(("asymmetric","near_low_rank")):
            add(30+j,p,6144,6144,0.10,draws=8,timed=8,exact=1,warm=3,reps=9)
    elif suite=="probe":
        for j,p in enumerate(("asymmetric","near_low_rank")):
            for k,q in enumerate((4,8,32)):
                add(40+3*j+k,p,3072,3072,0.10,Q=q,draws=16,timed=0,exact=16,warm=0,reps=0)
    else:
        raise ValueError(suite)
    return specs
def trial_seed(spec, draw):
    # In the probe study only, reuse X, Y, start vector and prefix of probes across Q.
    i=spec["id"]
    if 40 <= i <= 45:
        i=40+3*((i-40)//3)
    return FIXED["base_seed"]+i*10000+10*draw
def record_name(s,draw):
    return f"rows/{s['label']}-{draw:03d}.json"
def settings(suite):
    return json.loads(dump(dict(version=REV,suite=suite,settings=FIXED,profiles=PROFILES,
                                cases=plan(suite),sources=sources())))
def rows(suite):
    return [(s,j) for s in plan(suite) for j in range(s['draws'])]
