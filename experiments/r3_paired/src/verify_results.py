"""R3 offline checker. Loads result JSON/CSV only. Never executes code from a returned ZIP."""
import argparse, csv, io, json, math, statistics as stat, zipfile
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from design import (FIXED,ARMS,APPLY,digest,dump,settings,rows,plan,trial_seed,record_name,REV)

def require(x,msg):
    if not x:raise ValueError(msg)
def close(x,y,atol=3e-11,rtol=1e-8):
    return bool(np.allclose(x,y,rtol=rtol,atol=atol))
def parse(b):
    def reject(s):raise ValueError(f"Invalid number: {s}")
    obj=json.loads(b,parse_constant=reject)
    dump(obj)  # catches overflows such as 1e400
    return obj
def table(records):
    out=io.StringIO(newline="")
    w=csv.DictWriter(out,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return out.getvalue().encode("utf-8")
def mean(x):return float(stat.mean(x))
def summary(x):
    v=list(x);d=mean(v);n=len(v)
    se=stat.stdev(v)/math.sqrt(n)
    half=float(student.ppf(.975,n-1))*se
    return dict(delta=d,se=se,lo95=d-half,hi95=d+half,lower_count=sum(a<0 for a in v))

def audit_row(row,s,j,run_digest,kind):
    name=record_name(s,j)
    def check(ok,label):require(ok,f"{name}: {label}")
    check(row["run_digest"]==run_digest,"mixed runs")
    check(row["case"]==s["label"] and row["draw"]==j and row["seed"]==trial_seed(s,j),"case/draw/seed")
    n,N=s["n"],s["N"];q=s["Q"];v=s["v"]
    check(row["dimensions"]==[n,N] and abs(row["signal_power"]-1)<1e-9,"shape or normalization")
    check(0.5*v<row["noise_power"]<1.5*v,"noise scale")
    if kind=="cuda":check(row["peak_bytes"]["allocated"]>0,"peak bytes")
    h=row["calibration"]
    G=np.array(h["gram"]);r=np.array(h["rhs"])
    check(G.shape==(17,17) and r.shape==(17,) and close(G,G.T),"system dimensions/symmetry")
    check(close(h["ridge"],1e-12+.35*v**2/n*(1/q+1/n)*np.arange(17.)**2,1e-16),"regularizer")
    check(0<=h["retries"]<=3 and h["B"]>0 and close(h["B"],h["initial_edge"]*1.08**h["retries"]),"edge/retry")
    R=np.linalg.cholesky(G).T
    m=row["methods"]
    check(set(m)==set(ARMS),"missing method")
    c0=np.array(m["P16"]["coef"])
    check(close(G@c0,r),"P16 normal equations")
    c12=np.pad(np.linalg.solve(G[:13,:13],r[:13]),(0,4))
    gap=lambda c: float(np.linalg.norm(R@(np.asarray(c)-c0))**2)
    check(close(row["gap_free12"],gap(c12)),"free P12 gap")
    check(m["P12"]["score_gap"]+1e-10>=gap(c12),"attained P12 gap")
    alerts=[]
    for a in ARMS:
        o=m[a];c=np.array(o["coef"])
        check(c.shape==(17,) and o["mse"]>=0 and o["mse_via6"]>=0 and o["circuit_rel"]>=0,"invalid data")
        if a!="Auto":
            check(o["products"]==(6 if a=="P16" else 4),"product count")
            check(o["family"]==("p12" if a=="P12" else a),"forced branch changed")
        if a=="P12":check(close(c[13:],0),"P12 degree")
        check(o["score_gap"]>=0 and close(gap(c),o["score_gap"]),"metric norm")
        check(close(o["score_gap"],o["score_direct"],atol=2e-8),"score identity")
        check(close(o["delta"],o["mse"]-m["P16"]["mse"]),"paired error")
        check(o["displacement"]>=0 and close(o["delta"],o["displacement"]+o["cross"],atol=1e-10),"MSE identity")
        check(close(o["metric_shift"],o["displacement"]-o["score_gap"]),"metric shift")
        if o["circuit_rel"]>FIXED["numerical_alert"]:alerts.append(a+":circuit")
    auto=m["Auto"];cv={int(k):w for k,w in row["cv"].items()}
    check(set(cv)=={0,1,2,4,8,12,16},"screening scores")
    best=min(cv.values());scale=max(best,1e-3)
    chosen=next(("p"+str(k) for k in [0,1,2,4,8,12]
              if cv[k]<=best+.001*scale and (k!=12 or cv[16]>=cv[12]-.0005*scale)),"C16")
    check(auto["screen"]==chosen,"screen")
    early=chosen=="C16" and m["P12"]["score_gap"]<=.0005*scale
    check(auto["early"]==early,"early exit")
    if chosen=="C16":
        family="p12" if early or m["C16"]["score_gap"]>m["P12"]["score_gap"] else "C16"
        if abs(m["C16"]["score_gap"]-m["P12"]["score_gap"])>1e-13:
            check(auto["family"]==family,"fallback")
        check(auto["score_gap"]<=m["P12"]["score_gap"]+1e-10,"score safeguard")
    else:check(auto["family"]==chosen,"lower-tier selection")
    if auto["family"] in ("p12","C16"):
        check(close(auto["coef"],m["P12" if auto["family"]=="p12" else "C16"]["coef"]),"shared solution")
    ex=row["exact"]
    check((ex is not None)==(j<s["exact"]),"exact-trace reference count")
    if ex:check(ex["ridge_q"]==q and ex["mse"]>=0 and ex["covered"]==(ex["smax"]<=h["B"]),"exact-trace reference")
    tm=row["timing"];check((tm is not None)==(j<s["timed"]),"timing count")
    if tm:
        for scope,arms in (("apply",APPLY),("total",ARMS)):
            item=tm[scope]
            check(item["rerun_rel"]<=1e-7 and set(item["ms"])==set(arms),"timing validation")
            check(len(item["order"])==s["reps"] and all(sorted(t)==sorted(arms) for t in item["order"]),"order")
            for ts in item["ms"].values():check(len(ts)==s["reps"] and min(ts)>0,"timing samples")
    return alerts

def summarize(suite,rr,alerts):
    pairs=[];performance=[];timings=[];exact=[];diagnostic=[];qdiff=[]
    for s in plan(suite):
        label=s["label"]
        data=[rr[record_name(s,j)] for j in range(s["draws"])]
        fixed={k:s[k] for k in ["label","prior","n","N","beta","v","Q","draws"]}
        for o in data:
            methods=o["methods"]
            for a in ARMS:
                m=methods[a]
                pairs.append(dict(**fixed,draw=o["draw"],seed=o["seed"],arm=a,family=m["family"],
                    screen=m.get("screen",""),products=m["products"],fallback=m.get("adjusted",False),
                    early=m.get("early",False),solver=m.get("backend",""),
                    B=o["calibration"]["B"],retries=o["calibration"]["retries"],gap_free12=o["gap_free12"],
                    **{k:m[k] for k in ("mse","delta","score_gap","displacement","metric_shift","cross","circuit_rel","mse_via6")}))
        for arm,base in [("C16","P16"),("P12","P16"),("Auto","P16"),("C16","P12"),("Auto","C16")]:
            x=[o["methods"][arm]["mse"] for o in data]
            y=[o["methods"][base]["mse"] for o in data]
            performance.append(dict(**fixed,A=arm,B=base,mean_A=mean(x),mean_B=mean(y),
                    gap_pct=100*(mean(x)-mean(y))/mean(y),**summary([a-b for a,b in zip(x,y)])))
        for a in ("C16","P12","Auto"):
            ma=[o["methods"][a] for o in data]
            diagnostic.append(dict(**fixed,arm=a,
              **{k:mean([t[k] for t in ma]) for k in ("delta","score_gap","displacement","cross","metric_shift")},
              max_circuit_rel=max(t["circuit_rel"] for t in ma),
              better_score_than_P12=sum(t["score_gap"]<o["methods"]["P12"]["score_gap"] for t,o in zip(ma,data)),
              chose16=sum(t["family"]=="C16" for t in ma)))
        if s["exact"]:
            sub=data[:s["exact"]]
            x=[o["methods"]["P16"]["mse"] for o in sub]
            y=[o["exact"]["mse"] for o in sub]
            exact.append(dict(**fixed,exact_pairs=len(x),probe_mean=mean(x),exact_mean=mean(y),
               gap_pct=100*(mean(x)-mean(y))/mean(y),**summary([a-b for a,b in zip(x,y)]),
               outside=sum(not o["exact"]["covered"] for o in sub)))
        if s["timed"]:
            for scope,arms in (("apply",APPLY),("total",ARMS)):
                for a in arms:
                    sub=[o["timing"][scope]["ms"] for o in data[:s["timed"]]]
                    ma=np.array([stat.median(t[a]) for t in sub])
                    mb=np.array([stat.median(t["P16"]) for t in sub])
                    mc=np.array([stat.median(t["C16"]) for t in sub])
                    mad=np.array([stat.median(abs(ti-m) for ti in t[a]) for t,m in zip(sub,ma)])
                    timings.append(dict(**fixed,scope=scope,arm=a,inputs=len(sub),reps=s["reps"],
                           median_ms=float(np.median(ma)),p25_ms=float(np.percentile(ma,25)),
                           p75_ms=float(np.percentile(ma,75)),median_within_MAD_ms=float(np.median(mad)),
                           median_speed_vs_P16=float(np.median(mb/ma)),
                           median_ms_over_C16=float(np.median(ma/mc))))
    if suite=="probe":
        for k in (0,3):
            specs=plan(suite)[k:k+3]
            for a in ("C16","P16","Auto"):
                for t in (0,2):
                    dif=[]
                    for j in range(specs[1]["draws"]):
                        hi,base=[rr[record_name(specs[i],j)] for i in (t,1)]
                        require(hi["sample_sha"]==base["sample_sha"] and hi["seed"]==base["seed"],"Q input mismatch")
                        dif.append(hi["methods"][a]["mse"]-base["methods"][a]["mse"])
                    qdiff.append(dict(arm=a,prior=specs[1]["prior"],Q=specs[t]["Q"],vs=8,**summary(dif)))
    report=dict(status="REVIEW" if alerts else "PASS",suite=suite,pairs=len(rr),alerts=alerts,
                exact_pairs=sum(s["exact"] for s in plan(suite)),timed_inputs=sum(s["timed"] for s in plan(suite)),
                max_circuit_rel=max(p["circuit_rel"] for p in pairs),
                primary="C16 minus P16; each cell separately; intervals describe paired absolute errors",
                timing="Within-input medians, then across-input medians. P16 time divided by arm time.")
    res={f"summary/{k}.csv":table(v) for k,v in dict(trials=pairs,paired=performance,
              decomposition=diagnostic,timing=timings,exact=exact,probe=qdiff).items() if v}
    res["summary/check.json"]=dump(report)
    return res,report

def assess(raw):
    run=parse(raw["run.json"]);cfg=run["config"];suite=cfg["suite"]
    require(settings(suite)==cfg,"wrong protocol or source hashes")
    require(suite=="smoke" or run["env"]["device_type"]=="cuda","formal run requires a GPU")
    require(run["env"]["threads"]==FIXED["threads"],"wrong thread count")
    require(run["parity"]["count"]==36 and 0<=run["parity"]["max_rel"]<=1e-10,"PS6 parity")
    identity=digest(raw["run.json"])
    expected={record_name(s,j) for s,j in rows(suite)}
    require(set(raw)==expected|{"run.json"},"missing or extra row files")
    rr={};alerts=[]
    for s,j in rows(suite):
        k=record_name(s,j);o=parse(raw[k])
        for issue in audit_row(o,s,j,identity,run["env"]["device_type"]):alerts.append(k+" "+issue)
        rr[k]=o
    if suite!="probe":require(len({r["sample_sha"] for r in rr.values()})==len(rr),"duplicate observation")
    return summarize(suite,rr,alerts)

def verify_zip(path):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),"archive errors")
        data={n:z.read(n) for n in z.namelist()}
    manifest=parse(data.pop("sha256.json"))
    require(manifest=={k:digest(v) for k,v in data.items()},"hash mismatch")
    raw={k:v for k,v in data.items() if not k.startswith("summary/")}
    computed,report=assess(raw)
    require(set(data)==set(raw)|set(computed),"summary files")
    # Cross-platform CSV comparisons allow small differences in e.g. t quantiles.
    for key,value in computed.items():
        if data[key]==value:continue
        require(key.endswith(".csv"),"changed report")
        def read(b):return list(csv.reader(io.StringIO(b.decode("utf-8"))))
        a,b=read(data[key]),read(value)
        require(len(a)==len(b),"changed row count")
        for left,right in zip(a,b):
            require(len(left)==len(right),"changed column count")
            for x,y in zip(left,right):
                if x!=y:require(math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=1e-13),"changed statistics")
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("zip_path",type=Path)
    a=parser.parse_args()
    print(json.dumps(verify_zip(a.zip_path),indent=2))
