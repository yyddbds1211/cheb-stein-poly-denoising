"""Isolated runner, immutable local checkpoints. No account access or network I/O."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="4"
from datetime import datetime, timezone
import argparse, collections, json, platform, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
from design import (FIXED, REV, ROOT, dump,digest,settings,rows,record_name)
import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_limits, threadpool_info
import matched as m
from verify_results import parse,audit_row,assess,verify_zip,require

def clock():
    return datetime.now(timezone.utc).isoformat()
def put(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        require(p.read_bytes()==b,f"Existing file differs: {p.name}")
        return
    tmp=p.with_suffix(".tmp")
    tmp.write_bytes(b)
    tmp.replace(p)
def cmd(command):
    try:return subprocess.check_output(command,text=True,stderr=subprocess.STDOUT,timeout=10).splitlines()[0]
    except Exception:return None
def runtime(device):
    cuda=(device.type=="cuda")
    res=dict(device_type=device.type,python=sys.version.split()[0],platform=platform.platform(),
        numpy=np.__version__,scipy=scipy.__version__,torch=str(torch.__version__),cuda=torch.version.cuda,
        threads=torch.get_num_threads(),pools=[{k:t.get(k) for k in ("internal_api","num_threads","version")}
                                              for t in threadpool_info()],
        c99=m.cs.warmup_vp_c99(),gcc=cmd(["gcc","--version"]),tf32=False,
        device="CPU smoke test",hardware_cost="not available to the runner")
    if cuda:
        v=torch.cuda.get_device_properties(device)
        res.update(device=v.name,capability=list(torch.cuda.get_device_capability(device)),
                   VRAM_bytes=int(v.total_memory),nvcc=bool(shutil.which("nvcc")),
                   driver=cmd(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"]),
                   kernels=m.kr.detect_gpu_sym_backend(device))
    return m.as_python(res)
def state(path,info):
    p=path/"progress.json"
    temp=p.with_suffix(".writing")
    temp.write_bytes(dump(info));temp.replace(p)
def run(suite,where,mode="cuda"):
    require(mode=="cuda" or suite=="smoke","CPU permitted for smoke only")
    require(mode=="cpu" or torch.cuda.is_available(),"GPU unavailable. Select a CUDA runtime and restart.")
    device=torch.device("cuda:0" if mode=="cuda" else "cpu")
    torch.set_num_threads(4)
    if device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    job=where/suite
    job.mkdir(parents=True,exist_ok=True)
    spec=settings(suite)
    meta=runtime(device)
    parity=m.parity(device)
    print(f"{REV}  {suite}  {meta['device']}  {meta['c99']}  parity {parity['max_rel']:.3g}",flush=True)
    run_file=job/"run.json"
    keys=("device_type","device","python","torch","numpy","scipy","cuda","driver","threads","c99","tf32")
    if run_file.exists():
        existing=parse(run_file.read_bytes())
        require(existing["config"]==spec,"stale results: select a new tag")
        require(all(existing["env"].get(k)==meta.get(k) for k in keys),"platform changed: use a fresh tag")
        for k in ("syrk_backend","commuting_backend","cuda_fused_mirror_lincomb"):
            require(existing["env"].get("kernels",{}).get(k)==meta.get("kernels",{}).get(k),"CUDA backend changed")
    else:
        put(run_file,dump(dict(config=spec,env=meta,started=clock(),parity=parity,run_tag=where.name)))
    raw={"run.json":run_file.read_bytes()}
    token=digest(raw["run.json"])
    jobs=rows(suite)
    started=time.perf_counter()
    done=0
    log=dict(suite=suite,run_digest=token,total=len(jobs),completed=0,status="RUNNING")
    try:
        for ix,(s,j) in enumerate(jobs,1):
            key=record_name(s,j)
            log["at"]=key
            p=job/key
            if p.exists():
                o=parse(p.read_bytes())
            else:
                t0=time.perf_counter()
                o=m.trial(s,j,device)
                o.update(run_digest=token,utc=clock(),wall_seconds=time.perf_counter()-t0)
                done+=1
            alerts=audit_row(o,s,j,token,mode)
            if alerts:print("Numerical review:",key,alerts,flush=True)
            put(p,dump(o))
            raw[key]=p.read_bytes()
            log["completed"]=ix
            state(job,log)
            if j==0 or (j+1)%8==0 or j+1==s["draws"]:
                elapsed=time.perf_counter()-started
                est=f"{elapsed*(len(jobs)-ix)/done/60:.1f} min" if done else "--"
                print(f"{suite} {ix}/{len(jobs)}  {s['label']}  {s['prior']}  v={s['v']}  "
                      f"this call {elapsed:.1f}s, rough remaining {est}",flush=True)
        summary,report=assess(raw)
        allfiles={**raw,**summary}
        allfiles["sha256.json"]=dump({k:digest(b) for k,b in allfiles.items()})
        out=where/f"{REV}_{where.name}_{suite}.zip"
        tmp=out.with_suffix(".packing")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for k,b in sorted(allfiles.items()):
                info=zipfile.ZipInfo(k,(2026,12,12,0,0,0))
                z.writestr(info,b,compress_type=zipfile.ZIP_DEFLATED)
        check=verify_zip(tmp)
        require(check==report,"verification differs")
        if out.exists():
            require(verify_zip(out)==report and digest(out.read_bytes())==digest(tmp.read_bytes()),"existing result differs")
            tmp.unlink()
        else:tmp.replace(out)
        log.update(status=report["status"],archive=out.name,sha256=digest(out.read_bytes()),
                   finished=clock(),elapsed_this_call=time.perf_counter()-started)
        state(job,log)
        print(json.dumps(log),flush=True)
        return out,report
    except BaseException as exc:
        log.update(status="INCOMPLETE",problem=str(exc),time=clock())
        state(job,log)
        raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--suite",required=True,choices=("smoke","core","large","probe"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    a=p.parse_args()
    with threadpool_limits(limits=4):
        _,r=run(a.suite,a.out,a.device)
    if r["status"]!="PASS":
        print("Review flagged trials. Do not report unchecked results.",flush=True)
        return 2
    return 0
if __name__=="__main__":sys.exit(main())
