"""Validate the recorded hardware, benchmark dimensions and source hashes."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

M_CHEB = "Cheb-SURE m<=4"
M_CHEB_NOSC = "Cheb-SURE m<=4 (no-SC)"
M_BBP = "BBP-EVD"
M_BBPO = "BBP-EVD (oracle eta)"
M_LW = "LW-Epan"
M_LWO = "LW-Epan (oracle h)"
M_SLQ = "SLQ-LW"


def enforce_v9_gates(d: dict, *, src_dir: Path | None = None) -> None:
    if d.get("profile") != "full":
        raise RuntimeError(f"v9 profile gate failed: expected 'full', got {d.get('profile')!r}")
    errs = d.get("errors")
    if d.get("status") != "COMPLETED" or not isinstance(errs, dict) or len(errs) != 0:
        raise RuntimeError(f"v9 completion gate failed: status={d.get('status')!r}, errors={errs!r}")
    gpu = d.get("hardware", {}).get("gpu", "")
    if not ("A100" in gpu or "H100" in gpu):
        raise RuntimeError(f"v9 hardware gate failed: {gpu}")
    if src_dir is not None:
        if not src_dir.is_dir():
            raise RuntimeError(f"v9 provenance gate failed: missing src_dir {src_dir}")
        hashes = d.get("source_sha256", {})
        for req in ("cheb_stein_v8.py", "bench_v9_a100_3k.py"):
            fp = src_dir / req
            if not fp.is_file():
                raise RuntimeError(f"v9 provenance gate failed: required source file missing: {fp}")
            disk_h = hashlib.sha256(fp.read_bytes()).hexdigest()
            if hashes.get(req) != disk_h:
                raise RuntimeError(f"v9 provenance gate failed for {req}: json={hashes.get(req)} != disk={disk_h}")
    bad = []

    def scan(obj, path="root"):
        if isinstance(obj, dict):
            if "shape" in obj and isinstance(obj["shape"], list) and len(obj["shape"]) == 2:
                if all(isinstance(x, int) for x in obj["shape"]) and min(obj["shape"]) < 3072:
                    bad.append((path, obj["shape"]))
            if "nr" in obj and "nc" in obj and isinstance(obj["nr"], int) and isinstance(obj["nc"], int):
                if min(obj["nr"], obj["nc"]) < 3072:
                    bad.append((path, [obj["nr"], obj["nc"]]))
            for k, v in obj.items():
                scan(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                scan(v, f"{path}[{i}]")

    scan(d)
    if bad:
        raise RuntimeError(f"v9 dimension gate failed (found < 3072): {bad[:5]}")


def merge_verified_ext(
    d: dict,
    ext_path: Path | None,
    *,
    ext_full_path: Path | None = None,
    src_dir: Path | None = None,
) -> dict:
    """Attach same-session, same-solver-hash 80GB A100 companion cases into a copy of d."""
    if ext_path is None or not ext_path.is_file():
        return d
    ext = json.loads(ext_path.read_text(encoding="utf-8"))
    enforce_v9_gates(ext, src_dir=src_dir)
    if ext.get("hardware", {}).get("gpu") != d.get("hardware", {}).get("gpu"):
        raise RuntimeError("v9 provenance gate failed: core GPU != ext GPU")
    if ext.get("source_sha256", {}).get("cheb_stein_v8.py") != d.get("source_sha256", {}).get("cheb_stein_v8.py"):
        raise RuntimeError("v9 provenance gate failed: core cheb_stein_v8.py hash != ext hash")
    if ext_full_path is not None and ext_full_path.is_file():
        ext_full = json.loads(ext_full_path.read_text(encoding="utf-8"))
        enforce_v9_gates(ext_full, src_dir=src_dir)
        if ext_full.get("hardware", {}).get("gpu") != d.get("hardware", {}).get("gpu"):
            raise RuntimeError("v9 provenance gate failed: core GPU != ext_full GPU")
        if ext_full.get("source_sha256", {}).get("cheb_stein_v8.py") != d.get("source_sha256", {}).get("cheb_stein_v8.py"):
            raise RuntimeError("v9 provenance gate failed: core cheb_stein_v8.py hash != ext_full hash")
    merged = json.loads(json.dumps(d))
    ec = ext["cases"]
    # Additive merge (zero overwriting of core keys!)
    for k, v in ec.get("E1-fp64-20k", {}).items():
        assert k not in merged["cases"]["V3-FP64-timing"]
        merged["cases"]["V3-FP64-timing"][k] = v
    for k, v in ec.get("E2-complex-8k", {}).items():
        assert k not in merged["cases"]["V4-complex-timing"]
        merged["cases"]["V4-complex-timing"][k] = v
    for k, v in ec.get("E3-stream-16k", {}).items():
        assert k not in merged["cases"]["V5-stream-timing"]
        merged["cases"]["V5-stream-timing"][k] = v
    for k, v in ec.get("E4-real-6k-acc", {}).items():
        assert k not in merged["cases"]["V2-table1"]
        merged["cases"]["V2-table1"][k] = v
    return merged
