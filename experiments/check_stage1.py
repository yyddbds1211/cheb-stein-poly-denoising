"""Summary and integrity verification for the archived paired degree-16 trial records.

Usage: python check_stage1.py INPUT_DIRECTORY
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys
import zipfile


FILES = {
    "stage1_a100_verified.json": "db66167c4148971b1b3858a611b3233cb6c23f64afc813257e1d810b5788f6a5",
    "R3-paired-1_r3_a100_large_salvaged.zip": "26cbbbb74add647fdadacf5bec75e61aeaeed05627e17d24f868c175764fa206",
    "R3-paired-1_r3_a100_probe.zip": "be6f1df225c428ecca70daa79ee85eb025f8874c75b39487c3a88533e85512fe",
}
ARMS = {"P16", "C16", "P12", "Auto"}
METRICS = "mse delta score_gap displacement metric_shift cross circuit_rel mse_via6".split()
ALERT = 1e-7
DEVICE = "NVIDIA A100-SXM4-80GB"


def check(flag, where):
    if not flag:
        raise ValueError(str(where))


def equal(x, y, where):
    check(math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=2e-14), (where, x, y))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table(suite, name):
    return list(csv.DictReader(io.StringIO(suite["csvs"][name + ".csv"])))


def raw_records(path, entry, name):
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None and len(set(z.namelist())) == len(z.namelist()), name)
        raw = {fn: z.read(fn) for fn in z.namelist()}
    if name == "probe":
        hashes = json.loads(raw.pop("sha256.json"))
        check(hashes == {k: sha(b) for k, b in raw.items()}, "probe manifest")
    check(json.loads(raw.pop("summary/check.json")) == entry["verify"], name)
    for fn, text in entry["csvs"].items():
        check(raw.pop("summary/" + fn).decode("utf8") == text, fn)
    run = raw.pop("run.json")
    config = json.loads(run)
    opt = config["config"]["settings"]
    check(config["config"]["suite"] == name and config["env"]["device"] == DEVICE, name)
    check(not config["env"]["tf32"] and opt["numerical_alert"] == ALERT, name)
    records = {}
    for fn, b in raw.items():
        data = json.loads(b)
        label, j = data["case"], data["draw"]
        check(fn == f"rows/{label}-{j:03d}.json" and data["run_digest"] == sha(run), fn)
        check(set(data["methods"]) == ARMS, fn)
        # Recompute the screening decision from the recorded fold scores.
        cv = {int(k): x for k, x in data["cv"].items()}
        best = min(cv.values())
        scale = max(best, .001)
        chosen = next(("p" + str(k) for k in (0, 1, 2, 4, 8, 12)
                       if cv[k] <= best + opt["eps_tier"] * scale
                       and (k != 12 or cv[16] >= cv[k] - opt["eps_deg"] * scale)), "C16")
        auto = data["methods"]["Auto"]
        check(chosen == auto["screen"], fn)
        if chosen != "C16":
            check(auto["family"] == chosen, fn)
        if auto["family"] in ("C16", "p12"):
            match = "P12" if auto["family"] == "p12" else "C16"
            check(auto["coef"] == data["methods"][match]["coef"], fn)
        records[label, j] = data
    return records


def paired(suite, data):
    results = {}
    for row in table(suite, "paired"):
        k = row["label"]
        a, b = row["A"], row["B"]
        pairs = [data[k, j] for j in range(int(row["draws"]))]
        x = [float(r[a]["mse"]) for r in pairs]
        y = [float(r[b]["mse"]) for r in pairs]
        dif = [xi - yi for xi, yi in zip(x, y)]
        pct = 100 * (mean(x) - mean(y)) / mean(y)
        for key, value in (("mean_A", mean(x)), ("mean_B", mean(y)), ("gap_pct", pct),
                           ("delta", mean(dif)), ("se", stdev(dif) / math.sqrt(len(dif))),
                           ("lower_count", sum(d < 0 for d in dif))):
            equal(row[key], value, (k, key))
        if (a, b) == ("C16", "P16"):
            results[k] = (pct, sum(d < 0 for d in dif))
    check(set(results) == {k for k, j in data}, "C16 vs P16 coverage")
    for row in table(suite, "decomposition"):
        k = row["label"]
        group = [data[k, j][row["arm"]] for j in range(int(row["draws"]))]
        for field in ("delta", "score_gap", "displacement", "cross", "metric_shift"):
            equal(row[field], mean(float(r[field]) for r in group), (k, field))
    return results


def audit_suite(name, entry, records):
    trials = {}
    alerts = []
    peak = 0
    for row in table(entry, "trials"):
        label, draw, arm = row["label"], int(row["draw"]), row["arm"]
        key = label, draw
        group = trials.setdefault(key, {})
        check(arm not in group, key)
        group[arm] = row
        number = int(label.split("-")[1])
        series = number if name != "probe" else 40 + 3 * ((number - 40) // 3)
        check(int(row["seed"]) == 2026121200 + 10000 * series + 10 * draw, key)
        if arm != "Auto":
            check(int(row["products"]) == (6 if arm == "P16" else 4), key)
        if records:
            obs = records[key]
            check(int(row["seed"]) == obs["seed"], key)
            check([int(row["n"]), int(row["N"])] == obs["dimensions"], key)
            m = obs["methods"][arm]
            check(m["family"] == row["family"] and m["products"] == int(row["products"]), key)
            for field in METRICS:
                equal(m[field], row[field], (key, field))
        err = float(row["circuit_rel"])
        peak = max(peak, err)
        if err > ALERT:
            alerts.append(f"rows/{label}-{draw:03d}.json {arm}:circuit")
    verify = entry["verify"]
    check(len(trials) == verify["pairs"] == {"core": 480, "large": 16, "probe": 96}[name], name)
    if records:
        check(trials.keys() == records.keys(), name)
    expected = ["rows/probe-45-006.json C16:circuit"] if name == "probe" else []
    check(alerts == verify["alerts"] == expected, alerts)
    check(verify["status"] == ("REVIEW" if alerts else "PASS"), name)
    equal(peak, verify["max_circuit_rel"], name)
    for key, group in trials.items():
        check(set(group) == ARMS, key)
        base = float(group["P16"]["mse"])
        for r in group.values():
            equal(float(r["mse"]) - base, r["delta"], key)
            equal(float(r["score_gap"]) + float(r["metric_shift"]), r["displacement"], key)
            equal(float(r["displacement"]) + float(r["cross"]), r["delta"], key)
    summary = {"pairs": len(trials), "archive_status": verify["status"], "max_circuit_rel": peak}
    return summary, paired(entry, trials)


def timing(entry, records=None):
    result = {}
    for row in table(entry, "timing"):
        label, scope, arm = row["label"], row["scope"], row["arm"]
        inputs, reps = int(row["inputs"]), int(row["reps"])
        if records:
            check((inputs, reps) == (8, 9), label)
            times = [records[label, j]["timing"][scope]["ms"] for j in range(inputs)]
            check(all(len(t[arm]) == reps and min(t[arm]) > 0 for t in times), label)
            elapsed = [median(t[arm]) for t in times]
            ratios = [median(t["P16"]) / median(t[arm]) for t in times]
            equal(median(elapsed), row["median_ms"], (label, scope, arm))
            equal(median(ratios), row["median_speed_vs_P16"], (label, scope, arm))
        else:
            check((inputs, reps) == (4, 7), label)
        if arm in ("C16", "P16"):
            item = result.setdefault(label, {}).setdefault(scope, {})
            item[arm + "_ms"] = float(row["median_ms"])
            if arm == "P16":
                item["speed"] = float(row["median_ms_over_C16"])
            else:
                item["paired_speed"] = float(row["median_speed_vs_P16"])
    for label in result:
        for item in result[label].values():
            equal(item.pop("speed"), item["paired_speed"], label)
    return result

def probe_results(entry, records):
    out = {}
    for row in table(entry, "exact"):
        label = row["label"]
        obs = [records[label, j] for j in range(16)]
        check(all(r["exact"]["covered"] and r["exact"]["smax"] <= r["calibration"]["B"]
                  and r["exact"]["ridge_q"] == int(row["Q"]) for r in obs), label)
        x = mean(r["methods"]["P16"]["mse"] for r in obs)
        y = mean(r["exact"]["mse"] for r in obs)
        pct = 100 * (x - y) / y
        equal(pct, row["gap_pct"], label)
        out.setdefault(row["prior"], {})[row["Q"]] = pct
    for first in (40, 43):
        for j in range(16):
            check(len({records[f"probe-{i}", j]["sample_sha"]
                       for i in range(first, first + 3)}) == 1, (first, j))
    obs = records["probe-45", 6]
    m = obs["methods"]
    a, c = m["Auto"], m["C16"]
    check(a["screen"] == a["family"] == "p12" and not a["early"], "Auto selection")
    check(a["circuit_rel"] < ALERT < c["circuit_rel"], "circuit alert")
    diff = abs(c["mse"] - c["mse_via6"])
    check(diff < 3e-10 and a["mse"] < c["mse"], "probe exception")
    graph = c["graph"]
    return {"probe_minus_exact_pct_by_Q": out,
            "unique_inputs_reused_across_Q": len({r["sample_sha"] for r in records.values()}),
            "uncovered": 0, "alert_threshold": ALERT,
            "probe-45-006": {"screen": a["screen"], "auto_family": a["family"],
                             "auto_circuit_rel": a["circuit_rel"], "auto_mse": a["mse"],
                             "p16_mse": m["P16"]["mse"], "c16_mse": c["mse"],
                             "c16_mse_via6": c["mse_via6"], "c16_abs_mse_change": diff,
                             "c16_circuit_rel": c["circuit_rel"], "graph_leading": graph["leading"],
                             "max_abs_factor": max(map(abs, graph["factors"])),
                             "max_abs_readout8": max(map(abs, graph["readout8"]))}}


def main(path):
    summary, large, probe = [path / name for name in FILES]
    for file in (summary, large, probe):
        check(sha(file.read_bytes()) == FILES[file.name], f"SHA-256 mismatch for {file.name}")
    bundles = json.loads(summary.read_bytes())
    check(bundles["core"]["env"]["device"] == DEVICE and not bundles["core"]["env"]["tf32"], DEVICE)
    result = {}
    for name in ("core", "large", "probe"):
        entry = bundles[name]
        for fn, csv_text in entry["csvs"].items():
            optional = path / (name + "_" + fn)
            if optional.exists():
                check(optional.read_text(encoding="utf-8-sig") == csv_text, optional)
        raw = {} if name == "core" else raw_records(large if name == "large" else probe, entry, name)
        report, gaps = audit_suite(name, entry, raw)
        if name == "core":
            cells = [gaps[f"core-{i}"][0] for i in range(10, 22)]
            t = timing(entry)
            check(round(t["core-22"]["total"]["paired_speed"], 3) == .913, "negative result")
            check([round(min(cells), 3), round(max(cells), 3)] == [-.027, .215], "square range")
            report.update(coverage="Trial CSVs and timing summaries only",
                          square_3072={"cells": len(cells), "pairs_per_cell": 32,
                                       "gap_pct_min_max": [min(cells), max(cells)],
                                       "narrow_gap_pct_and_lower_counts":
                                           [gaps[f"core-{i}"] for i in range(19, 22)]},
                          rectangle_2048x3072_real={"pairs_per_cell": 24, "timed_inputs_per_cell": 4,
                                                   "reps": 7, "asymmetric": t["core-22"],
                                                   "near_low_rank": t["core-24"]})
        elif name == "large":
            check(all(int(r["exact_pairs"]) == 1 for r in table(entry, "exact")), name)
            report.update(coverage="Salvaged rows without original ZIP manifest",
                          exact_pairs_per_cell=1, exact_uncertainty=None, reps=9, inputs_per_cell=8,
                          gap_pct={k: v[0] for k, v in gaps.items()}, timings=timing(entry, raw))
        else:
            report.update(coverage="Row records with original internal ZIP manifest",
                          **probe_results(entry, raw))
        result[name] = report
    return {"record_checks": "PASS", "device": DEVICE,
            "gap_pct": "100 times (mean C16 MSE / mean P16 MSE minus one)",
            "paired_speed": "Median over inputs of within-input median P16 time / median C16 time",
            **result}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python check_stage1.py INPUT_DIRECTORY")
    print(json.dumps(main(Path(sys.argv[1])), indent=2, allow_nan=False))
