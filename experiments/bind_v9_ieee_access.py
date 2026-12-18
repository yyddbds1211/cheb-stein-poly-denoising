"""Load verified A100 records and compute table entries and bounds."""
from pathlib import Path
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json, hashlib, re, math, zipfile
import bind_v9_a100_data as v9
import a100_pairs

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / 'experiments'
RES = EX / 'results/v9_a100_3k'
SRC = EX / 'src'
FINAL = ROOT / 'paper/ieee_access_final'
ARCHIVE = RES / 'colab_v9_a100_3k_verified.zip'
ZIP_SHA = '3e988d62188cbbdce91c1c62a27e41ed4d1b8dccda8cc2ba8ff15bca04ade7f2'
CODE_SHA = 'b6e4615bf36885e5cfcdcd8b043ca1dd3706afdae3a02ace615650f6521fc866'
A, BB, BT, LW, LT = v9.M_CHEB, v9.M_BBP, v9.M_BBPO, v9.M_LW, v9.M_LWO
G, R = 'Genie', 'Exact RIE'
P, T = 'V3-FP64-timing', 'V3-F32-TF32-timing'
ACC, SW, MI, PR = 'V2-table1', 'V2-noise-sweep', 'V4-complex-mimo', 'V3-precision-audit'
NAMES = {
    'asymmetric': 'Three bands',
    'equal_two_band': 'Two bands',
    'near_low_rank': 'Near low rank',
    'narrow': 'Narrow',
    'gaussian_product': 'Product',
    'uniform': 'Uniform',
}
NOISE = {
    'laplace': 'Laplace',
    'gaussian': 'Gaussian',
    'uniform': 'Uniform',
    'rademacher': 'Rademacher',
    'student_t5': r'Student $t_5$',
    'student_t3': r'Student $t_3$',
}
RECT_NAMES = {
    'R3': 'Real, three bands',
    'RL': 'Real, near low rank',
    'C3': 'Complex, three bands',
    'CL': 'Complex, near low rank',
}
EXTMAP = {
    'E1-fp64-20k': P,
    'E2-complex-8k': 'V4-complex-timing',
    'E3-stream-16k': 'V5-stream-timing',
    'E4-real-6k-acc': ACC,
}


def D(x):
    return Decimal(str(x))


def require(test, label):
    if not test:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))


def rawfiles():
    require(sha(ARCHIVE) == ZIP_SHA, 'ZIP hash')
    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) == 5 and all(Path(f).name == f for f in names), 'ZIP names')
        for f in names:
            require(z.read(f) == (RES / f).read_bytes(), f + ' differs from release')

    def read(k):
        return json.loads((RES / ('colab_v9_a100_' + k + '.json')).read_bytes())

    sm, raw, es, er = (read(k) for k in ('3k_summary', '3k_verified', '80gb_ext_summary', '80gb_ext'))
    require(sha(SRC / 'cheb_stein_v8.py') == CODE_SHA, 'implementation hash')
    for data in (sm, raw, es, er):
        v9.enforce_v9_gates(data, src_dir=SRC)
        require(data['source_sha256'] == sm['source_sha256'] and len(sm['source_sha256']) == 12, 'source list')
        for name, digest in data['source_sha256'].items():
            require(Path(name).name == name and sha(SRC / name) == digest, name)
        require(data['hardware']['gpu'] == 'NVIDIA A100-SXM4-80GB', 'device')

    def compact(y):
        if isinstance(y, dict):
            return {k: compact(v) for k, v in y.items() if k not in ('draws', 'samples_ms', 'nvidia_smi')}
        if isinstance(y, list):
            return list(map(compact, y))
        return y

    for s, f in ((sm, raw), (es, er)):
        require(compact(f['cases']) == s['cases'], 'raw/summary mismatch')
    require(raw['design'] == sm['design'], 'design')
    merged = v9.merge_verified_ext(
        sm,
        RES / 'colab_v9_a100_80gb_ext_summary.json',
        ext_full_path=RES / 'colab_v9_a100_80gb_ext.json',
        src_dir=SRC,
    )
    C = raw['cases']
    for k, t in EXTMAP.items():
        require(not set(C[t]).intersection(er['cases'][k]), 'overlapping cases')
        C[t].update(er['cases'][k])
    require(all(compact(C[t]) == merged['cases'][t] for t in C), 'merge')
    return C, sm['design'], sm['hardware'], sm['source_sha256']


def outward(x, dec, mode):
    return f'{D(x).quantize(Decimal(1).scaleb(-dec), rounding=mode):.{dec}f}'


def floor_fmt(x, dec):
    return outward(x, dec, ROUND_FLOOR)


def ceil_fmt(x, dec):
    return outward(x, dec, ROUND_CEILING)


def ceil_sci(x, dec=2):
    x = D(x)
    require(x >= 0, 'magnitude expected')
    if not x:
        return '0'
    exp = x.adjusted()
    mant = ceil_fmt(x.scaleb(-exp), dec)
    if D(mant) == 10:
        exp += 1
        mant = ceil_fmt(1, dec)
    return rf'{mant}\times10^{{{exp}}}'


def scientific(x, dec=2):
    if not x:
        return '0'
    mant, ex = f'{x:.{dec}e}'.split('e')
    return rf'{mant}\times10^{{{int(ex)}}}'


def number(x, d):
    return f'{x:.{d}f}'


def mse(x, m=A):
    return x['mse'][m]['mean']


def diff(x, m=A, r=R):
    return 100 * (mse(x, m) - mse(x, r)) / mse(x, r)


def tx(shape):
    n, m = shape
    return '$' + (rf'{n}^2' if n == m else rf'{n}\times {m}') + '$'


def med(y):
    return y['median_ms']


def share(x):
    return 100 * x['v8']['cal_marginal_auto_ms'] / med(x['v8']['total_auto'])


def paired(x, ref=R, m=A):
    return x['paired_mse_minus_' + ref][m]


class Binding:
    def __init__(self):
        self.keys = {}
        self.provenance = {}
        self.claims = {}
        self.tables = {}
        self.metrics = {}

    def put(self, k, value, origin):
        require(k not in self.keys, k)
        self.keys[k] = str(value)
        self.provenance[k] = origin

    def metric(self, k, value, origin):
        require(k not in self.metrics, k)
        self.metrics[k] = dict(value=value, origin=origin)

    def bound(self, k, values, origin, d=2, mode='interval'):
        values = list(values)
        lo, hi = min(values), max(values)
        require(all(math.isfinite(x) for x in values), k)
        if mode == 'interval':
            a, b = floor_fmt(lo, d), ceil_fmt(hi, d)
            require(D(a) <= D(lo) <= D(hi) <= D(b), k)
        elif mode in ('upper', 'sci'):
            a = None
            b = ceil_sci(hi, d) if mode == 'sci' else ceil_fmt(hi, d)
            require(lo >= 0 and D(re.sub(r'\\times10\^\{(-?\d+)\}', r'e\1', b)) >= D(hi), k)
        else:
            raise ValueError(mode)
        self.claims[k] = dict(
            origin=origin,
            mode=mode,
            decimals=d,
            n=len(values),
            minimum=lo,
            maximum=hi,
            printed_lower=a,
            printed_upper=b,
            all_contained=True,
        )

    def table(self, k, rows, source):
        tab = '\n'.join((s if isinstance(s, str) else ' & '.join(map(str, s)) + r' \\') for s in rows)
        self.put(k, tab, source)
        self.tables[k] = dict(
            source=source,
            rows=sum(not isinstance(row, str) for row in rows),
        )


def measurements(C, design, hw):
    a = Binding()
    require(design['eps_vp_short_circuit'] == design['eps_deg'], 'VP tolerance')

    # Table 1: GPU runtime and speedup over BBP
    timings = list(C[P].values()) + list(C[T].values())
    times = sorted(
        timings,
        key=lambda x: (['FP64', 'FP32', 'TF32'].index(x['precision']), x['shape'][0] != x['shape'][1], x['shape']),
    )
    for prec in ('FP64', 'FP32', 'TF32'):
        z = [x for x in times if x['precision'] == prec]
        a.bound(prec.lower(), [x['speedup_auto_vs_bbp'] for x in z], prec + ' all shapes, BBP-EVD / total_auto')
    rows = []
    prev = None
    for z in times:
        v = z['v8']
        prec = z['precision']
        if prev and prev != prec:
            rows.append(r'\midrule')
        prev = prec
        vp_run = v['screened_auto'] == 'C16' and not v['short_circuited']
        stages = [number(med(v[f]), 2) for f in ('gram', 'lanczos', 'probe_recur', 'moments_screen')]
        rows.append([
            prec,
            tx(z['shape']),
            *stages,
            number(med(v['vp_c16']), 2) if vp_run else '--',
            number(v['cal_marginal_auto_ms'], 2),
            number(share(z), 1),
            number(med(v['apply_auto']), 2),
            number(med(v['total_auto']), 1),
            number(v['total_auto']['p95_ms'], 1),
            number(med(z[BB]), 1),
            number(z['speedup_auto_vs_bbp'], 2),
        ])
    a.table('tabtime', rows, P + ' + ' + T + ' + E1. Medians except Total P95. Automatic selection.')

    # Precision bounds
    real = list(C[ACC].values())
    require(len(real) == 12, 'moderate suite')
    a.bound('realmax', [abs(diff(z)) for z in real], ACC + '/absolute % vs Exact RIE', 2, 'upper')
    a.bound(
        'divmax',
        [z['max_abs_err'] for z in C['V0']['regression_gate']['candes_parity']],
        'V0/regression_gate/candes_parity/max_abs_err',
        2,
        'sci',
    )
    pr = list(C[PR].values())
    for prec, code, d in [('FP32', 'singleerr', 3), ('TF32', 'tensorerr', 2)]:
        a.bound(
            code,
            [abs(100 * x['comparison'][prec]['rel_diff_auto_vs_fp64']) for x in pr],
            PR + '/' + prec + '/100 abs(rel_diff_auto_vs_fp64)',
            d,
            'upper',
        )
    a.bound(
        'moderateerr',
        [abs(100 * x['comparison']['TF32']['rel_diff_auto_vs_fp64']) for x in pr if x['v'] == real[0]['v']],
        PR + '/moderate/TF32 absolute %',
        2,
        'upper',
    )
    audit = [v for x in pr for v in x['comparison'].values()]
    require(all(x['chol_ok'] and not x['psd_clamped'] and not x['sentinel_restarts'] for x in audit), 'precision flags')

    # Table 2: Denoising MSE on real matrices at v = 0.1
    rows = []
    last = None
    for x in real:
        if last and last != x['shape']:
            rows.append(r'\midrule')
        last = x['shape']
        sel = x['selection'][A]
        p = paired(x)
        rows.append([
            tx(x['shape']),
            NAMES[x['prior']],
            p['n'],
            *(number(mse(x, m), 6) for m in (R, A, BB, BT, LT, v9.M_SLQ)),
            number(diff(x), 3),
            rf"$ {1e5 * p['mean']:.2f}\pm {1e5 * p['se']:.2f}$",
            sel['modal_families'][0].replace('p', 'P'),
        ])
    a.table('tabreal', rows, ACC + ' + E4. Means, paired difference vs RIE x 1e5, modal selected family.')

    # Table 3: High-noise MSE and excess-MSE ratios
    sw = list(C[SW].values())
    nv = max(x['v'] for x in sw)
    rows = []
    ratios = []
    for x in sorted(sw, key=lambda z: (z['prior'], z['v'])):
        if x['v'] not in sorted({z['v'] for z in sw})[-2:]:
            continue
        ratio = [(mse(x, m) - mse(x, R)) / (mse(x) - mse(x, R)) for m in (BT, LT)]
        if x['v'] == nv:
            ratios += ratio
        rows.append([
            NAMES[x['prior']],
            x['v'],
            *(number(mse(x, m), 6) for m in (R, A, BT, LT)),
            *(number(u, 2) for u in ratio),
        ])
    a.table('tabnoise', rows, SW + ' two largest v. Last columns are ratios of excess MSE over RIE.')
    a.bound('exratio', ratios, SW + '/max v, two priors and two tuned EVD rules vs automatic, excess ratios', 0)

    # Table 4: Four- vs six-product evaluation at degree sixteen
    raw_pairs, pair_metrics, pair_audit = a100_pairs.collect()
    rows = [r'\multicolumn{5}{@{}l}{\emph{Real three-band square matrices}}\\']
    for i, (key, *rest) in enumerate(raw_pairs):
        if i == 6:
            rows.append(r'\midrule')
            rows.append(r'\multicolumn{5}{@{}l}{\emph{Rectangular matrices ($3072\times 6144$)}}\\')
        label = ('$' + key + '$') if i < 6 else RECT_NAMES[key]
        rows.append([label, *(f'{x:.3f}' for x in rest)])
    a.table('tabpaired', rows, a100_pairs.source)
    a.metric('paired_summary', {'metrics': pair_metrics, 'audit': pair_audit}, a100_pairs.source)

    # Table 5: Correlated complex MIMO channels
    mimo = list(C[MI].values())
    a.bound('mimomax', [abs(diff(x, A, G)) for x in mimo], MI + '/absolute % vs Genie', 3, 'upper')
    mospeeds = []
    rows = []
    last = None
    for x in mimo:
        if last and last != x['shape']:
            rows.append(r'\midrule')
        last = x['shape']
        t = x['timing_a100']
        if t:
            mospeeds.append(t['speedup_auto_vs_bbp'])
        u = paired(x, BB)
        rows.append([
            tx(x['shape']),
            number(x['v'], 2),
            NOISE[x['noise']],
            *(number(mse(x, m), 6) for m in (G, A, BB, BT, LW)),
            number(diff(x, A, G), 3),
            rf"$ {1e5 * u['mean']:+.2f}\pm {1e5 * u['se']:.2f}$",
            number(t['speedup_auto_vs_bbp'], 2) if t else '--',
        ])
    a.table('tabmimo', rows, MI + ' all settings. Paired automatic minus untuned BBP x 1e5. Gaussian timings only.')
    extra = list(C['V4-complex-timing'].values())
    a.bound('mospeed', mospeeds + [x['speedup_auto_vs_bbp'] for x in extra], MI + ' Gaussian and V4-complex-timing + E2')

    # Table 6: Heavy-tailed noise and isolated signal spikes
    ii = C['V2-iid']
    a.bound(
        'iidmax',
        [abs(diff(x)) for x in ii.values() if x['finite_fourth_moment']],
        'V2-iid/finite fourth moment/absolute % vs RIE',
        2,
        'upper',
    )
    rows = []
    for name, x in ii.items():
        rows.append([
            NOISE[name],
            number(x['max_s1_noise'], 3),
            *(number(mse(x, m), 5) for m in (G, R, A, BB)),
        ])
    spike = C['V2-boundary']['spiked_powerlaw']
    require(spike['shape'] == ii['gaussian']['shape'] and spike['v'] == ii['gaussian']['v'], 'boundary settings')
    rows += [r'\midrule', ['Signal spikes', '--', number(mse(spike, G), 5), '--', number(mse(spike), 5), number(mse(spike, BB), 5)]]
    a.table('tablaw', rows, 'V2-iid/largest observed noise norm and means. V2-boundary/spiked_powerlaw in Gaussian noise.')

    vm = list(C['V2-vmismatch'].values())
    a.bound('vmmax', [abs(diff(x)) for x in vm], 'V2-vmismatch/abs % vs true v RIE', 2, 'upper')

    # Table 7: Ridge regularization on a narrow spectrum
    ab = C['V1-ablation']
    us = [x for x in ab.values() if x['option'] == 'use_ustat']
    a.bound('ustat', [abs(diff(x, 'disabled', 'enabled')) for x in us], 'V1-ablation/use_ustat/abs %', 2, 'upper')
    rows = []
    for x in ab.values():
        if x['option'] != 'use_ridge':
            continue
        pe = x['paired_mse_minus_enabled']['disabled']
        rows.append([
            x['q'],
            *['$' + scientific(x['cond'][i]['median']) + '$' for i in ('disabled', 'enabled')],
            rf"$ {1e5 * pe['mean']:+.2f}\pm {1e5 * pe['se']:.2f}$",
        ])
    a.table('tabridge', rows, 'V1-ablation/use_ridge, median condition numbers and paired MSE differences.')
    return a
