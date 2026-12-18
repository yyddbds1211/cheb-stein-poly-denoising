"""Check numerical table entries against the individual archived measurements."""
from statistics import mean, median, stdev
from math import sqrt
import re
from bind_v9_ieee_access import require as check

CS = 'Cheb-SURE m<=4'
RI = 'Exact RIE'
BB = 'BBP-EVD'
BO = 'BBP-EVD (oracle eta)'
LW = 'LW-Epan'
LO = 'LW-Epan (oracle h)'
SL = 'SLQ-LW'
GN = 'Genie'
TR = 'Exact-trace d=16 (reg)'
NS = 'Cheb-SURE m<=4 (no-SC)'


def pct(a, b_val):
    return 100.0 * (a - b_val) / b_val


def draw_mse(d, arm):
    return mean(r['mse'][arm] for r in d['draws'])


def draw_diff(d, a_arm, b_arm, scale=1.0):
    vals = [(r['mse'][a_arm] - r['mse'][b_arm]) * scale for r in d['draws']]
    return mean(vals), stdev(vals) / sqrt(len(vals))


def md_ms(node):
    return median(node['samples_ms'])


def p95_ms(node):
    xs = sorted(node['samples_ms'])
    u = 0.95 * (len(xs) - 1)
    i = int(u)
    return xs[i] + (u - i) * (xs[i + 1] - xs[i]) if i + 1 < len(xs) else xs[i]


def extract_rows(body):
    out = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(r'\midrule') or line.startswith(r'\multicolumn') or line.startswith(r'\cmidrule'):
            continue
        if '&' not in line:
            continue
        line = re.sub(r'\\\\\s*$', '', line).strip()
        cells = [c.strip().replace('$', '') for c in line.split('&')]
        out.append(cells)
    return out


def check_round(printed_str, actual_val, where):
    s = printed_str.strip()
    dp = len(s.split('.')[-1]) if '.' in s else 0
    check(round(float(actual_val), dp) == float(s), f'{where}: printed={s} vs actual={actual_val}')


def check_sci(printed_str, actual_val, where):
    m = re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\\times10\^\{([+-]?\d+)\}', printed_str.strip())
    check(m is not None, f'{where}: bad scientific format {printed_str}')
    mant_s, exp_s = m.group(1), m.group(2)
    dp = len(mant_s.split('.')[-1]) if '.' in mant_s else 0
    exp_actual = f'{actual_val:.{dp}e}'
    am, ae = exp_actual.split('e')
    check(float(am) == float(mant_s) and int(ae) == int(exp_s), f'{where}: printed={printed_str} vs actual={actual_val}')


def verify_tables(tables, notes, Z, cases):
    checked_cells = 0

    # 1. Table 1 (tab:time)
    t1_rows = extract_rows(tables['tabtime'])
    timings = {}
    for key in ('V3-FP64-timing', 'E1-fp64-20k', 'V3-F32-TF32-timing'):
        for d in cases[key].values():
            n, ncol = d['shape']
            sh = f'{n}^2' if n == ncol else rf'{n}\times {ncol}'
            timings[d['precision'], sh] = d
    check(len(t1_rows) == len(timings) == 18, f'Table 1 row count {len(t1_rows)}')
    stages = ('gram', 'lanczos', 'probe_recur', 'moments_screen', 'vp_c16')
    for row in t1_rows:
        d = timings[row[0], row[1]]
        u = d['v8']
        st_vals = [md_ms(u[k]) for k in stages]
        cal = sum(st_vals[1:])
        tot = md_ms(u['total_auto'])
        sh_pct = 100.0 * cal / tot
        bbp_m = md_ms(d[BB])
        spd = bbp_m / tot
        expected = [*st_vals, cal, sh_pct, md_ms(u['apply_auto']), tot, p95_ms(u['total_auto']), bbp_m, spd]
        for col_idx, (p_tok, val) in enumerate(zip(row[2:], expected), 3):
            check_round(p_tok, val, f'Table1:{row[0]}:{row[1]}:col{col_idx}')
            checked_cells += 1
    for order_k in (4096, 8192):
        tok = notes['gesvd'][f'{order_k}^2']
        d = timings['FP64', f'{order_k}^2']
        gesvd_spd = md_ms(d['GESVD']) / md_ms(d['v8']['total_auto'])
        check_round(tok, gesvd_spd, f'Table1:GESVD:{order_k}')
        check(list(d['shape']) == [order_k, order_k], f'Table 1 timing case {order_k}')
        checked_cells += 2

    # 2. Table 2 (tab:real)
    t2_rows = extract_rows(tables['tabreal'])
    real_cases = list(cases['V2-table1'].values()) + list(cases['E4-real-6k-acc'].values())
    check(len(t2_rows) == len(real_cases) == 12, 'Table 2 row count')
    max_real_gap = 0.0
    for row, d in zip(t2_rows, real_cases):
        check(int(row[2]) == len(d['draws']), 'Table 2 trials')
        checked_cells += 1
        arms = (RI, CS, BB, BO, LO, SL)
        for p_tok, arm in zip(row[3:9], arms):
            check_round(p_tok, draw_mse(d, arm), f'Table2:{row[0]}:{row[1]}:{arm}')
            checked_cells += 1
        g_val = pct(draw_mse(d, CS), draw_mse(d, RI))
        max_real_gap = max(max_real_gap, abs(g_val))
        check_round(row[9], g_val, f'Table2:gap:{row[0]}:{row[1]}')
        m_diff, se_diff = draw_diff(d, CS, RI, 1e5)
        pm_parts = [s.strip() for s in row[10].split(r'\pm')]
        check_round(pm_parts[0], m_diff, 'Table2:delta_mean')
        check_round(pm_parts[1], se_diff, 'Table2:delta_se')
        checked_cells += 3

    # 3. Table 3 (tab:noise)
    t3_rows = extract_rows(tables['tabnoise'])
    sw_high = [
        d
        for d in sorted(cases['V2-noise-sweep'].values(), key=lambda z: (z['prior'], z['v']))
        if d['v'] in (0.5, 1.0)
    ]
    check(len(t3_rows) == len(sw_high) == 4, 'Table 3 row count')
    for row, d in zip(t3_rows, sw_high):
        check_round(row[1], d['v'], 'Table3:v')
        checked_cells += 1
        for p_tok, arm in zip(row[2:6], (RI, CS, BO, LO)):
            check_round(p_tok, draw_mse(d, arm), f'Table3:{arm}')
            checked_cells += 1
        r_bo = (draw_mse(d, BO) - draw_mse(d, RI)) / (draw_mse(d, CS) - draw_mse(d, RI))
        r_lo = (draw_mse(d, LO) - draw_mse(d, RI)) / (draw_mse(d, CS) - draw_mse(d, RI))
        check(draw_mse(d, CS) > draw_mse(d, RI) and r_bo > 0 and r_lo > 0, 'Table3 positive excess')
        check_round(row[6], r_bo, 'Table3:ratio_BO')
        check_round(row[7], r_lo, 'Table3:ratio_LO')
        checked_cells += 2

    # 4. Table 4 (tab:paired)
    t4_rows = extract_rows(tables['tabpaired'])
    pa = Z['part_a']
    expected_t4 = []
    for x in pa['square_scaling_fp64']:
        expected_t4.append([
            f"{x['n']}^2",
            x['apply_speedup_C16_vs_P16'],
            x['total_speedup_C16_vs_P16'],
            x['total_speedup_Auto_vs_P16'],
            pct(x['mean_C16'], x['mean_P16']),
        ])
    rect_labels = ('Real, three bands', 'Real, near low rank', 'Complex, three bands', 'Complex, near low rank')
    for lbl, x in zip(rect_labels, pa['rect_3072x6144']):
        tm = x['timing']
        expected_t4.append([
            lbl,
            tm['apply']['C16']['speedup_vs_P16'],
            tm['total']['C16']['speedup_vs_P16'],
            tm['total']['Auto']['speedup_vs_P16'],
            pct(x['mean_C16'], x['mean_P16']),
        ])
    check(len(t4_rows) == len(expected_t4) == 10, 'Table 4 row count')
    for row, exp in zip(t4_rows, expected_t4):
        check(row[0] == exp[0], f'Table4 label {row[0]} vs {exp[0]}')
        for p_tok, val in zip(row[1:], exp[1:]):
            check_round(p_tok, val, f'Table4:{row[0]}')
            checked_cells += 1

    # 5. Table 5 (tab:mimo)
    t5_rows = extract_rows(tables['tabmimo'])
    mimo_cases = list(cases['V4-complex-mimo'].values())
    check(len(t5_rows) == len(mimo_cases) == 18, 'Table 5 row count')
    max_mimo_gap = 0.0
    for row, d in zip(t5_rows, mimo_cases):
        check_round(row[1], d['v'], 'Table5:v')
        checked_cells += 1
        for p_tok, arm in zip(row[3:8], (GN, CS, BB, BO, LW)):
            check_round(p_tok, draw_mse(d, arm), f'Table5:{arm}')
            checked_cells += 1
        g_genie = pct(draw_mse(d, CS), draw_mse(d, GN))
        max_mimo_gap = max(max_mimo_gap, abs(g_genie))
        check_round(row[8], g_genie, 'Table5:gap_genie')
        m_diff, se_diff = draw_diff(d, CS, BB, 1e5)
        pm_parts = [s.strip() for s in row[9].split(r'\pm')]
        check_round(pm_parts[0], m_diff, 'Table5:delta_bbp')
        check_round(pm_parts[1], se_diff, 'Table5:se_bbp')
        checked_cells += 3
        if d['timing_a100']:
            spd = md_ms(d['timing_a100'][BB]) / md_ms(d['timing_a100']['v8']['total_auto'])
            check_round(row[10], spd, 'Table5:speedup')
            checked_cells += 1
        else:
            check(row[10] == '--', 'Table5 untimed dash')
    extra_mimo = sorted(
        list(cases['V4-complex-timing'].values()) + list(cases['E2-complex-8k'].values()),
        key=lambda r: tuple(r['shape']),
    )
    check(len(extra_mimo) == 4, 'Table5 extra MIMO shapes')
    for d in extra_mimo:
        spd = md_ms(d[BB]) / md_ms(d['v8']['total_auto'])
        n, ncol = d['shape']
        sh = f'{n}^2' if n == ncol else rf'{n}\times {ncol}'
        tok = f'{spd:.2f}'
        check(notes['extra_mimo'][sh] == tok, f'Table 5 extra speedup {sh} {tok}')
        checked_cells += 1
    check_round(notes['extra_mimo_v'], extra_mimo[0]['v'], 'Table5 extra v')
    checked_cells += 1

    # 6. Table 6 (tab:law)
    t6_rows = extract_rows(tables['tablaw'])
    iid_cases = list(cases['V2-iid'].values())
    check(len(t6_rows) == 7, 'Table 6 row count')
    for row, d in zip(t6_rows[:6], iid_cases):
        s1_max = max(r['s1_noise'] for r in d['draws'])
        check_round(row[1], s1_max, f'Table6:s1:{row[0]}')
        checked_cells += 1
        for p_tok, arm in zip(row[2:], (GN, RI, CS, BB)):
            check_round(p_tok, draw_mse(d, arm), f'Table6:{row[0]}:{arm}')
            checked_cells += 1
    spike = cases['V2-boundary']['spiked_powerlaw']
    check(t6_rows[6][0] == 'Signal spikes' and t6_rows[6][1] == '--' and t6_rows[6][3] == '--', 'Table6 spike row')
    for idx_col, arm in ((2, GN), (4, CS), (5, BB)):
        check_round(t6_rows[6][idx_col], draw_mse(spike, arm), f'Table6:spike:{arm}')
        checked_cells += 1

    # 7. Table 7 (tab:ridge)
    t7_rows = extract_rows(tables['tabridge'])
    ridge_cases = [x for x in cases['V1-ablation'].values() if x['option'] == 'use_ridge']
    check(len(t7_rows) == len(ridge_cases) == 2, 'Table 7 row count')
    for row, d in zip(t7_rows, ridge_cases):
        check(int(row[0]) == d['q'], 'Table7:Q')
        cond_dis = median(r['cond']['disabled'] for r in d['draws'])
        cond_en = median(r['cond']['enabled'] for r in d['draws'])
        check_sci(row[1], cond_dis, 'Table7:cond_floor')
        check_sci(row[2], cond_en, 'Table7:cond_ridge')
        vals = [(r['mse']['disabled'] - r['mse']['enabled']) * 1e5 for r in d['draws']]
        m_val, se_val = mean(vals), stdev(vals) / sqrt(len(vals))
        pm_parts = [s.strip() for s in row[3].split(r'\pm')]
        check_round(pm_parts[0], m_val, 'Table7:diff_mean')
        check_round(pm_parts[1], se_val, 'Table7:diff_se')
        checked_cells += 5

    check(checked_cells == 624, f'Expected 624 checked table numeric cells, got {checked_cells}')
    return checked_cells
