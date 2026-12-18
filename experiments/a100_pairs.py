"""Archive-only cross-checks for the matched FP64, spike and precision comparisons."""
from pathlib import Path
import csv, io, hashlib, statistics as st, json, math
base=Path(__file__).resolve().parent/'r3_paired'
source='r3_paired/results/stage1_a100_verified.json and r3_stage2_supplement_a100.json'
def same(a,b):
    if not math.isclose(a,b,rel_tol=1e-10,abs_tol=2e-14):raise ValueError((a,b))

def collect():
    for line in (base/'SHA256SUMS.txt').read_text('utf8').splitlines():
        h,path=line.split('  ',1)
        if hashlib.sha256((base/path).read_bytes()).hexdigest()!=h:raise ValueError(path)
    load=lambda name:json.loads((base/'results'/name).read_bytes())
    s=load('stage1_a100_verified.json')
    j=load('r3_stage2_supplement_a100.json')
    assert j['gpu']==s['core']['env']['device']=='NVIDIA A100-SXM4-80GB'
    assert j['c99_backend']=='c99_more_tr_lm'
    read=lambda part,key:list(csv.DictReader(io.StringIO(s[part]['csvs'][key+'.csv'])))
    pct=lambda x,y:100*(x-y)/y
    trials=read('core','trials')
    assert len(trials)==1920
    gaps=[]
    for k in range(10,22):
        a=[x for x in trials if x['label']=='core-'+str(k)]
        assert len(a)==128 and all(x['n']==x['N']=='3072' and x['Q']=='8' for x in a)
        values=lambda t:{int(x['seed']):float(x['mse']) for x in a if x['arm']==t}
        v,w=values('C16'),values('P16')
        assert len(v)==32 and v.keys()==w.keys()
        gaps.append(pct(st.mean(v.values()),st.mean(w.values())))
    narrow=[x for x in trials if x['arm']=='C16' and x['label']=='core-20']
    assert len(narrow)==32 and all(x['prior']=='narrow' and float(x['v'])==0.1 for x in narrow)
    contrast={k:st.mean(float(x[k]) for x in narrow) for k in ('score_gap','delta','displacement','metric_shift','cross')}
    same(contrast['delta'],contrast['score_gap']+contrast['metric_shift']+contrast['cross'])
    assert format(1e5*contrast['score_gap'],'.3f')=='1.695' and format(1e5*contrast['delta'],'.3f')=='-1.418'
    small={x['scope']:float(x['median_speed_vs_P16']) for x in read('core','timing') if x['label']=='core-22' and x['arm']=='C16' and x['n']=='2048' and x['N']=='3072' and x['prior']=='asymmetric'}
    r={x['arm']:x for x in read('probe','trials') if x['label']=='probe-45' and x['draw']=='6'}
    assert r['Auto']['family']==r['Auto']['screen']=='p12' and r['C16']['family']=='C16'
    assert float(r['C16']['circuit_rel'])>1e-7 and float(r['Auto']['circuit_rel'])<1e-7
    v=dict(matmin=f'{min(gaps):.3f}',matmax=f'{max(gaps):.3f}',matback=f"{small['total']:.3f}",
           matrel=f"{float(r['C16']['circuit_rel'])*1e6:.2f}",mataut=f"{float(r['Auto']['circuit_rel'])*1e14:.2f}")
    raw=[]
    a=j['part_a']
    for i,x in enumerate(a['square_scaling_fp64']):
        assert (x['n'],x['inputs'],x['reps'])==[(3072,3,7),(4096,3,7),(6144,3,7),(8192,3,5),(12288,3,5),(16384,2,4)][i]
        gap=pct(x['mean_C16'],x['mean_P16'])
        same(gap,x['gap_C16_vs_P16_pct'])
        assert x['max_circuit_rel']<1e-7
        raw.append([str(x['n'])+'^2',x['apply_speedup_C16_vs_P16'],x['total_speedup_C16_vs_P16'],x['total_speedup_Auto_vs_P16'],gap])
    assert len(raw)==6
    assert 1.04<=min(row[2] for row in raw)<=max(row[2] for row in raw)<=1.28
    assert all(0<row[-1]<0.17 for row in raw)
    for i,x in enumerate(a['rect_3072x6144']):
        assert x['shape']==[3072,6144] and x['beta']==1+i//2 and x['draws']==[16,16,12,12][i]
        assert x['prior']==['asymmetric','near_low_rank'][i%2]
        t=x['timing']
        gap=pct(x['mean_C16'],x['mean_P16'])
        same(gap,x['gap_C16_vs_P16_pct'])
        same(x['paired_C16_minus_P16']['mean'],x['mean_C16']-x['mean_P16'])
        assert x['max_circuit_rel']<1e-7
        raw.append([['R3','RL','C3','CL'][i],t['apply']['C16']['speedup_vs_P16'],t['total']['C16']['speedup_vs_P16'],t['total']['Auto']['speedup_vs_P16'],gap])
    assert len(raw)==10
    z=j['part_b']['rows']
    assert len(z)==16 and len({x['seed'] for x in z})==16 and all(x['Auto']['family']=='C16' for x in z)
    avg={k:st.mean(x[k]['mse'] if isinstance(x[k],dict) else x[k] for x in z) for k in ('P16','C16','bbp','genie','exact_P16','Auto','P12')}
    b=j['part_b']['summary']
    for k,y in avg.items():same(y,b['means'][k])
    for k,l in [('P16','bbp'),('C16','P16')]:
        d=[x[k]['mse']-(x[l] if l=='bbp' else x[l]['mse']) for x in z]
        m,se=st.mean(d),st.stdev(d)/4
        rec=b['paired_'+k+'_minus_'+l.upper()]
        for name,y in [('mean',m),('se',se),('lo95',m-2.131449545559323*se),('hi95',m+2.131449545559323*se)]:same(y,rec[name])
    v.update(matpre=f"{pct(avg['P16'],avg['bbp']):.4f}",matpost=f"{pct(avg['C16'],avg['bbp']):.4f}",
             matci1=f"{rec['lo95']*1e7:.2f}",matci2=f"{rec['hi95']*1e7:.2f}",matgap=f"{pct(avg['C16'],avg['P16']):.4f}")
    diag=[]
    for i,t in enumerate(j['part_c']['results']):
        assert t['summary']['n']==[3072,8192][i] and len(t['rows'])==[4,2][i]
        tab={}
        for mode in ('TF32','FP32'):
            for arm in ('P16','C16','C16via6'):
                vals=[]
                for r in t['rows']:
                    y=abs(pct(r[mode]['mse_'+arm],r['FP64']['mse_'+arm]))
                    same(y,r[mode]['rel_diff_'+arm+'_pct'])
                    vals.append(y)
                same(max(vals),t['summary'][mode+'_max_rel_'+arm+'_pct'])
                tab[mode+arm]=max(vals)
        v['matfour'+str(i)]=f"{tab['TF32C16']:.2f}"
        v['matsix'+str(i)]=f"{tab['TF32C16via6']:.4f}"
        diag.append(tab)
    return raw,v,dict(status='PASS',core_3072x3072_relative_MSE_pct=gaps,small=small,narrow_0p1=contrast,spike_means=avg,
                       spike_difference=rec,precision_max_pct=diag,matched_table=raw,
                       scope='Timing ratios are saved medians of within-input ratios. No per-repeat recovery from summary data.')
def register(a):
    raw,v,_=collect()
    rows=[]
    for i,(key,*rest) in enumerate(raw):
        if i==6:rows.append(r'\midrule')
        rows.append([('$'+key+'$' if i<6 else key),*[f'{x:.3f}' for x in rest]])
    a.table('tabpaired',rows,source)
    for k,y in v.items():a.put(k,y,source)
if __name__=='__main__':print(json.dumps(collect()[1],indent=2))
