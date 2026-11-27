"""Tables for the revised manuscript from results/*_main.jsonl (+ meta) and the supplementary runs.
python analyze_v5.py            -> results/tables_v5.md, results/numbers_v5.json
"""
import json, os, sys
from collections import defaultdict, Counter
import numpy as np

R = 'results'
DS = [('unsw', 'UNSW-NB15'), ('cic', 'CIC-IDS2017')]
MD = [('xgb', 'XGBoost'), ('rf', 'Random forest')]
OUT = []; NUM = {}


def load(f):
    p = os.path.join(R, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def pct(x, d=1):
    return '–' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{100 * x:.{d}f}'


def boot_mean(vals, groups, B=2000, seed=0):
    """Mean of vals with a 95% cluster-bootstrap CI over groups (alerts)."""
    vals = np.asarray(vals, float); groups = np.asarray(groups)
    if len(vals) == 0: return np.nan, np.nan, np.nan
    u, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, vals, len(u)); n = np.bincount(inv, None, len(u))
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(u), (B, len(u)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return vals.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def table(title, head, rows):
    OUT.append(f'\n**{title}**\n')
    OUT.append('| ' + ' | '.join(head) + ' |'); OUT.append('|' + '---|' * len(head))
    for r in rows: OUT.append('| ' + ' | '.join(str(c) for c in r) + ' |')


DATA = {}
for ds, _ in DS:
    recs = load(f'{ds}_main.jsonl'); meta = json.load(open(os.path.join(R, f'{ds}_main_meta.json'))) if recs else {}
    DATA[ds] = (recs, meta)


def sel(ds, model=None, threat='box'):
    return [r for r in DATA[ds][0] if (model is None or r['model'] == model) and r['threat'] == threat]


def groups_iter(threat='box'):
    for ds, dn in DS:
        for m, mn in MD:
            rs = sel(ds, m, threat)
            if rs: yield dn, mn, rs
    allr = [r | {'_g': f"{ds}{r['model']}{r['alert']}"} for ds, _ in DS for r in sel(ds, None, threat)]
    if allr: yield 'All', 'All', allr


def gid(r):
    return r.get('_g', f"{r['model']}{r['alert']}")


# ---------------- detectors, leakage, categories
rows = []
for ds, dn in DS:
    recs, meta = DATA[ds]
    if not meta: continue
    for m, mn in MD:
        q = meta['models'].get(m)
        if not q: continue
        rows.append([dn, mn, len(meta['features']), len(meta['mutable_box']), f"{q['acc']:.4f}", f"{q['precision']:.4f}",
                     f"{q['recall']:.4f}", f"{q['f1']:.4f}", q['eligible'], q['alerts'], pct(meta['leak_exact_dup_test_in_train'])])
table('Table D. Detectors, alert samples and train–test duplicate share',
      ['Data set', 'Detector', 'Features', 'Mutable', 'Accuracy', 'Precision', 'Recall', 'F1', 'Eligible', 'Certified alerts', 'Test rows duplicated in train (%)'], rows)

for ds, dn in DS:
    recs, meta = DATA[ds]
    if not meta: continue
    cats = sorted(set().union(*[set(q['eligible_categories']) for q in meta['models'].values()]),
                  key=lambda c: -meta['models']['xgb']['eligible_categories'].get(c, 0))
    rows = []
    for c in cats:
        row = [c]
        for m, _ in MD:
            q = meta['models'].get(m, {})
            row += [q.get('eligible_categories', {}).get(c, 0), q.get('alert_categories', {}).get(c, 0)]
        rows.append(row)
    table(f'Table C-{ds}. Attack categories among eligible and certified alerts ({dn})',
          ['Category', 'XGB eligible', 'XGB certified', 'RF eligible', 'RF certified'], rows)

# ---------------- soundness + tightness (box threat)
PARTS = ['rand16', 'order16', 'order64', 'bucket64', 'dep4', 'dep16', 'dep64']
rows = []; NUM['tight'] = {}
for dn, mn, rs in groups_iter('box'):
    row = [dn, mn]
    for p in PARTS:
        v, g = [], []
        for r in rs:
            ws, wa = r['singleton_width'], r['attack_width']
            if f'{p}_width' in r and ws - wa > 1e-9 * max(1, abs(ws)):
                v.append((ws - r[f'{p}_width']) / (ws - wa)); g.append(gid(r))
        mu, lo, hi = boot_mean(v, g)
        row.append(f'{pct(mu)} [{pct(lo)}, {pct(hi)}]' if p in ('order64', 'dep16', 'dep64') else pct(mu))
        NUM['tight'][f'{dn}|{mn}|{p}'] = [mu, lo, hi]
    ex = [r for r in rs if 'exact_width' in r]
    eq = [abs(r['dep64_width'] - r['exact_width']) <= 1e-7 * (1 + abs(r['exact_width'])) for r in ex]
    aq = [abs(r['attack_width'] - r['exact_width']) <= 1e-7 * (1 + abs(r['exact_width'])) for r in ex]
    row += [pct(len(ex) / len(rs)), pct(np.mean(eq)) if ex else '–', pct(np.mean(aq)) if ex else '–']
    NUM['tight'][f'{dn}|{mn}|exact_solved'] = len(ex) / len(rs)
    NUM['tight'][f'{dn}|{mn}|dep64_eq_exact'] = float(np.mean(eq)) if ex else None
    NUM['tight'][f'{dn}|{mn}|attack_eq_exact'] = float(np.mean(aq)) if ex else None
    rows.append(row)
table('Table W. Excess width removed relative to per-tree composition (%, 95% CI), exact-range agreement',
      ['Data set', 'Detector', 'Random (16)', 'Tree order (16)', 'Tree order (64)', 'Feature bucket (64)', 'Grouped (4)',
       'Grouped (16)', 'Grouped (64)', 'Exact solved', 'Grouped(64)=exact', 'Attack=exact'], rows)

# relative excess over attack and containment
rows = []
for dn, mn, rs in groups_iter('box'):
    row = [dn, mn]
    for p in ['singleton', 'order64', 'dep64', 'exact']:
        v = [(r[f'{p}_width'] - r['attack_width']) / r['attack_width'] for r in rs if f'{p}_width' in r and r['attack_width'] > 1e-12]
        row.append(pct(np.mean(v)) if v else '–')
    cont = all(r[k] for r in rs for k in r if k.endswith('_contains_attack'))
    row.append('yes' if cont else 'NO'); row.append(len(rs))
    rows.append(row)
table('Table X. Mean relative excess width over the attack-reached width (%) and containment',
      ['Data set', 'Detector', 'Per-tree', 'Tree order (64)', 'Grouped (64)', 'Exact', 'All attack extremes contained', 'Cases'], rows)

# ---------------- MILP exact extremes vs grouped vs attack
rows = []; NUM['milp'] = {}
for dn, mn, rs in groups_iter('box'):
    st, tt, ag, dg, aopt, dopt, nv = [], [], [], [], [], [], []
    for r in rs:
        if 'milp' not in r: continue
        nv.append(r['milp_vars'])
        by = defaultdict(dict)
        for q in r['milp']:
            st.append(q['status'] == 0); tt.append(q['t']); by[q['feat']][q['sense']] = q
        for j, q in by.items():
            if not all(s in q and q[s]['status'] == 0 for s in ('min', 'max')): continue
            lo, hi = q['min']['val'], q['max']['val']; w = hi - lo; sc = max(abs(lo), abs(hi), 1e-12)
            gap_a = (hi - r['attack_U'][j]) + (r['attack_L'][j] - lo)
            gap_d = (r['dep64_U'][j] - hi) + (lo - r['dep64_L'][j])
            aopt.append(gap_a <= 1e-7 * sc); dopt.append(gap_d <= 1e-7 * sc)
            if w > 1e-9 * sc:
                ag.append(gap_a / w); dg.append(gap_d / w)
    if not st: continue
    tt = np.array(tt)
    rows.append([dn, mn, len(st), f'{int(np.median(nv))}', pct(np.mean(st)), f'{np.median(tt):.3f} / {np.percentile(tt, 95):.3f} / {tt.max():.2f}',
                 pct(np.mean(aopt)), pct(np.mean(ag) if ag else 0, 2), pct(np.max(ag) if ag else 0, 2),
                 pct(np.mean(dopt)), pct(np.mean(dg) if dg else 0, 2), pct(np.max(dg) if dg else 0, 2)])
    NUM['milp'][f'{dn}|{mn}'] = dict(n=len(st), opt=np.mean(st), t_med=np.median(tt), t_p95=np.percentile(tt, 95), t_max=tt.max(),
                                     att_opt=np.mean(aopt), att_gap_mean=np.mean(ag) if ag else 0, att_gap_max=np.max(ag) if ag else 0,
                                     dep_opt=np.mean(dopt), dep_gap_mean=np.mean(dg) if dg else 0, dep_gap_max=np.max(dg) if dg else 0)
table('Table M. Exact MILP extremes of the three largest attributions compared with the attack and the grouped certificate',
      ['Data set', 'Detector', 'MILP solves', 'Variables (median)', 'Proven optimal (%)', 'Time s (median / p95 / max)',
       'Attack reaches optimum (%)', 'Attack gap mean (% of range)', 'Attack gap max', 'Grouped = optimum (%)',
       'Grouped gap mean', 'Grouped gap max'], rows)

# ---------------- complete decisions
def decisions(rs, k, label=False):
    key = f"final{'_label' if label else ''}_top{k}"; bk = f"attack_top{k}_broken{'_label' if label else ''}"
    c = Counter()
    for r in rs:
        d = r[key]
        if d == 'certified':
            c['cert_grouped' if r[f'dep64_top{k}_margin'] else 'cert_milp'] += 1
        elif d in ('broken', 'relaxed-broken'):
            c[('broken_attack' if r[bk] else 'broken_milp') if d == 'broken' else 'relaxed'] += 1
        else:
            c['unknown'] += 1
    n = len(rs); return {kk: v / n for kk, v in c.items()} | {'n': n}


NUM['dec'] = {}
for threat, tn in (('box', 'box threat'), ('real', 'realisable threat')):
    for k in (3, 5):
        rows = []
        for dn, mn, rs in groups_iter(threat):
            d = decisions(rs, k); dl = decisions(rs, k, True)
            pt = np.mean([r[f'singleton_top{k}_margin'] for r in rs])
            cert = d.get('cert_grouped', 0) + d.get('cert_milp', 0)
            brk = d.get('broken_attack', 0) + d.get('broken_milp', 0)
            row = [dn, mn, pct(pt), pct(d.get('cert_grouped', 0)), pct(d.get('cert_milp', 0)), pct(cert),
                   pct(d.get('broken_attack', 0)), pct(d.get('broken_milp', 0)), pct(brk)]
            if threat == 'real': row.append(pct(d.get('relaxed', 0)))
            row += [pct(d.get('unknown', 0), 2), pct(dl.get('broken_attack', 0) + dl.get('broken_milp', 0)), pct(dl.get('unknown', 0), 2)]
            rows.append(row)
            NUM['dec'][f'{threat}|top{k}|{dn}|{mn}'] = dict(per_tree=pt, cert_grouped=d.get('cert_grouped', 0), cert_milp=d.get('cert_milp', 0),
                                                           cert=cert, broken_attack=d.get('broken_attack', 0), broken_milp=d.get('broken_milp', 0),
                                                           broken=brk, relaxed=d.get('relaxed', 0), unknown=d.get('unknown', 0),
                                                           label_broken=dl.get('broken_attack', 0) + dl.get('broken_milp', 0),
                                                           label_unknown=dl.get('unknown', 0))
        head = ['Data set', 'Detector', 'Certified, per-tree', 'Certified, grouped', 'Certified, MILP', 'Certified, total',
                'Broken, attack', 'Broken, MILP', 'Broken, total']
        if threat == 'real': head.append('Broken on enclosing box only')
        head += ['Undecided', 'Label-preserving broken', 'Label-preserving undecided']
        table(f'Table T{k}-{threat}. Top-{k} decisions over all budgets, {tn} (% of alert-budget cases)', head, rows)

# by budget (pooled)
rows = []; NUM['by_eps'] = {}
for threat in ('box', 'real'):
    rs = [r for ds, _ in DS for r in sel(ds, None, threat)]
    for e in sorted({r['eps'] for r in rs}):
        q = [r for r in rs if r['eps'] == e]
        row = [threat, f'{int(round(100 * e))}%']
        for k in (3, 5):
            d = decisions(q, k); dl = decisions(q, k, True)
            row += [pct(d.get('cert_grouped', 0) + d.get('cert_milp', 0)), pct(d.get('broken_attack', 0) + d.get('broken_milp', 0) + d.get('relaxed', 0)),
                    pct(dl.get('broken_attack', 0) + dl.get('broken_milp', 0))]
            NUM['by_eps'][f'{threat}|{e}|top{k}'] = dict(cert=d.get('cert_grouped', 0) + d.get('cert_milp', 0),
                                                         broken=d.get('broken_attack', 0) + d.get('broken_milp', 0),
                                                         relaxed=d.get('relaxed', 0),
                                                         label_broken=dl.get('broken_attack', 0) + dl.get('broken_milp', 0))
        rows.append(row)
table('Table E. Decisions by budget, pooled over data sets and detectors (%)',
      ['Threat', 'Budget', 'Top-3 certified', 'Top-3 broken', 'Top-3 label-preserving broken', 'Top-5 certified', 'Top-5 broken',
       'Top-5 label-preserving broken'], rows)

# per-dataset/model by budget top-3 broken (box)
rows = []
for dn, mn, rs in groups_iter('box'):
    row = [dn, mn]
    for e in (0.01, 0.02, 0.05, 0.1, 0.2):
        q = [r for r in rs if r['eps'] == e]
        d = decisions(q, 3) if q else {}
        row.append(f"{pct(d.get('cert_grouped', 0) + d.get('cert_milp', 0))} / {pct(d.get('broken_attack', 0) + d.get('broken_milp', 0))}")
    rows.append(row)
table('Table E2. Top-3 certified / broken (%) by budget, box threat', ['Data set', 'Detector', '1%', '2%', '5%', '10%', '20%'], rows)

# certified radius (grid lower bound) for top-3, box threat
rows = []
for dn, mn, rs in groups_iter('box'):
    by = defaultdict(dict)
    for r in rs: by[gid(r)][r['eps']] = r['final_top3']
    rad = []
    for g, dd in by.items():
        c = [e for e in sorted(dd) if dd[e] == 'certified' and all(dd.get(e2) == 'certified' for e2 in dd if e2 <= e)]
        rad.append(max(c) if c else 0.0)
    rad = np.array(rad)
    rows.append([dn, mn, pct(np.mean(rad == 0)), pct(np.mean(rad >= 0.01)), pct(np.mean(rad >= 0.05)), pct(np.mean(rad >= 0.2))])
table('Table R. Certified top-3 radius on the budget grid (% of alerts)',
      ['Data set', 'Detector', 'Not certified at 1%', 'Radius ≥ 1%', 'Radius ≥ 5%', 'Radius ≥ 20%'], rows)

# ---------------- realisable threat vs box
rows = []
for ds, dn in DS:
    for m, mn in MD:
        B = {(r['alert'], r['eps']): r for r in sel(ds, m, 'box')}; Rr = {(r['alert'], r['eps']): r for r in sel(ds, m, 'real')}
        ks = [k for k in B if k in Rr]
        if not ks: continue
        ratio = [Rr[k]['dep64_width'] / B[k]['dep64_width'] for k in ks if B[k]['dep64_width'] > 1e-12]
        cont = np.mean([Rr[k]['dep64_contains_attack'] and Rr[k]['singleton_contains_attack'] for k in ks])
        cb = np.mean([B[k]['final_top3'] == 'certified' for k in ks]); cr = np.mean([Rr[k]['final_top3'] == 'certified' for k in ks])
        bb = np.mean([B[k]['final_top3'] == 'broken' for k in ks]); br = np.mean([Rr[k]['final_top3'] == 'broken' for k in ks])
        rb = np.mean([Rr[k]['final_top3'] == 'relaxed-broken' for k in ks])
        rows.append([dn, mn, len(ks), pct(np.median(ratio)), pct(cont), pct(cb), pct(cr), pct(bb), pct(br), pct(rb)])
table('Table Q. Realisable threat compared with the independent box (top-3, all budgets)',
      ['Data set', 'Detector', 'Paired cases', 'Grouped width, realisable / box (median %)', 'Attack contained (%)',
       'Certified, box', 'Certified, realisable', 'Broken, box', 'Broken by realisable input', 'Broken on enclosing box only'], rows)

# ---------------- sampling vs certification
rows = []; NUM['samp'] = {}
for dn, mn, rs in groups_iter('box'):
    for n in (100, 1000):
        cap = [r[f'samp{n}_maxdev'] / r['attack_maxdev'] for r in rs if r['attack_maxdev'] > 1e-12]
        under = np.mean([c < 0.9 for c in cap])
        row = [dn, mn, n, pct(np.mean(cap)), pct(under)]
        for k in (3, 5):
            br = [r for r in rs if r[f'final_top{k}'] == 'broken']
            row.append(pct(np.mean([not r[f'samp{n}_top{k}_broken'] for r in br])) if br else '–')
        rows.append(row)
        NUM['samp'][f'{dn}|{mn}|{n}'] = row[3:]
    rows.append([dn, mn, 'Certificate', '100 (upper bound)', '0', '0', '0'])
table('Table S. Sampling-based stability testing compared with the complete decision',
      ['Data set', 'Detector', 'Samples', 'Attack-reached change captured (mean %)', 'Cases underestimated by >10%',
       'Broken top-3 reported stable', 'Broken top-5 reported stable'], rows)

# ---------------- cost, memory, cells, fallback
rows = []; NUM['cost'] = {}
for dn, mn, rs in groups_iter('box'):
    def mq(key):
        v = np.array([r[key] for r in rs if key in r]); return f'{np.median(v):.3f} / {np.percentile(v, 95):.3f} / {v.max():.2f}' if len(v) else '–'
    fin = np.array([r['t_final_top3'] + r['t_final_top5'] + r['t_final_label_top3'] + r['t_final_label_top5'] for r in rs])
    nm = np.array([r['final_top3_milps'] + r['final_top5_milps'] + r['final_label_top3_milps'] + r['final_label_top5_milps'] for r in rs])
    fb = np.mean([any(r[k] for k in r if k.endswith('_fallback')) for r in rs])
    rows.append([dn, mn, mq('t_singleton'), mq('t_dep64'), mq('t_exact'), mq('t_attack'),
                 f'{np.median(fin):.3f} / {np.percentile(fin, 95):.3f} / {fin.max():.2f}', f'{np.mean(nm > 0) * 100:.1f}',
                 f"{np.median([r['mem_dep64_mb'] for r in rs]):.1f} / {np.max([r['mem_dep64_mb'] for r in rs]):.1f}",
                 f"{int(np.median([r['dep64_total_cells'] for r in rs]))} / {int(np.max([r['dep64_max_cells'] for r in rs]))}",
                 f"{int(np.median([r['full_cells'] for r in rs]))} / {float(np.max([r['full_cells'] for r in rs])):.1e}", pct(fb, 2)])
    NUM['cost'][f'{dn}|{mn}'] = rows[-1][2:]
table('Table K. Cost per alert and budget (s: median / p95 / max), memory and cell counts',
      ['Data set', 'Detector', 'Per-tree', 'Grouped (64)', 'Exact (solved)', 'Attack', 'MILP stage, 4 decisions',
       'Cases needing MILP (%)', 'Grouped memory MB (median / max)', 'Grouped cells: total median / largest group max',
       'Full joint cells (median / max)', 'Fallback (%)'], rows)

# signs
rows = []
for dn, mn, rs in groups_iter('box'):
    rows.append([dn, mn, pct(np.mean([r['singleton_sign_rate'] for r in rs])), pct(np.mean([r['dep64_sign_rate'] for r in rs]))])
table('Table G. Certified sign rate of all attributions (%)', ['Data set', 'Detector', 'Per-tree', 'Grouped (64)'], rows)

# ---------------- scaling (synthetic)
sc = load('scaling.jsonl')
if sc:
    rows = []
    for key, vals in (('depth', (3, 4, 6, 8)), ('T', (50, 100, 200, 400)), ('mutable', (2, 4, 8, 16))):
        for v in vals:
            q = [r for r in sc if r[key] == v]
            ex = [(r['singleton_width'] - r['dep64_width']) / (r['singleton_width'] - r['attack_width']) for r in q
                  if r['singleton_width'] - r['attack_width'] > 1e-9]
            exact = [abs(r['dep64_U_top'] - r['milp_val']) <= 1e-7 * (1 + abs(r['milp_val'])) for r in q if r['milp_status'] == 0]
            agap = [abs(r['milp_val'] - r['attack_U_top']) / max(abs(r['milp_val']), 1e-12) for r in q if r['milp_status'] == 0]
            rows.append([key, v, len(q), f"{np.median([r['t_dep64'] for r in q]):.3f} / {np.max([r['t_dep64'] for r in q]):.2f}",
                         f"{np.median([r['t_milp'] for r in q]):.3f} / {np.max([r['t_milp'] for r in q]):.2f}",
                         f"{np.median([r['mem_dep64'] for r in q]):.1f} / {np.max([r['mem_dep64'] for r in q]):.0f}",
                         f"{np.median([r['full_cells'] for r in q]):.1e} / {np.max([r['full_cells'] for r in q]):.1e}",
                         pct(np.mean(ex)) if ex else '–', pct(np.mean(exact)), pct(np.mean([g <= 1e-7 for g in agap])), pct(np.max(agap), 3),
                         pct(np.mean([r['milp_status'] == 0 for r in q]))])
    table('Table L. Controlled scaling on synthetic XGBoost ensembles (box half-width 0.1, 20 features)',
          ['Factor', 'Value', 'Cases', 'Grouped (64) s median / max', 'MILP s median / max', 'Grouped memory MB median / max',
           'Joint cells median / max', 'Excess removed (%)', 'Grouped = MILP optimum (%)', 'Attack = optimum (%)', 'Attack gap max (%)',
           'MILP optimal (%)'], rows)

# ---------------- supplementary runs (if present)
for ds, dn in DS:
    bg = load(f'{ds}_background.jsonl')
    if bg:
        rows = []
        for m, mn in MD:
            q = [r for r in bg if r['model'] == m]
            if not q: continue
            ref = {r['alert']: r['top3'] for r in q if r['M'] == 32 and r['seed'] == 0 and r['kind'] == 'random'}
            for (M, kind) in sorted({(r['M'], r['kind']) for r in q}):
                z = [r for r in q if r['M'] == M and r['kind'] == kind]
                same = np.mean([set(r['top3']) == set(ref[r['alert']]) for r in z if r['alert'] in ref])
                ex = [(r['singleton_width'] - r['dep64_width']) / (r['singleton_width'] - r['dep64_attack_width']) for r in z
                      if r['singleton_width'] - r['dep64_attack_width'] > 1e-9]
                cert = [r['dep64_cert3'] for r in z]; brk = [r['dep64_broken3'] for r in z]
                und = [not a and not b for a, b in zip(cert, brk)]
                # per-alert spread of the certified decision across seeds
                rows.append([mn, M, kind, len(z), pct(same), pct(np.mean(ex)), pct(np.mean(cert)), pct(np.mean(brk)), pct(np.mean(und)),
                             f"{np.median([r['t'] for r in z]):.3f}"])
        table(f'Table B-{ds}. Background sensitivity at ε = 5% ({dn})',
              ['Detector', 'Background size', 'Kind', 'Cases', 'Same top-3 as reference (%)', 'Excess removed (%)',
               'Top-3 certified (%)', 'Top-3 broken (%)', 'Undecided (%)', 'Time s (median)'], rows)
        # decision stability across seeds per alert
        rows = []
        for m, mn in MD:
            q = [r for r in bg if r['model'] == m and r['kind'] == 'random']
            for M in sorted({r['M'] for r in q}):
                per = defaultdict(list)
                for r in q:
                    if r['M'] == M: per[r['alert']].append(r['dep64_cert3'])
                agree = np.mean([len(set(v)) == 1 for v in per.values()])
                rows.append([mn, M, len(per), pct(agree)])
        table(f'Table B2-{ds}. Agreement of the top-3 certification decision across five background seeds ({dn})',
              ['Detector', 'Background size', 'Alerts', 'Same decision for all seeds (%)'], rows)

    cf = load(f'{ds}_configs.jsonl')
    if cf:
        rows = []
        for (m, T, dep) in sorted({(r['model'], r['n_trees'], r['depth']) for r in cf}, key=lambda t: (t[0] != 'xgb', t[1], t[2])):
            q = [r for r in cf if (r['model'], r['n_trees'], r['depth']) == (m, T, dep)]
            ex = [(r['singleton_width'] - r['dep64_width']) / (r['singleton_width'] - r['dep64_attack_width']) for r in q
                  if r['singleton_width'] - r['dep64_attack_width'] > 1e-9]
            cert = np.mean([r['dep64_cert3'] for r in q]); pt = np.mean([r['singleton_cert3'] for r in q])
            brk = np.mean([r['dep64_broken3'] for r in q])
            fin = [r.get('dep64_final3') for r in q]
            fc = pct(np.mean([f == 'certified' for f in fin])) if fin[0] else '–'
            fb = pct(np.mean([f == 'broken' for f in fin])) if fin[0] else '–'
            fu = pct(np.mean([f == 'unknown' for f in fin]), 1) if fin[0] else '–'
            rows.append(['XGBoost' if m == 'xgb' else 'Random forest', T, dep, f"{q[0]['f1']:.4f}", len(q), pct(np.mean(ex)) if ex else '–',
                         pct(pt), pct(cert), pct(brk), pct(1 - cert - brk, 1), fc, fb, fu,
                         f"{np.median([r['t_singleton'] for r in q]):.3f}", f"{np.median([r['t_dep64'] for r in q]):.3f} / {np.max([r['t_dep64'] for r in q]):.2f}"])
        table(f'Table F-{ds}. Detector configurations, ε ∈ {{2%, 10%}} ({dn})',
              ['Detector', 'Trees', 'Depth', 'F1', 'Cases', 'Excess removed (%)', 'Top-3 cert. per-tree', 'Top-3 cert. grouped',
               'Top-3 broken by attack', 'Open after grouped + attack', 'Algorithm 2 certified', 'Algorithm 2 broken', 'Algorithm 2 undecided',
               'Per-tree + attack s', 'Algorithm 2 s (median / max)'], rows)

    se = load(f'{ds}_sensitivity.jsonl')
    if se:
        rows = []
        for m, mn in MD:
            q = [r for r in se if r['model'] == m]
            for g in sorted({r['g'] for r in q}):
                row = [mn, g]
                for cap in sorted({r['cap'] for r in q}):
                    z = [r for r in q if r['g'] == g and r['cap'] == cap]
                    ex = [(r['singleton_width'] - r['width']) / (r['singleton_width'] - r['attack_width']) for r in z
                          if r['singleton_width'] - r['attack_width'] > 1e-9]
                    row.append(f"{pct(np.mean(ex)) if ex else '–'} / {np.median([r['t'] for r in z]):.3f} / {np.max([r['mem_mb'] for r in z]):.0f}")
                rows.append(row)
        caps = sorted({r['cap'] for r in se})
        table(f'Table H-{ds}. Sensitivity to maximum group size g and cell cap: excess removed % / median s / max MB ({dn})',
              ['Detector', 'g'] + [f'cap {c:.0e}' for c in caps], rows)

    pa = load(f'{ds}_partitions.jsonl')
    if pa:
        rows = []
        for m, mn in MD:
            q = [r for r in pa if r['model'] == m]
            if not q: continue
            row = [mn, len(q)]
            for p in ('random64', 'order64', 'bucket64', 'greedy64', 'localsearch'):
                ex = [(r['singleton_width'] - r[f'{p}_width']) / (r['singleton_width'] - r['attack_width']) for r in q
                      if r['singleton_width'] - r['attack_width'] > 1e-9]
                row.append(f"{pct(np.mean(ex))} / {np.median([r[f't_{p}'] for r in q]):.3f}")
            rows.append(row)
        table(f'Table P-{ds}. Partition strategies at ε = 5%: excess removed % / median s ({dn})',
              ['Detector', 'Alerts', 'Random (64)', 'Tree order (64)', 'Feature bucket (64)', 'Greedy dependency (64)', 'Greedy + local search'], rows)

    ra = load(f'{ds}_rational.jsonl')
    if ra:
        rows = []
        for m, mn in MD:
            q = [r for r in ra if r['model'] == m]
            if not q: continue
            rows.append([mn, len(q), f"{max(r['max_abs_err'] for r in q):.1e}", pct(np.mean([r['sign_decisions_agree'] for r in q])),
                         f"{min(r['min_nonzero_bound'] for r in q if r['min_nonzero_bound']):.1e}", f"{np.median([r['t_rational'] for r in q]):.2f}"])
        table(f'Table N-{ds}. Exact rational re-verification of per-tree certificates at ε = 2% ({dn})',
              ['Detector', 'Alerts', 'Max |float − rational|', 'Sign decisions agree (%)', 'Smallest non-zero bound', 'Rational time s (median)'], rows)

    mo = load(f'{ds}_milponly.jsonl')
    if mo:
        rows = []
        for m, mn in MD:
            q = [r for r in mo if r['model'] == m]
            if not q: continue
            ta = np.array([r['t_alg2'] for r in q]); tm = np.array([r['t_milponly'] for r in q])
            rows.append([mn, len(q), pct(np.mean([r['alg2'] == r['milponly'] for r in q])), f'{np.median(ta):.3f} / {ta.max():.2f}',
                         f'{np.median(tm):.3f} / {tm.max():.2f}', f"{np.median(tm / ta):.1f}", f"{int(np.median([r['milponly_milps'] for r in q]))}",
                         pct(np.mean([r['alg2_milps'] > 0 for r in q]))])
        table(f'Table A2-{ds}. Algorithm 2 compared with a MILP-only decision of every pair, top-3, ε ∈ {{2%, 10%}} ({dn})',
              ['Detector', 'Cases', 'Same decision (%)', 'Algorithm 2 s (median / max)', 'MILP only s (median / max)',
               'Speed-up (median)', 'Programs, MILP only (median)', 'Cases where Algorithm 2 needs MILP (%)'], rows)

    tm = load(f'{ds}_timing.jsonl')
    if tm:
        rows = []
        for m, mn in MD:
            q = [r for r in tm if r['model'] == m]
            if not q: continue
            def mq(k):
                v = np.array([r[k] for r in q]); return f'{np.median(v):.3f} / {np.percentile(v, 95):.3f} / {v.max():.2f}'
            rows.append([mn, len(q), mq('t_singleton'), mq('t_dep64'), mq('t_attack'), mq('t_milp_stage'), mq('t_alg2')])
            NUM.setdefault('timing', {})[f'{dn}|{mn}'] = {k: float(np.median([r[k] for r in q])) for k in ('t_singleton', 't_dep64', 't_attack', 't_alg2')}
        table(f'Table K2-{ds}. Wall-clock cost per alert and budget without memory profiling, s (median / p95 / max) ({dn})',
              ['Detector', 'Cases', 'Per-tree', 'Grouped (64), all objectives', 'Attack', 'MILP stage', 'Algorithm 2, top-3 and top-5'], rows)

open(os.path.join(R, 'tables_v5.md'), 'w').write('\n'.join(OUT) + '\n')
json.dump(NUM, open(os.path.join(R, 'numbers_v5.json'), 'w'), indent=1, default=float)
print('\n'.join(OUT))
