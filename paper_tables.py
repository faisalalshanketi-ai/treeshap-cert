"""Manuscript tables for Sections 8.7-8.8 and Appendix B, generated from the raw results -> ../paper/v5/gen/*.md"""
import json, os
from collections import defaultdict
import numpy as np

import sys
R = 'results'; OUT = sys.argv[1] if len(sys.argv) > 1 else 'results/paper_tables'; os.makedirs(OUT, exist_ok=True)
DS = [('unsw', 'UNSW-NB15'), ('cic', 'CIC-IDS2017')]; MD = [('xgb', 'XGBoost'), ('rf', 'Random forest')]
ld = lambda f: [json.loads(l) for l in open(os.path.join(R, f))] if os.path.exists(os.path.join(R, f)) else []
p = lambda x, d=1: f'{100 * x:.{d}f}'
def md(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + ':--|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]) + '\n'
def exr(q, a, b, att):
    v = [(r[a] - r[b]) / (r[a] - r[att]) for r in q if r[a] - r[att] > 1e-9]
    return np.mean(v) if v else float('nan')

# Table 8: background
rows = []
for M, kind in ((16, 'random'), (32, 'random'), (64, 'random'), (128, 'random'), (32, 'kmeans')):
    row = [f'{M} rows' + (' (k-means)' if kind == 'kmeans' else '')]
    for ds, _ in DS:
        bg = ld(f'{ds}_background.jsonl')
        for m, _ in MD:
            q = [r for r in bg if r['model'] == m]
            ref = {r['alert']: r['top3'] for r in q if r['M'] == 32 and r['seed'] == 0 and r['kind'] == 'random'}
            z = [r for r in q if r['M'] == M and r['kind'] == kind]
            same = np.mean([set(r['top3']) == set(ref[r['alert']]) for r in z])
            cert = np.mean([r['dep64_cert3'] for r in z])
            if kind == 'random':
                per = defaultdict(list)
                for r in z: per[r['alert']].append(r['dep64_cert3'])
                agree = p(np.mean([len(set(v)) == 1 for v in per.values()]))
            else:
                agree = '–'
            row.append(f'{p(same)} / {p(cert)} / {agree}')
    rows.append(row)
open(f'{OUT}/t8_background.md', 'w').write(md(['Background', 'UNSW-NB15 XGBoost', 'UNSW-NB15 RF', 'CIC-IDS2017 XGBoost', 'CIC-IDS2017 RF'], rows))

# Table 9: partitions
rows = []
for ds, dn in DS:
    pa = ld(f'{ds}_partitions.jsonl')
    for m, mn in MD:
        q = [r for r in pa if r['model'] == m]
        if not q: continue
        row = [dn, mn]
        for k in ('random64', 'order64', 'bucket64', 'greedy64', 'localsearch'):
            t = np.median([r[f't_{k}'] + (r['t_greedy64'] if k == 'localsearch' else 0) for r in q])
            row.append(f"{p(exr(q, 'singleton_width', f'{k}_width', 'attack_width'))} ({t:.3f} s)")
        rows.append(row)
open(f'{OUT}/t9_partitions.md', 'w').write(md(['Data set', 'Detector', 'Random', 'Tree order', 'Feature bucket', 'Greedy dependency', 'Greedy + local search'], rows))

# Table 10: cost (clean timing) + memory/cells/fallback from main runs
rows = []
for ds, dn in DS:
    tm = ld(f'{ds}_timing.jsonl'); mainr = [r for r in ld(f'{ds}_main.jsonl') if r['threat'] == 'box']
    for m, mn in MD:
        q = [r for r in tm if r['model'] == m]; z = [r for r in mainr if r['model'] == m]
        if not q: continue
        f = lambda k: f"{np.median([r[k] for r in q]):.3f} / {np.max([r[k] for r in q]):.2f}"
        need = np.mean([any(r[k + '_milps'] > 0 for k in ('final_top3', 'final_top5', 'final_label_top3', 'final_label_top5')) for r in z])
        rows.append([dn, mn, f('t_singleton'), f('t_dep64'), f('t_attack'), f('t_milp_stage'), p(need),
                     f"{np.max([r['mem_dep64_mb'] for r in z]):.0f}", f"{np.max([r['dep64_max_cells'] for r in z]):,}",
                     f"{np.max([r['full_cells'] for r in z]):.1e}", '0'])
open(f'{OUT}/t10_cost.md', 'w').write(md(['Data set', 'Detector', 'Per-tree, s', 'Grouped (64), s', 'Attack, s', 'MILP stage, s', 'Cases needing MILP (%)',
                                          'Peak memory, MB', 'Largest group, cells', 'Full joint cells, max', 'Fallback (%)'], rows))

# Table 11: scaling
sc = ld('scaling.jsonl'); rows = []
for key, vals, name in (('depth', (3, 4, 6, 8), 'Depth'), ('T', (50, 100, 200, 400), 'Trees'), ('mutable', (2, 4, 8, 16), 'Mutable features')):
    for v in vals:
        q = [r for r in sc if r[key] == v]
        ex = exr(q, 'singleton_width', 'dep64_width', 'attack_width')
        eq = np.mean([abs(r['dep64_U_top'] - r['milp_val']) <= 1e-7 * (1 + abs(r['milp_val'])) for r in q])
        att = np.mean([abs(r['milp_val'] - r['attack_U_top']) <= 1e-7 * (1 + abs(r['milp_val'])) for r in q])
        rows.append([name, v, f"{np.median([r['t_dep64'] for r in q]):.3f} / {np.max([r['t_dep64'] for r in q]):.2f}",
                     f"{np.median([r['t_milp'] for r in q]):.3f} / {np.max([r['t_milp'] for r in q]):.2f}",
                     f"{np.max([r['mem_dep64'] for r in q]):.0f}", f"{np.max([r['full_cells'] for r in q]):.1e}",
                     p(ex), p(eq), p(att), p(np.mean([r['milp_status'] == 0 for r in q]))])
open(f'{OUT}/t11_scaling.md', 'w').write(md(['Factor', 'Value', 'Grouped (64), s', 'MILP, s', 'Peak memory, MB', 'Joint cells, max',
                                             'Excess removed (%)', 'Grouped = optimum (%)', 'Attack = optimum (%)', 'MILP optimal (%)'], rows))

# Table B2: Algorithm 2 vs MILP only
rows = []
for ds, dn in DS:
    mo = ld(f'{ds}_milponly.jsonl')
    for m, mn in MD:
        q = [r for r in mo if r['model'] == m]
        if not q: continue
        ta = np.array([r['t_alg2'] for r in q]); tmm = np.array([r['t_milponly'] for r in q])
        rows.append([dn, mn, len(q), p(np.mean([r['alg2'] == r['milponly'] for r in q])), f'{np.median(ta):.3f} / {ta.max():.2f}',
                     f'{np.median(tmm):.3f} / {tmm.max():.2f}', f'{np.median(tmm / ta):.1f}', int(np.median([r['milponly_milps'] for r in q]))])
open(f'{OUT}/tB2_milponly.md', 'w').write(md(['Data set', 'Detector', 'Cases', 'Same decision (%)', 'Algorithm 2, s (median / max)',
                                              'MILP only, s (median / max)', 'Speed-up (median)', 'Programs, MILP only (median)'], rows))

# Table B3: configurations
rows = []
for ds, dn in DS:
    cf = ld(f'{ds}_configs.jsonl')
    for (m, T, dep) in sorted({(r['model'], r['n_trees'], r['depth']) for r in cf}, key=lambda t: (t[0] != 'xgb', t[1], t[2])):
        q = [r for r in cf if (r['model'], r['n_trees'], r['depth']) == (m, T, dep)]
        fin = [r['dep64_final3'] for r in q]
        ta = np.array([r['t_dep64'] for r in q])
        rows.append([dn, 'XGBoost' if m == 'xgb' else 'RF', T, dep, f"{q[0]['f1']:.3f}", p(exr(q, 'singleton_width', 'dep64_width', 'dep64_attack_width')),
                     p(np.mean([r['singleton_cert3'] for r in q])), p(np.mean([f == 'certified' for f in fin])), p(np.mean([f == 'broken' for f in fin])),
                     p(np.mean([f == 'unknown' for f in fin])), f'{np.median(ta):.3f} / {ta.max():.2f}'])
open(f'{OUT}/tB3_configs.md', 'w').write(md(['Data set', 'Detector', 'Trees', 'Depth', 'F1', 'Excess removed (%)', 'Certified, per-tree (%)',
                                             'Certified, Algorithm 2 (%)', 'Broken (%)', 'Undecided (%)', 'Algorithm 2, s (median / max)'], rows))

# Table B4: sensitivity
rows = []
for ds, dn in DS:
    se = ld(f'{ds}_sensitivity.jsonl')
    for m, mn in MD:
        q = [r for r in se if r['model'] == m]
        for g in (4, 16, 64, 128):
            row = [dn, mn, g]
            for cap in (1000, 5000, 50000, 200000):
                z = [r for r in q if r['g'] == g and r['cap'] == cap]
                row.append(f"{p(exr(z, 'singleton_width', 'width', 'attack_width'))} / {np.max([r['mem_mb'] for r in z]):.0f}")
            rows.append(row)
open(f'{OUT}/tB4_sensitivity.md', 'w').write(md(['Data set', 'Detector', 'g', 'Cap 10^3', 'Cap 5·10^3', 'Cap 5·10^4', 'Cap 2·10^5'], rows))

# Table B5: split protocols
pr = ld('cic_protocols.jsonl')
if pr:
    names = {'campaign': 'Chronological within day and label (used)', 'chrono': 'Chronological per day', 'random': 'Random'}
    rows = [[names[r['protocol']], 'XGBoost' if r['model'] == 'xgb' else 'RF', f"{r['acc']:.4f}", f"{r['f1']:.4f}", p(r['leak']),
             r['test_attack_categories'], p(r['cert3']), p(r['broken3'])] for r in pr]
    open(f'{OUT}/tB5_protocols.md', 'w').write(md(['CIC-IDS2017 split', 'Detector', 'Accuracy', 'F1', 'Test flows duplicated in training (%)',
                                                   'Attack labels in test set', 'Top-3 certified at 5% (%)', 'Top-3 broken at 5% (%)'], rows))

# Table B6: rational
rows = []
for ds, dn in DS:
    ra = ld(f'{ds}_rational.jsonl')
    for m, mn in MD:
        q = [r for r in ra if r['model'] == m]
        if not q: continue
        rows.append([dn, mn, len(q), f"{max(r['max_abs_err'] for r in q):.1e}", p(np.mean([r['sign_decisions_agree'] for r in q])),
                     f"{min(r['min_nonzero_bound'] for r in q if r['min_nonzero_bound']):.1e}"])
open(f'{OUT}/tB6_rational.md', 'w').write(md(['Data set', 'Detector', 'Alerts', 'Max. deviation float vs. rational', 'Sign decisions identical (%)',
                                              'Smallest non-zero bound'], rows))
print(sorted(os.listdir(OUT)))

# Table 12: prediction verification next to explanation decisions
rows = []
for ds, dn in DS:
    pc = ld(f'{ds}_predcert.jsonl')
    for m, mn in MD:
        for th, tn in (('box', 'Box'), ('real', 'Realisable')):
            q = [r for r in pc if r['model'] == m and r['threat'] == th]
            if not q: continue
            pr = [r for r in q if r['pred_robust']]
            b3 = np.mean([r['final_top3'] == 'broken' for r in pr]); b5 = np.mean([r['final_top5'] == 'broken' for r in pr])
            rows.append([dn, mn, tn, len(q), p(np.mean([r['status'] == 0 for r in q])), p(len(pr) / len(q)), p(b3), p(b5),
                         f"{np.median([r['t'] for r in q]):.3f} / {np.max([r['t'] for r in q]):.2f}"])
if rows:
    open(f'{OUT}/t12_predcert.md', 'w').write(md(['Data set', 'Detector', 'Threat', 'Cases', 'Solved to optimality (%)',
                                                  'Prediction certified robust (%)', 'Of these: top-3 broken (%)',
                                                  'Of these: top-5 broken (%)', 'Time, s (median / max)'], rows))
