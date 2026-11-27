"""Main experiment (revised protocol).

python run_main.py --dataset unsw --path DATA/unsw --out results/unsw_main.jsonl
python run_main.py --dataset cic2017 --path DATA/cic_flows --out results/cic_main.jsonl

One JSON line per (model, alert, eps, threat); rerunning resumes after the last finished record.
Threat models: 'box'  - independent relative budget on every mutable feature (paper's (4))
               'real' - realisable perturbations: primitive quantities change, dependent
                        features are recomputed (realizable.py); certified over the tight box
                        that contains all realisable inputs.
"""
import argparse, json, os, time, tracemalloc, platform
import numpy as np, pandas as pd
from data import load, train, score, MUTABLE
from realizable import Realisable
from treecert import (Ensemble, Box, Certificate, dependency_partition, random_partition_like,
                      tree_order_partition, feature_bucket_partition, topk_certificates, attack,
                      group_axis_points, n_cells, milp_extreme, CellTable, MilpModel, exact_topk_decision)

KS = (3, 5)


def certify(ens, box, phi_x, cap, part_specs, seed):
    """Certificates for several partitions; returns record fragment and the dep64 certificate."""
    T = len(ens.trees); rec = {}; certs = {}
    for name, spec in part_specs:
        t0 = time.perf_counter()
        if name == 'dep64':
            tracemalloc.start()
        if spec == 'singleton':
            part = [[k] for k in range(T)]
        elif spec[0] == 'dep':
            part = dependency_partition(ens, box, spec[1], cap)
        elif spec[0] == 'rand':
            part = random_partition_like(certs['_dep16_part'], T, seed)
        elif spec[0] == 'order':
            part = tree_order_partition(T, spec[1])
        elif spec[0] == 'bucket':
            part = feature_bucket_partition(ens, box, spec[1])
        elif spec == 'exact':
            part = [list(range(T))]
        c = Certificate(ens, box, part, cap if spec != 'exact' else 10 * cap)
        rec[f't_{name}'] = time.perf_counter() - t0
        if name == 'dep64':
            rec['mem_dep64_mb'] = tracemalloc.get_traced_memory()[1] / 2**20; tracemalloc.stop()
            sizes = [n_cells(group_axis_points(ens, box, G)) for G in part]
            rec['dep64_groups'] = len(part); rec['dep64_max_cells'] = int(max(sizes)) if sizes else 0
            rec['dep64_total_cells'] = int(sum(sizes))
        if name == 'dep16':
            certs['_dep16_part'] = part
        rec[f'{name}_fallback'] = c.status == 'fallback'
        L, U = c.interval(); certs[name] = c
        rec[f'{name}_width'] = float((U - L).sum())
        rec[f'{name}_sign_rate'] = float(np.mean((L > 0) | (U < 0)))
        rec[f'{name}_maxdev'] = float(np.max(np.maximum(np.abs(U - phi_x), np.abs(phi_x - L))))
        if name in ('singleton', 'dep64', 'exact'):
            rec[f'{name}_L'] = L.tolist(); rec[f'{name}_U'] = U.tolist()
        if name in ('singleton', 'dep64', 'exact'):
            for k in KS:
                iv, mg = topk_certificates(c, phi_x, k)
                rec[f'{name}_top{k}_interval'] = iv; rec[f'{name}_top{k}_margin'] = mg
    return rec, certs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True); ap.add_argument('--path', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--models', default='xgb,rf')
    ap.add_argument('--n_alerts', type=int, default=300); ap.add_argument('--bg', type=int, default=32)
    ap.add_argument('--eps', default='0.01,0.02,0.05,0.1,0.2'); ap.add_argument('--cap', type=int, default=50000)
    ap.add_argument('--threats', default='box,real'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--milp_every', type=int, default=10, help='MILP on every n-th alert (box threat)')
    ap.add_argument('--milp_time', type=float, default=20.0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line); done.add((r['model'], r['alert'], r['eps'], r['threat']))
    D = load(a.dataset, a.path, a.seed)
    Xtr, ytr, Xte, yte, cat_te, feats = D['Xtr'], D['ytr'], D['Xte'], D['yte'], D['cat_te'], D['feats']
    mut = [feats.index(c) for c in MUTABLE[a.dataset] if c in feats]
    rng = np.random.default_rng(a.seed)
    scale = np.median(np.abs(Xtr), 0).astype(float); scale[scale <= 0] = 1.0
    dom_lo = np.where(Xtr.min(0) >= 0, 0.0, -np.inf)
    REAL = Realisable(a.dataset, feats, scale, dom_lo)
    meta = {'dataset': a.dataset, 'protocol': D['protocol'], 'n_train': int(len(Xtr)), 'n_test': int(len(Xte)),
            'leak_exact_dup_test_in_train': D.get('leak', None), 'features': feats,
            'mutable_box': [feats[j] for j in mut],
            'realisable': {'primitive': [n for n, _ in REAL.prim], 'derived': list(REAL.der), 'free': REAL.free},
            'python': platform.python_version(), 'models': {}}
    parts = [('singleton', 'singleton'), ('dep4', ('dep', 4)), ('dep16', ('dep', 16)), ('dep64', ('dep', 64)),
             ('rand16', ('rand', 16)), ('order16', ('order', 16)), ('order64', ('order', 64)),
             ('bucket64', ('bucket', 64))]
    for model in a.models.split(','):
        m, trees, w, base = train(model, Xtr, ytr, a.seed)
        s = score(model, m, Xte); thr = 0.0 if model == 'xgb' else 0.5
        pred = (s > thr).astype(int)
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        bg = Xtr[rng.choice(len(Xtr), a.bg, replace=False)].astype(float)
        ens = Ensemble(trees, w, base, bg, np.ones(a.bg) / a.bg, len(feats))
        # v0 = expected model output over the background; f(z) = v0 + sum_i phi_i(z) (efficiency)
        s_bg = score(model, m, bg.astype(np.float32)); v0 = float(s_bg.mean())
        chk = ens.phi(Xte[:300].astype(float)).sum(1) + v0 - s[:300]
        tp = np.where((yte == 1) & (pred == 1))[0]
        cats = pd.Series(cat_te[tp]); per = max(1, a.n_alerts // max(1, cats.nunique())); pick = []
        for c, g in cats.groupby(cats):
            pick += rng.choice(g.index.values, min(per, len(g)), replace=False).tolist()
        rest = np.setdiff1d(np.arange(len(tp)), pick)
        if len(pick) < a.n_alerts:
            pick += rng.choice(rest, min(a.n_alerts - len(pick), len(rest)), replace=False).tolist()
        pick = tp[np.array(pick[:a.n_alerts])]
        meta['models'][model] = {'acc': float(accuracy_score(yte, pred)), 'f1': float(f1_score(yte, pred)),
                                 'precision': float(precision_score(yte, pred)), 'recall': float(recall_score(yte, pred)),
                                 'n_trees': len(trees), 'efficiency_check_max_err': float(np.abs(chk).max()),
                                 'eligible': int(len(tp)), 'alerts': int(len(pick)),
                                 'alert_categories': pd.Series(cat_te[pick]).value_counts().to_dict(),
                                 'eligible_categories': pd.Series(cat_te[tp]).value_counts().to_dict()}
        json.dump(meta, open(a.out.replace('.jsonl', '_meta.json'), 'w'), indent=1)
        print(model, {k: v for k, v in meta['models'][model].items() if 'categ' not in k}, flush=True)
        for ai, idx in enumerate(pick):
            x = Xte[idx].astype(float); phi_x = ens.phi(x[None])[0]
            top = np.argsort(-np.abs(phi_x))[:10]
            for eps in [float(e) for e in a.eps.split(',')]:
                for threat in a.threats.split(','):
                    if (model, ai, eps, threat) in done: continue
                    rec = {'model': model, 'alert': ai, 'test_idx': int(idx), 'cat': str(cat_te[idx]),
                           'eps': eps, 'threat': threat, 'phi_x': phi_x.tolist(), 'score_x': float(s[idx])}
                    if threat == 'box':
                        lo, hi = x.copy(), x.copy()
                        half = eps * np.maximum(np.abs(x[mut]), scale[mut])
                        lo[mut] = np.maximum(dom_lo[mut], x[mut] - half); hi[mut] = x[mut] + half
                        box = Box(x, lo, hi); sampler = None; specs = parts
                    else:
                        box = REAL.box(x, eps); sampler = REAL.sampler(x, eps, box)
                        specs = [('singleton', 'singleton'), ('dep64', ('dep', 64))]
                    full = group_axis_points(ens, box, list(range(len(trees))))
                    rec['full_cells'] = n_cells(full); rec['active_features'] = len(full)
                    if threat == 'box' and rec['full_cells'] <= 10 * a.cap:
                        specs = specs + [('exact', 'exact')]
                    r2, certs = certify(ens, box, phi_x, a.cap, specs, a.seed + ai); rec.update(r2)
                    t0 = time.perf_counter()
                    at = attack(ens, box, top, phi_x, KS, n_random=2000 if sampler is None else 5000,
                                n_coord=4, seed=a.seed + ai, v0=v0, thr=thr, sampler=sampler)
                    rec['t_attack'] = time.perf_counter() - t0
                    rec['attack_L'] = at['min'].tolist(); rec['attack_U'] = at['max'].tolist()
                    rec['attack_width'] = float((at['max'] - at['min']).sum())
                    rec['attack_maxdev'] = float(np.max(np.maximum(np.abs(at['max'] - phi_x), np.abs(phi_x - at['min']))))
                    for k in KS:
                        rec[f'attack_top{k}_broken'] = at['broken'][k]
                        rec[f'attack_top{k}_broken_label'] = at['broken_label'][k]
                    for name in certs:
                        if name.startswith('_'): continue
                        L, U = certs[name].interval()
                        rec[f'{name}_contains_attack'] = bool((L <= at['min'] + 1e-9).all() and (U >= at['max'] - 1e-9).all())
                    # complete decision: grouped certificate -> attack -> exact MILP for the rest
                    # (for the realisable threat the MILP runs over the enclosing box: a certificate there is sound,
                    #  a violation found there may be unrealisable and is reported as 'relaxed-broken')
                    mm = None
                    for k in KS:
                        for lab, key in ((None, ''), ((v0, thr), '_label')):
                            t0 = time.perf_counter()
                            broken_att = at['broken_label'][k] if lab else at['broken'][k]
                            if rec[f'dep64_top{k}_margin']:
                                dec, nm = 'certified', 0
                            elif broken_att:
                                dec, nm = 'broken', 0
                            else:
                                mm = mm or MilpModel(ens, box)
                                dec, _, nm = exact_topk_decision(ens, box, phi_x, k, certs['dep64'], a.milp_time, mm, lab)
                                if threat == 'real' and dec == 'broken':
                                    dec = 'relaxed-broken'
                            rec[f'final{key}_top{k}'] = dec; rec[f'final{key}_top{k}_milps'] = nm
                            rec[f't_final{key}_top{k}'] = time.perf_counter() - t0
                    if threat == 'box':
                        ct = CellTable(ens, box); srng = np.random.default_rng(1000 + ai)
                        for n in (100, 1000):
                            Z = np.repeat(x[None], n, 0); Z[:, mut] = srng.uniform(lo[mut], hi[mut], size=(n, len(mut)))
                            P = ct.phi(Z); rec[f'samp{n}_maxdev'] = float(np.abs(P - phi_x).max())
                            for k in KS:
                                K = np.argsort(-np.abs(phi_x), kind='stable')[:k]
                                A = np.abs(P); msk = np.ones(len(phi_x), bool); msk[K] = False
                                rec[f'samp{n}_top{k}_broken'] = bool((A[:, K].min(1) < A[:, msk].max(1) - 1e-9).any())
                        if a.milp_every and ai % a.milp_every == 0:
                            t0 = time.perf_counter(); mm = mm or MilpModel(ens, box); rec['t_milp_build'] = time.perf_counter() - t0
                            rec['milp_vars'] = int(mm.n)
                            for j in top[:3]:
                                for sense in ('min', 'max'):
                                    c = np.zeros(len(feats)); c[j] = 1.0 if sense == 'max' else -1.0
                                    t0 = time.perf_counter()
                                    val, ub, _, st = mm.max_min(c[None], a.milp_time)
                                    if val is not None and sense == 'min': val, ub = -val, (-ub if ub is not None else None)
                                    rec.setdefault('milp', []).append({'feat': int(j), 'sense': sense, 'val': val, 'bound': ub,
                                                                       'status': st, 't': time.perf_counter() - t0})
                    with open(a.out, 'a') as fh:
                        fh.write(json.dumps(rec) + '\n')
            if ai % 20 == 0:
                print(model, 'alert', ai, flush=True)


if __name__ == '__main__':
    main()
