"""Prediction certification next to explanation decisions (review: attributions vs predictions).
For every alert-budget-threat case of the main run, decide exactly whether the detector's label can flip
inside the feasible box (min_z f(z) > tau_f ?), with one MILP over the same cell encoding, and record it next
to the explanation decision of the main run.  Reproduces the main run's background and alert draws.
usage: python run_predcert.py --dataset unsw --path DATA --main results/unsw_main.jsonl --out results/unsw_predcert.jsonl"""
import argparse, json, os, time
import numpy as np, pandas as pd
from data import load, train, score, MUTABLE
from realizable import Realisable
from treecert import Ensemble, Box, MilpModel

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True); ap.add_argument('--path', required=True)
ap.add_argument('--main', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--bg', type=int, default=32); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--n_alerts', type=int, default=300)
a = ap.parse_args()
main = {}
for l in open(a.main):
    r = json.loads(l); main[(r['model'], r['alert'], r['eps'], r['threat'])] = r
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        r = json.loads(l); done.add((r['model'], r['alert'], r['eps'], r['threat']))
D = load(a.dataset, a.path, a.seed)
Xtr, ytr, Xte, yte, cat_te, feats = D['Xtr'], D['ytr'], D['Xte'], D['yte'], D['cat_te'], D['feats']
mut = [feats.index(c) for c in MUTABLE[a.dataset] if c in feats]
rng = np.random.default_rng(a.seed)
scale = np.median(np.abs(Xtr), 0).astype(float); scale[scale <= 0] = 1.0
dom_lo = np.where(Xtr.min(0) >= 0, 0.0, -np.inf)
REAL = Realisable(a.dataset, feats, scale, dom_lo)
fh = open(a.out, 'a')
for model in ('xgb', 'rf'):
    m, trees, w, base = train(model, Xtr, ytr, a.seed)
    s = score(model, m, Xte); thr = 0.0 if model == 'xgb' else 0.5
    pred = (s > thr).astype(int)
    bg = Xtr[rng.choice(len(Xtr), a.bg, replace=False)].astype(float)          # same draw order as run_main.py
    ens = Ensemble(trees, w, base, bg, np.ones(a.bg) / a.bg, len(feats))
    v0 = float(score(model, m, bg.astype(np.float32)).mean())
    tp = np.where((yte == 1) & (pred == 1))[0]
    cats = pd.Series(cat_te[tp]); per = max(1, a.n_alerts // max(1, cats.nunique())); pick = []
    for c, g in cats.groupby(cats):
        pick += rng.choice(g.index.values, min(per, len(g)), replace=False).tolist()
    rest = np.setdiff1d(np.arange(len(tp)), pick)
    if len(pick) < a.n_alerts:
        pick += rng.choice(rest, min(a.n_alerts - len(pick), len(rest)), replace=False).tolist()
    pick = tp[np.array(pick[:a.n_alerts])]
    for ai, idx in enumerate(pick):
        x = Xte[idx].astype(float)
        for (mm_, al, eps, threat), r0 in [(k, v) for k, v in main.items() if k[0] == model and k[1] == ai]:
            if (model, ai, eps, threat) in done: continue
            assert r0['test_idx'] == int(idx), 'alert draw differs from the main run'
            if threat == 'box':
                lo, hi = x.copy(), x.copy()
                half = eps * np.maximum(np.abs(x[mut]), scale[mut])
                lo[mut] = np.maximum(dom_lo[mut], x[mut] - half); hi[mut] = x[mut] + half
                box = Box(x, lo, hi)
            else:
                box = REAL.box(x, eps)
            t0 = time.perf_counter(); mm = MilpModel(ens, box)
            val, ub, wz, st = mm.max_min(-np.ones((1, len(feats))), 20.0)     # max(-sum phi) = -(min f - v0)
            fmin = v0 - val if val is not None else None
            rec = {'model': model, 'alert': ai, 'eps': eps, 'threat': threat, 'status': st,
                   'f_x': float(v0 + ens.phi(x[None])[0].sum()), 'f_min': fmin, 'thr': thr,
                   'pred_robust': (fmin is not None and st == 0 and fmin > thr), 't': time.perf_counter() - t0,
                   'final_top3': r0['final_top3'], 'final_top5': r0['final_top5'],
                   'final_label_top3': r0['final_label_top3'], 'final_label_top5': r0['final_label_top5'],
                   'singleton_top3_margin': r0['singleton_top3_margin']}
            fh.write(json.dumps(rec) + '\n'); fh.flush()
    print(model, 'done', flush=True)
