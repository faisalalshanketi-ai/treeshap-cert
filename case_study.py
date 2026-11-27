"""Analyst-facing case study: one UNSW-NB15 alert whose top-3 explanation a realisable 2% change rewrites while
the alert stays raised, next to one whose explanation is certified.  -> results/case_study.json"""
import json
import numpy as np
from data import load, train, score
from realizable import Realisable
from treecert import Ensemble, Certificate, dependency_partition, topk_certificates

import sys
D = load('unsw', sys.argv[1] if len(sys.argv) > 1 else 'data/unsw', 0)
Xtr, ytr, Xte, feats = D['Xtr'], D['ytr'], D['Xte'], D['feats']
recs = [json.loads(l) for l in open('results/unsw_main.jsonl')]
m, trees, w, base = train('xgb', Xtr, ytr, 0)
rng = np.random.default_rng(0)                       # same draw order as run_main.py
bg = Xtr[rng.choice(len(Xtr), 32, replace=False)].astype(float)
ens = Ensemble(trees, w, base, bg, np.ones(32) / 32, len(feats))
v0 = float(score('xgb', m, bg.astype(np.float32)).mean())
scale = np.median(np.abs(Xtr), 0).astype(float); scale[scale <= 0] = 1.0
dom_lo = np.where(Xtr.min(0) >= 0, 0.0, -np.inf)
REAL = Realisable('unsw', feats, scale, dom_lo)
eps = 0.02
out = {}
cand = [r for r in recs if r['model'] == 'xgb' and r['threat'] == 'real' and r['eps'] == eps]
broken = [r for r in cand if r['final_label_top3'] == 'broken' and r['cat'] == 'Exploits']
cert = [r for r in cand if r['final_top3'] == 'certified' and r['cat'] == 'Exploits']
broken = [r for r in cand if r['final_label_top3'] == 'broken']


def top3(p):
    o = np.argsort(-np.abs(p), kind='stable')[:3]
    return [(feats[j], round(float(p[j]), 3)) for j in o]


best = None
for r in broken[:40]:
    x = Xte[r['test_idx']].astype(float); px = ens.phi(x[None])[0]; K = set(np.argsort(-np.abs(px), kind='stable')[:3])
    box = REAL.box(x, eps); Z = REAL.sampler(x, eps, box)(5000, np.random.default_rng(1))
    P = ens.phi(Z); f = v0 + P.sum(1)
    ok = [i for i in range(len(Z)) if f[i] > 0 and set(np.argsort(-np.abs(P[i]), kind='stable')[:3]) != K]
    for i in ok:
        rel = np.abs((Z[i] - x)[REAL.mutable] / np.where(np.abs(x[REAL.mutable]) > 0, np.abs(x[REAL.mutable]), np.inf)).max()
        if best is None or rel < best[0]: best = (rel, r, x, px, Z[i], P[i], f[i])
rel, r, x, px, z, pz, fz = best
out['broken'] = {'test_idx': r['test_idx'], 'category': r['cat'], 'eps': eps, 'max_relative_change': float(rel),
                 'score_before': float(v0 + px.sum()), 'score_after': float(fz),
                 'top3_before': top3(px), 'top3_after': top3(pz),
                 'changes': {feats[j]: [float(x[j]), float(z[j]), float((z[j] - x[j]) / x[j]) if x[j] else None]
                             for j in REAL.mutable if abs(z[j] - x[j]) > 1e-12}}
for r in cert:
    x = Xte[r['test_idx']].astype(float); px = ens.phi(x[None])[0]
    out['certified'] = {'test_idx': r['test_idx'], 'category': r['cat'], 'eps': eps, 'top3': top3(px),
                        'certified_up_to': max([q['eps'] for q in cand + [q for q in recs if q['model'] == 'xgb' and q['threat'] == 'real']
                                                if q['test_idx'] == r['test_idx'] and q['final_top3'] == 'certified'])}
    break
json.dump(out, open('results/case_study.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
