"""Validation suite: python test_all.py"""
import numpy as np, xgboost as xgb, shap, itertools, math, time
from sklearn.ensemble import RandomForestClassifier
from treecert import *
from treecert import _paths_to_tree
rng = np.random.default_rng(0)
X = rng.normal(size=(800, 6)).astype(np.float32); y = ((X[:, 0] * X[:, 1] + X[:, 2] - X[:, 3] > 0)).astype(int)
R = X[:16].astype(float); w = np.ones(16) / 16
# 1. agreement with the shap library
b = xgb.XGBClassifier(n_estimators=20, max_depth=4).fit(X, y)
ens = Ensemble(trees_from_xgb(b.get_booster()), np.ones(20), 0.0, R, w, 6)
sv = shap.TreeExplainer(b, data=X[:16], feature_perturbation='interventional', model_output='raw').shap_values(X[100:120])
print('1 xgb vs shap', np.abs(ens.phi(X[100:120].astype(float)) - sv).max())
rf = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0).fit(X, y)
ens2 = Ensemble([trees_from_sklearn(e) for e in rf.estimators_], np.ones(10) / 10, 0.0, R, w, 6)
sv2 = shap.TreeExplainer(rf, data=X[:16], feature_perturbation='interventional').shap_values(X[100:120])
sv2 = sv2[..., 1] if sv2.ndim == 3 else sv2[1]
print('1 rf vs shap', np.abs(ens2.phi(X[100:120].astype(float)) - sv2).max())
# 2. brute-force Shapley
z = X[200].astype(float); d = 6
def v(S):
    H = R.copy(); H[:, list(S)] = z[list(S)]; return (ens.trees[0].predict(H) * w).sum()
phi = np.zeros(d)
for i in range(d):
    for r in range(d):
        for S in itertools.combinations([j for j in range(d) if j != i], r):
            phi[i] += math.factorial(r) * math.factorial(d - r - 1) / math.factorial(d) * (v(S + (i,)) - v(S))
print('2 brute force', np.abs(phi - ens.tb[0].phi(z[None], d)[0]).max())
# 3. soundness, nesting, cell table, MILP exactness
bad = 0; milp_err = 0; ct_err = 0
b3 = xgb.XGBClassifier(n_estimators=12, max_depth=3).fit(X, y)
e3 = Ensemble(trees_from_xgb(b3.get_booster()), np.ones(12), 0.0, R[:8], np.ones(8) / 8, 6)
for a in range(15):
    x = X[300 + a].astype(float); box = Box(x, x - 0.4, x + 0.4)
    ex = Certificate(e3, box, [list(range(12))], 10**7); Le, Ue = ex.interval()
    sg = Certificate(e3, box, [[k] for k in range(12)]); Ls, Us = sg.interval()
    gp = Certificate(e3, box, dependency_partition(e3, box, 4)); Lg, Ug = gp.interval()
    px = e3.phi(x[None])[0]; at = attack(e3, box, range(6), px, n_random=300, seed=a)
    t = 1e-9
    ok = (Ls <= Lg + t).all() and (Lg <= Le + t).all() and (Ue <= Ug + t).all() and (Ug <= Us + t).all()
    ok &= (Le <= at['min'] + t).all() and (at['max'] <= Ue + t).all()
    Zr = x + rng.uniform(-0.4, 0.4, size=(300, 6)); P = e3.phi(Zr)
    ok &= (P >= Le - t).all() and (P <= Ue + t).all()
    ct_err = max(ct_err, np.abs(CellTable(e3, box).phi(Zr) - P).max())
    for i in range(2):
        c = np.zeros(6); c[i] = 1
        lo_, _, _ = milp_extreme(e3, box, c, 'min'); hi_, _, _ = milp_extreme(e3, box, c, 'max')
        milp_err = max(milp_err, abs(lo_ - Le[i]), abs(hi_ - Ue[i]))
    bad += not ok
print('3 soundness violations', bad, '| cell-table err', ct_err, '| MILP vs exact err', milp_err)
# 4. Theorem 1 reduction (MAX-CUT, depth 3)
def tree_one(y_, a_):
    return _paths_to_tree([(0.0, {y_: [-np.inf, .5]}), (0.0, {y_: [.5, np.inf], a_: [-np.inf, 2/3]}), (1.0, {y_: [.5, np.inf], a_: [2/3, np.inf]})], 'le')
def tree_two(y_, a_, b_):
    return _paths_to_tree([(0.0, {y_: [-np.inf, .5]}), (0.0, {y_: [.5, np.inf], a_: [-np.inf, 2/3]}),
                           (0.0, {y_: [.5, np.inf], a_: [2/3, np.inf], b_: [-np.inf, 2/3]}), (1.0, {y_: [.5, np.inf], a_: [2/3, np.inf], b_: [2/3, np.inf]})], 'le')
ok = T = 0; r2 = np.random.default_rng(7)
for trial in range(150):
    n = int(r2.integers(3, 8)); E = [e for e in itertools.combinations(range(n), 2) if r2.random() < 0.5]
    if not E: continue
    yy = n; trees = []; ww = []
    for a_, b_ in E:
        trees += [tree_one(yy, a_)] * 2 + [tree_one(yy, b_)] * 2 + [tree_two(yy, a_, b_)] * 6; ww += [1] * 4 + [-1] * 6
    en = Ensemble(trees, np.array(ww, float), 0.0, np.zeros((1, n + 1)), [1.0], n + 1)
    x = np.zeros(n + 1); x[yy] = 1; lo = np.zeros(n + 1); hi = np.ones(n + 1); lo[yy] = hi[yy] = 1
    bx = Box(x, lo, hi); Z = enumerate_cells(bx, group_axis_points(en, bx, list(range(len(trees)))))
    P = en.phi(Z)[:, yy]; on = Z[:, :n] > 2/3
    cut = np.array([sum(on[i, a_] != on[i, b_] for a_, b_ in E) for i in range(len(Z))])
    mc = max(sum(s[a_] != s[b_] for a_, b_ in E) for s in itertools.product([0, 1], repeat=n))
    ok += np.allclose(P, cut) and abs(P.max() - mc) < 1e-12; T += 1
print('4 MAX-CUT reduction', ok, '/', T)
# 5. stump ensembles: per-coordinate separability (Proposition 2a)
st = [_paths_to_tree([(float(r2.normal()), {j: [-np.inf, th]}), (float(r2.normal()), {j: [th, np.inf]})], 'le')
      for j, th in zip(r2.integers(0, 4, 30), r2.normal(size=30))]
es = Ensemble(st, np.ones(30), 0.0, r2.normal(size=(3, 4)), np.ones(3) / 3, 4)
Zs = r2.normal(size=(50, 4)); P = es.phi(Zs)
dep = max(np.abs(es.phi(np.c_[Zs[:, :1], r2.normal(size=(50, 3))])[:, 0] - P[:, 0]).max(), 0)
print('5 stump attribution of feature 0 independent of other coordinates:', dep < 1e-12)
# 6. Algorithm 2 / exact_topk_decision against exhaustive enumeration of all joint threshold cells
agree = 0; n6 = 0
for a in range(40):
    x = X[400 + a].astype(float)
    for hw in (0.15, 0.5):
        box = Box(x, x - hw, x + hw); px = e3.phi(x[None])[0]
        P = Certificate(e3, box, [list(range(12))], 10**7)
        Z = enumerate_cells(box, group_axis_points(e3, box, list(range(12))))
        PZ = np.abs(e3.phi(Z)); K = np.argsort(-np.abs(px), kind='stable')[:3]; m = np.ones(6, bool); m[K] = False
        truth = bool((PZ[:, K].min(1) > PZ[:, m].max(1)).all())
        dec, wz, _ = exact_topk_decision(e3, box, px, 3, None, 30.0)
        ok = (dec == 'certified') == truth
        if dec == 'broken' and wz is not None:
            pw = np.abs(e3.phi(wz[None])[0]); ok &= pw[K].min() <= pw[m].max() + 1e-12
        agree += ok; n6 += 1
print('6 complete top-3 decision agrees with enumeration:', agree, '/', n6)
# 7. realisable enclosing box (Lemma 1) contains sampled realisable flows
from realizable import Realisable
feats = ['dur', 'spkts', 'dpkts', 'sbytes', 'rate', 'sload', 'sinpkt', 'sjit', 'smean']
REAL = Realisable('unsw', feats, np.ones(9), np.zeros(9)); bad7 = 0
for a in range(50):
    x = np.abs(rng.normal(size=9)) * np.array([1, 20, 20, 2000, 50, 1e4, 0.1, 5, 100]) + np.array([0.01, 2, 2, 100, 0, 0, 0, 0, 0])
    x[1], x[2], x[3] = np.round(x[1]), np.round(x[2]), np.round(x[3])
    x[8] = x[3] / x[1]; x[5] = x[3] / x[0]; x[4] = (x[1] + x[2]) / x[0]; x[6] = x[0] / max(x[1] - 1, 1)
    for eps in (0.01, 0.2):
        box = REAL.box(x, eps); Z = REAL.sampler(x, eps, box)(2000, rng)
        # recompute derived features without clipping and test containment
        Pd = {'spkts': Z[:, 1], 'sbytes': Z[:, 3], 'dur': Z[:, 0]}; D = REAL.derive(Pd, x)
        for n, v in D.items():
            j = feats.index(n); bad7 += int(((v < box.lo[j] - 1e-9 * (1 + abs(box.lo[j]))) | (v > box.hi[j] + 1e-9 * (1 + abs(box.hi[j])))).sum())
print('7 realisable flows outside the enclosing box:', bad7)

# 8. depth-2 ensembles (Proposition 3): fixing the segments of the objective's support and maximising the other
#    features one at a time equals exhaustive enumeration of all joint cells
import itertools
def _rand_d2(d, g):
    a, b, c = g.choice(d, 3); ta, tb, tc = g.uniform(0, 1, 3); v = g.normal(size=4)
    return _paths_to_tree([(v[0], {a: [-np.inf, ta], **({b: [-np.inf, tb]} if b != a else {})}),
                           (v[1], {a: [-np.inf, ta], **({b: [tb, np.inf]} if b != a else {})}),
                           (v[2], {a: [ta, np.inf], **({c: [-np.inf, tc]} if c != a else {})}),
                           (v[3], {a: [ta, np.inf], **({c: [tc, np.inf]} if c != a else {})})], 'le')
g8 = np.random.default_rng(1); ok8 = n8 = 0
for trial in range(60):
    d8 = 6; T8 = int(g8.integers(5, 25)); M8 = int(g8.integers(1, 4))
    tr8 = [_rand_d2(d8, g8) for _ in range(T8)]; R8 = g8.uniform(0, 1, (M8, d8))
    e8 = Ensemble(tr8, g8.choice([-1, 1], T8).astype(float), 0.0, R8, np.ones(M8) / M8, d8)
    x8 = g8.uniform(.2, .8, d8); b8 = Box(x8, x8 - .3, x8 + .3)
    pts8 = group_axis_points(e8, b8, list(range(T8))); P8 = e8.phi(enumerate_cells(b8, pts8))
    for c8 in [np.eye(d8)[0], np.eye(d8)[0] - np.eye(d8)[1], -np.eye(d8)[2] + np.eye(d8)[3]]:
        truth = (P8 @ c8).max(); C8 = list(np.nonzero(c8)[0]); best = -np.inf
        for combo in itertools.product(*[pts8.get(j, [x8[j]]) for j in C8]):
            z0 = x8.copy(); z0[C8] = combo; base = e8.phi(z0[None])[0] @ c8; tot = base
            for j in [j for j in range(d8) if j not in C8]:
                cand = pts8.get(j, [x8[j]]); Zj = np.repeat(z0[None], len(cand), 0); Zj[:, j] = cand
                tot += (e8.phi(Zj) @ c8).max() - base
            best = max(best, tot)
        n8 += 1; ok8 += abs(best - truth) <= 1e-9
print('8 depth-2 separable optimum equals enumeration:', ok8, '/', n8)
