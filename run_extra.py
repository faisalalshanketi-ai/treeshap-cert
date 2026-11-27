"""Supplementary experiments.
python run_extra.py MODE --dataset unsw --path DIR --out results/unsw_MODE.jsonl
MODE: background | configs | sensitivity | partitions | rational | protocols (CIC only)
python run_extra.py scaling --out results/scaling.jsonl
"""
import argparse, json, os, time, tracemalloc
import numpy as np, pandas as pd
from data import load, train, score, MUTABLE
from treecert import (Ensemble, Box, Certificate, dependency_partition, random_partition_like,
                      tree_order_partition, feature_bucket_partition, local_search_partition, topk_certificates,
                      attack, group_axis_points, n_cells, rational_interval, milp_extreme, trees_from_xgb,
                      MilpModel, exact_topk_decision)


_CACHE = {}
def setup(a, model, n_trees=None, depth=None, bg_size=32, bg_seed=0, bg_kind='random'):
    D = a._D
    Xtr, ytr, Xte, yte, feats = D['Xtr'], D['ytr'], D['Xte'], D['yte'], D['feats']
    key = (model, n_trees, depth)
    if key not in _CACHE:
        _CACHE.clear(); _CACHE[key] = train(model, Xtr, ytr, 0, n_trees, depth)
    m, trees, w, base = _CACHE[key]
    rs = np.random.default_rng(1000 + bg_seed)
    if bg_kind == 'kmeans':
        from sklearn.cluster import KMeans
        sub = Xtr[rs.choice(len(Xtr), min(20000, len(Xtr)), replace=False)].astype(float)
        km = KMeans(bg_size, n_init=3, random_state=bg_seed).fit(sub)
        bg = km.cluster_centers_; bw = np.bincount(km.labels_, minlength=bg_size) / len(sub)
    else:
        bg = Xtr[rs.choice(len(Xtr), bg_size, replace=False)].astype(float); bw = np.ones(bg_size) / bg_size
    ens = Ensemble(trees, w, base, bg, bw, len(feats))
    s = score(model, m, Xte); thr = 0.0 if model == 'xgb' else 0.5
    v0 = float((score(model, m, bg.astype(np.float32)) * bw).sum())
    return m, ens, s, thr, v0


def alerts(a, s, thr, n, seed=7):
    D = a._D; tp = np.where((D['yte'] == 1) & (s > thr))[0]
    return np.random.default_rng(seed).choice(tp, min(n, len(tp)), replace=False)


def make_box(a, x, eps):
    feats = a._D['feats']; mut = [feats.index(c) for c in MUTABLE[a.dataset] if c in feats]
    lo, hi = x.copy(), x.copy(); half = eps * np.maximum(np.abs(x[mut]), a._scale[mut])
    lo[mut] = np.maximum(a._dom[mut], x[mut] - half); hi[mut] = x[mut] + half
    return Box(x, lo, hi)


def decide(ens, box, phi_x, part, cap, v0, thr, seed, milp=False):
    c = Certificate(ens, box, part, cap); L, U = c.interval()
    out = {'width': float((U - L).sum())}
    at = attack(ens, box, np.argsort(-np.abs(phi_x))[:10], phi_x, (3, 5), seed=seed, v0=v0, thr=thr)
    out['attack_width'] = float((at['max'] - at['min']).sum())
    for k in (3, 5):
        out[f'cert{k}'] = topk_certificates(c, phi_x, k)[1]; out[f'broken{k}'] = at['broken'][k]
    if milp:                                   # Algorithm 2: exact stage for top-3 cases left open
        t0 = time.perf_counter()
        if out['cert3']: out['final3'] = 'certified'
        elif out['broken3']: out['final3'] = 'broken'
        else: out['final3'] = exact_topk_decision(ens, box, phi_x, 3, c, 20.0)[0]
        out['t_milp_stage'] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--dataset'); ap.add_argument('--path')
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--cap', type=int, default=50000)
    a = ap.parse_args(); fh = open(a.out, 'a')
    if a.n is None:     # alerts per detector used in the article
        a.n = {'milponly': 30, 'background': 60, 'configs': 60, 'partitions': 30, 'sensitivity': 30,
               'rational': 40, 'protocols': 60, 'timing': 60}.get(a.mode, 60)
    def emit(r): fh.write(json.dumps(r) + '\n'); fh.flush()
    if a.mode not in ('scaling', 'protocols'):
        a._D = load(a.dataset, a.path, 0)
        a._scale = np.median(np.abs(a._D['Xtr']), 0).astype(float); a._scale[a._scale <= 0] = 1
        a._dom = np.where(a._D['Xtr'].min(0) >= 0, 0.0, -np.inf)
    Xte = a._D['Xte'] if a.mode not in ('scaling', 'protocols') else None

    if a.mode == 'protocols':
        from sklearn.metrics import accuracy_score, f1_score
        for proto in ('campaign', 'chrono', 'random'):
            a._D = load(a.dataset, a.path, 0, protocol=proto); _CACHE.clear()
            a._scale = np.median(np.abs(a._D['Xtr']), 0).astype(float); a._scale[a._scale <= 0] = 1
            a._dom = np.where(a._D['Xtr'].min(0) >= 0, 0.0, -np.inf); Xte = a._D['Xte']
            for model in ['xgb', 'rf']:
                m, ens, s, thr, v0 = setup(a, model); pred = (s > thr).astype(int); yte = a._D['yte']
                cats = pd.Series(a._D['cat_te'][(yte == 1)]).nunique()
                r0 = {'protocol': proto, 'model': model, 'acc': float(accuracy_score(yte, pred)), 'f1': float(f1_score(yte, pred)),
                      'leak': a._D['leak'], 'test_attack_categories': int(cats), 'n_test': int(len(yte))}
                res = []
                for ai, i in enumerate(alerts(a, s, thr, a.n)):
                    x = Xte[i].astype(float); phi_x = ens.phi(x[None])[0]; box = make_box(a, x, 0.05)
                    res.append(decide(ens, box, phi_x, dependency_partition(ens, box, 64, a.cap), a.cap, v0, thr, ai))
                r0['cert3'] = float(np.mean([q['cert3'] for q in res])); r0['broken3'] = float(np.mean([q['broken3'] for q in res]))
                r0['n_alerts'] = len(res); emit(r0); print(r0, flush=True)

    elif a.mode == 'milponly':
        # Algorithm 2 (grouped -> attack -> MILP on remaining pairs) against a MILP-only decision of every pair
        for model in ['xgb', 'rf']:
            m, ens, s, thr, v0 = setup(a, model)
            for ai, i in enumerate(alerts(a, s, thr, a.n)):
                x = Xte[i].astype(float); phi_x = ens.phi(x[None])[0]
                for eps in (0.02, 0.1):
                    box = make_box(a, x, eps); r = {'model': model, 'alert': ai, 'eps': eps}
                    t0 = time.perf_counter(); c = Certificate(ens, box, dependency_partition(ens, box, 64, a.cap), a.cap)
                    mg = topk_certificates(c, phi_x, 3)[1]
                    if mg: dec, nm = 'certified', 0
                    else:
                        at = attack(ens, box, np.argsort(-np.abs(phi_x))[:10], phi_x, (3,), seed=ai, v0=v0, thr=thr)
                        if at['broken'][3]: dec, nm = 'broken', 0
                        else: dec, _, nm = exact_topk_decision(ens, box, phi_x, 3, c, 60.0)
                    r.update(alg2=dec, alg2_milps=nm, t_alg2=time.perf_counter() - t0)
                    t0 = time.perf_counter(); mm = MilpModel(ens, box)
                    dec2, _, nm2 = exact_topk_decision(ens, box, phi_x, 3, None, 60.0, mm)
                    r.update(milponly=dec2, milponly_milps=nm2, t_milponly=time.perf_counter() - t0, milp_vars=int(mm.n))
                    # MILP-only stability verdict needs all pairs when certified: count them
                    emit(r)
            print(model, 'done', flush=True)

    elif a.mode == 'timing':
        # wall-clock cost without memory profiling: per-tree, grouped (64), attack, Algorithm 2 (top-3 and top-5)
        for model in ['xgb', 'rf']:
            m, ens, s, thr, v0 = setup(a, model); T = len(ens.trees)
            for ai, i in enumerate(alerts(a, s, thr, a.n)):
                x = Xte[i].astype(float); phi_x = ens.phi(x[None])[0]
                for eps in (0.01, 0.02, 0.05, 0.1, 0.2):
                    box = make_box(a, x, eps); r = {'model': model, 'alert': ai, 'eps': eps}
                    t0 = time.perf_counter(); Certificate(ens, box, [[k] for k in range(T)], a.cap).interval(); r['t_singleton'] = time.perf_counter() - t0
                    t0 = time.perf_counter(); c = Certificate(ens, box, dependency_partition(ens, box, 64, a.cap), a.cap); c.interval()
                    mg = {k: topk_certificates(c, phi_x, k)[1] for k in (3, 5)}; r['t_dep64'] = time.perf_counter() - t0
                    t0 = time.perf_counter(); at = attack(ens, box, np.argsort(-np.abs(phi_x))[:10], phi_x, (3, 5), seed=ai, v0=v0, thr=thr)
                    r['t_attack'] = time.perf_counter() - t0
                    t0 = time.perf_counter(); mm = None
                    for k in (3, 5):
                        if not mg[k] and not at['broken'][k]:
                            mm = mm or MilpModel(ens, box); exact_topk_decision(ens, box, phi_x, k, c, 20.0, mm)
                    r['t_milp_stage'] = time.perf_counter() - t0
                    r['t_alg2'] = r['t_dep64'] + r['t_attack'] + r['t_milp_stage']
                    emit(r)
            print(model, 'done', flush=True)

    elif a.mode == 'background':
        for model in ['xgb', 'rf']:
            m0, ens0, s0, thr, _ = setup(a, model)
            idx = alerts(a, s0, thr, a.n)
            configs = [(M, sd, 'random') for M in (16, 32, 64, 128) for sd in range(5)] + [(32, 0, 'kmeans')]
            for M, sd, kind in configs:
                _, ens, s, thr, v0 = setup(a, model, bg_size=M, bg_seed=sd, bg_kind=kind)
                for ai, i in enumerate(idx):
                    x = Xte[i].astype(float); phi_x = ens.phi(x[None])[0]; box = make_box(a, x, 0.05)
                    T = len(ens.trees); t0 = time.perf_counter()
                    r = {'model': model, 'M': M, 'seed': sd, 'kind': kind, 'alert': ai,
                         'top3': np.argsort(-np.abs(phi_x), kind='stable')[:3].tolist()}
                    sg = decide(ens, box, phi_x, [[k] for k in range(T)], a.cap, v0, thr, ai)
                    dp = decide(ens, box, phi_x, dependency_partition(ens, box, 64, a.cap), a.cap, v0, thr, ai)
                    r.update({f'singleton_{k}': v for k, v in sg.items()}); r.update({f'dep64_{k}': v for k, v in dp.items()})
                    r['t'] = time.perf_counter() - t0; emit(r)
                print(model, M, sd, kind, flush=True)

    elif a.mode == 'configs':
        grid = [('xgb', T, d) for T in (100, 300) for d in (3, 4, 6)] + [('rf', T, d) for T in (50, 100) for d in (4, 6, 8)]
        for model, Tn, dep in grid:
            m, ens, s, thr, v0 = setup(a, model, Tn, dep)
            from sklearn.metrics import f1_score
            f1 = float(f1_score(a._D['yte'], (s > thr).astype(int)))
            for ai, i in enumerate(alerts(a, s, thr, a.n)):
                x = Xte[i].astype(float); phi_x = ens.phi(x[None])[0]
                for eps in (0.02, 0.1):
                    box = make_box(a, x, eps); T = len(ens.trees)
                    t0 = time.perf_counter(); sg = decide(ens, box, phi_x, [[k] for k in range(T)], a.cap, v0, thr, ai); t1 = time.perf_counter()
                    dp = decide(ens, box, phi_x, dependency_partition(ens, box, 64, a.cap), a.cap, v0, thr, ai, milp=True); t2 = time.perf_counter()
                    r = {'model': model, 'n_trees': Tn, 'depth': dep, 'f1': f1, 'alert': ai, 'eps': eps,
                         't_singleton': t1 - t0, 't_dep64': t2 - t1}
                    r.update({f'singleton_{k}': v for k, v in sg.items()}); r.update({f'dep64_{k}': v for k, v in dp.items()})
                    emit(r)
            print(model, Tn, dep, flush=True)

    elif a.mode == 'sensitivity':
        for model in ['xgb', 'rf']:
            m, ens, s, thr, v0 = setup(a, model)
            for ai, i in enumerate(alerts(a, s, thr, a.n)):
                x = Xte[i].astype(float); box = make_box(a, x, 0.05); T = len(ens.trees)
                L0, U0 = Certificate(ens, box, [[k] for k in range(T)], a.cap).interval(); w0 = float((U0 - L0).sum())
                at = attack(ens, box, np.argsort(-np.abs(ens.phi(x[None])[0]))[:10], ens.phi(x[None])[0], (3,), seed=ai)
                wa = float((at['max'] - at['min']).sum())
                for g in (2, 4, 8, 16, 32, 64, 128):
                    for cap in (1000, 5000, 50000, 200000):
                        tracemalloc.start(); t0 = time.perf_counter()
                        part = dependency_partition(ens, box, g, cap); c = Certificate(ens, box, part, cap)
                        L, U = c.interval(); t = time.perf_counter() - t0
                        mem = tracemalloc.get_traced_memory()[1] / 2**20; tracemalloc.stop()
                        sizes = [n_cells(group_axis_points(ens, box, G)) for G in part]
                        emit({'model': model, 'alert': ai, 'g': g, 'cap': cap, 'width': float((U - L).sum()),
                              'singleton_width': w0, 'attack_width': wa, 't': t, 'mem_mb': mem,
                              'groups': len(part), 'max_cells': int(max(sizes)), 'fallback': c.status == 'fallback'})
            print(model, 'done', flush=True)

    elif a.mode == 'partitions':
        for model in ['xgb', 'rf']:
            m, ens, s, thr, v0 = setup(a, model)
            for ai, i in enumerate(alerts(a, s, thr, a.n)):
                x = Xte[i].astype(float); box = make_box(a, x, 0.05); T = len(ens.trees)
                phi_x = ens.phi(x[None])[0]
                at = attack(ens, box, np.argsort(-np.abs(phi_x))[:10], phi_x, (3,), seed=ai)
                r = {'model': model, 'alert': ai, 'attack_width': float((at['max'] - at['min']).sum())}
                for name, fn in [('singleton', lambda: [[k] for k in range(T)]),
                                 ('greedy64', lambda: dependency_partition(ens, box, 64, a.cap)),
                                 ('bucket64', lambda: feature_bucket_partition(ens, box, 64)),
                                 ('order64', lambda: tree_order_partition(T, 64)),
                                 ('random64', lambda: random_partition_like(dependency_partition(ens, box, 64, a.cap), T, ai))]:
                    t0 = time.perf_counter(); part = fn(); L, U = Certificate(ens, box, part, a.cap).interval()
                    r[f'{name}_width'] = float((U - L).sum()); r[f't_{name}'] = time.perf_counter() - t0
                    if name == 'greedy64': gpart = part
                t0 = time.perf_counter(); _, wls = local_search_partition(ens, box, gpart, a.cap, rounds=1, seed=ai)
                r['localsearch_width'] = wls; r['t_localsearch'] = time.perf_counter() - t0
                emit(r)
            print(model, 'done', flush=True)

    elif a.mode == 'rational':
        for model in ['xgb', 'rf']:
            m, ens, s, thr, v0 = setup(a, model)
            for ai, i in enumerate(alerts(a, s, thr, a.n)):
                x = Xte[i].astype(float); box = make_box(a, x, 0.02); T = len(ens.trees)
                part = [[k] for k in range(T)]
                t0 = time.perf_counter(); RL = rational_interval(ens, box, part, cap=400); tr = time.perf_counter() - t0
                if RL is None: continue
                L, U = Certificate(ens, box, part, a.cap).interval()
                eL = max(abs(float(p) - q) for p, q in zip(RL[0], L)); eU = max(abs(float(p) - q) for p, q in zip(RL[1], U))
                phi_x = ens.phi(x[None])[0]
                agree = all((float(RL[0][j]) > 0) == (L[j] > 0) and (float(RL[1][j]) < 0) == (U[j] < 0) for j in range(len(L)))
                pos = np.abs(np.concatenate([L, U])); pos = pos[pos > 0]
                emit({'model': model, 'alert': ai, 'max_abs_err': max(eL, eU), 'sign_decisions_agree': bool(agree),
                      'min_nonzero_bound': float(pos.min()) if len(pos) else None, 't_rational': tr})
            print(model, 'done', flush=True)

    elif a.mode == 'scaling':
        import xgboost as xgb
        rng = np.random.default_rng(0); d = 20
        done = set()
        if os.path.exists(a.out):
            for line in open(a.out):
                q = json.loads(line); done.add((q['T'], q['depth'], q['mutable'], q['alert']))
        X = rng.normal(size=(20000, d)).astype(np.float32)
        y = ((X[:, :8] ** 2).sum(1) + X[:, 0] * X[:, 1] * 3 + rng.normal(0, 1, 20000) > 9).astype(int)
        for T in (50, 100, 200, 400):
            for depth in (3, 4, 6, 8):
                if all((T, depth, mn, ai) in done for mn in (2, 4, 8, 16) for ai in range(5)): continue
                b = xgb.XGBClassifier(n_estimators=T, max_depth=depth, learning_rate=0.1, n_jobs=2, random_state=0).fit(X[:15000], y[:15000])
                ens = Ensemble(trees_from_xgb(b.get_booster()), np.ones(T), 0.0, X[:32].astype(float), np.ones(32) / 32, d)
                for mut_n in (2, 4, 8, 16):
                    for ai in range(5):
                        if (T, depth, mut_n, ai) in done: continue
                        x = X[15000 + ai].astype(float); lo, hi = x.copy(), x.copy()
                        lo[:mut_n] -= 0.1; hi[:mut_n] += 0.1; box = Box(x, lo, hi)
                        full = n_cells(group_axis_points(ens, box, list(range(T))))
                        r = {'T': T, 'depth': depth, 'mutable': mut_n, 'alert': ai, 'full_cells': full}
                        for name, part in [('singleton', [[k] for k in range(T)]), ('dep64', None)]:
                            t0 = time.perf_counter()                       # timed without memory profiling
                            p = part if part is not None else dependency_partition(ens, box, 64, a.cap)
                            c = Certificate(ens, box, p, a.cap); L, U = c.interval()
                            r[f't_{name}'] = time.perf_counter() - t0
                            tracemalloc.start()                            # second pass: peak memory
                            Certificate(ens, box, p, a.cap).interval()
                            r[f'mem_{name}'] = tracemalloc.get_traced_memory()[1] / 2**20; tracemalloc.stop()
                            r[f'{name}_width'] = float((U - L).sum()); r[f'{name}_fallback'] = c.status == 'fallback'
                        phi_x = ens.phi(x[None])[0]
                        t0 = time.perf_counter()
                        at = attack(ens, box, np.argsort(-np.abs(phi_x))[:5], phi_x, (3,), n_random=1000, n_coord=2, seed=ai)
                        r['t_attack'] = time.perf_counter() - t0; r['attack_width'] = float((at['max'] - at['min']).sum())
                        j = int(np.argmax(np.abs(phi_x))); c = np.zeros(d); c[j] = 1
                        t0 = time.perf_counter(); v1, dual1, st1 = milp_extreme(ens, box, c, "max", 20.0)
                        r['t_milp'] = time.perf_counter() - t0; r['milp_status'] = st1; r['milp_val'] = v1; r['milp_dual'] = dual1
                        L, U = Certificate(ens, box, dependency_partition(ens, box, 64, a.cap), a.cap).interval()
                        r['dep64_U_top'] = float(U[j]); r['attack_U_top'] = float(at['max'][j])
                        emit(r)
                print(T, depth, flush=True)


if __name__ == '__main__':
    main()
