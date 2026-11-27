r"""Grouped certification of fixed-background interventional TreeSHAP attributions.

Core objects
------------
Tree        : axis-aligned tree stored as a list of leaves; each leaf has a value and,
              for every feature on its path, an interval (lo, hi) with a predicate
              convention ('lt': go left iff z < t;  'le': go left iff z <= t).
Ensemble    : list of trees with weights a_t; scalar output f = b + sum a_t h_t.

Interventional SHAP of one tree against one background row r (closed form):
for a leaf with path-feature set F, let Z = {j in F : z_j in I_j}, R = {j in F : r_j in I_j}.
The hybrid (z_S, r_-S) reaches the leaf iff  Z u R = F, (F\R) subset S, (F\Z) disjoint S.
With P = Z\R, N = R\Z the leaf adds to phi_i
   +v (|P|-1)! |N|! / (|P|+|N|)!   for i in P,
   -v |P|! (|N|-1)! / (|P|+|N|)!   for i in N.
This is the standard interventional TreeSHAP decomposition (Lundberg et al., 2020).
"""
from __future__ import annotations
import itertools, math, time
import numpy as np

# ---------------------------------------------------------------- tree extraction
class Tree:
    def __init__(self, leaves_val, leaves_feat, leaves_lo, leaves_hi, conv):
        # arrays padded to Fmax; feat=-1 for padding
        self.val = np.asarray(leaves_val, float)            # (L,)
        self.feat = np.asarray(leaves_feat, int)            # (L,F)
        self.lo = np.asarray(leaves_lo, float)              # (L,F)
        self.hi = np.asarray(leaves_hi, float)              # (L,F)
        self.conv = conv
        self.features = sorted(set(self.feat[self.feat >= 0].tolist()))
        self.thresholds = {}                                # feature -> sorted thresholds
        for f in self.features:
            m = self.feat == f
            ts = np.concatenate([self.lo[m], self.hi[m]])
            ts = ts[np.isfinite(ts)]
            self.thresholds[f] = np.unique(ts)
        self.vmin, self.vmax = float(self.val.min()), float(self.val.max())

    def inside(self, X):
        """X (n,d) -> bool (n,L,F): coordinate satisfies the leaf interval (padding True)."""
        f = np.where(self.feat >= 0, self.feat, 0)
        x = X[:, f]                                         # (n,L,F)
        if self.conv == 'lt':      # left iff x < t : interval [lo, hi)
            ok = (x >= self.lo) & (x < self.hi)
        else:                      # left iff x <= t : interval (lo, hi]
            ok = (x > self.lo) & (x <= self.hi)
        ok |= (self.feat < 0)
        return ok

    def predict(self, X):
        ok = self.inside(X).all(-1)                         # (n,L)
        return ok.astype(float) @ self.val


def _paths_to_tree(paths, conv):
    """paths: list of (value, {feature: [lo, hi]})"""
    F = max(1, max(len(p[1]) for p in paths))
    L = len(paths)
    val = np.zeros(L); feat = -np.ones((L, F), int)
    lo = np.full((L, F), -np.inf); hi = np.full((L, F), np.inf)
    for i, (v, iv) in enumerate(paths):
        val[i] = v
        for k, (f, (a, b)) in enumerate(sorted(iv.items())):
            feat[i, k] = f; lo[i, k] = a; hi[i, k] = b
    return Tree(val, feat, lo, hi, conv)


def trees_from_xgb(booster):
    """XGBoost: go to 'Yes' child iff x < split (no missing values assumed)."""
    df = booster.trees_to_dataframe()
    trees = []
    for tid, g in df.groupby('Tree'):
        nodes = {r.ID: r for r in g.itertuples()}
        root = f"{tid}-0"
        paths = []
        def rec(nid, iv):
            r = nodes[nid]
            if r.Feature == 'Leaf':
                paths.append((float(r.Gain), {k: list(v) for k, v in iv.items()})); return
            f = int(r.Feature[1:]) if r.Feature.startswith('f') else int(r.Feature)
            t = float(np.float32(r.Split))
            a, b = iv.get(f, (-np.inf, np.inf))
            iv2 = dict(iv); iv2[f] = (a, min(b, t)); rec(r.Yes, iv2)
            iv3 = dict(iv); iv3[f] = (max(a, t), b); rec(r.No, iv3)
        rec(root, {})
        trees.append(_paths_to_tree(paths, 'lt'))
    return trees


def trees_from_sklearn(est, cls=1):
    """sklearn tree: go left iff x <= threshold. Leaf value = class-cls probability."""
    t = est.tree_
    paths = []
    def rec(n, iv):
        if t.children_left[n] == -1:
            v = t.value[n, 0]
            paths.append((float(v[cls] / v.sum()), {k: list(x) for k, x in iv.items()})); return
        f = int(t.feature[n]); th = float(t.threshold[n])
        a, b = iv.get(f, (-np.inf, np.inf))
        iv2 = dict(iv); iv2[f] = (a, min(b, th)); rec(t.children_left[n], iv2)
        iv3 = dict(iv); iv3[f] = (max(a, th), b); rec(t.children_right[n], iv3)
    rec(0, {})
    return _paths_to_tree(paths, 'le')

# ---------------------------------------------------------------- interventional SHAP
_W = {}
def _weights(Fmax):
    if Fmax not in _W:
        wp = np.zeros((Fmax + 1, Fmax + 1)); wn = np.zeros((Fmax + 1, Fmax + 1))
        for p in range(Fmax + 1):
            for n in range(Fmax + 1):
                if p + n == 0: continue
                if p >= 1: wp[p, n] = math.factorial(p - 1) * math.factorial(n) / math.factorial(p + n)
                if n >= 1: wn[p, n] = math.factorial(p) * math.factorial(n - 1) / math.factorial(p + n)
        _W[Fmax] = (wp, wn)
    return _W[Fmax]


class TreeBG:
    """A tree with a fixed background (rows R, weights w): fast phi(Z) for many Z."""
    def __init__(self, tree, R, w):
        self.t = tree
        Rin = tree.inside(R)                                # (M,L,F)
        # rows with identical predicate patterns give identical hybrids: merge them
        flat = Rin.reshape(Rin.shape[0], -1)
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)
        ww = np.zeros(len(uniq)); np.add.at(ww, inv.ravel(), np.asarray(w, float))
        self.Rin = uniq.reshape((len(uniq),) + Rin.shape[1:])
        self.w = ww
        self.wp, self.wn = _weights(tree.feat.shape[1])

    def phi(self, Z, d, chunk=None):
        """Z (n,d) -> phi (n,d) for this tree (unweighted by a_t)."""
        out = np.zeros((Z.shape[0], d))
        t = self.t
        if chunk is None:
            chunk = max(8, int(4e6 // max(1, self.Rin.size)))
        valid = t.feat >= 0                                 # (L,F)
        key = (d,)
        if getattr(self, '_mapkey', None) != key:
            Lf = valid.size
            Mp = np.zeros((Lf, d))
            fl = t.feat.ravel()
            for r, f in enumerate(fl):
                if f >= 0: Mp[r, f] = 1.0
            self._map, self._mapkey = Mp, key
        for s in range(0, Z.shape[0], chunk):
            Zin = t.inside(Z[s:s + chunk])                  # (n,L,F)
            n = Zin.shape[0]
            Zb = Zin[:, None]                               # (n,1,L,F)
            Rb = self.Rin[None]                             # (1,M,L,F)
            reach = (Zb | Rb).all(-1)                       # (n,M,L)
            P = Zb & ~Rb & valid; N = Rb & ~Zb & valid
            p = P.sum(-1); q = N.sum(-1)                    # (n,M,L)
            cp = self.wp[p, q] * (t.val * reach) * self.w[None, :, None]
            cn = -self.wn[p, q] * (t.val * reach) * self.w[None, :, None]
            contrib = np.einsum('nmlf,nml->nlf', P, cp) + np.einsum('nmlf,nml->nlf', N, cn)
            out[s:s + n] = contrib.reshape(n, -1) @ self._map
        return out

    def _phi_slow(self, Z, d, chunk=256):
        out = np.zeros((Z.shape[0], d))
        t = self.t
        valid = t.feat >= 0
        fidx = np.where(valid, t.feat, d)
        for s in range(0, Z.shape[0], chunk):
            Zin = t.inside(Z[s:s + chunk])                  # (n,L,F)
            n = Zin.shape[0]
            Zb = Zin[:, None]                               # (n,1,L,F)
            Rb = self.Rin[None]                             # (1,M,L,F)
            reach = (Zb | Rb).all(-1)                       # (n,M,L)
            P = Zb & ~Rb & valid; N = Rb & ~Zb & valid
            p = P.sum(-1); q = N.sum(-1)                    # (n,M,L)
            cp = self.wp[p, q] * t.val * reach              # (n,M,L)
            cn = -self.wn[p, q] * t.val * reach
            contrib = P * cp[..., None] + N * cn[..., None]  # (n,M,L,F)
            contrib = np.einsum('m,nmlf->nlf', self.w, contrib)  # background average
            acc = np.zeros((n, d + 1))
            np.add.at(acc, (np.arange(n)[:, None, None], np.broadcast_to(fidx, contrib.shape)), contrib)
            out[s:s + n] = acc[:, :d]
        return out


class Ensemble:
    def __init__(self, trees, weights, base, R, w, d):
        self.trees = trees; self.a = np.asarray(weights, float); self.base = base
        self.d = d; self.tb = [TreeBG(t, R, w) for t in trees]
        self.R = R; self.w = np.asarray(w, float)

    def predict(self, X):
        return self.base + sum(a * t.predict(X) for a, t in zip(self.a, self.trees))

    def phi_trees(self, Z, idx):
        return sum(self.a[k] * self.tb[k].phi(Z, self.d) for k in idx)

    def phi(self, Z):
        return self.phi_trees(Z, range(len(self.trees)))

# ---------------------------------------------------------------- threat set and cells
class Box:
    """lo <= z <= hi coordinate-wise; immutable coordinates have lo == hi."""
    def __init__(self, x, lo, hi):
        self.x = np.asarray(x, float); self.lo = np.asarray(lo, float); self.hi = np.asarray(hi, float)

    def axis_points(self, tree_thresholds, conv):
        """For each feature with thresholds strictly splitting [lo,hi], return witnesses,
        one per truth-equivalent segment.  'lt': witnesses lo, t1..tk (t in (lo,hi]);
        'le': witnesses t1..tk, hi (t in [lo,hi))."""
        pts = {}
        for f, ts in tree_thresholds.items():
            a, b = self.lo[f], self.hi[f]
            if a == b: continue
            if conv == 'lt':
                cut = ts[(ts > a) & (ts <= b)]
                if len(cut): pts[f] = np.concatenate([[a], cut])
            else:
                cut = ts[(ts >= a) & (ts < b)]
                if len(cut): pts[f] = np.concatenate([cut, [b]])
        return pts


def group_axis_points(ens, box, idx):
    th = {}
    for k in idx:
        for f, ts in ens.trees[k].thresholds.items():
            th.setdefault(f, []).append(ts)
    th = {f: np.unique(np.concatenate(v)) for f, v in th.items()}
    return box.axis_points(th, ens.trees[idx[0]].conv)


def n_cells(pts):
    return int(np.prod([len(v) for v in pts.values()], dtype=float)) if pts else 1


def enumerate_cells(box, pts):
    feats = sorted(pts)
    if not feats:
        return box.x[None].copy()
    grids = np.meshgrid(*[pts[f] for f in feats], indexing='ij')
    Z = np.repeat(box.x[None], grids[0].size, 0)
    for f, g in zip(feats, grids):
        Z[:, f] = g.ravel()
    return Z

# ---------------------------------------------------------------- group oracle
def group_values(ens, box, idx, cap=20000):
    """Exact cell-constant attribution vectors of a tree group over the box.
    Returns array (C,d) or None if the cell count exceeds cap.
    Each tree is evaluated only on the projection of the group grid onto its own
    active features; values are then gathered onto the joint grid (same result as
    evaluating every tree at every joint cell witness)."""
    pts = group_axis_points(ens, box, idx)
    C = n_cells(pts)
    if C > cap:
        return None
    feats = sorted(pts)
    if not feats:
        return ens.phi_trees(box.x[None], idx)
    shape = [len(pts[f]) for f in feats]
    grid_idx = np.indices(shape).reshape(len(feats), -1)       # (|J|, C)
    out = np.zeros((C, ens.d))
    pos = {f: i for i, f in enumerate(feats)}
    for k in idx:
        tr = ens.trees[k]
        tp = box.axis_points(tr.thresholds, tr.conv)       # the tree's own in-box cells
        tfe = sorted(tp)
        Zt = enumerate_cells(box, tp)
        Pt = ens.a[k] * ens.tb[k].phi(Zt, ens.d)
        if not tfe:
            out += Pt[0]; continue
        cols = []
        for f in tfe:
            gw = pts[f]; tw = tp[f]
            # tree segment containing each group witness (same predicate outcomes)
            if tr.conv == 'le':
                seg = np.searchsorted(tw, gw, side='left')
            else:
                seg = np.searchsorted(tw, gw, side='right') - 1
            cols.append(seg[grid_idx[pos[f]]])
        m = np.ravel_multi_index(np.array(cols), [len(tp[f]) for f in tfe])
        out += Pt[m]
    return out


def leaf_range_bound(ens, k, d):
    """|phi_i^t| <= M_t - m_t for features used by tree t (fallback)."""
    t = ens.trees[k]; b = np.zeros(d)
    b[t.features] = abs(ens.a[k]) * (t.vmax - t.vmin)
    return b


class Certificate:
    """Holds per-group cell value arrays and answers interval / margin queries soundly."""
    def __init__(self, ens, box, partition, cap=20000):
        self.ens, self.box, self.partition = ens, box, partition
        self.vals, self.fallback = [], np.zeros(ens.d)
        self.status = 'exact-groups'
        for G in partition:
            V = group_values(ens, box, G, cap)
            if V is None:                      # split into singletons, then leaf-range
                for k in G:
                    Vk = group_values(ens, box, [k], cap)
                    if Vk is None:
                        self.fallback += leaf_range_bound(ens, k, ens.d); self.status = 'fallback'
                    else:
                        self.vals.append(Vk)
            else:
                self.vals.append(V)

    def interval(self):
        L = sum(V.min(0) for V in self.vals) - self.fallback
        U = sum(V.max(0) for V in self.vals) + self.fallback
        return L, U

    def linear_lb(self, c):
        """Sound lower bound of sum_i c_i phi_i(z) over the box."""
        return sum((V @ c).min() for V in self.vals) - np.abs(c) @ self.fallback

# ---------------------------------------------------------------- partitions
def tree_mutable_support(ens, box, k):
    pts = box.axis_points(ens.trees[k].thresholds, ens.trees[k].conv)
    return set(pts)


def dependency_partition(ens, box, max_size, cap=20000, seed=0):
    """Greedy merge of trees sharing active (in-box) split features, cost-aware."""
    T = len(ens.trees)
    # in-box witness sets per tree and feature
    gpts = []
    for k in range(T):
        p = box.axis_points(ens.trees[k].thresholds, ens.trees[k].conv)
        gpts.append({f: set(v.tolist()) for f, v in p.items()})
    groups = [[k] for k in range(T)]
    def cost(a, b):
        c = 1.0
        for f in set(a) | set(b):
            c *= len(a.get(f, set()) | b.get(f, set()))
        return c
    while True:          # rounds of greedy disjoint pair merges (matching)
        cand = []
        act = [i for i in range(len(groups)) if gpts[i]]
        for ii, i in enumerate(act):
            fi = set(gpts[i])
            for j in act[ii + 1:]:
                if len(groups[i]) + len(groups[j]) > max_size: continue
                share = len(fi & set(gpts[j]))
                if share == 0: continue
                c = cost(gpts[i], gpts[j])
                if c > cap: continue
                cand.append((share / np.log2(c + 1.0), i, j))
        if not cand:
            break
        cand.sort(key=lambda t: (-t[0], t[1], t[2]))
        used, merges = set(), []
        for _, i, j in cand:
            if i in used or j in used: continue
            used |= {i, j}; merges.append((i, j))
        newg, newp = [], []
        absorbed = {j for _, j in merges}
        partner = dict(merges)
        for i in range(len(groups)):
            if i in absorbed: continue
            g, p = list(groups[i]), {f: set(s) for f, s in gpts[i].items()}
            if i in partner:
                j = partner[i]; g += groups[j]
                for f, s in gpts[j].items():
                    p[f] = p.get(f, set()) | s
            newg.append(g); newp.append(p)
        groups, gpts = newg, newp
    return groups


def random_partition_like(part, T, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(T); out, s = [], 0
    for G in sorted(part, key=len, reverse=True):
        out.append(perm[s:s + len(G)].tolist()); s += len(G)
    return out

# ---------------------------------------------------------------- ranking certificates
def topk_certificates(cert, phi_x, k):
    """Absolute-importance top-k membership.
    interval test : alpha_i > beta_j for i in K, j not in K
    margin test   : uses certified sign s_i of i: s_i phi_i - phi_j > 0 and s_i phi_i + phi_j > 0
                    (both linear, bounded by the grouped oracle) -- falls back to interval test."""
    d = len(phi_x)
    order = np.argsort(-np.abs(phi_x), kind='stable')
    K, notK = order[:k], order[k:]
    if np.abs(phi_x[K[-1]]) == np.abs(phi_x[notK[0]]):
        return False, False                       # baseline tie: strict certificate impossible
    L, U = cert.interval()
    alpha = np.where((L <= 0) & (U >= 0), 0.0, np.minimum(np.abs(L), np.abs(U)))
    beta = np.maximum(np.abs(L), np.abs(U))
    interval_ok = alpha[K].min() > beta[notK].max()
    # margin test
    margin_ok = True
    for i in K:
        if L[i] > 0: s = 1.0
        elif U[i] < 0: s = -1.0
        else: margin_ok = False; break
        for j in notK:
            if beta[j] < alpha[i]: continue       # interval already separates
            c1 = np.zeros(d); c1[i] = s; c1[j] = -1
            c2 = np.zeros(d); c2[i] = s; c2[j] = +1
            if cert.linear_lb(c1) <= 0 or cert.linear_lb(c2) <= 0:
                margin_ok = False; break
        if not margin_ok: break
    return bool(interval_ok), bool(margin_ok or interval_ok)

# ---------------------------------------------------------------- exact evaluator on a box
class CellTable:
    """Exact attribution of the whole ensemble at any point of the box via per-tree
    cell tables: phi(z) = sum_t a_t Phi_t[cell_t(z)].  Valid for z inside the box."""
    def __init__(self, ens, box):
        self.ens, self.box, self.tabs = ens, box, []
        self.const = np.zeros(ens.d)
        self.n_tree_cells = 0
        for k, tr in enumerate(ens.trees):
            tp = box.axis_points(tr.thresholds, tr.conv)
            P = ens.a[k] * ens.tb[k].phi(enumerate_cells(box, tp), ens.d)
            if not tp:
                self.const += P[0]; continue
            fe = sorted(tp)
            self.n_tree_cells += len(P)
            self.tabs.append((k, fe, [tp[f] for f in fe], [len(tp[f]) for f in fe], P, tr.conv))

    @staticmethod
    def _seg(tw, v, conv):
        if conv == 'le':
            return np.clip(np.searchsorted(tw, v, side='left'), 0, len(tw) - 1)
        return np.clip(np.searchsorted(tw, v, side='right') - 1, 0, len(tw) - 1)

    def phi(self, Z):
        out = np.repeat(self.const[None], len(Z), 0)
        for k, fe, tws, shp, P, conv in self.tabs:
            cols = [self._seg(tw, Z[:, f], conv) for f, tw in zip(fe, tws)]
            out += P[np.ravel_multi_index(np.array(cols), shp)]
        return out


def _topk_violated(Pm, K, tol=1e-9):
    """True for rows where some feature outside K strictly exceeds some feature in K."""
    A = np.abs(Pm); mask = np.ones(A.shape[1], bool); mask[K] = False
    return A[:, K].min(1) < A[:, mask].max(1) - tol


# ---------------------------------------------------------------- attacks (inner bounds)
def attack(ens, box, targets, phi_x, ks=(3, 5), n_random=2000, n_coord=4, seed=0,
           v0=0.0, thr=None, sampler=None):
    """Threshold-aware attack on the box.
    Returns dict with attribution extremes (inner bounds), whether some feasible input breaks
    the top-k set, and whether some feasible input breaks it while keeping the alert label
    (f(z) > thr; f(z) = v0 + sum_i phi_i(z) by efficiency).
    sampler(n, rng) -> (n,d) may restrict the search to realisable inputs."""
    rng = np.random.default_rng(seed)
    ct = CellTable(ens, box)
    pts = group_axis_points(ens, box, list(range(len(ens.trees))))
    fs = sorted(pts)
    K = {k: np.argsort(-np.abs(phi_x), kind='stable')[:k] for k in ks}
    res = {'broken': {k: False for k in ks}, 'broken_label': {k: False for k in ks}}
    def record(P):
        nonlocal mn, mx
        mn = np.minimum(mn, P.min(0)); mx = np.maximum(mx, P.max(0))
        lab = (v0 + P.sum(1) > thr) if thr is not None else np.ones(len(P), bool)
        for k in ks:
            v = _topk_violated(P, K[k])
            res['broken'][k] |= bool(v.any()); res['broken_label'][k] |= bool((v & lab).any())
    mn = phi_x.copy(); mx = phi_x.copy()
    if sampler is not None:
        Z = np.vstack([box.x[None], sampler(n_random, rng)])
    elif fs:
        Z = np.repeat(box.x[None], n_random + 1, 0)
        for f in fs:
            Z[1:, f] = rng.choice(pts[f], n_random)
    else:
        Z = box.x[None]
    P = ct.phi(Z); record(P)
    if sampler is None and fs:
        for i in targets:
            for sgn in (+1, -1):
                z = Z[np.argmax(sgn * P[:, i])].copy(); best = sgn * ct.phi(z[None])[0, i]
                for _ in range(n_coord):
                    improved = False
                    for f in fs:
                        C = np.repeat(z[None], len(pts[f]), 0); C[:, f] = pts[f]
                        Pc = ct.phi(C); record(Pc); v = sgn * Pc[:, i]; a = int(np.argmax(v))
                        if v[a] > best + 1e-12:
                            best = v[a]; z = C[a]; improved = True
                    if not improved: break
    res['min'], res['max'] = mn, mx
    return res


# ---------------------------------------------------------------- exact MILP baseline
def milp_extreme(ens, box, c, sense='min', time_limit=10.0):
    """Exact optimisation of c^T phi(z) over the box as a mixed-integer linear program
    (one-hot segment variables per active feature, one-hot cell variables per tree, linked
    by equality constraints).  Solved with HiGHS via scipy.  Returns (value, dual_bound, status)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    pts = group_axis_points(ens, box, list(range(len(ens.trees))))
    feats = sorted(pts)
    const = 0.0
    xoff, nvar = {}, 0
    for f in feats:
        xoff[f] = nvar; nvar += len(pts[f])
    trees = []
    for k, tr in enumerate(ens.trees):
        tp = box.axis_points(tr.thresholds, tr.conv)
        P = ens.a[k] * ens.tb[k].phi(enumerate_cells(box, tp), ens.d) @ c
        if not tp:
            const += P[0]; continue
        fe = sorted(tp)
        trees.append((nvar, fe, [len(tp[f]) for f in fe], P, tp, tr.conv)); nvar += len(P)
    obj = np.zeros(nvar)
    for off, fe, shp, P, tp, conv in trees:
        obj[off:off + len(P)] = P
    eq = []
    rhs = []
    for f in feats:                                  # one segment per feature
        r = np.zeros(nvar); r[xoff[f]:xoff[f] + len(pts[f])] = 1; eq.append(r); rhs.append(1.0)
    for off, fe, shp, P, tp, conv in trees:
        r = np.zeros(nvar); r[off:off + len(P)] = 1; eq.append(r); rhs.append(1.0)
        idx = np.indices(shp).reshape(len(shp), -1)
        for a, f in enumerate(fe):
            seg = CellTable._seg(tp[f], pts[f], conv)        # global segment -> tree segment
            for s in range(shp[a]):
                r = np.zeros(nvar)
                r[off + np.where(idx[a] == s)[0]] = 1
                r[xoff[f] + np.where(seg == s)[0]] -= 1
                eq.append(r); rhs.append(0.0)
    Aeq = np.array(eq); b = np.array(rhs)
    sgn = 1.0 if sense == 'min' else -1.0
    res = milp(sgn * obj, integrality=np.ones(nvar), bounds=Bounds(0, 1),
               constraints=LinearConstraint(Aeq, b, b),
               options={'time_limit': time_limit, 'mip_rel_gap': 0.0, 'disp': False})
    if res.x is None:
        return None, None, res.status
    val = sgn * res.fun + const
    dual = getattr(res, 'mip_dual_bound', None)
    dual = (sgn * dual + const) if dual is not None else None
    return float(val), (float(dual) if dual is not None else None), int(res.status)


# ---------------------------------------------------------------- alternative partitions
def tree_order_partition(T, g):
    return [list(range(i, min(T, i + g))) for i in range(0, T, g)]


def feature_bucket_partition(ens, box, max_size):
    """Assign each tree to the active mutable feature with most in-box thresholds."""
    buckets = {}
    for k, tr in enumerate(ens.trees):
        p = box.axis_points(tr.thresholds, tr.conv)
        key = max(p, key=lambda f: len(p[f])) if p else -1
        buckets.setdefault(key, []).append(k)
    out = []
    for key, ks in buckets.items():
        if key == -1:
            out += [[k] for k in ks]
        else:
            out += [ks[i:i + max_size] for i in range(0, len(ks), max_size)]
    return out


def local_search_partition(ens, box, part, cap, rounds=2, seed=0, max_evals=150):
    """Improve a partition by single-tree moves that reduce the total certified width.
    A tree is only moved to a group that shares an active feature with it; at most max_evals evaluations."""
    rng = np.random.default_rng(seed)
    part = [list(G) for G in part]
    feats = [set(box.axis_points(tr.thresholds, tr.conv)) for tr in ens.trees]
    n_eval = [0]
    def width(P):
        n_eval[0] += 1
        L, U = Certificate(ens, box, P, cap).interval(); return float((U - L).sum())
    best = width(part)
    for _ in range(rounds):
        improved = False
        for gi in rng.permutation(len(part)):
            if gi >= len(part) or len(part[gi]) < 2: continue
            for k in list(part[gi]):
                for gj in range(len(part)):
                    if gj == gi or gi >= len(part): continue
                    if n_eval[0] >= max_evals: return part, best
                    if not feats[k] & set().union(*[feats[t] for t in part[gj]]): continue
                    cand = [list(G) for G in part]
                    cand[gi].remove(k); cand[gj].append(k)
                    cand = [G for G in cand if G]
                    w = width(cand)
                    if w < best - 1e-12:
                        best, part, improved = w, cand, True
                        break
                if gi >= len(part) or k not in part[gi]:
                    break
        if not improved:
            break
    return part, best


# ---------------------------------------------------------------- legacy attack (kept)
def _topk_set(P, k):
    o = np.argsort(-np.abs(P), axis=1, kind='stable')[:, :k]
    return np.sort(o, axis=1)


def attack_extremes(ens, box, feats, n_random=200, n_coord=3, seed=0, ks=(), phi_x=None):
    """Threshold-aware search for feasible inputs that maximise / minimise phi_i.
    Returns observed (min, max) over all evaluated feasible points: an INNER bound."""
    rng = np.random.default_rng(seed)
    pts = group_axis_points(ens, box, list(range(len(ens.trees))))
    fs = sorted(pts)
    if not fs:
        p = ens.phi(box.x[None])[0]
        return (p, p, {k: False for k in ks}) if ks else (p, p)
    def sample(n):
        Z = np.repeat(box.x[None], n, 0)
        for f in fs:
            Z[:, f] = rng.choice(pts[f], n)
        return Z
    Z = np.vstack([box.x[None], sample(n_random)])
    P = ens.phi(Z)
    mn, mx = P.min(0), P.max(0)
    broken = {k: False for k in ks}
    base = {k: _topk_set(phi_x[None], k)[0] for k in ks} if ks else {}
    def check(Pm):
        for k in ks:
            if not broken[k]:
                broken[k] = bool((_topk_set(Pm, k) != base[k]).any(1).any())
    # coordinate ascent from the best random point, for each target feature and direction
    for i in feats:
        for sgn in (+1, -1):
            z = Z[np.argmax(sgn * P[:, i])].copy(); best = sgn * ens.phi(z[None])[0, i]
            for _ in range(n_coord):
                improved = False
                for f in fs:
                    C = np.repeat(z[None], len(pts[f]), 0); C[:, f] = pts[f]
                    Pc = ens.phi(C); v = sgn * Pc[:, i]; a = int(np.argmax(v))
                    mn = np.minimum(mn, Pc.min(0)); mx = np.maximum(mx, Pc.max(0)); check(Pc)
                    if v[a] > best + 1e-12:
                        best = v[a]; z = C[a]; improved = True
                if not improved: break
    check(P)
    if ks:
        return mn, mx, broken
    return mn, mx


# ---------------------------------------------------------------- exact rational re-verification
def rational_tree_phi(tree, z, R, w, d):
    """Exact interventional SHAP of one tree in rational arithmetic (fractions.Fraction).
    Leaf values, thresholds, inputs and background weights are converted exactly from floats."""
    from fractions import Fraction as Fr
    out = [Fr(0)] * d
    for l in range(len(tree.val)):
        v = Fr(float(tree.val[l]))
        F = [(int(f), tree.lo[l, j], tree.hi[l, j]) for j, f in enumerate(tree.feat[l]) if f >= 0]
        def ins(val, lo, hi):
            return (val >= lo and val < hi) if tree.conv == 'lt' else (val > lo and val <= hi)
        for m in range(len(R)):
            Z = {f for f, lo, hi in F if ins(z[f], lo, hi)}
            Rr = {f for f, lo, hi in F if ins(R[m][f], lo, hi)}
            if len(Z | Rr) < len(F): continue
            P, N = Z - Rr, Rr - Z; p, q = len(P), len(N)
            if p + q == 0: continue
            wm = Fr(float(w[m]))
            for i in P: out[i] += wm * v * Fr(math.factorial(p - 1) * math.factorial(q), math.factorial(p + q))
            for i in N: out[i] -= wm * v * Fr(math.factorial(p) * math.factorial(q - 1), math.factorial(p + q))
    return out


def rational_interval(ens, box, partition, cap=2000):
    """Exact rational grouped interval for groups with at most `cap` joint cells (others: None)."""
    from fractions import Fraction as Fr
    d = ens.d; L = [Fr(0)] * d; U = [Fr(0)] * d
    for G in partition:
        pts = group_axis_points(ens, box, G)
        if n_cells(pts) > cap: return None
        Z = enumerate_cells(box, pts)
        vals = []
        for z in Z:
            acc = [Fr(0)] * d
            for k in G:
                ph = rational_tree_phi(ens.trees[k], z, ens.R, ens.w, d); a = Fr(float(ens.a[k]))
                acc = [x + a * y for x, y in zip(acc, ph)]
            vals.append(acc)
        for i in range(d):
            col = [v[i] for v in vals]; L[i] += min(col); U[i] += max(col)
    return L, U


# ---------------------------------------------------------------- exact MILP model (reusable)
class MilpModel:
    """Exact mixed-integer encoding of the attribution vector over a box.
    Variables: one-hot segment indicators per active feature and one-hot cell indicators per tree,
    linked by equalities, so every feasible 0/1 point is a threshold cell of the box.
    phi(z) = const + Y @ Phi  is linear in the cell indicators."""
    def __init__(self, ens, box):
        self.ens, self.box = ens, box
        pts = group_axis_points(ens, box, list(range(len(ens.trees))))
        self.pts = pts; self.feats = sorted(pts)
        self.xoff, nvar = {}, 0
        for f in self.feats:
            self.xoff[f] = nvar; nvar += len(pts[f])
        self.const = np.zeros(ens.d); self.trees = []
        for k, tr in enumerate(ens.trees):
            tp = box.axis_points(tr.thresholds, tr.conv)
            P = ens.a[k] * ens.tb[k].phi(enumerate_cells(box, tp), ens.d)
            if not tp:
                self.const += P[0]; continue
            fe = sorted(tp)
            self.trees.append((nvar, fe, [len(tp[f]) for f in fe], P, tp, tr.conv)); nvar += len(P)
        self.n = nvar
        self.Phi = np.zeros((nvar, ens.d))
        for off, fe, shp, P, tp, conv in self.trees:
            self.Phi[off:off + len(P)] = P
        from scipy.sparse import lil_matrix
        rows, rhs = [], []
        A = lil_matrix((len(self.feats) + sum(1 + sum(s for s in t[2]) for t in self.trees), nvar))
        r = 0
        for f in self.feats:
            A[r, self.xoff[f]:self.xoff[f] + len(pts[f])] = 1; rhs.append(1.0); r += 1
        for off, fe, shp, P, tp, conv in self.trees:
            A[r, off:off + len(P)] = 1; rhs.append(1.0); r += 1
            idx = np.indices(shp).reshape(len(shp), -1)
            for a_, f in enumerate(fe):
                seg = CellTable._seg(tp[f], pts[f], conv)
                for s in range(shp[a_]):
                    for c in np.where(idx[a_] == s)[0]: A[r, off + c] = 1
                    for g in np.where(seg == s)[0]: A[r, self.xoff[f] + g] = -1
                    rhs.append(0.0); r += 1
        self.A = A.tocsr()[:r]; self.b = np.array(rhs)

    def witness(self, xsol):
        z = self.box.x.copy()
        for f in self.feats:
            seg = xsol[self.xoff[f]:self.xoff[f] + len(self.pts[f])]
            z[f] = self.pts[f][int(np.argmax(seg))]
        return z

    def max_min(self, C, time_limit=30.0, off=None):
        """max over the box of min_r C[r] . phi(z).  Exact (mip_rel_gap = 0).
        Returns (value, upper_bound, witness z, status)."""
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import hstack, vstack, csr_matrix
        C = np.atleast_2d(C); R = len(C)
        G = self.Phi @ C.T                                   # (n, R)
        c0 = C @ self.const + (np.zeros(R) if off is None else np.asarray(off, float))
        # variables: [y (n), t]; maximise t  s.t.  t - G_r . y <= c0_r
        obj = np.zeros(self.n + 1); obj[-1] = -1.0
        Aeq = hstack([self.A, csr_matrix((self.A.shape[0], 1))])
        Ain = hstack([csr_matrix(-G.T), csr_matrix(np.ones((R, 1)))])
        cons = [LinearConstraint(Aeq, self.b, self.b), LinearConstraint(Ain, -np.inf, c0)]
        lo = np.zeros(self.n + 1); hi = np.ones(self.n + 1); lo[-1] = -1e9; hi[-1] = 1e9
        integ = np.ones(self.n + 1); integ[-1] = 0
        res = milp(obj, integrality=integ, bounds=Bounds(lo, hi), constraints=cons,
                   options={'time_limit': time_limit, 'mip_rel_gap': 0.0, 'disp': False})
        if res.x is None:
            return None, None, None, int(res.status)
        ub = getattr(res, 'mip_dual_bound', None)
        return float(-res.fun), (float(-ub) if ub is not None else None), self.witness(res.x), int(res.status)


def exact_topk_decision(ens, box, phi_x, k, cert=None, time_limit=30.0, mm=None, label=None):
    """Complete decision of absolute top-k membership.
    Pairs already separated by the grouped certificate are skipped; every other pair (i in K,
    j outside K) is decided exactly: a violation exists iff max_z min(s phi_j - phi_i, s phi_j + phi_i) >= 0
    for s = +1 or -1.  Returns ('certified' | 'broken' | 'unknown', witness or None, n_milps)."""
    d = len(phi_x); order = np.argsort(-np.abs(phi_x), kind='stable'); K, notK = order[:k], order[k:]
    if abs(phi_x[K[-1]]) == abs(phi_x[notK[0]]):
        return 'broken', box.x.copy(), 0
    mm = mm or MilpModel(ens, box); n = 0; unknown = False
    for i in K:
        for j in notK:
            if cert is not None:
                L, U = cert.interval()
                a_i = 0.0 if L[i] <= 0 <= U[i] else min(abs(L[i]), abs(U[i])); b_j = max(abs(L[j]), abs(U[j]))
                if a_i > b_j: continue
                s_i = 1.0 if L[i] > 0 else (-1.0 if U[i] < 0 else None)
                if s_i is not None:
                    c1 = np.zeros(d); c1[i] = s_i; c1[j] = -1; c2 = np.zeros(d); c2[i] = s_i; c2[j] = 1
                    if cert.linear_lb(c1) > 0 and cert.linear_lb(c2) > 0: continue
            for s in (1.0, -1.0):
                C = np.zeros((2, d)); C[0, j] = s; C[0, i] = -1; C[1, j] = s; C[1, i] = 1
                off = [0.0, 0.0]
                if label is not None:            # keep the alert label: v0 + sum_i phi_i(z) - thr > 0
                    v0, thr = label; C = np.vstack([C, np.ones(d)]); off.append(v0 - thr - 1e-9)
                val, ub, z, st = mm.max_min(C, time_limit, off); n += 1
                if val is not None and val >= 0:
                    return 'broken', z, n
                if st != 0 and (ub is None or ub >= 0):
                    unknown = True
    return ('unknown' if unknown else 'certified'), None, n
