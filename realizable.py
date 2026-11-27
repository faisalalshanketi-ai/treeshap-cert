"""Realisable perturbations: the attacker changes primitive traffic quantities (packets, bytes,
duration); dependent features are recomputed from them.  Each derived feature is rescaled from
the alert's own value, x_d * g(z) / g(x), so dataset-specific unit constants cancel.

realisable_box(...)  -> tight box that contains every realisable input (sound for certification)
sampler(...)         -> generator of realisable inputs (for the attack)
"""
import numpy as np

# primitive: (feature, integer?) ; derived: (feature, function of primitive dict P and fixed x)
SPECS = {
    'unsw': {
        'primitive': [('spkts', True), ('sbytes', True), ('dur', False)],
        'derived': {
            'smean': lambda P, x: P['sbytes'] / np.maximum(P['spkts'], 1),
            'sload': lambda P, x: P['sbytes'] / np.maximum(P['dur'], 1e-9),
            'rate': lambda P, x: (P['spkts'] + x['dpkts']) / np.maximum(P['dur'], 1e-9),
            'sinpkt': lambda P, x: P['dur'] / np.maximum(P['spkts'] - 1, 1),
        },
        'free': ['sjit'],          # mutable, no closed-form dependence: independent relative budget
    },
    'cic2017': {
        'primitive': [('Total Fwd Packets', True), ('Total Length of Fwd Packets', True), ('Flow Duration', False)],
        'derived': {
            'Fwd Packet Length Mean': lambda P, x: P['Total Length of Fwd Packets'] / np.maximum(P['Total Fwd Packets'], 1),
            'Avg Fwd Segment Size': lambda P, x: P['Total Length of Fwd Packets'] / np.maximum(P['Total Fwd Packets'], 1),
            'Subflow Fwd Packets': lambda P, x: P['Total Fwd Packets'],
            'Subflow Fwd Bytes': lambda P, x: P['Total Length of Fwd Packets'],
            'Flow Bytes/s': lambda P, x: (P['Total Length of Fwd Packets'] + x['Total Length of Bwd Packets']) / np.maximum(P['Flow Duration'], 1e-9),
            'Flow Packets/s': lambda P, x: (P['Total Fwd Packets'] + x['Total Backward Packets']) / np.maximum(P['Flow Duration'], 1e-9),
            'Fwd Packets/s': lambda P, x: P['Total Fwd Packets'] / np.maximum(P['Flow Duration'], 1e-9),
            'Flow IAT Mean': lambda P, x: P['Flow Duration'] / np.maximum(P['Total Fwd Packets'] + x['Total Backward Packets'] - 1, 1),
            'Fwd IAT Total': lambda P, x: P['Flow Duration'],
            'Fwd IAT Mean': lambda P, x: P['Flow Duration'] / np.maximum(P['Total Fwd Packets'] - 1, 1),
        },
        'free': ['Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Std', 'Flow IAT Std',
                 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Fwd Header Length'],
    },
}


class Realisable:
    def __init__(self, dataset, feats, scale, dom_lo):
        sp = SPECS[dataset]
        self.f = {n: i for i, n in enumerate(feats)}
        self.prim = [(n, integer) for n, integer in sp['primitive'] if n in self.f]
        self.der = {n: g for n, g in sp['derived'].items() if n in self.f}
        self.free = [n for n in sp['free'] if n in self.f]
        self.scale, self.dom_lo = scale, dom_lo
        self.mutable = [self.f[n] for n, _ in self.prim] + [self.f[n] for n in self.der] + [self.f[n] for n in self.free]

    def _prim_range(self, x, eps):
        out = {}
        for n, integer in self.prim:
            j = self.f[n]; half = eps * max(abs(x[j]), self.scale[j])
            lo, hi = max(self.dom_lo[j], x[j] - half), x[j] + half
            if integer:
                lo, hi = np.ceil(lo), np.floor(hi)
                lo, hi = min(lo, x[j]), max(hi, x[j])        # keep the alert itself feasible
            out[n] = (lo, hi)
        return out

    def _xdict(self, x):
        return {n: np.asarray(x[i]) for n, i in self.f.items()}

    def derive(self, Pd, x):
        """Derived feature values for primitive values Pd (arrays), rescaled from the alert."""
        xd = self._xdict(x); X0 = {n: np.asarray(x[self.f[n]], float) for n, _ in self.prim}
        out = {}
        for n, g in self.der.items():
            g0 = g(X0, xd)
            if not np.isfinite(g0) or abs(g0) < 1e-12:
                out[n] = None                                   # undefined at the alert: keep free
            else:
                out[n] = x[self.f[n]] * g(Pd, xd) / g0
        return out

    def box(self, x, eps, grid=9):
        """Tight sound box: primitives' ranges, derived ranges from the monotone formulas
        evaluated at all corners of the primitive box (each formula is monotone in each primitive),
        free features with the independent relative budget."""
        from treecert import Box
        lo, hi = x.copy(), x.copy()
        pr = self._prim_range(x, eps)
        for n, (a, b) in pr.items():
            lo[self.f[n]], hi[self.f[n]] = a, b
        corners = np.array(np.meshgrid(*[[a, b] for a, b in pr.values()], indexing='ij')).reshape(len(pr), -1)
        Pd = {n: corners[i] for i, n in enumerate(pr)}
        D = self.derive(Pd, x)
        for n, v in D.items():
            j = self.f[n]
            if v is None:
                half = eps * max(abs(x[j]), self.scale[j]); lo[j], hi[j] = max(self.dom_lo[j], x[j] - half), x[j] + half
            else:
                lo[j], hi[j] = min(v.min(), x[j]), max(v.max(), x[j])
        for n in self.free:
            j = self.f[n]; half = eps * max(abs(x[j]), self.scale[j])
            lo[j], hi[j] = max(self.dom_lo[j], x[j] - half), x[j] + half
        return Box(x, lo, hi)

    def sampler(self, x, eps, box):
        pr = self._prim_range(x, eps)
        def draw(n, rng):
            Z = np.repeat(x[None], n, 0)
            Pd = {}
            for (nm, integer) in self.prim:
                a, b = pr[nm]
                v = rng.integers(int(a), int(b) + 1, n).astype(float) if integer else rng.uniform(a, b, n)
                Pd[nm] = v; Z[:, self.f[nm]] = v
            for nm, v in self.derive(Pd, x).items():
                j = self.f[nm]
                Z[:, j] = v if v is not None else rng.uniform(box.lo[j], box.hi[j], n)
            for nm in self.free:
                j = self.f[nm]; Z[:, j] = rng.uniform(box.lo[j], box.hi[j], n)
            return np.clip(Z, box.lo, box.hi)
        return draw
