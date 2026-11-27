"""Data loading, splitting protocols and detectors."""
import glob, os
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

MUTABLE = {
    'unsw': ['dur', 'spkts', 'sbytes', 'rate', 'sload', 'sinpkt', 'sjit', 'smean'],
    'cic2017': ['Flow Duration', 'Total Fwd Packets', 'Total Length of Fwd Packets', 'Fwd Packet Length Max',
                'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std', 'Flow Bytes/s',
                'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total',
                'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Fwd Packets/s', 'Subflow Fwd Packets',
                'Subflow Fwd Bytes', 'Avg Fwd Segment Size', 'Fwd Header Length'],
}
CIC_ID = ['Flow ID', 'Source IP', 'Source Port', 'Destination IP', 'Destination Port', 'Timestamp']


def _dups(Xtr, Xte):
    """Share of test rows whose full feature vector also occurs in the training set."""
    tr = pd.DataFrame(Xtr).round(6).astype(str).agg('|'.join, axis=1)
    te = pd.DataFrame(Xte).round(6).astype(str).agg('|'.join, axis=1)
    return float(te.isin(set(tr)).mean())


def load(dataset, path, seed=0, protocol=None, n_max=400000):
    rng = np.random.default_rng(seed)
    if dataset == 'unsw':
        tr = pd.read_csv(glob.glob(os.path.join(path, '*training-set*.csv'))[0])
        te = pd.read_csv(glob.glob(os.path.join(path, '*testing-set*.csv'))[0])
        for c in ['proto', 'service', 'state']:      # ordinal codes fitted on training data; immutable
            m = {v: i for i, v in enumerate(sorted(tr[c].astype(str).unique()))}
            tr[c] = tr[c].astype(str).map(m); te[c] = te[c].astype(str).map(m).fillna(-1)
        feats = [c for c in tr.columns if c not in ('id', 'attack_cat', 'label')]
        Xtr, Xte = tr[feats].astype(np.float32).values, te[feats].astype(np.float32).values
        out = dict(Xtr=Xtr, ytr=tr['label'].values, Xte=Xte, yte=te['label'].values,
                   cat_te=te['attack_cat'].astype(str).str.strip().values, feats=feats,
                   protocol='official UNSW-NB15 training/testing partition')
    elif dataset == 'cic2017':
        protocol = protocol or 'campaign'
        files = sorted(glob.glob(os.path.join(path, '*.csv')))
        total = 0; frames = []
        for f in files:
            head = [c.strip() for c in pd.read_csv(f, nrows=0, encoding='latin-1').columns]
            feats = [c for c in head if c not in CIC_ID + ['Label']]
            raw = pd.read_csv(f, encoding='latin-1', header=0, names=head, low_memory=True,
                              dtype={c: 'float64' for c in feats} | {c: str for c in CIC_ID + ['Label']},
                              na_values=['Infinity', 'inf', '-inf', 'NaN', ''])
            raw = raw.dropna(subset=['Label'])
            t = raw['Timestamp'].astype(str).str.strip().str.split(' ').str[-1].str.split(':', expand=True)
            hh = pd.to_numeric(t[0], errors='coerce').values; mm_ = pd.to_numeric(t[1], errors='coerce').values
            ss = pd.to_numeric(t[2], errors='coerce').fillna(0).values if t.shape[1] > 2 else 0
            # CIC-IDS2017 timestamps use a 12-hour clock without AM/PM (capture 08:00-17:00):
            # hours below 8 are afternoon hours.
            hh = np.where(hh < 8, hh + 12, hh)
            df = raw[feats].replace([np.inf, -np.inf], np.nan).astype(np.float32)
            df['_order'] = hh * 3600 + mm_ * 60 + ss + np.arange(len(raw)) * 1e-7
            df['_day'] = os.path.basename(f).split('-')[0]
            df['_lab'] = raw['Label'].astype(str).str.strip().str.replace('\x96', '-', regex=False).str.replace('\ufffd', '-', regex=False).values
            df = df.dropna(subset=feats).drop_duplicates(subset=feats + ['_lab'])
            total += len(df); frames.append(df); del raw
        frac = min(1.0, n_max / total)
        df = pd.concat([d.sample(frac=frac, random_state=seed) for d in frames], ignore_index=True); del frames
        df['_y'] = (df['_lab'] != 'BENIGN').astype(int)
        if protocol in ('chrono', 'campaign'):
            # chrono:   first 70% of every capture day trains, last 30% tests
            # campaign: first 70% of every (day, label) stream trains, last 30% tests, so every attack
            #           campaign and each day's benign traffic is split in time and all categories are tested
            key = ['_day'] if protocol == 'chrono' else ['_day', '_lab']
            df = df.sort_values(key + ['_order']).reset_index(drop=True)
            r = df.groupby(key).cumcount() / df.groupby(key)['_y'].transform('size')
            trm = (r < 0.7).values
        else:                                    # seeded random 70/30 split
            trm = rng.random(len(df)) < 0.7
        Xall = df[feats].values.astype(np.float32)
        out = dict(Xtr=Xall[trm], ytr=df['_y'].values[trm], Xte=Xall[~trm], yte=df['_y'].values[~trm],
                   cat_te=df['_lab'].values[~trm], feats=feats, n_clean=int(total),
                   protocol={'chrono': 'chronological per-day 70/30 split', 'campaign': 'chronological 70/30 split within every day and label stream',
                             'random': 'random 70/30 split'}[protocol])
    else:
        raise ValueError(dataset)
    out['leak'] = _dups(out['Xtr'], out['Xte'])
    return out


def train(model, Xtr, ytr, seed, n_trees=None, depth=None):
    if model == 'xgb':
        m = xgb.XGBClassifier(n_estimators=n_trees or 100, max_depth=depth or 4, learning_rate=0.1, subsample=0.8,
                              colsample_bytree=0.8, tree_method='hist', random_state=seed, n_jobs=2)
        m.fit(Xtr, ytr)
        from treecert import trees_from_xgb
        trees = trees_from_xgb(m.get_booster()); w = np.ones(len(trees))
    else:
        m = RandomForestClassifier(n_estimators=n_trees or 50, max_depth=depth or 6, random_state=seed, n_jobs=2)
        m.fit(Xtr, ytr)
        from treecert import trees_from_sklearn
        trees = [trees_from_sklearn(e) for e in m.estimators_]; w = np.ones(len(trees)) / len(trees)
    return m, trees, w, 0.0


def score(model, m, X):
    if model == 'xgb':
        return m.get_booster().predict(xgb.DMatrix(X), output_margin=True)
    return m.predict_proba(X)[:, 1]
