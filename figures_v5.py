"""Figures for the revised manuscript -> results/fig*.png"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'results'
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'axes.axisbelow': True})


def load(f):
    p = os.path.join(R, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


DATA = {'UNSW-NB15': load('unsw_main.jsonl'), 'CIC-IDS2017': load('cic_main.jsonl')}
GROUPS = [(dn, m, mn) for dn in DATA for m, mn in (('xgb', 'XGBoost'), ('rf', 'Random forest'))
          if any(r['model'] == m for r in DATA[dn])]

# Figure 1: excess width removed by partition
P = [('rand16', 'Random\n(16)'), ('order16', 'Tree order\n(16)'), ('order64', 'Tree order\n(64)'), ('bucket64', 'Feature\nbucket (64)'),
     ('dep4', 'Grouped\n(4)'), ('dep16', 'Grouped\n(16)'), ('dep64', 'Grouped\n(64)')]
fig, ax = plt.subplots(figsize=(6.5, 2.4))
w = 0.8 / len(GROUPS)
for gi, (dn, m, mn) in enumerate(GROUPS):
    rs = [r for r in DATA[dn] if r['model'] == m and r['threat'] == 'box']
    vals = []
    for p, _ in P:
        v = [(r['singleton_width'] - r[f'{p}_width']) / (r['singleton_width'] - r['attack_width']) for r in rs
             if r['singleton_width'] - r['attack_width'] > 1e-9 * max(1, abs(r['singleton_width']))]
        vals.append(100 * np.mean(v))
    x = np.arange(len(P)) + (gi - (len(GROUPS) - 1) / 2) * w
    ax.bar(x, vals, w * 0.92, color=C[gi], label=f'{dn}, {mn}')
ax.set_xticks(np.arange(len(P))); ax.set_xticklabels([l for _, l in P]); ax.set_ylim(0, 100)
ax.set_ylabel('Excess width removed (%)'); ax.grid(axis='x', visible=False)
ax.legend(frameon=False, ncol=4, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(os.path.join(R, 'fig1_partitions.png'), dpi=300); plt.close(fig)

# Figure 2: decisions by budget, box and realisable threats (top-3), pooled
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.3), sharey=True)
for ax, (thr, title) in zip(axs, (('box', 'Independent box'), ('real', 'Realisable flows'))):
    rs = [r for d in DATA.values() for r in d if r['threat'] == thr]
    eps = sorted({r['eps'] for r in rs}); x = np.arange(len(eps))
    cert = np.array([np.mean([r['final_top3'] == 'certified' for r in rs if r['eps'] == e]) for e in eps]) * 100
    brk = np.array([np.mean([r['final_top3'] == 'broken' for r in rs if r['eps'] == e]) for e in eps]) * 100
    lab = np.array([np.mean([r['final_label_top3'] == 'broken' for r in rs if r['eps'] == e]) for e in eps]) * 100
    rel = np.array([np.mean([r['final_top3'] in ('relaxed-broken', 'unknown') for r in rs if r['eps'] == e]) for e in eps]) * 100
    ax.bar(x - 0.2, cert, 0.38, color=C[0], label='Certified')
    ax.bar(x + 0.2, brk, 0.38, color=C[1], label='Broken')
    ax.bar(x + 0.2, rel, 0.38, bottom=brk, color='#c3c2b7', label='Broken on enclosing box only')
    ax.plot(x + 0.2, lab, 'o', ms=4, color='#0b0b0b', label='Broken, label kept')
    ax.set_xticks(x); ax.set_xticklabels([f'{int(round(100 * e))}%' for e in eps]); ax.set_title(title, fontsize=9)
    ax.set_xlabel('Budget ε'); ax.grid(axis='x', visible=False); ax.set_ylim(0, 100)
axs[0].set_ylabel('Alert-budget cases (%)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=4, fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(R, 'fig2_decisions.png'), dpi=300); plt.close(fig)

# Figure 3: controlled scaling, grouped certificate vs one exact MILP objective
sc = load('scaling.jsonl')
if sc:
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.2))
    for ax, (key, vals, xl) in zip(axs, (('depth', (3, 4, 6, 8), 'Tree depth'), ('T', (50, 100, 200, 400), 'Trees'),
                                          ('mutable', (2, 4, 8, 16), 'Mutable features'))):
        for name, k, c in (('Grouped (64), all objectives', 't_dep64', C[0]), ('MILP, one objective', 't_milp', C[1])):
            med = [np.median([r[k] for r in sc if r[key] == v]) for v in vals]
            mx = [np.percentile([r[k] for r in sc if r[key] == v], 95) for v in vals]
            ax.plot(range(len(vals)), med, '-o', color=c, lw=2, ms=4, label=name)
            ax.plot(range(len(vals)), mx, '--', color=c, lw=1)
        ax.set_yscale('log'); ax.set_xticks(range(len(vals))); ax.set_xticklabels(vals); ax.set_xlabel(xl)
    axs[0].set_ylabel('Time (s)')
    axs[0].plot([], [], '--', color='#52514e', lw=1, label='95th percentile')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(os.path.join(R, 'fig3_scaling.png'), dpi=300); plt.close(fig)
print('ok')
