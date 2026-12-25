#!/usr/bin/env python3
"""Draw Figures 1-5 and Figures S1-S5 from the archived results.

Run from the repository root:
    python code/build_figures.py
    python code/build_figures.py --out-dir figures
    python code/build_figures.py --only 3 S4

Labels in the figures use the terms of the paper. The archived files keep some earlier terms in their file,
column, and key names. Those names appear below only where a file is read: in the list of sources, in POLICIES
and COLUMNS, and in the key lists that pair an archived name with its label.

Batches and estimators have separate colours: blue, orange, and green are the May, June, and April
batches in every figure, and no estimator uses them.

Sources
  Figure 1       schematic; Panel D: results/mechanism_checks/matr_event_contributions.csv (June, cycle 300)
  Figure 2A      results/mechanism_checks/matr_event_contributions.csv
  Figure 2B      results/rule_checks/single_failure_loss.csv
  Figure 3A-B    results/rule_checks/rules.csv; both biases under the beta=1 policy (40% replaced):
                 results/matr_estimators/known_probability_precise.csv
                 periodic policies: results/inspection_schedule/schedule_summary.csv
  Figure 3C      results/mechanism_checks/sim1_bias_vs_N.csv
  Figure 3D      results/mechanism_checks/matr_cell_replication.csv; one copy: known_probability_precise.csv
  Figure 4       bias: results/mechanism_checks/sim1_bias_vs_N.csv, sim1_bias_origin.csv,
                 results/simulation_supplement/sim_bias_approximation.csv;
                 diagnostics: figure_source_data/Figure_4BC.csv
  Figure 5       results/rule_checks/bias_by_horizon.csv (same draws as Tables 2, 6, and S15)
  Figures S1-S4  figure_source_data/Figure_S1.csv ... Figure_S4.csv
  Figure S5      results/candidates_20000/replicates.csv.gz
"""
from __future__ import annotations

import argparse
import functools
import math
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

WIDTH = 6.3
BASE_RC = {
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.size': 9, 'axes.titlesize': 8.5, 'axes.labelsize': 8.2, 'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2,
    'legend.fontsize': 7.2, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'axes.titlelocation': 'left', 'lines.linewidth': 1.2, 'errorbar.capsize': 2.0,
}
ZERO_LINE_KW = dict(color='0.45', linewidth=0.8, zorder=1)
SAVE_KW = dict(bbox_inches='tight', pad_inches=0.04)
BATCH = {'MATR-05-12': ('May 2017', 'C0', 'o'), 'MATR-06-30': ('June 2017', 'C1', 's'), 'MATR-04-12': ('April 2018', 'C2', '^')}
# estimators
C_NAIVE, C_KNOWN, C_IN, C_CF, C_RIDGE = '0.45', 'C3', '#7761A8', 'black', '#17A2A2'
NAIVE = dict(fmt='o', color=C_NAIVE, label='Naive Kaplan–Meier')
KNOWN = dict(fmt='D', color=C_KNOWN, label='Known weights')
# archived names of the replacement policies, by beta and inspection interval in cycles (40% replaced)
POLICIES = {(1, 1): 'per-cycle, beta=1', (1, 25): 'every 25, beta=1', (4, 1): 'per-cycle, beta=4', (4, 25): 'every 25, beta=4', (4, 50): 'every 50, beta=4'}
# archived column names and the quantities of the paper that they hold
COLUMNS = {'rule': 'policy', 'ratio': 'scaled_odds', 'loss': 'relative_downward_bias'}
BUILDERS = {}


def _title(ax, letter, text, pad=5.0, fontsize=None):
    kw = dict(loc='left', fontweight='bold', pad=pad)
    if fontsize is not None:
        kw['fontsize'] = fontsize
    ax.set_title(f'{letter}  {text}' if letter else text, **kw)


def _read(root, path):
    """Read an archived table and give its columns the names of the paper."""
    return pd.read_csv(root / path).rename(columns=COLUMNS)


def _figure(filename):
    """Register a drawing function; the wrapped function draws in the common style, saves the PDF, and returns (path, figure)."""
    def wrap(draw):
        @functools.wraps(draw)
        def run(root, out_dir):
            out = Path(out_dir) / filename
            with mpl.rc_context(BASE_RC):
                fig = draw(Path(root))
                fig.savefig(out, **SAVE_KW)
            return out, fig
        BUILDERS[filename[len('Figure_'):-len('.pdf')]] = run
        return run
    return wrap


@_figure('Figure_1.pdf')
def figure1(root):
    blue, lblue, green, lgreen = '#5B84B1', '#EAF1F7', '#4F8C67', '#EDF5F0'
    dark, red = '#2B2B2B', '#B4474E'
    fig = plt.figure(figsize=(WIDTH, 5.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.80, 1.0], left=0.05, right=0.985, bottom=0.07, top=0.96, wspace=0.16, hspace=0.36)
    t = np.linspace(0, 1, 180)
    y = 0.12 + 0.55 * t + 0.07 * np.sin(2 * np.pi * t)
    c, yc = 0.60, np.interp(0.60, t, y)
    for j, (letter, title) in enumerate([('A', 'Field data'), ('B', 'Imposed policy on complete data')]):
        ax = fig.add_subplot(gs[0, j])
        _title(ax, letter, title)
        ax.plot(t[t <= c], y[t <= c], color=blue, lw=2.2)
        ax.plot(t[t > c], y[t > c], color='#BFC5CC' if j == 0 else blue, lw=2.2, ls='--' if j == 0 else '-')
        ax.scatter([c], [yc], s=24, color=dark, zorder=5)
        ax.plot([c, c], [0, yc], color=dark, ls='--', lw=0.9)
        ax.plot([1, 1], [0, y[-1]], color=red, ls=(0, (4, 3)), lw=1.0)
        ax.text(c - 0.02, 0.03, 'replaced at $C$', ha='right', va='bottom', fontsize=7.5)
        ax.text(0.98, 0.03, 'fails at $T$\n(not observed)' if j == 0 else 'fails at $T$\n(known)', ha='right', va='bottom', color=red, fontsize=7.5)
        ax.text(0.02, 0.97, 'Observation ends at $\\min(T,C)$.\nThe true lifetime is unknown.' if j == 0 else
                '$C$ is drawn from a known policy, so the weights\nare exact and the true lifetime is known.',
                ha='left', va='top', fontsize=7.5, linespacing=1.25)
        ax.set(xlim=(0, 1.05), ylim=(0, 1.0), xticks=[], yticks=[], xlabel='Cycle')
        if j == 0:
            ax.set_ylabel('Degradation indicator')
    ax = fig.add_subplot(gs[1, :])
    _title(ax, 'C', 'Paired comparison on the same replications')
    ax.set(xlim=(-0.002, 1.002), ylim=(0, 1))
    ax.axis('off')

    def box(x, w, text, fc, ec):
        ax.add_patch(Rectangle((x, 0.52), w, 0.36, facecolor=fc, edgecolor=ec, lw=1.0))
        ax.text(x + w / 2, 0.70, text, ha='center', va='center', fontsize=7.8, linespacing=1.2)

    box(0.00, 0.15, 'Complete-data\nRMST', '#F7F7F7', '#777777')
    box(0.37, 0.18, 'IPCW-KM with\nknown weights', lgreen, green)
    box(0.80, 0.20, 'IPCW-KM with\nestimated weights', lblue, blue)
    for a, b, lab, col in ((0.155, 0.365, 'error with\nknown weights', green), (0.555, 0.795, 'error due to\nweight estimation', blue)):
        ax.add_patch(FancyArrowPatch((a, 0.70), (b, 0.70), arrowstyle='<|-|>', mutation_scale=9, color=col, lw=1.2, shrinkA=0, shrinkB=0))
        ax.text((a + b) / 2, 0.80, lab, ha='center', va='bottom', fontsize=7.5, linespacing=1.1)
    ax.text(0.26, 0.58, 'focus of this paper', ha='center', va='center', fontsize=7.5, style='italic')
    ax.text(0.5, 0.20, 'IPCW-HT uses the same known weights linearly and is unbiased (reference).\n'
            'Field data show neither error, because the complete-data value is missing.', ha='center', va='center', fontsize=7.5, linespacing=1.35)

    # Panel D: one failure with large censoring odds relative to the number at risk, with its numbers taken from the archived results
    ev = pd.read_csv(root / 'results/mechanism_checks/matr_event_contributions.csv')
    q = ev[(ev.batch == 'MATR-06-30') & (ev.failure_time == 300)].iloc[0]
    eta, k = float(q.odds_failing), int(q.risk_set)
    sub = gs[2, :].subgridspec(1, 2, width_ratios=[1, 0.92], wspace=0.42)
    ax = fig.add_subplot(sub[0, 0])
    _title(ax, 'D', 'A June 2017 cell that fails at cycle 300')
    n, cols = round(1 + eta), 12
    for i in range(n):
        seen = i == n - 1
        ax.add_patch(Rectangle((i % cols, -(i // cols)), 0.78, 0.78, facecolor=red if seen else '#D5D9DE', edgecolor='none'))
    ax.set(xlim=(0, cols + 0.1), ylim=(-6.3, 1.0), aspect='equal', anchor='W')
    ax.axis('off')
    ax.text(0, -4.55, f'The failure is observed in 1 of {n} replications.\nIn the others the cell is replaced first.', ha='left', va='top', fontsize=7.5, linespacing=1.3)
    ax = fig.add_subplot(sub[0, 1])
    need, got = (1 + eta) / k, (1 + eta) / (k + eta)
    for y, v, c in ((1, need, '#D5D9DE'), (0, got, red)):
        ax.barh(y, v, height=0.52, color=c)
        ax.text(v + 0.025, y, f'{v:.2f}', va='center', ha='left', fontsize=7.8)
    ax.axvline(1, color='0.3', lw=0.9, ls=':')
    ax.text(1.0, 1.62, 'largest possible increment', ha='center', va='bottom', fontsize=7.2, color='0.3')
    ax.set(xlim=(0, 1.55), ylim=(-0.5, 1.6), xticks=[0, 0.5, 1], xlabel='Hazard increment if failure is observed')
    ax.set_yticks([1, 0], ['needed to offset\nother replications', 'given by\nIPCW-KM'])
    ax.tick_params(axis='y', length=0)
    return fig


def reference_rows(root):
    """Naive bias and known-weight bias under the beta=1 policy over 20,000 replications (Table 2)."""
    k = pd.read_csv(root / 'results/matr_estimators/known_probability_precise.csv')
    n = _read(root, 'results/rule_checks/rules.csv').set_index(['policy', 'batch']).loc[POLICIES[1, 1]]
    k = k[k.arm == 'pl'].set_index('batch')
    return {b: dict(naive=n.naive[b], naive_mcse=n.naive_mcse[b], known=k['mean'][b], known_mcse=k.mcse[b]) for b in BATCH}


@_figure('Figure_2.pdf')
def figure2(root):
    ev = pd.read_csv(root / 'results/mechanism_checks/matr_event_contributions.csv')
    sf = _read(root, 'results/rule_checks/single_failure_loss.csv')
    ev['scaled_odds'] = ev.odds_failing / ev.risk_set
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.2), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=0.06)
    for key, (lab, col, m) in BATCH.items():
        e = ev[(ev.batch == key) & (ev.odds_failing > 0.005)]
        a.errorbar(e.scaled_odds, e.rmst_contribution_pct, yerr=2 * e.contribution_mcse, fmt=m, color=col, markersize=4.4, lw=0.9, label=lab)
        for policy, fc in ((POLICIES[4, 25], 'white'), (POLICIES[1, 1], col)):
            f = sf[(sf.policy == policy) & (sf.batch == key) & (sf.scaled_odds > 0.006) & (sf.scaled_odds <= 1000)]
            b.plot(f.scaled_odds, 100 * f.relative_downward_bias, m, color=col, markersize=4.4, markerfacecolor=fc, markeredgewidth=0.9, zorder=3)
    far = sf[(sf.policy == POLICIES[4, 25]) & (sf.scaled_odds > 1000)]
    assert far.relative_downward_bias.min() > 0.999
    b.annotate(f'{len(far)} more beyond $10^3$,\nall above 99.9%', (1000, 97), xytext=(900, 74), ha='right', va='center', fontsize=7.2,
               arrowprops=dict(arrowstyle='-|>', color='0.4', lw=0.7, shrinkA=0, shrinkB=1), linespacing=1.2)
    for _, q in ev.nlargest(4, 'rmst_contribution_pct').iterrows():
        low = int(q.failure_time) == 335
        a.annotate(f'cycle {int(q.failure_time)}', (q.scaled_odds, q.rmst_contribution_pct), xytext=(4, -32) if low else (-7, 0),
                   textcoords='offset points', ha='center' if low else 'right', va='center', fontsize=7.2,
                   arrowprops=dict(arrowstyle='-', color='0.4', lw=0.7, shrinkA=1, shrinkB=9) if low else None)
    a.axhline(0, **ZERO_LINE_KW)
    a.set_ylabel('Contribution to bias (% of RMST)')
    a.set_ylim(-0.03, 0.58)
    a.legend(loc='upper left', handletextpad=0.3)
    _title(a, 'A', 'Contribution of each failure time')
    g, k = np.geomspace(0.006, 1000, 400), 42
    up, lo = 100 * g / (1 + g), 100 * np.clip(1 - k / (1 + g * k), -0.06, None)
    b.fill_between(g, lo, up, color='0.9', lw=0, zorder=0)
    b.plot(g, up, color='0.2', lw=1.3, zorder=1)
    b.plot(g, 100 * g, color='0.45', lw=1.2, ls='--', zorder=1)
    b.set_ylim(-7, 105)
    b.set_ylabel('Relative downward bias (%)')
    h = [Line2D([], [], color='0.2', marker='o', ls='none', markersize=4.4, label=r'$\beta=1$, every cycle'),
         Line2D([], [], color='0.2', marker='o', ls='none', markersize=4.4, markerfacecolor='white', markeredgewidth=0.9, label=r'$\beta=4$, every 25 cycles'),
         Line2D([], [], color='0.2', lw=1.3, label='upper bound'), Rectangle((0, 0), 1, 1, color='0.9', lw=0, label='between the bounds ($k_u=42$)'),
         Line2D([], [], color='0.45', lw=1.2, ls='--', label='second order')]
    fig.legend(handles=h, loc='outside lower right', ncol=3, columnspacing=1.2, handletextpad=0.5)
    _title(b, 'B', 'Bias of each hazard increment')
    for ax in (a, b):
        ax.set_xscale('log')
        ax.set_xlabel(r'Censoring odds / number at risk, $\omega_u=\eta/k_u$')
        ax.axvline(0.1, color='0.75', lw=0.8, ls=':', zorder=0)
    a.set_xlim(0.006, 4)
    a.set_xticks([0.01, 0.1, 1], ['0.01', '0.1', '1'])
    b.set_xlim(0.006, 1000)
    b.set_xticks([0.01, 0.1, 1, 10, 100, 1000], ['0.01', '0.1', '1', '10', '100', '1000'])
    return fig


@_figure('Figure_3.pdf')
def figure3(root):
    q = _read(root, 'results/rule_checks/rules.csv').set_index(['policy', 'batch'])
    ref = reference_rows(root)
    sc = pd.read_csv(root / 'results/mechanism_checks/sim1_bias_vs_N.csv')
    rp = pd.read_csv(root / 'results/mechanism_checks/matr_cell_replication.csv')

    def row(policy, b):
        return ref[b] if policy in (POLICIES[1, 1], POLICIES[1, 1] + ', 40%') else q.loc[(policy, b)].to_dict()

    fig = plt.figure(figsize=(WIDTH, 7.0), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.07)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.15])
    pct = [10, 20, 30, 40, 50, 60]
    # periodic policies: mean and range over all possible first inspections
    sch = pd.read_csv(root / 'results/inspection_schedule/schedule_summary.csv').set_index(['beta', 'interval', 'batch'])
    periodic = {name: key for key, name in POLICIES.items() if key[1] > 1}
    for r, (letter, title, names, xs, xl) in enumerate((
            ('A', r'Inspection interval and $\beta$ (40% replaced)', list(POLICIES.values()), range(5), [str(interval) for _, interval in POLICIES]),
            ('B', r'Proportion replaced ($\beta=1$, inspection at every cycle)', [f'{POLICIES[1, 1]}, {t}%' for t in pct], pct, [str(t) for t in pct]))):
        sub = gs[r].subgridspec(1, 3, wspace=0.03)
        first = None
        for j, (b, (lab, _c, _m)) in enumerate(BATCH.items()):
            ax = fig.add_subplot(sub[0, j], sharey=first)
            first = first or ax
            v = pd.DataFrame([row(n, b) for n in names])
            for i, n in enumerate(names):
                if n in periodic:
                    q1 = sch.loc[(*periodic[n], b)]
                    v.loc[i, ['naive', 'naive_mcse', 'known', 'known_mcse']] = q1.naive, 0.0, q1.known, 0.0
                    ax.vlines(i, q1.known_min, q1.known_max, color=C_KNOWN, lw=3.2, alpha=0.30, zorder=1)
            for st, kw in (('naive', NAIVE), ('known', KNOWN)):
                ax.errorbar(list(xs), v[st], yerr=2 * v[st + '_mcse'], markersize=4.4, ls='none' if r == 0 else '-', lw=1.1, **kw)
            ax.axhline(0, **ZERO_LINE_KW)
            ax.set_xticks(list(xs), xl)
            ax.set_ylim(-0.3, 5.5)
            ax.set_yticks(range(6))
            if r == 0:
                ax.set_xlim(-0.5, 4.5)
                ax.axvline(1.5, ymax=0.62 if j == 1 else 1.0, color='0.8', lw=0.8, zorder=0)
                for x0, x1, name in ((-0.3, 1.3, r'$\beta=1$'), (1.7, 4.3, r'$\beta=4$')):
                    ax.plot([x0, x1], [-0.155] * 2, transform=ax.get_xaxis_transform(), color='0.35', lw=0.8, clip_on=False)
                    ax.annotate(name, ((x0 + x1) / 2, -0.155), xycoords=ax.get_xaxis_transform(), xytext=(0, -2.5),
                                textcoords='offset points', ha='center', va='top', fontsize=7.2)
            ax.text(0.03, 0.97, lab, transform=ax.transAxes, ha='left', va='top', fontsize=8.2)
            if j == 0:
                ax.set_ylabel('Relative bias (%)')
                _title(ax, letter, title)
            else:
                ax.tick_params(labelleft=False)
            if j == 1:
                ax.set_xlabel(r'Inspection interval (cycles), by $\beta$' if r == 0 else 'Proportion replaced (%)', labelpad=17 if r == 0 else None)
                if r == 0:
                    h, l = ax.get_legend_handles_labels()
            if r == 0 and j == 1:
                ax.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 0.89), handletextpad=0.4, labelspacing=0.3)
    sub = gs[2].subgridspec(1, 2, wspace=0.08)
    c, d = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
    for beta, target, lab, col, m, at, ha in ((3, 0.8, r'80% replaced, $\beta=3$', '#7B2D43', 'D', (900, 27), 'right'),
                                              (1, 0.4, '40% replaced,\n$\\beta=1$', '#3B6E8F', 'o', (14, 0.014), 'left')):
        z = sc[(sc.beta == beta) & (sc.target == target)]
        lo = np.minimum(2 * z.known_mcse, z.known - 0.0081).clip(lower=0)
        c.errorbar(z.N, z.known, yerr=[lo, 2 * z.known_mcse], fmt=m + '-', color=col, markersize=4.4)
        n = np.array([z.N.iloc[0], 800])
        c.plot(n, z.known.iloc[0] * z.N.iloc[0] / n, color=col, ls=':', lw=1.0)
        c.text(*at, lab, color=col, fontsize=7.4, ha=ha, va='bottom', linespacing=1.2)
    c.set(xscale='log', yscale='log', xlim=(12, 1000), ylim=(0.008, 60), xlabel='Units $N$', ylabel='Bias, known weights (%)')
    c.text(190, 3.1, 'slope $-1$', color='#7B2D43', fontsize=7.2, ha='left', va='bottom')
    c.minorticks_off()
    c.set_xticks([15, 25, 50, 100, 200, 400, 800], ['15', '25', '50', '100', '200', '400', '800'])
    c.set_yticks([0.01, 0.1, 1, 10], ['0.01', '0.1', '1', '10'])
    _title(c, 'C', 'More units, Simulation Study 1')
    for key, (lab, col, m) in BATCH.items():
        z = rp[rp.batch == key].copy()
        z.loc[z.copies == 1, ['known', 'known_mcse']] = ref[key]['known'], ref[key]['known_mcse']
        d.errorbar(z.copies, z.known, yerr=2 * z.known_mcse, fmt=m + '-', color=col, markersize=4.4, label=lab)
        d.plot([1, 16], [z.known.iloc[0], z.known.iloc[0] / 16], color=col, ls=':', lw=1.0)
    d.set(xscale='log', yscale='log', ylim=(0.0016, 2.2), xlabel='Copies of each cell', ylabel='Bias, known weights (%)')
    d.text(16.5, 1.55, 'dotted: slope $-1$', color='0.3', fontsize=7.2, ha='right', va='center')
    d.minorticks_off()
    d.set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16'])
    d.set_yticks([0.01, 0.1, 1], ['0.01', '0.1', '1'])
    _title(d, 'D', 'More units, battery batches')
    d.legend(loc='lower left', handletextpad=0.4)
    return fig


@_figure('Figure_4.pdf')
def figure4(root):
    by_setting = ['N', 'target', 'beta']
    s = pd.read_csv(root / 'results/mechanism_checks/sim1_bias_vs_N.csv').set_index(by_setting)
    o = pd.read_csv(root / 'results/mechanism_checks/sim1_bias_origin.csv').set_index(by_setting)
    ap = pd.read_csv(root / 'results/simulation_supplement/sim_bias_approximation.csv').set_index(['N', 'target_replacement', 'beta'])
    z = pd.read_csv(root / 'figure_source_data/Figure_4BC.csv').set_index('scenario')
    # settings (N, proportion replaced, beta) from the smallest to the largest bias with known weights, and their archived names
    settings = {(100, 0.4, 1.0): 'reference_N100_40_b1', (100, 0.8, 1.0): 'N100_80_b1', (100, 0.4, 3.0): 'N100_40_b3', (50, 0.8, 3.0): 'N50_80_b3',
                (25, 0.8, 3.0): 'N25_80_b3'}
    keys = list(settings.values())
    labs = [rf'$N={n}$, {100 * t:.0f}%, $\beta={b:.0f}$' for n, t, b in settings]
    known = [s.known[k] if k in s.index else o.known[k] for k in settings]
    naive = [s.naive[k] if k in s.index else ap.naive[k] for k in settings]
    y = np.arange(5.0)
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 3.0), sharey=True, layout='constrained', width_ratios=[1.1, 1, 1])
    a, b, c = axs
    a.plot(naive, y, 'o', color=C_NAIVE, markersize=4.8, label='Naive Kaplan–Meier')
    a.plot(known, y, 'D', color=C_KNOWN, markersize=4.8, label='Known weights')
    a.axvline(0, **ZERO_LINE_KW)
    for tag, name, m, col, d in (('in0', 'In-sample', 'P', C_IN, -0.16), ('rho0', 'Cross-fitted', '^', C_CF, 0.0), ('rho16', r'Cross-fitted, $\rho=16$', 's', C_RIDGE, 0.16)):
        b.plot(z.loc[keys, f'{tag}_p10ess_med'], y + d, m, color=col, markersize=4.6, label=name)
        c.plot(z.loc[keys, f'{tag}_maxw_med'], y + d, m, color=col, markersize=4.6)
    for ax in axs:
        for i in (1, 4):
            ax.axhspan(i - 0.42, i + 0.42, color='0.93', lw=0, zorder=0)
        ax.tick_params(axis='y', length=0)
    a.set_yticks(y, labs)
    a.set_ylim(4.55, -0.55)
    a.set(xlim=(-1.5, 35), xlabel='Relative bias (%)')
    b.set(xlim=(1.03, 0.45), xlabel='10th-percentile relative ESS\n'+r'(worse $\rightarrow$)')
    c.set(xlim=(0, 23), xlabel='Median largest weight\n'+r'(worse $\rightarrow$)')
    _title(a, 'A', 'Bias')
    _title(b, 'B', 'Relative ESS')
    _title(c, 'C', 'Largest weight')
    h = [ax.get_legend_handles_labels() for ax in (a, b)]
    fig.legend(h[0][0] + h[1][0], h[0][1] + h[1][1], loc='outside lower center', ncol=5, columnspacing=1.0, handletextpad=0.2)
    return fig


ARMS = [('naive', 'Naive Kaplan–Meier', 'o', C_NAIVE), ('known', 'Known weights', 'D', C_KNOWN), ('in0', 'In-sample', 'P', C_IN),
        ('cf0', 'Cross-fitted', '^', C_CF), ('cf0_cap10', r'Cross-fitted, weights $\leq 10$', 'X', '#8C6D31'),
        ('cf16', r'Cross-fitted, $\rho=16$', 's', C_RIDGE)]


@_figure('Figure_5.pdf')
def figure5(root):
    d = _read(root, 'results/rule_checks/bias_by_horizon.csv')
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 3.3), sharey=True, layout='constrained')
    for ax, (b, (lab, _c, _m)) in zip(axs, BATCH.items()):
        for policy, name, col, m, dash, ring in (
                (POLICIES[4, 25], r'$\beta=4$, every 25 cycles', '#7B2D43', 'D', (0, (6, 1.5, 1, 1.5)), 7.2),
                (POLICIES[1, 1], r'$\beta=1$, every cycle', '#3B6E8F', 'o', (0, (4, 2)), 8.2)):
            z = d[(d.policy == policy) & (d.batch == b)]
            ax.fill_between(z.H_over_H0, z.p2_5, z.p97_5, color=col, alpha=0.11 if m == 'D' else 0.22, lw=0)
            for edge in (z.p2_5, z.p97_5):
                ax.plot(z.H_over_H0, edge, color=col, lw=0.5, alpha=0.55, label='_nolegend_')
            ax.plot(z.H_over_H0, z.known, m, ls='-', color=col, markersize=3.6, lw=1.2, label='Known weights, ' + name)
            ax.plot(z.H_over_H0, z.naive, ls=dash, color=col, lw=1.0, label='Naive Kaplan–Meier, ' + name)
            ok = z[(z.known.abs() <= 1) & (z.p97_5 <= 1) & (z.p2_5 >= -1)]
            if len(ok):
                q = ok.loc[ok.H_over_H0.idxmax()]
                weighting_needed = q.naive > 1
                ax.plot(q.H_over_H0, q.known, m, ms=ring, mfc='none', mec='black' if weighting_needed else '0.55', mew=1.5 if weighting_needed else 1.0, zorder=5)
        ax.axhline(1, color='0.3', lw=0.9, ls=':')
        ax.axhline(0, **ZERO_LINE_KW)
        ax.set_xlim(0.48, 1.03)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_title(lab, loc='center', fontsize=8.2, pad=4)
    axs[0].set_ylabel('Relative bias (%)')
    axs[1].set_xlabel(r'Horizon $H/H_{\mathrm{ref}}$')
    axs[0].text(0.49, 1.06, r'tolerance $\varepsilon$', fontsize=7.2, va='bottom')
    h, l = axs[0].get_legend_handles_labels()
    def mark(m, col, w):
        return Line2D([], [], color=col, marker=m, ls='none', ms=7.2 if m == 'D' else 8.2, mfc='none', mew=w)
    h += [mark('o', 'black', 1.5), (mark('o', '0.55', 1.0), mark('D', '0.55', 1.0))]
    l += ['Longest horizon within tolerance, weighting needed', 'Longest horizon within tolerance, no weighting needed']
    o = [2, 3, 4, 0, 1, 5]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc='outside lower center', ncol=2, columnspacing=1.2, handletextpad=0.5,
               handlelength=2.6, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
    return fig


@_figure('Figure_S1.pdf')
def figure_s1(root):
    est = pd.read_csv(root / 'figure_source_data/Figure_S1.csv')
    src = ['reference', 'measurement_noise', 'additive_noise', 'quadratic_misspec', 'strong_selection', 'heavy_censoring', 'small_n']
    lab = ['Correctly specified', 'Multiplicative error', 'Additive error', 'Quadratic omitted', r'Stronger selection ($\beta=2$)', '60% replacement', 'Small sample ($N=15$)']
    arms = [('naive', 'Naive Kaplan–Meier', 'o', C_NAIVE), ('in_sample', 'In-sample', 'P', C_IN), ('cross_fitted', 'Cross-fitted', '^', C_CF),
            ('known_weight', 'Known weights', 'D', C_KNOWN)]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3), layout='constrained')
    x = np.arange(7.0)
    for off, (a, name, m, c) in zip(np.linspace(-0.27, 0.27, 4), arms):
        z = est[est.arm == a].set_index('scenario').loc[src]
        ax.errorbar(x + off, z.mean_bias_pct, yerr=2 * z.mcse_bias_pct, fmt=m, color=c, markersize=4.4, label=name)
    ax.axhline(0, **ZERO_LINE_KW)
    ax.set_xticks(x, lab, rotation=18, ha='right')
    ax.set_ylabel('Relative bias (%)')
    ax.set_ylim(-3.6, 12.6)
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncol=4)
    return fig


@_figure('Figure_S2.pdf')
def figure_s2(root):
    e = pd.read_csv(root / 'figure_source_data/Figure_S2.csv').set_index('batch').loc[['May', 'June', 'April']]
    series = [('rmtl1_minus_net', r'$[H_{\mathrm{ref}}-\mathrm{RMTL}_1(H_{\mathrm{ref}})]-$ marginal RMST', '#C77C2B'),
              ('oper_minus_net', r'Time to failure or replacement $-$ marginal RMST', '#B4474E'),
              ('crossfit_jeffreys_minus_naive', r'Cross-fitted, Jeffreys-prior $-$ naive', '#9AA3AD'),
              ('crossfit_rho0_minus_naive', r'Cross-fitted $-$ naive', '#2B2B2B'), ('insample_rho0_minus_naive', r'In-sample $-$ naive', C_IN)]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6), layout='constrained')
    y = np.arange(3.0)
    for j, (k, lab, c) in enumerate(series):
        ax.barh(y + (j - 2) * 0.15, e[k], height=0.135, color=c, label=lab)
    ax.axvline(0, **ZERO_LINE_KW)
    ax.set_yticks(y, ['May 2017', 'June 2017', 'April 2018'])
    ax.invert_yaxis()
    ax.set_xlabel('Difference (cycles)')
    fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center', ncol=2)
    return fig


@_figure('Figure_S3.pdf')
def figure_s3(root):
    """Ridge penalties on a log2 scale, with 0 to the left and the Jeffreys-prior penalty to the right."""
    reg = pd.read_csv(root / 'figure_source_data/Figure_S3.csv').astype({'penalty': str})
    pos = {'1': 0.0, '2': 1.0, '4': 2.0, '16': 4.0, '64': 6.0}
    x0, xj = -1.4, 7.55
    dodge = {'May': -0.22, 'June': 0.0, 'April': 0.22}
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.5), layout='constrained')
    for lab, col, m in BATCH.values():
        q = reg[reg.batch == lab.split()[0]].set_index('penalty')
        for ax, stat in zip(axs, ('bias', 'mape')):
            for fit, ls, fc in (('insample', '-', col), ('crossfit', '--', 'white')):
                kw = dict(color=col, marker=m, markersize=4.2, markerfacecolor=fc)
                y = q[f'{fit}_{stat}']
                ax.plot([x0], [y['0']], ls='none', **kw)
                ax.plot(list(pos.values()), y[list(pos)], ls=ls, **kw)
                ax.plot([xj + dodge[lab.split()[0]]], [y['Jeffreys']], ls='none', **kw)
    for ax in axs:
        ax.set_xticks([x0, *pos.values(), xj], ['0', *pos, 'Jeffreys'])
        ax.set_xlim(x0 - 0.65, xj + 0.75)
        for v in (-0.70, 6.70):
            ax.axvline(v, color='0.8', linewidth=0.8, zorder=0)
        ax.set_xlabel(r'Ridge penalty $\rho$, or Jeffreys-prior penalty')
    axs[0].axhline(0, **ZERO_LINE_KW)
    axs[0].set_ylabel('Relative bias (%)')
    axs[1].set_ylabel('MAPE (%)')
    _title(axs[0], 'A', 'Relative bias')
    _title(axs[1], 'B', 'Mean absolute percentage error')
    h = [Line2D([], [], color=c, marker=m, ls='none', markersize=4.4, label=lab) for lab, c, m in BATCH.values()]
    h += [Line2D([], [], color='0.3', marker='o', ls='-', markersize=4.2, label='In-sample'),
          Line2D([], [], color='0.3', marker='o', ls='--', markersize=4.2, markerfacecolor='white', label='Cross-fitted')]
    fig.legend(handles=h, loc='outside lower center', ncol=5, columnspacing=1.2, handletextpad=0.4)
    return fig


@_figure('Figure_S4.pdf')
def figure_s4(root):
    data = pd.read_csv(root / 'figure_source_data/Figure_S4.csv')
    batches = ['May 2017', 'June 2017', 'April 2018']
    arms = [('naive', 'Naive Kaplan–Meier', 'o', C_NAIVE), ('Tmax', 'Model with Tmax only', 'v', '#8C6D31'), ('IR', 'Model with IR', 'p', C_IN),
            ('IR_Tmax', 'Model with IR and Tmax', 'h', '#C46A9B'), ('known_weight', 'Known weights', 'D', C_KNOWN)]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.5), layout='constrained', sharey=True)
    for ax, letter, fitting, title in ((axs[0], 'A', 'in_sample', 'Covariates in the model: in-sample'),
                                     (axs[1], 'B', 'cross_fitted', 'Covariates in the model: cross-fitted')):
        sub = data[data.fitting.isin(['none', fitting])]
        for off, (k, name, m, c) in zip(np.linspace(-0.26, 0.26, len(arms)), arms):
            z = sub[sub.specification == k].set_index('batch').loc[batches]
            ax.errorbar(np.arange(3) + off, z['mean'], yerr=2 * z.mcse, fmt=m, color=c, markersize=5.0, label=name)
        ax.axhline(0, **ZERO_LINE_KW)
        ax.set_xticks(range(3), batches)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(-2.6, 3.3)
        _title(ax, letter, title)
    axs[1].tick_params(labelleft=True)
    axs[0].set_ylabel('Relative bias (%)')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, columnspacing=1.2, handletextpad=0.4)
    return fig


@_figure('Figure_S5.pdf')
def figure_s5(root):
    d = pd.read_csv(root / 'results/candidates_20000/replicates.csv.gz').query("horizon == 'H0'")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.3), layout='constrained')
    for off, (arm, lab, m, c) in zip(np.linspace(-0.33, 0.33, len(ARMS)), ARMS):
        for i, b in enumerate(BATCH):
            g = d[d.batch == b]
            for ax, v in ((axs[0], g[arm] - g.known), (axs[1], g[arm].abs())):
                if ax is axs[0] and arm in ('known', 'naive'):
                    continue
                ax.errorbar(i + off, v.mean(), yerr=2 * v.std(ddof=1) / math.sqrt(len(v)), fmt=m, color=c, markersize=4.8, label=lab if i == 0 else None)
    axs[0].axhline(0, **ZERO_LINE_KW)
    axs[0].set_ylabel('Error due to weight estimation (pp)')
    axs[1].set_ylabel('MAPE (%)')
    axs[1].set_ylim(0, 3.3)
    for ax in axs:
        ax.set_xticks(range(3), [v[0] for v in BATCH.values()])
        ax.set_xlim(-0.5, 2.5)
    _title(axs[0], 'A', 'Difference from known weights')
    _title(axs[1], 'B', 'Mean absolute percentage error')
    h = dict(zip(*axs[1].get_legend_handles_labels()[::-1]))
    first = ['Naive Kaplan–Meier', 'Known weights']
    names = first + [n for n in h if n not in first]
    fig.legend([h[n] for n in names], names, loc='outside lower center', ncol=3, columnspacing=1.2, handletextpad=0.4)
    return fig


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out-dir', type=Path, default=Path('figures'))
    ap.add_argument('--only', nargs='+', choices=list(BUILDERS), metavar='FIGURE', help='figures to draw, e.g. 3 S4 (default: all)')
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.only or BUILDERS:
        path, fig = BUILDERS[name](a.root, a.out_dir)
        plt.close(fig)
        print(path)
