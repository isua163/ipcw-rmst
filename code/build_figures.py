#!/usr/bin/env python3
"""Draw Figures 1-6 and Figures S1-S4 from the archived results.

Run from the repository root:
    python code/build_figures.py
    python code/build_figures.py --out-dir figures
    python code/build_figures.py --only 3 S4

The files in figure_source_data/ keep the panel names under which summarize_results.py writes them;
the list below gives the figure in which each one is drawn. results/rule_checks/ is written by
run_rule_checks.py.

Sources
  Figure 1       schematic
  Figure 2A      results/mechanism_checks/matr_event_contributions.csv
  Figure 2B      results/rule_checks/single_failure_loss.csv
  Figure 3A-B    results/rule_checks/rules.csv; known weights under the reference rule (40% replaced):
                 results/matr_estimators/known_probability_precise.csv
  Figure 3C      results/mechanism_checks/sim1_bias_vs_N.csv
  Figure 3D      results/mechanism_checks/matr_cell_replication.csv; m = 1: known_probability_precise.csv
  Figure 4A      results/mechanism_checks/sim1_bias_vs_N.csv, sim1_bias_origin.csv,
                 results/simulation_supplement/sim_bias_approximation.csv
  Figure 4B      figure_source_data/Figure_4BC.csv
  Figure 5       results/mechanism_checks/matr_paired_2000_replicates.csv
  Figure 6       results/rule_checks/audit_by_rule_and_horizon.csv
  Figure S1      figure_source_data/Figure_4A.csv
  Figure S2      figure_source_data/Figure_5B.csv
  Figure S3      figure_source_data/Figure_3CD.csv
  Figure S4      figure_source_data/Figure_3AB.csv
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
NAIVE = dict(fmt='o', color='C0', label='No weights (naive)')
KNOWN = dict(fmt='D', color='C3', label='Known weights')
BUILDERS = {}


def _title(ax, letter, text, pad=5.0, fontsize=None):
    kw = dict(loc='left', fontweight='bold', pad=pad)
    if fontsize is not None:
        kw['fontsize'] = fontsize
    ax.set_title(f'{letter}  {text}' if letter else text, **kw)


def _read_source_csv(root, name):
    return pd.read_csv(Path(root) / 'figure_source_data' / name)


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
    fig = plt.figure(figsize=(WIDTH, 4.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], left=0.05, right=0.985, bottom=0.03, top=0.94, wspace=0.16, hspace=0.42)
    t = np.linspace(0, 1, 180)
    y = 0.12 + 0.55 * t + 0.07 * np.sin(2 * np.pi * t)
    c, yc = 0.60, np.interp(0.60, t, y)
    for j, (letter, title) in enumerate([('A', 'Field record'), ('B', 'Imposed rule on a complete record')]):
        ax = fig.add_subplot(gs[0, j])
        _title(ax, letter, title)
        ax.plot(t[t <= c], y[t <= c], color=blue, lw=2.2)
        ax.plot(t[t > c], y[t > c], color='#BFC5CC' if j == 0 else blue, lw=2.2, ls='--' if j == 0 else '-')
        ax.scatter([c], [yc], s=24, color=dark, zorder=5)
        ax.plot([c, c], [0, yc], color=dark, ls='--', lw=0.9)
        ax.plot([1, 1], [0, y[-1]], color=red, ls=(0, (4, 3)), lw=1.0)
        ax.text(c - 0.02, 0.03, 'replaced at $C$', ha='right', va='bottom', fontsize=7.5)
        ax.text(0.98, 0.03, 'fails at $T$\n(never seen)' if j == 0 else 'fails at $T$\n(known)', ha='right', va='bottom', color=red, fontsize=7.5)
        ax.text(0.02, 0.97, 'Observation ends at $\\min(T,C)$.\nThe true lifetime is unknown.' if j == 0 else
                '$C$ is drawn from a known rule, so the weights\nare exact and the true lifetime is known.',
                ha='left', va='top', fontsize=7.5, linespacing=1.25)
        ax.set(xlim=(0, 1.05), ylim=(0, 1.0), xticks=[], yticks=[], xlabel='Cycle')
        if j == 0:
            ax.set_ylabel('Degradation indicator')
    ax = fig.add_subplot(gs[1, :])
    _title(ax, 'C', 'Paired comparison on the same replacement draws')
    ax.set(xlim=(-0.002, 1.002), ylim=(0, 1))
    ax.axis('off')

    def box(x, w, text, fc, ec):
        ax.add_patch(Rectangle((x, 0.52), w, 0.36, facecolor=fc, edgecolor=ec, lw=1.0))
        ax.text(x + w / 2, 0.70, text, ha='center', va='center', fontsize=7.8, linespacing=1.2)

    box(0.00, 0.15, 'Complete-data\nRMST', '#F7F7F7', '#777777')
    box(0.37, 0.18, 'IPCW-KM with\nknown weights', lgreen, green)
    box(0.80, 0.20, 'IPCW-KM with\nestimated weights', lblue, blue)
    for a, b, lab, col in ((0.155, 0.365, 'known-weight error', green), (0.555, 0.795, 'censoring-model error', blue)):
        ax.add_patch(FancyArrowPatch((a, 0.70), (b, 0.70), arrowstyle='<|-|>', mutation_scale=9, color=col, lw=1.2, shrinkA=0, shrinkB=0))
        ax.text((a + b) / 2, 0.80, lab, ha='center', va='bottom', fontsize=7.5)
    ax.text(0.26, 0.58, 'focus of this paper', ha='center', va='center', fontsize=7.5, style='italic')
    ax.text(0.5, 0.20, 'IPCW-HT uses the same known weights linearly and has no known-weight bias (reference).\n'
            'Field data show neither error, because the complete-data value is missing.', ha='center', va='center', fontsize=7.5, linespacing=1.35)
    return fig


def reference_rows(root):
    """Naive and known-weight bias of the reference rule over 20,000 replications (Table 2)."""
    k = pd.read_csv(root / 'results/matr_estimators/known_probability_precise.csv')
    n = pd.read_csv(root / 'results/rule_checks/rules.csv').query("rule == 'per-cycle, beta=1'").set_index('batch')
    k = k[k.arm == 'pl'].set_index('batch')
    return {b: dict(naive=n.naive[b], naive_mcse=n.naive_mcse[b], known=k['mean'][b], known_mcse=k.mcse[b]) for b in BATCH}


@_figure('Figure_2.pdf')
def figure2(root):
    ev = pd.read_csv(root / 'results/mechanism_checks/matr_event_contributions.csv')
    ls = pd.read_csv(root / 'results/rule_checks/single_failure_loss.csv').query("rule == 'per-cycle, beta=1'")
    ev['x'] = ev.odds_failing / ev.risk_set
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=0.06)
    for key, (lab, col, m) in BATCH.items():
        e = ev[(ev.batch == key) & (ev.odds_failing > 0.005)]
        a.errorbar(e.x, e.rmst_contribution_pct, yerr=2 * e.contribution_mcse, fmt=m, color=col, markersize=4.4, lw=0.9, label=lab)
        f = ls[(ls.batch == key) & (ls.ratio > 0.006)]
        b.plot(f.ratio, 100 * f.loss, m, color=col, markersize=4.4)
    for _, q in ev.nlargest(4, 'rmst_contribution_pct').iterrows():
        low = int(q.failure_time) == 335
        a.annotate(f'cycle {int(q.failure_time)}', (q.x, q.rmst_contribution_pct), xytext=(4, -32) if low else (-7, 0),
                   textcoords='offset points', ha='center' if low else 'right', va='center', fontsize=7.2,
                   arrowprops=dict(arrowstyle='-', color='0.4', lw=0.7, shrinkA=1, shrinkB=9) if low else None)
    a.axhline(0, **ZERO_LINE_KW)
    a.set_ylabel('Contribution to bias (% of RMST)')
    a.set_ylim(-0.03, 0.58)
    a.legend(loc='upper left', handletextpad=0.3)
    _title(a, 'A', 'Contribution of each failure')
    g, k = np.geomspace(0.006, 4, 300), 42
    up, lo = 100 * g / (1 + g), 100 * np.clip(1 - k / (1 + g * k), -0.02, None)
    b.fill_between(g, lo, up, color='0.9', lw=0, zorder=0, label=r'between the bounds ($k=42$)')
    b.plot(g, up, color='0.2', lw=1.3, zorder=1, label='upper bound')
    b.plot(g, 100 * g, color='0.45', lw=1.2, ls='--', zorder=1, label='second order')
    b.set_ylim(-3, 105)
    b.set_ylabel('Share of hazard step lost (%)')
    b.legend(loc='upper left')
    _title(b, 'B', 'Loss at each failure')
    for ax in (a, b):
        ax.set_xscale('log')
        ax.set_xlim(0.006, 4)
        ax.set_xticks([0.01, 0.1, 1], ['0.01', '0.1', '1'])
        ax.set_xlabel(r'Masking ratio $\eta/k$')
        ax.axvline(0.1, color='0.75', lw=0.8, ls=':', zorder=0)
    return fig


@_figure('Figure_3.pdf')
def figure3(root):
    q = pd.read_csv(root / 'results/rule_checks/rules.csv').set_index(['rule', 'batch'])
    ref = reference_rows(root)
    sc = pd.read_csv(root / 'results/mechanism_checks/sim1_bias_vs_N.csv')
    rp = pd.read_csv(root / 'results/mechanism_checks/matr_cell_replication.csv')

    def row(rule, b):
        return ref[b] if rule in ('per-cycle, beta=1', 'per-cycle, beta=1, 40%') else q.loc[(rule, b)].to_dict()

    fig = plt.figure(figsize=(WIDTH, 7.0), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.07)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.15])
    rules = ['per-cycle, beta=1', 'per-cycle, beta=4', 'every 25, beta=4', 'every 50, beta=4']
    rlab = ['1\neach', '4\neach', '4\n25', '4\n50']
    pct = [10, 20, 30, 40, 50, 60]
    for r, (letter, title, names, xs, xl) in enumerate((
            ('A', 'Steepness of the rule (40% replaced)', rules, range(4), rlab),
            ('B', r'Share replaced ($\beta=1$, each cycle)', [f'per-cycle, beta=1, {t}%' for t in pct], pct, [str(t) for t in pct]))):
        sub = gs[r].subgridspec(1, 3, wspace=0.03)
        first = None
        for j, (b, (lab, _c, _m)) in enumerate(BATCH.items()):
            ax = fig.add_subplot(sub[0, j], sharey=first)
            first = first or ax
            v = pd.DataFrame([row(n, b) for n in names])
            for st, kw in (('naive', NAIVE), ('known', KNOWN)):
                ax.errorbar(list(xs), v[st], yerr=2 * v[st + '_mcse'], markersize=4.4, ls='none' if r == 0 else '-', lw=1.1, **kw)
            ax.axhline(0, **ZERO_LINE_KW)
            ax.set_xticks(list(xs), xl)
            ax.set_ylim(-0.3, 5.5)
            if r == 0:
                ax.set_xlim(-0.5, 3.5)
            ax.text(0.03, 0.97, lab, transform=ax.transAxes, ha='left', va='top', fontsize=8.2)
            if j == 0:
                ax.set_ylabel('Relative bias (%)')
                _title(ax, letter, title)
            else:
                ax.tick_params(labelleft=False)
            if j == 1:
                ax.set_xlabel(r'$\beta$ / cycles between decisions' if r == 0 else 'Target replacement proportion (%)')
                if r == 0:
                    h, l = ax.get_legend_handles_labels()
            if r == 1 and j == 1:
                ax.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 0.90), handletextpad=0.4, labelspacing=0.3)
    sub = gs[2].subgridspec(1, 2, wspace=0.08)
    c, d = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
    for s, lab, col, m in (('severe', r'80% replaced, $\beta=3$', '#7B2D43', 'D'), ('reference', r'40% replaced, $\beta=1$', '#3B6E8F', 'o')):
        z = sc[sc.setting == s]
        lo = np.minimum(2 * z.known_mcse, z.known - 0.0081).clip(lower=0)
        c.errorbar(z.N, z.known, yerr=[lo, 2 * z.known_mcse], fmt=m + '-', color=col, markersize=4.4)
        n = np.array([z.N.iloc[0], 800])
        c.plot(n, z.known.iloc[0] * z.N.iloc[0] / n, color=col, ls=':', lw=1.0)
        c.annotate(lab, (z.N.iloc[2], z.known.iloc[2]), xytext=(4, 8), textcoords='offset points', color=col, fontsize=7.4, va='bottom')
    c.set(xscale='log', yscale='log', xlim=(12, 1000), ylim=(0.008, 60), xlabel='Units $N$', ylabel='Known-weight bias (%)')
    c.minorticks_off()
    c.set_xticks([15, 25, 50, 100, 200, 400, 800], ['15', '25', '50', '100', '200', '400', '800'])
    c.set_yticks([0.01, 0.1, 1, 10], ['0.01', '0.1', '1', '10'])
    _title(c, 'C', 'More units, Simulation Study 1')
    for key, (lab, col, m) in BATCH.items():
        z = rp[rp.batch == key].copy()
        z.loc[z.copies == 1, ['known', 'known_mcse']] = ref[key]['known'], ref[key]['known_mcse']
        d.errorbar(z.copies, z.known, yerr=2 * z.known_mcse, fmt=m + '-', color=col, markersize=4.4, label=lab)
        d.plot([1, 16], [z.known.iloc[0], z.known.iloc[0] / 16], color=col, ls=':', lw=1.0)
    d.set(xscale='log', yscale='log', ylim=(0.0016, 2.2), xlabel='Copies of each cell, $m$', ylabel='Known-weight bias (%)')
    d.minorticks_off()
    d.set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16'])
    d.set_yticks([0.01, 0.1, 1], ['0.01', '0.1', '1'])
    _title(d, 'D', 'More units, battery batches')
    d.legend(loc='lower left', handletextpad=0.4)
    return fig


@_figure('Figure_4.pdf')
def figure4(root):
    s = pd.read_csv(root / 'results/mechanism_checks/sim1_bias_vs_N.csv').set_index(['setting', 'N'])
    o = pd.read_csv(root / 'results/mechanism_checks/sim1_bias_origin.csv').set_index(['setting', 'N'])
    ap = pd.read_csv(root / 'results/simulation_supplement/sim_bias_approximation.csv')
    z = pd.read_csv(root / 'figure_source_data/Figure_4BC.csv').set_index('scenario')
    keys = ['reference_N100_40_b1', 'N100_80_b1', 'N100_40_b3', 'N50_80_b3', 'N25_80_b3']
    labs = ['100\n40%\n1', '100\n80%\n1', '100\n40%\n3', '50\n80%\n3', '25\n80%\n3']
    ap = ap.set_index(['N', 'beta', 'target_replacement']).naive
    known = [s.known['reference', 100], o.known['heavy', 100], o.known['steep', 100], s.known['severe', 50], s.known['severe', 25]]
    naive = [s.naive['reference', 100], ap[100, 1.0, 0.8], ap[100, 3.0, 0.4], s.naive['severe', 50], s.naive['severe', 25]]
    x = np.arange(5.0)
    fig, (b, c) = plt.subplots(1, 2, figsize=(WIDTH, 3.3), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=0.06)
    b.plot(x - 0.1, naive, 'o', color='C0', markersize=4.8, label='No weights (naive)')
    b.plot(x + 0.1, known, 'D', color='C3', markersize=4.8, label='Known weights')
    b.axhline(0, **ZERO_LINE_KW)
    b.set_ylim(-1.5, 35)
    b.set_ylabel('Relative bias (%)')
    b.legend(loc='upper left', handletextpad=0.3)
    for off, name, mk, cc, p in ((-0.24, 'Known weights', 'D', 'C3', 'known_p10ess_med'), (-0.08, 'In-sample', 'P', 'C2', 'in0_p10ess_med'),
                                 (0.08, 'Cross-fitted', '^', 'black', 'rho0_p10ess_med'),
                                 (0.24, r'Cross-fitted, $\rho=16$', 's', 'C1', 'rho16_p10ess_med')):
        c.plot(x + off, z.loc[keys, p], mk, color=cc, markersize=4.6, label=name)
    for i, key in enumerate(keys):
        c.text(i, 0.26, f"{z.loc[key, 'in0_maxw_med']:.1f}", ha='center', va='center', fontsize=7.4)
    c.text(-0.45, 0.33, 'Median largest in-sample weight:', ha='left', va='center', fontsize=7.2)
    c.set_ylim(0.20, 1.04)
    c.set_ylabel(r'10th-percentile relative ESS ($\mathrm{ESS}/n_u$)')
    for ax in (b, c):
        ax.set_xticks(x, labs)
        ax.set_xlim(-0.55, 4.55)
        ax.set_xlabel(r'Units $N$ / replaced / $\beta$')
    _title(b, 'A', 'Bias')
    _title(c, 'B', 'Weight diagnostics')
    fig.legend(*c.get_legend_handles_labels(), loc='outside lower right', ncol=4, columnspacing=1.0, handletextpad=0.3)
    return fig


ARMS = [('naive', 'No weights (naive)', 'o', 'C0'), ('known', 'Known weights', 'D', 'C3'), ('in0', 'In-sample', 'P', 'C2'),
        ('cf0', 'Cross-fitted', '^', 'black'), ('cf0_cap10', r'Cross-fitted, weights $\leq 10$', 'X', 'C7'),
        ('cf16', r'Cross-fitted, $\rho=16$', 's', 'C1')]


@_figure('Figure_5.pdf')
def figure5(root):
    d = pd.read_csv(root / 'results/mechanism_checks/matr_paired_2000_replicates.csv')
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.3), layout='constrained')
    for off, (arm, lab, m, c) in zip(np.linspace(-0.33, 0.33, len(ARMS)), ARMS):
        for i, b in enumerate(BATCH):
            g = d[d.batch == b]
            for ax, v in ((axs[0], g[arm] - g.known), (axs[1], g[arm].abs())):
                if ax is axs[0] and arm in ('known', 'naive'):
                    continue
                ax.errorbar(i + off, v.mean(), yerr=2 * v.std(ddof=1) / math.sqrt(len(v)), fmt=m, color=c, markersize=4.8, label=lab if i == 0 else None)
    axs[0].axhline(0, **ZERO_LINE_KW)
    axs[0].set_ylabel('Censoring-model error (pp)')
    axs[1].set_ylabel('MAPE (%)')
    axs[1].set_ylim(0, 3.3)
    for ax in axs:
        ax.set_xticks(range(3), [v[0] for v in BATCH.values()])
        ax.set_xlim(-0.5, 2.5)
    _title(axs[0], 'A', 'Shift from known weights')
    _title(axs[1], 'B', 'Mean absolute percentage error')
    fig.legend(*axs[1].get_legend_handles_labels(), loc='outside lower center', ncol=3, columnspacing=1.2, handletextpad=0.4)
    return fig


@_figure('Figure_6.pdf')
def figure6(root):
    d = pd.read_csv(root / 'results/rule_checks/audit_by_rule_and_horizon.csv')
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.9), sharey=True, layout='constrained')
    for ax, (b, (lab, _c, _m)) in zip(axs, BATCH.items()):
        for rule, name, col, m, ls in (('per-cycle, beta=1', r'Reference rule ($\beta=1$)', '#3B6E8F', 'o', '-'),
                                       ('every 25, beta=4', r'25-cycle inspection ($\beta=4$)', '#7B2D43', 'D', '--')):
            z = d[(d.rule == rule) & (d.batch == b)]
            ax.fill_between(z.H_over_H0, z.p2_5, z.p97_5, color=col, alpha=0.18, lw=0)
            ax.plot(z.H_over_H0, z.known, m, ls=ls, color=col, markersize=3.8, lw=1.2, label=name)
            ok = z[(z.known.abs() <= 1) & (z.p97_5 <= 1) & (z.p2_5 >= -1)]
            if len(ok):
                q = ok.loc[ok.H_over_H0.idxmax()]
                ax.plot(q.H_over_H0, q.known, 'o', ms=9, mfc='none', mec=col, mew=1.2)
        ax.axhline(1, color='0.3', lw=0.9, ls=':')
        ax.axhline(0, **ZERO_LINE_KW)
        ax.set_xlim(0.48, 1.02)
        ax.set_title(lab, loc='center', fontsize=8.2, pad=4)
    axs[0].set_ylabel('Known-weight bias (%)')
    axs[1].set_xlabel(r'Horizon $H/H_0$')
    axs[0].text(0.50, 1.06, r'tolerance $\varepsilon$', fontsize=7.2, va='bottom')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='outside lower center', ncol=2)
    return fig


@_figure('Figure_S1.pdf')
def figure_s1(root):
    est = _read_source_csv(root, 'Figure_4A.csv')
    src = ['reference', 'measurement_noise', 'additive_noise', 'quadratic_misspec', 'strong_selection', 'heavy_censoring', 'small_n']
    lab = ['Correctly specified', 'Multiplicative error', 'Additive error', 'Quadratic omitted', r'Stronger selection ($\beta=2$)', '60% replacement', 'Small sample ($N=15$)']
    arms = [('naive', 'No weights (naive)', 'o', 'C0'), ('in_sample', 'In-sample', 'P', 'C2'), ('cross_fitted', 'Cross-fitted', '^', 'black'),
            ('known_weight', 'Known weights', 'D', 'C3')]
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
    e = _read_source_csv(root, 'Figure_5B.csv').set_index('batch').loc[['May', 'June', 'April']]
    series = [('rmtl1_minus_net', r'$[H_0-\mathrm{RMTL}_1(H_0)]-$ net RMST', '#C77C2B'), ('oper_minus_net', r'Operating time $-$ net RMST', '#B4474E'),
              ('crossfit_jeffreys_minus_naive', r'Cross-fitted, Jeffreys-prior $-$ naive', '#7761A8'),
              ('crossfit_rho0_minus_naive', r'Cross-fitted $-$ naive', '#2B2B2B'), ('insample_rho0_minus_naive', r'In-sample $-$ naive', '#4F8C67')]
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
    reg = _read_source_csv(root, 'Figure_3CD.csv').astype({'penalty': str})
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
    data = _read_source_csv(root, 'Figure_3AB.csv')
    batches = ['May 2017', 'June 2017', 'April 2018']
    arms = [('naive', 'No weights (naive)', 'o', 'C0'), ('Tmax', 'Model with Tmax only', 'v', '#8C6D31'), ('IR', 'Model with IR', 'p', '#7761A8'),
            ('IR_Tmax', 'Model with IR and Tmax', 'h', '#17A2A2'), ('known_weight', 'Known weights', 'D', 'C3')]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.5), layout='constrained', sharey=True)
    for ax, letter, proto, title in ((axs[0], 'A', 'in_sample', 'Covariates in the model: in-sample'),
                                     (axs[1], 'B', 'cross_fitted', 'Covariates in the model: cross-fitted')):
        sub = data[data.fitting.isin(['none', proto])]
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
