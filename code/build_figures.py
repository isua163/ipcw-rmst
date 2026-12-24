#!/usr/bin/env python3
"""Draw Figures 1-5 and Figures S1-S2 from the archived results.

Run from the repository root:
    python code/build_figures.py
    python code/build_figures.py --out-dir figures

The files in figure_source_data/ keep the panel names under which summarize_results.py writes them;
the list below gives the figure in which each one is drawn.

Sources
  Figure 1       schematic
  Figure 2       results/mechanism_checks/matr_paired_2000_replicates.csv, results/matr_estimators/known_probability_precise.csv
  Figure 3A-B    results/mechanism_checks/matr_event_contributions.csv
  Figure 3C      results/mechanism_checks/sim1_bias_vs_N.csv
  Figure 3D      results/mechanism_checks/matr_cell_replication.csv
  Figure 4A      results/matr_replacement_intensity/intensity_summary.csv
  Figure 4B-C    figure_source_data/Figure_4BC.csv
  Figure 5       figure_source_data/Figure_3AB.csv, Figure_3CD.csv
  Figure S1      figure_source_data/Figure_4A.csv
  Figure S2      figure_source_data/Figure_5B.csv
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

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


def _title(ax, letter, text, pad=5.0, fontsize=None):
    kw = dict(loc='left', fontweight='bold', pad=pad)
    if fontsize is not None:
        kw['fontsize'] = fontsize
    ax.set_title(f'{letter}  {text}' if letter else text, **kw)


def _read_source_csv(root, name):
    return pd.read_csv(Path(root) / 'figure_source_data' / name)


def figure1(root, out_dir):
    blue, lblue, orange, lorange = '#5B84B1', '#EAF1F7', '#C77C2B', '#FBF2E8'
    green, lgreen, purple, lpurple, dark, red = '#4F8C67', '#EDF5F0', '#7761A8', '#F1EEF8', '#2B2B2B', '#B4474E'
    out = Path(out_dir) / 'Figure_1.pdf'
    with mpl.rc_context(BASE_RC):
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
        ax.set(xlim=(0, 1), ylim=(0, 1))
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
        fig.savefig(out, **SAVE_KW)
    return out, fig


FIG2 = [('naive', 'No weights (naive)', 'o', 'C0'), ('known', 'Known weights', 'D', 'C3'), ('in0', 'In-sample', 'P', 'C2'),
        ('cf0', 'Cross-fitted', '^', 'black'), ('cf0_cap10', r'Cross-fitted, weights $\leq 10$', 'X', 'C7'),
        ('cf16', r'Cross-fitted, $\rho=16$', 's', 'C1')]


def figure2(root, out_dir):
    d = pd.read_csv(Path(root) / 'results/mechanism_checks/matr_paired_2000_replicates.csv')
    k = pd.read_csv(Path(root) / 'results/matr_estimators/known_probability_precise.csv')
    out = Path(out_dir) / 'Figure_2.pdf'
    with mpl.rc_context(BASE_RC):
        fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.5), layout='constrained')
        offs = np.linspace(-0.33, 0.33, len(FIG2))
        for off, (arm, lab, m, c) in zip(offs, FIG2):
            for i, b in enumerate(BATCH):
                x = d.loc[d.batch == b, arm].to_numpy()
                n = len(x)
                for ax, v in ((axs[0], x), (axs[1], np.abs(x))):
                    ax.errorbar(i + off, v.mean(), yerr=2 * v.std(ddof=1) / math.sqrt(n), fmt=m, color=c, markersize=4.6,
                                label=lab if i == 0 else None)
                if arm == 'known':
                    q = k[(k.batch == b) & (k.arm == 'pl')].iloc[0]
                    axs[0].errorbar(i + off + 0.055, q['mean'], yerr=2 * q.mcse, fmt='D', color=c, markerfacecolor='white', markersize=4.6,
                                    label='Known weights, 20,000 repl.' if i == 0 else None)
        axs[0].axhline(0, **ZERO_LINE_KW)
        for ax in axs:
            ax.set_xticks(range(3), [v[0] for v in BATCH.values()])
            ax.set_xlim(-0.5, 2.5)
        axs[0].set_ylabel('Relative bias (%)')
        axs[1].set_ylabel('MAPE (%)')
        axs[1].set_ylim(0, 3.3)
        _title(axs[0], 'A', 'Relative bias')
        _title(axs[1], 'B', 'Mean absolute percentage error')
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc='outside lower center', ncol=3, columnspacing=1.2, handletextpad=0.4)
        fig.savefig(out, **SAVE_KW)
    return out, fig


def figure3(root, out_dir):
    r = Path(root) / 'results/mechanism_checks'
    ev, sc, rp = (pd.read_csv(r / f) for f in ('matr_event_contributions.csv', 'sim1_bias_vs_N.csv', 'matr_cell_replication.csv'))
    ev['x'] = ev.odds_failing / ev.risk_set
    ev['loss'] = -100 * ev.hazard_bias / ev.hazard
    out = Path(out_dir) / 'Figure_3.pdf'
    with mpl.rc_context(BASE_RC):
        fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 5.3), layout='constrained')
        fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.06)
        a, b, c, d = axs.ravel()
        for key, (lab, col, m) in BATCH.items():
            e = ev[(ev.batch == key) & (ev.odds_failing > 0.005)]
            a.errorbar(e.x, e.rmst_contribution_pct, yerr=2 * e.contribution_mcse, fmt=m, color=col, markersize=4.4, lw=0.9, label=lab)
            f = e[e.odds_failing > 0.5]
            b.plot(f.x, f.loss, m, color=col, markersize=4.4, label=lab)
        for _, q in ev.nlargest(4, 'rmst_contribution_pct').iterrows():
            low = int(q.failure_time) == 335
            a.annotate(f'cycle {int(q.failure_time)}', (q.x, q.rmst_contribution_pct), xytext=(8, -19) if low else (-7, 0),
                       textcoords='offset points', ha='right', va='center', fontsize=7.2)
        a.axhline(0, **ZERO_LINE_KW)
        a.set_xlabel('Censoring odds / number at risk')
        a.set_ylabel('Contribution to bias (% of RMST)')
        a.set_ylim(-0.03, 0.58)
        _title(a, 'A', 'Contribution of each failure')
        a.legend(loc='upper left', handletextpad=0.3)
        g = np.geomspace(0.006, 4, 200)
        b.plot(g, 100 * g / (1 + g), color='0.2', lw=1.3, zorder=1, label='one dominant unit')
        b.plot(g, 100 * g, color='0.45', lw=1.2, ls='--', zorder=1, label='second order')
        b.set_ylim(0, 105)
        b.set_xlabel('Censoring odds / number at risk')
        b.set_ylabel('Share of hazard step lost (%)')
        _title(b, 'B', 'Loss at each failure')
        h, l = b.get_legend_handles_labels()
        b.legend(h[-2:], l[-2:], loc='upper left')
        for ax in (a, b):
            ax.set_xscale('log')
            ax.set_xlim(0.006, 4)
            ax.set_xticks([0.01, 0.1, 1], ['0.01', '0.1', '1'])
            ax.axvline(1, color='0.75', lw=0.8, ls=':', zorder=0)
        for s, lab, col, m, va, off in (('severe', r'80% replaced, $\beta=3$', '#7B2D43', 'D', 'bottom', 7),
                                        ('reference', r'40% replaced, $\beta=1$', '#3B6E8F', 'o', 'bottom', 7)):
            z = sc[sc.setting == s]
            c.errorbar(z.N, z.known, yerr=2 * z.known_mcse, fmt=m + '-', color=col, markersize=4.4)
            n = np.array([15 if s == 'reference' else 25, 800])
            c.plot(n, z.known.iloc[0] * z.N.iloc[0] / n, color=col, ls=':', lw=1.0)
            c.annotate(lab, (z.N.iloc[2], z.known.iloc[2]), xytext=(4, off), textcoords='offset points', color=col, fontsize=7.4, va=va)
        c.set_xscale('log')
        c.set_yscale('log')
        c.minorticks_off()
        c.set_xlim(12, 1000)
        c.set_xticks([25, 50, 100, 200, 400, 800], ['25', '50', '100', '200', '400', '800'])
        c.set_yticks([0.01, 0.1, 1, 10], ['0.01', '0.1', '1', '10'])
        c.set_ylim(0.008, 60)
        c.set_xlabel('Units $N$')
        c.set_ylabel('Known-weight bias (%)')
        _title(c, 'C', 'Simulation Study 1')
        for key, (lab, col, m) in BATCH.items():
            z = rp[rp.batch == key]
            d.errorbar(z.copies, z.known, yerr=2 * z.known_mcse, fmt=m + '-', color=col, markersize=4.4, label=lab)
            d.plot([1, 16], [z.known.iloc[0], z.known.iloc[0] / 16], color=col, ls=':', lw=1.0)
        d.set_xscale('log')
        d.set_yscale('log')
        d.minorticks_off()
        d.set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16'])
        d.set_yticks([0.01, 0.1, 1], ['0.01', '0.1', '1'])
        d.set_ylim(0.0016, 2.2)
        d.set_xlabel('Copies of each cell, $m$')
        d.set_ylabel('Known-weight bias (%)')
        _title(d, 'D', 'Battery batches, cells copied')
        d.legend(loc='lower left', handletextpad=0.4)
        fig.savefig(out, **SAVE_KW)
    return out, fig


def figure4(root, out_dir):
    q = pd.read_csv(Path(root) / 'results/matr_replacement_intensity/intensity_summary.csv')
    q = q[q.design.str.startswith('target_')].assign(target_pct=lambda t: 100 * t.design.str[7:].astype(float))
    z = _read_source_csv(root, 'Figure_4BC.csv').set_index('scenario')
    keys = ['reference_N100_40_b1', 'N100_40_b3', 'N100_80_b1', 'N50_80_b3', 'N25_80_b3']
    keys = [keys[0], keys[2], keys[1], keys[3], keys[4]]
    labs = ['100\n40%\n1', '100\n80%\n1', '100\n40%\n3', '50\n80%\n3', '25\n80%\n3']
    out = Path(out_dir) / 'Figure_4.pdf'
    with mpl.rc_context(BASE_RC):
        fig = plt.figure(figsize=(WIDTH, 5.3), layout='constrained')
        fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.06)
        gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1])
        top = gs[0, :].subgridspec(1, 3)
        first = None
        for j, (key, (lab, col, m)) in enumerate(BATCH.items()):
            ax = fig.add_subplot(top[0, j], sharey=first)
            first = first or ax
            for arm, name, mk, cc, ls in (('naive', 'No weights (naive)', 'o', 'C0', '-'), ('known_pl', 'Known weights', 'D', 'C3', '-'),
                                          ('insample_rho0', 'In-sample', 'P', 'C2', '--')):
                s = q[(q.batch == key) & (q.arm == arm)].sort_values('target_pct')
                ax.errorbar(s.target_pct, s.signed, yerr=2 * s.signed_mcse, marker=mk, color=cc, ls=ls, markersize=4.0, lw=1.1, label=name)
            ax.axhline(0, **ZERO_LINE_KW)
            ax.set_xticks([10, 20, 30, 40, 50, 60])
            ax.set_title(lab, loc='center', fontsize=8.2, pad=4)
            if j == 0:
                ax.set_ylabel('Relative bias (%)')
                ax.legend(loc='upper left', handletextpad=0.4, labelspacing=0.3)
                ax.text(-0.24, 1.10, 'A', transform=ax.transAxes, fontweight='bold', fontsize=9)
            else:
                ax.tick_params(labelleft=False)
            if j == 1:
                ax.set_xlabel('Target replacement proportion (%)')
        x = np.arange(5.0)
        b = fig.add_subplot(gs[1, 0])
        c = fig.add_subplot(gs[1, 1])
        for off, name, mk, cc, e, s, p in ((-0.24, 'Known weights', 'D', 'C3', 'err_known', 'mcse_known', 'known_p10ess_med'),
                                           (-0.08, 'In-sample', 'P', 'C2', 'err_insample_rho0', 'mcse_insample_rho0', 'in0_p10ess_med'),
                                           (0.08, 'Cross-fitted', '^', 'black', 'err_rho0', 'mcse_rho0', 'rho0_p10ess_med'),
                                           (0.24, r'Cross-fitted, $\rho=16$', 's', 'C1', 'err_rho16', 'mcse_rho16', 'rho16_p10ess_med')):
            w = z.loc[keys]
            b.errorbar(x + off, w[e], yerr=2 * w[s], fmt=mk, color=cc, markersize=4.4, label=name)
            c.plot(x + off, w[p], mk, color=cc, markersize=4.4)
        for i, key in enumerate(keys):
            c.text(i, 0.36, f"{z.loc[key, 'in0_maxw_med']:.1f}", ha='center', va='center', fontsize=7.4)
        c.text(-0.45, 0.425, 'Median largest weight (in-sample):', ha='left', va='center', fontsize=7.2)
        b.axhline(0, **ZERO_LINE_KW)
        b.set_ylim(-2.5, 35)
        c.set_ylim(0.30, 1.04)
        b.set_ylabel('Relative bias (%)')
        c.set_ylabel(r'Relative ESS ($\mathrm{ESS}/n_u$)')
        b.legend(loc='upper left', handletextpad=0.3, labelspacing=0.3)
        for ax in (b, c):
            ax.set_xticks(x, labs)
            ax.set_xlim(-0.55, 4.55)
            ax.set_xlabel(r'Units $N$ / replaced / $\beta$')
        _title(b, 'B', 'Bias')
        _title(c, 'C', 'Observed weight diagnostics')
        fig.savefig(out, **SAVE_KW)
    return out, fig


def figure5(data_dir: Path, out_dir: Path) -> tuple[Path, Figure]:
    """Figure 5 (Section 5.5): Panels A-B compare omitting IR or adding
    Tmax under unpenalized (rho=0) in-sample vs. five-fold cross-fitted models;
    Panels C-D contrast in-sample vs. cross-fitted relative bias and MAPE across
    rho=0 (left), positive ridge penalties on a log2 scale (center), and
    Jeffreys-prior penalization (right)."""
    data = _read_source_csv(data_dir, 'Figure_3AB.csv')
    reg = _read_source_csv(data_dir, 'Figure_3CD.csv')

    batches_full = ['May 2017', 'June 2017', 'April 2018']
    batch_labels = ['May 2017', 'June 2017', 'April 2018']
    specs = [('IR', 'IR', 'o', 'C0'),
             ('Tmax', 'Tmax', 's', 'C1'),
             ('IR_Tmax', 'IR + Tmax', '^', 'C2')]
    refs = [('naive', 'Naive KM', '_', '0.35'),
            ('known_weight', 'Known-weight IPCW-KM', 'D', 'C3')]

    batches_short = ['May', 'June', 'April']
    bcol = {'May': 'C0', 'June': 'C1', 'April': 'C2'}
    bmk = {'May': 'o', 'June': 's', 'April': '^'}
    pos_order = ['1', '2', '4', '16', '64']
    x_zero = -1.4
    x_pos = {'1': 0.0, '2': 1.0, '4': 2.0, '16': 4.0, '64': 6.0}
    x_jeffreys = 7.55
    tick_positions = [x_zero] + [x_pos[r] for r in pos_order] + [x_jeffreys]
    tick_labels = ['0', '1', '2', '4', '16', '64', 'Jeffreys-\nprior']

    out_path = out_dir / 'Figure_5.pdf'
    xp = np.arange(3, dtype=float)
    with mpl.rc_context(BASE_RC):
        fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 6.3), layout='constrained')
        offs = np.linspace(-0.24, 0.24, len(specs) + len(refs))

        for col_i, (letter, proto, title) in enumerate([
            ('A', 'in_sample', r'In-sample, $\rho=0$'),
            ('B', 'cross_fitted', r'Cross-fitted, $\rho=0$'),
        ]):
            ax = axs[0, col_i]
            sub = data[data.fitting.isin(['none', proto])]
            for off, (k, name, m, c) in zip(offs, refs[:1] + specs + refs[1:]):
                z = sub[sub.specification == k].set_index('batch').loc[batches_full]
                kw = dict(markersize=8.5, markeredgewidth=1.6) if m == '_' else dict(markersize=4.5)
                ax.errorbar(xp + off, z['mean'], yerr=2 * z.mcse, fmt=m, color=c,
                            label=name, **kw)
            ax.axhline(0, **ZERO_LINE_KW)
            ax.set_xticks(xp, batch_labels)
            ax.set_xlim(-0.45, 2.45)
            ax.set_ylim(-2.6, 3.3)
            _title(ax, letter, title, fontsize=8.0)
        axs[0, 0].set_ylabel('Relative bias in net RMST (%)')
        h_top, l_top = axs[0, 0].get_legend_handles_labels()
        axs[0, 0].legend(h_top, l_top, loc='lower right', fontsize=7, handletextpad=0.3,
                         labelspacing=0.25, borderaxespad=0.2)

        def format_rho_axis(a):
            a.set_xticks(tick_positions, tick_labels, fontsize=7)
            a.set_xlim(x_zero - 0.65, x_jeffreys + 0.70)
            a.axvline(-0.70, color='0.8', linewidth=0.8, zorder=0)
            a.axvline(6.70, color='0.8', linewidth=0.8, zorder=0)
            a.set_xlabel(r'Ridge penalty $\rho$, or Jeffreys-prior penalty',
                         fontsize=7.3)

        jeffreys_dodge = {'May': -0.22, 'June': 0.0, 'April': 0.22}
        axc, axd = axs[1, 0], axs[1, 1]
        for b in batches_short:
            q = reg[reg.batch == b].set_index('penalty')
            rp = q.loc[pos_order]
            xs = [x_pos[r] for r in rp.index]
            xf = x_jeffreys + jeffreys_dodge[b]
            # Panel C: Relative bias
            axc.plot([x_zero], [q.loc['0', 'insample_bias']], color=bcol[b], marker=bmk[b], linestyle='none',
                     markersize=4.2)
            axc.plot(xs, rp['insample_bias'], color=bcol[b], marker=bmk[b], linestyle='-', markersize=4.2)
            axc.plot([xf], [q.loc['Jeffreys', 'insample_bias']], color=bcol[b], marker=bmk[b], linestyle='none',
                     markersize=4.2)
            axc.plot([x_zero], [q.loc['0', 'crossfit_bias']], color=bcol[b], marker=bmk[b], linestyle='none',
                     markersize=4.2, markerfacecolor='white', markeredgewidth=1.0)
            axc.plot(xs, rp['crossfit_bias'], color=bcol[b], marker=bmk[b], linestyle='--', markersize=4.2,
                     markerfacecolor='white', markeredgewidth=1.0)
            axc.plot([xf], [q.loc['Jeffreys', 'crossfit_bias']], color=bcol[b], marker=bmk[b], linestyle='none',
                     markersize=4.2, markerfacecolor='white', markeredgewidth=1.0)

            # Panel D: MAPE
            axd.plot([x_zero], [q.loc['0', 'insample_mape']], color=bcol[b], marker=bmk[b], linestyle='none',
                     markersize=4.2)
            axd.plot(xs, rp['insample_mape'], color=bcol[b], marker=bmk[b], linestyle='-', markersize=4.2)
            axd.plot([xf], [q.loc['Jeffreys', 'insample_mape']], color=bcol[b], marker=bmk[b], linestyle='none',
                     markersize=4.2)
            axd.plot([x_zero], [q.loc['0', 'crossfit_mape']], color=bcol[b], marker=bmk[b], linestyle='none',
                     markersize=4.2, markerfacecolor='white', markeredgewidth=1.0)
            axd.plot(xs, rp['crossfit_mape'], color=bcol[b], marker=bmk[b], linestyle='--', markersize=4.2,
                     markerfacecolor='white', markeredgewidth=1.0)
            axd.plot([xf], [q.loc['Jeffreys', 'crossfit_mape']], color=bcol[b], marker=bmk[b], linestyle='none',
                     markersize=4.2, markerfacecolor='white', markeredgewidth=1.0)

        axc.axhline(0, **ZERO_LINE_KW)
        format_rho_axis(axc)
        axc.set_ylim(-1.1, 2.75)
        axc.set_ylabel('Relative bias in net RMST (%)')
        _title(axc, 'C', 'In-sample vs. cross-fitted bias')
        leg_c = [
            Line2D([], [], color='C0', marker='o', linestyle='-', markersize=4, label='May'),
            Line2D([], [], color='C1', marker='s', linestyle='-', markersize=4, label='June'),
            Line2D([], [], color='C2', marker='^', linestyle='-', markersize=4, label='April'),
            Line2D([], [], color='0.3', marker='o', linestyle='-', markersize=4, label='In-sample'),
            Line2D([], [], color='0.3', marker='o', linestyle='--', markersize=4,
                   markerfacecolor='white', label='Cross-fitted'),
        ]
        axc.legend(handles=leg_c, loc='upper left', ncol=2, fontsize=7,
                   columnspacing=0.75, handletextpad=0.35)

        format_rho_axis(axd)
        axd.set_ylim(0.85, 3.30)
        axd.set_ylabel('MAPE in net RMST (%)')
        _title(axd, 'D', 'In-sample vs. cross-fitted MAPE')
        axd.text(0.03, 0.96, 'Solid/filled: in-sample\nDashed/hollow: cross-fitted',
                 transform=axd.transAxes, va='top', ha='left', fontsize=7, color='0.25')

        fig.savefig(out_path, **SAVE_KW)
    return out_path, fig


def figure_s1(root, out_dir):
    est = _read_source_csv(root, 'Figure_4A.csv')
    src = ['reference', 'measurement_noise', 'additive_noise', 'quadratic_misspec', 'strong_selection', 'heavy_censoring', 'small_n']
    lab = ['Correctly specified', 'Multiplicative error', 'Additive error', 'Quadratic omitted', 'Strong selection', 'Heavy censoring', 'Small sample ($N=15$)']
    arms = [('naive', 'No weights (naive)', 'o', 'C0'), ('in_sample', 'In-sample', 'P', 'C2'), ('cross_fitted', 'Cross-fitted', '^', 'black'),
            ('known_weight', 'Known weights', 'D', 'C3')]
    out = Path(out_dir) / 'Figure_S1.pdf'
    with mpl.rc_context(BASE_RC):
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
        fig.savefig(out, **SAVE_KW)
    return out, fig


def figure_s2(root, out_dir):
    e = _read_source_csv(root, 'Figure_5B.csv').set_index('batch').loc[['May', 'June', 'April']]
    series = [('rmtl1_minus_net', r'$[H_0-\mathrm{RMTL}_1(H_0)]-$ net RMST', '#C77C2B'), ('oper_minus_net', r'Operating time $-$ net RMST', '#B4474E'),
              ('crossfit_jeffreys_minus_naive', r'Cross-fitted, Jeffreys-prior $-$ naive', '#7761A8'),
              ('crossfit_rho0_minus_naive', r'Cross-fitted $-$ naive', '#2B2B2B'), ('insample_rho0_minus_naive', r'In-sample $-$ naive', '#4F8C67')]
    out = Path(out_dir) / 'Figure_S2.pdf'
    with mpl.rc_context(BASE_RC):
        fig, ax = plt.subplots(figsize=(WIDTH, 3.6), layout='constrained')
        y = np.arange(3.0)
        for j, (k, lab, c) in enumerate(series):
            ax.barh(y + (j - 2) * 0.15, e[k], height=0.135, color=c, label=lab)
        ax.axvline(0, **ZERO_LINE_KW)
        ax.set_yticks(y, ['May 2017', 'June 2017', 'April 2018'])
        ax.invert_yaxis()
        ax.set_xlabel('Difference (cycles)')
        fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.savefig(out, **SAVE_KW)
    return out, fig


BUILDERS = [figure1, figure2, figure3, figure4, figure5, figure_s1, figure_s2]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out-dir', type=Path, default=Path('figures'))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for f in BUILDERS:
        p, fig = f(a.root, a.out_dir)
        plt.close(fig)
        print(p)
