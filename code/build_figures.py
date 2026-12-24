#!/usr/bin/env python3
"""
Draw Figures 1-5 from figure_source_data/.

The source files are written by summarize_results.py from the archived results. Figures are drawn at
the text width of the manuscript (6.3 in), so that type prints at 7-9 pt.

Figure_1.csv     Figure 1D    June 2017 decomposition of relative bias
Figure_2.csv     Figure 2     relative bias and MAPE in the three MATR batches
Figure_3AB.csv   Figure 3A-B  censoring-model covariates, in sample and cross-fitted, rho = 0
Figure_3CD.csv   Figure 3C-D  penalties, in sample and cross-fitted
Figure_4A.csv    Figure 4A    Simulation Study 1, unpenalized censoring models
Figure_4BC.csv   Figure 4B-C  bias and weight diagnostics under stronger selection
Figure_5A.csv    Figure 5A    June 2017, 10-60% replacement
Figure_5B.csv    Figure 5B    restricted-time estimands and IPCW adjustments in cycles

Usage:
    python code/build_figures.py
    python code/build_figures.py --figs 1 3 --data-dir figure_source_data --out-dir figures
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 6.3  # inches: manuscript text width

BASE_RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.size': 9,
    'axes.titlesize': 8.5,
    'axes.labelsize': 8.2,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7.4,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'legend.frameon': False,
    'axes.titlelocation': 'left',
    'lines.linewidth': 1.2,
    'errorbar.capsize': 2.0,
}

ZERO_LINE_KW = dict(color='0.45', linewidth=0.8, zorder=1)
SAVE_KW = dict(bbox_inches='tight', pad_inches=0.06)

def _read_source_csv(data_dir: Path, filename: str) -> pd.DataFrame:
    path = data_dir / filename
    if not path.exists():
        raise FileNotFoundError(f'{path} is missing; run code/summarize_results.py or pass --data-dir')
    return pd.read_csv(path)


def _title(ax, letter: str, text: str, pad: float = 5.0, fontsize: float | None = None) -> None:
    kw: dict[str, object] = dict(loc='left', fontweight='bold', pad=pad)
    if fontsize is not None:
        kw['fontsize'] = fontsize
    ax.set_title(f'{letter}  {text}', **kw)


def _place_outside_legend(fig: Figure, handles, labels, position: str, **kwargs):
    """Place a figure-level legend outside the axes, compatible with Matplotlib >= 3.5."""
    try:
        return fig.legend(handles, labels, loc=f'outside {position}', **kwargs)
    except ValueError:
        if position == 'upper center':
            return fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.01), **kwargs)
        return fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.02), **kwargs)


# ---------------------------------------------------------------------------
# Figure 1: simulated-censoring evaluation and June 2017 decomposition
# ---------------------------------------------------------------------------

def build_figure1(data_dir: Path, out_dir: Path) -> tuple[Path, Figure]:
    """Build Figure 1: field problem, simulated-censoring evaluation, paired
    comparison, and the June 2017 batch decomposition (including unpenalized
    in-sample and cross-fitted censoring-model components)."""
    dec = _read_source_csv(data_dir, 'Figure_1.csv').set_index('term')

    blue, light_blue = '#5B84B1', '#EAF1F7'
    orange, light_orange = '#C77C2B', '#FBF2E8'
    green, light_green = '#4F8C67', '#EDF5F0'
    purple, light_purple = '#7761A8', '#F1EEF8'
    teal = '#1F7A8C'
    dark, red = '#2B2B2B', '#B4474E'

    box_records: list[tuple[Rectangle, mpl.text.Text, str]] = []

    def draw_box(ax, xy, w, h, text, fc, ec, fontsize=7.3, lw=1.0):
        rect = Rectangle(xy, w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(rect)
        label = ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha='center', va='center',
                        fontsize=fontsize, linespacing=1.12, zorder=3)
        box_records.append((rect, label, text))

    def draw_arrow(ax, p1, p2, color=dark, lw=1.1):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=9,
                                     color=color, linewidth=lw))

    out_path = out_dir / 'Figure_1.pdf'
    with mpl.rc_context(BASE_RC):
        fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 5.45))
        fig.subplots_adjust(left=0.05, right=0.985, bottom=0.10, top=0.93, wspace=0.28, hspace=0.48)

        t = np.linspace(0, 1, 180)
        y = 0.12 + 0.55 * t + 0.07 * np.sin(2 * np.pi * t)
        c = 0.64
        yc = np.interp(c, t, y)

        # Panel A: field problem
        ax = axs[0, 0]
        _title(ax, 'A', 'Field data hide the failure time')
        ax.plot(t[t <= c], y[t <= c], color=blue, lw=2.2)
        ax.plot(t[t > c], y[t > c], color='#BFC5CC', lw=2.2, ls='--')
        ax.scatter([c], [yc], s=22, color=dark, zorder=5)
        ax.axvline(c, color=dark, ls='--', lw=0.9)
        ax.axvline(0.96, color=red, ls=(0, (4, 3)), lw=1.0)
        draw_box(ax, (0.015, 0.70), 0.585, 0.28,
                 'Observed history ends at\n$\\min(T,C)$', light_orange, orange)
        ax.text(c - 0.03, yc + 0.08, 'Replacement $C$', ha='right', fontsize=7.6)
        ax.text(0.94, 0.80, 'Unobserved\n$T$', ha='right', color=red, fontsize=7.6)
        ax.set(xlim=(0, 1.05), ylim=(0, 1.02))
        ax.set_xlabel('Cycle', labelpad=3)
        ax.set_ylabel('Degradation indicator', labelpad=3)
        ax.set_xticks([])
        ax.set_yticks([])

        # Panel B: simulated-censoring evaluation
        ax = axs[0, 1]
        _title(ax, 'B', 'Evaluation with simulated censoring')
        ax.plot(t, y, color=blue, lw=2.2)
        ax.scatter([c], [yc], s=22, color=dark, zorder=5)
        ax.axvline(c, color=dark, ls='--', lw=0.9)
        ax.axvline(0.96, color=red, ls=(0, (4, 3)), lw=1.0)
        draw_box(ax, (0.01, 0.72), 0.44, 0.26, 'Complete trajectory\nand known $T$',
                 light_blue, blue)
        draw_box(ax, (0.475, 0.72), 0.56, 0.26, 'Simulated policy: $C$ and\ntrue weights known',
                 light_orange, orange)
        draw_arrow(ax, (0.74, 0.715), (c + 0.012, yc + 0.035))
        ax.text(0.94, 0.40, 'Known $T$', ha='right', color=red, fontsize=7.6)
        ax.set(xlim=(0, 1.05), ylim=(0, 1.02))
        ax.set_xlabel('Cycle', labelpad=3)
        ax.set_ylabel('Degradation indicator', labelpad=3)
        ax.set_xticks([])
        ax.set_yticks([])

        # Panel C: paired comparison on common censoring realizations
        ax = axs[1, 0]
        _title(ax, 'C', 'Paired comparison (CRN)')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        draw_box(ax, (0.00, 0.54), 0.31, 0.25, 'Estimated-weight\nIPCW-KM', light_blue, blue)
        draw_box(ax, (0.345, 0.54), 0.31, 0.25, 'Known-weight\nIPCW-KM', light_green, green)
        draw_box(ax, (0.69, 0.54), 0.31, 0.25, 'Known-weight\nIPCW-HT', light_purple, purple)
        draw_arrow(ax, (0.31, 0.665), (0.345, 0.665))
        draw_arrow(ax, (0.655, 0.665), (0.69, 0.665))
        ax.text(0.3275, 0.855, 'estimated $\\to$\ntrue weights',
                ha='center', va='center', fontsize=6.8, linespacing=1.08)
        ax.text(0.6725, 0.855, 'KM $\\to$ HT',
                ha='center', va='center', fontsize=6.8)
        draw_box(ax, (0.00, 0.16), 1.00, 0.29,
                 r'$e_r^{\mathrm{est}} = e_r^{\mathrm{known}} + (e_r^{\mathrm{est}} - e_r^{\mathrm{known}})$'
                 '\nknown-weight + censoring-model error',
                 '#F7F7F7', '#777777')
        ax.text(0.5, 0.04,
                'Known-weight IPCW-HT: unbiased linear reference',
                ha='center', va='center', fontsize=6.8)

        # Panel D: June 2017 decomposition as data (including unpenalized in-sample)
        ax = axs[1, 1]
        _title(ax, 'D', 'June 2017: relative-bias decomposition')
        rows = [
            ('naive', 'Naive KM', blue),
            ('known_weight', 'Known-weight IPCW-KM', green),
            ('censoring_model_insample_rho0', 'Censoring-model (unpenalized, in-sample)', teal),
            ('censoring_model_crossfit_rho0', 'Censoring-model (unpenalized, cross-fitted)', dark),
            ('censoring_model_crossfit_rho16', r'Censoring-model (ridge $\rho=16$, cross-fitted)', orange),
        ]
        yy = np.array([0.0, 1.0, 2.30, 3.30, 4.30])
        for yi, (key, lab, col) in zip(yy, rows):
            v, s, v20 = dec.loc[key, ['value', 'mcse', 'value_20000']].astype(float)
            ax.barh(yi, v, height=0.35, color=col, alpha=0.85, zorder=2)
            ax.text(0.04, yi - 0.23, lab, ha='left', va='bottom', fontsize=6.4)
            ax.errorbar(v, yi, xerr=2 * s, fmt='none', ecolor='0.15', elinewidth=0.9, capsize=2, zorder=3)
            xr = v + 2 * s
            if np.isfinite(v20):
                ax.plot(v20, yi + 0.06, marker='D', markersize=4.3, markerfacecolor='white',
                        markeredgecolor='0.1', markeredgewidth=0.9, linestyle='none', zorder=4)
                xr = max(xr, v20 + 0.06)
            ax.text(xr + 0.07, yi, f'{v:.2f}', va='center', ha='left', fontsize=6.6)
        ax.plot([], [], marker='s', color='0.55', linestyle='none', markersize=4.8,
                label='200 paired replications')
        ax.plot([], [], marker='D', markerfacecolor='white', markeredgecolor='0.1',
                linestyle='none', markersize=4.3, label='20,000 replications')
        ax.legend(loc='lower right', bbox_to_anchor=(1.01, 0.02), fontsize=6.4, frameon=False,
                  handletextpad=0.3, borderaxespad=0.1)
        ax.axhline(1.48, color='0.78', linestyle='--', linewidth=0.7, zorder=1)
        ax.axvline(0, **ZERO_LINE_KW)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_ylim(yy[-1] + 1.55, -1.18)
        ax.set_xlim(-0.35, 2.85)
        ax.set_xlabel('Relative bias (%) or model error (pp)', labelpad=4)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        pad = 1.5 * fig.dpi / 72.0

        def _overflows(rect, label):
            rb = rect.get_window_extent(renderer)
            tb = label.get_window_extent(renderer)
            return (tb.x0 < rb.x0 + pad or tb.x1 > rb.x1 - pad
                    or tb.y0 < rb.y0 + pad or tb.y1 > rb.y1 - pad)

        for rect, label, text in box_records:
            while _overflows(rect, label) and label.get_fontsize() > 5.5:
                label.set_fontsize(label.get_fontsize() - 0.2)
            if _overflows(rect, label):
                raise RuntimeError(f'Text exceeds box in Figure 1: {text!r}')

        fig.savefig(out_path, **SAVE_KW)
    return out_path, fig


# ---------------------------------------------------------------------------
# Figure 2: MATR error decomposition (with in-sample rho=0 benchmark)
# ---------------------------------------------------------------------------

FIG2 = [
    ('naive', 'Naive KM', 'o', 'C0', 4.5),
    ('known_weight', 'Known-weight IPCW-KM', 'D', 'C3', 4.5),
    ('insample_rho0', r'In-sample IPCW-KM, $\rho=0$', 'P', 'C2', 5.2),
    ('crossfit_rho0', r'Cross-fitted IPCW-KM, $\rho=0$', '^', 'black', 5.5),
    ('crossfit_rho0_cap10', r'Cross-fitted IPCW-KM, $\rho=0$, weight $\leq 10$', 'X', 'C7', 4.6),
    ('crossfit_rho4', r'Cross-fitted IPCW-KM, $\rho=4$', 'v', 'C4', 4.5),
    ('crossfit_rho16', r'Cross-fitted IPCW-KM, $\rho=16$', 's', 'C1', 4.5),
]


def build_figure2(data_dir: Path, out_dir: Path) -> tuple[Path, Figure]:
    """Build Figure 2: MATR relative bias and MAPE across batches, highlighting
    in-sample vs. cross-fitted unpenalized IPCW-KM against known-weight bias."""
    x = _read_source_csv(data_dir, 'Figure_2.csv')
    batches = ['May', 'June', 'April']
    out_path = out_dir / 'Figure_2.pdf'
    with mpl.rc_context(BASE_RC):
        fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 4.15), layout='constrained')
        xp = np.arange(3, dtype=float)
        offs = np.linspace(-0.36, 0.36, len(FIG2))
        step = offs[1] - offs[0]
        for off, (key, name, m, c, ms) in zip(offs, FIG2):
            sub = x[x.estimator == key]
            zb = sub[sub.replications == 200].set_index('batch').loc[batches]
            axs[0].errorbar(xp + off, zb['mean'], yerr=2 * zb['mcse'], fmt=m, color=c,
                            markersize=ms, label=name)
            axs[1].errorbar(xp + off, zb['mape'], yerr=2 * zb['mape_mcse'], fmt=m, color=c, markersize=ms)
            if key == 'known_weight':
                za = sub[sub.replications == 20000].set_index('batch').loc[batches]
                axs[0].errorbar(xp + off + step * 0.42, za['mean'], yerr=2 * za['mcse'], fmt=m,
                                color=c, markerfacecolor='white', markersize=ms,
                                label='Known-weight IPCW-KM (20,000 repl., Panel A)')
        axs[0].axhline(0, **ZERO_LINE_KW)
        for ax in axs:
            ax.set_xticks(xp, ['May 2017', 'June 2017\n(observed EOL)', 'April 2018'])
            ax.set_xlim(-0.5, 2.5)
            ax.set_xlabel('MATR batch')
        axs[0].set_ylim(-1.6, 3.3)
        axs[0].set_ylabel('Relative bias in net RMST (%)')
        _title(axs[0], 'A', 'Relative bias')
        axs[1].set_ylim(0, 3.8)
        axs[1].set_ylabel('MAPE in net RMST (%)')
        _title(axs[1], 'B', 'Mean absolute percentage error')
        h, l = axs[0].get_legend_handles_labels()
        _place_outside_legend(fig, h, l, 'lower center', ncol=2, fontsize=7.2, columnspacing=1.1)
        fig.savefig(out_path, **SAVE_KW)
    return out_path, fig


# ---------------------------------------------------------------------------
# Figure 3: Omitting IR (A-B) + In-sample vs. Cross-fitted regularization (C-D)
# ---------------------------------------------------------------------------

def build_figure3(data_dir: Path, out_dir: Path) -> tuple[Path, Figure]:
    """Build Figure 3 (Section 5.2): Panels A-B compare omitting IR or adding
    Tmax under unpenalized (rho=0) in-sample vs. five-fold cross-fitted models;
    Panels C-D contrast in-sample vs. cross-fitted relative bias and MAPE across
    rho=0 (left), positive ridge penalties on a log2 scale (center), and
    Jeffreys-prior penalization (right)."""
    data = _read_source_csv(data_dir, 'Figure_3AB.csv')
    reg = _read_source_csv(data_dir, 'Figure_3CD.csv')

    batches_full = ['May 2017', 'June 2017', 'April 2018']
    batch_labels = ['May 2017', 'June 2017\n(observed EOL)', 'April 2018']
    specs = [('IR', 'IR only', 'o', 'C0'),
             ('Tmax', 'Tmax only (IR omitted)', 's', 'C1'),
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

    out_path = out_dir / 'Figure_3.pdf'
    xp = np.arange(3, dtype=float)
    with mpl.rc_context(BASE_RC):
        fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 5.95), layout='constrained')
        offs = np.linspace(-0.24, 0.24, len(specs) + len(refs))

        for col_i, (letter, proto, title) in enumerate([
            ('A', 'in_sample', r'Omitting IR: in-sample, $\rho=0$'),
            ('B', 'cross_fitted', r'Omitting IR: cross-fitted, $\rho=0$'),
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
        axs[0, 0].legend(h_top, l_top, loc='lower right', fontsize=6.3, handletextpad=0.3,
                         labelspacing=0.25, borderaxespad=0.2)

        def format_rho_axis(a):
            a.set_xticks(tick_positions, tick_labels, fontsize=6.6)
            a.set_xlim(x_zero - 0.65, x_jeffreys + 0.70)
            a.axvline(-0.70, color='0.8', linewidth=0.8, zorder=0)
            a.axvline(6.70, color='0.8', linewidth=0.8, zorder=0)
            a.set_xlabel(r'Ridge penalty $\rho$ ($\log_2$ scale for $\rho\geq 1$), or Jeffreys-prior',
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
        axc.legend(handles=leg_c, loc='upper left', ncol=2, fontsize=6.2,
                   columnspacing=0.75, handletextpad=0.35)

        format_rho_axis(axd)
        axd.set_ylim(0.85, 3.30)
        axd.set_ylabel('MAPE in net RMST (%)')
        _title(axd, 'D', 'In-sample vs. cross-fitted MAPE')
        axd.text(0.03, 0.96, 'Solid/filled: in-sample\nDashed/hollow: cross-fitted',
                 transform=axd.transAxes, va='top', ha='left', fontsize=6.4, color='0.25')

        fig.savefig(out_path, **SAVE_KW)
    return out_path, fig


# ---------------------------------------------------------------------------
# Figure 4: Simulation Study 1 + diagnostic blind-spot stress test
# ---------------------------------------------------------------------------

def build_figure4(data_dir: Path, out_dir: Path) -> tuple[Path, Figure]:
    """Build Figure 4 (Section 5.3): Panel A shows Simulation Study 1 unpenalized
    relative bias across seven scenarios; Panels B-C contrast true bias against
    observed-risk-set diagnostics across the five high-selection stress-test settings,
    including unpenalized in-sample IPCW-KM (rho=0) when present in the source CSV."""
    est = _read_source_csv(data_dir, 'Figure_4A.csv')
    diag = _read_source_csv(data_dir, 'Figure_4BC.csv').set_index('scenario')

    src = ['reference', 'measurement_noise', 'additive_noise', 'quadratic_misspec',
           'strong_selection', 'heavy_censoring', 'small_n']
    lab = ['Correctly specified', 'Multiplicative error', 'Additive error',
           'Quadratic omitted', 'Strong selection', 'Heavy censoring', 'Small sample ($N=15$)']
    # Same markers and colors as Figures 2 and 5A
    arms = [('naive', 'Naive KM', 'o', 'C0', 4.2),
            ('in_sample', 'In-sample IPCW-KM', 'P', 'C2', 4.8),
            ('cross_fitted', 'Cross-fitted IPCW-KM', '^', 'black', 4.3),
            ('known_weight', 'Known-weight IPCW-KM', 'D', 'C3', 4.2)]

    diag_keys = ['reference_N100_40_b1', 'N100_80_b1', 'N100_40_b3', 'N50_80_b3', 'N25_80_b3']
    diag_labs = ['Ref.\n$N{=}100$\n40%\n$\\beta{=}1$',
                 'Heavy\n$N{=}100$\n80%\n$\\beta{=}1$',
                 'Steep\n$N{=}100$\n40%\n$\\beta{=}3$',
                 'Severe 1\n$N{=}50$\n80%\n$\\beta{=}3$',
                 'Severe 2\n$N{=}25$\n80%\n$\\beta{=}3$']

    out_path = out_dir / 'Figure_4.pdf'
    with mpl.rc_context(BASE_RC):
        fig = plt.figure(figsize=(WIDTH, 6.45), layout='constrained')
        gs = fig.add_gridspec(2, 2, height_ratios=[1.00, 1.10])

        # Panel A: 7-scenario unpenalized bias
        ax = fig.add_subplot(gs[0, :])
        x = np.arange(len(src), dtype=float)
        for off, (a, name, m, c, ms) in zip(np.linspace(-0.27, 0.27, 4), arms):
            z = est[est.arm == a].set_index('scenario').loc[src]
            ax.errorbar(x + off, z.mean_bias_pct, yerr=2 * z.mcse_bias_pct, fmt=m, color=c,
                        markersize=ms, label=name)
        ax.axhline(0, **ZERO_LINE_KW)
        ax.set_xticks(x, lab, rotation=18, ha='right')
        ax.set_xlim(-0.5, len(src) - 0.5)
        ax.set_ylim(-3.5, 12.6)
        ax.set_ylabel('Relative bias in net RMST (%)')
        _title(ax, 'A', 'Simulation Study 1: relative bias (unpenalized censoring models)', pad=5.0)
        h, l = ax.get_legend_handles_labels()
        _place_outside_legend(fig, h, l, 'upper center', ncol=4, fontsize=7.3,
                              columnspacing=1.1, handletextpad=0.4)

        # Panel B: Stress-test true bias (Known-weight, In-sample rho=0, Cross-fitted rho=0 & rho=16)
        axb = fig.add_subplot(gs[1, 0])
        xd = np.arange(len(diag_keys), dtype=float)
        dz = diag.loc[diag_keys]
        off_k, off_in, off_r0, off_r16 = -0.24, -0.08, 0.08, 0.24
        axb.errorbar(xd + off_k, dz['err_known'], yerr=2 * dz['mcse_known'], fmt='D', color='C3',
                     markersize=4.0, label='Known-weight')
        axb.errorbar(xd + off_in, dz['err_insample_rho0'], yerr=2 * dz['mcse_insample_rho0'], fmt='P', color='C2',
                     markersize=4.6, label=r'In-sample, $\rho=0$')
        axb.errorbar(xd + off_r0, dz['err_rho0'], yerr=2 * dz['mcse_rho0'], fmt='^', color='black',
                     markersize=4.2, label=r'Cross-fitted, $\rho=0$')
        axb.errorbar(xd + off_r16, dz['err_rho16'], yerr=2 * dz['mcse_rho16'], fmt='s', color='C1',
                     markersize=3.8, label=r'Cross-fitted, $\rho=16$')
        axb.axhline(0, **ZERO_LINE_KW)
        axb.annotate(f"{dz.loc['N100_80_b1', 'err_known']:.1f}%", xy=(1 + off_k, dz.loc['N100_80_b1', 'err_known'] + 1.0),
                     xytext=(0.12, 13.0), fontsize=6.6, color='C3', fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color='C3', lw=0.75))

        # Dual-arrow annotation pointing cleanly to both Severe 1 and Severe 2 known-weight points
        sev_tx, sev_ty = 3.25, 8.2
        axb.text(sev_tx, sev_ty, f"{dz.loc['N50_80_b3', 'err_known']:.1f}–{dz.loc['N25_80_b3', 'err_known']:.1f}%", ha='center', va='center',
                 fontsize=6.6, color='C3', fontweight='bold')
        axb.annotate('', xy=(3.0 + off_k, dz.loc['N50_80_b3', 'err_known'] - 1.9),
                     xytext=(sev_tx - 0.18, sev_ty + 1.6),
                     arrowprops=dict(arrowstyle='->', color='C3', lw=0.75))
        axb.annotate('', xy=(4.0 + off_k, dz.loc['N25_80_b3', 'err_known'] - 2.2),
                     xytext=(sev_tx + 0.18, sev_ty + 1.6),
                     arrowprops=dict(arrowstyle='->', color='C3', lw=0.75))

        axb.set_xticks(xd, diag_labs, fontsize=6.0)
        axb.set_xlim(-0.55, len(diag_keys) - 0.45)
        axb.set_ylim(-2.5, 35.0)
        axb.set_ylabel('Relative bias in net RMST (%)')
        _title(axb, 'B', 'Stronger selection & smaller $N$: bias', fontsize=8.0)
        axb.legend(loc='upper left', fontsize=6.2, handletextpad=0.3, labelspacing=0.22)

        # Panel C: Observed-risk-set relative ESS across the exact same 5 regimes
        axc = fig.add_subplot(gs[1, 1])
        # settings are categorical, so markers are dodged and not joined by lines
        axc.plot(xd + off_k, dz['known_p10ess_med'], marker='D', color='C3', linestyle='none', markersize=4.0,
                 label='Known-weight', zorder=3)
        axc.plot(xd + off_in, dz['in0_p10ess_med'], marker='P', color='C2', linestyle='none', markersize=4.7,
                 label=r'In-sample, $\rho=0$', zorder=4)
        axc.plot(xd + off_r0, dz['rho0_p10ess_med'], marker='^', color='black', linestyle='none', markersize=4.2,
                 label=r'Cross-fitted, $\rho=0$', zorder=4)
        axc.plot(xd + off_r16, dz['rho16_p10ess_med'], marker='s', color='C1', linestyle='none', markersize=3.8,
                 label=r'Cross-fitted, $\rho=16$', zorder=3)
        for idx_i, key_i, dy in [(1, 'N100_80_b1', -0.045), (3, 'N50_80_b3', -0.045), (4, 'N25_80_b3', -0.055)]:
            mw_cf = dz.loc[key_i, 'rho0_maxw_med']
            ess = dz.loc[key_i, 'rho0_p10ess_med']
            mw_in = dz.loc[key_i, 'in0_maxw_med']
            label_txt = f'max $W$\n{mw_in:.1f} / {mw_cf:.1f}'
            axc.text(idx_i, ess + dy, label_txt, ha='center', va='top',
                     fontsize=5.8, color='0.2', linespacing=0.98)
        axc.set_xticks(xd, diag_labs, fontsize=6.0)
        axc.set_xlim(-0.55, len(diag_keys) - 0.40)
        axc.set_ylim(0.14, 1.06)
        axc.set_ylabel(r'Median 10th-pct. $\mathrm{ESS}/n_u$')
        _title(axc, 'C', 'Observed-risk-set ESS and max $W$', fontsize=8.0)
        axc.legend(loc='lower left', fontsize=6.0, handletextpad=0.3, labelspacing=0.20)
        axc.text(0.98, 0.03, r'max $W$: in-sample / CF ($\rho=0$)',
                 transform=axc.transAxes, ha='right', va='bottom', fontsize=5.6, color='0.3')

        fig.savefig(out_path, **SAVE_KW)
    return out_path, fig


# ---------------------------------------------------------------------------
# Figure 5: Replacement intensity (June 10-60%) + Cycle-scale estimand shifts
# ---------------------------------------------------------------------------

def build_figure5(data_dir: Path, out_dir: Path) -> tuple[Path, Figure]:
    """Build Figure 5: Panel A shows June 2017 replacement-intensity regimes (10-60%,
    contrasting in-sample rho=0 against cross-fitted and known-weight IPCW-KM);
    Panel B compares cycle-scale estimand shifts against IPCW adjustments across all
    three MATR batches."""
    inten = _read_source_csv(data_dir, 'Figure_5A.csv')
    est = _read_source_csv(data_dir, 'Figure_5B.csv').set_index('batch')

    out_path = out_dir / 'Figure_5.pdf'
    with mpl.rc_context(BASE_RC):
        fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 4.15), layout='constrained')
        fig.set_constrained_layout_pads(w_pad=0.08, wspace=0.06)

        # Panel A: June 10-60% target replacement sweep
        ax = axs[0]
        arm_styles = [
            ('naive', 'Naive KM', 'o', 'C0', '-', 4.0),
            ('known_pl', 'Known-weight IPCW-KM', 'D', 'C3', '-', 4.0),
            ('insample_rho0', r'In-sample, $\rho=0$', 'P', 'C2', '-', 4.8),
            ('rho0', r'Cross-fitted, $\rho=0$', '^', 'black', '--', 4.1),
            ('rho0_cap10', r'Cross-fitted, $\rho=0$, $W\leq 10$', 'X', 'C7', ':', 4.0),
            ('rho4', r'Cross-fitted, $\rho=4$', 'v', 'C4', '-.', 4.0),
            ('rho16', r'Cross-fitted, $\rho=16$', 's', 'C1', '-', 4.0),
        ]
        for arm, lab, mk, col, ls, ms in arm_styles:
            sub = inten[inten.arm == arm].sort_values('target_pct')
            ax.errorbar(sub['target_pct'], sub['signed'], yerr=2 * sub['signed_mcse'],
                        marker=mk, color=col, linestyle=ls, markersize=ms, linewidth=1.1, label=lab)
        ax.axhline(0, **ZERO_LINE_KW)
        ax.set_xticks([10, 20, 30, 40, 50, 60])
        ax.set_xlim(7, 63)
        ax.set_ylim(-5.4, 2.8)
        ax.set_xlabel('Target replacement proportion (%)')
        ax.set_ylabel('Relative bias in net RMST (%)')
        _title(ax, 'A', 'June 2017: replacement-intensity sweep')
        ax.legend(loc='lower right', fontsize=6.0, handletextpad=0.35, labelspacing=0.20)
        k60 = inten[(inten.arm == 'known_pl') & (inten.target_pct == 60)]
        n60 = inten[(inten.arm == 'naive') & (inten.target_pct == 60)]
        y60 = float(k60['signed'].iloc[0])
        pct60 = 100.0 * y60 / float(n60['signed'].iloc[0])
        ax.annotate(f'{pct60:.1f}% of naive\nbias at 60%', xy=(60, y60), xytext=(36, -0.55),
                    fontsize=6.2, color='C3', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='C3', lw=0.75))

        # Panel B: Cycle-scale estimand shifts vs. IPCW adjustments
        axb = axs[1]
        batches = ['May', 'June', 'April']
        eb = est.loc[batches]
        y = np.arange(len(batches), dtype=float)
        bar_h = 0.145
        series = [
            ('rmtl1_minus_net', r'$[H_0-\mathrm{RMTL}_1(H_0)] -$ net RMST', '#C77C2B', -2.0),
            ('oper_minus_net', r'Operating time $-$ net RMST', '#B4474E', -1.0),
            ('crossfit_jeffreys_minus_naive', r'Cross-fitted Jeffreys-prior $-$ naive KM', '#7761A8', 0.0),
            ('crossfit_rho0_minus_naive', r'Cross-fitted $\rho=0$ $-$ naive KM', '#2B2B2B', 1.0),
            ('insample_rho0_minus_naive', r'In-sample $\rho=0$ $-$ naive KM', '#4F8C67', 2.0),
        ]
        for col_name, lab, col, shift in series:
            vals = eb[col_name].to_numpy(float)
            axb.barh(y + shift * bar_h, vals, height=bar_h * 0.90, color=col, alpha=0.88, label=lab)
        axb.plot([0, 0], [-0.55, len(batches) - 0.45], **ZERO_LINE_KW)  # stops below the legend
        axb.set_yticks(y, ['May 2017\n($H_0=842$)', 'June 2017\n($H_0=481$)', 'April 2018\n($H_0=964.5$)'])
        axb.set_ylim(len(batches) - 0.45, -1.65)
        axb.set_xlim(-104, 52)
        axb.set_xticks([-100, -75, -50, -25, 0, 25, 50])
        axb.set_xlabel('Shift in restricted lifetime summary (cycles)')
        _title(axb, 'B', 'Estimand shifts vs. IPCW adjustments', fontsize=7.5)
        axb.legend(loc='upper left', fontsize=6.1, handletextpad=0.35, labelspacing=0.20,
                   bbox_to_anchor=(0.0, 1.00))

        fig.savefig(out_path, **SAVE_KW)
    return out_path, fig


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build manuscript PDF figures (Figures 1-5) in one step.')
    parser.add_argument('--figs', type=int, nargs='+', choices=[1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5],
                        help='Figure numbers to generate (default: 1 2 3 4 5).')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'figure_source_data',
                        help='folder with the source files (default: figure_source_data)')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'figures',
                        help='folder for the PDFs (default: figures)')
    return parser.parse_args(argv)


BUILDERS = {1: build_figure1, 2: build_figure2, 3: build_figure3, 4: build_figure4, 5: build_figure5}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir, out_dir = args.data_dir.resolve(), args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    for fig_num in dict.fromkeys(args.figs):
        path, fig = BUILDERS[fig_num](data_dir, out_dir)
        plt.close(fig)
        built.append(path)
    names = ', '.join(p.name for p in built)
    print(f'Built {len(built)} figure(s) in {out_dir}: {names}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
