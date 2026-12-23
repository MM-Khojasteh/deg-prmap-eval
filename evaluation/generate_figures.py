"""
Publication figures (300 DPI) built from the CSV/JSON outputs in results/.

    fig6_distribution_shift.png          split_distribution_histograms.csv, split_distribution_audit.csv
    fig8_advanced_model_comparison.png   range_constrained_nn_predictions.csv, uq_predictions_random.csv
    fig9_transformer_temporal.png        transformer_temporal_predictions.csv, transformer_temporal_results.csv
    fig10_range_sensitivity_and_mc.png   range_constrained_nn_sensitivity.csv, mc_sensor_noise_propagation.csv
    fig11_feature_impact.png             feature table (target trajectory), benchmark_clean_summary.csv
    fig_uq_coverage_width.png            uq_methods_comparison.csv
    fig_decision_timeline.png            decision_timeline_temporal.csv, decision_rules_and_envelope.csv

Run after src/run_benchmark.py, evaluation/analysis_5_pinn_sensitivity_pytorch.py,
evaluation/transformer_temporal.py and evaluation/uq_robustness_suite.py.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RESULTS_DIR, load_clean_features, results_dir, settings

FIG = results_dir('figures')
TARGET = settings.str("CC_TARGET_COLUMN")
ANCHOR = settings.str("CC_TIME_ANCHOR_FEATURE")
LO, HI = settings.float("CC_DEG_LOWER_BOUND"), settings.float("CC_DEG_UPPER_BOUND")
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def read(name):
    path = RESULTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the script that produces it (see README).")
    return pd.read_csv(path) if path.suffix == '.csv' else json.loads(path.read_text())


def fig6():
    hist, audit = read('split_distribution_histograms.csv'), read('split_distribution_audit.csv').set_index('Subset')
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, panel, sub, color in zip(
        axes.ravel(), 'abcd', ['Temporal_train', 'Temporal_test', 'Random_train', 'Random_test'],
        ['tab:blue', 'tab:red', 'tab:blue', 'tab:red']
    ):
        h = hist[hist.Subset == sub]
        ax.bar(h.bin_left, h['count'], width=h.bin_right - h.bin_left, align='edge', color=color, alpha=0.75, edgecolor='k', lw=0.3)
        a = audit.loc[sub]
        mean_label = f"{a['mean']:.3f}"
        ax.set_title(f"({panel}) {sub.replace('_', ' ')} (n={int(a.n)}): mean {mean_label} ± {a['std']:.3f}")
        ax.set_ylabel('Count')
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel(TARGET)
    fig.suptitle('Target distribution under temporal and random 85/15 splits')
    fig.savefig(FIG / 'fig6_distribution_shift.png')
    plt.close(fig)


def fig8():
    nn = read('range_constrained_nn_predictions.csv')
    q = read('uq_predictions_random.csv').merge(nn[['Index', 'y_pred_w0.1']], on='Index').sort_values('y_true')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    lim = [min(q.y_true.min(), q['median'].min()) - 0.05, max(q.y_true.max(), q['median'].max()) + 0.05]
    ax = axes[0]
    ax.scatter(q.y_true, q['y_pred_w0.1'], s=12, alpha=0.7, label='Range-Constrained NN (w = 0.1)')
    ax.scatter(q.y_true, q['median'], s=12, alpha=0.7, marker='s', label='Quantile GBR (median)')
    ax.plot(lim, lim, 'k--', lw=1)
    ax.set(xlabel=f'True {TARGET}', ylabel=f'Predicted {TARGET}', title='Random 85/15 test set', xlim=lim, ylim=lim)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axes[1]
    x = np.arange(len(q))
    ax.fill_between(x, q.lower, q.upper, color='tab:orange', alpha=0.3, label='95% Prediction Interval (quantile GBR)')
    ax.plot(x, q['median'], color='tab:orange', lw=1, label='Quantile GBR (median)')
    ax.plot(x, q['y_pred_w0.1'], color='tab:blue', lw=1, label='Range-Constrained NN')
    ax.plot(x, q.y_true, 'k.', ms=3, label=f'True {TARGET}')
    ax.set(xlabel='Test samples (sorted by true value)', ylabel=TARGET, title='Predictions with 95% Prediction Interval')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.savefig(FIG / 'fig8_advanced_model_comparison.png')
    plt.close(fig)


def fig9():
    p, r = read('transformer_temporal_predictions.csv'), read('transformer_temporal_results.csv')
    t = r[r.Analysis == 'temporal'].copy()
    t['label'] = t.Model + '\n' + t.FeatureSet
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.2), gridspec_kw={'width_ratios': [1, 1, 1.3]})
    ax = axes[0]
    ax.plot(p.Index, p.y_true, 'k-', lw=1.5, label='Observed')
    for col, lab in [('y_pred_reduced9', 'Transformer (Reduced_9)'), ('y_pred_physical8', 'Transformer (Physical_8)'),
                     ('y_pred_ridge', 'Ridge (Physical_8)'), ('y_pred_elasticnet', 'ElasticNet (Physical_8)')]:
        ax.plot(p.Index, p[col], lw=1, label=lab)
    ax.set(xlabel='Chronological sample index', ylabel=TARGET, title=f'Chronological holdout (n={len(p)})')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax = axes[1]
    x = np.arange(len(t))
    ax.bar(x - 0.2, t.MAE, 0.4, label='MAE')
    ax.bar(x + 0.2, t.R2, 0.4, label='R²')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(x, t.label, fontsize=6, rotation=45, ha='right')
    ax.set_title('Temporal 85/15 accuracy'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')
    ax = axes[2]
    ax.bar(x, t.train_time_s, color='tab:gray')
    ax.set_yscale('log')
    ax.set_ylim(top=3 * ax.get_ylim()[1])
    ax.set_xticks(x, t.label, fontsize=6, rotation=45, ha='right')
    ax.set_ylabel('Measured training time (s, log scale)')
    for i, row in enumerate(t.itertuples()):
        txt = f"{int(row.n_params):,} params" if pd.notna(row.n_params) else ''
        if 'rss_mb' in t.columns and pd.notna(getattr(row, 'rss_mb', np.nan)):
            txt += f"\nRSS {row.rss_mb:.0f} MB"
        ax.text(i, row.train_time_s, txt, ha='center', va='bottom', fontsize=6)
    ax.set_title('Measured runtime and memory'); ax.grid(alpha=0.3, axis='y')
    fig.savefig(FIG / 'fig9_transformer_temporal.png')
    plt.close(fig)


def fig10():
    s, mc = read('range_constrained_nn_sensitivity.csv'), read('mc_sensor_noise_propagation.csv')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    w = s.Range_penalty_weight
    ax = axes[0]
    ax.errorbar(w, s.R2_mean_5seeds, yerr=s.R2_std_5seeds, fmt='o-', capsize=3, label='R² (5-seed mean ± std)')
    ax.plot(w, s.R2, 's--', label='R² (canonical seed)')
    ax2 = ax.twinx()
    ax2.plot(w, s.MAE, 'd:', color='tab:red', label='MAE (canonical seed)')
    ax2.set_ylabel('MAE', color='tab:red')
    ax.set(xlabel='Range-penalty weight', ylabel='R²', title='(a) Range-penalty sensitivity')
    ax.legend(fontsize=7, loc='lower left'); ax.grid(alpha=0.3)
    ax = axes[1]
    bars = ax.bar(w.astype(str), s.Violation_pct, color='tab:blue')
    ax.set_ylim(0, 5)
    ax.bar_label(bars, fmt='%.1f%%', padding=3)
    ax.set(xlabel='Range-penalty weight', ylabel=f'Predictions outside [{LO}, {HI}] (%)', title='(b) Out-of-range violations')
    ax.grid(alpha=0.3, axis='y')
    ax = axes[2]
    ax.errorbar(mc.Noise_pct, mc.R2_mean, yerr=mc.R2_std, fmt='o-', capsize=3, label='R² ± 1 std')
    ax.set(xlabel='Sensor noise level (%)', ylabel='R²', title=f'(c) Monte Carlo propagation (M={int(mc.M.iloc[0])})')
    ax2 = ax.twinx()
    ax2.plot(mc.Noise_pct, mc.Sigma_prop_mean, 's--', color='tab:green', label='σ_prop')
    ax2.set_ylabel('Mean propagated σ', color='tab:green')
    ax.legend(fontsize=7, loc='lower left'); ax.grid(alpha=0.3)
    fig.savefig(FIG / 'fig10_range_sensitivity_and_mc.png')
    plt.close(fig)


def fig11():
    X, y, _ = load_clean_features()
    b = read('benchmark_clean_summary.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    x = X[ANCHOR] if ANCHOR in X.columns else np.arange(len(y))
    ax.plot(x, y, lw=0.8)
    ax.set(xlabel=ANCHOR if ANCHOR in X.columns else 'Sample index', ylabel=TARGET, title=f'{TARGET} trajectory (n={len(y)})')
    ax.grid(alpha=0.3)
    ax = axes[1]
    best = b.loc[b.groupby(['FeatureSet', 'Split']).R2.idxmax()]
    piv = best.pivot(index='FeatureSet', columns='Split', values='R2')
    piv.plot(kind='bar', ax=ax, rot=0)
    ax.axhline(0, color='k', lw=0.8)
    ax.set(ylabel='Best test R² across models', title='Feature-set ablation by protocol')
    ax.grid(alpha=0.3, axis='y')
    fig.savefig(FIG / 'fig11_feature_impact.png')
    plt.close(fig)


def fig_uq():
    u = read('uq_methods_comparison.csv')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col, title in zip(axes, ['PICP_95_pct', 'MPIW_95', 'Winkler_S005'],
                              ['Coverage (PICP, %)', 'Mean interval width (MPIW)', 'Winkler score (α = 0.05)']):
        piv = u.pivot(index='Method', columns='Split', values=col)
        piv.plot(kind='bar', ax=ax, rot=30)
        if col == 'PICP_95_pct':
            ax.axhline(95, color='red', ls='--', lw=1, label='Nominal 95%')
        ax.set_title(title); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=7)
        ax.tick_params(axis='x', labelsize=7)
    fig.savefig(FIG / 'fig_uq_coverage_width.png')
    plt.close(fig)


def fig_decision():
    t = read('decision_timeline_temporal.csv')
    d = read('decision_rules_and_envelope.csv').set_index('Split').loc['temporal_85_15']
    colors = {'Normal': 'tab:green', 'Warning': 'tab:orange', 'LowConf': 'tab:purple'}
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(t.Index, t.lower, t.upper, color='gray', alpha=0.25, label='95% Prediction Interval')
    ax.plot(t.Index, t.y_true, 'k-', lw=1, label=f'True {TARGET}')
    for state, c in colors.items():
        m = t.State == state
        ax.scatter(t.Index[m], t['median'][m], s=12, color=c, label=f'{state} ({m.mean() * 100:.1f}%)', zorder=3)
    ax.axhline(d.tau_deg, color='tab:red', ls='--', lw=1, label=f'τ_deg = {d.tau_deg}')
    ax.set(xlabel='Chronological sample index', ylabel=TARGET,
           title=f'Risk-based alarm timeline (temporal holdout, τ_width = {d.tau_width})')
    ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3)
    fig.savefig(FIG / 'fig_decision_timeline.png')
    plt.close(fig)


def main():
    for f in (fig6, fig8, fig9, fig10, fig11, fig_uq, fig_decision):
        f()
        print(f"  {f.__name__} done")
    print(f"Figures written to {FIG}")


if __name__ == '__main__':
    main()
