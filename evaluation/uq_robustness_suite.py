"""
Uncertainty quantification and robustness suite (Tables 3 and 9, Figures 6, 7c, 9 and 10).

Sections
  1. Leakage and distribution audit of the configured feature table.
  2. Benchmark on All_clean / Physical_8 / Reduced_9 under random and temporal 85/15 splits.
  3. Five UQ methods under random, temporal and 5-fold blocked splits; epistemic dispersion shift.
  4. Monte Carlo sensor-noise propagation (raw sensors perturbed, derived features recomputed).
  5. Three-tier alarm rule on the quantile-GBR interval and an operating-envelope audit.

Usage:
    python evaluation/uq_robustness_suite.py [--mc-runs 1000] [--tau-deg 2.20] [--tau-width 0.65]
                                             [--audit-table PATH]

All outputs are written to results/. Point estimates and intervals are computed from the
configured data; no stored metric values are used.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (clean_feature_frame, feature_groups, load_clean_features, results_dir,
                    sensor_table_path, set_global_seed, settings)

TARGET = settings.str("CC_TARGET_COLUMN")
TEST_SIZE = settings.float("CC_TEST_SIZE")
RS = settings.int("CC_RANDOM_STATE")
DEG_LO, DEG_HI = settings.float("CC_DEG_LOWER_BOUND"), settings.float("CC_DEG_UPPER_BOUND")
ALPHA = 0.05
NOISE_LEVELS = [0.0, 0.005, 0.010, 0.015, 0.020]
KELVIN_PER_PCT = 1.0          # 1 % pressure/flow/speed noise <-> 1.0 K temperature noise (std)
Z_VALUES = [0.85, 0.88, 0.90, 0.93, 0.95, 1.00]
OEM_NT_RPM = (3500.0, 5250.0)
OEM_PR = (1.10, 1.75)
OUT = results_dir()


# --------------------------------------------------------------------------- helpers
def protocol_indices(n):
    n_test = int(round(TEST_SIZE * n))
    idx = np.arange(n)
    tr_r, te_r = train_test_split(idx, test_size=n_test, random_state=RS, shuffle=True)
    return {'random_85_15': (np.sort(tr_r), np.sort(te_r)),
            'temporal_85_15': (idx[:-n_test], idx[-n_test:])}


def interval_metrics(y, point, lo, hi, crossing_pct=0.0):
    y, point, lo, hi = map(np.asarray, (y, point, lo, hi))
    inside = (y >= lo) & (y <= hi)
    winkler = (hi - lo) + (2 / ALPHA) * (lo - y) * (y < lo) + (2 / ALPHA) * (y - hi) * (y > hi)
    picp = inside.mean() * 100
    return {'R2': r2_score(y, point), 'MAE': mean_absolute_error(y, point),
            'PICP_95_pct': picp, 'MPIW_95': float(np.mean(hi - lo)),
            'Winkler_S005': float(np.mean(winkler)), 'Calib_Error_pct_pt': abs(picp - 95.0),
            'Crossing_pct': crossing_pct}


def scaled(Xtr, Xte):
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


# --------------------------------------------------------------------------- UQ methods
def gbr_quantile(Xtr, ytr, Xte):
    qs = []
    for q in (0.025, 0.5, 0.975):
        m = GradientBoostingRegressor(loss='quantile', alpha=q, n_estimators=150, max_depth=3, random_state=RS)
        qs.append(m.fit(Xtr, ytr).predict(Xte))
    q = np.vstack(qs)
    crossing = float(np.mean(np.any(np.diff(q, axis=0) < 0, axis=0)) * 100)
    lo, med, hi = np.sort(q, axis=0)  # monotone rearrangement before scoring
    return med, lo, hi, crossing


def ensemble_members(n):
    base = [Ridge(alpha=0.1),
            RandomForestRegressor(n_estimators=150, max_depth=8, random_state=RS),
            GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=RS)]
    if n == 4:
        base.insert(1, ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000))
    return base


def ensemble_predictions(Xtr, ytr, Xte, n):
    return np.vstack([clone(m).fit(Xtr, ytr).predict(Xte) for m in ensemble_members(n)])


def split_conformal_gbr(Xtr, ytr, Xte, chronological):
    """75/25 proper-train/calibration split (chronological or random), absolute-residual scores."""
    n_cal = int(round(0.25 * len(ytr)))
    if chronological:
        fit_i, cal_i = np.arange(len(ytr) - n_cal), np.arange(len(ytr) - n_cal, len(ytr))
    else:
        fit_i, cal_i = train_test_split(np.arange(len(ytr)), test_size=n_cal, random_state=RS)
    m = GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=RS).fit(Xtr[fit_i], ytr[fit_i])
    scores = np.sort(np.abs(ytr[cal_i] - m.predict(Xtr[cal_i])))
    k = min(int(np.ceil((1 - ALPHA) * (len(scores) + 1))), len(scores))
    q = scores[k - 1]
    p = m.predict(Xte)
    return p, p - q, p + q


def mc_dropout_nn(Xtr, ytr, Xte, chronological, T=100, epochs=300, patience=25):
    """PyTorch MLP [64, 32], dropout 0.2 kept active at inference (T passes).

    Interval: mean ± 1.96 * sqrt(var_MC + var_resid), var_resid from validation residuals.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    set_global_seed(RS)
    n_val = int(round(0.15 * len(ytr)))
    if chronological:
        fit_i, val_i = np.arange(len(ytr) - n_val), np.arange(len(ytr) - n_val, len(ytr))
    else:
        fit_i, val_i = train_test_split(np.arange(len(ytr)), test_size=n_val, random_state=RS)
    t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32))
    y_mu, y_sd = ytr[fit_i].mean(), ytr[fit_i].std()
    Xf, yf, Xv, yv = t(Xtr[fit_i]), t((ytr[fit_i] - y_mu) / y_sd)[:, None], t(Xtr[val_i]), t((ytr[val_i] - y_mu) / y_sd)[:, None]
    torch.manual_seed(RS)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(Xf, yf), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(RS))
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.mse_loss(net(xb), yb).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xv), yv).item()
        if v < best:
            best, state, wait = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)

    def mc(X):
        net.train()  # dropout active
        with torch.no_grad():
            return np.stack([net(t(X)).squeeze(1).numpy() for _ in range(T)]) * y_sd + y_mu

    resid_var = np.var(ytr[val_i] - mc(Xtr[val_i]).mean(axis=0))
    s = mc(Xte)
    mu, sd = s.mean(axis=0), np.sqrt(s.var(axis=0) + resid_var)
    return mu, mu - 1.96 * sd, mu + 1.96 * sd


def run_uq_methods(Xtr, ytr, Xte, yte, chronological, include_nn=True):
    Xtr_s, Xte_s = scaled(Xtr, Xte)
    rows, extra = {}, {}
    med, lo, hi, cross = gbr_quantile(Xtr_s, ytr, Xte_s)
    rows['GBR_quantile'] = interval_metrics(yte, med, lo, hi, cross)
    extra['GBR_quantile'] = (med, lo, hi)
    P3 = ensemble_predictions(Xtr_s, ytr, Xte_s, 3)
    mu3, sd3 = P3.mean(0), P3.std(0)
    rows['Ensemble_3_Gaussian'] = interval_metrics(yte, mu3, mu3 - 1.96 * sd3, mu3 + 1.96 * sd3)
    extra['Ensemble_3_Gaussian'] = (mu3, sd3)
    P4 = ensemble_predictions(Xtr_s, ytr, Xte_s, 4)
    rows['Ensemble_4_Percentile'] = interval_metrics(yte, P4.mean(0), np.percentile(P4, 2.5, 0), np.percentile(P4, 97.5, 0))
    p, l, h = split_conformal_gbr(Xtr_s, ytr, Xte_s, chronological)
    rows['Split_Conformal_GBR'] = interval_metrics(yte, p, l, h)
    if include_nn:
        p, l, h = mc_dropout_nn(Xtr_s, ytr, Xte_s, chronological)
        rows['MC_Dropout_NN'] = interval_metrics(yte, p, l, h)
    return rows, extra


# --------------------------------------------------------------------------- MC propagation
def recompute_derived(F, S, cols):
    """Overwrite columns of F that are analytic functions of sensor table S. Returns recomputed names."""
    done = []
    t = S['time_normalized'] if 'time_normalized' in S else None
    der = {}
    if {'Ps', 'Pd'} <= set(S):
        der['PR'] = S['Pd'] / (S['Ps'] + 0.001)
        der['pressure_rise'] = S['Pd'] - S['Ps']
    for c in ('Ps', 'Pd', 'Ts', 'Td', 'Nt', 'Q'):
        if c in S:
            der[c] = S[c]
    if {'Ts', 'Td'} <= set(S):
        der['temp_rise'] = S['Td'] - S['Ts']
    if {'Q', 'Nt'} <= set(S):
        der['flow_coefficient'] = S['Q'] / (S['Nt'] + 1)
    if 'Q' in S and 'pressure_rise' in der:
        der['power_proxy'] = S['Q'] * der['pressure_rise']
    if t is not None:
        if 'PR' in der:
            pr = der['PR']
            der.update({'time_x_PR': t * pr, 'time_squared_x_PR': t ** 2 * pr, 'time_x_PR_squared': t * pr ** 2,
                        'cumulative_PR_stress': pr.expanding().mean() * t,
                        'cumulative_PR_variance': pr.expanding().std() * t})
        if 'Nt' in S:
            der.update({'time_x_speed': t * S['Nt'] / 1000, 'time_squared_x_speed': t ** 2 * S['Nt'] / 1000})
        if 'Q' in S:
            der.update({'time_x_flow': t * S['Q'], 'time_squared_x_flow': t ** 2 * S['Q']})
    for base in ('PR', 'Nt', 'Q'):
        if base in der:
            s = der[base]
            der.update({f'{base}_lag1': s.shift(1), f'{base}_lag2': s.shift(2), f'{base}_lag5': s.shift(5),
                        f'{base}_diff': s.diff(), f'{base}_ma5': s.rolling(5, min_periods=1).mean()})
    for c in cols:
        if c in der:
            # Rows without enough history (leading lag/expanding NaNs) keep their unperturbed value.
            F[c] = pd.Series(der[c].values, index=F.index).fillna(F[c]).values
            done.append(c)
    # eta_poly / specific_work are recomputed only if present with the inputs to evaluate them.
    return done


def mc_propagation(X, y, sensors, physical_cols, tr, te, half_width_ref, M):
    rng = np.random.default_rng(RS)
    sc = StandardScaler().fit(X.iloc[tr])
    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=RS).fit(sc.transform(X.iloc[tr]), y.iloc[tr])
    probe = X.copy()
    recomputed = recompute_derived(probe, sensors, X.columns) if sensors is not None else []
    phys_scaled = [c for c in physical_cols if c not in recomputed]
    train_sd = X.iloc[tr].std()
    rows = []
    for level in NOISE_LEVELS:
        preds = np.empty((M, len(te)))
        for m in range(M):
            F = X.copy()
            if sensors is not None and level > 0:
                S = sensors.copy()
                for c in ('Ps', 'Pd', 'Nt', 'Q'):
                    if c in S:
                        S[c] = S[c] * (1 + rng.normal(0, level, len(S)))
                for c in ('Ts', 'Td'):
                    if c in S:
                        S[c] = S[c] + rng.normal(0, KELVIN_PER_PCT * level * 100, len(S))
                recompute_derived(F, S, X.columns)
            if level > 0:
                for c in phys_scaled:
                    F[c] = F[c] + rng.normal(0, level * train_sd[c], len(F))
            preds[m] = model.predict(sc.transform(F.iloc[te]))
        r2s = np.array([r2_score(y.iloc[te], p) for p in preds])
        maes = np.array([mean_absolute_error(y.iloc[te], p) for p in preds])
        sig = preds.std(axis=0).mean()
        rows.append({'Noise_pct': level * 100, 'Temp_noise_K': KELVIN_PER_PCT * level * 100, 'M': M,
                     'R2_mean': r2s.mean(), 'R2_std': r2s.std(), 'MAE_mean': maes.mean(),
                     'Sigma_prop_mean': sig, 'Pct_of_QGBR_random_half_width': 100 * sig / half_width_ref})
    meta = {'M': M, 'noise_levels_pct': [l * 100 for l in NOISE_LEVELS], 'kelvin_per_pct': KELVIN_PER_PCT,
            'noise_model': 'multiplicative Gaussian on Ps, Pd, Nt, Q; additive Gaussian (K) on Ts, Td',
            'sensor_table_available': sensors is not None,
            'recomputed_from_sensors': recomputed,
            'perturbed_by_train_std_scaling': phys_scaled,
            'unperturbed_columns': [c for c in X.columns if c not in recomputed and c not in phys_scaled],
            'model': 'GradientBoostingRegressor(150, depth 3) on random 85/15 split',
            'reference_half_width': 'mean half-width of quantile-GBR 95% interval, random split'}
    return pd.DataFrame(rows), meta


# --------------------------------------------------------------------------- decision rule
def decision_rule(y, med, lo, hi, tau_deg, tau_width):
    W = hi - lo
    low = W > tau_width
    warn = (hi >= tau_deg) & ~low
    normal = ~warn & ~low
    high = y >= tau_deg
    return {
        'Normal_pct': normal.mean() * 100, 'Warning_pct': warn.mean() * 100, 'LowConf_pct': low.mean() * 100,
        'n_true_high': int(high.sum()),
        'True_High_Capture_pct': (warn & high).sum() / max(high.sum(), 1) * 100,
        'High_Deferred_LowConf_pct': (low & high).sum() / max(high.sum(), 1) * 100,
        'False_Alarm_pct': (warn & ~high).sum() / max((~high).sum(), 1) * 100,
    }, np.where(low, 'LowConf', np.where(warn, 'Warning', 'Normal'))


def envelope_audit(med, lo, hi, sensors_te, dy_train, temporal):
    r = {'Point_in_deg_range_pct': np.mean((med >= DEG_LO) & (med <= DEG_HI)) * 100,
         'Interval_in_deg_range_pct': np.mean((lo >= DEG_LO) & (hi <= DEG_HI)) * 100}
    if sensors_te is not None and 'Nt' in sensors_te:
        r['Nt_in_OEM_range_pct'] = np.mean(sensors_te['Nt'].between(*OEM_NT_RPM)) * 100
    if sensors_te is not None and {'Ps', 'Pd'} <= set(sensors_te):
        pr = sensors_te['Pd'] / (sensors_te['Ps'] + 0.001)
        r['PR_in_OEM_range_pct'] = np.mean(pr.between(*OEM_PR)) * 100
    if temporal:
        thr = np.quantile(np.abs(dy_train), 0.99)
        r['Step_rate_threshold'] = thr
        r['Step_rate_pass_pct'] = np.mean(np.abs(np.diff(med)) <= thr) * 100
    return r


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mc-runs', type=int, default=1000)
    ap.add_argument('--tau-deg', type=float, default=2.20)
    ap.add_argument('--tau-width', type=float, default=0.65)
    ap.add_argument('--audit-table', type=Path, default=None,
                    help='optional additional feature table to audit for leakage (read-only)')
    ap.add_argument('--skip-nn', action='store_true', help='omit MC_Dropout_NN (no PyTorch available)')
    args = ap.parse_args()
    set_global_seed(RS)

    # 1. leakage + distribution audit
    X, y, rep = load_clean_features()
    n = len(y)
    groups = feature_groups(X.columns)
    audit = {'configured_table': settings.path("CC_FEATURES_PATH").name, **rep,
             'feature_counts': {k: len(v) for k, v in groups.items()}, 'feature_sets': groups}
    if args.audit_table is not None:
        raw = pd.read_csv(args.audit_table)
        _, _, rep2 = clean_feature_frame(raw)
        audit['additional_table'] = {'file': args.audit_table.name,
                                     'n_predictors_raw': int(raw.shape[1] - 1), **rep2}
    (OUT / 'leakage_audit.json').write_text(json.dumps(audit, indent=2))

    prot = protocol_indices(n)
    dist, hist = [], []
    edges = np.histogram_bin_edges(y, bins=30)
    parts = {'Full': np.arange(n)}
    for p, (tr, te) in prot.items():
        name = 'Temporal' if p.startswith('temporal') else 'Random'
        parts[f'{name}_train'], parts[f'{name}_test'] = tr, te
    for name, ix in parts.items():
        v = y.iloc[ix]
        dist.append({'Subset': name, 'n': len(v), 'mean': v.mean(), 'std': v.std(), 'min': v.min(), 'max': v.max()})
        counts, _ = np.histogram(v, bins=edges)
        hist += [{'Subset': name, 'bin_left': edges[i], 'bin_right': edges[i + 1], 'count': int(c)} for i, c in enumerate(counts)]
    pd.DataFrame(dist).round(6).to_csv(OUT / 'split_distribution_audit.csv', index=False)
    pd.DataFrame(hist).to_csv(OUT / 'split_distribution_histograms.csv', index=False)
    print(pd.DataFrame(dist).round(4).to_string(index=False))

    # 2. clean benchmark per feature set
    bench = []
    models = {'Ridge_alpha0.1': Ridge(alpha=0.1), 'ElasticNet_alpha0.001': ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000),
              'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=RS),
              'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=RS)}
    for fs in ('All_clean', 'Physical_8', 'Reduced_9'):
        cols = groups[fs]
        if not cols:
            continue
        for p, (tr, te) in prot.items():
            naive = mean_absolute_error(y.iloc[te], np.full(len(te), y.iloc[tr].mean()))
            for mn, m in models.items():
                pipe = Pipeline([('sc', StandardScaler()), ('m', clone(m))]).fit(X.iloc[tr][cols], y.iloc[tr])
                pr = pipe.predict(X.iloc[te][cols])
                bench.append({'FeatureSet': fs, 'n_features': len(cols), 'Split': p, 'Model': mn,
                              'R2': r2_score(y.iloc[te], pr), 'MAE': mean_absolute_error(y.iloc[te], pr), 'Naive_MAE': naive})
    pd.DataFrame(bench).round(6).to_csv(OUT / 'benchmark_clean_summary.csv', index=False)

    # 3. UQ under random / temporal / blocked
    Xa, ya = X.values, y.values
    uq_rows, keep = [], {}
    for p, (tr, te) in prot.items():
        rows, extra = run_uq_methods(Xa[tr], ya[tr], Xa[te], ya[te], p.startswith('temporal'), not args.skip_nn)
        keep[p] = (tr, te, extra)
        uq_rows += [{'Split': p, 'Method': k, **v} for k, v in rows.items()]
        print(f"UQ {p}: done")
    uq = pd.DataFrame(uq_rows)
    uq.round(6).to_csv(OUT / 'uq_methods_comparison.csv', index=False)

    blk = []
    for f, (tr, te) in enumerate(KFold(5, shuffle=False).split(Xa)):
        rows, _ = run_uq_methods(Xa[tr], ya[tr], Xa[te], ya[te], True, not args.skip_nn)
        blk += [{'Fold': f + 1, 'Test_start': int(te[0]), 'Test_end': int(te[-1]), 'Method': k, **v} for k, v in rows.items()]
    blk = pd.DataFrame(blk)
    blk.round(6).to_csv(OUT / 'uq_blocked_5fold.csv', index=False)

    sd_r = keep['random_85_15'][2]['Ensemble_3_Gaussian'][1].mean()
    sd_t = keep['temporal_85_15'][2]['Ensemble_3_Gaussian'][1].mean()
    tr_r, te_r, ex_r = keep['random_85_15']
    resid_sd = np.std(ya[te_r] - ex_r['Ensemble_3_Gaussian'][0])
    shift = {'sigma_ens_random': sd_r, 'sigma_ens_temporal': sd_t,
             'growth_pct': 100 * (sd_t - sd_r) / sd_r,
             'in_distribution_residual_std': resid_sd,
             'ratio_temporal_sigma_to_residual_std': sd_t / resid_sd,
             'ensemble': 'Ridge + RandomForest + GradientBoosting (All_clean)'}
    (OUT / 'epistemic_shift_summary.json').write_text(json.dumps(shift, indent=2))

    # 4. Monte Carlo propagation
    sp = sensor_table_path()
    sensors = pd.read_csv(sp) if sp.is_file() else None
    if sensors is not None and len(sensors) != n:
        raise ValueError(f"{sp.name} has {len(sensors)} rows; feature table has {n}.")
    med, lo, hi = ex_r['GBR_quantile']
    half_ref = float(np.mean(hi - lo) / 2)
    mc, meta = mc_propagation(X, y, sensors, groups['Physical_8'], tr_r, te_r, half_ref, args.mc_runs)
    mc.round(6).to_csv(OUT / 'mc_sensor_noise_propagation.csv', index=False)
    meta['reference_half_width_value'] = half_ref
    (OUT / 'mc_propagation_metadata.json').write_text(json.dumps(meta, indent=2))
    pd.DataFrame([{'Z': z, 'Head_ideal_over_real': 1 / z, 'Ideal_gas_head_bias_pct': 100 * (1 / z - 1)} for z in Z_VALUES]) \
        .round(4).to_csv(OUT / 'ideal_vs_real_gas_bias.csv', index=False)
    print(mc.round(4).to_string(index=False))

    # 5. decision rule + envelope
    dec, timeline = [], []
    dy_train = np.diff(ya[keep['temporal_85_15'][0]])
    for p, (tr, te, extra) in keep.items():
        med, lo, hi = extra['GBR_quantile']
        r, state = decision_rule(ya[te], med, lo, hi, args.tau_deg, args.tau_width)
        env = envelope_audit(med, lo, hi, sensors.iloc[te] if sensors is not None else None, dy_train, p.startswith('temporal'))
        dec.append({'Split': p, 'tau_deg': args.tau_deg, 'tau_width': args.tau_width, **r, **env})
        if p.startswith('temporal'):
            timeline = pd.DataFrame({'Index': te, 'y_true': ya[te], 'median': med, 'lower': lo, 'upper': hi, 'State': state})
    pd.DataFrame(dec).round(4).to_csv(OUT / 'decision_rules_and_envelope.csv', index=False)
    timeline.to_csv(OUT / 'decision_timeline_temporal.csv', index=False)
    pr = keep['random_85_15']
    pd.DataFrame({'Index': pr[1], 'y_true': ya[pr[1]], 'median': pr[2]['GBR_quantile'][0],
                  'lower': pr[2]['GBR_quantile'][1], 'upper': pr[2]['GBR_quantile'][2]}).to_csv(OUT / 'uq_predictions_random.csv', index=False)
    print(uq.round(4).to_string(index=False))
    print(pd.DataFrame(dec).round(3).T.to_string())
    print(f"Outputs written to {OUT}")


if __name__ == '__main__':
    main()
