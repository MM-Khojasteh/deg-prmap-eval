"""
Transformer vs linear models under chronological evaluation (Fig. 11).

1. Temporal 85/15 split with Physical_8 and Reduced_9 inputs; Transformer with sinusoidal
   positional encoding (main) and without it (ablation), Ridge and ElasticNet baselines.
2. Random 85/15 split, point-wise Transformer (sequence length 1) on Physical_8.
3. Multi-step horizons: a gap of h rows separates the training block from the fixed test block.

Sequence construction: the target at row t is predicted from the feature window
X[t-SEQ_LEN : t] of contiguous preceding observations (features only). Test windows
are taken from the full chronological feature matrix, scaled with statistics fitted on
the training rows, so window timestamps stay physically contiguous across any gap.

Outputs (results/):
    transformer_temporal_results.csv, transformer_horizon_results.csv,
    transformer_temporal_predictions.csv (chronological holdout),
    transformer_metadata.json, transformer_temporal_analysis.png
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import tensorflow as tf
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import feature_groups, load_clean_features, results_dir, set_global_seed, settings

TEST_SIZE = settings.float("CC_TEST_SIZE")
RANDOM_STATE = settings.int("CC_RANDOM_STATE")
SEQ_LEN = settings.int("CC_SEQ_LEN")
HORIZONS = [1, 5, 10, 20, 50, 100]
OUT = results_dir()
tf.config.experimental.enable_op_determinism()


class SinusoidalPositionalEncoding(layers.Layer):
    """Adds the fixed sin/cos encoding of Vaswani et al. (2017) to a (batch, seq, d_model) tensor."""

    def call(self, x):
        seq_len, d_model = tf.shape(x)[1], x.shape[-1]
        pos = tf.cast(tf.range(seq_len)[:, None], tf.float32)
        i = tf.cast(tf.range(d_model)[None, :], tf.float32)
        angle = pos / tf.pow(10000.0, (2.0 * tf.floor(i / 2.0)) / float(d_model))
        pe = tf.where(tf.cast(tf.range(d_model) % 2, tf.bool)[None, :], tf.cos(angle), tf.sin(angle))
        return x + pe[None, :, :]


def build_transformer(seq_len, n_features, positional_encoding=True,
                      d_model=64, n_heads=4, ff_dim=128, n_layers=2):
    inputs = keras.Input(shape=(seq_len, n_features))
    x = layers.Dense(d_model)(inputs)
    if positional_encoding:
        # Without it, self-attention + global average pooling is permutation-invariant in time.
        x = SinusoidalPositionalEncoding()(x)
    for _ in range(n_layers):
        attn = layers.MultiHeadAttention(key_dim=d_model // n_heads, num_heads=n_heads, dropout=0.1)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(0.1)(attn))
        ff = layers.Dense(d_model)(layers.Dense(ff_dim, activation='relu')(x))
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(0.1)(ff))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.2)(layers.Dense(32, activation='relu')(x))
    model = keras.Model(inputs, layers.Dense(1)(x))
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss='mse', metrics=['mae'])
    return model


def windows(X_scaled, targets_idx):
    """Windows X[t-SEQ_LEN:t] for each target row t (requires t >= SEQ_LEN)."""
    return np.stack([X_scaled[t - SEQ_LEN:t] for t in targets_idx]).astype(np.float32)


def fit_transformer(Xseq, yseq, positional_encoding, epochs=150):
    set_global_seed(RANDOM_STATE)
    keras.backend.clear_session()
    model = build_transformer(Xseq.shape[1], Xseq.shape[2], positional_encoding)
    cb = [keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(patience=8, factor=0.5, verbose=0)]
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    # validation_split takes the last 15% of training windows (chronologically latest).
    model.fit(Xseq, yseq, epochs=epochs, batch_size=32, validation_split=0.15,
              shuffle=True, verbose=0, callbacks=cb)
    stats = {'train_time_s': time.perf_counter() - t0,
             'rss_increase_mb': max(0.0, (proc.memory_info().rss - rss0) / 2 ** 20),
             'rss_mb': proc.memory_info().rss / 2 ** 20,
             'n_params': int(model.count_params())}
    return model, stats


def temporal_transformer(X_feat, y, train_end, test_idx, positional_encoding):
    """Train on rows [0, train_end), predict test rows from contiguous scaled windows."""
    sc = StandardScaler().fit(X_feat[:train_end])
    Xs = sc.transform(X_feat)
    tr_targets = np.arange(SEQ_LEN, train_end)
    model, stats = fit_transformer(windows(Xs, tr_targets), y[tr_targets], positional_encoding)
    t0 = time.perf_counter()
    pred = model.predict(windows(Xs, test_idx), verbose=0).ravel()
    stats['predict_time_s'] = time.perf_counter() - t0
    return pred, stats


def linear_fit_predict(model, X_feat, y, train_end, test_idx):
    sc = StandardScaler().fit(X_feat[:train_end])
    m = model.__class__(**model.get_params()).fit(sc.transform(X_feat[:train_end]), y[:train_end])
    return m.predict(sc.transform(X_feat[test_idx]))


def score(y_true, pred, naive):
    return {'R2': r2_score(y_true, pred), 'MAE': mean_absolute_error(y_true, pred),
            'Naive_MAE': mean_absolute_error(y_true, np.full(len(y_true), naive))}


def main():
    set_global_seed(RANDOM_STATE)
    X, y_s, _ = load_clean_features()
    groups = feature_groups(X.columns)
    phys, red = groups['Physical_8'], groups['Reduced_9']
    if not phys:
        raise KeyError("None of CC_PHYSICAL_FEATURES is present in the feature table.")
    y = y_s.values.astype(np.float32)
    n = len(y)
    n_test = int(round(TEST_SIZE * n))
    test_start = n - n_test
    test_idx = np.arange(test_start, n)
    naive = y[:test_start].mean()
    print(f"Samples {n}; chronological test rows {test_start}..{n - 1} (n={n_test})")

    results, meta, preds = [], {}, {'Index': test_idx, 'y_true': y[test_idx]}
    for label, cols in [('Physical_8', phys), ('Reduced_9', red)]:
        Xf = X[cols].values.astype(np.float32)
        for pe in (True, False):
            p, st = temporal_transformer(Xf, y, test_start, test_idx, pe)
            tag = 'Transformer_PE' if pe else 'Transformer_noPE'
            results.append({'Analysis': 'temporal', 'FeatureSet': label, 'Model': tag, **score(y[test_idx], p, naive), **st})
            if pe:
                preds[f"y_pred_{label.lower().replace('_', '')}"] = p
                meta[f'{label}_PE'] = st
            print(f"  {tag:17s} [{label}] temporal R²={results[-1]['R2']:+.4f} MAE={results[-1]['MAE']:.4f}")
    Xp = X[phys].values.astype(np.float32)
    for name, mdl in [('Ridge', Ridge(alpha=0.1)), ('ElasticNet', ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000))]:
        t0 = time.perf_counter()
        p = linear_fit_predict(mdl, Xp, y, test_start, test_idx)
        results.append({'Analysis': 'temporal', 'FeatureSet': 'Physical_8', 'Model': name,
                        **score(y[test_idx], p, naive), 'train_time_s': time.perf_counter() - t0,
                        'n_params': len(phys) + 1})
        preds[f'y_pred_{name.lower()}'] = p
        print(f"  {name:17s} [Physical_8] temporal R²={results[-1]['R2']:+.4f}")

    # Random split: point-wise Transformer (sequence length 1, positional encoding irrelevant).
    tr, te = train_test_split(np.arange(n), test_size=n_test, random_state=RANDOM_STATE)
    sc = StandardScaler().fit(Xp[tr])
    model, st = fit_transformer(sc.transform(Xp[tr])[:, None, :], y[tr], positional_encoding=False)
    p = model.predict(sc.transform(Xp[te])[:, None, :], verbose=0).ravel()
    results.append({'Analysis': 'random', 'FeatureSet': 'Physical_8', 'Model': 'Transformer_pointwise',
                    **score(y[te], p, y[tr].mean()), **st})

    horizon_rows = []
    for h in HORIZONS:
        train_end = test_start - h
        if train_end < SEQ_LEN + 50:
            print(f"  Horizon {h}: insufficient training rows, skipped")
            continue
        naive_h = y[:train_end].mean()
        row = {'Horizon': h, 'Train_rows': train_end, 'Naive_MAE': mean_absolute_error(y[test_idx], np.full(n_test, naive_h))}
        for name, mdl in [('Ridge', Ridge(alpha=0.1)), ('ElasticNet', ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000))]:
            p = linear_fit_predict(mdl, Xp, y, train_end, test_idx)
            row[f'{name}_R2'], row[f'{name}_MAE'] = r2_score(y[test_idx], p), mean_absolute_error(y[test_idx], p)
        p, _ = temporal_transformer(Xp, y, train_end, test_idx, positional_encoding=True)
        row['Transformer_R2'], row['Transformer_MAE'] = r2_score(y[test_idx], p), mean_absolute_error(y[test_idx], p)
        horizon_rows.append(row)
        print(f"  Horizon {h:3d}: Ridge={row['Ridge_R2']:+.4f} EN={row['ElasticNet_R2']:+.4f} TF={row['Transformer_R2']:+.4f}")

    res = pd.DataFrame(results)
    hdf = pd.DataFrame(horizon_rows)
    res.round(6).to_csv(OUT / 'transformer_temporal_results.csv', index=False)
    hdf.round(6).to_csv(OUT / 'transformer_horizon_results.csv', index=False)
    pd.DataFrame(preds).to_csv(OUT / 'transformer_temporal_predictions.csv', index=False)
    meta.update({'seq_len': SEQ_LEN, 'n_test': int(n_test), 'test_start_index': int(test_start),
                 'positional_encoding': 'sinusoidal', 'seed': RANDOM_STATE,
                 'tensorflow_version': tf.__version__,
                 'architecture': 'Dense(64) + PE + 2x[MHA(4 heads) + FFN(128)] + GAP + Dense(32) + Dense(1)'})
    (OUT / 'transformer_metadata.json').write_text(json.dumps(meta, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for col, style, lab in [('Ridge_R2', 'o-', 'Ridge'), ('ElasticNet_R2', 's--', 'ElasticNet'), ('Transformer_R2', '^-', 'Transformer (PE)')]:
        ax.plot(hdf.Horizon, hdf[col], style, label=lab)
    ax.axhline(0, color='red', ls=':', lw=1)
    ax.set(xlabel='Gap between training and test block (rows)', ylabel='Test R²', title='R² vs horizon (Physical_8)')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(preds['Index'], preds['y_true'], 'k-', lw=1.5, label='Observed')
    for key, lab in [('y_pred_reduced9', 'Transformer (Reduced_9)'), ('y_pred_physical8', 'Transformer (Physical_8)'), ('y_pred_ridge', 'Ridge')]:
        ax.plot(preds['Index'], preds[key], lw=1, label=lab)
    ax.set(xlabel='Chronological index', ylabel='deg_prmap', title=f'Holdout predictions (n={n_test})')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axes[2]
    tmp = res[res.Analysis == 'temporal']
    ax.bar(tmp.Model + '\n' + tmp.FeatureSet, tmp.R2, color='steelblue', edgecolor='black')
    ax.axhline(0, color='red', ls=':', lw=1)
    ax.set(ylabel='Temporal R²', title='Temporal 85/15 split'); ax.tick_params(axis='x', labelsize=7, rotation=45)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(OUT / 'transformer_temporal_analysis.png', dpi=300)
    plt.close(fig)
    print(f"Transformer parameters (Physical_8, PE): {meta['Physical_8_PE']['n_params']}")
    print(f"Outputs written to {OUT}")


if __name__ == '__main__':
    main()
