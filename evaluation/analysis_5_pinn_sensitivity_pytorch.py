"""
Physics-guided range-constrained NN: sensitivity to the range-penalty weight (Table 8).

Loss = (1 - w) * MSE + w * mean(relu(L - y_hat)^2 + relu(y_hat - U)^2),
with [L, U] = [CC_DEG_LOWER_BOUND, CC_DEG_UPPER_BOUND] and w in {0.0, 0.1, 0.3, 0.5, 0.7}.

Protocol: random 85/15 split (CC_TEST_SIZE, CC_RANDOM_STATE). The training block is
split into fit/validation sets first; the StandardScaler is fitted on the fit set only.
Architecture 64-32-16 (ReLU, dropout 0.2), Adam lr=1e-3, batch 32, up to 200 epochs,
early stopping (patience 20) and ReduceLROnPlateau (patience 10, factor 0.5).

Each weight is trained with the canonical seed (CC_RANDOM_STATE) and with a 5-seed sweep
(CC_SEED_START .. +4) that varies initialisation, mini-batch order and the fit/validation split.

Outputs (results/):
    range_constrained_nn_sensitivity.csv   canonical row + mean/std over the seed sweep
    range_constrained_nn_seed_runs.csv     every (weight, seed) run
    range_constrained_nn_predictions.csv   canonical-seed test predictions per weight
    range_constrained_nn_sensitivity.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_clean_features, results_dir, set_global_seed, settings

TEST_SIZE = settings.float("CC_TEST_SIZE")
RANDOM_STATE = settings.int("CC_RANDOM_STATE")
SEED_SWEEP = list(range(settings.int("CC_SEED_START"), settings.int("CC_SEED_START") + 5))
VAL_FRACTION = settings.float("CC_VAL_FRACTION")
LOWER_BOUND = settings.float("CC_DEG_LOWER_BOUND")
UPPER_BOUND = settings.float("CC_DEG_UPPER_BOUND")
PENALTY_WEIGHTS = [0.0, 0.1, 0.3, 0.5, 0.7]
CANONICAL_WEIGHT = 0.1
OUT = results_dir()

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)


class RangeConstrainedNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x)


def range_penalty_loss(y_pred, y_true, w):
    mse = F.mse_loss(y_pred, y_true)
    penalty = (F.relu(LOWER_BOUND - y_pred) ** 2 + F.relu(y_pred - UPPER_BOUND) ** 2).mean()
    return (1.0 - w) * mse + w * penalty


def violation_pct(pred):
    return float(np.mean((pred < LOWER_BOUND) | (pred > UPPER_BOUND)) * 100)


def range_penalty(pred):
    return float(np.mean(np.maximum(0, LOWER_BOUND - pred) ** 2 + np.maximum(0, pred - UPPER_BOUND) ** 2))


def train_and_predict(X_tr, y_tr, X_te, w, seed, epochs=200, patience=20):
    """Fit/validation split -> scaler on fit set only -> seeded training -> test predictions."""
    set_global_seed(seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=VAL_FRACTION, random_state=seed)
    sc = StandardScaler().fit(X_fit)
    to_t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32))
    X_fit_t, X_val_t, X_te_t = to_t(sc.transform(X_fit)), to_t(sc.transform(X_val)), to_t(sc.transform(X_te))
    y_fit_t, y_val_t = to_t(y_fit).unsqueeze(1), to_t(y_val).unsqueeze(1)

    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X_fit_t, y_fit_t), batch_size=32, shuffle=True, generator=g)

    torch.manual_seed(seed)
    model = RangeConstrainedNN(X_fit_t.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    best_val, best_state, wait = float('inf'), None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            range_penalty_loss(model(xb), yb, w).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = range_penalty_loss(model(X_val_t), y_val_t, w).item()
        scheduler.step(val_loss)
        if val_loss < best_val:
            best_val, best_state, wait = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(X_te_t).squeeze(1).numpy()


def metrics(y_true, pred):
    return {
        'R2': r2_score(y_true, pred),
        'MAE': mean_absolute_error(y_true, pred),
        'RMSE': float(np.sqrt(np.mean((y_true - pred) ** 2))),
        'Violation_pct': violation_pct(pred),
        'Range_penalty': range_penalty(pred),
    }


def main():
    X, y, _ = load_clean_features()
    X, y = X.values.astype(np.float32), y.values.astype(np.float32)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]
    print(f"Range-constrained NN: {X.shape[1]} features, train={len(tr)}, test={len(te)}")

    runs, preds = [], {'Index': te, 'y_true': y_te}
    for w in PENALTY_WEIGHTS:
        for seed in [RANDOM_STATE] + SEED_SWEEP:
            p = train_and_predict(X_tr, y_tr, X_te, w, seed)
            m = metrics(y_te, p)
            runs.append({'Range_penalty_weight': w, 'MSE_weight': 1 - w, 'Seed': seed,
                         'Run': 'canonical' if seed == RANDOM_STATE else 'sweep', **m})
            if seed == RANDOM_STATE:
                preds[f'y_pred_w{w:.1f}'] = p
            print(f"  w={w:.1f} seed={seed:3d}  R²={m['R2']:+.4f}  MAE={m['MAE']:.4f}  viol={m['Violation_pct']:.2f}%")

    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / 'range_constrained_nn_seed_runs.csv', index=False)
    pd.DataFrame(preds).to_csv(OUT / 'range_constrained_nn_predictions.csv', index=False)

    canon = runs[runs.Run == 'canonical'].set_index('Range_penalty_weight')
    sweep = runs[runs.Run == 'sweep'].groupby('Range_penalty_weight')
    table = canon[['MSE_weight', 'R2', 'MAE', 'RMSE', 'Violation_pct', 'Range_penalty']].copy()
    for col in ['R2', 'MAE', 'RMSE', 'Violation_pct']:
        table[f'{col}_mean_5seeds'] = sweep[col].mean()
        table[f'{col}_std_5seeds'] = sweep[col].std()
    table['Canonical_seed'] = RANDOM_STATE
    table['Sweep_seeds'] = ' '.join(map(str, SEED_SWEEP))
    table['Is_reported_config'] = np.isclose(table.index, CANONICAL_WEIGHT)
    table = table.reset_index()
    table.round(6).to_csv(OUT / 'range_constrained_nn_sensitivity.csv', index=False)
    print(table[['Range_penalty_weight', 'R2', 'R2_mean_5seeds', 'R2_std_5seeds', 'MAE', 'Violation_pct']].to_string(index=False))

    labels = [f'{w:.1f}' for w in table.Range_penalty_weight]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.errorbar(labels, table.R2_mean_5seeds, yerr=table.R2_std_5seeds, fmt='o-', capsize=4, label='R² (5-seed mean ± std)')
    ax.plot(labels, table.R2, 's--', label=f'R² (seed {RANDOM_STATE})')
    ax.set_xlabel('Range-penalty weight')
    ax.set_ylabel('Test R²')
    ax.set_title('Physics-Guided Range-Constrained NN')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.bar(labels, table.Violation_pct, color='steelblue')
    ax.set_xlabel('Range-penalty weight')
    ax.set_ylabel(f'Predictions outside [{LOWER_BOUND}, {UPPER_BOUND}] (%)')
    ax.set_title('Out-of-range violations')
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(OUT / 'range_constrained_nn_sensitivity.png', dpi=300)
    plt.close(fig)
    print(f"Outputs written to {OUT}")


if __name__ == '__main__':
    main()
