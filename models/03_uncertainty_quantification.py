"""
Uncertainty Quantification for Compressor Degradation Prediction
Methods: Monte-Carlo dropout, quantile regression, split-conformal prediction and bootstrap ensemble.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
import tensorflow as tf
from tensorflow import keras
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings, set_global_seed, load_clean_features

FEATURES_PATH = settings.path("CC_FEATURES_PATH")
TARGET = settings.str("CC_TARGET_COLUMN")
RS = settings.int("CC_RANDOM_STATE")


def load_features():
    """Clean feature table (Unnamed and target-derived columns removed) plus the target column."""
    X, y, _ = load_clean_features(FEATURES_PATH)
    return pd.concat([X, y.rename(TARGET)], axis=1)


class BayesianNeuralNetwork:
    """
    Bayesian Neural Network with uncertainty quantification via dropout
    """

    def __init__(self, input_dim, hidden_layers=(64, 32), dropout_rate=0.2, n_samples=100):
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.n_samples = n_samples
        self.model = None
        self.scaler = StandardScaler()

    def build_model(self):
        """Build Bayesian NN using MC Dropout for uncertainty"""
        inputs = keras.layers.Input(shape=(self.input_dim,))

        x = inputs
        for units in self.hidden_layers:
            x = keras.layers.Dense(units, activation='relu')(x)
            # Dropout active during training AND inference
            x = keras.layers.Dropout(self.dropout_rate)(x, training=True)

        outputs = keras.layers.Dense(1)(x)

        self.model = keras.Model(inputs, outputs)
        self.model.compile(
            optimizer=keras.optimizers.Adam(0.001),
            loss='mse',
            metrics=['mae']
        )

    def train(self, X, y, epochs=100, batch_size=32, validation_split=0.2):
        """Train the Bayesian NN"""
        X_scaled = self.scaler.fit_transform(X)

        if self.model is None:
            self.input_dim = X_scaled.shape[1]
            self.build_model()

        history = self.model.fit(
            X_scaled, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(patience=10)
            ]
        )

        return history

    def predict_with_uncertainty(self, X):
        """Predict with uncertainty using Monte Carlo dropout"""
        X_scaled = self.scaler.transform(X)

        # Multiple forward passes with dropout
        predictions = []
        for _ in range(self.n_samples):
            pred = self.model(X_scaled, training=True)  # Keep dropout active
            predictions.append(pred.numpy().flatten())

        predictions = np.array(predictions)

        # Calculate mean and uncertainty
        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)

        # Calculate confidence intervals
        lower_bound = np.percentile(predictions, 2.5, axis=0)
        upper_bound = np.percentile(predictions, 97.5, axis=0)

        return {
            'mean': mean_pred,
            'std': std_pred,
            'lower_95': lower_bound,
            'upper_95': upper_bound,
            'samples': predictions
        }


class QuantileRegressionUQ:
    """
    Uncertainty Quantification using Quantile Regression
    """

    def __init__(self, quantiles=(0.025, 0.25, 0.5, 0.75, 0.975)):
        self.quantiles = quantiles
        self.models = {}
        self.scaler = StandardScaler()

    def train(self, X, y):
        """Train quantile regression models"""
        X_scaled = self.scaler.fit_transform(X)

        for q in self.quantiles:
            print(f"  Training quantile {q:.3f}...")
            model = QuantileRegressor(
                quantile=q,
                alpha=0.01,
                solver='highs'
            )
            model.fit(X_scaled, y)
            self.models[q] = model

    def predict_with_uncertainty(self, X):
        """Predict with quantile-based uncertainty"""
        X_scaled = self.scaler.transform(X)

        predictions = {}
        for q, model in self.models.items():
            predictions[f'q{int(q*100)}'] = model.predict(X_scaled)

        return {
            'median': predictions['q50'],
            'lower_95': predictions['q2'],
            'upper_95': predictions['q97'],
            'lower_50': predictions['q25'],
            'upper_50': predictions['q75'],
            'quantiles': predictions
        }


class ConformalPrediction:
    """
    Conformal Prediction for distribution-free uncertainty quantification
    """

    def __init__(self, base_model, alpha=0.1):
        self.base_model = base_model
        self.alpha = alpha  # Significance level (1-alpha confidence)
        self.calibration_scores = None
        self.scaler = StandardScaler()

    def train(self, X_train, y_train):
        """Fit scaler and base model on the proper training set only."""
        self.base_model.fit(self.scaler.fit_transform(X_train), y_train)

    def calibrate(self, X_cal, y_cal):
        """Absolute-residual nonconformity scores on the held-out calibration set.

        The base model must already be fitted by :meth:`train` on data disjoint from
        ``(X_cal, y_cal)``; otherwise the split-conformal coverage guarantee does not hold.
        """
        if not hasattr(self.scaler, "mean_"):
            raise RuntimeError("ConformalPrediction.train() must be called before calibrate().")
        y_pred = self.base_model.predict(self.scaler.transform(X_cal))
        self.calibration_scores = np.abs(np.asarray(y_cal) - y_pred)

    def predict_with_uncertainty(self, X):
        """Predict with conformal intervals"""
        X_scaled = self.scaler.transform(X)

        y_pred = self.base_model.predict(X_scaled)

        # Calculate prediction interval width
        n = len(self.calibration_scores)
        k = int(np.ceil((1 - self.alpha) * (n + 1)))
        if k > n:
            k = n

        # Get the k-th smallest score
        sorted_scores = np.sort(self.calibration_scores)
        interval_width = sorted_scores[k-1] if k > 0 else sorted_scores[-1]

        return {
            'mean': y_pred,
            'lower': y_pred - interval_width,
            'upper': y_pred + interval_width,
            'interval_width': interval_width,
            'confidence': 1 - self.alpha
        }


class EnsembleUncertainty:
    """
    Uncertainty quantification through model ensemble
    """

    def __init__(self, n_models=10, seed=RS):
        self.n_models = n_models
        self.seed = seed
        self.models = []
        self.scaler = StandardScaler()

    def create_diverse_models(self):
        """Create diverse ensemble of models"""
        from sklearn.linear_model import Ridge, Lasso, ElasticNet
        from sklearn.svm import SVR
        from sklearn.tree import DecisionTreeRegressor

        base_models = [
            Ridge(alpha=0.1),
            Ridge(alpha=1.0),
            Lasso(alpha=0.01),
            ElasticNet(alpha=0.01),
            RandomForestRegressor(n_estimators=50, max_depth=10, random_state=self.seed),
            RandomForestRegressor(n_estimators=100, max_depth=None, random_state=self.seed),
            GradientBoostingRegressor(n_estimators=50, random_state=self.seed),
            GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, random_state=self.seed),
            SVR(kernel='rbf', C=1.0),
            DecisionTreeRegressor(max_depth=10, random_state=self.seed)
        ]

        return base_models[:self.n_models]

    def train(self, X, y, rng=None):
        """Train each member on a bootstrap resample drawn from ``rng`` (seeded by default)."""
        rng = np.random.default_rng(self.seed) if rng is None else rng
        X_scaled = self.scaler.fit_transform(X)
        y = np.asarray(y)
        base_models = self.create_diverse_models()

        self.models = []
        for base_model in base_models:
            indices = rng.choice(len(X_scaled), size=len(X_scaled), replace=True)
            X_boot = X_scaled[indices]
            y_boot = y[indices]

            base_model.fit(X_boot, y_boot)
            self.models.append(base_model)

    def predict_with_uncertainty(self, X):
        """Predict with ensemble-based uncertainty"""
        X_scaled = self.scaler.transform(X)

        predictions = []
        for model in self.models:
            pred = model.predict(X_scaled)
            predictions.append(pred)

        predictions = np.array(predictions)

        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)

        # Confidence intervals
        lower_95 = np.percentile(predictions, 2.5, axis=0)
        upper_95 = np.percentile(predictions, 97.5, axis=0)

        return {
            'mean': mean_pred,
            'std': std_pred,
            'lower_95': lower_95,
            'upper_95': upper_95,
            'predictions': predictions
        }


class UncertaintyQuantificationSystem:
    """
    Complete system combining multiple UQ methods
    """

    def __init__(self):
        self.methods = {}
        self.results = {}

    def add_method(self, name, method):
        """Add UQ method to system"""
        self.methods[name] = method

    def train_all(self, X_train, y_train, X_cal=None, y_cal=None):
        """Train all UQ methods"""
        print("Training Uncertainty Quantification Methods:")

        for name, method in self.methods.items():
            print(f"\nTraining {name}...")

            if isinstance(method, ConformalPrediction):
                if X_cal is None:
                    raise ValueError("Conformal prediction requires a held-out calibration set.")
                method.train(X_train, y_train)
                method.calibrate(X_cal, y_cal)
            else:
                method.train(X_train, y_train)

    def evaluate_all(self, X_test, y_test):
        """Evaluate all UQ methods"""
        print("\nEvaluating Uncertainty Quantification Methods:")

        results = {}
        for name, method in self.methods.items():
            print(f"\n{name} Method:")

            uq_results = method.predict_with_uncertainty(X_test)

            mean_pred = uq_results.get('mean', uq_results.get('median'))

            r2 = r2_score(y_test, mean_pred)
            mae = mean_absolute_error(y_test, mean_pred)

            # Uncertainty quality metrics
            if 'lower_95' in uq_results and 'upper_95' in uq_results:
                # Coverage: percentage of true values within prediction interval
                coverage = np.mean((y_test >= uq_results['lower_95']) &
                                 (y_test <= uq_results['upper_95']))

                # Interval width
                interval_width = np.mean(uq_results['upper_95'] - uq_results['lower_95'])
            else:
                coverage = None
                interval_width = None

            # Calibration error (if std available)
            if 'std' in uq_results:
                # Normalized calibration error
                z_scores = (y_test - mean_pred) / (uq_results['std'] + 1e-8)
                calibration_error = np.abs(np.std(z_scores) - 1.0)
            else:
                calibration_error = None

            results[name] = {
                'r2': r2,
                'mae': mae,
                'coverage_95': coverage,
                'interval_width': interval_width,
                'calibration_error': calibration_error,
                'predictions': uq_results
            }

            print(f"  R² Score: {r2:.4f}")
            print(f"  MAE: {mae:.4f}")
            if coverage is not None:
                print(f"  95% Coverage: {coverage:.2%}")
                print(f"  Avg Interval Width: {interval_width:.4f}")
            if calibration_error is not None:
                print(f"  Calibration Error: {calibration_error:.4f}")

        self.results = results
        return results

    def plot_uncertainty_bands(self, X_test, y_test, method_name='Bayesian'):
        """Visualize uncertainty bands (text-based)"""
        if method_name not in self.results:
            print(f"Method {method_name} not found")
            return

        pred_results = self.results[method_name]['predictions']
        mean_pred = pred_results.get('mean', pred_results.get('median'))

        print(f"\n{method_name} Uncertainty Visualization (first 10 samples):")
        print("-" * 60)

        for i in range(min(10, len(y_test))):
            true_val = y_test[i]
            pred_val = mean_pred[i]

            if 'lower_95' in pred_results:
                lower = pred_results['lower_95'][i]
                upper = pred_results['upper_95'][i]

                in_interval = "Y" if lower <= true_val <= upper else "N"
                print(f"Sample {i+1}: True={true_val:.3f}, Pred={pred_val:.3f} "
                      f"[{lower:.3f}, {upper:.3f}] {in_interval}")


def demonstrate_uncertainty_quantification():
    """Train and compare the UQ methods on a 70/15/15 train/calibration/test split."""
    set_global_seed(RS)
    df = load_features()

    X = df.drop(TARGET, axis=1)
    y = df[TARGET].values

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=RS)
    X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=RS)

    uq_system = UncertaintyQuantificationSystem()

    uq_system.add_method('Bayesian_Dropout', BayesianNeuralNetwork(input_dim=X.shape[1]))
    uq_system.add_method('Quantile', QuantileRegressionUQ())
    uq_system.add_method('Ensemble', EnsembleUncertainty(n_models=10))
    uq_system.add_method('Conformal', ConformalPrediction(RandomForestRegressor(n_estimators=100, random_state=RS)))

    uq_system.train_all(X_train, y_train, X_cal, y_cal)

    results = uq_system.evaluate_all(X_test, y_test)

    best_method = max(results.keys(), key=lambda k: results[k]['r2'])
    print(f"\nBest performing method: {best_method}")
    uq_system.plot_uncertainty_bands(X_test, y_test, best_method)

    print("\nUncertainty quantification summary")
    print(f"{'Method':<20} {'R²':<10} {'Coverage':<12} {'Interval Width':<15} {'Calibration':<12}")
    print("-"*80)

    for method, res in results.items():
        coverage_str = f"{res['coverage_95']:.2%}" if res['coverage_95'] else "N/A"
        width_str = f"{res['interval_width']:.4f}" if res['interval_width'] else "N/A"
        calib_str = f"{res['calibration_error']:.4f}" if res['calibration_error'] else "N/A"

        print(f"{method:<20} {res['r2']:<10.4f} {coverage_str:<12} {width_str:<15} {calib_str:<12}")

    return uq_system


if __name__ == "__main__":
    demonstrate_uncertainty_quantification()
