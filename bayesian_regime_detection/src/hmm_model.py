"""Fit a five-state Gaussian HMM and export causal filtered regime probabilities."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "market_features.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
REGIME_NAMES = ("Risk-On", "Risk-Off", "Transitional", "Late-Cycle", "Post-Shock")
REQUIRED_FEATURES = ("NIFTY50_DailyReturn", "NIFTY50_Volatility20D")
OPTIONAL_FEATURES = ("NIFTYBANK_DailyReturn", "INDIAVIX_Close")


@dataclass
class DiagonalGaussianHMM:
    """Small diagonal-Gaussian HMM fitted by Baum-Welch (EM)."""

    n_components: int = 5
    n_iter: int = 300
    tol: float = 1e-3
    min_covar: float = 1e-4
    random_state: int = 42

    def _log_emissions(self, observations: np.ndarray) -> np.ndarray:
        differences = observations[:, None, :] - self.means_[None, :, :]
        return -0.5 * np.sum(
            np.log(2 * np.pi * self.covars_)[None, :, :]
            + differences**2 / self.covars_[None, :, :],
            axis=2,
        )

    def _expectation(
        self, observations: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        emissions = self._log_emissions(observations)
        log_start = np.log(np.maximum(self.startprob_, 1e-300))
        log_transition = np.log(np.maximum(self.transmat_, 1e-300))
        length = len(observations)

        log_alpha = np.empty((length, self.n_components))
        log_alpha[0] = log_start + emissions[0]
        for index in range(1, length):
            log_alpha[index] = emissions[index] + logsumexp(
                log_alpha[index - 1][:, None] + log_transition, axis=0
            )

        log_likelihood = float(logsumexp(log_alpha[-1]))
        log_beta = np.zeros_like(log_alpha)
        for index in range(length - 2, -1, -1):
            log_beta[index] = logsumexp(
                log_transition
                + emissions[index + 1][None, :]
                + log_beta[index + 1][None, :],
                axis=1,
            )

        gamma = np.exp(log_alpha + log_beta - log_likelihood)
        transition_counts = np.zeros((self.n_components, self.n_components))
        for index in range(length - 1):
            log_xi = (
                log_alpha[index][:, None]
                + log_transition
                + emissions[index + 1][None, :]
                + log_beta[index + 1][None, :]
                - log_likelihood
            )
            transition_counts += np.exp(log_xi)
        return log_likelihood, gamma, transition_counts

    def fit(self, observations: np.ndarray) -> "DiagonalGaussianHMM":
        if observations.ndim != 2 or len(observations) < self.n_components * 5:
            raise ValueError("Insufficient observations to fit the five-state HMM.")
        if not np.isfinite(observations).all():
            raise ValueError("HMM observations must be finite.")

        clustering = KMeans(
            n_clusters=self.n_components,
            n_init=10,
            random_state=self.random_state,
        ).fit(observations)
        labels = clustering.labels_
        global_variance = np.maximum(observations.var(axis=0), self.min_covar)
        self.means_ = clustering.cluster_centers_.astype(float)
        self.covars_ = np.empty_like(self.means_)
        for state in range(self.n_components):
            members = observations[labels == state]
            self.covars_[state] = (
                np.maximum(members.var(axis=0), self.min_covar)
                if len(members)
                else global_variance
            )

        self.startprob_ = np.full(self.n_components, 1 / self.n_components)
        self.transmat_ = np.full(
            (self.n_components, self.n_components),
            0.2 / max(self.n_components - 1, 1),
        )
        np.fill_diagonal(self.transmat_, 0.8)
        self.converged_ = False
        previous_likelihood = -np.inf
        smoothing = 1e-3

        for iteration in range(1, self.n_iter + 1):
            likelihood, gamma, transition_counts = self._expectation(observations)
            state_weights = gamma.sum(axis=0)
            for state in range(self.n_components):
                if state_weights[state] > 1e-8:
                    self.means_[state] = (
                        gamma[:, state] @ observations / state_weights[state]
                    )
                    residual = observations - self.means_[state]
                    self.covars_[state] = np.maximum(
                        gamma[:, state] @ (residual**2) / state_weights[state],
                        self.min_covar,
                    )

            self.startprob_ = (gamma[0] + smoothing) / (
                gamma[0].sum() + smoothing * self.n_components
            )
            transition_counts += smoothing
            self.transmat_ = transition_counts / transition_counts.sum(
                axis=1, keepdims=True
            )
            self.iterations_ = iteration

            if np.isfinite(previous_likelihood) and abs(
                likelihood - previous_likelihood
            ) < self.tol:
                self.converged_ = True
                break
            previous_likelihood = likelihood

        self.training_log_likelihood_ = self.score(observations)
        return self

    def score(self, observations: np.ndarray) -> float:
        emissions = self._log_emissions(observations)
        log_alpha = np.log(np.maximum(self.startprob_, 1e-300)) + emissions[0]
        log_transition = np.log(np.maximum(self.transmat_, 1e-300))
        for index in range(1, len(observations)):
            log_alpha = emissions[index] + logsumexp(
                log_alpha[:, None] + log_transition, axis=0
            )
        return float(logsumexp(log_alpha))


def _standardize_state_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    standard_deviation = metrics.std(ddof=0).replace(0, 1)
    return (metrics - metrics.mean()) / standard_deviation


def label_states(
    training_data: pd.DataFrame, training_probabilities: np.ndarray
) -> tuple[dict[int, str], pd.DataFrame]:
    """Assign descriptive archetypes by matching state metrics to heuristic scores."""
    state_rows = []
    for state in range(5):
        weights = training_probabilities[:, state]
        if weights.sum() <= 1e-12:
            raise RuntimeError(
                f"HMM state {state} has negligible training probability; "
                "try more history or another random seed."
            )
        mean_vix = 0.0
        if "INDIAVIX_Close" in training_data:
            mean_vix = float(
                np.average(training_data["INDIAVIX_Close"], weights=weights)
            )
        state_rows.append(
            {
                "state": state,
                "effective_observations": weights.sum(),
                "mean_daily_return": np.average(
                    training_data["NIFTY50_DailyReturn"], weights=weights
                ),
                "mean_annualized_volatility": np.average(
                    training_data["NIFTY50_Volatility20D"], weights=weights
                ),
                "mean_india_vix": mean_vix,
            }
        )

    summary = pd.DataFrame(state_rows).set_index("state")
    standardized = _standardize_state_metrics(
        summary[
            [
                "mean_daily_return",
                "mean_annualized_volatility",
                "mean_india_vix",
            ]
        ]
    )
    returns = standardized["mean_daily_return"]
    volatility = standardized["mean_annualized_volatility"]
    vix = standardized["mean_india_vix"]

    archetype_scores = {
        "Risk-On": returns - 0.35 * volatility - 0.20 * vix,
        "Risk-Off": -returns + 0.50 * volatility + 0.50 * vix,
        "Transitional": -returns.abs() - 0.50 * volatility.abs() - 0.50 * vix.abs(),
        "Late-Cycle": 0.40 * returns + 0.80 * volatility + 0.20 * vix,
        "Post-Shock": 0.80 * returns + 0.90 * volatility + 0.10 * vix,
    }

    # Find the one-to-one assignment with the largest aggregate archetype score.
    best_assignment: tuple[int, ...] | None = None
    best_score = -np.inf
    for candidate in permutations(range(5)):
        score = sum(
            float(archetype_scores[name].loc[state])
            for name, state in zip(REGIME_NAMES, candidate)
        )
        if score > best_score:
            best_score = score
            best_assignment = candidate

    if best_assignment is None:
        raise RuntimeError("Could not assign descriptive names to HMM states.")
    state_to_regime = {
        state: name for name, state in zip(REGIME_NAMES, best_assignment)
    }
    summary["standardized_return"] = returns
    summary["standardized_volatility"] = volatility
    summary["standardized_india_vix"] = vix
    summary["assigned_regime"] = pd.Series(state_to_regime)
    return state_to_regime, summary.reset_index()


def _filtered_probabilities(
    model: DiagonalGaussianHMM, observations: np.ndarray
) -> np.ndarray:
    """Forward-filter each observation; do not use future observations to smooth."""
    log_emissions = model._log_emissions(observations)

    log_start = np.log(np.maximum(model.startprob_, 1e-300))
    log_transition = np.log(np.maximum(model.transmat_, 1e-300))
    log_alpha = log_start + log_emissions[0]
    log_alpha -= logsumexp(log_alpha)
    probabilities = np.empty((len(observations), model.n_components), dtype=float)
    probabilities[0] = np.exp(log_alpha)

    for index in range(1, len(observations)):
        log_alpha = logsumexp(log_alpha[:, None] + log_transition, axis=0)
        log_alpha += log_emissions[index]
        log_alpha -= logsumexp(log_alpha)
        probabilities[index] = np.exp(log_alpha)
    return probabilities


def fit_hmm(
    features: pd.DataFrame,
    train_fraction: float = 0.8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if "Date" not in features.columns:
        raise ValueError("Feature data must contain a 'Date' column.")
    missing = [column for column in REQUIRED_FEATURES if column not in features.columns]
    if missing:
        raise ValueError(
            f"Missing required HMM features: {missing}. "
            "Run src\\feature_engineering.py first."
        )
    if not 0.5 <= train_fraction < 1:
        raise ValueError("Training fraction must be at least 0.5 and below 1.0.")

    data = features.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    if data["Date"].isna().any():
        raise ValueError("Feature data contains invalid dates.")
    data = data.sort_values("Date").reset_index(drop=True)

    feature_columns = list(REQUIRED_FEATURES)
    for column in OPTIONAL_FEATURES:
        if column in data.columns and data[column].notna().mean() >= 0.9:
            feature_columns.append(column)
    data[feature_columns] = data[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    usable = data.dropna(subset=feature_columns).copy().reset_index(drop=True)
    if len(usable) < 150:
        raise ValueError(
            f"Only {len(usable)} complete observations are available. "
            "At least 150 are required for a five-state HMM; collect more history "
            "or remove an unreliable optional input column."
        )

    split_index = int(len(usable) * train_fraction)
    if split_index < 100 or len(usable) - split_index < 20:
        raise ValueError(
            "The chronological split needs at least 100 training and 20 "
            "out-of-sample observations."
        )

    raw_matrix = usable[feature_columns].to_numpy(dtype=float)
    scaler = StandardScaler()
    scaler.fit(raw_matrix[:split_index])
    scaled = scaler.transform(raw_matrix)

    model = DiagonalGaussianHMM(
        n_components=5,
        n_iter=300,
        tol=1e-3,
        min_covar=1e-4,
        random_state=random_state,
    )
    model.fit(scaled[:split_index])
    _, _, expected_transition_counts = model._expectation(scaled[:split_index])

    training_state_probabilities = _filtered_probabilities(
        model, scaled[:split_index]
    )
    state_to_regime, state_summary = label_states(
        usable.iloc[:split_index], training_state_probabilities
    )
    state_probabilities = _filtered_probabilities(model, scaled)
    if not np.isfinite(state_probabilities).all() or not np.allclose(
        state_probabilities.sum(axis=1), 1.0, atol=1e-6
    ):
        raise RuntimeError("HMM forward-filter probabilities failed validation.")

    regime_probabilities = pd.DataFrame(0.0, index=usable.index, columns=REGIME_NAMES)
    for state, regime in state_to_regime.items():
        regime_probabilities[regime] = state_probabilities[:, state]

    output = pd.concat(
        [
            usable[["Date"]].reset_index(drop=True),
            regime_probabilities.reset_index(drop=True).add_suffix("_Probability"),
        ],
        axis=1,
    )
    probability_columns = [f"{name}_Probability" for name in REGIME_NAMES]
    output["PredictedRegime"] = (
        output[probability_columns].idxmax(axis=1).str.removesuffix("_Probability")
    )
    output["ModelConfidence"] = output[probability_columns].max(axis=1)
    output["Sample"] = np.where(
        np.arange(len(output)) < split_index, "train", "test"
    )

    transition_matrix = pd.DataFrame(
        model.transmat_,
        index=[f"State_{state}" for state in range(5)],
        columns=[f"State_{state}" for state in range(5)],
    )
    diagnostics: dict[str, object] = {
        "feature_columns": feature_columns,
        "train_observations": split_index,
        "test_observations": len(usable) - split_index,
        "usable_observations": len(usable),
        "log_likelihood_train": float(model.score(scaled[:split_index])),
        "iterations": int(model.iterations_),
        "converged": bool(model.converged_),
        "train_fraction": train_fraction,
        "_model": model,
        "_scaler": scaler,
        "_state_to_regime": state_to_regime,
        "_expected_transition_counts": expected_transition_counts,
    }
    return output, state_summary, transition_matrix, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit a five-state Gaussian HMM on chronological training data."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Feature CSV not found: {args.input}. Run "
            "src\\preprocessing.py and src\\feature_engineering.py first."
        )
    features = pd.read_csv(args.input)
    results, state_summary, transitions, diagnostics = fit_hmm(
        features,
        train_fraction=args.train_fraction,
        random_state=args.random_state,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "hmm_regime_probabilities.csv"
    state_path = args.output_dir / "hmm_state_mapping.csv"
    transition_path = args.output_dir / "hmm_transition_matrix.csv"
    report_path = args.output_dir / "hmm_report.txt"
    model_path = args.output_dir / "hmm_model.joblib"

    results.to_csv(results_path, index=False)
    state_summary.to_csv(state_path, index=False)
    transitions.to_csv(transition_path)
    joblib.dump(
        {
            "startprob": diagnostics["_model"].startprob_,
            "transmat": diagnostics["_model"].transmat_,
            "means": diagnostics["_model"].means_,
            "diagonal_covariances": diagnostics["_model"].covars_,
            "expected_transition_counts": diagnostics[
                "_expected_transition_counts"
            ],
            "scaler_mean": diagnostics["_scaler"].mean_,
            "scaler_scale": diagnostics["_scaler"].scale_,
            "state_to_regime": diagnostics["_state_to_regime"],
            "feature_columns": diagnostics["feature_columns"],
        },
        model_path,
    )
    report = [
        "Five-State Gaussian HMM — Research Diagnostics",
        "==============================================",
        f"Usable observations: {diagnostics['usable_observations']}",
        f"Training observations: {diagnostics['train_observations']}",
        f"Chronological holdout observations: {diagnostics['test_observations']}",
        f"Features: {', '.join(diagnostics['feature_columns'])}",
        f"Training log likelihood: {diagnostics['log_likelihood_train']:.3f}",
        f"EM iterations: {diagnostics['iterations']}",
        f"Converged: {diagnostics['converged']}",
        f"Serialized model and scaler: {model_path.name}",
        "",
        "State names are heuristic archetypes assigned using standardized "
        "training-state average return, realized volatility, and India VIX.",
        "Risk-On favours stronger returns with lower risk; Risk-Off favours "
        "weaker returns with higher risk; Transitional favours average "
        "characteristics; Late-Cycle favours positive returns with elevated "
        "risk; Post-Shock favours positive rebound-like returns with elevated "
        "risk. These are heuristic score profiles, not economic facts.",
        "These names are not objective ground truth. The HMM is unsupervised, "
        "and no accuracy score is reported against invented labels.",
        "",
        "Probabilities use forward filtering. The model and scaler are fitted "
        "only on the chronological training segment; test probabilities update "
        "sequentially from past and current observations.",
        "Training probabilities are in-sample and should not be interpreted as "
        "out-of-sample forecast performance.",
        "",
        "This Gaussian HMM uses Baum-Welch maximum-likelihood estimation and "
        "is a frequentist latent-state model, not Bayesian "
        "deep learning. Its filtered state probabilities represent uncertainty "
        "conditional on fitted model parameters and do not include parameter "
        "uncertainty.",
    ]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Usable observations: {diagnostics['usable_observations']}")
    print(
        f"Train/test observations: {diagnostics['train_observations']}/"
        f"{diagnostics['test_observations']}"
    )
    print(f"Converged: {diagnostics['converged']}")
    print(f"Regime probabilities: {results_path}")
    print(f"State mapping: {state_path}")
    print(f"Transition matrix: {transition_path}")
    print(f"Serialized model and scaler: {model_path}")
    print(f"Diagnostics: {report_path}")


if __name__ == "__main__":
    main()
