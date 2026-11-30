"""Quantify HMM regime-probability uncertainty from posterior transitions."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "market_features.csv"
DEFAULT_MODEL = PROJECT_ROOT / "outputs" / "models" / "hmm_model.joblib"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
REGIME_NAMES = ("Risk-On", "Risk-Off", "Transitional", "Late-Cycle", "Post-Shock")


def _filtered_probabilities(
    observations: np.ndarray,
    start_probabilities: np.ndarray,
    transition_matrix: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    differences = observations[:, None, :] - means[None, :, :]
    log_emissions = -0.5 * np.sum(
        np.log(2 * np.pi * variances)[None, :, :]
        + differences**2 / variances[None, :, :],
        axis=2,
    )

    log_start = np.log(np.maximum(start_probabilities, 1e-300))
    log_transition = np.log(np.maximum(transition_matrix, 1e-300))
    log_alpha = log_start + log_emissions[0]
    log_alpha -= logsumexp(log_alpha)
    probabilities = np.empty((len(observations), len(start_probabilities)))
    probabilities[0] = np.exp(log_alpha)

    for index in range(1, len(observations)):
        log_alpha = logsumexp(log_alpha[:, None] + log_transition, axis=0)
        log_alpha += log_emissions[index]
        log_alpha -= logsumexp(log_alpha)
        probabilities[index] = np.exp(log_alpha)
    return probabilities


def calculate_posterior_regime_probabilities(
    features: pd.DataFrame,
    model_parameters: dict[str, object],
    draws: int = 500,
    random_state: int = 42,
    prior_self_transition: float = 5.0,
    prior_other_transition: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if draws < 50:
        raise ValueError("Use at least 50 posterior draws for interval estimates.")
    if prior_self_transition <= 0 or prior_other_transition <= 0:
        raise ValueError("Dirichlet prior parameters must be positive.")
    required_keys = {
        "startprob",
        "transmat",
        "means",
        "diagonal_covariances",
        "expected_transition_counts",
        "scaler_mean",
        "scaler_scale",
        "state_to_regime",
        "feature_columns",
    }
    missing_keys = required_keys.difference(model_parameters)
    if missing_keys:
        raise ValueError(
            "HMM artifact is missing Bayesian inputs: "
            f"{sorted(missing_keys)}. Re-run src\\hmm_model.py."
        )
    if "Date" not in features.columns:
        raise ValueError("Feature data must contain a 'Date' column.")

    feature_columns = list(model_parameters["feature_columns"])
    missing_columns = [column for column in feature_columns if column not in features]
    if missing_columns:
        raise ValueError(
            f"Feature data is missing columns required by the fitted HMM: {missing_columns}"
        )

    data = features.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    if data["Date"].isna().any():
        raise ValueError("Feature data contains invalid dates.")
    data = data.sort_values("Date").reset_index(drop=True)
    data[feature_columns] = data[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    data = data.dropna(subset=feature_columns).reset_index(drop=True)
    if data.empty:
        raise ValueError("No complete feature observations are available.")

    raw_observations = data[feature_columns].to_numpy(dtype=float)
    scaler_mean = np.asarray(model_parameters["scaler_mean"], dtype=float)
    scaler_scale = np.asarray(model_parameters["scaler_scale"], dtype=float)
    if np.any(scaler_scale == 0):
        raise ValueError("Saved scaler contains a zero scale.")
    observations = (raw_observations - scaler_mean) / scaler_scale

    start_probabilities = np.asarray(model_parameters["startprob"], dtype=float)
    transition_counts = np.asarray(
        model_parameters["expected_transition_counts"], dtype=float
    )
    means = np.asarray(model_parameters["means"], dtype=float)
    variances = np.maximum(
        np.asarray(model_parameters["diagonal_covariances"], dtype=float), 1e-9
    )
    state_to_regime = {
        int(state): str(regime)
        for state, regime in dict(model_parameters["state_to_regime"]).items()
    }
    state_count = len(start_probabilities)
    if transition_counts.shape != (state_count, state_count):
        raise ValueError("Saved expected transition counts have an invalid shape.")
    if set(state_to_regime) != set(range(state_count)):
        raise ValueError("Saved state-to-regime mapping is incomplete.")

    prior = np.full(
        (state_count, state_count), prior_other_transition, dtype=float
    )
    np.fill_diagonal(prior, prior_self_transition)
    posterior_concentration = prior + transition_counts

    rng = np.random.default_rng(random_state)
    draws_by_regime = np.empty((draws, len(data), len(REGIME_NAMES)), dtype=float)
    state_draws = np.empty((draws, state_count, state_count), dtype=float)
    regime_index = {name: index for index, name in enumerate(REGIME_NAMES)}

    for draw in range(draws):
        sampled_transition = np.vstack(
            [
                rng.dirichlet(posterior_concentration[state])
                for state in range(state_count)
            ]
        )
        state_draws[draw] = sampled_transition
        state_probabilities = _filtered_probabilities(
            observations,
            start_probabilities,
            sampled_transition,
            means,
            variances,
        )
        for state, regime in state_to_regime.items():
            draws_by_regime[draw, :, regime_index[regime]] = state_probabilities[
                :, state
            ]

    output = pd.DataFrame({"Date": data["Date"]})
    for regime, column_index in regime_index.items():
        values = draws_by_regime[:, :, column_index]
        output[f"{regime}_PosteriorMean"] = values.mean(axis=0)
        output[f"{regime}_CI90_Lower"] = np.quantile(values, 0.05, axis=0)
        output[f"{regime}_CI90_Upper"] = np.quantile(values, 0.95, axis=0)
    mean_columns = [f"{name}_PosteriorMean" for name in REGIME_NAMES]
    output["PosteriorRegime"] = (
        output[mean_columns].idxmax(axis=1).str.removesuffix("_PosteriorMean")
    )
    output["PosteriorConfidence"] = output[mean_columns].max(axis=1)

    transition_summary_rows = []
    for source in range(state_count):
        for target in range(state_count):
            samples = state_draws[:, source, target]
            transition_summary_rows.append(
                {
                    "from_state": source,
                    "from_regime": state_to_regime[source],
                    "to_state": target,
                    "to_regime": state_to_regime[target],
                    "posterior_mean": samples.mean(),
                    "ci90_lower": np.quantile(samples, 0.05),
                    "ci90_upper": np.quantile(samples, 0.95),
                    "expected_training_transitions": transition_counts[
                        source, target
                    ],
                    "prior_concentration": prior[source, target],
                }
            )
    transition_summary = pd.DataFrame(transition_summary_rows)
    return output, transition_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate posterior uncertainty in HMM transition and regime probabilities."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--prior-self-transition", type=float, default=5.0)
    parser.add_argument("--prior-other-transition", type=float, default=1.0)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Feature CSV not found: {args.input}. Run earlier data steps first."
        )
    if not args.model.is_file():
        raise FileNotFoundError(
            f"HMM artifact not found: {args.model}. Run src\\hmm_model.py "
            "again after updating the project."
        )

    features = pd.read_csv(args.input)
    parameters = joblib.load(args.model)
    probabilities, transitions = calculate_posterior_regime_probabilities(
        features,
        parameters,
        draws=args.draws,
        random_state=args.random_state,
        prior_self_transition=args.prior_self_transition,
        prior_other_transition=args.prior_other_transition,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    probabilities_path = args.output_dir / "bayesian_regime_probabilities.csv"
    transitions_path = args.output_dir / "bayesian_transition_posterior.csv"
    report_path = args.output_dir / "bayesian_uncertainty_report.txt"
    probabilities.to_csv(probabilities_path, index=False)
    transitions.to_csv(transitions_path, index=False)

    report = [
        "Bayesian Transition Uncertainty — Research Diagnostics",
        "=======================================================",
        f"Posterior Monte Carlo draws: {args.draws}",
        f"Observations: {len(probabilities)}",
        "Transition rows use a Dirichlet posterior: expected training transition "
        "counts plus a sticky prior. Expected counts come from HMM smoothed "
        "state-pair probabilities, so this is a conditional approximation rather "
        "than exact integration over all latent-state paths.",
        "Emission means/variances, scaler, start probabilities, and heuristic "
        "state labels are held fixed at their fitted HMM estimates.",
        "Therefore, intervals quantify transition-parameter uncertainty only; "
        "they do not include emission-parameter, feature, or regime-label uncertainty.",
        "Regime intervals are pointwise 90% posterior credible intervals, not "
        "simultaneous bands and not predictive confidence guarantees.",
        "This is a conditional Bayesian layer around a frequentist HMM; it is "
        "not a fully Bayesian HMM.",
        "",
        "Outputs:",
        probabilities_path.name,
        transitions_path.name,
    ]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Posterior regime probabilities: {probabilities_path}")
    print(f"Posterior transition summary: {transitions_path}")
    print(f"Uncertainty methodology: {report_path}")


if __name__ == "__main__":
    main()
