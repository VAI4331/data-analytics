# Bayesian Regime Detection Engine for Equity Direction Forecasting

Research prototype for analysing Indian equity market regimes. This project is
developed incrementally; it is not an investment recommendation system.

## Step 1: Collect historical market data

### Setup

Use Python 3.12 for this project. Check installed interpreters with `py -0p`,
then from this directory create a Python 3.12 virtual environment and install
dependencies into it:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If `py -3.12` is unavailable, install Python 3.12 first or create an equivalent
Python 3.12 environment with Conda.

### Download from Yahoo Finance

```powershell
python src\data_collection.py --start 2015-01-01 --end 2025-01-01
```

The end date is exclusive. The collector requests NIFTY 50 (`^NSEI`), NIFTY
BANK (`^NSEBANK`), and India VIX (`^INDIAVIX`) and writes daily observations
to `data/raw/market_data.csv`. The output contains available Open, High, Low,
Close, Adjusted Close, and Volume fields for each index. Market holidays and
different index calendars can result in missing values; they are preserved in
this raw collection step and handled during preprocessing.

### Use a local CSV instead

The CSV must have a `Date` column and at least one data column:

```powershell
python src\data_collection.py --input-csv path\to\market_data.csv
```

The collector parses and sorts dates, rejects invalid dates, and keeps the last
row when dates are duplicated. It does not impute values or calculate features;
those belong to the next preprocessing and feature-engineering steps.

## Step 2: Preprocessing and feature engineering

Run these commands from the `bayesian_regime_detection` directory after Step 1:

```powershell
python src\preprocessing.py
python src\feature_engineering.py
```

Outputs:

- `data/processed/market_cleaned.csv` — valid, date-sorted observations.
- `data/processed/missing_values_report.csv` — missingness and numeric conversion diagnostics.
- `data/processed/market_features.csv` — cleaned observations plus causal features.
- `data/processed/outlier_report.csv` — IQR outlier diagnostics; no values are clipped.

Preprocessing converts dates and numeric fields, rejects invalid dates, retains
the last duplicate date, and removes rows without the NIFTY 50 close used as the
main market series. Other missing observations are reported rather than silently
invented or filled forward. This matters because filling a missing close can
create artificial zero returns.

Feature engineering calculates each available index's daily percentage return,
20/50/200-observation moving averages, and annualized rolling volatility
(default 20 observations, using 252 trading days). It calculates 14-observation
RSI for NIFTY 50. Initial rolling-window values remain missing because there is
not yet enough history to calculate them.

IQR outliers are diagnostic flags only. Financial markets have genuine extreme
returns, so observations are not automatically deleted or winsorized.
Normalization is deferred until chronological training and test periods are
defined; fitting a scaler on the full history would leak future information.

## Step 3: Exploratory data analysis

After feature engineering, run from the project directory:

```powershell
python src\eda.py
```

The script writes available PNG charts to `outputs/graphs/`, an interactive
Plotly market overview to `outputs/graphs/interactive_market_overview.html`,
and its plain-text interpretations and summary statistics to
`outputs/reports/eda_report.txt`. It covers NIFTY 50 price and moving averages,
daily returns and their distribution, realized volatility, volume when the
source provides positive values, RSI, and India VIX when present. Optional
columns that are absent or entirely empty are skipped rather than replaced with
invented values.

The report explains the financial interpretation and limitations of each
visualization. In particular, India VIX is implied volatility, realized
volatility measures past variability, and RSI reference levels are descriptive
conventions rather than guaranteed trading signals.

## Step 4: Five-state Hidden Markov Model

Install the project's dependencies and run:

```powershell
python -m pip install -r requirements.txt
python src\hmm_model.py
```

The model uses NIFTY 50 daily returns and 20-day realized volatility, adding
NIFTY BANK returns and India VIX when each optional feature is sufficiently
complete. It standardizes features using only the first 80% of observations,
fits a five-state diagonal Gaussian HMM with a local Baum-Welch EM
implementation on that chronological training segment,
and produces forward-filtered probabilities over the full usable history.

Outputs are written to `outputs/models/`:

- `hmm_regime_probabilities.csv` — daily probabilities, highest-probability
  descriptive label, confidence (maximum probability), and train/test marker.
- `hmm_state_mapping.csv` — training-state characteristics and heuristic label.
- `hmm_transition_matrix.csv` — estimated state-to-state transition
  probabilities.
- `hmm_model.joblib` — fitted HMM parameters, training-fitted scaler
  parameters, feature list, state-to-regime mapping, and expected training
  transition counts for reproducible reuse.
- `hmm_report.txt` — convergence and methodology notes.

The labels Risk-On, Risk-Off, Transitional, Late-Cycle, and Post-Shock are
assigned to the five latent states by a one-to-one heuristic match on
standardized training-state returns, volatility, and India VIX. They are
interpretive archetypes, not objectively known regimes. No classification
accuracy is claimed because there is no ground-truth regime series.

The heuristic score profiles are: Risk-On favours stronger returns with lower
risk; Risk-Off favours weaker returns with higher risk; Transitional favours
state characteristics nearer the cross-state average; Late-Cycle favours
positive returns with elevated risk; and Post-Shock favours positive,
rebound-like returns with elevated risk. The one-to-one assignment makes every
label appear, but does not prove that the market truly entered that regime.
Inspect `hmm_state_mapping.csv` to review the metrics behind each assignment.

The HMM is a frequentist latent-state model, not a Bayesian deep-learning
system. Forward-filtered probabilities avoid using future observations to
smooth earlier dates; however, training probabilities are in-sample, and
probabilities condition on fitted parameters rather than accounting for
parameter uncertainty. This step is a baseline state estimator, not yet a
validated direction forecasting model.

The implementation uses SciPy for stable log-probability calculations and
scikit-learn KMeans to initialize the Gaussian emissions. A small transition
count pseudocount stabilizes rare transitions. It does not depend on
`hmmlearn`, so installing that package is not required.

## Step 5: Bayesian transition uncertainty

After fitting or re-fitting the HMM (needed to save expected training
transition counts in its artifact), run:

```powershell
python src\hmm_model.py
python src\bayesian_model.py --draws 500
```

The Bayesian layer places a Dirichlet prior on each row of the HMM transition
matrix (default concentration 5 for self-transitions and 1 for other
transitions). It adds expected training transition counts from the HMM
forward-backward calculation, samples transition matrices, and re-filters the
observations for each sample. Because the HMM states are latent, these expected
counts make this a conditional approximation rather than exact integration
over every latent-state path.

Outputs:

- `outputs/models/bayesian_regime_probabilities.csv` — posterior mean
  probability and pointwise 90% credible interval for each named regime.
- `outputs/models/bayesian_transition_posterior.csv` — posterior mean and
  90% credible interval for each state-to-state transition probability.
- `outputs/models/bayesian_uncertainty_report.txt` — assumptions and scope of
  the uncertainty estimates.

This is a conditional Bayesian layer around a frequentist HMM—not a fully
Bayesian HMM. Emission parameters, scaler, start probabilities, and heuristic
state labels remain fixed at their fitted values. The intervals therefore
measure transition-parameter uncertainty only, not uncertainty in every model
component, and are not guarantees of forecast coverage.

## Financial context

The NIFTY 50 and NIFTY BANK index prices provide broad-market and banking-sector
signals. India VIX is an option-implied measure of expected near-term market
volatility, not a directional forecast. Combining their histories can help
describe changes in risk conditions, but the collected data alone does not
establish regime labels or prove predictive performance.
