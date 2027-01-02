"""Task 2: calm and turbulent market regimes.

A day is turbulent if its indicator (VIX or vol-of-vol) is above the 80%
quantile of the training days. On the evening of QUOTE_DATE, we predict whether
the next trading day will be turbulent.
"""
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from data_process import chronological_split, preprocess_option_panel

QUANTILE = 0.8


# ---------- Data: one row per day ----------

def make_daily_table(clean, raw):
    """One row per QUOTE_DATE, with the indicators of today and of the next day."""
    daily = clean.groupby("QUOTE_DATE")[["VIX", "vov", "TARGET_DATE", "YM"]].first()
    vix_by_date = raw.groupby("QUOTE_DATE")["VIX"].first()
    daily["VIX_next"] = daily["TARGET_DATE"].map(vix_by_date)
    # Unknown (NaN) when the next day has no clean rows, just before a data gap
    daily["vov_next"] = daily["TARGET_DATE"].map(daily["vov"])
    return daily


# ---------- Logistic regression ----------

def fit_regime_model(train, indicator="VIX"):
    """Learn the threshold, the scale and the model from the training days only."""
    train = train.dropna(subset=[f"{indicator}_next"])
    threshold = train[indicator].quantile(QUANTILE)
    mean, std = train[indicator].mean(), train[indicator].std()

    X = (train[[indicator]] - mean) / std
    y = (train[f"{indicator}_next"] > threshold).astype(int)
    model = LogisticRegression().fit(X, y)
    return model, threshold, mean, std


def predict_regime(days, model, threshold, mean, std, indicator="VIX"):
    """Apply what was learned in training to any set of days."""
    days = days.dropna(subset=[f"{indicator}_next"])
    X = (days[[indicator]] - mean) / std
    return pd.DataFrame({
        "y": (days[f"{indicator}_next"] > threshold).astype(int),
        "persistence": (days[indicator] > threshold).astype(int),
        "p": model.predict_proba(X)[:, 1],
    })


def run_all_months(daily, indicator="VIX"):
    """Train on 36 months, predict the next one, for every test month."""
    results = []
    for train, test in chronological_split(daily):
        assert train["TARGET_DATE"].max() < test["TARGET_DATE"].min()
        fitted = fit_regime_model(train, indicator)
        results.append(predict_regime(test, *fitted, indicator=indicator))
    return pd.concat(results)


# ---------- Evaluation ----------

def evaluate(y, prediction):
    """Accuracy, and recall: the share of turbulent days that were found."""
    accuracy = (y == prediction).mean()
    recall = prediction[y == 1].mean()
    return accuracy, recall


def compare_models(results):
    """Accuracy, recall and both kinds of mistakes for each model."""
    y = results["y"]
    predictions = {
        "Always calm": y * 0,
        "Persistence": results["persistence"],
        "Logistic, 0.5": (results["p"] > 0.5).astype(int),
        "Logistic, 0.3": (results["p"] > 0.3).astype(int),
    }
    rows = {}
    for name, prediction in predictions.items():
        accuracy, recall = evaluate(y, prediction)
        rows[name] = {
            "accuracy": accuracy,
            "recall": recall,
            "missed alarms": ((y == 1) & (prediction == 0)).sum(),
            "false alarms": ((y == 0) & (prediction == 1)).sum(),
        }
    return pd.DataFrame(rows).T


# ---------- Router: weight of the turbulent model (Tasks 3 and 5) ----------

class VolatilityRegimeRouter(nn.Module):
    """rho = sigmoid(sharpness * (indicator - threshold) + linear(x))

    rho near 0: use the calm model. rho near 1: use the turbulent model.
    Based on the class in the brief, with two changes:
    - squeeze(-1): without it, n rows would give an (n, n) table, not n weights;
    - the linear part starts at zero, so the router starts as the logistic model.
    """

    def __init__(self, input_dim, threshold=0.005, sharpness=10.0):
        super().__init__()
        self.threshold = threshold
        self.sharpness = sharpness
        self.linear = nn.Linear(input_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, indicator):
        logits = self.linear(x).squeeze(-1)
        return torch.sigmoid(self.sharpness * (indicator - self.threshold) + logits)


def router_from_logistic(model, mean, std, input_dim):
    """Build the router with the threshold and sharpness learned by the logistic model."""
    a, b = model.intercept_[0], model.coef_[0, 0]
    return VolatilityRegimeRouter(input_dim, threshold=mean - a * std / b, sharpness=b / std)


if __name__ == "__main__":
    raw = pd.read_parquet("data/option_dataset.parquet.gzip")
    daily = make_daily_table(preprocess_option_panel(raw), raw)
    for indicator in ["VIX", "vov"]:
        results = run_all_months(daily, indicator)
        print(f"\n{indicator}: {len(results)} test days, {results['y'].sum()} turbulent")
        print(compare_models(results).round(3))
