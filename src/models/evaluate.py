"""Class 4 evidence: hypotheses, experiment log, fit check, error slices, robustness.

Reads the outputs of train.py and the saved model; it does not retrain or
re-select anything, so the chosen model and its test score stay unchanged.

Outputs:
- reports/experiment_log.csv   one row per experiment (E00..E06)
- reports/slice_errors.csv     MAE by data slice, chosen model vs last value
- reports/robustness.csv       robustness test results
- docs/class4_evaluation.md    generated summary

Run from the project root (after train.py):
    python src/models/evaluate.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
PROC = ROOT / "Data" / "processed"
FEATURES_FILE = PROC / "features.csv"
MODEL_FILE = ROOT / "models" / "forecast_model.joblib"
CARD_FILE = ROOT / "models" / "forecast_model.json"

SEED = 42
CV_YEARS = [2019, 2020, 2021, 2022, 2023]
CHOSEN_RULE = "lowest validation (2024) MAE, both crops together"

# Hypotheses written from the Class 3 baseline errors.
HYPOTHESES = [
    ("H1", "Baseline linear regression predicts too low (bias -31 to -36 "
     "RWF/kg on test) because it learns the price level from cheaper years",
     "Predicting the change from last price removes most of the bias and "
     "lowers MAE below last value", "E03"),
    ("H2", "Markets far above or below the national price tend to move back",
     "Market-vs-national-median feature is among the most important",
     "E03"),
    ("H3", "Prices follow harvest and lean seasons",
     "Seasonal features (last year's change, month, harvest/lean) add signal",
     "E03"),
    ("H4", "Weather, inflation, exchange rate and neighbour prices drive "
     "changes that past prices miss",
     "Adding external features lowers validation MAE", "E04 vs E03, "
     "E06 vs E05"),
    ("H5", "Price changes depend on features in a non-linear way",
     "Gradient boosting beats Ridge on the same features", "E05 vs E03, "
     "E06 vs E04"),
]

EXPERIMENTS = [
    # id, model column, description, target, features, fitted
    ("E00", "last_value", "Last value (naive baseline)", "-", "none", False),
    ("E01", "seasonal_naive", "Seasonal naive", "-", "none", False),
    ("E02", "baseline_lr", "Class 3 linear regression", "price level",
     "6 lag/calendar features", True),
    ("E03", "ridge_price", "Ridge", "log change", "price + calendar (15)",
     True),
    ("E04", "ridge_all", "Ridge", "log change", "all (31)", True),
    ("E05", "hgb_price", "Gradient boosting", "log change",
     "price + calendar (15)", True),
    ("E06", "hgb_all", "Gradient boosting", "log change", "all (31)", True),
]


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))))


def short_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def experiment_log(pred: pd.DataFrame, cv: pd.DataFrame,
                   card: dict) -> pd.DataFrame:
    best = cv.loc[cv.groupby("model")["cv_mae"].idxmin()].set_index("model")
    year = pred["target_date"].dt.year
    cv_rows = pred[(pred["split"] == "train") & year.isin(CV_YEARS)]
    run_date = datetime.fromtimestamp(
        (REPORTS / "model_metrics.csv").stat().st_mtime).strftime("%Y-%m-%d")
    data_version = f"features.csv sha256:{short_sha(FEATURES_FILE)}"
    rows = []
    for eid, col, desc, target, feats, fitted in EXPERIMENTS:
        p = f"pred_{col}"
        by = {s: g for s, g in pred.groupby("split")}
        if col in best.index:
            cv_mae, params = best.loc[col, "cv_mae"], best.loc[col, "params"]
        elif not fitted:
            # Naive rules need no fitting: score them on the same CV years.
            cv_mae = np.mean([mae(g["target"], g[p])
                              for _, g in cv_rows.groupby(year[cv_rows.index])])
            params = "-"
        else:
            cv_mae, params = np.nan, "fixed (Class 3)"
        rows.append({
            "id": eid, "date": run_date, "model": desc, "target": target,
            "features": feats, "settings": params, "seed": SEED,
            "data_version": data_version,
            "sklearn": card["scikit_learn"],
            "train_mae": mae(by["train"]["target"], by["train"][p]),
            "cv_mae_2019_2023": cv_mae,
            "validation_mae": mae(by["validation"]["target"],
                                  by["validation"][p]),
            "test_mae": mae(by["test"]["target"], by["test"][p]),
        })
    log = pd.DataFrame(rows)
    log["train_valid_gap"] = log["validation_mae"] - log["train_mae"]
    log["selected"] = log["model"].eq("Gradient boosting") & log[
        "features"].str.startswith("all")
    return log


def slices(pred: pd.DataFrame, chosen: str) -> pd.DataFrame:
    mmap = pd.read_csv(PROC / "market_district_map.csv",
                       usecols=["market_id", "province"])
    base = pd.read_csv(REPORTS / "baseline_predictions.csv",
                       parse_dates=["target_date"],
                       usecols=["commodity_key", "market_id", "target_date",
                                "target_is_aggregate", "months_since_obs"])
    d = (pred[pred["split"] != "train"]
         .merge(mmap, on="market_id", how="left")
         .merge(base, on=["commodity_key", "market_id", "target_date"],
                how="left"))
    move = np.abs(np.log(d["target"] / d["last_price"]))
    d["price_move"] = pd.cut(move, [-0.01, 0.05, 0.15, 0.30, np.inf],
                             labels=["< 5%", "5-15%", "15-30%", "> 30%"])
    d["price_type"] = np.where(d["target_is_aggregate"], "WFP average",
                               "observed")
    d["last_survey"] = np.where(d["months_since_obs"] == 0, "this month",
                                "1-2 months ago")
    d["crop"] = d["commodity_key"].map({"maize": "Maize",
                                        "beans_dry": "Dry beans"})
    d["season"] = d["target_date"].dt.month.map(
        lambda m: "harvest" if m in (12, 1, 2, 6, 7)
        else ("lean" if m in (3, 4, 5, 9, 10, 11) else "other"))
    out = []
    for split in ["validation", "test"]:
        part = d[d["split"] == split]
        for slice_name in ["crop", "province", "price_type", "price_move",
                           "last_survey", "season"]:
            for value, g in part.groupby(slice_name, observed=True):
                out.append({
                    "split": split, "slice": slice_name, "value": str(value),
                    "rows": len(g),
                    "mae_model": mae(g["target"], g[f"pred_{chosen}"]),
                    "mae_last_value": mae(g["target"], g["pred_last_value"]),
                })
    s = pd.DataFrame(out)
    s["model_better_%"] = (100 * (s["mae_last_value"] - s["mae_model"])
                           / s["mae_last_value"])
    return s


def robustness(card: dict) -> pd.DataFrame:
    """Stress tests on the saved model, using the test rows.

    These tests do not select or change the model; they describe how it
    behaves when inputs are missing, noisy, extreme or invalid.
    """
    model = joblib.load(MODEL_FILE)
    X_cols = card["features"]
    df = pd.read_csv(FEATURES_FILE, parse_dates=["target_date"])
    t = df[df["split"] == "test"].reset_index(drop=True)
    rng = np.random.default_rng(SEED)

    def run(X: pd.DataFrame, last: pd.Series) -> np.ndarray:
        return last.to_numpy() * np.exp(model.predict(X[X_cols]))

    ref = run(t, t["last_price"])
    ref_mae = mae(t["target"], ref)
    results = [{"test": "Reference (unchanged test rows)",
                "change": "-", "mae": ref_mae,
                "expected": "-", "observed": "-"}]

    def add(name, change, X, last, expected):
        p = run(X, last)
        results.append({"test": name, "change": change,
                        "mae": mae(t["target"], p), "expected": expected,
                        "observed": f"MAE {mae(t['target'], p) - ref_mae:+.1f} "
                                    "RWF/kg vs reference"})

    groups = {
        "rainfall and NDVI": ["f_rain_anom", "f_rain3m_anom", "f_ndvi_anom"],
        "CPI": ["f_cpi_food_mom", "f_cpi_food_yoy", "f_cpi_cereal_yoy"],
        "neighbour prices": [c for c in X_cols if c.startswith("f_nb_")],
        "all external data": [c for c in X_cols if c.startswith(
            ("f_rain", "f_ndvi", "f_fx", "f_cpi", "f_nb", "f_wb"))],
    }
    for label, cols in groups.items():
        X = t.copy()
        X[cols] = np.nan
        add(f"Missing {label}", f"{len(cols)} columns set to empty", X,
            t["last_price"], "Model still predicts (gradient boosting "
            "handles empty values); error rises a little")

    # A noisy last price shifts every feature built from log(last price).
    price_cols = ["f_log_price", "f_mom1", "f_mom3", "f_yoy", "f_rel_nat"]
    for pct in [5, 10]:
        eps = rng.normal(0, pct / 100, len(t))
        X = t.copy()
        X[price_cols] = X[price_cols].add(eps, axis=0)
        add(f"Noisy last price (±{pct}% random)",
            f"last price × exp(N(0, {pct / 100}))", X,
            t["last_price"] * np.exp(eps),
            "Error rises roughly in line with the noise")

    # One extreme but valid price: 3x the national level.
    X = t.copy()
    X[price_cols] = X[price_cols] + np.log(3)
    p = run(X, t["last_price"] * 3)
    ratio = p / (t["last_price"] * 3)
    results.append({"test": "Extreme price (3× normal)",
                    "change": "last price multiplied by 3", "mae": np.nan,
                    "expected": "Model predicts a fall back toward the "
                                "national level",
                    "observed": f"Predicted next/last ratio median "
                                f"{np.median(ratio):.2f} "
                                f"(range {ratio.min():.2f}-{ratio.max():.2f})"})

    # Market not seen in training: the model uses no market ID, only features.
    used_ids = [c for c in X_cols if "market" in c]
    results.append({"test": "Unknown market",
                    "change": "market never seen in training",
                    "mae": np.nan,
                    "expected": "Works if its price history is available",
                    "observed": "Model has no market-ID feature "
                                f"({len(used_ids)} market columns), so any "
                                "market with price history can be scored"})

    # Invalid input: zero or negative price.
    bad = t.head(5).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        bad["f_log_price"] = np.log(np.array([-100.0, 0.0, -1.0, 0.0, -5.0]))
    out = model.predict(bad[X_cols])
    results.append({"test": "Invalid price (zero or negative)",
                    "change": "price <= 0 gives log = NaN / -inf",
                    "mae": np.nan,
                    "expected": "Must be rejected before the model",
                    "observed": f"Model silently returns numbers "
                                f"({np.round(out[:2], 3).tolist()}...). "
                                "The API must validate price > 0"})
    return pd.DataFrame(results)


def write_doc(log, sl, rb, chosen) -> None:
    f = lambda v: "-" if pd.isna(v) else f"{v:.1f}"  # noqa: E731
    L = ["# Class 4 Evaluation — Hypotheses, Experiments, Errors, Robustness",
         "", "Generated by `src/models/evaluate.py`. Do not edit by hand.", "",
         "## 1. Hypotheses from the baseline", "",
         "| ID | Weakness observed | Hypothesis / expected result | Tested in |",
         "| --- | --- | --- | --- |"]
    for h, weak, exp, where in HYPOTHESES:
        L.append(f"| {h} | {weak} | {exp} | {where} |")

    L += ["", "## 2. Experiment log", "",
          f"All experiments use the same rows, the same chronological split, "
          f"seed {SEED}, `{log['data_version'].iloc[0]}`, scikit-learn "
          f"{log['sklearn'].iloc[0]}. Selection rule (fixed before testing): "
          f"{CHOSEN_RULE}. MAE in RWF/kg.", "",
          "| ID | Model | Target | Features | Settings | Train MAE | CV MAE "
          "2019-23 | Validation MAE | Gap (val - train) | Test MAE |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in log.iterrows():
        sel = " **(selected)**" if r["selected"] else ""
        L.append(f"| {r['id']} | {r['model']}{sel} | {r['target']} | "
                 f"{r['features']} | `{r['settings']}` | {f(r['train_mae'])} | "
                 f"{f(r['cv_mae_2019_2023'])} | {f(r['validation_mae'])} | "
                 f"{f(r['train_valid_gap'])} | {f(r['test_mae'])} |")
    L += ["", "Full grid of tried settings: `reports/model_cv_results.csv`.",
          "", "## 3. Error by slice (chosen model vs last value)", ""]
    for split in ["validation", "test"]:
        L += [f"### {split.capitalize()}", "",
              "| Slice | Value | Rows | MAE model | MAE last value | Model "
              "better by |", "| --- | --- | --- | --- | --- | --- |"]
        for _, r in sl[sl["split"] == split].iterrows():
            L.append(f"| {r['slice']} | {r['value']} | {r['rows']} | "
                     f"{r['mae_model']:.1f} | {r['mae_last_value']:.1f} | "
                     f"{r['model_better_%']:+.0f}% |")
        L.append("")
    L += ["## 4. Robustness tests (saved model, test rows)", "",
          "| Test | Change | MAE | Expected | Observed |",
          "| --- | --- | --- | --- | --- |"]
    for _, r in rb.iterrows():
        L.append(f"| {r['test']} | {r['change']} | {f(r['mae'])} | "
                 f"{r['expected']} | {r['observed']} |")
    L.append("")
    (DOCS / "class4_evaluation.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    card = json.loads(CARD_FILE.read_text(encoding="utf-8"))
    chosen = card["model"]
    pred = pd.read_csv(REPORTS / "model_predictions.csv",
                       parse_dates=["target_date"])
    cv = pd.read_csv(REPORTS / "model_cv_results.csv")

    log = experiment_log(pred, cv, card)
    sl = slices(pred, chosen)
    rb = robustness(card)
    log.to_csv(REPORTS / "experiment_log.csv", index=False)
    sl.to_csv(REPORTS / "slice_errors.csv", index=False)
    rb.to_csv(REPORTS / "robustness.csv", index=False)
    write_doc(log, sl, rb, chosen)

    print(log[["id", "model", "features", "train_mae", "cv_mae_2019_2023",
               "validation_mae", "train_valid_gap", "test_mae"]]
          .round(1).to_string(index=False))
    print(sl.round(1).to_string(index=False))
    print(rb[["test", "mae", "observed"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
