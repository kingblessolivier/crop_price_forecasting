"""Baseline models for next-month retail price (Class 3: Building a Baseline Model).

Task: for each market, predict the retail price (RWF/kg) of maize and dry beans
for the NEXT month, using only information available this month.

Models compared on the same rows:
- mean          : training-period average price of the crop (weakest reference)
- last_value    : next month = most recent observed price (how users guess today)
- seasonal_naive: next month = price in the same month last year
                  (falls back to last_value when that month was not surveyed)
- linear_reg    : linear regression on lagged prices and month of year,
                  inside a scikit-learn Pipeline fitted on training rows only

Run from the project root:
    python src/models/baseline.py
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLEAN_FILE = ROOT / "Data" / "processed" / "wfp_prices_clean.csv"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
FIG_DIR = DOCS_DIR / "figures"

SEED = 42
CROPS = {"maize": "Maize", "beans_dry": "Dry beans"}
MAX_GAP_MONTHS = 2          # last price may be at most 2 months old
TRAIN_END = pd.Timestamp("2023-12-01")
VALID_END = pd.Timestamp("2024-12-01")

FEATURES = [
    "last_price",            # most recent observed price (<= 2 months old)
    "months_since_obs",      # 0 = observed this month, 1-2 = carried forward
    "prev_month_price",      # price one month before the feature month
    "same_month_last_year",  # price 12 months before the target month
    "month_sin",             # month of year of the target, as a circle
    "month_cos",
]
MODELS = ["mean", "last_value", "seasonal_naive", "linear_reg"]


def load_mvp() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_FILE, parse_dates=["date"])
    df = df[df["commodity_key"].isin(CROPS) & ~df["is_camp"]]
    return df


def build_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Turn price series into (features at month t, target at month t+1) rows.

    Every feature uses only months <= t, so nothing from the future leaks in.
    Gaps longer than MAX_GAP_MONTHS (e.g. the 2016 survey gap) are not bridged.
    """
    parts = []
    for (crop, market_id), g in df.groupby(["commodity_key", "market_id"]):
        g = g.set_index("date").sort_index()
        price = g["price"].asfreq("MS")               # full monthly calendar
        observed = price.notna()
        obs_month = pd.Series(np.where(observed, np.arange(len(price)), np.nan),
                              index=price.index).ffill(limit=MAX_GAP_MONTHS)

        rows = pd.DataFrame(index=price.index)
        rows["last_price"] = price.ffill(limit=MAX_GAP_MONTHS)
        rows["months_since_obs"] = np.arange(len(price)) - obs_month
        rows["prev_month_price"] = price.shift(1)
        rows["same_month_last_year"] = price.shift(11)
        rows["target"] = price.shift(-1)
        rows["target_is_aggregate"] = (
            g["is_aggregate"].reindex(price.index).shift(-1)
        )
        rows["target_flag_outlier"] = (
            g["flag_outlier"].reindex(price.index).shift(-1)
        )
        rows["commodity_key"] = crop
        rows["market_id"] = market_id
        rows["market"] = g["market"].iloc[0]
        rows["admin1"] = g["admin1"].iloc[0]
        parts.append(rows.reset_index(names="feature_date"))

    out = pd.concat(parts, ignore_index=True)
    out["target_date"] = out["feature_date"] + pd.DateOffset(months=1)
    month = out["target_date"].dt.month
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    out["split"] = np.select(
        [out["target_date"] <= TRAIN_END, out["target_date"] <= VALID_END],
        ["train", "validation"],
        default="test",
    )
    # Keep rows where the target was observed and a recent price is known.
    out = out[out["target"].notna() & out["last_price"].notna()].copy()
    out["target_is_aggregate"] = out["target_is_aggregate"].astype(bool)
    out["target_flag_outlier"] = out["target_flag_outlier"].astype(bool)
    return out.reset_index(drop=True)


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )


def metrics(y: pd.Series, p: pd.Series) -> dict:
    err = p - y
    return {
        "n": int(len(y)),
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
        "MAPE_%": float((np.abs(err) / y).mean() * 100),
        "bias": float(err.mean()),  # < 0 means the model predicts too low
    }


def main() -> None:
    np.random.seed(SEED)
    for d in (REPORTS_DIR, MODELS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rows = build_rows(load_mvp())
    results, preds, coefs, fallback = [], [], {}, {}

    for crop in CROPS:
        data = rows[rows["commodity_key"] == crop].copy()
        train = data[data["split"] == "train"]

        # Naive baselines (no fitting except the training mean).
        data["pred_mean"] = train["target"].mean()
        data["pred_last_value"] = data["last_price"]
        use_season = data["same_month_last_year"].notna()
        data["pred_seasonal_naive"] = data["same_month_last_year"].where(
            use_season, data["last_price"]
        )
        fallback[crop] = {
            s: float(1 - use_season[data["split"] == s].mean())
            for s in ["train", "validation", "test"]
        }

        # Linear regression: imputer, scaler and model see training rows only.
        pipe = make_pipeline().fit(train[FEATURES], train["target"])
        data["pred_linear_reg"] = pipe.predict(data[FEATURES])
        joblib.dump(pipe, MODELS_DIR / f"baseline_lr_{crop}.joblib")

        names = pipe.named_steps["impute"].get_feature_names_out(FEATURES)
        coefs[crop] = {
            "intercept": float(pipe.named_steps["model"].intercept_),
            "coefficients": dict(
                zip(names, map(float, pipe.named_steps["model"].coef_))
            ),
        }

        for split in ["train", "validation", "test"]:
            part = data[data["split"] == split]
            for m in MODELS:
                results.append(
                    {"crop": crop, "split": split, "model": m,
                     **metrics(part["target"], part[f"pred_{m}"])}
                )
        preds.append(data)

    res = pd.DataFrame(results)
    pred = pd.concat(preds, ignore_index=True)
    res.to_csv(REPORTS_DIR / "baseline_metrics.csv", index=False)
    pred_cols = ["commodity_key", "market_id", "market", "admin1", "feature_date",
                 "target_date", "split", "target", "target_is_aggregate",
                 "target_flag_outlier"] + FEATURES + [f"pred_{m}" for m in MODELS]
    pred[pred_cols].to_csv(REPORTS_DIR / "baseline_predictions.csv", index=False,
                           date_format="%Y-%m-%d")

    meta = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "seed": SEED,
        "max_gap_months": MAX_GAP_MONTHS,
        "features": FEATURES,
        "rows_per_split": {
            c: rows[rows["commodity_key"] == c]["split"].value_counts().to_dict()
            for c in CROPS
        },
        "seasonal_fallback_share": fallback,
        "linear_regression": coefs,
    }
    (REPORTS_DIR / "baseline_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    plot_results(pred)
    write_report(res, pred, meta)
    print(res[res["split"] != "train"].round(1).to_string(index=False))


def plot_results(pred: pd.DataFrame) -> None:
    """Average actual vs predicted price across markets, validation + test."""
    for crop, label in CROPS.items():
        d = pred[(pred["commodity_key"] == crop) & (pred["split"] != "train")]
        m = d.groupby("target_date")[
            ["target", "pred_last_value", "pred_seasonal_naive", "pred_linear_reg"]
        ].mean()
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(m.index, m["target"], color="black", lw=2.2, label="Actual")
        ax.plot(m.index, m["pred_last_value"], lw=1.5, ls="--",
                label="Last value")
        ax.plot(m.index, m["pred_seasonal_naive"], lw=1.5, ls=":",
                label="Seasonal naive")
        ax.plot(m.index, m["pred_linear_reg"], lw=1.5, label="Linear regression")
        ax.axvline(VALID_END + pd.DateOffset(days=15), color="grey", lw=1)
        ax.text(VALID_END, ax.get_ylim()[1], " test →", va="top", color="grey")
        ax.set_title(f"{label}: average retail price across markets (RWF/kg)")
        ax.set_ylabel("RWF per kg")
        ax.legend(frameon=False, ncol=4, loc="upper left",
                  bbox_to_anchor=(0, -0.1))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"baseline_{crop}.png", dpi=150)
        plt.close(fig)


def write_report(res: pd.DataFrame, pred: pd.DataFrame, meta: dict) -> None:
    """Generated baseline report (Class 3 deliverable)."""
    L = [
        "# Baseline Report — Next-Month Retail Price (Maize, Dry Beans)",
        "",
        "Generated by `src/models/baseline.py`. Do not edit by hand; re-run the "
        "script instead.",
        "",
        "## Setup",
        "",
        "- Target: retail price (RWF/kg) next month, per market, non-camp markets.",
        "- Split by target month: train to Dec 2023, validation 2024, test "
        "Jan 2025 – Aug 2026.",
        f"- A row is used only if the target month was surveyed and a price from "
        f"the last {MAX_GAP_MONTHS} months is known. All models are scored on "
        "exactly the same rows.",
        f"- Linear regression features: {', '.join(f'`{f}`' for f in FEATURES)}.",
        "- Pipeline: median imputer (with missing indicators) → standard scaler "
        "→ linear regression, fitted on training rows only.",
        "",
        "Rows per split:",
        "",
        "| Crop | Train | Validation | Test |",
        "| --- | --- | --- | --- |",
    ]
    for c, label in CROPS.items():
        r = meta["rows_per_split"][c]
        L.append(f"| {label} | {r.get('train', 0):,} | {r.get('validation', 0):,} "
                 f"| {r.get('test', 0):,} |")

    for split in ["validation", "test"]:
        L += ["", f"## Results — {split} set", "",
              "| Crop | Model | MAE (RWF/kg) | RMSE (RWF/kg) | MAPE | Bias | "
              "MAE vs last value |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for c, label in CROPS.items():
            part = res[(res["crop"] == c) & (res["split"] == split)]
            ref = part.loc[part["model"] == "last_value", "MAE"].iloc[0]
            for _, r in part.iterrows():
                change = (r["MAE"] - ref) / ref * 100
                L.append(f"| {label} | {r['model']} | {r['MAE']:.1f} | "
                         f"{r['RMSE']:.1f} | {r['MAPE_%']:.1f}% | {r['bias']:+.1f} | "
                         f"{change:+.1f}% |")

    L += ["", "## Error analysis (linear regression, test set)", ""]
    test = pred[pred["split"] == "test"].copy()
    test["abs_err"] = (test["pred_linear_reg"] - test["target"]).abs()
    L += ["MAE by type of target price:", "",
          "| Crop | Target type | Rows | MAE |", "| --- | --- | --- | --- |"]
    for c, label in CROPS.items():
        t = test[test["commodity_key"] == c]
        for agg, g in t.groupby("target_is_aggregate"):
            name = "WFP aggregate" if agg else "directly observed"
            L.append(f"| {label} | {name} | {len(g):,} | {g['abs_err'].mean():.1f} |")

    L += ["", "MAE by target year:", "",
          "| Crop | Year | Rows | MAE |", "| --- | --- | --- | --- |"]
    for c, label in CROPS.items():
        t = test[test["commodity_key"] == c]
        for yr, g in t.groupby(t["target_date"].dt.year):
            L.append(f"| {label} | {yr} | {len(g):,} | {g['abs_err'].mean():.1f} |")

    L += ["", "Largest 8 errors:", "",
          "| Crop | Market | Month | Actual | Predicted | Last value |",
          "| --- | --- | --- | --- | --- | --- |"]
    for _, r in test.nlargest(8, "abs_err").iterrows():
        L.append(f"| {CROPS[r['commodity_key']]} | {r['market']} | "
                 f"{r['target_date']:%Y-%m} | {r['target']:.0f} | "
                 f"{r['pred_linear_reg']:.0f} | {r['last_price']:.0f} |")

    L += ["", "## Linear regression coefficients (standardised features)", "",
          "A larger absolute value means the feature moves the prediction more.",
          "", "| Feature | " + " | ".join(CROPS.values()) + " |",
          "| --- | " + " | ".join("---" for _ in CROPS) + " |"]
    names = list(meta["linear_regression"]["maize"]["coefficients"])
    for n in names:
        vals = [meta["linear_regression"][c]["coefficients"][n] for c in CROPS]
        L.append(f"| `{n}` | " + " | ".join(f"{v:+.1f}" for v in vals) + " |")

    fb = meta["seasonal_fallback_share"]
    L += ["", "## Notes", "",
          "- MAPE = mean absolute percentage error. Bias = mean of (predicted - "
          "actual); a negative bias means the model predicts too low.",
          "- Seasonal naive falls back to last value when the same month last "
          "year was not surveyed: " + "; ".join(
              f"{CROPS[c]} {fb[c]['test'] * 100:.0f}% of test rows" for c in CROPS)
          + ".",
          "- Figures: " + ", ".join(
              f"`docs/figures/baseline_{c}.png`" for c in CROPS) + ".",
          ""]
    (DOCS_DIR / "baseline_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
