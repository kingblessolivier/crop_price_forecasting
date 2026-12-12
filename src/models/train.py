"""Improve on the baseline (Class 4: features, model comparison, tuning, CV).

Target: y = log(next month price / last observed price). Predicting the change
instead of the level removes the low bias the level-based linear regression
showed. Predicted price = last price x exp(predicted change).

Procedure (no test data is used for any choice):
1. Time-series cross-validation inside the training period: train on all
   years before Y, validate on year Y, for Y = 2019..2023.
2. Grid search per model on that CV (score = MAE in RWF/kg).
3. Fit each tuned model on train, score on validation (2024), choose the best.
4. Refit on train + validation, score once on the test period (2025-2026).

Run from the project root (after build_features.py):
    python src/models/train.py
"""

from __future__ import annotations

import json
import platform
from itertools import product
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "features"))
from build_features import (CAL_FEATURES, EXT_FEATURES,  # noqa: E402
                            PRICE_FEATURES)

FEATURES_FILE = ROOT / "Data" / "processed" / "features.csv"
BASELINE_PRED = ROOT / "reports" / "baseline_predictions.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"
FIG = DOCS / "figures"

SEED = 42
CV_YEARS = [2019, 2020, 2021, 2022, 2023]
CROP_LABEL = {"maize": "Maize", "beans_dry": "Dry beans"}

FEATURE_SETS = {
    "price": PRICE_FEATURES + CAL_FEATURES,
    "all": PRICE_FEATURES + CAL_FEATURES + EXT_FEATURES,
}


def ridge(alpha: float) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def hgb(learning_rate: float, max_leaf_nodes: int, loss: str) -> Pipeline:
    # Gradient boosting handles missing values itself: no imputer needed.
    return Pipeline([
        ("model", HistGradientBoostingRegressor(
            learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
            loss=loss, max_iter=300, min_samples_leaf=30,
            l2_regularization=1.0, early_stopping=False,
            random_state=SEED)),
    ])


MODEL_SPECS = {
    "ridge_price": (ridge, {"alpha": [0.1, 1.0, 10.0, 100.0]}, "price"),
    "ridge_all": (ridge, {"alpha": [0.1, 1.0, 10.0, 100.0]}, "all"),
    "hgb_price": (hgb, {"learning_rate": [0.03, 0.1],
                        "max_leaf_nodes": [15, 31],
                        "loss": ["squared_error", "absolute_error"]}, "price"),
    "hgb_all": (hgb, {"learning_rate": [0.03, 0.1],
                      "max_leaf_nodes": [15, 31],
                      "loss": ["squared_error", "absolute_error"]}, "all"),
}


def to_price(df: pd.DataFrame, change: np.ndarray) -> np.ndarray:
    return df["last_price"].to_numpy() * np.exp(change)


def scores(y: pd.Series, p: np.ndarray) -> dict:
    err = p - y.to_numpy()
    return {"n": int(len(y)), "MAE": float(np.abs(err).mean()),
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "MAPE_%": float((np.abs(err) / y.to_numpy()).mean() * 100),
            "bias": float(err.mean())}


def grid(params: dict) -> list[dict]:
    keys = list(params)
    return [dict(zip(keys, v)) for v in product(*params.values())]


def cross_validate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    year = df["target_date"].dt.year
    for name, (factory, params, fset) in MODEL_SPECS.items():
        X = FEATURE_SETS[fset]
        for p in grid(params):
            maes = []
            for y in CV_YEARS:
                tr, va = df[year < y], df[year == y]
                m = factory(**p).fit(tr[X], tr["y"])
                maes.append(scores(va["target"],
                                   to_price(va, m.predict(va[X])))["MAE"])
            rows.append({"model": name, "params": json.dumps(p),
                         "cv_mae": float(np.mean(maes)),
                         **{f"mae_{y}": v for y, v in zip(CV_YEARS, maes)}})
        print(f"CV done: {name}")
    return pd.DataFrame(rows)


def main() -> None:
    np.random.seed(SEED)
    for d in (REPORTS, MODELS, FIG):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_FILE, parse_dates=["feature_date", "target_date"])
    df["y"] = np.log(df["target"] / df["last_price"])
    train = df[df["split"] == "train"]
    valid = df[df["split"] == "validation"]
    train_valid = df[df["split"] != "test"]
    test = df[df["split"] == "test"]

    # 1-2. Time-series CV and tuning on training data only.
    cv = cross_validate(train)
    cv.to_csv(REPORTS / "model_cv_results.csv", index=False)
    best = cv.loc[cv.groupby("model")["cv_mae"].idxmin()].set_index("model")

    # Reference models from Class 3 on the same rows.
    base = pd.read_csv(BASELINE_PRED, parse_dates=["target_date"])
    key = ["commodity_key", "market_id", "target_date"]
    ref = df[key + ["split"]].merge(
        base[key + ["pred_last_value", "pred_seasonal_naive",
                    "pred_linear_reg"]], on=key, how="left")
    if ref[["pred_last_value", "pred_linear_reg"]].isna().any().any():
        raise ValueError("Baseline rows do not match feature rows")

    pred = df[key + ["split", "market", "target", "last_price"]].copy()
    pred["pred_last_value"] = ref["pred_last_value"].to_numpy()
    pred["pred_seasonal_naive"] = ref["pred_seasonal_naive"].to_numpy()
    pred["pred_baseline_lr"] = ref["pred_linear_reg"].to_numpy()

    # 3. Fit tuned models on train, predict validation.
    # 4. Refit on train + validation, predict test.
    fitted_final = {}
    for name, (factory, _, fset) in MODEL_SPECS.items():
        X, p = FEATURE_SETS[fset], json.loads(best.loc[name, "params"])
        m_tr = factory(**p).fit(train[X], train["y"])
        m_tv = factory(**p).fit(train_valid[X], train_valid["y"])
        col = f"pred_{name}"
        pred[col] = np.nan
        pred.loc[train.index, col] = to_price(train, m_tr.predict(train[X]))
        pred.loc[valid.index, col] = to_price(valid, m_tr.predict(valid[X]))
        pred.loc[test.index, col] = to_price(test, m_tv.predict(test[X]))
        fitted_final[name] = (m_tr, m_tv, X)

    models = ["last_value", "seasonal_naive", "baseline_lr"] + list(MODEL_SPECS)
    res = []
    for split in ["validation", "test"]:
        part = pred[pred["split"] == split]
        for crop in ["all"] + list(CROP_LABEL):
            sub = part if crop == "all" else part[part["commodity_key"] == crop]
            for m in models:
                res.append({"split": split, "crop": crop, "model": m,
                            **scores(sub["target"], sub[f"pred_{m}"].to_numpy())})
    res = pd.DataFrame(res)
    res.to_csv(REPORTS / "model_metrics.csv", index=False)
    pred.to_csv(REPORTS / "model_predictions.csv", index=False,
                date_format="%Y-%m-%d")

    # Choose the final model on validation MAE (both crops together).
    val_all = res[(res["split"] == "validation") & (res["crop"] == "all")
                  & res["model"].isin(MODEL_SPECS)]
    chosen = val_all.loc[val_all["MAE"].idxmin(), "model"]
    m_tr, m_tv, X = fitted_final[chosen]

    # Permutation importance on validation (model fitted on train).
    imp = permutation_importance(m_tr, valid[X], valid["y"],
                                 scoring="neg_mean_absolute_error",
                                 n_repeats=10, random_state=SEED)
    importance = (pd.DataFrame({"feature": X,
                                "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False))
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)

    # Save the final model (refitted on train + validation) for the API.
    joblib.dump(m_tv, MODELS / "forecast_model.joblib")
    model_card = {
        "model": chosen,
        "params": json.loads(best.loc[chosen, "params"]),
        "features": X,
        "target": "log(next_month_price / last_price)",
        "prediction": "last_price * exp(model output)",
        "trained_on": "target months 2008-02 to 2024-12 (train + validation)",
        "crops": list(CROP_LABEL),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "seed": SEED,
    }
    (MODELS / "forecast_model.json").write_text(json.dumps(model_card, indent=2),
                                                encoding="utf-8")

    plot(pred, chosen, importance)
    write_report(res, cv, best, chosen, importance, pred, model_card)
    show = res[res["crop"] == "all"].round(1)
    print(show.to_string(index=False))
    print("chosen:", chosen)


def plot(pred: pd.DataFrame, chosen: str, importance: pd.DataFrame) -> None:
    for crop, label in CROP_LABEL.items():
        d = pred[(pred["commodity_key"] == crop) & (pred["split"] != "train")]
        m = d.groupby("target_date")[["target", "pred_last_value",
                                      "pred_baseline_lr", f"pred_{chosen}"]].mean()
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(m.index, m["target"], color="black", lw=2.2, label="Actual")
        ax.plot(m.index, m["pred_last_value"], lw=1.4, ls="--",
                label="Last value")
        ax.plot(m.index, m["pred_baseline_lr"], lw=1.4, ls=":",
                label="Baseline linear regression")
        ax.plot(m.index, m[f"pred_{chosen}"], lw=2, label=f"New model ({chosen})")
        ax.axvline(pd.Timestamp("2024-12-16"), color="grey", lw=1)
        ax.text(pd.Timestamp("2024-12-20"), ax.get_ylim()[1], " test →",
                va="top", color="grey")
        ax.set_title(f"{label}: average retail price across markets (RWF/kg)")
        ax.set_ylabel("RWF per kg")
        ax.legend(frameon=False, ncol=2, loc="upper left",
                  bbox_to_anchor=(0, -0.1))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG / f"model_{crop}.png", dpi=150)
        plt.close(fig)

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#3b6ea5")
    ax.set_title("Most useful features (permutation importance, validation 2024)")
    ax.set_xlabel("Increase in error when the feature is shuffled")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", dpi=150)
    plt.close(fig)


def write_report(res, cv, best, chosen, importance, pred, card) -> None:
    L = ["# Model Report — Improved Next-Month Price Forecast", "",
         "Generated by `src/models/train.py`. Do not edit by hand; re-run the "
         "script instead.", "",
         "## Setup", "",
         "- Target: change in price, `log(next month / last price)`; the "
         "forecast is `last price × exp(change)`.",
         "- Rows: identical to the Class 3 baseline (maize and dry beans, "
         "non-camp markets).",
         f"- Tuning: time-series cross-validation inside the training period "
         f"(validate on each of {CV_YEARS[0]}–{CV_YEARS[-1]}, train on all "
         "earlier years). Score: MAE in RWF/kg.",
         "- Model choice: lowest MAE on validation (2024). Test (Jan 2025 – "
         "Aug 2026) is scored once, after refitting on train + validation.",
         "", "## Tuned settings (best cross-validation MAE)", "",
         "| Model | Features | Best settings | CV MAE (RWF/kg) |",
         "| --- | --- | --- | --- |"]
    for name, r in best.iterrows():
        L.append(f"| {name} | {MODEL_SPECS[name][2]} | `{r['params']}` | "
                 f"{r['cv_mae']:.1f} |")

    for split in ["validation", "test"]:
        L += ["", f"## Results — {split} set", "",
              "| Crop | Model | MAE | RMSE | MAPE | Bias | MAE vs last value |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for crop in ["all"] + list(CROP_LABEL):
            part = res[(res["split"] == split) & (res["crop"] == crop)]
            ref = part.loc[part["model"] == "last_value", "MAE"].iloc[0]
            label = "Both" if crop == "all" else CROP_LABEL[crop]
            for _, r in part.iterrows():
                mark = "**" if r["model"] == chosen else ""
                L.append(f"| {label} | {mark}{r['model']}{mark} | {r['MAE']:.1f} | "
                         f"{r['RMSE']:.1f} | {r['MAPE_%']:.1f}% | "
                         f"{r['bias']:+.1f} | "
                         f"{(r['MAE'] - ref) / ref * 100:+.1f}% |")

    L += ["", f"## Chosen model: `{chosen}`", "",
          f"Settings: `{json.dumps(card['params'])}`. Saved to "
          "`models/forecast_model.joblib` (refitted on train + validation) "
          "with its feature list in `models/forecast_model.json`.", "",
          "### Feature importance (validation 2024)", "",
          "| Feature | Importance | Std |", "| --- | --- | --- |"]
    for _, r in importance.head(15).iterrows():
        L.append(f"| `{r['feature']}` | {r['importance']:.4f} | {r['std']:.4f} |")

    test = pred[pred["split"] == "test"].copy()
    test["err_new"] = (test[f"pred_{chosen}"] - test["target"]).abs()
    test["err_last"] = (test["pred_last_value"] - test["target"]).abs()
    test["month"] = test["target_date"].dt.month
    L += ["", "### Error by target month (test set, both crops)", "",
          "| Month | Rows | MAE new model | MAE last value |",
          "| --- | --- | --- | --- |"]
    for mo, g in test.groupby("month"):
        L.append(f"| {mo} | {len(g)} | {g['err_new'].mean():.1f} | "
                 f"{g['err_last'].mean():.1f} |")
    win = float((test["err_new"] < test["err_last"]).mean() * 100)
    L += ["", f"The new model is closer than last value on {win:.0f}% of test "
          "rows.", "", "### Largest test errors", "",
          "| Crop | Market | Month | Actual | New model | Last value |",
          "| --- | --- | --- | --- | --- | --- |"]
    for _, r in test.nlargest(8, "err_new").iterrows():
        L.append(f"| {CROP_LABEL[r['commodity_key']]} | {r['market']} | "
                 f"{r['target_date']:%Y-%m} | {r['target']:.0f} | "
                 f"{r[f'pred_{chosen}']:.0f} | {r['pred_last_value']:.0f} |")
    L += ["", "Figures: `docs/figures/model_maize.png`, "
          "`docs/figures/model_beans_dry.png`, "
          "`docs/figures/feature_importance.png`.", ""]
    (DOCS / "model_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
