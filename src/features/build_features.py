"""Build the modelling table (Class 4: feature engineering).

One row = one market and crop at feature month t, with the target price at
month t+1. Every feature uses only information published by the end of
month t:
- price features use months <= t;
- national median at month t uses other markets' prices from the same month;
- rainfall, NDVI and exchange rate use month t (lag 0);
- CPI, neighbour prices and world prices use month t-1 (lag 1);
- calendar features describe the target month, which is known in advance.

Run from the project root (after the two cleaning scripts):
    python src/features/build_features.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "Data" / "processed"
PRICES = PROC / "wfp_prices_clean.csv"
EXTERNAL = PROC / "external_market_monthly.csv"
OUT = PROC / "features.csv"

CROPS = {"maize": "maize", "beans_dry": "beans"}   # our key -> neighbour key
MAX_GAP_MONTHS = 2
TRAIN_END = pd.Timestamp("2023-12-01")
VALID_END = pd.Timestamp("2024-12-01")
NEIGHBORS = ["uga", "bdi", "ken", "cod"]           # Tanzania ends in 2022

PRICE_FEATURES = [
    "f_log_price",        # log of last observed price (price level)
    "f_months_since_obs", # 0 = observed this month
    "f_mom1",             # change over the last month
    "f_mom3",             # change over the last 3 months
    "f_yoy",              # change over the last 12 months
    "f_vol6",             # volatility of monthly changes, last 6 months
    "f_season_ly",        # this market's change into the target month, last year
    "f_rel_nat",          # market price vs national median this month
    "f_nat_mom1",         # national median change over the last month
    "f_nat_season_ly",    # national change into the target month, last year
    "f_is_beans",
]
CAL_FEATURES = ["f_month_sin", "f_month_cos", "f_harvest", "f_lean"]
EXT_FEATURES = [
    "f_rain_anom", "f_rain3m_anom", "f_ndvi_anom",          # lag 0, district
    "f_fx_mom1", "f_fx_yoy",                               # lag 0, national
    "f_cpi_food_mom", "f_cpi_food_yoy", "f_cpi_cereal_yoy", # lag 1
    "f_nb_uga_rel", "f_nb_bdi_rel", "f_nb_ken_rel", "f_nb_cod_rel",  # lag 1
    "f_nb_uga_mom",
    "f_wb_maize_mom3", "f_wb_oil_mom3", "f_wb_urea_mom3",   # lag 1
]


def safe_log_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return np.log(a / b)


def national_medians(prices: pd.DataFrame) -> pd.DataFrame:
    """Median price per crop and month across non-camp markets."""
    nat = (prices.groupby(["commodity_key", "date"])["price"].median()
           .rename("nat").reset_index())
    full = []
    for crop, g in nat.groupby("commodity_key"):
        s = g.set_index("date")["nat"].asfreq("MS")
        full.append(pd.DataFrame({"commodity_key": crop, "date": s.index,
                                  "nat": s.values}))
    return pd.concat(full, ignore_index=True)


def price_rows(prices: pd.DataFrame, nat: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for (crop, market_id), g in prices.groupby(["commodity_key", "market_id"]):
        g = g.set_index("date").sort_index()
        p = g["price"].asfreq("MS")
        idx = np.arange(len(p))
        obs_pos = pd.Series(np.where(p.notna(), idx, np.nan),
                            index=p.index).ffill(limit=MAX_GAP_MONTHS)
        last = p.ffill(limit=MAX_GAP_MONTHS)
        logp = np.log(p)
        r = pd.DataFrame(index=p.index)
        r["last_price"] = last
        r["target"] = p.shift(-1)
        r["f_log_price"] = np.log(last)
        r["f_months_since_obs"] = idx - obs_pos
        r["f_mom1"] = safe_log_ratio(last, p.shift(1))
        r["f_mom3"] = safe_log_ratio(last, p.shift(3))
        r["f_yoy"] = safe_log_ratio(last, p.shift(12))
        r["f_vol6"] = logp.diff().rolling(6, min_periods=3).std()
        r["f_season_ly"] = safe_log_ratio(p.shift(11), p.shift(12))
        r["commodity_key"] = crop
        r["market_id"] = market_id
        r["market"] = g["market"].iloc[0]
        parts.append(r.reset_index(names="date"))
    rows = pd.concat(parts, ignore_index=True)

    n = nat.sort_values(["commodity_key", "date"]).copy()
    gn = n.groupby("commodity_key")["nat"]
    n["nat_prev"] = gn.shift(1)
    n["nat_ly_t11"] = gn.shift(11)
    n["nat_ly_t12"] = gn.shift(12)
    rows = rows.merge(n, on=["commodity_key", "date"], how="left")
    rows["f_rel_nat"] = safe_log_ratio(rows["last_price"], rows["nat"])
    rows["f_nat_mom1"] = safe_log_ratio(rows["nat"], rows["nat_prev"])
    rows["f_nat_season_ly"] = safe_log_ratio(rows["nat_ly_t11"],
                                             rows["nat_ly_t12"])
    rows["f_is_beans"] = (rows["commodity_key"] == "beans_dry").astype(int)
    return rows


def national_external(ext: pd.DataFrame) -> pd.DataFrame:
    """Monthly national series turned into lagged change features."""
    nat_cols = ([c for c in ext.columns if c.startswith(("cpi_", "nb_", "wb_"))
                 and not c.endswith("_filled")] + ["fx_rwf_per_usd"])
    m = (ext.drop_duplicates("date").set_index("date")[nat_cols]
         .sort_index().asfreq("MS"))
    f = pd.DataFrame(index=m.index)
    fx = m["fx_rwf_per_usd"]
    f["f_fx_mom1"] = safe_log_ratio(fx, fx.shift(1))
    f["f_fx_yoy"] = safe_log_ratio(fx, fx.shift(12))
    food, cereal = m["cpi_rural_food"], m["cpi_rural_cereals"]
    f["f_cpi_food_mom"] = safe_log_ratio(food.shift(1), food.shift(2))
    f["f_cpi_food_yoy"] = safe_log_ratio(food.shift(1), food.shift(13))
    f["f_cpi_cereal_yoy"] = safe_log_ratio(cereal.shift(1), cereal.shift(13))
    for name, col in [("maize", "wb_maize_usd_mt"),
                      ("oil", "wb_crude_oil_usd_bbl"),
                      ("urea", "wb_urea_usd_mt")]:
        f[f"f_wb_{name}_mom3"] = safe_log_ratio(m[col].shift(1), m[col].shift(4))
    # Neighbour prices in RWF, lagged 1 month (kept per crop for matching).
    for country in NEIGHBORS:
        for crop in set(CROPS.values()):
            col = f"nb_{country}_{crop}_usd_kg"
            f[f"nb_rwf_{country}_{crop}"] = (m[col] * fx).shift(1)
            if country == "uga":
                f[f"nb_mom_uga_{crop}"] = safe_log_ratio(m[col].shift(1),
                                                         m[col].shift(2))
    return f.reset_index(names="date")


def main() -> None:
    prices = pd.read_csv(PRICES, parse_dates=["date"])
    prices = prices[prices["commodity_key"].isin(CROPS) & ~prices["is_camp"]]
    ext = pd.read_csv(EXTERNAL, parse_dates=["date"])

    nat = national_medians(prices)
    rows = price_rows(prices, nat)

    # Target month and calendar (known in advance).
    rows["target_date"] = rows["date"] + pd.DateOffset(months=1)
    tm = rows["target_date"].dt.month
    rows["f_month_sin"] = np.sin(2 * np.pi * tm / 12)
    rows["f_month_cos"] = np.cos(2 * np.pi * tm / 12)
    rows["f_harvest"] = tm.isin([12, 1, 2, 6, 7]).astype(int)
    rows["f_lean"] = tm.isin([3, 4, 5, 9, 10, 11]).astype(int)

    # District-level external data at month t (lag 0).
    local = ext[["market_id", "date", "rain_anom_pct", "rain_3m_anom_pct",
                 "ndvi_anom_pct"]].rename(columns={
                     "rain_anom_pct": "f_rain_anom",
                     "rain_3m_anom_pct": "f_rain3m_anom",
                     "ndvi_anom_pct": "f_ndvi_anom"})
    rows = rows.merge(local, on=["market_id", "date"], how="left")

    # National external data (lags applied inside national_external).
    rows = rows.merge(national_external(ext), on="date", how="left")
    for country in NEIGHBORS:
        rwf = np.where(rows["commodity_key"] == "maize",
                       rows[f"nb_rwf_{country}_maize"],
                       rows[f"nb_rwf_{country}_beans"])
        rows[f"f_nb_{country}_rel"] = np.log(rwf / rows["nat"])
    rows["f_nb_uga_mom"] = np.where(rows["commodity_key"] == "maize",
                                    rows["nb_mom_uga_maize"],
                                    rows["nb_mom_uga_beans"])

    rows["split"] = np.select(
        [rows["target_date"] <= TRAIN_END, rows["target_date"] <= VALID_END],
        ["train", "validation"], default="test")
    rows = rows[rows["target"].notna() & rows["last_price"].notna()]

    keep = (["commodity_key", "market_id", "market", "date", "target_date",
             "split", "last_price", "target"]
            + PRICE_FEATURES + CAL_FEATURES + EXT_FEATURES)
    rows = rows[keep].rename(columns={"date": "feature_date"})
    rows = rows.replace([np.inf, -np.inf], np.nan)
    rows.to_csv(OUT, index=False, date_format="%Y-%m-%d")

    missing = (rows[PRICE_FEATURES + CAL_FEATURES + EXT_FEATURES]
               .isna().mean().mul(100).round(1))
    (PROC / "features_metadata.json").write_text(json.dumps({
        "rows": int(len(rows)),
        "rows_per_split": {c: g["split"].value_counts().to_dict()
                           for c, g in rows.groupby("commodity_key")},
        "price_features": PRICE_FEATURES,
        "calendar_features": CAL_FEATURES,
        "external_features": EXT_FEATURES,
        "missing_pct": missing.to_dict(),
    }, indent=2), encoding="utf-8")
    print(f"rows: {len(rows):,}")
    print(rows.groupby(["commodity_key", "split"]).size().to_string())
    print(missing[missing > 0].to_string())


if __name__ == "__main__":
    main()
