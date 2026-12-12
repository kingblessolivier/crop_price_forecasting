"""Clean the external datasets into monthly tables (Class 2 rules, for Class 4).

Datasets cleaned:
- CHIRPS rainfall (10-day, district)      -> rainfall_monthly.csv
- MODIS NDVI vegetation (10-day, district) -> ndvi_monthly.csv
- NISR Consumer Price Index (national)     -> cpi_monthly.csv
- World Bank exchange rate (national)      -> fx_monthly.csv
- WFP neighbour-country prices (USD)       -> neighbors_monthly.csv
- World Bank Pink Sheet (global prices)    -> pinksheet_monthly.csv
- Market -> district code lookup           -> market_district_map.csv
- Everything joined per market and month   -> external_market_monthly.csv

Course rules applied: raw files are never modified; every decision is logged
(issue -> evidence -> decision); checksums and versions are recorded; no
values are invented (gaps stay empty and are counted); no lags are applied
here, but each column gets a recommended publication lag so the feature step
uses only information available at forecast time.

Run from the project root:
    python src/data/clean_external.py
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "Data" / "External_data"
OUT = ROOT / "Data" / "processed"
DOCS = ROOT / "docs"

RAIN_FILE = EXT / "rainfall" / "rwa-rainfall-subnat-full.csv"
NDVI_FILE = EXT / "ndvi" / "rwa-ndvi-subnat-full.csv"
CPI_FILE = EXT / "cpi" / "CPI_time_series_October_2026.xls"
FX_FILE = EXT / "rtfx" / "RWA_RTFX_mkt_2007_2026-12-08.csv"
FX_DUP_FILE = (EXT / "Exxhange_rates" / "RWA_RTFX_mkt_2007_2026-12-08"
               / "RWA_RTFX_mkt_2007_2026-12-08.csv")
FX_FILE_DATE = pd.Timestamp("2026-12-08")
PINK_FILE = EXT / "pinksheet" / "CMO-Historical-Data-Monthly.xlsx"
ADMIN_FILE = EXT / "admin" / "rwa_admin_boundaries.xlsx"
NEIGHBOR_FILES = {c: EXT / "neighbors" / f"wfp_food_prices_{c}.csv"
                  for c in ["uga", "bdi", "ken", "cod", "tza"]}
WFP_CLEAN = OUT / "wfp_prices_clean.csv"

START = pd.Timestamp("2006-01-01")   # two years before prices start, for lags
END = pd.Timestamp("2026-12-01")

# Markets whose district is missing in the WFP file, fixed by location.
MANUAL_DISTRICT = {"Gisenyi": "Rubavu"}

# Short gaps in monthly national series may be carried forward (past only).
MAX_FILL_MONTHS = 3

# Rwanda farming calendar (FEWS NET seasonal calendar, typical year).
# Season A: planting Sep-Oct, harvest Dec-Feb. Season B: planting Feb-Mar,
# harvest Jun-Jul. Season C: marshland season Jul-Aug.
SEASON_OF_MONTH = {9: "A", 10: "A", 11: "A", 12: "A", 1: "A", 2: "A",
                   3: "B", 4: "B", 5: "B", 6: "B", 7: "C", 8: "C"}
HARVEST_MONTHS = {12, 1, 2, 6, 7}
LEAN_MONTHS = {3, 4, 5, 9, 10, 11}

# Neighbour commodities treated as the same product as ours.
NEIGHBOR_CROPS = {
    "maize": ["Maize", "Maize (white)", "Maize (white, dry)"],
    "beans": ["Beans", "Beans (dry)"],
}

PINK_SERIES = {
    "Maize": "wb_maize_usd_mt",
    "Sorghum": "wb_sorghum_usd_mt",
    "Wheat, US HRW": "wb_wheat_usd_mt",
    "Rice, Thai 5%": "wb_rice_usd_mt",
    "Crude oil, average": "wb_crude_oil_usd_bbl",
    "Urea": "wb_urea_usd_mt",
    "DAP": "wb_dap_usd_mt",
}

CPI_SHEETS = {"All Rwanda": "national", "Urban": "urban", "Rural": "rural"}
CPI_ITEMS = {"00": "general", "01": "food", "01.1.1": "cereals"}

# Months to wait before a value can be used as a feature (publication delay).
RECOMMENDED_LAG = {
    "rain": 0,       # CHIRPS preliminary data is out within days of month end
    "ndvi": 0,       # MODIS 10-day composites are out within about 2 weeks
    "fx": 0,         # monthly average known at month end
    "cpi": 1,        # NISR publishes month t CPI around mid-month t+1
    "nb": 1,         # WFP neighbour prices appear with about a month's delay
    "wb": 1,         # Pink Sheet for month t is published early in month t+1
    "cal": 0,        # calendar is known in advance
}

log: list[dict] = []
checksums: dict[str, str] = {}


def record(dataset: str, issue: str, evidence: str, decision: str) -> None:
    log.append({"step": len(log) + 1, "dataset": dataset, "issue": issue,
                "evidence": evidence, "decision": decision})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    checksums[str(path.relative_to(ROOT)).replace("\\", "/")] = h.hexdigest()
    return h.hexdigest()


def month(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp()


def clip_period(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    return df[(df[col] >= START) & (df[col] <= END)].copy()


# --------------------------------------------------------------------- admin
def district_lookup() -> pd.DataFrame:
    sha256(ADMIN_FILE)
    a = pd.read_excel(ADMIN_FILE, sheet_name="rwa_admin2")
    return a[["adm2_name", "adm2_srcid", "adm1_name", "adm1_srcid"]].rename(
        columns={"adm2_name": "district", "adm2_srcid": "adm2_code",
                 "adm1_name": "province", "adm1_srcid": "adm1_code"})


def market_map(districts: pd.DataFrame) -> pd.DataFrame:
    m = (pd.read_csv(WFP_CLEAN, usecols=["market_id", "market", "admin1",
                                         "admin2", "latitude", "longitude",
                                         "is_camp"])
         .drop_duplicates("market_id"))
    missing = m["admin2"].str.contains("not available")
    fixed = m.loc[missing, "market"].map(MANUAL_DISTRICT)
    m.loc[missing, "admin2"] = fixed
    record("Market map", "Market without a district",
           f"{int(missing.sum())} market(s) have admin2 'Administrative unit not "
           f"available': {', '.join(m.loc[missing, 'market'])} "
           f"(lat {m.loc[missing, 'latitude'].iloc[0]}, "
           f"lon {m.loc[missing, 'longitude'].iloc[0]})",
           "Assign by location: Gisenyi is the main town of Rubavu district")
    m = m.merge(districts, left_on="admin2", right_on="district", how="left")
    unmatched = int(m["adm2_code"].isna().sum())
    if unmatched:
        raise ValueError(f"{unmatched} markets did not match a district")
    record("Market map", "Join key between prices and rainfall/NDVI",
           f"All {len(m)} markets matched one of {districts['district'].nunique()} "
           "official districts by name",
           "Use the district code (e.g. RW11) to join rainfall and NDVI")
    return m[["market_id", "market", "is_camp", "province", "adm1_code",
              "district", "adm2_code", "latitude", "longitude"]]


# ------------------------------------------------------------ rainfall/NDVI
def combine_split_districts(df: pd.DataFrame, value_cols: list[str],
                            name: str) -> pd.DataFrame:
    """One district code (RW36, Rusizi) has two polygons: pixel-weighted mean."""
    df = df[df["adm_level"] == 2].copy()
    dup_codes = df.loc[df.duplicated(["PCODE", "date"]), "PCODE"].unique()
    pixels = (df[df["PCODE"].isin(dup_codes)]
              .groupby("adm_id")["n_pixels"].first().astype(int).to_dict())
    record(name, "District code appears twice",
           f"Code(s) {', '.join(dup_codes)} have two areas (adm_id: pixels "
           f"{pixels}) on the same dates",
           "Combine into one value per district and date, weighted by pixels")
    w = df["n_pixels"]
    agg = df[value_cols].mul(w, axis=0)
    agg[["PCODE", "date"]] = df[["PCODE", "date"]]
    agg["n_pixels"] = w
    extra = {}
    if "version" in df:
        extra["prelim"] = df["version"].eq("prelim")
        agg["prelim"] = extra["prelim"]
    g = agg.groupby(["PCODE", "date"])
    out = g[value_cols].sum().div(g["n_pixels"].sum(), axis=0)
    if "prelim" in agg:
        out["prelim"] = g["prelim"].any()
    return out.reset_index()


def rainfall() -> pd.DataFrame:
    sha256(RAIN_FILE)
    raw = pd.read_csv(RAIN_FILE, parse_dates=["date"])
    record("Rainfall", "Raw structure",
           f"{len(raw):,} rows of 10-day rainfall (mm), "
           f"{raw['date'].min():%Y-%m} to {raw['date'].max():%Y-%m}, province "
           f"and district levels; no exact duplicates "
           f"({int(raw.duplicated().sum())})",
           "Use district level (30 districts) so each market gets local rain")
    d = combine_split_districts(raw, ["rfh", "rfh_avg"], "Rainfall")
    d["date"] = month(d["date"])
    g = d.groupby(["PCODE", "date"])
    m = pd.DataFrame({
        "rain_mm": g["rfh"].sum(),
        "rain_avg_mm": g["rfh_avg"].sum(),
        "rain_n_dekads": g.size(),
        "rain_prelim": g["prelim"].any(),
    }).reset_index()
    incomplete = int((m["rain_n_dekads"] != 3).sum())
    record("Rainfall", "10-day periods per month",
           f"{incomplete} district-months do not have exactly 3 periods",
           "Monthly rain = sum of the 3 periods; incomplete months left empty")
    m.loc[m["rain_n_dekads"] != 3, ["rain_mm", "rain_avg_mm"]] = np.nan
    m = m.sort_values(["PCODE", "date"])
    m["rain_anom_pct"] = 100 * m["rain_mm"] / m["rain_avg_mm"]
    roll = m.groupby("PCODE")[["rain_mm", "rain_avg_mm"]].rolling(
        3, min_periods=3).sum().reset_index(level=0, drop=True)
    m["rain_3m_mm"] = roll["rain_mm"]
    m["rain_3m_anom_pct"] = 100 * roll["rain_mm"] / roll["rain_avg_mm"]
    neg = int((m["rain_mm"] < 0).sum())
    record("Rainfall", "Range check",
           f"{neg} negative monthly totals; max {m['rain_mm'].max():.0f} mm",
           "Values are physically plausible; no change")
    n_prelim = int(m["rain_prelim"].sum())
    record("Rainfall", "Preliminary values",
           f"{n_prelim} district-months contain preliminary periods "
           f"(from {m.loc[m['rain_prelim'], 'date'].min():%Y-%m})",
           "Keep and flag (rain_prelim). They fall after the test period")
    record("Rainfall", "Anomaly features",
           "Source gives a long-term average per period (rfh_avg)",
           "Add rain_anom_pct (month vs normal) and 3-month total and anomaly. "
           "The 3-month window looks back only")
    m = m.rename(columns={"PCODE": "adm2_code"})
    return clip_period(m)


def ndvi() -> pd.DataFrame:
    sha256(NDVI_FILE)
    raw = pd.read_csv(NDVI_FILE, parse_dates=["date"])
    record("NDVI", "Raw structure",
           f"{len(raw):,} rows of 10-day NDVI, {raw['date'].min():%Y-%m} to "
           f"{raw['date'].max():%Y-%m}; no exact duplicates "
           f"({int(raw.duplicated().sum())})",
           "Use district level (30 districts)")
    d = combine_split_districts(raw, ["vim", "vim_avg"], "NDVI")
    d["date"] = month(d["date"])
    g = d.groupby(["PCODE", "date"])
    m = pd.DataFrame({
        "ndvi": g["vim"].mean(),
        "ndvi_avg": g["vim_avg"].mean(),
        "ndvi_n_dekads": g.size(),
    }).reset_index()
    short = int((m["ndvi_n_dekads"] < 3).sum())
    record("NDVI", "Missing 10-day periods",
           f"{short} district-months have fewer than 3 periods",
           "Monthly NDVI = mean of available periods; count kept in "
           "ndvi_n_dekads so the model step can judge them")
    m["ndvi_anom_pct"] = 100 * m["ndvi"] / m["ndvi_avg"]
    bad = int(((m["ndvi"] < -1) | (m["ndvi"] > 1)).sum())
    record("NDVI", "Range check", f"{bad} values outside the valid range -1 to 1",
           "No change needed")
    m = m.rename(columns={"PCODE": "adm2_code"})
    return clip_period(m)


# ----------------------------------------------------------------------- CPI
def cpi() -> pd.DataFrame:
    sha256(CPI_FILE)
    series = {}
    for sheet, area in CPI_SHEETS.items():
        d = pd.read_excel(CPI_FILE, sheet_name=sheet, header=None)
        dates = month(pd.Series(d.iloc[3, 5:].values))
        codes = d.iloc[:, 2].astype(str).str.strip()
        for code, item in CPI_ITEMS.items():
            row = d[codes == code]
            if len(row) != 1:
                raise ValueError(f"CPI {sheet}: expected one row for {code}")
            vals = pd.to_numeric(row.iloc[0, 5:], errors="coerce").values
            series[f"cpi_{area}_{item}"] = pd.Series(vals, index=dates.values)
    out = pd.DataFrame(series)
    out.index.name = "date"
    out = out.reset_index()
    gaps = int((out["date"].diff().dt.days > 31).sum())
    record("CPI", "Workbook layout",
           "Excel tables with titles, weights and one column per month; "
           "3 areas (national, urban, rural)",
           f"Extract general, food and bread & cereals indices "
           f"({len(series)} series)")
    record("CPI", "Coverage",
           f"{out['date'].min():%Y-%m} to {out['date'].max():%Y-%m}, "
           f"{len(out)} months, {gaps} gaps, "
           f"{int(out.isna().sum().sum())} missing values. Last header date is "
           "2026-10-10 instead of the 1st",
           "Normalise dates to the 1st of the month. 2008 has no CPI: left "
           "empty, models using CPI start in 2009")
    record("CPI", "Publication delay",
           "Month t CPI is published by NISR during month t+1",
           "Recommended lag 1 month in the feature step")
    return clip_period(out)


# ------------------------------------------------------------ exchange rate
def exchange_rate() -> pd.DataFrame:
    h1, h2 = sha256(FX_FILE), sha256(FX_DUP_FILE)
    record("Exchange rate", "Duplicate folders",
           "rtfx/ and Exxhange_rates/ hold the same file "
           f"(SHA-256 equal: {h1 == h2}); 2026-11-17 and 2026-12-08 versions",
           "Use rtfx/ 2026-12-08 (latest); raw folders left as they are")
    d = pd.read_csv(FX_FILE, parse_dates=["price_date"])
    spread = d.groupby("price_date")["exchange_rate_unofficial"].agg(
        lambda s: s.max() - s.min()).max()
    record("Exchange rate", "Market-level rows",
           f"{d['mkt_name'].nunique()} markets, but the rate is identical in "
           f"every market each month (max spread {spread:.2f} RWF)",
           "Keep one national series (RWF per USD)")
    out = (d.groupby("price_date")["exchange_rate_unofficial"].first()
           .rename("fx_rwf_per_usd").reset_index()
           .rename(columns={"price_date": "date"}))
    out["date"] = month(out["date"])
    out["fx_partial_month"] = out["date"] == FX_FILE_DATE.to_period("M").to_timestamp()
    record("Exchange rate", "Current month",
           f"File dated {FX_FILE_DATE:%Y-%m-%d} includes December 2026, an "
           "unfinished month",
           "Keep and flag (fx_partial_month); after the test period")
    return clip_period(out)


# ---------------------------------------------------------------- neighbours
def neighbors() -> pd.DataFrame:
    parts = []
    for country, path in NEIGHBOR_FILES.items():
        sha256(path)
        d = pd.read_csv(path, low_memory=False)
        d = d[d["date"].astype(str).str[0].str.isdigit()]   # drop HXL tag row
        d = d[(d["pricetype"] == "Retail") & (d["unit"] == "KG")]
        for crop, names in NEIGHBOR_CROPS.items():
            s = d[d["commodity"].isin(names)].copy()
            s["usdprice"] = pd.to_numeric(s["usdprice"], errors="coerce")
            s = s[s["usdprice"] > 0]
            s["date"] = month(s["date"])
            g = s.groupby("date")
            parts.append(pd.DataFrame({
                "country": country, "crop": crop,
                "price_usd_kg": g["usdprice"].median(),
                "n_markets": g["market"].nunique(),
            }).reset_index())
    long = pd.concat(parts, ignore_index=True)
    cov = long.groupby(["country", "crop"])["date"].agg(["min", "max"])
    cov_txt = "; ".join(f"{c} {k} {r['min']:%Y-%m}..{r['max']:%Y-%m}"
                        for (c, k), r in cov.iterrows())
    record("Neighbours", "Different currencies and product names",
           "Prices in BIF, CDF, KES, TZS, UGX; maize and beans appear under "
           "several names and varieties",
           "Use WFP's USD price; keep retail, per-kg, plain maize "
           f"({', '.join(NEIGHBOR_CROPS['maize'])}) and beans "
           f"({', '.join(NEIGHBOR_CROPS['beans'])}); other varieties excluded")
    record("Neighbours", "Many markets per country",
           "Each country has many markets with their own outliers",
           "One national value per month = median USD price across markets "
           "(robust to single bad prices); n_markets kept")
    record("Neighbours", "Coverage", cov_txt,
           "Tanzania ends in 2022, so it cannot help in the test period; kept "
           "for completeness, excluded from the MVP features")
    wide = long.pivot_table(index="date", columns=["country", "crop"],
                            values="price_usd_kg")
    wide.columns = [f"nb_{c}_{k}_usd_kg" for c, k in wide.columns]
    wide = wide.reindex(pd.date_range(wide.index.min(), END, freq="MS"))
    wide.index.name = "date"
    value_cols = list(wide.columns)
    filled_total, still_missing = 0, {}
    for col in value_cols:
        before = wide[col].isna()
        wide[col] = wide[col].ffill(limit=MAX_FILL_MONTHS)
        flag = col.replace("_usd_kg", "_filled")
        wide[flag] = before & wide[col].notna()
        filled_total += int(wide[flag].sum())
    wide = wide.reset_index()
    window = wide[(wide["date"] >= "2008-01-01") & (wide["date"] <= "2026-08-01")]
    still_missing = {c: int(window[c].isna().sum()) for c in value_cols
                     if window[c].isna().any()}
    record("Neighbours", "Short gaps in monthly series",
           f"Gaps of 1-24 months; {filled_total} country-months filled by "
           f"carrying the last value forward (at most {MAX_FILL_MONTHS} months)",
           "Carry forward only (uses the past, never the future); each filled "
           "value flagged in nb_<country>_<crop>_filled. Longer gaps stay "
           "empty for the train-only imputer. Months still empty "
           f"(2008-01 to 2026-08): {still_missing}")
    return clip_period(wide), clip_period(long)


# ---------------------------------------------------------------- pink sheet
def pinksheet() -> pd.DataFrame:
    sha256(PINK_FILE)
    p = pd.read_excel(PINK_FILE, sheet_name="Monthly Prices", header=None)
    header = p.iloc[4].astype(str).str.strip()
    data = p.iloc[6:].copy()
    data = data[data.iloc[:, 0].astype(str).str.match(r"^\d{4}M\d{2}$")]
    out = pd.DataFrame({"date": pd.to_datetime(
        data.iloc[:, 0].str.replace("M", "-") + "-01")})
    for name, col in PINK_SERIES.items():
        idx = header[header == name].index
        if len(idx) != 1:
            raise ValueError(f"Pink Sheet: column {name!r} not found once")
        out[col] = pd.to_numeric(data[idx[0]], errors="coerce").values
    out = clip_period(out)
    test_end = pd.Timestamp("2026-08-01")
    for col in list(PINK_SERIES.values()):
        last = out.loc[out[col].notna(), "date"].max()
        if last < test_end:
            out = out.drop(columns=col)
            record("Pink Sheet", f"Series {col} stops early",
                   f"Last value {last:%Y-%m}, before the end of the test period",
                   "Dropped: a feature that is missing in the test period "
                   "cannot be used")
    record("Pink Sheet", "Wide global table",
           f"{header.notna().sum()} commodities from 1960; missing values "
           "shown as a special character",
           f"Keep {out.shape[1] - 1} series relevant to food prices and "
           f"transport/fertilizer costs; special characters become empty "
           f"({int(out.isna().sum().sum())} empty cells after 2006)")
    return out


# --------------------------------------------------------------------- join
def join_all(mmap, rain, veg, cpi_df, fx, nb_wide, pink) -> pd.DataFrame:
    months = pd.date_range(START, END, freq="MS")
    grid = (pd.MultiIndex.from_product([mmap["market_id"], months],
                                       names=["market_id", "date"])
            .to_frame(index=False)
            .merge(mmap, on="market_id"))
    out = (grid.merge(rain, on=["adm2_code", "date"], how="left")
               .merge(veg, on=["adm2_code", "date"], how="left")
               .merge(cpi_df, on="date", how="left")
               .merge(fx, on="date", how="left")
               .merge(nb_wide, on="date", how="left")
               .merge(pink, on="date", how="left"))
    mo = out["date"].dt.month
    out["cal_month"] = mo
    out["cal_season"] = mo.map(SEASON_OF_MONTH)
    out["cal_is_harvest"] = mo.isin(HARVEST_MONTHS)
    out["cal_is_lean"] = mo.isin(LEAN_MONTHS)
    record("Calendar", "Farming seasons not in any dataset",
           "Prices usually fall at harvest and rise in the lean season; no "
           "file states the season",
           "Add cal_season (A Sep-Feb, B Mar-Jun, C Jul-Aug), cal_is_harvest "
           "(Dec-Feb, Jun-Jul) and cal_is_lean (Mar-May, Sep-Nov) from the "
           "FEWS NET Rwanda seasonal calendar. Fixed by month, so no leakage")
    if out.duplicated(["market_id", "date"]).any():
        raise ValueError("Join created duplicate market-months")
    record("Joined table", "One table for modelling",
           f"{mmap['market_id'].nunique()} markets x {len(months)} months "
           f"({START:%Y-%m} to {END:%Y-%m}) = {len(out):,} rows; no duplicate "
           "market-months",
           "Rainfall and NDVI joined by district code; CPI, exchange rate, "
           "neighbour and global prices joined by month")
    return out


def missing_summary(df: pd.DataFrame, cols: list[str],
                    start: str = "2008-01-01", end: str = "2026-08-01") -> dict:
    p = df[(df["date"] >= start) & (df["date"] <= end)]
    return {c: round(float(p[c].isna().mean() * 100), 1) for c in cols}


def write_docs(meta: dict) -> None:
    L = ["# Data-Quality Log — External Data", "",
         "Generated by `src/data/clean_external.py`. Do not edit by hand; "
         "re-run the script instead.", "",
         "## Decisions (issue → evidence → decision)", "",
         "| # | Dataset | Issue | Evidence | Decision |",
         "| --- | --- | --- | --- | --- |"]
    for e in meta["log"]:
        L.append(f"| {e['step']} | {e['dataset']} | {e['issue']} | "
                 f"{e['evidence']} | {e['decision']} |")
    L += ["", "## Missing values in the joined table (Jan 2008 – Aug 2026)", "",
          "| Column | % missing | Recommended lag (months) |",
          "| --- | --- | --- |"]
    for c, v in meta["missing_pct_2008_2026_08"].items():
        L.append(f"| `{c}` | {v} | {meta['recommended_lag_months'][c]} |")
    L += ["", "## Raw file checksums (SHA-256)", "",
          "| File | SHA-256 |", "| --- | --- |"]
    for f, h in meta["raw_sha256"].items():
        L.append(f"| `{f}` | `{h}` |")
    L.append("")
    (DOCS / "external_data_quality_log.md").write_text("\n".join(L),
                                                       encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    districts = district_lookup()
    mmap = market_map(districts)
    rain = rainfall()
    veg = ndvi()
    cpi_df = cpi()
    fx = exchange_rate()
    nb_wide, nb_long = neighbors()
    pink = pinksheet()

    mmap.to_csv(OUT / "market_district_map.csv", index=False)
    rain.to_csv(OUT / "rainfall_monthly.csv", index=False, date_format="%Y-%m-%d")
    veg.to_csv(OUT / "ndvi_monthly.csv", index=False, date_format="%Y-%m-%d")
    cpi_df.to_csv(OUT / "cpi_monthly.csv", index=False, date_format="%Y-%m-%d")
    fx.to_csv(OUT / "fx_monthly.csv", index=False, date_format="%Y-%m-%d")
    nb_long.to_csv(OUT / "neighbors_monthly.csv", index=False,
                   date_format="%Y-%m-%d")
    pink.to_csv(OUT / "pinksheet_monthly.csv", index=False,
                date_format="%Y-%m-%d")

    joined = join_all(mmap, rain, veg, cpi_df, fx, nb_wide, pink)
    joined.to_csv(OUT / "external_market_monthly.csv", index=False,
                  date_format="%Y-%m-%d")

    value_cols = [c for c in joined.columns
                  if c.split("_")[0] in RECOMMENDED_LAG
                  and joined[c].dtype.kind == "f"
                  and not c.endswith("_n_dekads")]
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "period": [f"{START:%Y-%m}", f"{END:%Y-%m}"],
        "rows_joined": int(len(joined)),
        "raw_sha256": checksums,
        "recommended_lag_months": {c: RECOMMENDED_LAG[c.split("_")[0]]
                                   for c in value_cols},
        "missing_pct_2008_2026_08": missing_summary(joined, value_cols),
        "log": log,
    }
    (OUT / "external_metadata.json").write_text(json.dumps(meta, indent=2),
                                                encoding="utf-8")
    write_docs(meta)
    print(f"joined rows: {len(joined):,}  columns: {joined.shape[1]}")
    for c, v in meta["missing_pct_2008_2026_08"].items():
        print(f"  {c:<32} {v:>5}% missing")


if __name__ == "__main__":
    main()
