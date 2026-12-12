"""Clean the WFP Rwanda food price dataset (Class 2: Data Preparation for AI).

Course rules applied:
- The raw file is never modified; outputs go to Data/processed/.
- Every decision is logged as issue -> evidence -> decision.
- Outliers are FLAGGED, not deleted or replaced.
- Only confirmed exact duplicates are dropped.
- No imputation or interpolation here: missing months are filled later,
  inside a train-only pipeline, so no future information leaks into training.
- Raw file checksum and package versions are recorded for reproducibility.

Run from the project root:
    python src/data/clean_wfp.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "Data" / "wfp_food_prices_rwa.csv"
OUT_DIR = ROOT / "Data" / "processed"
DOCS_DIR = ROOT / "docs"

START_DATE = "2008-01-01"          # regular collection starts in 2008
OUTLIER_RATIO = 3.0                # flag if price > 3x or < 1/3 of national median
MIN_MARKETS_FOR_MEDIAN = 5         # need at least 5 markets to trust the median
JUMP_LOG_THRESHOLD = np.log(3.0)   # flag a >3x change vs the previous observation

# Chronological split (Class 2: split by time, never randomly).
TRAIN_END = "2023-12-01"
VALID_END = "2024-12-01"           # test = everything after this month

KEY = ["date", "market_id", "commodity", "unit", "pricetype"]

log: list[dict] = []


def record(issue: str, evidence: str, decision: str, rows_affected: int) -> None:
    """Add one entry to the data-quality log."""
    log.append(
        {
            "step": len(log) + 1,
            "issue": issue,
            "evidence": evidence,
            "decision": decision,
            "rows_affected": int(rows_affected),
        }
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snake(text: str) -> str:
    """'Beans (dry)' -> 'beans_dry'."""
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text.strip().lower())
    return text.strip("_")


def audit(df: pd.DataFrame) -> dict:
    """Profile the raw table before any change."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_per_column": {c: int(n) for c, n in df.isna().sum().items()},
        "exact_duplicates": int(df.duplicated().sum()),
        "key_duplicates": int(df.duplicated(subset=KEY + ["priceflag"]).sum()),
        "non_positive_prices": int((df["price"] <= 0).sum()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "markets": int(df["market_id"].nunique()),
        "commodities": int(df["commodity"].nunique()),
        "currencies": df["currency"].value_counts().to_dict(),
        "pricetypes": df["pricetype"].value_counts().to_dict(),
        "priceflags": df["priceflag"].value_counts().to_dict(),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- load
    raw_hash = sha256(RAW_FILE)
    df = pd.read_csv(RAW_FILE)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    raw_audit = audit(df)
    n_raw = len(df)

    # ------------------------------------------------- exact duplicates
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    record(
        "Exact duplicate rows",
        f"{n_dup} rows identical in every column",
        "Drop exact duplicates only (course rule)",
        n_dup,
    )

    n_keydup = int(df.duplicated(subset=KEY + ["priceflag"]).sum())
    record(
        "Duplicate observations on key (date, market, commodity, unit, price type)",
        f"{n_keydup} rows share the same key",
        "Nothing to remove; checked so later joins are one row per key",
        0,
    )

    # ------------------------------------------------------ missing values
    n_missing = int(df.isna().sum().sum())
    record(
        "Missing values",
        f"{n_missing} missing cells in the raw table",
        "No action needed. Months with no survey are not rows; they will be "
        "imputed later inside the train-only pipeline",
        0,
    )

    # --------------------------------------------------------- invalid price
    n_bad = int((df["price"] <= 0).sum())
    df = df[df["price"] > 0]
    record(
        "Zero or negative prices",
        f"{n_bad} rows with price <= 0",
        "Remove if any (a price must be positive)",
        n_bad,
    )

    # ------------------------------------------------------------- dates
    df["date"] = df["date"].dt.to_period("M").dt.to_timestamp()
    record(
        "Date convention",
        "All raw dates fall on the 15th of the month",
        "Convert to the first day of the month (monthly period) for clean joins "
        "with rainfall, NDVI, CPI and exchange-rate data",
        0,
    )

    # --------------------------------------------------------- price type
    wholesale = df[df["pricetype"] != "Retail"]
    n_wholesale = len(wholesale)
    n_wholesale_early = int((wholesale["date"] < START_DATE).sum())
    df = df[df["pricetype"] == "Retail"]
    record(
        "Mixed price types",
        f"{n_wholesale:,} wholesale rows (0.4%) versus {len(df):,} retail rows. "
        f"Wholesale covers only {wholesale['market'].nunique()} markets "
        f"({', '.join(sorted(wholesale['market'].unique()))}) and "
        f"{wholesale['commodity'].nunique()} commodities",
        "Keep retail only: the target users (households, farmers selling in "
        "local markets) face retail prices, and wholesale is too sparse to model",
        n_wholesale,
    )

    # ------------------------------------------------------ start date
    n_early = int((df["date"] < START_DATE).sum())
    df = df[df["date"] >= START_DATE]
    record(
        "Thin early history",
        f"All {n_wholesale_early} rows before 2008 are wholesale (Kigali only) "
        f"and were removed in the previous step. Retail data starts in "
        f"{df['date'].min():%B %Y}; {n_early} retail rows fall before {START_DATE[:4]}",
        "Start the dataset in January 2008. The date filter stays in the "
        "script as a safeguard if the raw file is updated",
        n_early,
    )

    # ---------------------------------------------------- name cleanup
    df["commodity_key"] = df["commodity"].map(snake)
    df["market_key"] = df["market"].map(snake)
    record(
        "Inconsistent text labels",
        "Commodity names contain spaces, brackets and capitals, "
        "e.g. 'Beans (dry)', 'Potatoes (Irish)'",
        "Add snake_case keys (commodity_key, market_key); original names kept",
        0,
    )

    # ---------------------------------------------------- camp markets
    df["is_camp"] = df["market"].str.contains("(Camp)", regex=False)
    camps = sorted(df.loc[df["is_camp"], "market"].unique())
    record(
        "Refugee-camp markets",
        f"{len(camps)} camp markets ({', '.join(camps)}). Names like "
        "'Kigeme' and 'Kigeme (Camp)' look like duplicates but have different "
        "market_id values (separate markets)",
        "Keep both; add is_camp flag so models can include or exclude camps",
        int(df["is_camp"].sum()),
    )

    # -------------------------------------------------- aggregated rows
    df["is_aggregate"] = df["priceflag"].str.contains("aggregate")
    n_agg = int(df["is_aggregate"].sum())
    record(
        "Aggregated (averaged) prices",
        f"{n_agg:,} rows have priceflag 'aggregate' or 'actual,aggregate' "
        "(from June 2020, mostly camp markets)",
        "Keep; add is_aggregate flag. Decide in modelling whether to use them",
        n_agg,
    )

    # ----------------------------------------------------- outlier flag
    # Cross-sectional rule: compare each price with the national median of the
    # same commodity and unit in the SAME month. Uses no future information.
    grp = df.groupby(["date", "commodity", "unit"])["price"]
    df["national_median"] = grp.transform("median")
    df["n_markets_month"] = grp.transform("size")
    df["ratio_to_median"] = df["price"] / df["national_median"]
    enough = df["n_markets_month"] >= MIN_MARKETS_FOR_MEDIAN
    df["flag_outlier"] = enough & (
        (df["ratio_to_median"] > OUTLIER_RATIO)
        | (df["ratio_to_median"] < 1 / OUTLIER_RATIO)
    )
    n_out = int(df["flag_outlier"].sum())
    top_out = df.loc[df["flag_outlier"], "commodity"].value_counts().head(4)
    top_out_txt = ", ".join(f"{k} {v}" for k, v in top_out.items())
    record(
        "Price outliers (likely data-entry or unit errors)",
        f"{n_out} rows priced more than {OUTLIER_RATIO:g}x above or below the "
        f"national median for the same commodity and month (median needs "
        f">= {MIN_MARKETS_FOR_MEDIAN} markets). Most are vegetables and fruit "
        f"({top_out_txt}), often near 1/3 of the median, which suggests a "
        "per-piece price recorded as per-kg",
        "Flag only (flag_outlier). Not deleted, not replaced (course rule). "
        "The modelling pipeline will decide how to treat them",
        n_out,
    )

    # ------------------------------------------------------ jump flag
    # Change versus the PREVIOUS observation of the same series (past only).
    series = ["market_id", "commodity", "unit"]
    df = df.sort_values(series + ["date"]).reset_index(drop=True)
    prev = df.groupby(series)["price"].shift(1)
    df["log_change_prev"] = np.log(df["price"] / prev)
    df["flag_jump"] = df["log_change_prev"].abs() > JUMP_LOG_THRESHOLD
    n_jump = int(df["flag_jump"].sum())
    record(
        "Sudden price jumps",
        f"{n_jump} rows changed more than 3x versus the previous observation "
        "of the same market and commodity",
        "Flag only (flag_jump); uses past values only, so no leakage",
        n_jump,
    )

    # -------------------------------------------- coverage gap (2016)
    per_year = df.groupby(df["date"].dt.year).size()
    record(
        "Coverage drop in 2016",
        f"2015 has {per_year.get(2015, 0):,} rows, 2016 has "
        f"{per_year.get(2016, 0):,}; from 2017 about 2,400-4,700 rows a year",
        "Keep. Treat 2016 as a gap: lag features must not bridge it silently. "
        "Documented as a limitation",
        int(per_year.get(2016, 0)),
    )

    # ------------------------------------------------- split assignment
    df["split"] = np.select(
        [df["date"] <= TRAIN_END, df["date"] <= VALID_END],
        ["train", "validation"],
        default="test",
    )
    split_counts = {k: int(v) for k, v in df["split"].value_counts().items()}
    split_txt = ", ".join(f"{k} {split_counts.get(k, 0):,}" for k in ["train", "validation", "test"])
    record(
        "Train / validation / test split",
        f"train <= {TRAIN_END[:7]}, validation 2024, test 2025-01 onward; "
        f"rows: {split_txt}",
        "Chronological split (no random shuffling) so the model is always "
        "tested on months it has never seen",
        0,
    )

    # ------------------------------------------------------- output
    cols = [
        "date", "split",
        "admin1", "admin2", "market_id", "market", "market_key",
        "latitude", "longitude", "is_camp",
        "category", "commodity_id", "commodity", "commodity_key", "unit",
        "pricetype", "priceflag", "is_aggregate", "currency",
        "price", "usdprice",
        "national_median", "n_markets_month", "ratio_to_median", "flag_outlier",
        "log_change_prev", "flag_jump",
    ]
    df = df[cols].sort_values(["commodity_key", "market_id", "date"])
    df.to_csv(OUT_DIR / "wfp_prices_clean.csv", index=False, date_format="%Y-%m-%d")

    # Series coverage: one row per market x commodity series.
    cov = (
        df.groupby(["commodity_key", "unit", "market_id", "market"])
        .agg(
            first=("date", "min"),
            last=("date", "max"),
            n_obs=("price", "size"),
            n_outliers=("flag_outlier", "sum"),
            is_camp=("is_camp", "first"),
        )
        .reset_index()
    )
    span = (
        (cov["last"].dt.year - cov["first"].dt.year) * 12
        + (cov["last"].dt.month - cov["first"].dt.month)
        + 1
    )
    cov["months_in_span"] = span
    cov["coverage"] = (cov["n_obs"] / span).round(3)
    cov.to_csv(OUT_DIR / "series_coverage.csv", index=False, date_format="%Y-%m-%d")

    commodity_summary = (
        df.groupby("commodity_key")
        .agg(
            rows=("price", "size"),
            markets=("market_id", "nunique"),
            first=("date", "min"),
            last=("date", "max"),
            outliers=("flag_outlier", "sum"),
        )
        .sort_values("rows", ascending=False)
    )

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_file": str(RAW_FILE.relative_to(ROOT)).replace("\\", "/"),
        "raw_sha256": raw_hash,
        "raw_rows": n_raw,
        "clean_rows": int(len(df)),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "parameters": {
            "start_date": START_DATE,
            "outlier_ratio": OUTLIER_RATIO,
            "min_markets_for_median": MIN_MARKETS_FOR_MEDIAN,
            "jump_threshold_ratio": 3.0,
            "train_end": TRAIN_END,
            "valid_end": VALID_END,
        },
        "split_counts": split_counts,
        "raw_audit": raw_audit,
        "log": log,
    }
    (OUT_DIR / "wfp_clean_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )

    write_quality_log(meta, commodity_summary)

    print(f"raw rows: {n_raw}  clean rows: {len(df)}")
    print(f"splits: {split_counts}")
    for entry in log:
        print(f"{entry['step']:>2}. {entry['issue']}: {entry['rows_affected']}")


def write_quality_log(meta: dict, commodity_summary: pd.DataFrame) -> None:
    """Write the human-readable data-quality log (Class 2 deliverable)."""
    lines = [
        "# Data-Quality Log — WFP Rwanda Food Prices",
        "",
        "Generated by `src/data/clean_wfp.py`. Do not edit by hand; re-run the "
        "script instead.",
        "",
        "## Reproducibility",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Raw file | `{meta['raw_file']}` |",
        f"| Raw SHA-256 | `{meta['raw_sha256']}` |",
        f"| Raw rows | {meta['raw_rows']:,} |",
        f"| Clean rows | {meta['clean_rows']:,} |",
        f"| Python / pandas / numpy | {meta['python']} / {meta['pandas']} / "
        f"{meta['numpy']} |",
        "",
        "## Decisions (issue → evidence → decision)",
        "",
        "| # | Issue | Evidence | Decision | Rows affected |",
        "| --- | --- | --- | --- | --- |",
    ]
    for e in meta["log"]:
        lines.append(
            f"| {e['step']} | {e['issue']} | {e['evidence']} | {e['decision']} "
            f"| {e['rows_affected']:,} |"
        )
    lines += [
        "",
        "## Rows per commodity after cleaning (top 15)",
        "",
        "| Commodity | Rows | Markets | First | Last | Outliers flagged |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in commodity_summary.head(15).iterrows():
        lines.append(
            f"| {name} | {r['rows']:,} | {r['markets']} | "
            f"{r['first']:%Y-%m} | {r['last']:%Y-%m} | {r['outliers']} |"
        )
    lines.append("")
    (DOCS_DIR / "data_quality_log.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
