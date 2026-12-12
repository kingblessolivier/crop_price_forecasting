# Data Dictionary — `Data/processed/wfp_prices_clean.csv`

Examples come from one real row: dry beans in Kabacuzi market, March 2024.

One row = one retail price observation for one commodity in one market in one month.
Produced by `src/data/clean_wfp.py` from `Data/wfp_food_prices_rwa.csv` (raw file unchanged).

Unique key: `date` + `market_id` + `commodity` + `unit` + `pricetype`.

| Column | Type | Description | Example |
| --- | --- | --- | --- |
| `date` | date | Month of observation (first day of the month). Raw dates were the 15th | 2024-03-01 |
| `split` | text | Chronological split: `train` (up to Dec 2023), `validation` (2024), `test` (Jan 2025 onward) | validation |
| `admin1` | text | Province | Southern Province |
| `admin2` | text | District | Nyamagabe |
| `market_id` | integer | WFP market identifier (use this, not the name, to identify a market) | 1065 |
| `market` | text | Market name as published by WFP | Kabacuzi |
| `market_key` | text | Market name in snake_case | kabacuzi |
| `latitude` | float | Market latitude (degrees) | -2.47 |
| `longitude` | float | Market longitude (degrees) | 29.58 |
| `is_camp` | boolean | True if the market is inside a refugee camp | False |
| `category` | text | WFP food group | pulses and nuts |
| `commodity_id` | integer | WFP commodity identifier | 262 |
| `commodity` | text | Commodity name as published by WFP | Beans (dry) |
| `commodity_key` | text | Commodity name in snake_case | beans_dry |
| `unit` | text | Unit the price refers to (KG, L, Unit, Sack) | KG |
| `pricetype` | text | Always `Retail` after cleaning | Retail |
| `priceflag` | text | WFP flag: `actual`, `aggregate`, or `actual,aggregate` | actual |
| `is_aggregate` | boolean | True if WFP averaged the price instead of observing it directly | False |
| `currency` | text | Always `RWF` (Rwandan franc) | RWF |
| `price` | float | Retail price in RWF per `unit` — **the forecasting target** | 683.33 |
| `usdprice` | float | Price converted to US dollars by WFP | 0.54 |
| `national_median` | float | Median price of the same commodity and unit across all markets in the same month | 547.92 |
| `n_markets_month` | integer | Number of markets used for `national_median` | 18 |
| `ratio_to_median` | float | `price / national_median` | 1.25 |
| `flag_outlier` | boolean | True if `ratio_to_median` > 3 or < 1/3 and `n_markets_month` ≥ 5. Flagged, not removed | False |
| `log_change_prev` | float | Natural log of price / previous observed price in the same market series. Empty for the first observation | 0.13 |
| `flag_jump` | boolean | True if the absolute `log_change_prev` > ln(3), i.e. a price change of more than 3x | False |

## Companion files

| File | Content |
| --- | --- |
| `Data/processed/series_coverage.csv` | One row per market × commodity series: first and last month, number of observations, months in span, coverage ratio, outliers flagged |
| `Data/processed/wfp_clean_metadata.json` | Raw file SHA-256, row counts, package versions, parameters, raw audit, and the full decision log |
| `docs/data_quality_log.md` | Human-readable data-quality log (issue → evidence → decision) |

## Notes for modelling

- A missing month is **not** a row. Gaps must be handled in the modelling pipeline, fitted on training data only.
- `national_median` uses only same-month prices, so it contains no future information.
- `log_change_prev` uses only the previous observation, so it contains no future information.
