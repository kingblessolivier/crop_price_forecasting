# Data Dictionary — External Data

Produced by `src/data/clean_external.py`. Raw files in `Data/External_data/` are not changed.

## Files

| File | One row = | Period |
| --- | --- | --- |
| `Data/processed/external_market_monthly.csv` | One market in one month, with all external data joined | Jan 2006 – Dec 2026 |
| `Data/processed/rainfall_monthly.csv` | One district in one month | Jan 2006 – Nov 2026 |
| `Data/processed/ndvi_monthly.csv` | One district in one month | Jan 2006 – Nov 2026 |
| `Data/processed/cpi_monthly.csv` | One month (national, urban, rural indices) | Feb 2009 – Oct 2026 |
| `Data/processed/fx_monthly.csv` | One month | Jan 2007 – Dec 2026 |
| `Data/processed/neighbors_monthly.csv` | One country, crop and month (median across markets) | Jan 2006 – Dec 2026 |
| `Data/processed/pinksheet_monthly.csv` | One month (world prices) | Jan 2006 – Nov 2026 |
| `Data/processed/market_district_map.csv` | One market, with its district and province codes | — |
| `Data/processed/external_metadata.json` | Checksums, versions, recommended lags, missing %, decision log | — |

Join with the cleaned prices on `market_id` + `date` (first day of the month).

## Columns of `external_market_monthly.csv`

**Lag** = the number of months to shift the column before using it as a feature, so that it only contains information published by forecast time. A forecast for month *t+1* is made at the end of month *t*.

### Market and location

| Column | Description |
| --- | --- |
| `market_id`, `market` | WFP market identifier and name |
| `date` | Month (first day) |
| `is_camp` | True for refugee-camp markets |
| `province`, `adm1_code` | Province name and code (e.g. RW2) |
| `district`, `adm2_code` | District name and code (e.g. RW23). Gisenyi was assigned to Rubavu by location |
| `latitude`, `longitude` | Market location |

### Rainfall (CHIRPS, by district) — lag 0

| Column | Unit | Description |
| --- | --- | --- |
| `rain_mm` | mm | Total rainfall in the month (sum of three 10-day periods) |
| `rain_avg_mm` | mm | Long-term average rainfall for that month (from the source) |
| `rain_anom_pct` | % | `rain_mm / rain_avg_mm × 100`. Below 100 = drier than normal |
| `rain_3m_mm` | mm | Rainfall over the last 3 months, including this one |
| `rain_3m_anom_pct` | % | 3-month rainfall as % of normal |
| `rain_n_dekads` | count | Number of 10-day periods in the month (always 3) |
| `rain_prelim` | boolean | True if the month includes preliminary data (Nov 2026 only) |

### Vegetation (MODIS NDVI, by district) — lag 0

| Column | Unit | Description |
| --- | --- | --- |
| `ndvi` | index (-1 to 1) | Average vegetation greenness in the month. Higher = healthier crops |
| `ndvi_avg` | index | Long-term average for that month |
| `ndvi_anom_pct` | % | `ndvi / ndvi_avg × 100` |
| `ndvi_n_dekads` | count | 10-day periods available (2 in Nov 2026, 3 otherwise) |

### Consumer Price Index (NISR) — lag 1

Index with February 2014 = 100. Empty before February 2009.

| Column | Description |
| --- | --- |
| `cpi_national_general`, `cpi_urban_general`, `cpi_rural_general` | All items |
| `cpi_national_food`, `cpi_urban_food`, `cpi_rural_food` | Food and non-alcoholic beverages |
| `cpi_national_cereals`, `cpi_urban_cereals`, `cpi_rural_cereals` | Bread and cereals |

### Exchange rate (World Bank, national) — lag 0

| Column | Unit | Description |
| --- | --- | --- |
| `fx_rwf_per_usd` | RWF per USD | Monthly unofficial (parallel-market) rate |
| `fx_partial_month` | boolean | True for December 2026, a month not yet finished when the file was made |

### Neighbouring-country prices (WFP, median across markets) — lag 1

| Column | Unit | Description |
| --- | --- | --- |
| `nb_<country>_<crop>_usd_kg` | USD per kg | Retail price of maize or beans. Countries: `uga` Uganda, `bdi` Burundi, `ken` Kenya, `cod` DR Congo, `tza` Tanzania |
| `nb_<country>_<crop>_filled` | boolean | True if the value was carried forward from an earlier month (gap of 3 months or less) |

Tanzania ends in December 2022, so it is not usable in the test period.

### World prices (World Bank Pink Sheet) — lag 1

| Column | Unit | Description |
| --- | --- | --- |
| `wb_maize_usd_mt` | USD per tonne | World maize price (US Gulf) |
| `wb_wheat_usd_mt` | USD per tonne | World wheat price (US HRW) |
| `wb_rice_usd_mt` | USD per tonne | World rice price (Thai 5%) |
| `wb_crude_oil_usd_bbl` | USD per barrel | Average crude oil price (transport cost) |
| `wb_urea_usd_mt` | USD per tonne | Urea fertilizer price |
| `wb_dap_usd_mt` | USD per tonne | DAP fertilizer price |

### Farming calendar — lag 0 (known in advance)

| Column | Description |
| --- | --- |
| `cal_month` | Month number (1–12) |
| `cal_season` | Farming season: A (Sep–Feb), B (Mar–Jun), C (Jul–Aug, marshlands) |
| `cal_is_harvest` | True in main harvest months (Dec–Feb, Jun–Jul) |
| `cal_is_lean` | True in lean months before harvests (Mar–May, Sep–Nov) |

## Rules for the modelling step

- Apply the lag shown for each group before using a column as a feature.
- Remaining empty values (CPI in 2008, long neighbour gaps) must be filled inside the model pipeline, fitted on training rows only.
