# Crop Price Forecasting in Rwanda — Project Report

This document records each step of the project: what was done, why, and what we found. It is updated as the work progresses and follows the PACE Applied AI course workflow: define problem → prepare data → train baseline → build API → test & present.

| Course step | Status | Section |
| --- | --- | --- |
| Class 1 — Choosing the right problem | Done | 1 |
| Class 2 — Data preparation | Done (main dataset) | 2–6 |
| Class 3 — Baseline model | Done | 7 |
| Class 4 — Better features and models | Done | 8–9 |
| API, testing and presentation | Next | 10 |

---

## 1. AI Project Problem Brief (Class 1)

### 1.1 Users

- **Farmers**, who decide when to sell their harvest.
- **Traders**, who decide how much stock to buy and where.
- **Policymakers and NGOs** (e.g. MINAGRI, WFP), who need early warning of food price shocks.

### 1.2 Problem statement

Food prices in Rwandan markets change sharply with harvest seasons, rainfall and trade. Farmers and traders usually decide using last month's price or word of mouth, which leads to selling at the wrong time and to late responses to price spikes. We want to give them a data-based estimate of next month's price.

### 1.3 AI task

| Item | Definition |
| --- | --- |
| Task type | Supervised **regression** (time-series forecasting) |
| Input | Past monthly prices of the crop in the market, month of year, market location, and (later) rainfall, vegetation index, inflation and exchange rate |
| Output | Predicted **retail price (RWF/kg) next month** for one crop in one market |
| Data | WFP market price data for Rwanda, 2008–2026 (cleaned), plus supporting datasets |

### 1.4 Scope (MVP)

| In scope | Out of scope |
| --- | --- |
| 2 staple crops: **maize and dry beans** | All 65 commodities (Irish potatoes and others can be added later) |
| Retail prices in non-camp markets | Wholesale prices; refugee-camp markets (flagged, kept for later) |
| One-month-ahead forecast | Long-range forecasts (6–12 months) |
| A simple API that returns a forecast | A full mobile app or SMS service |

These 2 crops are chosen because they are the main national staples, have among the longest histories (about 5,800–6,200 rows each in non-camp markets, about 100 markets) and have data in every split, including 2025–2026. Keeping the MVP to two crops follows the course advice to keep the first version small.

### 1.5 SMART objectives

1. **Specific:** predict next-month retail price per kg for maize and dry beans in each surveyed market.
2. **Measurable:** report MAE and RMSE in RWF/kg on a held-out test period (January 2025 onward).
3. **Achievable:** use classical models (naive baselines, linear regression, then tree models) on public data.
4. **Relevant:** the target users act on monthly prices.
5. **Time-bound:** working prototype with API within the 2-week project.

### 1.6 Success criteria

- The learned model has **lower MAE than the naive "last month's price" baseline** on the test period.
- Errors are reported per crop, so users can see where the model is reliable.
- The whole pipeline reruns from raw data with one command and gives the same numbers.

### 1.7 Constraints, risks and ethics

| Type | Point |
| --- | --- |
| Constraint | Data is monthly and has gaps (coverage drop in 2016; not every market every month) |
| Constraint | Two-week timeline, so the model must stay simple |
| Risk | Sudden shocks (drought, border closures, COVID-19) are hard to predict from past prices |
| Risk | Data-entry errors in the source (see Section 4.3) |
| Ethics | A wrong forecast could cause a farmer to sell at a bad time. Forecasts must be shown with their typical error and presented as guidance, not advice |
| Ethics | Data is public and aggregated by market; it contains no personal data |

---

## 2. Data collected

### 2.1 Main dataset — WFP food prices for Rwanda

| File | Content |
| --- | --- |
| `Data/wfp_food_prices_rwa.csv` | Monthly market prices, 2000–2026, from the World Food Programme (WFP) |
| `Data/wfp_markets_rwa.csv` | Market list with province, district and GPS coordinates |

### 2.2 Supporting datasets

| Folder | Source | What it adds |
| --- | --- | --- |
| `Data/RWA_RTFP_mkt_*` | World Bank Real-Time Food Prices (RTFP) | Monthly market prices and a food price index, 2007–2026 |
| `External_data/rtfx`, `External_data/Exxhange_rates` | World Bank Real-Time Exchange Rates | Unofficial RWF exchange rate per market |
| `External_data/cpi` | National Institute of Statistics of Rwanda | Consumer Price Index (inflation) |
| `External_data/fews` | FEWS NET | Extra market prices and cross-border trade flows |
| `External_data/rainfall` | CHIRPS satellite rainfall (via HDX) | Rainfall per province since 1981, with long-term averages |
| `External_data/ndvi` | MODIS vegetation index (NDVI) | Crop and vegetation health per province since 2002 |
| `External_data/neighbors` | WFP | Food prices in Burundi, DR Congo, Kenya, Tanzania and Uganda |
| `External_data/pinksheet` | World Bank Pink Sheet | Global commodity prices (maize, rice, wheat, fuel, fertilizer) |
| `External_data/admin` | Administrative boundaries | Province and district codes, used to join datasets |

**Why these sources:** crop prices depend on harvests (rainfall, vegetation health), on the general price level (inflation), on the currency (exchange rate), and on trade with neighbouring countries and world markets. Each dataset covers one of these drivers.

---

## 3. Project setup

- Created a Git repository and committed all raw data unchanged, so every later step can be traced back to the original files.
- Added a `.gitignore` to keep Python cache files and secret files out of the repository.
- Added `requirements.txt` with exact package versions (Python 3.12.10, pandas 3.1.0, numpy 2.5.4, scikit-learn 1.9.1) so anyone can rebuild the same environment.

---

## 4. Data profiling (checking data quality)

Before cleaning, we examined the main WFP dataset to understand its structure and spot problems.

### 4.1 Overview

| Measure | Value |
| --- | --- |
| Rows | 157,793 |
| Period | January 2000 – August 2026 |
| Markets | 109 (in all 5 provinces) |
| Commodities | 65 (cereals, pulses, vegetables, fruit, meat, dairy, oils, charcoal) |
| Currency | Rwandan franc (RWF) only |
| Price type | 99.6% retail, 0.4% wholesale |

### 4.2 What was already good

- No missing values in any column.
- No duplicate rows.
- No zero or negative prices.
- All dates use the same convention (the 15th of each month).
- Each market–commodity series uses one unit only (kg, litre, unit or sack).

### 4.3 Problems found

1. **Thin early data.** Only 162 rows exist before 2008. All are wholesale prices from Kigali, for maize, beans and rice only. Retail data starts in January 2008.
2. **Drop in 2016.** 2016 has only 574 retail rows, compared with about 27,000 in 2015. Fewer markets were surveyed from 2016 onward.
3. **Averaged values.** 9,688 rows (from June 2020) are WFP averages rather than directly observed prices. Most come from refugee-camp markets.
4. **Camp and town markets with similar names.** "Kigeme" and "Kigeme (Camp)", or "Mugombwa" and "Mugombwa (Camp)", look like duplicates. A check of the market IDs showed they are **different markets**: a host town and the refugee camp next to it. They are kept apart.
5. **Outliers.** Some prices are far from those in other markets in the same month. Examples of likely data-entry errors:
   - a charcoal sack at 450 RWF when the national median was 5,000 RWF;
   - a goat at 90,250 RWF when the median was 19,027 RWF;
   - maize flour at 147 RWF/kg when the median was 294 RWF/kg.

### 4.4 Most-covered commodities

| Commodity | Observations |
| --- | --- |
| Beans (dry) | 6,855 |
| Maize flour | 6,690 |
| Maize | 6,661 |
| Potatoes (Irish) | 6,364 |
| Cassava flour | 6,259 |
| Sorghum | 6,040 |
| Bananas | 5,529 |
| Sweet potatoes | 4,422 |

These staple crops have the longest and most complete price histories, which makes them the strongest candidates for forecasting.

---

## 5. Data cleaning (Class 2)

### 5.1 Rules we followed (from the course)

- **Never edit raw data.** The script reads the raw file and writes new files to `Data/processed/`.
- **No silent changes.** Every decision is written to a data-quality log as *issue → evidence → decision*.
- **Flag outliers, do not delete them.** A flagged value may be a real price shock; the model step decides how to treat it.
- **Drop only confirmed exact duplicates.**
- **No imputation at this stage.** Filling gaps uses information from other months. It is done later, inside the model pipeline, fitted on training data only, to avoid data leakage.
- **Reproducible.** One command rebuilds everything: `python src/data/clean_wfp.py`. The raw file's SHA-256 checksum and the package versions are saved with the output.

### 5.2 What the cleaning script does

| Step | Action | Rows affected |
| --- | --- | --- |
| 1 | Check exact duplicates and key duplicates | 0 found |
| 2 | Check missing values and non-positive prices | 0 found |
| 3 | Convert dates to monthly periods (first day of month) | all |
| 4 | Keep retail prices only (wholesale: 2 markets, 3 crops) | 669 removed |
| 5 | Start the data in January 2008 | 0 (already done by step 4) |
| 6 | Add clean snake_case names (`beans_dry`, `potatoes_irish`) | all |
| 7 | Flag refugee-camp markets (`is_camp`) | 10,304 flagged |
| 8 | Flag WFP-averaged prices (`is_aggregate`) | 9,688 flagged |
| 9 | Flag outliers: price more than 3× or less than ⅓ of the national median for the same crop and month (`flag_outlier`) | 574 flagged |
| 10 | Flag sudden jumps: price more than 3× different from the previous observation in the same market (`flag_jump`) | 287 flagged |
| 11 | Assign chronological train / validation / test split | all |

**Why this outlier rule:** an earlier test with a statistical z-score flagged about 1,500 rows, many of them normal prices (e.g. rice at 633 vs 600 RWF). Comparing each price with the median of other markets in the **same month** is simple to explain, catches the real errors, and uses no future information.

### 5.3 Results

| Measure | Value |
| --- | --- |
| Raw rows | 157,793 |
| Clean rows | 157,124 |
| Rows removed | 669 (wholesale only) |
| Outliers flagged | 574 (0.4%) |

Key finding: **our 2 MVP crops are very clean.** Maize has 1 flagged outlier and dry beans 0. Most outliers are vegetables and fruit (zucchini 117, guava 67, cabbage 52, spinach 48). They are often close to ⅓ of the median, which suggests a price per piece recorded as a price per kg.

---

## 6. Train / validation / test split

The data is split **by time**, never randomly. A random split would let the model "see the future" during training.

| Split | Period | Rows (all crops) | Purpose |
| --- | --- | --- | --- |
| Train | Jan 2008 – Dec 2023 | 146,004 | Fit the model |
| Validation | Jan 2024 – Dec 2024 | 4,206 | Choose model settings |
| Test | Jan 2025 – Aug 2026 | 6,914 | Final, untouched evaluation |

MVP crops, non-camp markets:

| Crop | Train | Validation | Test | Markets in test |
| --- | --- | --- | --- | --- |
| Maize | 5,269 | 198 | 344 | 26 |
| Dry beans | 5,678 | 201 | 354 | 27 |

### 6.1 Deliverables produced

| File | Content |
| --- | --- |
| `src/data/clean_wfp.py` | Reproducible cleaning script |
| `Data/processed/wfp_prices_clean.csv` | Cleaned dataset with flags and split column |
| `Data/processed/series_coverage.csv` | Coverage of each market × crop series |
| `Data/processed/wfp_clean_metadata.json` | Checksum, versions, parameters, full decision log |
| `docs/data_quality_log.md` | Data-quality log (issue → evidence → decision) |
| `docs/data_dictionary.md` | Meaning of every column in the cleaned dataset |

### 6.2 Known limitations

- 2016 is almost empty, so price histories have a gap. Lag features must not bridge it silently.
- After 2016 only about 25–30 markets per crop are surveyed each month, so the test set is smaller than the training set.
- Some vegetable prices may use a mixed unit (per piece vs per kg). This does not affect the MVP crops.

---

## 7. Baseline models (Class 3)

### 7.1 What a baseline is

A baseline is the simplest reasonable way to make the prediction. It tells us what "good" means: a model is only useful if it beats the baseline.

Task: predict next month's retail price (RWF/kg) of maize and dry beans in each market outside the refugee camps.

| Model | Rule | Type |
| --- | --- | --- |
| Mean | Average training price of the crop | Naive (weakest reference) |
| Last value | Next month = most recent price | Naive (how farmers and traders guess today) |
| Seasonal naive | Next month = price in the same month last year | Naive (captures harvest seasons) |
| Linear regression | Weighted sum of recent prices and month of year | Simple learned model |

### 7.2 How we kept the test fair

- All models are scored on **exactly the same rows**.
- Inputs use only information available in the current month, so there is no data leakage.
- A price is carried forward at most 2 months. Longer gaps, such as the 2016 survey gap, are not bridged.
- The linear regression runs inside a scikit-learn pipeline: fill missing values with the median → scale → regression. The pipeline is **fitted on training rows only** (2008–2023).
- Rows per split: maize 5,044 / 184 / 329 and dry beans 5,483 / 186 / 341 (train / validation / test).

### 7.3 Results (test set, January 2025 – August 2026)

| Crop | Model | MAE (RWF/kg) | RMSE (RWF/kg) | Average error |
| --- | --- | --- | --- | --- |
| Maize | Mean | 291.1 | 307.8 | 51.7% |
| Maize | **Last value** | **57.5** | 84.4 | **10.8%** |
| Maize | Seasonal naive | 110.0 | 140.6 | 20.0% |
| Maize | Linear regression | 62.6 | **84.0** | 11.3% |
| Dry beans | Mean | 465.2 | 488.0 | 53.0% |
| Dry beans | **Last value** | **94.5** | **134.6** | **11.3%** |
| Dry beans | Seasonal naive | 151.5 | 197.6 | 17.7% |
| Dry beans | Linear regression | 100.7 | 135.9 | 11.7% |

On the validation year (2024) the linear regression beat last value for maize (MAE 50.6 vs 56.0, 10% better), but not for dry beans (105.8 vs 101.3).

![Maize baseline](figures/baseline_maize.png)

### 7.4 What we learned

1. **Last month's price is a strong baseline.** It is off by about 11% on average. Any model we build must beat roughly 58 RWF/kg for maize and 95 RWF/kg for beans.
2. **The linear regression predicts too low.** On the test set it is about 31–36 RWF/kg below the actual price on average. It learned from 2008–2023, when prices were lower, and gives `last_price` a weight a little under 1. When prices rise, it lags behind.
3. **"Same month last year" fails when the price level shifts.** In 2024 prices fell from the 2023 peak, so this rule predicted about 120 RWF/kg too high for maize.
4. **The mean is useless for forecasting.** Median prices nearly tripled between 2008 and 2025 (maize 190 → 525 RWF/kg, beans 301 → 829 RWF/kg), so a single average is far from recent prices.
5. **The biggest errors are sudden jumps.** For example, dry beans in Gatore went from 650 to 1,175 RWF/kg in April 2026. No model using past prices alone can foresee these.

### 7.5 Deliverables produced

| File | Content |
| --- | --- |
| `src/models/baseline.py` | Reproducible baseline script |
| `docs/baseline_report.md` | Full baseline report: metrics, error analysis, coefficients |
| `docs/figures/baseline_*.png` | Actual vs predicted price charts |
| `reports/baseline_metrics.csv` | All metrics per crop, split and model |
| `reports/baseline_predictions.csv` | Every prediction, for error analysis |
| `models/baseline_lr_*.joblib` | Saved linear regression pipelines (for the API) |

---

## 8. External data review (preparing Class 4)

The baseline showed that past prices alone are not enough. We reviewed every supporting dataset to decide which can add useful information **without leaking the future**.

### 8.1 The leakage rule for external data

The forecast is made at the end of month *t* for month *t+1*. A feature may only use values that were **published** by the end of month *t*:

- Rainfall, vegetation and exchange rates are available within days, so month *t* values can be used.
- The Consumer Price Index (CPI) for month *t* is published during month *t+1*, so only month *t−1* CPI can be used.
- Any column holding future values must be removed.

### 8.2 Review of each dataset

| Dataset | Coverage | Detail level | Decision | Reason |
| --- | --- | --- | --- | --- |
| Rainfall (CHIRPS) | 1981 – Nov 2026, every 10 days | Province and district | **Use** | Rain drives harvests, and harvests drive prices. The rain anomaly vs the long-term average shows drought or flooding |
| Vegetation index (NDVI) | 2002 – Nov 2026, every 10 days | Province and district | **Use** | Measures crop health before harvest, which gives an early signal of supply |
| CPI (NISR) | Feb 2009 – Oct 2026, monthly | National, urban, rural | **Use** (1-month lag) | General inflation explains why prices nearly tripled since 2008, which is the cause of the baseline's low bias |
| Exchange rate (World Bank) | Jan 2007 – Dec 2026, monthly | National (same value in every market) | **Use** | A weaker franc makes imported food and fuel more expensive |
| Uganda / Burundi / Kenya / DR Congo prices (WFP) | to Sep–Nov 2026 | Market | **Later** | Cross-border trade affects maize and beans. Tanzania stops in 2022, so it cannot be used for the test period |
| World Bank Pink Sheet | 1960 – Nov 2026, monthly | World | **Later** | World maize, crude oil and fertilizer prices. Weak link to local bean prices |
| FEWS NET prices | 2011 – Nov 2026 | 28 markets | **Do not use as a feature** | Same source as our WFP data (Ministry of Agriculture, same markets). It also contains a `value_one_year_ahead` column, which is future information |
| World Bank RTFP prices | 2007 – Nov 2026 | Market | **Do not use** | Model-filled version of the same market prices, including spatially interpolated values. Using it would leak information from the target |
| FEWS NET trade flows | 2015 – Jun 2026 | Border points | **Skip for MVP** | Ends before the test period does and needs heavy processing |

### 8.3 Checks done

- **Join key for rainfall and NDVI:** the district names in our price data match the official district list, which links to the codes in the rainfall and NDVI files (e.g. Nyarugenge → `RW11`). One market, Gisenyi, has no district in the WFP file. Its location shows it is in Rubavu district, so it will be mapped by hand and logged.
- **Exchange-rate files:** the folders `rtfx/` and `Exxhange_rates/` contain identical files. We use the latest version (8 December 2026).
- **Rainfall status:** the most recent 10-day periods (from November 2026) are marked *preliminary*. They fall after our test period and do not affect results.
- **CPI start:** CPI begins in February 2009, so models that use it are trained from March 2009 onward.

### 8.4 Features planned from external data

| Feature | Built from |
| --- | --- |
| Rainfall this month and last 3 months, as % of the long-term average | Rainfall, by district |
| Vegetation index vs its long-term average | NDVI, by district |
| Food inflation (rural food CPI change over 1 and 12 months), lagged 1 month | CPI |
| Exchange-rate change over 1 and 12 months | Exchange rate |

### 8.5 External data cleaning

One script, `python src/data/clean_external.py`, cleans all external datasets with the same rules as the price data: raw files unchanged, checksums recorded, every decision logged, nothing invented.

| Dataset | What the script does |
| --- | --- |
| Rainfall | Keeps district level; sums the three 10-day periods into a month; adds rain as % of normal for the month and for the last 3 months |
| NDVI | Keeps district level; averages the 10-day values into a month; adds NDVI as % of normal |
| Both | District `RW36` (Rusizi) appears as two areas (27 and 2 pixels). They are combined with a pixel-weighted average |
| CPI | Reads the Excel tables; keeps general, food and cereals indices for national, urban and rural areas (9 series); fixes the last date (10 Oct 2026 → 1 Oct 2026) |
| Exchange rate | Keeps one national series (identical in all 112 markets); flags December 2026 as an unfinished month |
| Neighbour prices | Uses WFP's USD price so currencies can be compared; keeps plain maize and beans per kg; takes the median across markets each month |
| Pink Sheet | Keeps world maize, wheat, rice, crude oil, urea and DAP prices. Sorghum is dropped because it stops in August 2020 |
| Market map | Links all 108 markets to their district code. Gisenyi is assigned to Rubavu by location |

**Information added because it was missing from every file:** the Rwandan farming calendar. Season A runs Sep–Feb, season B Mar–Jun and season C Jul–Aug. Harvest months are Dec–Feb and Jun–Jul; lean months are Mar–May and Sep–Nov. Prices usually fall at harvest and rise in lean months. The calendar depends only on the month, so it cannot leak future information.

**Gaps filled:** 57 country-months of neighbour prices had a gap of 3 months or less. They were filled by carrying the last known value forward, which uses only the past. Every filled value is flagged.

**Gaps left empty, because no honest value exists:**

| Column | Missing (2008 – Aug 2026) | Why |
| --- | --- | --- |
| CPI (all 9 series) | 5.8% | CPI starts in February 2009 |
| Tanzania prices | 61% | Series stops in December 2022 |
| Uganda maize | 10.7% | Series starts in 2010 |
| Burundi beans | 2.7% | Stops in November 2025, so March–August 2026 is empty |
| Kenya maize and beans | 2–3% | 7–10 month gap in 2022 |

These will be filled inside the model pipeline, fitted on training rows only, or the column will not be used.

**Result:** `Data/processed/external_market_monthly.csv`: 108 markets × 252 months (Jan 2006 – Dec 2026) = 27,216 rows and 62 columns, ready to join with the prices on market and month. Rainfall, NDVI, exchange rate and world prices have no missing values in the study period.

| File | Content |
| --- | --- |
| `src/data/clean_external.py` | Reproducible cleaning script |
| `Data/processed/external_market_monthly.csv` | All external data per market and month |
| `Data/processed/*_monthly.csv` | One clean file per source |
| `docs/external_data_quality_log.md` | Data-quality log (issue → evidence → decision), missing % and checksums |
| `docs/external_data_dictionary.md` | Meaning, unit and safe lag of every column |

---

## 9. Improved model (Class 4)

### 9.1 What we changed

1. **New target.** Instead of predicting the price itself, the model predicts the **change** from the last price: `log(next month / last price)`. The forecast is then `last price × exp(change)`. This fixes the baseline's "predicts too low" problem, because the model no longer has to learn the price level from older, cheaper years.
2. **New features**, all using only information available at forecast time:

| Group | Features |
| --- | --- |
| Price history | Change over 1, 3 and 12 months; volatility over 6 months; months since the last survey; price level |
| Position vs the country | Market price vs the national median this month; national price change over the last month |
| Seasonality | Last year's change into the same month (market and national); target month; harvest and lean months |
| Weather and crops | Rainfall vs normal (1 and 3 months); vegetation (NDVI) vs normal |
| Economy | Exchange-rate change (1 and 12 months); food and cereal inflation (CPI, 1-month lag) |
| Trade | Uganda, Burundi, Kenya and DR Congo prices vs Rwanda's (1-month lag); Uganda's price change |
| World | 3-month change in world maize, crude oil and urea prices (1-month lag) |

3. **Models compared**, each trained twice, once on price and calendar features only and once with all features:
   - **Ridge regression:** linear regression with a penalty that keeps weights small.
   - **Gradient boosting:** many small decision trees, each correcting the errors of the previous ones. It handles missing values and non-linear patterns on its own.

### 9.2 How we tuned and chose the model fairly

- **Time-series cross-validation** inside the training period: train on all years before 2019 and test on 2019; then train up to 2019 and test on 2020; and so on up to 2023. Settings are tuned on these five folds.
- The model is chosen on the **validation year (2024)**.
- Only then is the chosen model refitted on 2008–2024 and scored **once** on the test period (January 2025 – August 2026).
- The rows are exactly the same as in the baseline, so the numbers can be compared directly.

### 9.3 Results (test set, January 2025 – August 2026)

| Model | Maize MAE | Beans MAE | Both MAE | vs last value |
| --- | --- | --- | --- | --- |
| Last value (baseline to beat) | 57.5 | 94.5 | 76.4 | — |
| Baseline linear regression (Class 3) | 62.6 | 100.7 | 82.0 | 7% worse |
| Ridge, price features | 54.6 | 90.7 | 73.0 | 4% better |
| Ridge, all features | 55.5 | 89.3 | 72.7 | 5% better |
| Gradient boosting, price features | 52.5 | 83.6 | 68.3 | 11% better |
| **Gradient boosting, all features (chosen)** | **52.5** | **80.3** | **66.7** | **13% better** |

MAE is in RWF/kg. The chosen model's average error is **9.4%** of the price, against 11.0% for last value. Its bias falls from −33 RWF/kg (baseline regression) to −10 RWF/kg.

![Dry beans model](figures/model_beans_dry.png)

**The success criterion from the problem brief is met:** the model beats last month's price on the untouched test period, for both crops.

### 9.4 What we learned

1. **Predicting the change was the biggest gain.** Even the simple Ridge model beats the baseline once it predicts change instead of level.
2. **The most useful information is the market's position against the national price.** A market that is much more expensive than the rest of the country tends to come back down, and the reverse.
3. **Recent national movement and the season come next**, followed by Uganda's prices, food inflation and the exchange rate.
4. **External data helps, but only a little.** Adding it improved the gradient-boosting model from 68.3 to 66.7 MAE on the test set (about 2%), and it helped beans more than maize. In cross-validation over 2019–2023, however, the price-only model was slightly better. We are reporting this openly: the external data's benefit is small and not yet certain.
5. **Shocks are still hard to predict.** The largest errors are sudden jumps, for example beans in Gatore from 650 to 1,175 RWF/kg in April 2026. The model wins by a large margin around harvest (January: 76 vs 112 MAE) but is slightly worse in May, July, October and November.

![Feature importance](figures/feature_importance.png)

### 9.5 Evidence required by the Class 4 rubric

Produced by `python src/models/evaluate.py`. It reads the saved results and model only, so nothing was retrained or re-selected.

#### Hypotheses (written from the baseline's weaknesses)

| ID | Weakness seen in Class 3 | Hypothesis | Result |
| --- | --- | --- | --- |
| H1 | Baseline regression predicts 31–36 RWF/kg too low | Predicting the change instead of the level removes the bias | **Supported.** Bias −33 → −10; Ridge alone beats last value (E03) |
| H2 | Some markets sit far from the national price | Those markets move back toward the national level | **Supported.** Market vs national price is the most important feature |
| H3 | Prices follow seasons | Seasonal features add signal | **Supported.** Month and last year's seasonal change rank in the top 8 |
| H4 | Shocks come from weather, inflation, currency, trade | External data lowers error | **Partly.** Better on 2024 and test; worse in 2019–2023 CV (E06 vs E05) |
| H5 | Price changes are non-linear | Gradient boosting beats Ridge | **Supported.** E05 beats E03 and E06 beats E04 on CV, validation and test |

#### Experiment log

Same rows, same split, seed 42, same data version for every experiment. MAE in RWF/kg.

| ID | Model | Features | Train | CV 2019–23 | Validation 2024 | Test |
| --- | --- | --- | --- | --- | --- | --- |
| E00 | Last value | — | 35.5 | 72.9 | 78.8 | 76.4 |
| E01 | Seasonal naive | — | 66.9 | 174.3 | 259.1 | 131.1 |
| E02 | Class 3 linear regression (level) | 6 | 34.5 | — | 78.3 | 82.0 |
| E03 | Ridge (change) | price + calendar | 31.6 | 68.1 | 73.8 | 73.0 |
| E04 | Ridge (change) | all | 30.9 | 69.7 | 67.3 | 72.7 |
| E05 | Gradient boosting (change) | price + calendar | 25.3 | **65.7** | 65.2 | 68.3 |
| **E06** | **Gradient boosting (change) — selected** | all | 23.5 | 68.4 | **63.1** | **66.7** |

The full grid of 24 tried settings is in `reports/model_cv_results.csv`, and the log in `reports/experiment_log.csv`.

**Model selection, stated openly.** The rule fixed before testing was "lowest validation MAE", which chose E06. Cross-validation over 2019–2023 preferred the simpler E05. Both beat last value. We did not change the choice after seeing test results, because that would mean tuning on the test set.

#### Overfitting check

The selected model's error is 23.5 on training and 63.1 on validation. That gap looks large, but last value, which learns nothing, shows the same gap (35.5 → 78.8): prices in 2024 are much higher and move more than in 2008–2023, so errors in RWF are bigger. The model's gap (39.6) is no larger than last value's (43.3). Settings also chose the most cautious options: the smallest trees, the slower learning rate, and the strongest Ridge penalty. **We see no sign of serious overfitting.**

#### Error by slice (test set, chosen model vs last value)

| Slice | Model MAE | Last value MAE | Model better by |
| --- | --- | --- | --- |
| Maize | 52.5 | 57.5 | 9% |
| Dry beans | 80.3 | 94.5 | 15% |
| Southern Province | 43.3 | 55.5 | 22% |
| Eastern Province | 73.7 | 88.0 | 16% |
| Western Province | 94.7 | 90.4 | **−5% (worse)** |
| Last survey 1–2 months ago | 88.4 | 122.8 | 28% |
| Price moved less than 5% | 33.8 | 10.7 | **worse** |
| Price moved 15–30% | 105.6 | 145.4 | 27% |
| Price moved more than 30% | 199.3 | 281.9 | 29% |

What this shows:

- The model gains most when prices move a lot, or when a market was not surveyed last month.
- In calm months, last value is almost exact, and the model's small predicted changes add some error. Over the whole test period the model still comes out clearly ahead.
- **The model is slightly worse in Western Province** (138 test rows). This is a known limitation to investigate, for example Lake Kivu trade with DR Congo.
- Full tables for validation and test are in `docs/class4_evaluation.md`.

#### Robustness tests (saved model, test rows)

| Test | Result |
| --- | --- |
| Missing rainfall and NDVI | Still predicts; MAE +0.1 |
| Missing CPI | Still predicts; MAE +0.0 |
| Missing neighbour prices | Still predicts; MAE +1.6 |
| Missing all external data | Still predicts; MAE +1.8 (66.7 → 68.5) |
| Last price with ±5% random noise | MAE +3.0 |
| Last price with ±10% random noise | MAE +12.5 |
| Extreme price (3× normal) | Predicts a fall back toward normal (next/last ratio 0.66–0.90) |
| Market never seen in training | Works: the model uses no market ID, only price history |
| Zero or negative price | **Model silently returns a number.** The API must reject prices ≤ 0 |

Main points:

- The model degrades gracefully when external data is missing. It depends mostly on accurate recent prices.
- Input validation is a requirement for the API (Class 5).

### 9.6 Deliverables produced

| File | Content |
| --- | --- |
| `src/features/build_features.py` | Builds the feature table with safe lags |
| `src/models/train.py` | Cross-validation, tuning, model comparison and final model |
| `src/models/evaluate.py` | Hypotheses, experiment log, overfitting check, error slices, robustness tests |
| `docs/class4_evaluation.md` | Generated Class 4 evidence (full tables) |
| `reports/experiment_log.csv`, `reports/slice_errors.csv`, `reports/robustness.csv` | Evidence data |
| `Data/processed/features.csv` | Feature table (11,567 rows) |
| `docs/model_report.md` | Full results, tuned settings, error analysis |
| `reports/model_*.csv`, `reports/feature_importance.csv` | All metrics, predictions and importance |
| `models/forecast_model.joblib`, `models/forecast_model.json` | Final model and its feature list, for the API |

---

## 10. Next steps

- **API:** a small web service that takes a crop and a market and returns next month's forecast with its typical error. It must reject invalid inputs (price ≤ 0, unknown crop) before calling the model.
- **Testing:** unit tests for the cleaning, features and API; check that rerunning the pipeline reproduces the same numbers.
- **Investigate Western Province**, the only region where the model does not beat last value.
- **Presentation:** slides built from this report.
