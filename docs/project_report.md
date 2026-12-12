# Crop Price Forecasting in Rwanda — Project Report

This document records each step of the project: what was done, why, and what we found. It is updated as the work progresses.

---

## 1. Project goal

Forecast monthly retail prices of key food crops in Rwandan markets. Accurate forecasts help farmers decide when to sell, help traders plan stock, and help policymakers spot food price shocks early.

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

1. **Thin early data.** Only 162 rows exist before 2008, all from the Kigali market and only for maize, beans and rice. Regular data collection starts in 2008.
2. **Drop in 2016.** 2016 has only 610 rows, compared with about 27,000 in 2015. Coverage falls from 2016 onward because fewer markets were surveyed.
3. **Averaged values.** 9,688 rows (from June 2020) are WFP averages rather than directly observed prices. Most come from refugee-camp markets (Mahama, Kiziba, Kigeme, Nyabiheke, Mugombwa).
4. **Duplicate market names.** Some places appear twice: for example "Mugombwa" and "Mugombwa (Camp)".
5. **Outliers.** About 300 cases where a price changes by more than 3 times from one month to the next. Examples of likely data-entry errors:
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

## 5. Next steps

- Data cleaning: set the start year, handle averaged and camp-market rows, flag outliers, standardise names.
- Clean and align the supporting datasets to a monthly, province-level calendar.
- Exploratory data analysis: trends, seasonality, regional differences.
- Build and compare forecasting models.
