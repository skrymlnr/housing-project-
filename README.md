# Housing Affordability and Structural Inequality in Ukraine (2010–2036)

Group sociology project. Workflow: `MY_FORECAST.md` → analytical system → forecast → back-cast → sociological scenario.

## Structure

```
MY_FORECAST.md        the team's own forecast (first commit)
analysis.py           analytical system (Blocks 1–3), runs with one command
SCENARIO_2036.md      sociological scenario (Block 4) + comparison with MY_FORECAST
*_uk.md               Ukrainian versions of README and the scenario
data/                 input files from Derzhstat / PFU
outputs/              CSV tables, PNG charts, summary.txt
```

## Running

```bash
pip install pandas openpyxl matplotlib
python3 analysis.py
```

Put the input files in `data/` under these names: `wages.xlsx` (average wage by region and month), `housing_indices.xlsx` (house price indices) and `cpi_rent_ipc.xlsx` (CPI and average consumer prices, including rent for a 1-room flat). The source files are in Ukrainian; the script reads their original sheet and column names and translates region names into English.

## Data and how they are harmonised

| Dataset | What we use | Notes |
|---|---|---|
| Wages | PFU (Pension Fund): national series 2010–09.2026; Derzhstat (State Statistics Service): regions | Derzhstat did not publish regional data for 02.2022–12.2024. Crimea and Sevastopol only to 03.2014. A year counts if ≥ 9 months are available. |
| House price indices | Codes 100 (primary market) and 200 (secondary market), `index4` (to the corresponding period of the previous year) for the last quarter of each year | No regional breakdown, so purchase prices are not compared across regions. Data end in 2025 Q2, so 2025 is an H1 estimate. |
| CPI | Headline CPI "year on previous year" → chain-linked deflator, 2025 = 100 | Used to convert nominal values to real ones. |
| 1-room rent | Average price, UAH/month, for 24 oblasts and Kyiv City | Published from 2017. |

**Nominal ≠ real.** All growth rates and forecasts are computed in real terms (2025 prices). Nominal values come from one shared inflation assumption (median CPI 2016–2025 = 11.8%), so the price-to-wage and rent-to-wage ratios do not depend on it.

**Pre-war vs war.** `02_periods_prewar_vs_war.csv` shows compound annual growth rates (CAGR) separately for the pre-war period (to 2021), the war period (2021–2025) and the full period. 2026 is incomplete and is not used as a forecast base.

## Methods

**Analysis (Block 1):** nominal and real wages; real house price indices; growth gap "wage − price" (pp); price-to-wage index (2016 = 100); rent-to-wage share for Ukraine (PFU) and by region (Derzhstat); regional spread and coefficient of variation.

**Forecast (Block 2):** a real growth rate for each indicator in three scenarios:
- *base* — CAGR over the whole available series (wage from 2010, housing from 2016, rent from 2017);
- *min / max* — the lowest / highest CAGR among the pre-war period, the war period and the full series.

The 2036 price-to-wage ratio is computed for all 9 scenario combinations.
Regions: 2025 level × (national growth + regional offset). The offset is the difference between the regional and national CAGR and **fades linearly to 2036**. This is an assumption: the wartime migration shock gradually weakens. Without fading, the share in some regions exceeds 100% of the wage. Affordability scenarios: pessimistic = maximum rent growth + minimum wage growth; optimistic = minimum rent growth + maximum wage growth.

**Back-cast (Block 3):** the same method, trained only on data up to and including 2022 (levels and CPI). The 2023–2025 forecast is compared with actual values using MAE, RMSE, MAPE and bias. Regional check: (A) rent — training 2017–2022, test 2023–2025; (B) rent-to-wage share — training 2017–2021, test 2025 (with no regional wages for 2022–2024, this is the only test year with an actual value).

## Key results

| Indicator | Value |
|---|---|
| Real wage, %/yr: 2010–2021 / 2021–2025 / 2010–2025 | +6.8 / −0.6 / +4.8 |
| Real prices, %/yr, 2016–2025: primary / secondary | −0.2 / 0.0 |
| Real prices during the war, %/yr: primary / secondary | +1.4 / −0.2 |
| Rent-to-wage share (Ukraine): 2021 / 2023 / 2025 | 31.9% / 43.9% / 36.9% |
| Regional gap in rent share (max/min): 2021 → 2025 | 2.4 → 3.8-fold |
| Price-to-wage in 2036 (2025 = 100), baseline: primary / secondary | 58 / 60 |
| Price-to-wage in 2036, worst case: primary / secondary | 124 / 108 |
| Back-cast MAPE: wage / rent / secondary / primary | 4.7% / 5.4% / 6.6% / 9.1% |
| Back-cast regional rent / rent share 2025 | 16.0% / 38.1% |

The model systematically underestimates wartime house prices and rents. At regional level, the model trained on pre-war data could not anticipate the migration shock: the west was underestimated by 20–28 pp, Kharkiv and Kyiv City were overestimated. The regional forecasts for 2036 are therefore the least reliable part of the system.

## Live calculator
**[Open the calculator](https://skrymlnr.github.io/housing-project-/)**

## Key results
![Wages: nominal vs real](outputs/01_wage_nominal_vs_real.png)
![Growth gap](outputs/03_growth_gap.png)
![Regional rent share 2021–2025](outputs/04_regional_rent_share_2021_2025.png)
![Forecast to 2036](outputs/05_forecast_2036_scenarios.png)
![Back-cast](outputs/08_backcast_national.png)

Full tables: [`outputs/`](outputs/) · Summary: [`outputs/summary.txt`](outputs/summary.txt)


## Limitations

- The house price indices give no prices in UAH per square metre, so an indicator such as "how many years of wages a flat costs" cannot be built; only relative dynamics.
- The national rent share uses the PFU wage, the regional one uses the Derzhstat wage (which is higher), so the two shares are not directly comparable.
- The rent series is short (from 2017), so the rent scenario range is narrow (2.5–3.1% a year in real terms) and probably understates uncertainty.
- The forecast extrapolates historical trends. Peace, mass return of people, affordable housing programmes or a new shock could move the paths outside the scenario range.
