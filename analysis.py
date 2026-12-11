"""
Housing Affordability and Structural Inequality in Ukraine (2010–2036)

Blocks 1–3: data cleaning, analytical system, 3-scenario forecast, back-cast.
Run:     python3 analysis.py
Input:   data/wages.xlsx, data/housing_indices.xlsx, data/cpi_rent_ipc.xlsx
Output:  outputs/*.csv, outputs/*.png, outputs/summary.txt
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

PREWAR = (2010, 2021)      # pre-war period
WAR = (2022, 2026)         # full-scale war period
LAST_FULL_YEAR = 2025      # 2026 is incomplete (PFU to Sep, Derzhstat to Oct)
FORECAST_END = 2036

# Month names exactly as they appear in the source wage file (Ukrainian)
MONTHS_UA = ["січень", "лютий", "березень", "квітень", "травень", "червень",
             "липень", "серпень", "вересень", "жовтень", "листопад", "грудень"]
MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS_UA)}

# Source region names (Ukrainian, as in the files) -> English
REGION_EN = {
    "Україна": "Ukraine", "Україна (Держстат)": "Ukraine", "Україна (ПФУ)": "Ukraine (PFU)",
    "Київ": "Kyiv City", "м.Київ": "Kyiv City",
    "Вінницька": "Vinnytsia", "Волинська": "Volyn", "Дніпропетровська": "Dnipropetrovsk",
    "Донецька": "Donetsk", "Житомирська": "Zhytomyr", "Закарпатська": "Zakarpattia",
    "Запорізька": "Zaporizhzhia", "Івано-Франківська": "Ivano-Frankivsk",
    "Київська": "Kyiv Oblast", "Кіровоградська": "Kirovohrad", "Луганська": "Luhansk",
    "Львівська": "Lviv", "Миколаївська": "Mykolaiv", "Одеська": "Odesa",
    "Полтавська": "Poltava", "Рівненська": "Rivne", "Сумська": "Sumy",
    "Тернопільська": "Ternopil", "Харківська": "Kharkiv", "Херсонська": "Kherson",
    "Хмельницька": "Khmelnytskyi", "Черкаська": "Cherkasy", "Чернівецька": "Chernivtsi",
    "Чернігівська": "Chernihiv", "АР Крим": "Crimea",
    "Автономна Республіка Крим": "Crimea", "м.Севастополь": "Sevastopol",
    "Севастополь": "Sevastopol",
}


def region_en(name):
    return REGION_EN.get(name, name)


# ---------------------------------------------------------------------------
# 1. LOADING AND CLEANING
# ---------------------------------------------------------------------------
def to_num(s):
    """Convert 'NA', 'C', blanks and comma decimals to numbers."""
    return pd.to_numeric(
        pd.Series(s).astype(str).str.replace(",", ".", regex=False)
        .replace({"NA": np.nan, "C": np.nan, "nan": np.nan, "None": np.nan}),
        errors="coerce",
    ).values


def load_wages():
    """Regional and national wages, monthly -> annual averages.
    Returns: pfu_annual (PFU, the only continuous national series) and
             stat_annual (Derzhstat, by region; a year counts if >= 9 months exist)."""
    raw = pd.read_excel(DATA / "wages.xlsx", sheet_name="По регіонах і місяцях")
    raw["Рік"] = raw["Рік"].astype(int)
    raw["month"] = raw["Місяць"].map(MONTH_NUM)
    regions = [c for c in raw.columns if c not in ("Рік", "Місяць", "month")]
    long = raw.melt(id_vars=["Рік", "month"], value_vars=regions,
                    var_name="region", value_name="wage")
    long["wage"] = to_num(long["wage"])
    long = long.rename(columns={"Рік": "year"})

    pfu = long[long["region"] == "Україна (ПФУ)"].dropna(subset=["wage"])
    pfu_annual = pfu.groupby("year")["wage"].mean()

    stat = long[long["region"] != "Україна (ПФУ)"].dropna(subset=["wage"]).copy()
    stat["region"] = stat["region"].map(region_en)   # harmonise with the rent file
    stat_annual = stat.groupby(["region", "year"])["wage"].agg(["mean", "count"]).reset_index()
    stat_annual = stat_annual[stat_annual["count"] >= 9].rename(columns={"mean": "wage"})
    return pfu_annual, stat_annual[["region", "year", "wage"]]


def load_housing():
    """Quarterly house price indices. We use index4 ('to the corresponding period of the
    previous year'), so quarterly errors do not accumulate."""
    h = pd.read_excel(DATA / "housing_indices.xlsx",
                      sheet_name="Індекси цін на житло.ua", header=0)
    h = h.iloc[1:].copy()          # first row holds Ukrainian captions
    h.columns = ["code", "attr", "period", "idx1", "idx2", "idx3", "idx4"]
    h["code"] = h["code"].astype(str).str.zfill(3)
    h["year"] = h["period"].str.slice(0, 4).astype(int)
    h["q"] = h["period"].str.extract(r"Q(\d)")[0].astype(int)
    for c in ["idx1", "idx2", "idx3", "idx4"]:
        h[c] = to_num(h[c])
    keep = {"100": "primary", "200": "secondary", "010": "total"}
    h = h[h["code"].isin(keep)].copy()
    h["market"] = h["code"].map(keep)
    return h


def load_cpi_and_rent():
    """Annual CPI (headline, year on year) and average rent for a 1-room flat by region."""
    c = pd.read_excel(DATA / "cpi_rent_ipc.xlsx", sheet_name=0)
    ua_cpi = c[(c["Територіальний розріз"] == "Україна") &
               (c["Тип товарів і послуг"] == "Індекс споживчих цін") &
               (c["Базисний період"] == "Рік до попереднього року")]
    cpi_year = {}
    for col in c.columns:
        if re.fullmatch(r"\d{4}", str(col)) and len(ua_cpi):
            cpi_year[int(col)] = to_num([ua_cpi.iloc[0][col]])[0]
    cpi_year = pd.Series(cpi_year).sort_index()

    rent = c[c["Тип товарів і послуг"].str.contains("оренду 1-кімнатної", na=False)].copy()
    month_cols = [col for col in c.columns if re.fullmatch(r"\d{4}-M\d{2}", str(col))]
    rent_long = rent.melt(id_vars=["Територіальний розріз"], value_vars=month_cols,
                          var_name="ym", value_name="rent")
    rent_long["year"] = rent_long["ym"].str.slice(0, 4).astype(int)
    rent_long["month"] = rent_long["ym"].str.slice(6, 8).astype(int)
    rent_long["rent"] = to_num(rent_long["rent"])
    rent_long["region"] = rent_long["Територіальний розріз"].map(region_en)
    rent_annual = (rent_long.dropna(subset=["rent"])
                   .groupby(["region", "year"])["rent"]
                   .agg(["mean", "count"]).reset_index())
    rent_annual = rent_annual[rent_annual["count"] >= 9].rename(columns={"mean": "rent"})
    return cpi_year, rent_annual[["region", "year", "rent"]]


def chain_index(yoy_by_year, base_year):
    """Chain-linked index (base year = 100) from 'year on previous year' indices (prev = 100)."""
    s = pd.Series(yoy_by_year).sort_index()
    level = {base_year: 100.0}
    for y in sorted(s.index):
        if y - 1 in level and not np.isnan(s[y]):
            level[y] = level[y - 1] * s[y] / 100.0
    for y in sorted(s.index, reverse=True):
        if y + 1 in level and y not in level and not np.isnan(s[y + 1]):
            level[y] = level[y + 1] * 100.0 / s[y + 1]
    return pd.Series(level).sort_index()


# ---------------------------------------------------------------------------
# 2. ANALYTICS: nominal / real wage, house prices, rent, growth gap
# ---------------------------------------------------------------------------
def build_national_panel(pfu_annual, housing, cpi_year, rent_annual):
    """Annual national panel, 2010–2026.

    • Wage — PFU (the only continuous series; Derzhstat did not publish 2022–2024).
    • House prices — index4 of the last available quarter of each year, chain-linked
      into an index with 2016 = 100.
    • Real values — nominal deflated by CPI, in 2025 prices.
    • 2026 is incomplete: shown, but never used as a forecast base."""
    years = list(range(2010, 2027))
    panel = pd.DataFrame(index=years)
    panel.index.name = "year"

    # CPI (year on year) -> level, base 2025 = 100
    cpi_lvl = chain_index(cpi_year.dropna().to_dict(), base_year=2010)
    cpi_lvl = cpi_lvl / cpi_lvl.loc[LAST_FULL_YEAR] * 100
    panel["cpi_yoy_pct"] = (cpi_year.reindex(years) - 100).values
    panel["cpi_level_2025_100"] = cpi_lvl.reindex(years).values
    defl = panel["cpi_level_2025_100"] / 100

    panel["wage_nominal"] = pfu_annual.reindex(years).values
    panel["wage_real_2025prices"] = panel["wage_nominal"] / defl

    # For each year: index4 of the last available quarter (Q4 = full year).
    # The data end in 2025 Q2, so 2025 = H1 2025 vs H1 2024 (preliminary estimate,
    # flagged in column 'housing_quarter_used').
    hp = housing[housing["idx4"].notna()].sort_values(["market", "year", "q"])
    last_q = hp.groupby(["market", "year"]).tail(1)
    panel["housing_quarter_used"] = (last_q[last_q["market"] == "primary"]
                                     .set_index("year")["q"].reindex(years).values)
    for mkt in ["primary", "secondary"]:
        yoy = last_q[last_q["market"] == mkt].set_index("year")["idx4"]
        lvl = chain_index(yoy.to_dict(), base_year=2016)
        panel[f"price_{mkt}_yoy_pct"] = (yoy.reindex(years) - 100).values
        panel[f"price_{mkt}_nominal_2016_100"] = lvl.reindex(years).values
        real = panel[f"price_{mkt}_nominal_2016_100"] / defl
        panel[f"price_{mkt}_real_2016_100"] = real / real.loc[2016] * 100

    ua_rent = rent_annual[rent_annual["region"] == "Ukraine"].set_index("year")["rent"]
    panel["rent_nominal"] = ua_rent.reindex(years).values
    panel["rent_real_2025prices"] = panel["rent_nominal"] / defl
    panel["rent_to_wage_pct"] = panel["rent_nominal"] / panel["wage_nominal"] * 100

    # Growth gap (pp): wage growth minus house price / rent growth
    w_yoy = panel["wage_nominal"].pct_change() * 100
    panel["wage_nominal_yoy_pct"] = w_yoy
    panel["wage_real_yoy_pct"] = panel["wage_real_2025prices"].pct_change() * 100
    for mkt in ["primary", "secondary"]:
        panel[f"gap_wage_minus_price_{mkt}_pp"] = w_yoy - panel[f"price_{mkt}_yoy_pct"]
        # Price-to-wage index, 2016 = 100 (> 100 means housing became less affordable)
        ratio = panel[f"price_{mkt}_nominal_2016_100"] / panel["wage_nominal"]
        panel[f"price_to_wage_{mkt}_2016_100"] = ratio / ratio.loc[2016] * 100
    panel["gap_wage_minus_rent_pp"] = w_yoy - panel["rent_nominal"].pct_change() * 100
    panel["period"] = np.where(panel.index <= PREWAR[1], "pre-war (2010–2021)", "war (2022–2026)")
    return panel


def period_summary(panel):
    """Pre-war vs war: compound annual growth rates (CAGR, %)."""
    def cagr(col, a, b):
        s = panel[col]
        if pd.isna(s.get(a)) or pd.isna(s.get(b)):
            return np.nan
        return ((s[b] / s[a]) ** (1 / (b - a)) - 1) * 100
    specs = [("Wage (nominal)", "wage_nominal", 2010),
             ("Wage (real)", "wage_real_2025prices", 2010),
             ("Prices: primary (nominal)", "price_primary_nominal_2016_100", 2016),
             ("Prices: primary (real)", "price_primary_real_2016_100", 2016),
             ("Prices: secondary (nominal)", "price_secondary_nominal_2016_100", 2016),
             ("Prices: secondary (real)", "price_secondary_real_2016_100", 2016),
             ("Rent, 1-room (nominal)", "rent_nominal", 2017),
             ("Rent, 1-room (real)", "rent_real_2025prices", 2017)]
    rows = []
    for name, col, start in specs:
        rows.append({"indicator": name, "series_start": start,
                     "pre-war (start–2021), %/yr": cagr(col, start, 2021),
                     "war (2021–2025), %/yr": cagr(col, 2021, LAST_FULL_YEAR),
                     "full period (start–2025), %/yr": cagr(col, start, LAST_FULL_YEAR)})
    return pd.DataFrame(rows)


def regional_affordability(wage_reg, rent_annual, year):
    """Regional rent-to-average-wage ratio (Derzhstat wages) for one year."""
    w = wage_reg[wage_reg["year"] == year][["region", "wage"]]
    r = rent_annual[rent_annual["year"] == year][["region", "rent"]]
    df = r.merge(w, on="region", how="inner")
    df = df[df["region"] != "Ukraine"]
    df["rent_to_wage_pct"] = df["rent"] / df["wage"] * 100
    df["year"] = year
    return df.sort_values("rent_to_wage_pct", ascending=False)


# ---------------------------------------------------------------------------
# 3. FORECAST: 3 period-based scenarios (in real terms)
# ---------------------------------------------------------------------------
def _cagr(s, a, b):
    return ((s.loc[b] / s.loc[a]) ** (1 / (b - a)) - 1) * 100


def period_scenarios(real_series, start, split, end):
    """Scenario real growth rates (%/yr) from history:
       base    = CAGR over the whole available period [start, end];
       min/max = lowest / highest CAGR among sub-periods [start, split] (pre-war)
                 and [split, end] (war), and the full period.
    Pre-war dynamics and the wartime shock are treated separately; base is a compromise."""
    s = real_series.dropna()
    full = _cagr(s, start, end)
    parts = [_cagr(s, start, split), _cagr(s, split, end)]
    return {"min": min(parts + [full]), "base": full, "max": max(parts + [full])}


def inflation_assumption(panel, a, b):
    """Inflation assumption used to convert real forecasts into nominal ones:
    median annual CPI in the window [a, b]."""
    x = panel.loc[a:b, "cpi_yoy_pct"].dropna()
    return float(np.median(x))


NATIONAL_SERIES = {
    # name: (real level column, nominal level column, first year)
    "price_primary": ("price_primary_real_2016_100", "price_primary_nominal_2016_100", 2016),
    "price_secondary": ("price_secondary_real_2016_100", "price_secondary_nominal_2016_100", 2016),
    "wage": ("wage_real_2025prices", "wage_nominal", 2010),   # full available series
    "rent_1room": ("rent_real_2025prices", "rent_nominal", 2017),
}


def forecast_national(panel):
    """Forecast 2026–2036 from the 2025 level (last full year).
    Real values in 2025 prices; nominal values use one baseline inflation assumption
    (median CPI 2016–2025), identical for all indicators and scenarios."""
    infl = inflation_assumption(panel, 2016, LAST_FULL_YEAR)
    out = []
    for name, (real_col, nom_col, start) in NATIONAL_SERIES.items():
        sc = period_scenarios(panel[real_col], start, 2021, LAST_FULL_YEAR)
        base_real = panel.loc[LAST_FULL_YEAR, real_col]
        base_nom = panel.loc[LAST_FULL_YEAR, nom_col]
        for scen, g in sc.items():
            for y in range(LAST_FULL_YEAR + 1, FORECAST_END + 1):
                k = y - LAST_FULL_YEAR
                out.append({"indicator": name, "scenario": scen, "year": y,
                            "real_growth_pct": g,
                            "real_value_2025prices": base_real * (1 + g / 100) ** k,
                            "nominal_value": base_nom * ((1 + g / 100) * (1 + infl / 100)) ** k,
                            "inflation_assumption_pct": infl})
    return pd.DataFrame(out)


def forecast_price_wage_gap(fc):
    """Price (or rent) to wage ratio in 2036 (2025 = 100) for every scenario combination.
    > 100 means housing costs grow faster than wages (affordability worsens)."""
    rows = []
    k = FORECAST_END - LAST_FULL_YEAR
    for mkt in ["price_primary", "price_secondary", "rent_1room"]:
        for ps in ["min", "base", "max"]:
            for ws in ["min", "base", "max"]:
                gp = fc[(fc["indicator"] == mkt) & (fc["scenario"] == ps)]["real_growth_pct"].iloc[0]
                gw = fc[(fc["indicator"] == "wage") & (fc["scenario"] == ws)]["real_growth_pct"].iloc[0]
                rows.append({"indicator": mkt, "price_scenario": ps, "wage_scenario": ws,
                             "growth_gap_pp_per_year": gp - gw,
                             "price_to_wage_2036_(2025=100)": ((1 + gp / 100) / (1 + gw / 100)) ** k * 100})
    return pd.DataFrame(rows)


def forecast_regional_affordability(wage_reg, rent_annual, panel, fc):
    """Forecast of the share of the average wage spent on a 1-room rental, by region, to 2036.

    Regional levels — 2025. Growth = national real scenario growth + regional offset:
      • rent: offset = regional CAGR − Ukraine CAGR, 2017–2025;
      • wage: offset = regional CAGR − Ukraine CAGR (Derzhstat), 2010–2025
        (end points exist; the missing 2022–2024 regional years are not needed for CAGR).
    The regional offset fades linearly (100% in 2026 -> ~9% in 2036): we assume the wartime
    migration shock in regional rents gradually weakens rather than lasting forever.
    Without fading, some regions exceed 100% of the wage — an extrapolation artefact.
    Inflation cancels out (rent and wage in the same prices), so the share does not depend on it.
    Affordability scenarios:
      pessimistic = max rent growth + min wage growth;
      baseline    = base + base;
      optimistic  = min rent growth + max wage growth."""
    def g(name, scen):
        return fc[(fc["indicator"] == name) & (fc["scenario"] == scen)]["real_growth_pct"].iloc[0]
    combos = {"pessimistic": ("max", "min"), "baseline": ("base", "base"), "optimistic": ("min", "max")}

    rent_ua = rent_annual[rent_annual["region"] == "Ukraine"].set_index("year")["rent"]
    wage_ua = wage_reg[wage_reg["region"] == "Ukraine"].set_index("year")["wage"]
    c_rent_ua = _cagr(rent_ua, 2017, LAST_FULL_YEAR)
    c_wage_ua = _cagr(wage_ua, 2010, LAST_FULL_YEAR)
    n = FORECAST_END - LAST_FULL_YEAR

    rows = []
    for reg in sorted(set(rent_annual["region"]) - {"Ukraine"}):
        r = rent_annual[rent_annual["region"] == reg].set_index("year")["rent"]
        w = wage_reg[wage_reg["region"] == reg].set_index("year")["wage"]
        need = [(r, 2017), (r, LAST_FULL_YEAR), (w, 2010), (w, LAST_FULL_YEAR)]
        if any(y not in s.index for s, y in need):
            continue
        off_r = _cagr(r, 2017, LAST_FULL_YEAR) - c_rent_ua
        off_w = _cagr(w, 2010, LAST_FULL_YEAR) - c_wage_ua
        share0 = r.loc[LAST_FULL_YEAR] / w.loc[LAST_FULL_YEAR] * 100
        for scen, (rs, ws) in combos.items():
            share = share0
            rows.append({"region": reg, "scenario": scen, "year": LAST_FULL_YEAR,
                         "rent_offset_pp": off_r, "wage_offset_pp": off_w,
                         "rent_to_wage_pct": share})
            for k in range(1, n + 1):
                fade = 1 - (k - 1) / n          # 1.0 in 2026 -> ~0.09 in 2036
                gr = g("rent_1room", rs) + off_r * fade
                gw = g("wage", ws) + off_w * fade
                share *= (1 + gr / 100) / (1 + gw / 100)
                rows.append({"region": reg, "scenario": scen, "year": LAST_FULL_YEAR + k,
                             "rent_offset_pp": off_r, "wage_offset_pp": off_w,
                             "rent_to_wage_pct": share})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. BACK-CAST: same model trained on 2016–2022 only, forecasting 2023–2025
# ---------------------------------------------------------------------------
def backcast_national(panel, train_end=2022, test=(2023, 2025)):
    """Tests the forecasting method itself (baseline scenario):
       real CAGR over the training window × inflation = median CPI of the training window.
    No 2023–2025 value (neither levels nor CPI) is used for training."""
    infl_tr = inflation_assumption(panel, 2016, train_end)
    rows = []
    for name, (real_col, nom_col, start) in NATIONAL_SERIES.items():
        s_real = panel[real_col]
        g_base = _cagr(s_real, start, train_end)
        g_pre = _cagr(s_real, start, 2021)
        base_nom = panel.loc[train_end, nom_col]
        for y in range(test[0], test[1] + 1):
            k = y - train_end
            pred = base_nom * ((1 + g_base / 100) * (1 + infl_tr / 100)) ** k
            pred_pre = base_nom * ((1 + g_pre / 100) * (1 + infl_tr / 100)) ** k
            act = panel.loc[y, nom_col]
            rows.append({"indicator": name, "year": y, "forecast": pred,
                         "forecast_prewar_trend_only": pred_pre, "actual": act,
                         "error_abs": pred - act, "error_pct": (pred - act) / act * 100})
    return pd.DataFrame(rows), infl_tr


def backcast_metrics(bc):
    """MAE / RMSE / MAPE / mean bias per indicator."""
    def m(d):
        e = d["forecast"] - d["actual"]
        return pd.Series({"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                          "MAPE_pct": (e.abs() / d["actual"]).mean() * 100,
                          "mean_bias_pct": d["error_pct"].mean()})
    return bc.groupby("indicator").apply(m, include_groups=False).reset_index()


def backcast_regional(wage_reg, rent_annual, panel):
    """Regional back-cast (no test-period leakage):
    A) 1-room rent: train 2017–2022, test 2023–2025 (same method as the forecast:
       regional real CAGR × inflation = median CPI 2017–2022);
    B) rent-to-wage share: train 2017–2021, test 2025. Derzhstat has no regional wages
       for 2022–2024, so 2025 is the only test year with an actual value."""
    defl = panel["cpi_level_2025_100"] / 100
    infl_tr = inflation_assumption(panel, 2017, 2022)
    rent_rows, ratio_rows = [], []
    for reg in sorted(set(rent_annual["region"]) - {"Ukraine"}):
        r = rent_annual[rent_annual["region"] == reg].set_index("year")["rent"].sort_index()
        w = wage_reg[wage_reg["region"] == reg].set_index("year")["wage"].sort_index()
        if 2017 in r.index and 2022 in r.index:
            r_real = r / defl.reindex(r.index)
            g = _cagr(r_real, 2017, 2022)
            for y in (2023, 2024, 2025):
                if y in r.index:
                    pred = r.loc[2022] * ((1 + g / 100) * (1 + infl_tr / 100)) ** (y - 2022)
                    rent_rows.append({"region": reg, "year": y, "forecast": pred, "actual": r.loc[y],
                                      "error_abs": pred - r.loc[y],
                                      "error_pct": (pred - r.loc[y]) / r.loc[y] * 100})
        if all(y in r.index for y in (2017, 2021, 2025)) and all(y in w.index for y in (2017, 2021, 2025)):
            gr, gw = _cagr(r, 2017, 2021), _cagr(w, 2017, 2021)
            share21 = r.loc[2021] / w.loc[2021] * 100
            pred = share21 * ((1 + gr / 100) / (1 + gw / 100)) ** 4
            act = r.loc[2025] / w.loc[2025] * 100
            ratio_rows.append({"region": reg, "share_2021_pct": share21, "forecast_2025_pct": pred,
                               "actual_2025_pct": act, "error_pp": pred - act,
                               "error_pct": (pred - act) / act * 100})
    return pd.DataFrame(rent_rows), pd.DataFrame(ratio_rows)


# ---------------------------------------------------------------------------
# RUN
# ---------------------------------------------------------------------------
def main():
    pfu_annual, wage_reg = load_wages()
    housing = load_housing()
    cpi_year, rent_annual = load_cpi_and_rent()

    panel = build_national_panel(pfu_annual, housing, cpi_year, rent_annual)
    periods = period_summary(panel)
    aff_2021 = regional_affordability(wage_reg, rent_annual, 2021)
    aff_2025 = regional_affordability(wage_reg, rent_annual, LAST_FULL_YEAR)
    aff_chg = aff_2025.merge(aff_2021[["region", "rent_to_wage_pct"]], on="region",
                             suffixes=("_2025", "_2021"))
    aff_chg["change_pp"] = aff_chg["rent_to_wage_pct_2025"] - aff_chg["rent_to_wage_pct_2021"]

    fc = forecast_national(panel)
    gap = forecast_price_wage_gap(fc)
    fc_reg = forecast_regional_affordability(wage_reg, rent_annual, panel, fc)

    bc, infl_tr = backcast_national(panel)
    bc_m = backcast_metrics(bc)
    bc_reg_rent, bc_reg_ratio = backcast_regional(wage_reg, rent_annual, panel)

    # --- save tables ---
    tables = {"01_panel_national.csv": (panel, True),
              "02_periods_prewar_vs_war.csv": (periods, False),
              "03_regional_rent_to_wage_2021_2025.csv": (aff_chg, False),
              "04_forecast_national_2026_2036.csv": (fc, False),
              "05_forecast_price_to_wage_gap_2036.csv": (gap, False),
              "06_forecast_regional_rent_share_2026_2036.csv": (fc_reg, False),
              "07_backcast_national_2023_2025.csv": (bc, False),
              "08_backcast_metrics.csv": (bc_m, False),
              "09_backcast_regional_rent.csv": (bc_reg_rent, False),
              "10_backcast_regional_rent_share_2025.csv": (bc_reg_ratio, False)}
    for fname, (df, idx) in tables.items():
        df.round(3).to_csv(OUT / fname, index=idx, encoding="utf-8-sig")

    # --- text summary ---
    L = []
    L.append("=== National panel (key years) ===")
    L.append(panel.loc[[2010, 2016, 2021, 2022, 2023, 2024, 2025],
                       ["wage_nominal", "wage_real_2025prices", "cpi_yoy_pct",
                        "price_primary_yoy_pct", "price_secondary_yoy_pct",
                        "rent_nominal", "rent_to_wage_pct",
                        "price_to_wage_primary_2016_100", "price_to_wage_secondary_2016_100"]
                       ].round(1).to_string())
    L.append("\n=== Pre-war vs war (CAGR, %/yr) ===")
    L.append(periods.round(1).to_string(index=False))
    L.append("\n=== Rent-to-wage by region, 2021 -> 2025 ===")
    L.append(aff_chg[["region", "rent_to_wage_pct_2021", "rent_to_wage_pct_2025", "change_pp"]]
             .round(1).to_string(index=False))
    s21, s25 = aff_2021["rent_to_wage_pct"], aff_2025["rent_to_wage_pct"]
    L.append(f"\nMax/min ratio 2021: {s21.max()/s21.min():.2f}; 2025: {s25.max()/s25.min():.2f}; "
             f"coefficient of variation 2021: {s21.std()/s21.mean():.3f}; 2025: {s25.std()/s25.mean():.3f}")
    L.append("\n=== Scenario real growth rates 2026–2036 (%/yr) ===")
    L.append(fc.groupby(["indicator", "scenario"])["real_growth_pct"].first().unstack()[["min", "base", "max"]].round(2).to_string())
    L.append(f"Inflation assumption (median CPI 2016–2025): {fc['inflation_assumption_pct'].iloc[0]:.1f}%")
    L.append("\n=== 2036: real values (2025 prices) ===")
    L.append(fc[fc["year"] == FORECAST_END].pivot(index="indicator", columns="scenario",
             values="real_value_2025prices")[["min", "base", "max"]].round(1).to_string())
    L.append("\n=== 2036: nominal values (baseline inflation) ===")
    L.append(fc[fc["year"] == FORECAST_END].pivot(index="indicator", columns="scenario",
             values="nominal_value")[["min", "base", "max"]].round(1).to_string())
    L.append("\n=== Price-to-wage 2036 (2025=100): matching scenarios and extreme combinations ===")
    g2 = gap[(gap["price_scenario"] == gap["wage_scenario"]) |
             ((gap["price_scenario"] == "max") & (gap["wage_scenario"] == "min")) |
             ((gap["price_scenario"] == "min") & (gap["wage_scenario"] == "max"))]
    L.append(g2.round(1).to_string(index=False))
    f36 = fc_reg[fc_reg["year"] == FORECAST_END].pivot(index="region", columns="scenario",
                                                    values="rent_to_wage_pct")
    f36["2025_actual"] = fc_reg[fc_reg["year"] == LAST_FULL_YEAR].groupby("region")["rent_to_wage_pct"].first()
    L.append("\n=== Rent-to-wage by region: 2025 and 2036 by scenario ===")
    L.append(f36[["2025_actual", "optimistic", "baseline", "pessimistic"]]
             .sort_values("baseline", ascending=False).round(1).to_string())
    L.append(f"\nCoefficient of variation 2036 (baseline): {f36['baseline'].std()/f36['baseline'].mean():.3f}")
    L.append(f"\n=== National back-cast (training 2016–2022; training inflation {infl_tr:.1f}%) ===")
    L.append(bc.round(1).to_string(index=False))
    L.append(bc_m.round(2).to_string(index=False))
    L.append(f"\n=== Regional rent back-cast 2023–2025: MAPE {bc_reg_rent['error_pct'].abs().mean():.1f}%, "
             f"bias {bc_reg_rent['error_pct'].mean():.1f}%, regions {bc_reg_rent['region'].nunique()} ===")
    L.append(bc_reg_rent.groupby("year")["error_pct"].agg(MAPE=lambda x: x.abs().mean(), bias="mean").round(1).to_string())
    L.append(f"\n=== Rent-share back-cast 2025 (training 2017–2021): MAE {bc_reg_ratio['error_pp'].abs().mean():.1f} pp, "
             f"MAPE {bc_reg_ratio['error_pct'].abs().mean():.1f}%, regions {len(bc_reg_ratio)} ===")
    L.append(bc_reg_ratio.sort_values("error_pp").round(1).to_string(index=False))
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    make_charts(panel, aff_chg, fc, gap, fc_reg, bc, bc_m, bc_reg_rent, bc_reg_ratio)


# ---------------------------------------------------------------------------
# CHARTS
# ---------------------------------------------------------------------------
C = {"min": "#8a96a3", "base": "#1f5fa8", "max": "#d07a1f",
     "pessimistic": "#b83b3b", "baseline": "#1f5fa8", "optimistic": "#2e8b57",
     "actual": "#222222", "war": "#f3e7e7"}


def _war(ax, x0=2021.5, x1=2025.5):
    ax.axvspan(x0, x1, color=C["war"], lw=0, zorder=0)


def _save(fig, name):
    for ax in fig.axes:
        if not ax.images and ax.get_xlabel() == "":   # year axes -> whole years only
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def make_charts(panel, aff_chg, fc, gap, fc_reg, bc, bc_m, bc_reg_rent, bc_reg_ratio):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    hist = panel.loc[:LAST_FULL_YEAR]

    # 1. Nominal vs real wage
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _war(ax)
    ax.plot(hist.index, hist["wage_nominal"], marker="o", color=C["base"], label="nominal")
    ax.plot(hist.index, hist["wage_real_2025prices"], marker="o", color=C["max"], label="real (2025 prices)")
    ax.set_ylabel("UAH per month")
    ax.set_title("Average wage: nominal and real, 2010–2025 (PFU)\nshaded: full-scale war period")
    ax.legend(frameon=False)
    _save(fig, "01_wage_nominal_vs_real.png")

    # 2. House prices, rent and wage — real terms, 2016 = 100
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _war(ax)
    h = hist.loc[2016:]
    w = h["wage_real_2025prices"] / h.loc[2016, "wage_real_2025prices"] * 100
    ax.plot(h.index, h["price_primary_real_2016_100"], marker="o", color="#1f5fa8", label="prices: primary market")
    ax.plot(h.index, h["price_secondary_real_2016_100"], marker="o", color="#6aa3d9", label="prices: secondary market")
    ax.plot(h.index, w, marker="o", color=C["max"], label="wage")
    rr = h.loc[2017:, "rent_real_2025prices"]
    ax.plot(rr.index, rr / rr.iloc[0] * w.loc[2017], marker="o", color="#7a4fa3",
            label="1-room rent (from 2017, anchored to the 2017 wage level)")
    ax.axhline(100, color="#999", lw=0.8)
    ax.set_title("Real (inflation-adjusted) dynamics, 2016 = 100")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "02_real_prices_rent_wage.png")

    # 3. Growth gap wage − price (pp)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _war(ax)
    h = hist.loc[2017:]
    x = np.array(h.index)
    ax.bar(x - 0.27, h["gap_wage_minus_price_primary_pp"], width=0.27, color="#1f5fa8", label="wage − primary")
    ax.bar(x, h["gap_wage_minus_price_secondary_pp"], width=0.27, color="#6aa3d9", label="wage − secondary")
    ax.bar(x + 0.27, h["gap_wage_minus_rent_pp"], width=0.27, color="#7a4fa3", label="wage − rent")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("pp")
    ax.set_title("Growth gap: > 0 means wages grew faster than housing costs")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "03_growth_gap.png")

    # 4. Rent-to-wage by region, 2021 vs 2025
    m = aff_chg.sort_values("rent_to_wage_pct_2025")
    fig, ax = plt.subplots(figsize=(8, 8.5))
    y = np.arange(len(m))
    ax.hlines(y, m["rent_to_wage_pct_2021"], m["rent_to_wage_pct_2025"], color="#c9d1d9", lw=2.5)
    ax.scatter(m["rent_to_wage_pct_2021"], y, color=C["min"], s=30, label="2021", zorder=3)
    ax.scatter(m["rent_to_wage_pct_2025"], y, color=C["base"], s=30, label="2025", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(m["region"])
    ax.set_xlabel("% of the regional average wage spent on renting a 1-room flat")
    ax.set_title("Rental affordability by region: 2021 → 2025")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "04_regional_rent_share_2021_2025.png")

    # 5. Forecast to 2036 — three scenarios (real terms, 2025 prices)
    titles = {"price_primary": "Primary market, real (2016 = 100)",
              "price_secondary": "Secondary market, real (2016 = 100)",
              "wage": "Average wage, UAH in 2025 prices",
              "rent_1room": "1-room rent, UAH/month in 2025 prices"}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    for ax, (key, (real_col, _, start)) in zip(axes.flat, NATIONAL_SERIES.items()):
        hs = panel.loc[start:LAST_FULL_YEAR, real_col]
        _war(ax)
        ax.plot(hs.index, hs.values, color=C["actual"], lw=1.8, marker="o", ms=3, label="actual")
        d = {s: fc[(fc["indicator"] == key) & (fc["scenario"] == s)] for s in ["min", "base", "max"]}
        ax.fill_between([LAST_FULL_YEAR] + d["min"]["year"].tolist(),
                        [hs.iloc[-1]] + d["min"]["real_value_2025prices"].tolist(),
                        [hs.iloc[-1]] + d["max"]["real_value_2025prices"].tolist(),
                        color=C["base"], alpha=0.10, lw=0)
        for s in ["min", "base", "max"]:
            ax.plot([LAST_FULL_YEAR] + d[s]["year"].tolist(),
                    [hs.iloc[-1]] + d[s]["real_value_2025prices"].tolist(),
                    color=C[s], lw=2 if s == "base" else 1.3, ls="-" if s == "base" else "--",
                    label=f"{s} ({d[s]['real_growth_pct'].iloc[0]:+.1f}%/yr)")
        ax.set_title(titles[key], fontsize=10)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Scenarios to 2036 in real terms — possible paths, not a guaranteed forecast", fontsize=11)
    _save(fig, "05_forecast_2036_scenarios.png")

    # 6. Price-to-wage 2036 (heatmap of scenario combinations)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    order = ["min", "base", "max"]
    for ax, mkt, ttl in zip(axes, ["price_primary", "price_secondary", "rent_1room"],
                            ["Primary market", "Secondary market", "1-room rent"]):
        g = gap[gap["indicator"] == mkt].pivot(index="price_scenario", columns="wage_scenario",
                                               values="price_to_wage_2036_(2025=100)").loc[order, order]
        ax.imshow(g.values, cmap="RdBu_r", vmin=40, vmax=160)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{g.values[i, j]:.0f}", ha="center", va="center", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels(order); ax.set_yticks(range(3)); ax.set_yticklabels(order)
        ax.set_xlabel("wage scenario"); ax.set_ylabel("price scenario")
        ax.set_title(ttl); ax.grid(False)
    fig.suptitle("Housing cost / wage in 2036 (2025 = 100): > 100 means affordability worsens", fontsize=11)
    _save(fig, "06_price_to_wage_2036_matrix.png")

    # 7. Regional rent share in 2036
    f36 = fc_reg[fc_reg["year"] == FORECAST_END].pivot(index="region", columns="scenario",
                                                    values="rent_to_wage_pct")
    f36["2025"] = fc_reg[fc_reg["year"] == LAST_FULL_YEAR].groupby("region")["rent_to_wage_pct"].first()
    f36 = f36.sort_values("baseline")
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    y = np.arange(len(f36))
    ax.hlines(y, f36["optimistic"], f36["pessimistic"], color="#d5dbe1", lw=4)
    ax.scatter(f36["2025"], y, marker="|", s=120, color=C["actual"], label="2025 (actual)", zorder=4)
    for s in ["optimistic", "baseline", "pessimistic"]:
        ax.scatter(f36[s], y, color=C[s], s=28, label=f"2036: {s}", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(f36.index)
    ax.set_xlabel("% of the regional average wage spent on renting a 1-room flat")
    ax.set_title("Rental affordability in 2036: scenario range")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    _save(fig, "07_regional_rent_share_2036.png")

    # 8. National back-cast
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    names = {"price_primary": "Primary market (index)", "price_secondary": "Secondary market (index)",
             "wage": "Wage, UAH", "rent_1room": "1-room rent, UAH"}
    for ax, (key, (_, nom_col, start)) in zip(axes, NATIONAL_SERIES.items()):
        hs = panel.loc[start:LAST_FULL_YEAR, nom_col]
        d = bc[bc["indicator"] == key]
        ax.axvspan(2022.5, 2025.5, color="#eef3f9", lw=0, zorder=0)
        ax.plot(hs.index, hs.values, color=C["actual"], marker="o", ms=3, label="actual")
        ax.plot([2022] + d["year"].tolist(), [hs.loc[2022]] + d["forecast"].tolist(),
                color=C["max"], marker="s", ms=4, ls="--", label="back-cast")
        mape = bc_m.set_index("indicator").loc[key, "MAPE_pct"]
        ax.set_title(f"{names[key]}\nMAPE {mape:.1f}%", fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Back-cast: model trained on 2016–2022, forecasting 2023–2025 (test period shaded)", fontsize=11)
    _save(fig, "08_backcast_national.png")

    # 9. Regional back-cast: rent share 2025, forecast vs actual
    d = bc_reg_ratio
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(d["actual_2025_pct"], d["forecast_2025_pct"], color=C["base"])
    for _, row in d.iterrows():
        ax.annotate(row["region"], (row["actual_2025_pct"], row["forecast_2025_pct"]), fontsize=7,
                    xytext=(3, 2), textcoords="offset points")
    lim = [0, max(d["actual_2025_pct"].max(), d["forecast_2025_pct"].max()) * 1.1]
    ax.plot(lim, lim, color="#999", lw=0.8, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("actual 2025, % of wage spent on rent")
    ax.set_ylabel("back-cast from 2017–2021, %")
    ax.set_title("Regional rental affordability: 2025 back-cast\npoints below the diagonal: model underestimated rent pressure")
    _save(fig, "09_backcast_regional_share.png")


if __name__ == "__main__":
    main()
