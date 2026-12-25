"""Demographic forecasting — Phase 2.

Primary model: damped recent trend. Benchmarks: repeat-last-value, SARIMA, Prophet.
Scored on actual 2018-2023 data after training on 1980-2017, then refitted through
2023 to project to 2035 with 80% and 95% intervals.
"""
from __future__ import annotations

import json
import logging
import re
import warnings
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils import IPEDS_DIR, NCES_DIR, OUTPUT_DIR, set_seeds

log = logging.getLogger(__name__)

TRAIN_END = 2017
TEST_START = 2018
TEST_END = 2023
HORIZON_END = 2035

TREND_YEARS = 3  # recent years averaged for the trend
DAMPING = 0.8  # share of the trend kept each further year
BACKTEST_FIRST_ORIGIN = 1991
BACKTEST_HORIZON = 6

# IPEDS EFFY column names for race/ethnicity totals
RACE_COLS: dict[str, str] = {
    "White": "EFYWHITT",
    "Black": "EFYBKAAT",
    "Hispanic": "EFYHISPT",
    "Asian": "EFYASIAT",
    "AmIndian": "EFYAIANT",
    "PacIsl": "EFYNHPIT",
    "TwoOrMore": "EFY2MORT",
    "Unknown": "EFYUNKNT",
    "NonresAlien": "EFYNRALT",
}

# Matches NCES footnote markers like \1\ or \12\
_FOOTNOTE_PAT = re.compile(r'\\\d+\\')


def _clean_year(val) -> Optional[int]:
    """Strip NCES footnote markers and return integer year; None for non-year cells."""
    s = _FOOTNOTE_PAT.sub("", str(val)).strip()
    # School-year format: "1979-80" or "2030-31" → take the ending year
    m = re.match(r"^(\d{4})-(\d{2,4})$", s)
    if m:
        start = int(m.group(1))
        end_s = m.group(2)
        if len(end_s) == 2:
            century = (start // 100) * 100
            end = century + int(end_s)
            if end < start:
                end += 100
        else:
            end = int(end_s)
        return end
    if re.match(r"^\d{4}$", s):
        return int(s)
    return None


def _parse_nces_table(
    path: Path, year_col: int, value_col: int, value_name: str
) -> pd.DataFrame:
    """Parse an NCES XLS table. Returns DataFrame with [year, value_name]."""
    raw = pd.read_excel(path, header=None)
    records = []
    for _, row in raw.iterrows():
        yr = _clean_year(row[year_col])
        if yr is None:
            continue
        try:
            val = float(str(row[value_col]).replace(",", "").strip())
        except (ValueError, TypeError):
            continue
        if np.isnan(val) or val <= 0:
            continue
        records.append({"year": yr, value_name: val})

    return (
        pd.DataFrame(records)
        .drop_duplicates("year")
        .sort_values("year")
        .reset_index(drop=True)
    )


def _load_series(file_name: str, value_name: str, start_year: int) -> pd.DataFrame:
    """Continuous annual series from start_year; gaps filled by linear interpolation."""
    df = _parse_nces_table(NCES_DIR / file_name, 0, 1, value_name)
    df = df[df["year"] >= start_year]
    full = pd.DataFrame({"year": range(int(df["year"].min()), int(df["year"].max()) + 1)})
    df = full.merge(df, on="year", how="left")
    df[value_name] = df[value_name].interpolate(method="linear")
    return df


def load_total_enrollment(start_year: int = 1980) -> pd.DataFrame:
    """NCES 303.10 (2024 edition): actual total fall enrollment through 2023."""
    return _load_series("tabn303.10.xlsx", "enrollment", start_year)


def load_hs_graduates(start_year: int = 1986) -> pd.DataFrame:
    """NCES 219.10 (2024 edition): high school graduates through 2022-23.

    NCES counted 2012-13, 2018-19 and 2022-23 and estimated the years between them.
    """
    return _load_series("tabn219.10.xlsx", "hs_graduates", start_year)


def load_hs_graduate_projections() -> pd.DataFrame:
    """NCES's own projection of high school graduates, 2023-24 to 2031-32."""
    return _load_series("tabn219.10_projected.xlsx", "nces_projection", 2024)


def load_ipeds_race_enrollment() -> pd.DataFrame:
    """Aggregate IPEDS EFFY 2018-2022 to national enrollment by race/ethnicity.

    Returns DataFrame with columns: year, total, White, Black, Hispanic, Asian, etc.
    """
    records = []
    for year in range(2018, 2023):
        zip_path = IPEDS_DIR / f"EFFY{year}.zip"
        if not zip_path.exists():
            log.warning("missing %s", zip_path.name)
            continue
        with zipfile.ZipFile(zip_path) as zf:
            csv_name = next(
                n for n in zf.namelist()
                if n.lower().endswith(".csv") and "rv" not in n.lower()
            )
            df = pd.read_csv(zf.open(csv_name), encoding="latin-1", low_memory=False)

        # EFFYLEV == 1 = "All students" (consistent across 2018-2022)
        df = df[df["EFFYLEV"] == 1].copy()

        row: dict[str, object] = {"year": year}
        for col_name, ipeds_col in [("total", "EFYTOTLT")] + list(RACE_COLS.items()):
            if ipeds_col in df.columns:
                row[col_name] = pd.to_numeric(df[ipeds_col], errors="coerce").sum()
            else:
                row[col_name] = np.nan
        records.append(row)

    return pd.DataFrame(records).sort_values("year").reset_index(drop=True)


def _to_prophet_df(df: pd.DataFrame, year_col: str, value_col: str) -> pd.DataFrame:
    """Convert year + value DataFrame to Prophet format (ds, y)."""
    return pd.DataFrame({
        "ds": pd.to_datetime(df[year_col].astype(str) + "-12-31"),
        "y": df[value_col].astype(float),
    })


def _silence_prophet() -> None:
    """Suppress noisy Prophet / CmdStan logging."""
    logging.getLogger("prophet").setLevel(logging.WARNING)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    try:
        import cmdstanpy
        cmdstanpy.utils.get_logger().setLevel(logging.ERROR)
    except Exception:
        pass


def train_prophet(
    train_df: pd.DataFrame,
    *,
    changepoint_prior_scale: float = 0.05,
    interval_width: float = 0.80,
) -> object:
    """Fit Prophet on annual training data. train_df must have (ds, y) columns."""
    from prophet import Prophet  # noqa: PLC0415 — lazy import

    _silence_prophet()
    m = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=changepoint_prior_scale,
        interval_width=interval_width,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(train_df)
    return m


def train_sarima(
    train_series: pd.Series,
    order: tuple = (1, 1, 1),
) -> object:
    """Fit SARIMAX with given order on annual data. Returns fitted result."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: PLC0415

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = SARIMAX(train_series, order=order, trend="c").fit(disp=False)
    return result


def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def damped_trend(series: np.ndarray, steps: int) -> np.ndarray:
    """Last value plus the average recent yearly change, fading by DAMPING each year."""
    values = np.asarray(series, dtype=float)
    slope = (values[-1] - values[-1 - TREND_YEARS]) / TREND_YEARS
    return values[-1] + slope * np.cumsum(DAMPING ** np.arange(1, steps + 1))


def repeat_last(series: np.ndarray, steps: int) -> np.ndarray:
    return np.repeat(float(np.asarray(series)[-1]), steps)


def _sarima_forecast(series: np.ndarray, steps: int) -> np.ndarray:
    return np.asarray(train_sarima(pd.Series(series)).forecast(steps), dtype=float)


def backtest(df: pd.DataFrame, value_col: str, method, horizon: int = BACKTEST_HORIZON) -> pd.DataFrame:
    """Forecast from every start year since BACKTEST_FIRST_ORIGIN, using only earlier data.

    Returns one row per (origin, step) with the relative error.
    """
    s = df.set_index("year")[value_col]
    rows = []
    for origin in range(BACKTEST_FIRST_ORIGIN, int(s.index.max())):
        actual = s.loc[origin + 1: origin + horizon].values
        pred = method(s.loc[:origin].values, len(actual))
        rows += [
            {"origin": origin, "step": i + 1, "error": p / a - 1}
            for i, (a, p) in enumerate(zip(actual, pred))
        ]
    return pd.DataFrame(rows)


def _backtest_mape(errors: pd.DataFrame, horizon: int = BACKTEST_HORIZON) -> float:
    """Mean error over start years that have a full horizon of actual data."""
    full = errors.groupby("origin").filter(lambda g: len(g) == horizon)
    return float(full.groupby("origin")["error"].apply(lambda e: e.abs().mean()).mean() * 100)


def forecast_series(df: pd.DataFrame, value_col: str, series_name: str) -> tuple[pd.DataFrame, dict]:
    """Hold-out predictions for 2018-2023, then a refitted projection to 2035.

    Interval widths come from the size of past backtest errors at each distance.
    """
    n_test = TEST_END - TRAIN_END
    n_future = HORIZON_END - TEST_END
    train = df[df["year"] <= TRAIN_END]
    actual = df.loc[df["year"].between(TEST_START, TEST_END), value_col].values
    methods = {"damped_trend": damped_trend, "repeat_last": repeat_last, "sarima": _sarima_forecast}

    metrics: dict = {}
    for name, method in methods.items():
        metrics[f"{name}_mape"] = _mape(actual, method(train[value_col].values, n_test))
        metrics[f"{name}_backtest_mape"] = _backtest_mape(backtest(df, value_col, method))

    errors = backtest(df, value_col, damped_trend, n_future)
    rmse = errors.groupby("step")["error"].apply(lambda e: float(np.sqrt(np.mean(e**2)))).values

    parts = [df[df["year"] <= TRAIN_END].rename(columns={value_col: "actual"})]
    for fit_end, steps in [(TRAIN_END, n_test), (TEST_END, n_future)]:
        fit = df[df["year"] <= fit_end]
        years = np.arange(fit_end + 1, fit_end + steps + 1)
        yhat = damped_trend(fit[value_col].values, steps)
        part = pd.DataFrame({"year": years, "yhat": yhat})
        part["actual"] = part["year"].map(df.set_index("year")[value_col])
        for level, z in [(80, 1.282), (95, 1.960)]:
            part[f"lower_{level}"] = yhat * (1 - z * rmse[:steps])
            part[f"upper_{level}"] = yhat * (1 + z * rmse[:steps])

        future = pd.DataFrame({"ds": pd.to_datetime([f"{y}-12-31" for y in years])})
        part["prophet_yhat"] = train_prophet(_to_prophet_df(fit, "year", value_col)).predict(future)["yhat"].values
        part["sarima_yhat"] = _sarima_forecast(fit[value_col].values, steps)
        parts.append(part)

    out = pd.concat(parts, ignore_index=True)
    out["series"] = series_name
    out["segment"] = "total"
    test_rows = out[out["year"].between(TEST_START, TEST_END)]
    metrics["prophet_mape"] = _mape(actual, test_rows["prophet_yhat"].values)
    return out, metrics


def race_trends(race_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Straight-line trends to 2035, with how much the answer moves by years used.

    Only five years of data exist, so these are illustrations, not forecasts.
    """
    years = np.arange(race_df["year"].min(), HORIZON_END + 1)
    last_year = int(race_df["year"].max())
    windows = [(y, last_year) for y in range(int(race_df["year"].min()), last_year - 1)]
    windows.append((int(race_df["year"].min()), last_year - 1))
    frames, change = [], {}
    for group in RACE_COLS:
        s = race_df.set_index("year")[group].astype(float)
        yhat = np.polyval(np.polyfit(s.index, s.values, 1), years)
        frames.append(pd.DataFrame({
            "year": years, "series": "race_enrollment", "segment": group,
            "actual": s.reindex(years).values, "yhat": yhat,
        }))
        pct = [
            (np.polyval(np.polyfit(s.loc[a:b].index, s.loc[a:b].values, 1), HORIZON_END) / s.iloc[-1] - 1) * 100
            for a, b in windows
        ]
        change[group] = {"trend": pct[0], "low": min(pct), "high": max(pct)}
    return pd.concat(frames, ignore_index=True), change


COLUMNS = [
    "year", "series", "segment", "actual", "nces_projection",
    "yhat", "lower_80", "upper_80", "lower_95", "upper_95",
    "prophet_yhat", "sarima_yhat",
]


def run_phase2(save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Full Phase 2 pipeline: load → backtest → forecast → save.

    Returns (forecasts_df, metrics_dict).
    """
    set_seeds()
    frames, metrics = [], {}
    for name, df, value_col in [
        ("total_enrollment", load_total_enrollment(), "enrollment"),
        ("hs_graduates", load_hs_graduates(), "hs_graduates"),
    ]:
        out, metrics[name] = forecast_series(df, value_col, name)
        log.info("%s MAPE: %s", name, {k: round(v, 2) for k, v in metrics[name].items()})
        if name == "hs_graduates":
            out = out.merge(load_hs_graduate_projections(), on="year", how="left")
        frames.append(out)

    race, metrics["race_change_2022_to_2035_pct"] = race_trends(load_ipeds_race_enrollment())
    combined = pd.concat([*frames, race], ignore_index=True)[COLUMNS]

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        combined.to_csv(OUTPUT_DIR / "forecasts.csv", index=False)
        (OUTPUT_DIR / "forecast_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        log.info("Saved forecasts.csv (%d rows)", len(combined))

    return combined, metrics
