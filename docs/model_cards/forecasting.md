# Model Card — Demographic Forecasting

## Model Details

| Attribute | Value |
|-----------|-------|
| Task | Time-series forecasting of US college enrollment and high school graduate population |
| Primary algorithm | Damped trend: last value plus the average yearly change over three years, fading by 20% a year |
| Benchmarks | Repeat last value, SARIMA(1,1,1) with drift, Prophet |
| Data | NCES Digest 303.10 and 219.10 (2024 editions), actual values through 2023 |
| Test | Trained to 2017, scored on 2018–2023 |
| Backtest | The same six-year test from 27 start years (1991–2017) |
| Forecast horizon | 2024–2035, refitted through 2023, with 80% and 95% ranges based on past errors |
| Artifact | `data/output/forecasts.csv` |

## Segments Modeled

- Total US college enrollment
- High school graduates (national)
- Enrollment by race/ethnicity: White, Black, Hispanic, Asian, AmIndian, PacIsl, TwoOrMore, Unknown, NonresAlien
- (Age band and census region data acquired but not separately forecasted in final model)

## Metrics (MAPE)

| Model | Enrollment 2018–2023 | Enrollment backtest | Graduates 2018–2023 | Graduates backtest |
|---|---|---|---|---|
| **Damped trend** | **2.2%** | **5.0%** | **0.8%** | **3.6%** |
| Repeat last value | 3.6% | 5.6% | 2.3% | 5.1% |
| SARIMA | 7.5% | 5.9% | 0.9% | 5.0% |
| Prophet | 17.1% | not run | 1.8% | not run |

**Correction:** earlier versions reported 3.9% for SARIMA. That test scored 2021–2023 against NCES projections from 2021, not actual enrollment, which came in about 1.3 million lower on average.

## Key Findings

- Total enrollment stays near 19.1M through 2035, with an 80% range of 14.5M–23.6M
- NCES projects high school graduates to peak at 3.87M in 2025 and fall to 3.58M by 2032

## Known Limitations

- The settings (3 years, 0.8 damping) had the lowest enrollment backtest error of the options tried. The backtest includes 2018–2023, so no fully untouched test period remains
- Based on enrollment history only: the drop in high school graduates is not built in, so the central forecast may be too high
- NCES counted graduates in 2012–13, 2018–19 and 2022–23 and estimated the years between
- Race/ethnicity lines extend five years of data (2018–2022). The White change to 2035 ranges from −34% to −47% depending on the years used
- National level only
