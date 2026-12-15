# Oil Volatility Forecasting

**Question:** What forecasts the next month of Brent crude volatility best? And does oil get more volatile after it falls, the way stocks do?

Oil is one of the most volatile major assets. From 1987 to 2026, Brent's annualized volatility was 43%, about three times that of the S&P 500. In April 2020, dated Brent fell 47.5% one day and rose 51% the next. Any desk with energy exposure, from a commodity trader to a bank lending to producers, needs a volatility forecast it can trust.

## Data

Brent spot price, daily, May 1987 to Dec 8, 2026 (9,146 days), from the US Energy Information Administration via the `datasets/oil-prices` project on GitHub.

## Forecasts

Each forecast is made at the close and predicts annualized volatility over the next 21 trading days.

| Forecast | How it works |
|---|---|
| Trailing | Realized vol over the last 21 days |
| EWMA | RiskMetrics, lambda 0.94 |
| GARCH(1,1) | Fit by maximum likelihood, refit every January on all prior data |
| GJR-GARCH(1,1) | GARCH plus a term that lets a down day raise volatility more than an up day of the same size |

I wrote both likelihoods from scratch. The variance recursion runs as a linear filter (`scipy.signal.lfilter`), so all 54 yearly fits take a few seconds. Scores cover Jan 2011 to Nov 2026 (4,012 days), all out of sample.

## Scores

| Forecast | Avg forecast | Avg realized | RMSE | QLIKE | R² | Days forecast too low |
|---|---|---|---|---|---|---|
| Trailing | 34.8% | 35.1% | 24.9 | 0.362 | 0.371 | 49% |
| EWMA | 35.7% | 35.1% | 25.0 | 0.334 | 0.349 | 46% |
| GARCH | 38.6% | 35.1% | 24.4 | 0.301 | 0.365 | 31% |
| GJR-GARCH | 38.9% | 35.1% | 24.5 | **0.298** | **0.373** | **30%** |

QLIKE is the standard loss for volatility forecasts. It punishes forecasting too low more than forecasting too high.

![2022](output/forecasts_2022.png)

## What I found

1. **The GARCH models win on the measure a risk desk should care about.** GJR-GARCH has the lowest QLIKE and forecasts too low on only 30% of days, against 46 to 49% for EWMA and trailing vol. RMSE barely separates the four, because April 2020 dominates every squared error.
2. **Oil has a leverage effect, but a small one.** In the 2026 fit, a down day adds 1.6 times the variance of an up day of the same size. In the raw data, the average volatility over the month after Brent's worst 5% of days was 56.7%, against 54.3% after its best 5%. Equity indexes show a much stronger version of this, which Fischer Black first described in 1976. Oil can spike on supply shocks as easily as it crashes on demand shocks.
3. **Oil volatility shocks last for months.** Persistence is 0.995, so half of a shock is still there after about 135 trading days. The long-run level the model reverts to (55%) is pulled up by 2020. That is a real limitation: one extreme year is still shaping forecasts six years later.
4. **Every model was late to 2022.** Volatility jumped to about 90% in late February 2022, when Russia invaded Ukraine, and every forecast caught up only after the move had happened (chart above). Volatility models can't see a war coming. That is the job of stress testing, not forecasting.

![news impact](output/news_impact.png)

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` to download the latest Brent prices.
