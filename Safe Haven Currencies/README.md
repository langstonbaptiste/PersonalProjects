# Safe Haven Currencies

**Question:** The yen and the Swiss franc are called safe havens. Do they actually rise when US stocks crash, did that change after 2022, and is holding them worth what it costs?

Every asset here is measured the way a US investor would hold it: long the foreign currency against the dollar. They are compared against the S&P 500 total return, daily, from Jan 1999 to Dec 11, 2026 (6,992 days).

| Group | Assets |
|---|---|
| Havens | Japanese yen, Swiss franc |
| Euro | EUR |
| Risk currencies | Australian dollar, Canadian dollar, Norwegian krone, Mexican peso, Korean won |
| Oil | Brent crude |

## Method

1. **Stress days:** the S&P 500's worst 5% of days (350 days, each down 1.87% or more) and worst 1% (70 days, each down 3.33% or more)
2. **Correlation in normal and stress days.** I applied the Forbes-Rigobon correction, because measured correlation rises in volatile periods even when the underlying link doesn't change.
3. **The pre-2022 and post-2022 periods**, compared separately
4. **A hedge test:** the S&P 500 alone, against the S&P 500 plus a 30% long position in each haven

## Results

| Asset | Avg on stress days | Up on stress days | Avg on crash days | Corr, normal | Corr, stress (adjusted) |
|---|---|---|---|---|---|
| JPY | **+0.29%** | 63% | **+0.65%** | -0.12 | -0.18 |
| CHF | +0.09% | 53% | +0.08% | -0.03 | 0.01 |
| EUR | -0.09% | 47% | -0.30% | 0.06 | 0.10 |
| KRW | -0.29% | 36% | -0.68% | 0.10 | 0.16 |
| CAD | -0.35% | 32% | -0.72% | 0.17 | 0.22 |
| NOK | -0.42% | 35% | -1.10% | 0.14 | 0.27 |
| MXN | -0.57% | 29% | -0.96% | 0.24 | 0.23 |
| AUD | -0.58% | 31% | -1.17% | 0.19 | 0.20 |
| Brent | -1.23% | 31% | -3.13% | 0.07 | 0.28 |

![stress days](output/stress_day_returns.png)

### Before and after 2022

| Period | JPY on stress days | JPY corr | CHF on stress days | CHF corr |
|---|---|---|---|---|
| 1999-2021 | +0.31% | -0.20 | +0.09% | -0.06 |
| 2022-2026 | +0.12% | 0.01 | +0.14% | 0.08 |

### Hedge test

| Portfolio | Return | Vol | Max drawdown | 99% ES (1 day) | Worst day |
|---|---|---|---|---|---|
| S&P 500 alone | 8.39% | 19.24% | -55.2% | -4.83% | -10.94% |
| Plus 30% JPY | 8.23% | 18.98% | -52.3% | -4.67% | -10.51% |
| Plus 30% CHF | 9.11% | 19.36% | -54.7% | -4.82% | -10.71% |

## What I found

1. **The yen is the only real haven, and the bigger the selloff, the better it works.** JPY rose on 63% of the S&P 500's worst 5% of days and averaged +0.65% on the worst 1%. Japanese investors bring money home in a panic, and yen-funded trades get unwound. The franc barely moved on average.
2. **Every risk currency and oil fell with stocks.** Brent dropped 3.1% on an average crash day, and the AUD and NOK more than 1%. A portfolio that holds commodity or emerging-market currencies for diversification gets the opposite in a selloff.
3. **The yen hedged less after 2022.** Before 2022 its correlation with stocks was -0.20. Since 2022 it has been about zero, and positive on 46% of days, against 15% before. When the Fed raised rates and Japan didn't, the yen fell on rate differentials whatever stocks were doing.
4. **A 30% yen overlay helped a little and cost almost nothing.** It cut the max drawdown from -55.2% to -52.3% and gave up 0.16% a year of return. That is a cheap hedge, but a weak one. On the worst day it saved about 0.4 points of a 10.9% loss. The franc overlay added return over 27 years (the franc gained against the dollar) but did almost nothing for the tail.

![rolling](output/rolling_correlation.png)

## Limits

- The Fed's exchange rates are recorded at noon in New York, while the S&P 500 closes at 4 pm. Some of each day's currency move falls on the next day's stock move, which weakens the measured daily correlation.
- The hedge test ignores the interest rate differential. Holding yen meant giving up dollar interest for most of this period, which would lower the JPY overlay's return.

## Run it

```
pip install -r requirements.txt
python main.py
```

**Data:** Federal Reserve H.10 exchange rates and EIA Brent prices (via the datasets project on GitHub), and an S&P 500 total return series built from the us-market-data project and SPY adjusted closes.
