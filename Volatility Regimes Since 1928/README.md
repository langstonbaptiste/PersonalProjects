# Volatility Regimes Since 1928

**Question:** Across almost a century of the S&P 500, does cutting exposure when volatility is high reduce the damage of crashes, or does it just miss the rebounds?

Most volatility-timing backtests start in the 1990s, which leaves out the Depression, the 1970s and 1987. This one runs on daily S&P 500 total returns from 1928 to December 2026.

## Rules

Each decision is made at the close and applied to the next day. Cash earns the T-bill rate, and every change in exposure costs 5 basis points.

| Rule | Logic |
|---|---|
| buyHold | Always 100% stocks |
| volTarget | Exposure = 15% ÷ EWMA volatility forecast, capped at 100% |
| highVolCash | Cash when 21-day volatility is above the 80th percentile of all volatility seen up to that day |
| trend | Cash when the index is below its 200-day average |
| volTrend | volTarget sizing, but cash when the index is below its 200-day average |

The signals need about two years of history, so trading starts in January 1930. I picked the rule on 1930 to 1975 using the Sharpe ratio, then ran 1976 to 2026 once.

## Training, 1930 to 1975

| Rule | CAGR | Vol | Sharpe | Max drawdown | Avg exposure |
|---|---|---|---|---|---|
| buyHold | 8.1% | 19.3% | 0.39 | -80.4% | 100% |
| volTarget | 7.8% | 12.4% | 0.50 | -54.3% | 88% |
| highVolCash | 7.8% | 15.4% | 0.43 | -60.4% | 92% |
| trend | 10.2% | 12.7% | 0.66 | -50.0% | 67% |
| **volTrend** | 9.6% | 9.1% | **0.82** | -32.5% | 62% |

## Test, 1976 to 2026 (run once)

| Rule | CAGR | Vol | Sharpe | Max drawdown | Worst day |
|---|---|---|---|---|---|
| buyHold | **11.8%** | 17.5% | 0.48 | -55.2% | -20.4% |
| volTarget | 10.7% | 13.1% | 0.52 | -42.1% | -10.2% |
| highVolCash | 9.2% | 11.9% | 0.44 | -48.1% | -7.2% |
| trend | 10.4% | 11.9% | 0.53 | -24.1% | -7.2% |
| **volTrend** | 9.9% | 10.8% | **0.53** | **-19.1%** | **-6.1%** |

![test](output/test_years.png)

## What I found

1. **The rule held up out of sample on risk.** volTrend cut the worst drawdown from -55% to -19% and the worst day from -20.4% to -6.1%. On October 19, 1987, the trend signal had already moved it to cash.
2. **It held up much less on return.** Its Sharpe edge over buy and hold shrank from 0.43 in training to 0.05 in the test. It earned 1.9 points less a year, and over 51 years that compounds into a large gap: $1 grew to about $122 instead of about $291. The training period held the Depression, which flattered every rule that steps aside.
3. **These rules protect you in the crash and cost you in the recovery.** In every one of the eight crashes, volTrend lost far less than buy and hold. But in the year after each bottom, it trailed badly: after 1932, the market gained 132% while volTrend was still in cash. After 2009, the market made 70% and volTrend made 18%.
4. **Selling just because volatility is high didn't work.** highVolCash had the worst Sharpe of any timing rule in the test. Volatility is often highest right at the bottom, so the rule sells late and buys back late.
5. **Volatility targeting is the middle ground.** It stays 90% invested on average, so it kept most of the return (10.7% vs 11.8%) and still took 13 points off the worst drawdown.

![crashes](output/crashes.png)

## Takeaway

None of these rules beat buy and hold on return. What they offer is a smaller worst case. That trade is worth it for an investor who would otherwise sell in a crash, or who has to report losses against a limit. It isn't worth it for one who can sit through a 55% drawdown.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `RUN_TEST_SET = False` to look at the training years only.
