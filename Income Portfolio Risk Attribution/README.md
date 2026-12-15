# Income Portfolio Risk Attribution

**Question:** A 30/70 income portfolio is what an advisor gives a retiree who wants to play it safe. Where does its risk actually come from, and why did it still lose 17% in 2022?

A client sees the weights. A risk team looks at where the volatility comes from. This project splits the risk of a $1M conservative income portfolio by holding, by asset group and by factor, then replays 2022 on today's weights.

## Portfolio

| Stocks (30%) | Treasuries (35%) | Corporate credit (30%) | Gold (5%) |
|---|---|---|---|
| SPY 15, EFA 5, VNQ 5, XLF 5 | IEF 25, TLT 10 | LQD 20, HYG 10 | GLD 5 |

## Method

- **Covariance:** weekly returns from Dec 2023 to Dec 2026 (156 weeks), EWMA-weighted (lambda 0.97) so recent weeks count more
- **Euler split:** each holding's contribution = weight × (covariance × weights) ÷ portfolio vol. The contributions add up exactly to total risk.
- **Marginal VaR:** how much one-week 99% VaR changes when 1% of the portfolio moves from a holding into cash
- **Factor view:** each ETF regressed on four factors (stocks, rates, credit spread, gold)
- **History:** today's weights replayed over every week since 2015

## Results

Portfolio vol is 6.4% a year. One-week 99% VaR on $1M is **$20,615**.

| Group | Share of capital | Share of risk |
|---|---|---|
| Stocks | 30% | **56.0%** |
| Treasuries | 35% | 15.7% |
| Corporate credit | 30% | 15.8% |
| Gold | 5% | 12.5% |

![groups](output/group_split.png)

| Holding | Weight | Share of risk | Risk ÷ capital | VaR change per 1% sold |
|---|---|---|---|---|
| SPY | 15% | 28.8% | 1.92 | -$395 |
| EFA | 5% | 10.3% | 2.06 | -$425 |
| VNQ | 5% | 7.9% | 1.58 | -$325 |
| XLF | 5% | 9.0% | 1.80 | -$372 |
| IEF | 25% | 9.0% | 0.36 | -$75 |
| TLT | 10% | 6.7% | 0.67 | -$138 |
| LQD | 20% | 10.9% | 0.55 | -$113 |
| HYG | 10% | 4.9% | 0.49 | -$101 |
| GLD | 5% | 12.5% | **2.49** | **-$514** |

| Factor | Exposure | Share of risk |
|---|---|---|
| Stocks | 0.23 | 43.6% |
| Rates | 0.79 | **29.7%** |
| Credit | 0.36 | 10.8% |
| Gold | 0.05 | 13.2% |
| Specific | | 2.7% |

## What I found

1. **30% of the money carries 56% of the risk.** Each stock holding carries 1.6 to 2.1 times its capital share in risk. The client thinks of this as a bond portfolio. Most of its swings come from the stock sleeve.
2. **By factor, interest rates are the second-biggest risk.** The portfolio's rate exposure is 0.79 (it moves about 0.8% for every 1% move in IEF), and rates explain 30% of its risk, because the 30% in corporate bonds carries interest rate risk too. That is why 2022 hurt.
3. **In 2022 the "safe" part lost the most.** Replayed on today's weights, 2022 loses 17.2%, with a worst point of -21.8%. Treasuries lost 6.9 points, stocks 5.3 and credit 4.7. The SPY-IEF weekly correlation was 0.24 that year, against -0.26 from 2015 to 2021. When bonds and stocks fall together, a 30/70 portfolio has nothing left to cushion it.
4. **Gold is the cheapest risk to cut.** At 5% of the money it carries 12.5% of the risk. Gold's volatility over the last three years (25.5%) is higher than any stock ETF here. Moving 1% from GLD to cash cuts VaR by $514, more than any other holding.
5. **A VaR estimated from calm years understates crisis weeks.** Today's weights would have lost more than today's VaR in 16 of 623 weeks since 2015, against about 6 expected. The worst, in March 2020, lost $89,730, more than four times the VaR, because corporate bonds fell with stocks that week. A three-year window doesn't contain a credit crisis, so a stress test has to sit next to the VaR.

![holdings](output/weight_vs_risk.png)

## What I'd tell the client

This portfolio is safer than a 60/40, but it isn't safe from rate risk. To lower its risk further, shorten its duration (more IEF, less TLT and LQD) and trim gold. Cutting stocks again would mostly lower its return.

## Run it

```
pip install -r requirements.txt
python main.py
```

Edit `PORTFOLIO` at the top of `main.py` to break down any mix of the 13 ETFs in `data/weeklyReturns.csv` (weekly log returns from Yahoo Finance adjusted closes, 2015 to 2026).
