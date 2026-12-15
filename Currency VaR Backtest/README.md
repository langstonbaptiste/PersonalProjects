# Currency VaR Backtest

A US investor holds $1M of foreign currency, split evenly across eight currencies: EUR, JPY, GBP, CHF, CAD, AUD, MXN and BRL. An international fund that doesn't hedge carries exactly this kind of exposure.

**Question:** Which one-day 99% VaR model would have held up on this basket from 2000 to 2026, and which currencies cause the breaches?

## Data

Federal Reserve H.10 daily exchange rates, Jan 1999 to Dec 11, 2026 (7,007 days), via the `datasets/exchange-rates` project on GitHub. The basket's volatility is 7.0% a year, lower than any single currency in it (8.3% for CAD up to 16.6% for BRL). The returns have fat tails, with excess kurtosis of 4.8.

## Models and tests

| Model | How it works |
|---|---|
| Historical | 1st percentile of the last 250 days |
| Normal | 250-day standard deviation times the normal 1% quantile |
| EWMA | RiskMetrics volatility, lambda 0.94 |
| Filtered historical | Past returns rescaled to today's EWMA volatility |

I graded each model with the Kupiec test (is the breach rate 1%?), the Christoffersen test (do breaches cluster?), the Basel traffic light (red zone at 10 or more breaches in 250 days), and the ES ratio at 97.5% (actual tail loss divided by forecast tail loss).

## Results (6,757 forecast days)

| Model | Breaches (68 expected) | Rate | Kupiec p | Christoffersen p | Breach after breach | Days in red zone | ES ratio |
|---|---|---|---|---|---|---|---|
| Historical | 107 | 1.58% | 0.000 | 0.000 | 11.2% | 4.4% | 1.06 |
| Normal | 127 | 1.88% | 0.000 | 0.000 | 11.0% | 8.6% | 1.19 |
| EWMA | 124 | 1.84% | 0.000 | 0.111 | 4.0% | 2.8% | 1.12 |
| Filtered historical | 86 | 1.27% | 0.031 | 0.127 | 3.5% | **0.0%** | **1.03** |

![traffic light](output/traffic_light.png)

### Which currencies caused the normal model's breaches

| Currency | Share of losses on breach days | Days it was the worst currency |
|---|---|---|
| BRL | 19.5% | 48 |
| AUD | 17.5% | 30 |
| MXN | 13.9% | 18 |
| GBP | 11.4% | 4 |
| EUR | 10.8% | 8 |
| CAD | 10.0% | 1 |
| CHF | 9.8% | 8 |
| JPY | 7.2% | 10 |

## What I found

1. **Three currencies are a quarter of the weight and half the trouble.** BRL, AUD and MXN make up 37.5% of the basket but caused 51% of the losses on breach days, and were the worst currency on 96 of 127 breach days. Commodity and emerging-market currencies fall together when investors pull back from risk.
2. **The yen and franc cushioned the bad days.** JPY and CHF caused the smallest share of breach losses. Investors buy them in a panic, so they partly offset the others.
3. **Breaches cluster under any model that adjusts slowly.** The normal and historical models fail the Christoffersen test. After a breach, the chance of another the next day is 11%, not 1%. EWMA and filtered historical simulation react within days and pass.
4. **Filtered historical simulation is the only model I'd use.** It never entered the red zone, it passes the clustering test, and its ES ratio of 1.03 means its tail forecasts were close to the actual losses.
5. **The worst misses all came from the same kind of day.** On March 12, 2020, the normal model forecast a worst case of $5,800 and the basket lost $24,900, led by MXN at -5.0%. The other big misses were October 2008, the June 2013 taper tantrum and September 2011, all days when investors pulled out of risky currencies together.

![breaches](output/breaches_normal.png)

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest exchange rates first.
