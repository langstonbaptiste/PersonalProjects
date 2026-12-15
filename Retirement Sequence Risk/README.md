# Retirement Sequence Risk

**Question:** A wealth management client retires with $3M in a 60/40 portfolio and wants to spend 4% a year, adjusted for inflation, for 30 years. How likely is the money to last, and how much does the order of returns matter compared with the average?

This is a risk problem from the client side of asset and wealth management. A retiree's biggest risk isn't a low average return. It is a bad stretch early on, while they are already withdrawing money.

## Data and setup

- **Data:** Robert Shiller's monthly US data, 1871 to 2026: S&P composite price and dividends, 10-year Treasury yield and CPI. Bond returns come from yield changes on a 10-year par bond. I used full calendar years from 1872 to 2025.
- **Client:** $3M, 60% stocks and 40% 10-year Treasuries, rebalanced yearly, 0.75% a year in fees, $120K first-year spending
- **Tests:**
  1. Every 30-year retirement starting from 1872 to 1996 (125 start years)
  2. The worst start year's returns run in reverse order
  3. A block bootstrap (5-year blocks) of 10,000 simulated retirements
- **Spending rules:**
  - Fixed real 4%: the classic rule
  - Guardrails: cut spending 10% if it climbs above 5% of the balance, raise it 10% if it falls below 3%
  - 4% of the current balance each year

## Results

### Historical 30-year windows

| Rule | Money lasted | Median real wealth at 30 years | 10th pct real wealth | Avg real spending | Worst-year spending (5th pct) |
|---|---|---|---|---|---|
| Fixed real 4% | 92.8% | $2.89M | $0.39M | $118,879 | $8,783 |
| Guardrails 3-5% | 100% | $3.48M | $1.97M | $131,475 | $51,656 |
| 4% of balance | 100% | $3.26M | $2.03M | $137,556 | $47,330 |

### Bootstrap, 10,000 retirements

| Rule | Money lasted | Median real wealth | 10th pct real wealth | Avg real spending |
|---|---|---|---|---|
| Fixed real 4% | 90.5% | $4.02M | $0.06M | $117,909 |
| Guardrails 3-5% | 100% | $3.87M | $1.49M | $137,534 |
| 4% of balance | 100% | $3.62M | $1.63M | $145,175 |

![windows](output/historical_windows.png)

## What I found

1. **The order of returns matters more than the average.** The 1969 retiree ran out of money in year 23, even though that window's average return (11.9% a year) was well above the median window (8.7%). The 1970s brought inflation and weak markets at the start, and the 1980s and 1990s boom came after the money was mostly gone. Running the same 30 returns in reverse order ends with $7.6M in real terms.
2. **The first decade decides most of the outcome.** Across all 125 windows, ending wealth has a correlation of 0.78 with the first ten years' real return, and only 0.14 with the 30-year average return.
3. **The 4% rule worked 93% of the time, and every failure came from the 1960s and 1970s or 1906.** The failures were retirements starting in 1906, 1962, 1964-1969 and 1973, all of which ran into high inflation early.
4. **Fees decide which side of the line a retiree ends up on.** With no fees, the fixed 4% rule lasted in 96.8% of windows. At 0.75% it was 92.8%, and at 1.25% it was 88.0%. Fees are a fixed drag every year, including the bad early years.
5. **Flexible spending removes the risk of running out, but the client pays for it in bad years.** Guardrails never ran out and averaged more real spending than the fixed rule ($131K vs $119K). In the worst 5% of years, though, spending fell to about $52K. That is a conversation an advisor needs to have before retirement, not during a crash.

![sequence](output/sequence_effect.png)

## What I'd tell the client

Plan around the first ten years. Hold enough in safer assets to cover several years of spending, so you aren't forced to sell stocks after a crash. Agree on a spending guardrail in advance, and keep fees low, since they compound against you in exactly the years that matter most.

## Limits

- US data only. US stocks had one of the best long-run records of any country, which flatters every rule here.
- Taxes, Social Security and annuities are left out.
- Shiller's pre-1953 yields are interpolated from annual data, so early bond returns are smoother than reality.

## Run it

```
pip install -r requirements.txt
python main.py
```

Takes about 5 seconds.
