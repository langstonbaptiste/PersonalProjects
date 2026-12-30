# NBA Career Money Risk

**Question:** An NBA career pays a lot for a few years and then stops around age 30. How much can a player spend a year for the next 50 years, and how much does the order of market returns decide whether it lasts?

This is a wealth management problem with an extreme client. A normal retiree plans for 30 years. A player who leaves the league at 30 has to plan for 50.

## Data and setup

- **Careers:** every NBA salary from 1990-91 to 2022-23 (HoopsHype, collected by the `Sports-Analytics-Group-Project` repo on GitHub), in 2026 dollars. I kept 1,732 players who started in 1991-92 or later and were gone by 2020-21.
- **Markets:** Robert Shiller's monthly US data. I use the full history from 1872 to 2025 because a 50-year plan needs many 50-year stretches to test against.
- **Client:** leaves the league with $10M saved, 60% stocks and 40% 10-year Treasuries, 0.75% a year in fees, $400K first-year spending
- **Assumptions:** a player keeps half his salary after taxes, escrow and agent fees, and saves half of what he keeps

| Spending rule | How it works |
|---|---|
| Fixed real 4% | Same spending every year, adjusted for inflation |
| Guardrails | Cut spending 10% if it climbs above 5% of the balance, raise it 10% if it falls below 3% |
| 4% of balance | 4% of whatever is left each year |

## Results

### What a career pays

The median career lasted **3 seasons and paid $4.1M** in 2026 dollars, before tax. 53% of players lasted three seasons or fewer. The top 10% earned 60% of all the money.

![careers](output/career_earnings.png)

### Does $10M last 50 years?

| Rule | Lasted, 105 historical windows | Lasted, 10,000 simulations | Avg real spending (historical) | Worst-year spending (5th pct) |
|---|---|---|---|---|
| Fixed real 4% | **63.8%** | 73.5% | $358,709 | $0 |
| Guardrails 3-5% | 100% | 100% | $425,129 | $172,187 |
| 4% of balance | 100% | 100% | $436,394 | $154,595 |

### What each career can spend for 50 years

This uses 3.2%, the highest fixed rate that lasted in 95% of windows.

| Career rank | Seasons | Career salary | Saved at exit | Safe yearly spending |
|---|---|---|---|---|
| 25th percentile | 1.3 | $0.7M | $0.2M | $5,778 |
| Median | 3.3 | $4.1M | $1.0M | **$32,806** |
| 75th percentile | 8.8 | $28.6M | $7.2M | $229,000 |
| 90th percentile | 11.9 | $90.9M | $22.7M | $727,101 |
| 99th percentile | 16.6 | $282.4M | $70.6M | $2,259,439 |

## What I found

1. **The median NBA career doesn't fund a retirement.** Saving half of take-home pay leaves about $1.0M, which supports $33K a year. Spending $100K a year for 50 years takes $12.5M in career salary, and 34% of players got there.
2. **The 4% rule fails a 30-year-old.** It was built for 30-year retirements. Over 50 years it ran out in 36% of historical windows. The rate that lasted 95% of the time is 3.8% for 30 years and 3.2% for 50.
3. **The order of returns beats the average.** A player who left in 1972 earned an average of 10.4% a year, better than the median window (8.7%), and still ran out. The same 50 returns in reverse order end with $40M in real terms.
4. **The first decade decides most of it.** Ending wealth has a correlation of 0.82 with the first ten years' real return and 0.07 with the 50-year average.
5. **Fees cost more over 50 years.** With no fees the fixed 4% rule lasted in 83.8% of windows. At 0.75% it was 63.8%, and at 1.25% it was 47.6%.
6. **Flexible spending never ran out.** Both flexible rules lasted in every window and averaged more spending than the fixed one. The price is the bad years, when spending fell to about $155K to $172K from $400K.

![windows](output/historical_windows.png)

![sequence](output/sequence_effect.png)

## What I'd tell the client

Treat the salary as the whole career's income, not this year's. Start near 3%, agree in advance to cut spending after a bad market, and keep fees low. Any second career helps most in the first ten years, because that is when withdrawals do the most damage.

## Limits

- Salary only. Endorsements, overseas pay, the NBA pension and jobs after basketball are left out, and they matter most for short careers.
- Saving half of take-home pay is generous for most people. Lower saving makes every number here worse.
- US markets only, one of the best long-run records of any country.
- The windows overlap heavily, so 105 start years are far fewer than 105 independent tests.

## Run it

```
pip install -r requirements.txt
python main.py
```
