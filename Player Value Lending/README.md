# Player Value Lending

**Question:** Private banks lend against art collections. If a soccer club borrowed against its players the same way, what loan-to-value would keep the lender's expected loss near zero?

A top club's biggest asset is its squad. This is a thought experiment that treats 10 players' transfer values as collateral for a two-year loan. It then checks the model against what real players' values did.

## The collateral

Transfermarkt values for every player who has been worth €10M or more, 2004 to Sep 2025, via the `salimt/football-datasets` project on GitHub. That gives 10,575 player-years from 2,638 players.

| Age | Median change in a year | Average change | Lost half or more |
|---|---|---|---|
| Under 23 | +10% | +26% | 3.4% |
| 23 to 26 | 0% | +6% | 5.4% |
| 27 to 29 | -17% | -13% | 12.1% |
| 30 and over | **-33%** | -33% | **28.5%** |

A player's own volatility is 42% a year. The shared market factor is 9%, so most of the risk belongs to the player and not to the transfer market.

![age](output/value_by_age.png)

## The loan

Two years, stepped monthly, 100,000 simulated loans on a €300M squad.

| Input | Value | Source |
|---|---|---|
| Drift and volatility | Table above | Measured |
| Stress | -18.3% at the start | Drop in total value across 1,067 players in April 2020 |
| Sale wait | 6 months | Time to the next transfer window, at most |
| Loan rate, margin call, cure failure | 8%, 70% LTV, 30% | Assumptions |
| Unrelated default | 2% a year | Assumption |
| Forced-sale discount, sale costs | 20%, 10% | Assumptions |

I also replayed the same loan on **39,951 squads of real players**. Each one picks a start month and 10 real players, then follows what their values did.

## Results

| LTV | Model: expected loss | Real players: expected loss | Real players: 99th pct loss | Stress: expected loss |
|---|---|---|---|---|
| 20% | 0.00% | 0.00% | 0.0% | 0.00% |
| 30% | 0.01% | 0.03% | 0.0% | 0.10% |
| **40%** | 0.22% | **0.34%** | 16.3% | 0.85% |
| 50% | 0.95% | 1.17% | 23.5% | 2.06% |
| 60% | 2.43% | 2.71% | 26.3% | 4.73% |

![ltv](output/loss_by_ltv.png)

### Real players at 40% LTV, by who is in the squad

| Squad | Median value after 2 years | Margin call chance | Expected loss | 99th pct loss |
|---|---|---|---|---|
| 10 players, any age | 0.95x | 7.1% | 0.34% | 16.3% |
| One star instead of 10 | 0.85x | 39.4% | 4.31% | 66.2% |
| 10 players under 23 | **1.36x** | 0.1% | **0.00%** | 0.0% |
| 10 players aged 23 to 26 | 1.06x | 2.0% | 0.09% | 0.0% |
| 10 players aged 27 to 29 | 0.73x | 35.4% | 2.58% | 35.8% |
| 10 players 30 and over | 0.40x | 96.0% | **10.28%** | 49.1% |

## What I found

1. **35% is the limit.** It is the highest LTV that keeps expected loss under 0.25% on real players. Players deserve a lower number than the 50% banks use for art, because player values fall with age, and art doesn't have an age when it stops playing.
2. **Age matters more than LTV.** At the same 40% LTV, expected loss runs from zero on players under 23 to 10% on players 30 and over. One LTV rule for a whole squad would be wrong at both ends.
3. **One star is bad collateral.** Expected loss is about 13 times higher than on 10 players of the same total value. One serious injury can't be diversified away.
4. **The simple model came close, and missed in the tail.** Model and replay agree on the median squad (0.96x and 0.95x). But at 40% LTV the replay's 1-in-100 loss is 16.3%, and the model says 9.5%. Real values drop in jumps, with excess kurtosis of 6.6, and the model draws from a normal curve.
5. **April 2020 is the reason to stress it.** One repricing took 18% off player values in a month. That alone multiplies the expected loss at 40% LTV by about four.

## Limits

- Transfermarkt values are crowd and editor estimates, not prices. They update a few times a year, which hides real volatility.
- The data doesn't record which league a player was in at each date. Most players worth €10M or more play in the top five leagues, but not all.
- A player can't be seized like a painting. He has to agree to a move, and his contract runs down. Both make real collateral weaker than this model says.

## Run it

```
pip install -r requirements.txt
python main.py
```
