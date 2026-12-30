# Soccer Injury Insurance

**Question:** An insurer covers the 150 highest-valued soccer players against long injuries. How much capital does it need, how much does the standard credit formula miss, and did the model get 2025-26 right?

An injured player works like a defaulted loan. What he costs his club is the exposure, the chance of a long injury is the default probability, and the payout is the loss. So I used the model behind Basel's bank capital rules, then tested it on a season it had never seen.

## Model

**One-factor Gaussian copula (Vasicek).** Each player's health depends on one shared season factor plus his own luck.

| Input | Value | Source |
|---|---|---|
| Book | 150 highest-valued players, July 2025, €10.2B in value | Transfermarkt |
| Yearly cost of a player | 20% of his value | Assumption |
| Chance of an injury over 28 days | 28.5% to 50.1% by rating | 5,617 player-seasons, 2014-15 to 2024-25 |
| Rating | Days missed the season before | Same |
| Payout | Daily cost from day 29, up to 365 days | Shape of FIFA's Club Protection Programme |
| Correlation | 0.25% | Measured from how much bad seasons cluster |

I simulated 200,000 seasons. Capital = 99.9% loss minus expected loss, the Basel definition. Injury and value data come from the `salimt/football-datasets` project on GitHub.

## Results

| Case | Expected payout | 99.9% season | Capital needed | vs formula |
|---|---|---|---|---|
| Every player costs the same | €122.1M | €208.2M | €86.2M | 4.4x |
| **Real values (base)** | €122.8M | €222.3M | **€99.6M** | **5.1x** |
| FIFA's €20,548 daily cap | €67.4M | €115.0M | €47.6M | 2.5x |
| Correlation of 3% | €122.7M | €247.7M | €125.0M | 6.4x |
| Injury rate × 1.19 (worst season) | €145.5M | €251.6M | €106.0M | 5.5x |

![losses](output/loss_distribution.png)

### By rating

| Days missed last season | Chance of a long injury | 2025-26 result | Break-even premium |
|---|---|---|---|
| None | 28.5% | 26.0% | 4.7% of yearly cost |
| 1 to 30 | 33.6% | 34.4% | 5.5% |
| 31 to 90 | 41.1% | 44.1% | 6.7% |
| Over 90 | **50.1%** | **57.1%** | **8.2%** |

![ratings](output/claims_by_rating.png)

## Did it work?

The model used nothing from 2025-26. For all 805 players worth €15M or more, it said 36.6% would have a long injury, and 37.9% did. For the 150 in the book:

| | Model | Actual |
|---|---|---|
| Players with a long injury | 55 | 65 |
| Payout | €122.8M | €142.4M |

That was a bad season but an ordinary one: 77% of simulated seasons cost less. Rodrygo (277 paid days) and Jamal Musiala (146) were the two biggest claims.

## What I found

1. **More than a third of top players have a long injury every season.** This isn't a rare event the way a loan default is. Hamstrings are the most common cause, and a cruciate ligament tear is the most expensive, at 228 days for the median case.
2. **Last season's injuries work as a credit rating.** Players who missed over 90 days are 1.8 times as likely to have another long injury as players who missed none. The order held in 2025-26 for every group.
3. **Injuries barely cluster.** The rate moves 3.0 points from season to season, and luck alone would give 2.3. That implies a correlation of 0.25%, against 12 to 24% in Basel's corporate formula.
4. **That is why the formula fails.** It assumes thousands of small exposures, so individual luck averages out. With 150 players it doesn't. The formula's 1-in-1,000 season is €142M, and 2025-26 cost exactly that in an ordinary bad year.
5. **Age mattered less than I expected.** The chance runs from 34% to 38% across every age group. Position matters more: 40% for defenders and 23% for goalkeepers.

## Limits

- Wages aren't public, so a player's cost is a flat share of his value. That overstates young stars and understates veterans.
- FIFA's program only covers injuries on national team duty and pays fixed salary. I use its waiting period and cap, not its scope.
- Injury records are collected from news reports. Short injuries and less famous players are missed more often.
- Illness, rest and fitness absences are removed by name, and 201 long injuries have no stated cause.

## Sources

- FIFA Circular no. 1664, Club Protection Programme 2019-2022, and European Football Clubs' summary of the program
- Inside World Football, March 2019, on the €20,548 daily maximum
- Basel Committee on Banking Supervision, IRB risk-weight functions for corporate exposures
- Vasicek (2002), "The Distribution of Loan Portfolio Value," Risk

## Run it

```
pip install -r requirements.txt
python main.py
```
