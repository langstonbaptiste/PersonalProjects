# NBA Contract Insurance Capital

**Question:** An insurer covers the 150 biggest NBA contracts of 2026-27 against long injuries. How much capital does it need, and how much does the standard credit formula miss?

An injured player on a guaranteed contract works like a defaulted loan. The salary is the exposure, the chance he misses half the season is the default probability, and the payout is the loss. So I used the model behind Basel's bank capital rules.

## Model

**One-factor Gaussian copula (Vasicek).** Each player's health depends on one shared season factor plus his own luck. If the shared factor is strong, bad injury seasons cluster and the insurer needs more capital.

| Input | Value | Source |
|---|---|---|
| Book | 150 contracts, $4.43B, from $62.6M to $12.4M | 2026-27 salaries, Basketball-Reference. Rookies left out |
| Chance of missing half the season | 8.6% to 27.1% by rating | 4,074 player-seasons, 2003-04 to 2025-26, ESPN box scores |
| Rating | Share of games played the season before | Same |
| Payout | 80% of salary for every game missed past the 41st | Shape of the league-wide program, see sources |
| Correlation | 0.3% | Measured from how much bad seasons cluster |

I simulated 200,000 seasons. Capital = 99.9% loss minus expected loss, the Basel definition.

## Results

The expected payout is **$137M, or 3.1% of salary**. The formula asks for $34.2M of capital on top.

| Case | Expected payout | 99.9% season | Expected shortfall | Capital needed | vs formula |
|---|---|---|---|---|---|
| Equal salaries within each rating | $137.0M | $251.7M | $264.2M | $114.7M | 3.35x |
| **Real salaries (base)** | $137.0M | $265.5M | $280.2M | **$128.5M** | **3.75x** |
| No correlation at all | $137.0M | $260.3M | $273.6M | $123.3M | 3.60x |
| Correlation of 3% | $136.9M | $320.3M | $341.3M | $183.4M | 5.36x |
| Injury rate × 1.36 (worst season) | $185.8M | $330.1M | $345.4M | $144.3M | 4.21x |

![losses](output/loss_distribution.png)

### By rating

| Rating (games played last season) | Chance of a long absence | Contracts | Share of salary | Share of expected payout | Break-even premium |
|---|---|---|---|---|---|
| A: 85% or more | 8.6% | 44 | 29.9% | 15.5% | 1.6% |
| B: 70 to 85% | 13.4% | 44 | 25.8% | 20.9% | 2.5% |
| C: 50 to 70% | 19.1% | 31 | 19.1% | 22.1% | 3.6% |
| D: under 50% | **27.1%** | 31 | 25.3% | **41.5%** | **5.1%** |

## What I found

1. **Injuries barely cluster.** The league-wide rate moves 2.6 points from season to season, and pure luck would give 2.4. That implies a correlation of 0.3%, against 12 to 24% in Basel's corporate formula. Loans fail together in a recession. Knees don't.
2. **With no clustering, the formula nearly breaks.** It assumes infinitely many small contracts, so individual luck averages out to nothing. With 150 contracts it doesn't, and the real need is 3.75 times the formula. Setting correlation to zero only cuts capital by 4%.
3. **The number of contracts matters more than their size.** Equal salaries would lower capital by 11%. The top 10 contracts hold only 13% of the book, because the league caps what a star can earn.
4. **Last season's games are a real credit rating.** A player who missed more than half of last season is three times as likely to do it again as one who played 85% or more. Those 31 contracts are a quarter of the salary and 42% of the expected payout.
5. **The trend is the bigger danger.** Long absences rose from 10.7% of players through 2012-13 to 12.7% since, and 14.3% over the last five seasons. 2025-26 was the worst season in the data at 1.36 times its expected rate. A premium set on the full history is already too low.

![seasons](output/long_absences.png)

For scale, PolicyAdvisor reports that these policies have cost 4 to 7% of salary. My break-even is 3.1% before capital, expenses and profit.

## Limits

- Box scores don't say why a player was out. Rest, suspensions and benchings count as injuries here, which overstates the payout.
- The real program needs 41 games in a row. I count total games missed, which also overstates it. Insurers can exclude existing injuries too, and I don't.
- Players who left the league for good are dropped, which understates it.
- Ratings use games only. Age and injury type would sharpen them.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` to rebuild the games file.

## Sources

- Salaries: Basketball-Reference, via the `bhill2207/nba-underpaid` project on GitHub
- Box scores: ESPN, via the `sportsdataverse-data` project on GitHub
- Shunins, "Does NBA teams carry insurance that pays for players injury," on the 41-game wait and 80% payout
- PolicyAdvisor, "The cost to insure an NBA star," on the top-five rule and premiums
- Basel Committee on Banking Supervision, IRB risk-weight functions for corporate exposures
- Vasicek (2002), "The Distribution of Loan Portfolio Value," Risk
