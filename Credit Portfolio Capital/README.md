# Credit Portfolio Capital

**Question:** How much capital should a bank hold against a corporate loan book, and how much does the Basel formula miss when the book has a few very large borrowers?

Market risk is half of a bank's risk function. The other half is credit risk, the chance that borrowers don't pay back. This project builds the model behind Basel's capital rules from scratch and stress-tests its main assumption.

## Model

**One-factor Gaussian copula (Vasicek).** Each borrower's asset value depends on one shared economy factor plus its own shock. A borrower defaults when its assets fall below the cutoff set by its probability of default (PD). Since all borrowers share the economy factor, defaults cluster in bad years.

| Input | Value | Source |
|---|---|---|
| PD by rating | AA 0.02%, A 0.05%, BBB 0.14%, BB 0.56%, B 2.93%, CCC/C 26.12% | S&P Global, weighted long-term average one-year global corporate default rates, 1981-2024 |
| PD floor | 0.03% | Basel II (Basel III raises it to 0.05% for corporates) |
| Loss given default | 45% | Basel foundation IRB, senior unsecured |
| Asset correlation | 12% to 24%, falling as PD rises | Basel IRB corporate formula |
| Book | $1B, 200 loans: 10 AA, 40 A, 70 BBB, 50 BB, 25 B, 5 CCC | Sizes drawn from a lognormal, so a few borrowers are large. The top 10 hold 33% of exposure |

I simulated 200,000 one-year scenarios. Capital = 99.9% loss minus expected loss, which is the Basel definition.

## Results

The Basel IRB formula (without maturity adjustment) asks for **$45.8M**, or 4.6% of the book.

| Case | Expected loss | 99.9% loss | Expected shortfall | Capital needed | vs Basel formula |
|---|---|---|---|---|---|
| Same ratings, equal-size loans | $8.8M | $61.0M | $71.9M | $52.2M | 1.14x |
| **Concentrated book (base)** | $8.8M | $75.4M | $86.9M | **$66.6M** | **1.45x** |
| Correlation × 1.5 | $8.8M | $94.2M | $112.9M | $85.4M | 1.86x |
| Recession: PDs × 2.5 | $22.1M | $111.5M | $127.7M | $89.4M | 1.95x |
| Recession + correlation × 1.5 | $22.0M | $142.7M | $166.1M | $120.7M | 2.63x |

![losses](output/loss_distribution.png)

### Where the risk sits, by rating

| Rating | Share of exposure | Share of expected loss | Share of 99.9% tail loss |
|---|---|---|---|
| AA | 4.9% | 0.1% | 0.4% |
| A | 10.6% | 0.3% | 1.3% |
| BBB | 31.6% | 2.3% | 9.0% |
| BB | 28.0% | 8.1% | 18.8% |
| B | 20.6% | 30.8% | **51.5%** |
| CCC | 4.4% | **58.6%** | 18.9% |

![ratings](output/capital_by_rating.png)

## What I found

1. **The Basel formula assumes a perfectly diversified book.** The formula comes from an "infinitely many small loans" model. Holding the rating mix fixed, a book of 200 equal loans already needs 14% more capital than the formula. When a few borrowers are large, as in real books, it needs 45% more. The largest borrower here is a B-rated name with $67M, 6.7% of the book. This gap is why Basel's Pillar 2 asks banks to hold extra capital for concentration.
2. **Expected loss and tail risk come from different places.** CCC loans are 4% of exposure but 59% of expected loss, since they default often and predictably. That cost belongs in loan pricing. The tail, which capital has to cover, is driven by B and BB loans: 70% of the 99.9% loss. Those defaults are rare one at a time but cluster in a downturn.
3. **Correlation is the input that matters most and is hardest to measure.** Raising every correlation by half increases capital by 28%, with no change in any borrower's PD. Correlation can't be observed directly, so it is the input a model validator should test hardest.
4. **A recession more than doubles expected loss and raises the tail.** With PDs 2.5 times higher, expected loss goes from $8.8M to $22M. Combined with higher correlation, the 99.9% loss reaches $143M, 14% of the book. That is why banks run downturn stress tests on top of the capital formula.
5. **Credit losses are highly skewed.** The median year loses $6.8M, below the $8.8M expected loss, and 61% of years come in under it. The worst 1-in-1,000 year loses more than eight times the expected loss. A credit desk that sets its view by a typical year will be under-reserved for the bad one.

## Takeaway

Use the Basel formula as a floor, not an estimate. Add a concentration charge for the largest names, and run a downturn scenario that raises PDs and correlation together.

## Run it

```
pip install -r requirements.txt
python main.py
```

Takes about 6 seconds. Ratings mix, PDs and LGD are constants at the top of the file.

## Sources

- S&P Global Ratings, "Default, Transition, and Recovery: 2024 Annual Global Corporate Default and Rating Transition Study," March 2025, table 4
- Basel Committee on Banking Supervision, IRB risk-weight functions for corporate exposures (correlation formula, 45% foundation LGD, 99.9% confidence)
- Vasicek (2002), "The Distribution of Loan Portfolio Value," Risk
