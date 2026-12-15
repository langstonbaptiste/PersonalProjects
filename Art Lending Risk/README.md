# Art Lending Risk

**Question:** How risky is a loan secured by a collection of paintings, and what loan-to-value keeps a private bank's expected loss near zero?

Art lending is where my two interests meet. Private banks lend against art to their wealthiest clients, and the business is growing. Deloitte Private and ArtTactic put outstanding art-secured loans at $34 to 40 billion heading into 2026, up from about $8 billion a decade earlier. The standard terms are consistent across lenders: Bank of America typically lends 50% of value on collections worth at least $10 million, Deutsche Bank lends up to 50% of assessed value, and specialist lender The Fine Art Group caps LTV at around 50% on loans with an initial two-year term.

This project asks whether 50% is the right number, using the Monte Carlo methods a market risk desk would use on any other collateral.

## The model

A Monte Carlo with 100,000 simulated two-year loans against a $10M collection of 10 works, stepped monthly.

1. **Collateral:** Each work's value moves with a shared art-market factor plus its own random move.
2. **Margin calls:** If LTV rises above 70%, the borrower must pay the loan back down to its starting LTV. 30% of borrowers can't, and default.
3. **Unrelated default:** 1% a year, for reasons that have nothing to do with art.
4. **Liquidation:** After a default, the bank waits 6 months for the next major auction season, then sells at a 15% forced-sale discount and pays 15% in sale costs.
5. **Loss** = the loan plus accrued interest, minus sale proceeds, floored at zero.

| Input | Value | Source |
|---|---|---|
| Art market drift | 6.3% a year | Selection-corrected art index return, Korteweg, Kräussl and Verwijmeren (Review of Financial Studies, 2016) |
| Art market vol | 15% | Assumption, tested at 25% |
| Single-work vol | 30% | Assumption, tested at 45% |
| Loan rate | 6% | Assumption |
| Stress shock | -36% in year 1 | Global art sales fell 36% in 2009 (Art Basel and UBS, via The Art Newspaper). This is a drop in sales value, so using it as a price drop is harsher than history |
| Margin call, cure failure, sale costs, discount | 70%, 30%, 15%, 15% | Assumptions |

I picked the assumptions on the cautious side. The point of the model is to compare LTV levels against each other, not to forecast a bank's actual loss rate.

## Results

### Normal art market

| LTV | Margin call chance | Default chance | Loss chance | Expected loss | 99th pct loss | 99.9th pct loss |
|---|---|---|---|---|---|---|
| 30% | 0.1% | 2.0% | 0.01% | 0.00% | 0.0% | 0.0% |
| 40% | 2.6% | 2.7% | 0.4% | 0.05% | 0.0% | 15.8% |
| **50%** | 17.1% | 7.1% | 2.7% | **0.30%** | 12.6% | 27.9% |
| 60% | 50.1% | 20.8% | 9.8% | 0.99% | 20.5% | 30.5% |
| 70% | 89.8% | 68.3% | 36.0% | 3.63% | 25.8% | 33.6% |

### Stress: art market falls 36% in year one

| LTV | Default chance | Loss chance | Expected loss | 99th pct loss |
|---|---|---|---|---|
| 30% | 5.2% | 1.8% | 0.21% | 9.3% |
| 40% | 17.8% | 10.1% | 1.31% | 25.2% |
| **50%** | 33.4% | 24.6% | **4.01%** | 35.2% |
| 60% | 60.0% | 49.3% | 8.62% | 39.3% |

![ltv](output/loss_by_ltv.png)

### At 50% LTV, what changes the risk

| Case | Margin call chance | Expected loss | 99th pct loss |
|---|---|---|---|
| Base case (10 works) | 17.1% | 0.30% | 12.6% |
| One masterpiece instead of 10 works | 48.1% | 1.95% | 37.3% |
| Art market vol 25% | 37.1% | 1.10% | 28.3% |
| Single-work vol 45% | 25.7% | 0.58% | 19.5% |
| Art market vol 25% and one work | 55.3% | 2.78% | 44.0% |

## What I found

1. **50% sits right at the edge.** The highest LTV that keeps expected loss under 0.25% of the loan is 45%. At 50% the expected loss is 0.30%. A private bank earning a spread of a few percent can absorb that, and the loan also deepens a client relationship. That explains why 50% is the industry standard.
2. **Above 50%, the margin call does the damage.** At 60% LTV, half of all loans get a margin call within two years, and expected loss more than triples. A lender at 60% is betting that art prices won't fall, which is the risk the collateral was supposed to cover.
3. **Concentration matters more than LTV.** A $10M loan against one painting has more than six times the expected loss of the same loan against ten paintings. No single LTV rule can be right for both. An art lending desk should set LTV by concentration, artist and liquidity, the same way a margin desk sets haircuts by position size.
4. **A 2009-style year turns small losses into large ones.** At 50% LTV, the stress raises expected loss from 0.30% to 4.0%. This shows wrong-way risk: falling art prices trigger margin calls at the moment borrowers are least able to pay.
5. **Liquidity is part of the loss.** Even in a normal market, a defaulted loan loses about 11% on average once it loses anything. The bank has to wait for an auction season and sell as a known forced seller, and the costs come out before the loan gets paid back.

![end ltv](output/end_ltv_distribution.png)

The spike at 50% in the chart is the borrowers who met a margin call and paid back down to the starting LTV.

## Limits

- The volatility inputs are assumptions. Art prices are appraised rather than traded, so measured volatility is lower than the real risk. That is one reason I tested higher values.
- Borrower default here depends only on margin calls and a flat rate. A fuller model would tie default to the borrower's other wealth, much of which falls with stocks at the same time art does.
- No recourse to the borrower's other assets. Most private bank art loans have recourse, which lowers real losses.

## Run it

```
pip install -r requirements.txt
python main.py
```

Takes about 15 seconds. Every assumption is a constant at the top of the file.

## Sources

- Deloitte Private and ArtTactic, Art & Finance Report (market size, 2023 to 2025 editions)
- Fortune, Aug 2024, on Bank of America and Citi art lending terms
- Euromoney, on Deutsche Bank's art lending terms
- WealthBriefing, on The Fine Art Group's loan terms
- Korteweg, Kräussl and Verwijmeren (2016), "Does it Pay to Invest in Art? A Selection-Corrected Returns Perspective," Review of Financial Studies 29(4)
- Art Basel and UBS Global Art Market Report 2025; The Art Newspaper, Apr 2025, on the 2009 decline
