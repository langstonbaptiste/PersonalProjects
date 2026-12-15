# SPX Iron Condor Stress Test

**Question:** An options fund sells 30-day SPX iron condors every month. How much do the long wings protect it in real market shocks, compared with selling a naked strangle?

An iron condor is a strangle (short a put and a call outside the current price) plus two cheaper options further out that cap the loss. The wings cost premium every month. This project measures what that premium buys.

## The books

Priced at the Dec 11, 2026 close: SPX about 7,050, ATM implied vol 21%, a put skew, a 4% rate, and $250K of capital. Each book has 3 contracts per leg and 30 days to expiry.

| | Naked strangle | Iron condor |
|---|---|---|
| Legs | Short 6700 put, short 7400 call | The strangle plus a long 6500 put and a long 7600 call |
| Premium collected | $34,645 | $16,658 |
| Vega | -$3,615 per vol pt | -$1,202 per vol pt |
| Theta | +$1,343 per day | +$403 per day |
| Max loss | Unlimited | $43,342 (17.3% of capital) |

The wings cost 52% of the strangle's premium.

## Method

For each of 13 real shocks since 1997 (11 down and 2 up), I applied the S&P 500's actual move and VIX's actual change to today's books, let the calendar days pass, and repriced every option with Black-Scholes. SPX options are European and cash-settled, so Black-Scholes fits them better than it fits SPY options.

## Results

| Shock | SPX | VIX | Strangle | Iron condor | Saved by wings |
|---|---|---|---|---|---|
| Asian crisis, Oct 1997 | -7.5% | +9.4 | -19.5% | -6.3% | 13.2 pts |
| LTCM, Aug 1998 | -9.5% | +9.9 | -28.2% | -10.2% | 18.0 |
| 9/11 reopening, Sep 2001 | -11.3% | +10.8 | -42.1% | -11.5% | 30.6 |
| Lehman, Sep-Oct 2008 | -29.4% | +44.3 | **-192.7%** | -17.3% | 175.4 |
| Flash crash, May 2010 | -6.4% | +18.9 | -26.3% | -5.9% | 20.4 |
| US downgrade, Aug 2011 | -13.2% | +22.8 | -61.1% | -11.9% | 49.2 |
| Volmageddon, Feb 2018 | -8.5% | +20.0 | -35.3% | -8.0% | 27.3 |
| COVID, Feb-Mar 2020 | -28.1% | +65.6 | **-181.2%** | -17.2% | 164.0 |
| Yen carry unwind, Aug 2024 | -4.7% | +20.0 | -27.0% | -5.2% | 21.8 |
| Tariff selloff, Apr 2025 | -12.1% | +30.8 | -62.9% | -10.6% | 52.3 |
| Nov 2026 selloff | -8.6% | +16.6 | -32.3% | -7.8% | 24.5 |
| Rally: CPI surprise, Nov 2022 | +6.5% | -3.6 | -15.9% | -8.4% | 7.5 |
| Rally: tariff pause, Apr 2025 | +10.5% | -18.7 | -35.8% | **-17.2%** | 18.6 |

P&L is shown as a percent of the $250K capital.

![replay](output/shock_replay.png)

## What I found

1. **The wings decide whether the fund survives.** Unhedged, Lehman and COVID each lose nearly twice the fund's capital. With wings, no shock loses more than the condor's 17.3% maximum. Across the 11 down shocks, the strangle lost 64% of capital on average and the condor lost 10%.
2. **The wings don't stop a loss, they cap it.** In both 2008 and 2020, the condor lost its full maximum, about 2.6 months of premium. A fund selling condors still has to size them so that the maximum loss is survivable.
3. **The call side matters too.** The April 9, 2025 tariff-pause rally (+10.5% in one day) lost the condor 17.2%, as much as COVID did. A short-vol book is exposed to moves in both directions, so a stress test with only down scenarios misses half the risk.
4. **Late in the month, a shock costs the condor more, not less.** An instant COVID-sized shock costs 15.2% on day 0 and 23.4% with 5 days left, measured from that day's value. By day 25 the condor has already earned most of its premium, so it has more to give back, and there is less time value left in the long wings to absorb the move. The strangle shows the opposite pattern, because its loss is driven by vega, and vega shrinks as expiry nears.
5. **Vega is where the wings help most.** The condor has a third of the strangle's vega, so a volatility spike with only a small index move (Volmageddon, the yen carry unwind) costs it 5 to 8% instead of 27 to 35%.

![grids](output/pnl_grids.png)

## Limits

- The skew is a simple slope, and vol shifts are parallel. Real skews steepen in selloffs, which would raise the strangle's losses further and change the condor's very little, since its maximum loss is fixed.
- Shocks are applied as one move at the end of each window. A path that crossed a strike and came back would show a different P&L before expiry.
- No margin, early assignment or transaction costs. SPX is about 10 times SPY's close.

## Run it

```
pip install -r requirements.txt
python main.py
```

Change the strikes, contracts or capital at the top of `main.py` to stress a different book.
