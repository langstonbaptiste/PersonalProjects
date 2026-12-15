# Natural Gas Tail Risk

**Question:** Natural gas is one of the most volatile commodities traded. How big do its worst days get, which side of the market carries more tail risk, and how wrong is a normal curve about it?

A gas producer is long gas and gets hurt when the price drops. A utility that sold forward, or a trader who is short, gets hurt when it spikes. I fit extreme value theory to each tail separately.

## Data

Henry Hub spot price, daily, Jan 1997 to Dec 8, 2026 (7,513 days), from the US Energy Information Administration via the `datasets/natural-gas` project on GitHub.

The numbers are extreme. Annualized volatility is 101%, about five times the S&P 500's. Excess kurtosis is 115, where a normal curve has 0. In January 2024, a cold snap sent spot gas up 319% on January 12 and down 75% on January 16. The highest price in the data is $30.72, on January 23, 2026.

## Method

- **Peaks over threshold:** a Generalized Pareto Distribution fit by maximum likelihood to the worst 5% of days on each side (drops and spikes)
- **Comparison:** normal, actual and EVT estimates of one-day VaR and expected shortfall, and how often moves of each size happen
- **Seasonality:** which months the extreme days fall in
- **Filtered EVT:** the same fit on returns divided by EWMA volatility, to separate volatility clustering from true jumps

## Results

Fitted tail shape: **xi = 0.47 for drops, 0.57 for spikes.** Above 0.5, the variance of the tail isn't even finite. For comparison, stock indexes usually come in around 0.2 to 0.3.

### One-day VaR and expected shortfall

| Side | Level | Normal VaR | Actual VaR | EVT VaR | Actual ES | EVT ES |
|---|---|---|---|---|---|---|
| Drop | 99% | -13.8% | -13.9% | -14.0% | -24.1% | -24.6% |
| Drop | 99.9% | -18.0% | -37.1% | -35.6% | -52.3% | -56.3% |
| Spike | 99% | +16.1% | +16.4% | +16.6% | +35.4% | +39.9% |
| Spike | 99.9% | +21.9% | **+69.4%** | **+69.4%** | +127.4% | +231.9% |

### How often a one-day move this size happens

| Move | Days (1997-2026) | Actual: once every | EVT: once every | Normal curve: once every |
|---|---|---|---|---|
| -20% | 34 | 0.9 years | 0.9 years | 16 years |
| -30% | 11 | 2.7 years | 2.5 years | 315,000 years |
| -50% | 3 | 10 years | 10.5 years | 3 × 10^24 years |
| +20% | 53 | 0.6 years | 0.6 years | 1.8 years |
| +30% | 32 | 0.9 years | 1.1 years | 192 years |
| +50% | 13 | 2.3 years | 2.5 years | 33 million years |

![tails](output/tails.png)

## What I found

1. **At 99% the normal curve looks fine, and at 99.9% it fails badly.** Normal, actual and EVT VaR all agree at 99%, at about a 14% drop. At 99.9% the normal curve says -18%, and the real number is -37%. A risk model checked only at 99% would pass and still miss the days that matter.
2. **The short side carries more tail risk.** Spikes are bigger and more frequent than drops at every size past 20%. A +50% day has come about every 2.3 years, and a -50% day about every 10. Prices can drop at most 100% but can rise without limit, and supply can't respond within a day when a cold snap hits.
3. **Spikes are true jumps. Drops are mostly clustering.** After dividing by EWMA volatility, xi for drops falls from 0.47 to 0.08, close to normal. For spikes it stays at 0.35. Big drops come after volatility has already risen, so a volatility model sees them coming. Spikes arrive with no warning.
4. **Winter is when it happens.** 59% of the 1% largest moves fell in December, January or February, against 25% if they were spread evenly. Risk limits on a gas book should tighten before winter, not after the first spike.
5. **The normal curve also overstates small moves.** It predicts a 10% daily drop about 13 times a year, and the actual number is about 5. With 101% volatility and most days quiet, a single standard deviation can't describe both the calm days and the extreme ones.

![by month](output/by_month.png)

## Limits

- Henry Hub spot is a physical day-ahead market. Around holidays and storms it can trade thinly, which exaggerates single-day moves compared with futures.
- With xi above 0.5, EVT expected shortfall estimates far past the data (such as the 232% at 99.9%) are very uncertain.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` to download the latest Henry Hub prices.
