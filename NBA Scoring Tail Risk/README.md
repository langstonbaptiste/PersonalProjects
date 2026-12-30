# NBA Scoring Tail Risk

**Question:** How often should an NBA star score 50, 60 or 80? Which side of a scorer's night carries more tail risk, and how wrong is a normal curve about it?

A defense is short the star and gets hurt when he explodes. His own team is long and gets hurt when he goes cold. I fit extreme value theory to each tail separately.

## Data

Every regular season game by a player averaging 20 or more that season, Oct 2001 to Dec 29, 2026: 50,746 games by 187 scorers, from ESPN box scores via the `sportsdataverse-data` project on GitHub. The "return" is his points minus his average in his other games that season, so an 81-point night doesn't raise its own bar.

## Method

- **Peaks over threshold:** a Generalized Pareto Distribution fit by maximum likelihood to the most extreme 5% of nights on each side
- **Comparison:** normal, actual and EVT estimates of VaR and expected shortfall, and how often nights of each size happen
- **Scaled version:** the same fit on points as a multiple of average, so a 35-point scorer can swing wider than a 20-point one
- **Playing time:** the same fit after adjusting for minutes

## Results

Fitted tail shape: **xi = -0.13 for cold nights, -0.02 for explosions.** Negative means the tail has a hard end. Near zero means it fades like an exponential, slower than a normal curve.

### VaR and expected shortfall, in points from his average

| Side | Level | Normal VaR | Actual VaR | EVT VaR | Actual ES | EVT ES |
|---|---|---|---|---|---|---|
| Cold | 99% | -18.6 | -17.8 | -17.9 | -20.4 | -20.5 |
| Cold | 99.9% | -24.7 | -23.8 | -23.8 | -25.9 | -25.7 |
| Hot | 99% | +18.6 | +20.3 | +20.5 | +24.7 | +24.9 |
| Hot | 99.9% | +24.7 | **+30.6** | **+30.6** | +35.2 | +34.8 |

### How many big games should there have been?

| Points | Actual games | EVT | EVT, scaled | Normal curve |
|---|---|---|---|---|
| 40+ | 1,997 | 1,899 | 1,874 | 1,600 |
| 50+ | 275 | 190 | 325 | 71 |
| 60+ | 40 | 19 | 59 | 1 |
| 70+ | 7 | 1.7 | 10 | 0.005 |
| 80+ | 2 | 0.1 | 1.7 | 0.000006 |

![tails](output/tails.png)

## What I found

1. **Explosions are the bigger tail.** A night 30 points above average comes once every 906 games. A night 30 below has happened once in 50,746. A player can't score less than zero, but nothing caps the other side.
2. **The normal curve misses the big nights completely.** It expects one 60-point game since 2001. There have been 40. It puts +40 nights at one in 3.7 million games, and the real rate is about one in 10,000.
3. **The two extreme value models bracket the truth.** The simple version undercounts 60-point games by half, because it gives every scorer the same spread. Scaling by average overcounts them by half. The right answer sits between, and I'd report both.
4. **Bam Adebayo's 83 is a bigger outlier than Kobe's 81.** Adebayo averaged 19.2 in his other games and beat that by 64 points on March 10, 2026. Bryant averaged 34.7 in his and beat it by 46. The simple fit puts Bryant's night at one in 44,000 games and Adebayo's at one in 3.9 million, which mostly says the model has no idea what to do with it.
5. **Cold nights are partly a minutes story.** On the coldest 1% of nights, scorers played 21 minutes instead of 36, from injury, fouls or a blowout. Hot nights need 41. The tail shapes barely change after adjusting for minutes, so playing time isn't what makes explosions happen.
6. **50-point games are more common because scoring changed.** There were 86 in 22,369 games through 2014-15, and 189 in 28,377 since. Both the number of 20-point scorers and the rate of explosions went up.

![by season](output/by_season.png)

## Limits

- EVT estimates past the data are uncertain. The 90% bootstrap range on the explosion shape is -0.05 to 0.02, which changes the odds of an 80-point game a lot.
- Only 20-point scorers are included, so big nights by role players are missing.
- Players are pooled. A fuller model would give each one his own spread.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest games.
