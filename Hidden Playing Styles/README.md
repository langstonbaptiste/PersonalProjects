# Hidden Playing Styles

**Question:** A match box score has a dozen numbers per team. How many real differences between teams are hiding in them, what are they, and do they say more about the future than the league table does?

This is factor risk modeling on soccer. A stock's return mixes a few hidden drivers with noise, and so does a team's stat line. A linear autoencoder squeezes 14 stats through a small bottleneck and rebuilds them. What survives is the shared structure.

## Data

3,944 team half-seasons from the Premier League, La Liga, Bundesliga, Serie A and Ligue 1, 2006-07 to Dec 27, 2026, via the `datasets/football-datasets` project on GitHub. Each row averages goals, shots, shots on target, corners, fouls, yellow cards and red cards, for the team and for its opponents, against the league average that season. I fit on 2006-07 to 2015-16 and tested on everything after.

## Method

- **Autoencoder:** a linear encoder and decoder have an exact solution, the top singular vectors of the data. I also trained the same network by gradient descent from random weights. The two agree to five decimal places.
- **How many factors:** a factor counts only if it explains more than it would in shuffled data, where every link between stats is broken.
- **Shapley values:** how much each stat contributes to each factor. For a linear factor there is an exact formula, and I checked it against the brute-force definition.
- **Stability:** refit on 200 random halves of the data, and again on the later decade
- **Usefulness:** forecast second-half points from first-half numbers

## Results

| Factors | Explained, fitted seasons | Explained, held-out seasons | This factor adds | Limit from shuffled data |
|---|---|---|---|---|
| 1 | 37.5% | 42.0% | 37.5% | 8.3% |
| 2 | 49.9% | 54.3% | 12.4% | 8.1% |
| **3** | 58.6% | **63.2%** | 8.7% | 7.9% |
| 4 | 66.2% | 70.5% | 7.6% | 7.7% |

Three factors beat the shuffled data. The fourth doesn't.

![factors](output/factors.png)

| Factor | My name for it | What goes into it | First half to second half | Link to points |
|---|---|---|---|---|
| 1 | Dominance | Shots, goals and corners for, minus against | **0.83** | 0.82 |
| 2 | Rough matches | Fouls and cards by both teams | 0.41 | -0.12 |
| 3 | Fouls more, allows less | Commits more fouls than it draws, and gives up fewer shots | 0.51 | 0.03 |

### Forecasting second-half points (954 held-out team seasons)

| Input | Numbers used | RMSE, points per match | Correlation |
|---|---|---|---|
| Points in the first half | 1 | 0.354 | 0.699 |
| Goal difference | 1 | 0.342 | 0.722 |
| Three factors | 3 | 0.328 | 0.750 |
| Three factors and points | 4 | 0.321 | 0.761 |
| All 14 stats | 14 | **0.321** | 0.760 |

## What I found

1. **Fourteen stats are really three things.** How much a team controls matches, how rough its matches are, and whether it fouls to stop shots. Three factors keep 63% of the differences between teams they had never seen.
2. **Dominance lasts longer than results do.** Its correlation from the first half of a season to the second is 0.83, against 0.66 for points. The table tells you what happened, and dominance tells you what is likely to happen next.
3. **The factors are real, not a quirk of the sample.** Refit on random halves, all three come back nearly identical (0.98 or better at the median). Fit separately on the later decade, they still overlap by at least 0.97.
4. **Three factors beat the table, but not the full set of stats.** They forecast better than points by more than four standard errors. All 14 stats together do slightly better still, by three standard errors. Compression costs a little accuracy and buys an explanation you can read.
5. **Style isn't quality.** Factors 2 and 3 have almost no link to points. Chelsea play the roughest matches in the Premier League this season and Coventry the gentlest, and neither number says who is better.

![map](output/style_map.png)

## What this says about finance

A factor model needs three checks before anyone hedges with it: does each factor beat noise, does it come back on new data, and does it forecast anything? Explaining variance answers none of them.

## Limits

- The factor names are mine. The model finds directions, not meanings.
- A straight-line model misses styles that depend on combinations, such as a team that only sits back when it leads.
- No passing or possession data, so two teams that dominate in different ways look the same.
- 2026-27 rows cover 14 to 18 matches.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest matches.
