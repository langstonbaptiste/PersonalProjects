# Form Rules Since 1980

**Question:** Across the top five soccer leagues, does reacting to a team's recent form help predict its next match? Or does it chase noise and miss the rebound?

It is the same question as timing a market on recent performance. I picked the rule on 1980-81 to 1999-00, then ran 2000-01 to 2026-27 once. The whole test period falls in the Premier League era.

## Data

82,085 matches from the Premier League (First Division before 1992), La Liga, Bundesliga, Serie A and Ligue 1, through Dec 27, 2026. Sources are the `engsoccerdata` project (to 2000) and `datasets/football-datasets` (after), both on GitHub.

## Rules

| Rule | Logic |
|---|---|
| homeOnly | Ignores the teams, home advantage only |
| lastFive | Points in each team's last 5 matches |
| table | Points per game so far this season |
| elo | A long-memory rating updated after every match |
| eloForm | Elo plus how far the last 5 results ran above or below what Elo expected |

An ordered logit fit on the training years turns each rule into win, draw and loss chances.

## Training, 1980-81 to 1999-00 (34,622 matches)

| Rule | Log loss | Gain over homeOnly | Result picked |
|---|---|---|---|
| homeOnly | 1.0368 | | 49.6% |
| lastFive | 1.0230 | 1.33% | 49.8% |
| table | 1.0098 | 2.60% | 50.2% |
| elo | 0.9948 | 4.05% | 51.1% |
| **eloForm** | **0.9944** | **4.09%** | 51.1% |

## Test, 2000-01 to 2026-27 (47,463 matches, run once)

| Rule | Log loss | Gain over homeOnly | Result picked |
|---|---|---|---|
| homeOnly | 1.0791 | | 45.6% |
| lastFive | 1.0546 | 2.27% | 46.3% |
| table | 1.0321 | 4.36% | 48.6% |
| elo | 1.0079 | 6.60% | 50.9% |
| **eloForm** | **1.0073** | **6.65%** | 50.9% |

![test](output/test_seasons.png)

### After a streak

| Streak | Times | Next 5 matches (points each) | Elo expected | Gap |
|---|---|---|---|---|
| Lost 3+ in a row | 2,685 | 1.16 | 1.07 | +0.10 |
| Lost 5+ in a row | 424 | 1.03 | 0.89 | +0.13 |
| Won 3+ in a row | 2,631 | 1.68 | 1.82 | -0.14 |
| Won 5+ in a row | 579 | 1.91 | 2.10 | -0.19 |

## What I found

1. **Form alone is the weakest signal.** The last five matches carry about a third of the information that a long-memory rating does (2.27% against 6.60%).
2. **Once you know the rating, good form is a reason to expect less.** The model gives recent form a negative weight: each extra point a match over the last five takes off 17 Elo points. Hot teams come back down and cold teams recover.
3. **The adjustment is real and tiny.** It held up out of sample at more than four standard errors, but it improves the forecast by less than 0.1% and picks no more results. Ignoring form costs almost nothing.
4. **Big clubs in a slump usually recover.** Of the eight worst 10-match runs by strong teams since 2000, seven were followed by 10 matches within a point of the rating's forecast or above it. Man City took 8 points from 10 matches in 2024-25, then 19 from the next 10. Monaco in 2018-19 is the exception.
5. **Home advantage is shrinking, and that broke part of the model.** Home teams won 51.6% of matches in the 1980s and 43.0% in the 2020s. Rules fit on the old era kept forecasting about 50%. This is the kind of regime change a backtest on old data can't see coming.

![slumps](output/slumps.png)

### Gain over home advantage alone, by league

| League | lastFive | table | elo | eloForm |
|---|---|---|---|---|
| Premier League | 2.77% | 5.27% | **8.13%** | **8.21%** |
| Serie A | **3.02%** | **5.57%** | 8.02% | 8.05% |
| La Liga | 2.15% | 4.34% | 6.69% | 6.79% |
| Bundesliga | 2.04% | 3.67% | 5.48% | 5.50% |
| Ligue 1 | 1.31% | 2.76% | 4.38% | 4.44% |

## Limits

- Part of the rebound comes from Elo itself. It moves after every result, so it overshoots a little during a streak.
- No betting odds, injuries or transfers. A bookmaker's forecast would beat all five rules.
- I chose the slumps after the fact as the most extreme ones, so some recovery is guaranteed by the way they were picked.
- The two data sources spell club names differently, so ratings restart in 1993-94 and warm up for seven seasons before the test.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `RUN_TEST_SET = False` to look at the training years only, or `UPDATE_DATA = True` to download the latest matches.
