# Finishing Luck

**Question:** When a team is scoring more than its shots deserve, does it keep going? What forecasts a team's goals over its next 10 matches best: the goals it has scored or the shots it has taken?

## Data

36,948 matches from the Premier League, La Liga, Bundesliga, Serie A and Ligue 1, Aug 2006 to Dec 27, 2026, via the `datasets/football-datasets` project on GitHub. Across all of them, a shot on target becomes a goal 29.5% of the time.

## Forecasts

| Forecast | How it works |
|---|---|
| leagueAverage | One number for every team: last season's goals per team per match |
| lastTen | The team's own goals in its last 10 matches |
| ewma | All past goals, recent ones counting more (lambda 0.94) |
| shots | The same average on shots on target, times the league's usual conversion rate |
| blend | Half ewma, half shots. The weight was fit on 2006-07 to 2013-14 |

## Scores, 2014-15 to 2026-27 (20,944 forecasts)

| Forecast | RMSE (goals per match) | Correlation | Slope |
|---|---|---|---|
| leagueAverage | 0.548 | 0.100 | |
| lastTen | 0.520 | 0.548 | 0.55 |
| ewma | 0.423 | 0.657 | 0.80 |
| shots | 0.417 | 0.655 | 1.14 |
| **blend** | **0.404** | **0.676** | **1.00** |

A slope below 1 means the forecast overreacts. At 0.55, a team that scored one goal a match above average over its last 10 should be expected to score about half a goal above average in the next 10.

### Does hot finishing last?

I sorted teams by finishing luck, which is goals minus what the shots on target deserve.

| Last 10 matches | Luck, last 10 | Luck, next 10 | Goals, last 10 | Goals, next 10 |
|---|---|---|---|---|
| Coldest fifth | -0.47 | -0.08 | 0.93 | 1.26 |
| Middle fifth | -0.02 | 0.00 | 1.28 | 1.32 |
| Hottest fifth | +0.50 | +0.09 | 2.02 | 1.61 |

![luck](output/luck_fades.png)

## What I found

1. **Hot finishing mostly disappears.** The hottest fifth of teams run half a goal a match ahead of their shots. Over the next 10 matches they keep less than a fifth of that. Cold teams recover the same way.
2. **The last 10 results are the worst thing to look at, apart from ignoring the team.** They overreact by almost double. A long average of the same goals cuts the error by a fifth.
3. **Shots and goals each know something the other doesn't.** Alone they are nearly tied (the 90% range on the difference touches zero). Averaged, they beat both, and the slope of 1.00 means the blend is neither too bold nor too shy.
4. **A little finishing skill is real.** Conversion rate has a correlation of 0.28 from one season to the next. Barcelona, Paris SG, Bayern and Man City finish 4 to 7 points above their leagues over the long run.
5. **This season's hottest team is Barcelona,** with 71 goals from 146 shots on target, about 24 more than an average finisher would have. Some of that is Barcelona being Barcelona. Lazio (+15.5) are the bigger warning, since they have no such history. Fulham, Napoli and Lecce are each owed about 8.

![current](output/current_season.png)

## Limits

- Shots on target all count the same here. Expected goals, which weigh each chance, would be sharper, but free data doesn't go back this far.
- The 10-match windows overlap, so 20,944 forecasts hold far fewer independent tests. I resampled whole team-seasons to get the range in finding 3.
- Penalties are in both the goals and the shots.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest matches.
