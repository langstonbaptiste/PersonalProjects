# NBA Blowout VaR Backtest

**Question:** Every NBA team carries the risk of a terrible night. Which 99% VaR model would have called those nights from 2004 to 2026, and what kind of games cause the breaches?

I treat a team's point margin the way a risk desk treats daily P&L. The "return" is the actual margin minus the margin the matchup predicted. A 99% VaR of -30 means the team should finish 30 or more points below its forecast only once in 100 games.

## Data

Every NBA game from Oct 2001 to Dec 29, 2026 (32,636 games), from ESPN box scores via the `sportsdataverse-data` project on GitHub. Expected margins come from an Elo rating I update after every game, plus home court. From 2003-04 on it picks the winner 66.3% of the time and misses the margin by 9.9 points on average.

## Models and tests

| Model | How it works |
|---|---|
| Historical | 1st percentile of the team's last 250 games |
| Normal | 250-game standard deviation times the normal 1% quantile |
| EWMA | RiskMetrics volatility, lambda 0.94 |
| Filtered historical | Past surprises rescaled to today's EWMA volatility |

I graded each model with the Kupiec test (is the breach rate 1%?), the Christoffersen test (do breaches cluster?), the Basel traffic light (red zone at 10 or more breaches in 250 games), and the ES ratio at 97.5% (actual tail loss divided by forecast tail loss).

## Results (53,602 forecasts, all 30 teams)

| Model | Breaches (536 expected) | Rate | Kupiec p | Christoffersen p | Breach after breach | Games in red zone | ES ratio |
|---|---|---|---|---|---|---|---|
| Historical | 800 | 1.49% | 0.000 | 0.548 | 1.8% | 0.4% | 1.03 |
| Normal | 723 | 1.35% | 0.000 | 0.686 | 1.5% | 0.5% | 1.03 |
| EWMA | 854 | 1.59% | 0.000 | 0.514 | 1.9% | 1.3% | 1.05 |
| Filtered historical | 713 | 1.33% | 0.000 | 0.223 | 0.8% | **0.0%** | **1.02** |

![by season](output/breach_rate_by_season.png)

### When the normal model breaches

| Situation | Breach rate |
|---|---|
| All games | 1.35% |
| Home | 1.31% |
| Away | 1.39% |
| Second night of a back-to-back | **1.72%** |
| 2004-05 to 2014-15 | 1.24% |
| 2015-16 to 2026-27 | 1.45% |

## What I found

1. **Every model sets the line too tight.** All four breach 1.3 to 1.6 times in 100 instead of once. The league keeps getting more volatile: the spread of margins around the forecast went from 11.1 points in 2003-04 to 14.7 in 2025-26. A model trained on the last 250 games, about three seasons, is always a little behind.
2. **Blowouts don't cluster.** In markets, one bad day makes another more likely. Here every model passes the Christoffersen test, and the chance of a breach right after a breach is 1 to 2%. A team that loses by 40 is close to its normal self the next night.
3. **That makes EWMA the wrong tool.** EWMA reacts fast to recent moves, which helps when volatility clusters. With no clustering it reacts to noise, and it has the most breaches of the four.
4. **Tired legs are the clearest risk factor.** The breach rate is 1.72% on the second night of a back-to-back. Home and away barely differ, because the forecast already includes home court.
5. **No team is reliably blowout-prone.** Portland has the most breaches (35) and Boston and Minnesota the fewest (14 each), but a chi-square test can't rule out luck (p = 0.10).

The biggest miss is the biggest loss in NBA history: Memphis beat Oklahoma City by 73 on December 2, 2021. The forecast was -7.8 and the VaR was -31.5.

![hawks](output/hawks_breaches.png)

## Limits

- The Elo forecast doesn't know who is injured or resting, so some breaches are lineup news the model never saw.
- Both teams in a game share the same surprise with opposite signs, so the 53,602 forecasts are not fully independent.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest games.
