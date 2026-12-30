# NBA Volatility Forecasting

**Question:** What forecasts how erratic an NBA team will be over its next 10 games? And does a team get more erratic after a bad loss, the way stocks do after a crash?

Fans talk about teams that are "all over the place." This tests whether that is real. A team's return is its margin minus an Elo forecast for the matchup, and volatility is the size of those surprises in points per game.

## Data

NBA games from Oct 2001 to Dec 29, 2026 (61,102 regular season team-games), from ESPN box scores via the `sportsdataverse-data` project on GitHub.

## Forecasts

| Forecast | How it works |
|---|---|
| League average | One number for all 30 teams: last season's league-wide volatility |
| Trailing | The team's own last 10 games |
| EWMA | RiskMetrics, lambda 0.94 |
| GARCH(1,1) | Fit by maximum likelihood on all teams together, refit before every season |
| GJR-GARCH(1,1) | GARCH plus a term that lets a bad game raise volatility more than a good one |

I wrote both likelihoods from scratch. Scores cover 2010-11 to 2026-27 (34,108 forecasts), all out of sample.

## Scores

| Forecast | Avg forecast | Avg realized | RMSE | QLIKE | R² |
|---|---|---|---|---|---|
| League average | 12.85 | 12.99 | 3.20 | **0.127** | 0.055 |
| Trailing | 12.60 | 12.99 | 4.38 | 0.292 | 0.011 |
| EWMA | 12.84 | 12.99 | 3.57 | 0.159 | 0.027 |
| GARCH | 12.48 | 12.99 | **3.17** | 0.129 | 0.063 |
| GJR-GARCH | 12.48 | 12.99 | **3.17** | 0.129 | 0.063 |

QLIKE is the standard loss for volatility forecasts. It punishes forecasting too low more than forecasting too high.

![hawks](output/hawks_2026.png)

## What I found

1. **"Streaky" teams are mostly luck.** A team's 10-game volatility varies by 24.7% around the league average. If every team had identical volatility, chance alone would produce about 22.4%. Almost nothing is left to forecast.
2. **A team's own last 10 games is the worst forecast.** Its QLIKE is more than double the league average's. The chart shows why: it swings between 11 and 21 points while the thing it is forecasting moves for unrelated reasons.
3. **GARCH worked out that there was nothing to model.** In the 2026-27 fit, one game moves the forecast almost not at all (alpha 0.005), and shocks fade over about 815 games. GARCH turned itself into a slow-moving average, which is why it ties the league average.
4. **There is no leverage effect.** The extra bad-game term is zero, and adding it improves the likelihood by 0.06 when it would need 3.84. After a team's worst 5% of nights the next 10 games have 1.4% more variance than usual, and after its best 5%, 1.3% more. Basketball has no version of a market panic.
5. **The one real trend is league-wide.** Volatility rose from 11.1 points in 2003-04 to 14.7 in 2025-26. A forecast that ignores the team and tracks the league gets most of what there is to get.

![league](output/league_volatility.png)

## What this says about finance

The same GARCH code that finds strong clustering in asset prices finds none here. That is a useful check on the model: it doesn't invent structure when there isn't any.

## Limits

- Realized volatility over 10 games is a noisy target, so R² is low for every forecast.
- Injuries and trades change a team, and none of these models can see them.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest games.
