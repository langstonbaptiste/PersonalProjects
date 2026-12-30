# Season Simulator

**Question:** With the 2026-27 season about half done, what are the real odds of the title, the top four and the bottom three in each of the top five leagues? And when this model says 30%, does it happen 30% of the time?

Finishing in the bottom three works like a default: rare for most clubs, close to certain for a few, and expensive. So I graded the model the way a bank grades default probabilities.

## Model

1. **Ratings:** a Poisson goals model gives every team an attack and a defense rating. It uses this season and the last two, counts recent matches more (a match 240 days old counts half) and shrinks every rating toward average.
2. **Simulation:** play the remaining fixtures 20,000 times. Each run also draws its own version of how good each team is, because a rating is an estimate.
3. **Backtest:** stand on December 28 of every season from 2010-11, forecast the finish, and compare with what happened. That is 79 league seasons and 1,542 team seasons.

Data: Premier League, La Liga, Bundesliga, Serie A and Ligue 1 results via the `datasets/football-datasets` project on GitHub, through Dec 27, 2026.

## Backtest

| The model gave | Forecasts | Average chance | Happened |
|---|---|---|---|
| Under 1% | 2,746 | 0.1% | 0.1% |
| 1 to 5% | 455 | 2.6% | 2.6% |
| 5 to 15% | 370 | 9.2% | 6.8% |
| 15 to 30% | 273 | 21.6% | 22.0% |
| 30 to 50% | 250 | 39.3% | 40.0% |
| 50 to 70% | 170 | 60.0% | 59.4% |
| 70 to 90% | 162 | 80.4% | 83.3% |
| Over 90% | 200 | 97.1% | 98.5% |

![calibration](output/calibration.png)

| Event | Brier score | Using the Dec 28 table only | Teams in that spot on Dec 28 that finished there |
|---|---|---|---|
| Title | **0.017** | 0.026 | 70% |
| Top four | **0.047** | 0.073 | 79% |
| Bottom three | **0.072** | 0.087 | 64% |

A lower Brier score is better. Final points landed inside the model's 90% range 89.4% of the time, and the average miss was 5.1 points.

## Forecast as of December 27, 2026

| League | Title favorite | Next | Most likely bottom three |
|---|---|---|---|
| Premier League | Arsenal 62% | Man City 20%, Brighton 13% | Ipswich 82%, Coventry 67%, Crystal Palace 52% |
| La Liga | Barcelona 94% | Real Madrid 6% | Malaga 99%, Levante 42%, Getafe 39% |
| Bundesliga | Bayern Munich 67% | Leverkusen 16%, Dortmund 12% | Union Berlin 93%, M'gladbach 83%, Schalke 49% |
| Serie A | Inter 46% | Lazio 30%, Roma 13% | Venezia 68%, Parma 58%, Lecce 56% |
| Ligue 1 | Paris SG 96% | Marseille 3% | Angers 86%, Le Havre 86%, Auxerre 45% |

Every team is in `output/forecast_2026_27.csv`.

![premier league](output/premier_league_forecast.png)

## What I found

1. **The percentages can be taken at face value.** Across 4,626 forecasts, what the model called likely happened about as often as it said. That matters more than any single pick.
2. **The table at the halfway point is a weak guide.** Three in ten leaders on December 28 don't win the title, and more than a third of the teams in the bottom three get out.
3. **The model sees past the points total.** Bayern are fourth in the Bundesliga table and still 67% to win it. Lazio lead Serie A by five points and are second favorites behind Inter. Man United have 14 points, nearly the same as Coventry's 16, but a 20% chance of the bottom three against 67%.
4. **The bottom is harder to call than the top.** The title forecast ranks teams almost perfectly (AUC 0.99). The bottom three is lower at 0.93, because the clubs down there are close together.
5. **Unlikely things happen on schedule.** Sampdoria were 8th on December 28, 2010, had a 0.5% chance of the bottom three, and went down. Salernitana had a 97% chance in 2021-22 and survived.

## Limits

- The model only knows results. Injuries, January transfers and new managers are invisible to it.
- Teams level on points are split by goal difference. La Liga and Serie A look at head-to-head results first.
- Points deductions aren't included. Ligue 1's 2019-20 season stopped early, so it is left out of the backtest.
- "Bottom three" isn't always relegation. In the Bundesliga and Ligue 1, third from bottom usually goes to a playoff.
- I chose the 240-day half-life and the amount of shrinkage by judgment and didn't tune them on the backtest.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest matches.
