# Hawks Scoring Risk Attribution

**Question:** Which players and which kinds of shots make the Atlanta Hawks' scoring swing from night to night, and who is behind the worst nights?

A box score shows who scores the points. A risk team asks who the swings come from. This splits the volatility of the Hawks' scoring by player, by shot type and by factor, using the same math a risk desk uses to split portfolio VaR.

## Data

All 82 Hawks regular season games in 2025-26, plus 32 so far in 2026-27, from ESPN box scores via the `sportsdataverse-data` project on GitHub. The file has all 30 teams, so changing `TEAM` breaks down any of them.

## Method

- **Euler split:** a player's risk is the covariance of his points with the team's points, divided by the team's volatility. The pieces add up exactly to the total. A player who sits out counts as 0.
- **Shot split:** the same math on threes, twos and free throws
- **Factor view:** team points regressed on pace, shooting, shot mix, turnovers, offensive rebounds and free throws
- **Worst nights:** who is below his own average on the lowest-scoring 10% of games
- **Bootstrap:** 1,000 resamples of the season to see how reliable the shares are

## Results

The Hawks averaged 118.5 points with a volatility of 12.5. The 95% scoring VaR is 20.6 points, so about one night in 20 should land below 98.

| Player | Points a game | Share of points | Share of risk | Risk ÷ points |
|---|---|---|---|---|
| Nickeil Alexander-Walker | 20.8 | 16.7% | 8.0% | **0.48** |
| Jalen Johnson | 22.5 | 16.7% | **20.6%** | 1.24 |
| Onyeka Okongwu | 15.2 | 11.6% | 11.3% | 0.98 |
| Dyson Daniels | 11.9 | 9.3% | 9.6% | 1.03 |
| CJ McCollum (41 games) | 18.7 | 7.9% | 3.3% | 0.42 |
| Zaccharie Risacher | 9.6 | 6.6% | 6.2% | 0.94 |
| Everyone under 40 games | | 15.5% | 33.8% | 2.18 |

The other regulars are in `output/risk_contributions.csv`.

![players](output/points_vs_risk.png)

| Shot type | Share of points | Share of risk |
|---|---|---|
| Threes | 37.1% | **46.5%** |
| Twos | 48.9% | 40.8% |
| Free throws | 14.0% | 12.6% |

| Factor | Average | One unit is worth | Share of risk |
|---|---|---|---|
| Two-point % | 55.3 | 1.04 points | **39.3%** |
| Three-point % | 37.0 | 1.12 points | 28.5% |
| Pace (possessions) | 103.8 | 1.09 points | 23.6% |
| Free throws made | 16.6 | 0.44 points | 5.6% |

![shots](output/shot_split.png)

## What I found

1. **Johnson and Alexander-Walker score the same share of points, and Johnson carries more than twice the risk.** When Johnson has a big night the whole team does. Alexander-Walker's points come on good and bad nights alike, and on the worst nights he scored slightly above his average.
2. **A third of the shortfall on the worst nights is Johnson.** In the nine lowest-scoring games the Hawks averaged 95.9, and 33% of the missing points were his. Another third came from the players with fewer than 40 games.
3. **Threes are 37% of the points and 47% of the risk.** That is true around the league too: 34.5% of points and 44.7% of risk on average.
4. **Two-point shooting moves the total more than three-point shooting.** It explains 39% of the swings against 28%. The Hawks take more twos, so a cold night inside costs more.
5. **The Hawks are average.** Their volatility ranks 15th of 30. Memphis is the steadiest (10.4) and New York the wildest (14.2).
6. **2026-27 is running below the line.** The Hawks are down to 113.4 points a game, and 3 of 32 games fell under last season's VaR line, against 1.6 expected.

## Limits

- One season is a small sample. The 90% bootstrap range on Johnson's risk share is 3% to 36%, and on Alexander-Walker's it is -2% to 20%. The ranking is suggestive, not settled.
- The roster changed midseason. Players who arrived or left count as 0 for the games they weren't there, which inflates the "under 40 games" group.
- This measures scoring only. Defense isn't in it.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest games.
