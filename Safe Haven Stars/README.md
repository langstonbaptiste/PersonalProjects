# Safe Haven Stars

**Question:** Some assets are called safe havens because they hold up when everything else falls. When the rest of an NBA team can't make a shot, which stars still produce, and what is it worth to give them more shots?

The "market" is the teammates' true shooting percentage in a game against their season average. The "asset" is the star's own scoring in the same game.

**Stars:** Curry, LeBron, Durant, Jokic, Giannis, Doncic, Gilgeous-Alexander (SGA), Harden and Trae Young. Every regular season game with 20+ minutes from Oct 2003 to Dec 29, 2026 (8,403 games), from ESPN box scores via the `sportsdataverse-data` project on GitHub.

## Method

1. **Stress nights:** each star's teammates' worst 5% of shooting games. On those nights the teammates shoot 13.5 points of true shooting below average.
2. **Correlation in normal and stress games**, with the Forbes-Rigobon correction
3. **First half of each career against the second half**
4. **A hedge test:** move 10% of the teammates' shots to the star

## Results

| Star | Stress games | Points vs his average | 90% range | Extra shots | True shooting vs his average |
|---|---|---|---|---|---|
| Curry | 54 | **+3.1** | 0.9 to 5.2 | +2.2 | +0.5 |
| Jokic | 40 | +3.0 | 0.8 to 5.4 | +1.9 | **+1.4** |
| Giannis | 45 | +2.4 | 0.3 to 4.6 | +1.9 | +0.2 |
| Durant | 61 | +1.8 | 0.2 to 3.4 | +1.5 | -0.1 |
| Harden | 61 | +1.4 | -0.7 to 3.5 | +1.1 | +0.2 |
| Doncic | 27 | +0.9 | -2.3 to 4.1 | +1.2 | -1.0 |
| LeBron | 83 | +0.9 | -0.4 to 2.2 | +0.8 | -0.3 |
| Trae | 26 | +0.4 | -2.8 to 3.9 | +0.4 | -0.1 |
| SGA | 28 | -0.5 | -3.0 to 2.0 | +0.7 | -3.1 |

![stress](output/stress_night_points.png)

### Hedge test: 10% of teammates' shots moved to the star

| Star | Points gained per game | Worst 5% of team nights, before | After | True shooting he can lose before it stops paying |
|---|---|---|---|---|
| Jokic | **+1.11** | 87.1 | 87.2 | 7.0 |
| Durant | +1.00 | 83.2 | 82.8 | 6.8 |
| Curry | +0.79 | 86.2 | 85.7 | 5.2 |
| SGA | +0.65 | 88.4 | 87.8 | 4.2 |
| Giannis | +0.60 | 81.7 | 82.1 | 3.9 |
| Harden | +0.58 | 85.1 | 84.8 | 3.8 |
| LeBron | +0.49 | 79.8 | 79.0 | 3.5 |
| Doncic | -0.03 | 90.0 | 89.3 | -0.2 |
| Trae | -0.09 | 91.5 | 90.1 | -0.6 |

## What I found

1. **Stars are safe havens by volume, not by accuracy.** Across all nine, stress nights bring 1.6 more points from 1.3 more shots, with true shooting unchanged (-0.1). They don't get hotter when teammates go cold. They shoot more.
2. **A star's accuracy has almost nothing to do with his teammates'.** The correlation across all games is 0.03. For a hedge, zero correlation is good: his shooting doesn't collapse with everyone else's.
3. **Curry, Jokic, Giannis and Durant clear zero.** Their 90% ranges sit above it. For the other five, the sample can't separate a small effect from none.
4. **Moving shots to the star raises the average but not the floor.** Seven of nine teams score more, yet the worst 5% of nights barely changes and gets slightly worse for seven of them. Concentrating shots in one player adds risk that cancels the gain on bad nights.
5. **The points pattern carried over between career halves, and accuracy didn't.** Players who scored more on bad team nights early in their careers tended to do it later (correlation 0.68). Extra accuracy didn't repeat (-0.34), which is what luck looks like.

![buckets](output/by_teammate_shooting.png)

## Limits

- Nine stars I chose, all of them great. This isn't a sample of NBA players.
- Cause can run both ways. Teammates may shoot badly because the star is dominating the ball or because the defense is excellent.
- The hedge test assumes the extra shots go in at that night's rate. Harder shots would go in less often, and the last column shows how much room there is.
- Each correlation on stress nights rests on 26 to 83 games, so I don't read much into any single one.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest games.
