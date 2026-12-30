# Power Rating Stability

**Question:** How much does a soccer power ranking move when the results change a little? And does a shrunken rating predict the rest of the season better than a plain one?

At the Emory AI Data Lab I ranked MARTA stations for Invest Atlanta under four different factor weightings, then checked which stations stayed near the top under all four. This project applies the same test to league tables. I change the inputs and check whether the answer holds.

## Setup

- **Leagues:** Premier League, La Liga, Bundesliga, Serie A and Ligue 1
- **Data:** 36,194 matches with shots on target, 2006-07 to 2025-26, via the `datasets/football-datasets` project on GitHub
- **Tuning:** seasons before 2014-15 set the shrinkage. Everything after is out of sample.

| Rating | How it works |
|---|---|
| points | Points per match, the league table |
| goalDiff | Goal difference per match |
| leastSquares | Goal margins solved for every team at once, so the schedule counts |
| ridge | Least squares shrunk toward zero |
| ridgeShots | The same ridge on shots on target, converted to goals |

## Test 1: resample the 2025-26 Premier League

I drew the season's 380 matches again with replacement 300 times and refit every rating.

| | points | goalDiff | leastSquares | ridge | ridgeShots |
|---|---|---|---|---|---|
| Average rank change | 2.35 | 2.49 | 2.38 | 2.37 | **1.97** |
| Same team on top | 63% | 48% | 52% | 51% | **66%** |
| Same top four | **32%** | 17% | 19% | 20% | 30% |
| Same bottom three | 27% | 43% | 47% | **48%** | 40% |

![ranks](output/rank_stability.png)

## Test 2: predict the rest of the season

21,587 matches, 2014-15 to 2025-26. I rated teams on the first part of each season, then predicted the goal margin of every remaining match.

| Rating | After 25%: RMSE | Realized ÷ predicted | After 50%: RMSE | Realized ÷ predicted | Winner picked (50%) |
|---|---|---|---|---|---|
| points | 1.775 | 0.55 | 1.710 | 0.70 | 68.0% |
| goalDiff | 1.770 | 0.55 | 1.696 | 0.71 | 68.3% |
| leastSquares | 1.758 | 0.57 | 1.687 | 0.74 | 68.5% |
| ridge | **1.676** | 1.09 | 1.671 | 1.21 | 69.0% |
| ridgeShots | 1.677 | **1.03** | **1.665** | **1.12** | **69.4%** |

![overstatement](output/overstatement.png)

## What I found

1. **An early table overstates the gap between teams by almost half.** After a quarter of the season, the real gap in later matches is 55% of what the table implies. By the halfway point it is 70%. The teams at the top got there partly by being good and partly by being lucky, and the luck doesn't carry over.
2. **Shrinkage fixes most of that.** Ridge brings the ratio to 1.09 and cuts the error more than any other change. It overcorrects at the halfway point (1.21), so the shrinkage should ease off faster than my tuning did.
3. **Solving for the schedule adds little.** Least squares barely beats goal difference. In a round-robin league everyone plays everyone, so schedules even out.
4. **Shots help, but not by much.** Shots on target gave the most stable ranking. Their edge in prediction at the halfway point is 1.7 standard errors, which is suggestive and not proof.
5. **Most of the table is a range, not a rank.** Bournemouth finished 6th on points, and 90% of resamples put them between 4th and 15th. Sunderland were 7th on points and 17th on shots, the widest gap in the league.

## Limits

- Ranks here break ties on points arbitrarily, not by goal difference, so they can differ from the official table by a place.
- Resampling treats a team as the same all season. It ignores injuries, transfers and new managers.
- Shots on target say nothing about shot quality. Expected goals would, but free data doesn't go back this far.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` to download the matches again.
