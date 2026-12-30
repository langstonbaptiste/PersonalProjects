# Empty Stadiums

**Question:** How much of home advantage is the crowd? In 2020 and 2021 the top five soccer leagues played more than a year of matches with almost no fans, which is as close to an experiment as sports gets.

## Data

38,453 matches from the Premier League, La Liga, Bundesliga, Serie A and Ligue 1, 2005-06 to Dec 27, 2026, via the `datasets/football-datasets` project on GitHub. The comparison uses 2016-17 onward.

| Period | Dates | Matches |
|---|---|---|
| Before | 2016-17 to March 2020 | 6,794 |
| Empty | The 2020 restart to the end of 2020-21 | 2,234 |
| After | 2021-22 to 2026-27 | 9,661 |

## Results

| | Before | Empty | After |
|---|---|---|---|
| Home wins | 46.0% | **40.2%** | 43.6% |
| Away wins | 29.5% | **34.7%** | 31.1% |

### Home team minus away team, per match

| | Before | Empty | After | Change when empty | 90% range |
|---|---|---|---|---|---|
| Points | 0.49 | **0.16** | 0.38 | -0.26 | -0.36 to -0.17 |
| Goals | 0.36 | 0.16 | 0.29 | -0.16 | -0.23 to -0.09 |
| Shots on target | 0.93 | 0.55 | 0.87 | -0.35 | -0.49 to -0.21 |
| Corners | 1.07 | 0.50 | 1.02 | -0.54 | -0.70 to -0.37 |
| Fouls | -0.33 | **+0.20** | -0.29 | +0.51 | 0.31 to 0.71 |
| Yellow cards | -0.26 | **-0.01** | -0.26 | +0.25 | 0.18 to 0.31 |

![stats](output/home_edge_by_stat.png)

### The same fixture against itself

Comparing each pairing with itself (Liverpool hosting Everton empty against Liverpool hosting Everton full) cancels out who is strong and who is weak. Across 1,866 fixtures the home side lost 0.30 points of edge (standard error 0.06), and every other stat moved by about the same amount as in the table above.

## What I found

1. **Without fans, most of home advantage was gone.** The home edge fell from 0.49 points a match to 0.16. It came back to 0.38 when the fans did.
2. **Referees changed too.** With a crowd, away teams get about 0.26 more yellow cards a match. In empty stadiums that gap was zero, and it returned to exactly 0.26 afterward. Some of the extra cards could come from how teams play, but home teams also fouled more than visitors for the only time in the data.
3. **What survived is small.** About a third of the edge remained with nobody watching. That is the most that travel, familiarity with the pitch and routine could explain.
4. **Home advantage was already shrinking.** It was 0.60 points a match in the late 2000s and 0.37 over the last five full seasons. The trend with fans is -0.13 per decade. It pointed to 0.43 for 2020-21, and the real number was 0.16.
5. **It wasn't the same everywhere.** In the Premier League and Ligue 1 the points edge fell to about zero. In La Liga it only fell from 0.56 to 0.34.

![seasons](output/home_edge_by_season.png)

## Limits

- "Empty" isn't exact. Some grounds let in small crowds in autumn 2020 and spring 2021, which would make the true effect a little bigger than I measured.
- The pandemic changed other things at the same time: packed schedules, five substitutes, players out with COVID. The return to normal afterward suggests fans were the main cause, but it doesn't prove it.
- Ligue 1 ended its 2019-20 season early, so it only has the 2020-21 season in the empty period.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest matches.
