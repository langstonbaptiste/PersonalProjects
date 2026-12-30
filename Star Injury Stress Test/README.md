# Star Injury Stress Test

**Question:** A team built around one star is short an injury. How much does a deep roster protect it when the star goes down, and what does that protection cost while everyone is healthy?

It is the same trade as buying protection on a portfolio. Depth costs something every night and pays off only in the bad scenario.

## Method

1. For all 718 team-seasons from 2002-03 to 2025-26, the star is the regular with the highest average Game Score (John Hollinger's one-number box score summary).
2. I compared the team's margin with and without him, adjusted for opponent and home court. 363 team-seasons have a usable absence.
3. **Star share** measures how top-heavy a team is: the star's part of the team's total Game Score.
4. The stress test replays the 13 best stars who missed 25 or more games. I set that rule first so I couldn't pick the cases.

Data: ESPN box scores via the `sportsdataverse-data` project on GitHub.

## Results

### Three kinds of roster

| Roster | Star share | Margin with star (all teams) | Teams that lost him: with | Without | Drop |
|---|---|---|---|---|---|
| Deep | 17.9% | -1.1 | -2.5 | -4.1 | 1.6 |
| Middle | 21.0% | +0.8 | +0.2 | -3.5 | 3.7 |
| Top-heavy | 25.5% | **+1.8** | +0.7 | -3.7 | **4.4** |

### The 13 replays

| Star | Season | Missed | With | Without | Drop | Wins lost |
|---|---|---|---|---|---|---|
| Joel Embiid, PHI | 2023-24 | 43 | +8.4 | -2.8 | 11.2 | **13.5** |
| Anthony Davis, NO | 2018-19 | 26 | +0.5 | -4.8 | 5.3 | 4.0 |
| LeBron James, LAL | 2021-22 | 26 | -2.5 | -4.3 | 1.8 | 1.3 |
| Giannis Antetokounmpo, MIL | 2025-26 | 46 | -2.6 | -8.8 | 6.2 | 7.7 |
| Kevin Durant, BKN | 2021-22 | 27 | +4.4 | -6.4 | 10.8 | 8.3 |
| Anthony Davis, LAL | 2022-23 | 26 | +1.9 | -2.7 | 4.6 | 3.5 |
| Stephen Curry, GS | 2022-23 | 26 | +3.3 | -1.7 | 5.0 | 3.8 |
| LeBron James, LAL | 2018-19 | 27 | -0.2 | -3.8 | 3.6 | 2.8 |
| Karl-Anthony Towns, MIN | 2019-20 | 29 | -3.2 | -5.1 | 1.9 | 1.5 |
| Dwyane Wade, MIA | 2006-07 | 31 | -1.3 | -1.7 | 0.4 | 0.3 |
| Stephen Curry, GS | 2017-18 | 31 | +10.2 | -1.6 | 11.8 | 10.0 |
| Zion Williamson, NO | 2022-23 | 53 | +4.0 | +0.4 | 3.7 | 5.6 |
| Donovan Mitchell, CLE | 2023-24 | 27 | +4.6 | -3.3 | 7.9 | 6.2 |

![replay](output/injury_replay.png)

## What I found

1. **Without the star, every kind of team lands in the same place.** Deep, middle and top-heavy rosters all fall to about 3.5 to 4 points below average. Depth makes the fall shorter, but it doesn't raise the floor.
2. **The star is worth having anyway.** Top-heavy teams are 2.9 points a night better than deep ones when the star plays. That is the cost of depth: a smaller drop, from a lower starting point.
3. **Star share sets the size of the drop.** Each extra 1% of share costs 0.42 more points a night when he is out (standard error 0.06).
4. **The size of the star decides whether a season survives.** For a team that is +3 a night, losing a 28% star for half a season costs about 7 wins. Losing a 16% star costs about 1.
5. **This season's most exposed teams** by share are San Antonio (Wembanyama, 28.3%), the Lakers (Doncic, 27.4%) and Dallas (Flagg, 26.0%). The Hawks rank 24th of 30. Jalen Johnson is 17.1% of their production, and a 41-game absence would cost about 1.7 wins.

![grid](output/stress_grid.png)

## Limits

- Box scores don't say why a player was out. Absences include rest, suspensions and stars shut down late in lost seasons, which makes some drops look bigger.
- Top-heavy teams have better stars, so the comparison mixes roster design with talent. It doesn't prove that spreading the same money around would do worse.
- Game Score mostly measures offense.

## Run it

```
pip install -r requirements.txt
python main.py
```

Set `UPDATE_DATA = True` at the top of `main.py` to download the latest games.
