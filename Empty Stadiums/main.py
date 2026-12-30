'''
Empty Stadiums
Langston Baptiste

Question: how much of home advantage is the crowd? In 2020 and 2021 the top five soccer leagues played
more than a year of matches with almost no fans, which is as close to an experiment as sports gets.

Periods
    before   2016-17 until play stopped in March 2020
    empty    from the restart in May and June 2020 to the end of 2020-21
    after    2021-22 to 2026-27

Tests
    1. Home edge in points, goals, shots, corners, fouls and cards in each period
    2. The same fixtures compared with themselves: Liverpool vs Everton empty against Liverpool vs Everton full
    3. League by league
    4. Was home advantage already falling before the stadiums emptied?

Data: the datasets/football-datasets project on GitHub. Set UPDATE_DATA = True to download the latest matches.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/"
LEAGUES = {"Premier League": "premier-league", "La Liga": "la-liga", "Bundesliga": "bundesliga", "Serie A": "serie-a", "Ligue 1": "ligue-1"}
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "matches.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
FIRST_SEASON = 2005               # seasons are named by the year they start
LAST_SEASON = 2026
COMPARE_START = 2016
EMPTY_START = "2020-05-01"
EMPTY_END = "2021-06-30"
BOOTSTRAPS = 2000
SEED = 12
STATS = {"points": "Points", "goals": "Goals", "shots": "Shots on target", "corners": "Corners", "fouls": "Fouls", "yellows": "Yellow cards"}

PAPER = "#f1faee"
INK = "#1d3557"
RED = "#e63946"
MID = "#457b9d"
ICE = "#a8dadc"


def getMatches():
    if UPDATE_DATA:
        parts = []
        for league, name in LEAGUES.items():
            for season in range(FIRST_SEASON, LAST_SEASON + 1):
                code = str(season)[2:] + str(season + 1)[2:]
                raw = pd.read_csv(DATA_URL + name + "/season-" + code + ".csv").dropna(subset=["FTHG", "FTAG", "HST", "AST"])
                parts.append(pd.DataFrame({"date": raw["Date"], "season": season, "league": league, "home": raw["HomeTeam"], "away": raw["AwayTeam"], "homeGoals": raw["FTHG"].astype(int), "awayGoals": raw["FTAG"].astype(int),
                                           "homeShots": raw["HST"], "awayShots": raw["AST"], "homeCorners": raw["HC"], "awayCorners": raw["AC"], "homeFouls": raw["HF"], "awayFouls": raw["AF"], "homeYellows": raw["HY"], "awayYellows": raw["AY"]}))
        pd.concat(parts).sort_values(["date", "league", "home"]).to_csv(DATA_FILE, index=False)
    return pd.read_csv(DATA_FILE, parse_dates=["date"])


def setChartStyle():
    plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold", "legend.frameon": False})


def saveChart(fig, fileName):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def addEdges(matches):
    margin = matches["homeGoals"] - matches["awayGoals"]
    matches["pointsEdge"] = np.where(margin > 0, 3, np.where(margin == 0, 0, -3))
    for stat, homeName, awayName in [("goals", "homeGoals", "awayGoals"), ("shots", "homeShots", "awayShots"), ("corners", "homeCorners", "awayCorners"), ("fouls", "homeFouls", "awayFouls"), ("yellows", "homeYellows", "awayYellows")]:
        matches[stat + "Edge"] = matches[homeName] - matches[awayName]
    matches["homeWin"] = (margin > 0) * 100
    matches["awayWin"] = (margin < 0) * 100
    matches["period"] = np.where(matches["date"] < EMPTY_START, "before", np.where(matches["date"] <= EMPTY_END, "empty", "after"))
    return matches


def bootstrapGap(a, b, rng):
    # 90% range for the difference in averages
    a = a.dropna().to_numpy()
    b = b.dropna().to_numpy()
    draws = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for run in range(BOOTSTRAPS)]
    return np.quantile(draws, 0.05), np.quantile(draws, 0.95)


def periodTable(recent):
    rng = np.random.default_rng(SEED)
    before = recent[recent["period"] == "before"]
    empty = recent[recent["period"] == "empty"]
    after = recent[recent["period"] == "after"]
    rows = []
    for stat, label in STATS.items():
        column = stat + "Edge"
        full = pd.concat([before[column], after[column]])
        low, high = bootstrapGap(empty[column], full, rng)
        rows.append({"stat": label, "before": round(before[column].mean(), 2), "empty": round(empty[column].mean(), 2), "after": round(after[column].mean(), 2),
                     "changeWhenEmpty": round(empty[column].mean() - full.mean(), 2), "low90": round(low, 2), "high90": round(high, 2)})
    return pd.DataFrame(rows).set_index("stat")


def sameFixture(recent):
    # each home team and opponent pair is its own control, so strong and weak teams cancel out
    rows = []
    for stat, label in STATS.items():
        column = stat + "Edge"
        wide = recent.assign(crowd=np.where(recent["period"] == "empty", "empty", "full")).groupby(["league", "home", "away", "crowd"])[column].mean().unstack()
        gap = (wide["empty"] - wide["full"]).dropna()
        rows.append({"stat": label, "fixtures": len(gap), "change": round(gap.mean(), 2), "standardError": round(gap.std() / np.sqrt(len(gap)), 2)})
    return pd.DataFrame(rows).set_index("stat")


def leagueTable(recent):
    wins = recent.groupby(["league", "period"])["homeWin"].mean().unstack()[["before", "empty", "after"]]
    points = recent.groupby(["league", "period"])["pointsEdge"].mean().unstack()[["before", "empty", "after"]]
    return wins.round(1).join(points.round(2), lsuffix="HomeWins", rsuffix="PointsEdge")


def plotSeasons(matches):
    setChartStyle()
    # split 2019-20 into the part with fans and the part without
    label = matches["season"].astype(float) + np.where((matches["season"] == 2019) & (matches["period"] == "empty"), 0.5, 0)
    bySeason = matches.groupby(label)["pointsEdge"].mean()
    colors = [RED if s in [2019.5, 2020.0] else MID for s in bySeason.index]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.bar(range(len(bySeason)), bySeason, color=colors)
    ax.set_xticks(range(len(bySeason)))
    ax.set_xticklabels(["restart\n2020" if s == 2019.5 else str(int(s))[2:] + "-" + str(int(s) + 1)[2:] for s in bySeason.index], fontsize=9)
    ax.set_ylabel("Home points minus away points, per match")
    ax.set_title("Home edge by season, five leagues (red = almost no fans)")
    saveChart(fig, "home_edge_by_season.png")
    return bySeason


def plotStats(table):
    setChartStyle()
    fig, axes = plt.subplots(1, len(table), figsize=(13, 3.6))
    for ax, (stat, row) in zip(axes, table.iterrows()):
        ax.bar(["before", "empty", "after"], [row["before"], row["empty"], row["after"]], color=[MID, RED, MID])
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_title(stat, fontsize=10)
    axes[0].set_ylabel("Home minus away, per match")
    saveChart(fig, "home_edge_by_stat.png")


def main():
    matches = addEdges(getMatches())
    recent = matches[matches["season"] >= COMPARE_START]
    counts = recent["period"].value_counts()
    print("Matches: " + str(len(matches)) + " since 2005-06. Compared: " + str(counts["before"]) + " before, " + str(counts["empty"]) + " empty, " + str(counts["after"]) + " after (through " + str(matches["date"].max().date()) + ")")
    results = recent.groupby("period")[["homeWin", "awayWin"]].mean().loc[["before", "empty", "after"]].round(1)
    print()
    print(results.to_string())
    table = periodTable(recent)
    print()
    print("Home minus away, per match:")
    print(table.to_string())
    table.to_csv(os.path.join(OUTPUT_FOLDER, "periods.csv"))
    fixtures = sameFixture(recent)
    print()
    print("Same fixture, empty minus full:")
    print(fixtures.to_string())
    fixtures.to_csv(os.path.join(OUTPUT_FOLDER, "same_fixture.csv"))
    leagues = leagueTable(recent)
    print()
    print(leagues.to_string())
    leagues.to_csv(os.path.join(OUTPUT_FOLDER, "by_league.csv"))

    bySeason = plotSeasons(matches)
    # trend with fans only
    withFans = bySeason[[s for s in bySeason.index if s not in [2019.5, 2020.0]]]
    slope, intercept = np.polyfit(withFans.index, withFans, 1)
    line = slope * 2020 + intercept
    print()
    print("Trend with fans: " + str(round(slope * 10, 3)) + " points per decade. The trend line gives " + str(round(line, 2)) + " for 2020-21, the actual season was " + str(round(bySeason[2020.0], 2)))
    print("Home edge in 2005-06 to 2009-10: " + str(round(withFans.loc[2005:2009].mean(), 2)) + ", last five full seasons: " + str(round(withFans.loc[2021:2025].mean(), 2)) + ", 2026-27 so far: " + str(round(withFans.loc[2026], 2)))
    plotStats(table)


if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    main()
