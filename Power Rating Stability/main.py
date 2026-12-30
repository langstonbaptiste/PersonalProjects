'''
Power Rating Stability
Langston Baptiste

Question: how much does a soccer power ranking move when the results change a little, and does a
shrunken rating predict the rest of the season better than a plain one?

This is the same test I ran on the MARTA station ranking for Invest Atlanta: change the inputs,
see if the answer holds.

Ratings
    points         points per match
    goalDiff       goal difference per match
    leastSquares   goal margins solved for every team at once, so the schedule counts (Massey)
    ridge          least squares shrunk toward zero
    ridgeShots     the same ridge on shots on target, converted to goals

Parts
    1. Bootstrap: resample the 2025-26 Premier League's matches 300 times, refit, measure how far ranks move
    2. Out of sample: rate teams on the first part of a season, predict margins in the rest, in five leagues

Data: Premier League, La Liga, Bundesliga, Serie A and Ligue 1 results with shots on target, 2006-07 to
2025-26, from the datasets/football-datasets project on GitHub. Set UPDATE_DATA = True to download them again.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/"
LEAGUES = {"Premier League": "premier-league", "La Liga": "la-liga", "Bundesliga": "bundesliga", "Serie A": "serie-a", "Ligue 1": "ligue-1"}
FIRST_SEASON = 2006               # seasons are named by the year they start
FIRST_TEST = 2014                 # earlier seasons set the shrinkage and the points-to-goals scale
LAST_SEASON = 2025
CUTOFFS = [0.25, 0.50]            # share of the season used to fit
LAMBDAS = [1, 2, 4, 6, 8, 12, 16, 24, 32]
BOOTSTRAP_RUNS = 300
SEED = 7
METHODS = ["points", "goalDiff", "leastSquares", "ridge", "ridgeShots"]
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "matches.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

PAPER = "#fbf7f0"
INK = "#22223b"
PLUM = "#9a348e"
FOREST = "#2d6a4f"
GOLD = "#e09f3e"
STONE = "#9a8c98"
COLORS = {"points": STONE, "goalDiff": GOLD, "leastSquares": "#577590", "ridge": FOREST, "ridgeShots": PLUM}


def getMatches():
    if UPDATE_DATA:
        parts = []
        for league, name in LEAGUES.items():
            for season in range(FIRST_SEASON, LAST_SEASON + 1):
                code = str(season)[2:] + str(season + 1)[2:]
                raw = pd.read_csv(DATA_URL + name + "/season-" + code + ".csv").dropna(subset=["FTHG", "FTAG", "HST", "AST"])
                parts.append(pd.DataFrame({"date": raw["Date"], "season": season, "league": league, "home": raw["HomeTeam"], "away": raw["AwayTeam"], "homeGoals": raw["FTHG"].astype(int), "awayGoals": raw["FTAG"].astype(int),
                                           "homeShots": raw["HST"].astype(int), "awayShots": raw["AST"].astype(int)}))
        pd.concat(parts).sort_values(["league", "date"]).to_csv(DATA_FILE, index=False)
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


def solveRatings(home, away, margin, teamCount, penalty):
    # margin = homeEdge + rating[home] - rating[away], with a penalty that pulls ratings toward zero
    n = len(margin)
    x = np.zeros((n, teamCount + 1))
    x[np.arange(n), home] = 1
    x[np.arange(n), away] = -1
    x[:, teamCount] = 1
    shrink = np.eye(teamCount + 1) * penalty
    shrink[teamCount, teamCount] = 0
    solution = np.linalg.solve(x.T @ x + shrink, x.T @ margin)
    return solution[:teamCount] - solution[:teamCount].mean(), solution[teamCount]


def rateTeams(home, away, goals, shots, teamCount, method, penalties, pointScale):
    margin = goals[:, 0] - goals[:, 1]
    homeEdge = margin.mean()
    if method in ["points", "goalDiff"]:
        if method == "points":
            homeValue = np.where(margin > 0, 3, np.where(margin == 0, 1, 0))
            awayValue = np.where(margin < 0, 3, np.where(margin == 0, 1, 0))
        else:
            homeValue, awayValue = margin, -margin
        total = np.bincount(home, homeValue, teamCount) + np.bincount(away, awayValue, teamCount)
        played = np.bincount(home, minlength=teamCount) + np.bincount(away, minlength=teamCount)
        average = total / np.maximum(played, 1)
        average = average - average.mean()
        return average * (pointScale if method == "points" else 1), homeEdge
    if method == "leastSquares":
        # a tiny penalty only so the matrix can be solved when a resample leaves teams unconnected
        return solveRatings(home, away, margin, teamCount, 1e-6)
    if method == "ridge":
        return solveRatings(home, away, margin, teamCount, penalties["ridge"])
    shotMargin = shots[:, 0] - shots[:, 1]
    # goals per shot on target, from the same matches
    goalsPerShot = goals.sum() / shots.sum()
    ratings, edge = solveRatings(home, away, shotMargin * goalsPerShot, teamCount, penalties["ridgeShots"])
    return ratings, homeEdge


def seasonArrays(season):
    teams = sorted(set(season["home"]) | set(season["away"]))
    index = {team: i for i, team in enumerate(teams)}
    return teams, season["home"].map(index).to_numpy(), season["away"].map(index).to_numpy(), season[["homeGoals", "awayGoals"]].to_numpy(), season[["homeShots", "awayShots"]].to_numpy()


def predictRest(matches, method, cutoff, penalties, pointScale):
    # rate on the first part of every league-season, predict the margins in the rest
    parts = []
    for key, season in matches.groupby(["league", "season"]):
        season = season.sort_values("date", kind="stable")
        teams, home, away, goals, shots = seasonArrays(season)
        split = int(len(season) * cutoff)
        ratings, homeEdge = rateTeams(home[:split], away[:split], goals[:split], shots[:split], len(teams), method, penalties, pointScale)
        strength = ratings[home[split:]] - ratings[away[split:]]
        parts.append(pd.DataFrame({"league": key[0], "season": key[1], "strength": strength, "predicted": homeEdge + strength, "actual": goals[split:, 0] - goals[split:, 1]}))
    return pd.concat(parts)


def tuneMethods(early, cutoff):
    # pick the shrinkage and the points-to-goals scale on seasons before the test starts
    penalties = {}
    for method in ["ridge", "ridgeShots"]:
        errors = {}
        for penalty in LAMBDAS:
            result = predictRest(early, method, cutoff, {method: penalty}, 1)
            errors[penalty] = ((result["actual"] - result["predicted"]) ** 2).mean()
        penalties[method] = min(errors, key=errors.get)
    # the scale that turns a season's points per match into its goal difference per match
    pointValues = []
    goalValues = []
    for key, season in early.groupby(["league", "season"]):
        teams, home, away, goals, shots = seasonArrays(season)
        pointValues.append(rateTeams(home, away, goals, shots, len(teams), "points", penalties, 1)[0])
        goalValues.append(rateTeams(home, away, goals, shots, len(teams), "goalDiff", penalties, 1)[0])
    pointValues = np.concatenate(pointValues)
    goalValues = np.concatenate(goalValues)
    return penalties, (pointValues @ goalValues) / (pointValues @ pointValues)


def ranksOf(ratings):
    return (-ratings).argsort().argsort() + 1


def bootstrapRanks(season, penalties, pointScale):
    rng = np.random.default_rng(SEED)
    teams, home, away, goals, shots = seasonArrays(season)
    base = {m: ranksOf(rateTeams(home, away, goals, shots, len(teams), m, penalties, pointScale)[0]) for m in METHODS}
    draws = {m: [] for m in METHODS}
    for run in range(BOOTSTRAP_RUNS):
        rows = rng.integers(0, len(season), len(season))
        for method in METHODS:
            draws[method].append(ranksOf(rateTeams(home[rows], away[rows], goals[rows], shots[rows], len(teams), method, penalties, pointScale)[0]))
    return teams, base, {m: np.array(d) for m, d in draws.items()}


def stabilityTable(teams, base, draws):
    rows = []
    for method in METHODS:
        change = np.abs(draws[method] - base[method])
        top4 = np.array([set(np.where(run <= 4)[0]) == set(np.where(base[method] <= 4)[0]) for run in draws[method]])
        bottom3 = np.array([set(np.where(run > len(teams) - 3)[0]) == set(np.where(base[method] > len(teams) - 3)[0]) for run in draws[method]])
        champion = draws[method][:, base[method].argmin()] == 1
        rows.append({"method": method, "avgRankChange": round(change.mean(), 2), "sameTopTeam": round(champion.mean() * 100), "sameTop4": round(top4.mean() * 100), "sameBottom3": round(bottom3.mean() * 100)})
    return pd.DataFrame(rows).set_index("method")


def scoreMethods(test, cutoff, penalties, pointScale):
    rows = []
    errors = {}
    for method in METHODS:
        result = predictRest(test, method, cutoff, penalties, pointScale)
        errors[method] = (result["actual"] - result["predicted"]) ** 2
        # slope of actual on predicted strength: 1 means honest, below 1 means the rating overstates gaps between teams
        slope = np.polyfit(result["strength"], result["actual"], 1)[0]
        decided = result[result["actual"] != 0]
        rows.append({"method": method, "rmse": round(np.sqrt(errors[method].mean()), 4), "correlation": round(result["strength"].corr(result["actual"]), 3), "realizedToPredicted": round(slope, 2),
                     "pickedWinner": round((np.sign(decided["predicted"]) == np.sign(decided["actual"])).mean() * 100, 1)})
    return pd.DataFrame(rows).set_index("method"), errors


def plotRanks(teams, base, draws):
    setChartStyle()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True)
    order = np.argsort(base["points"])
    for ax, method, title in [(axes[0], "points", "Points per match (the league table)"), (axes[1], "ridgeShots", "Ridge on shots on target")]:
        low = np.quantile(draws[method], 0.05, axis=0)[order]
        high = np.quantile(draws[method], 0.95, axis=0)[order]
        y = np.arange(len(teams))
        ax.hlines(y, low, high, color=COLORS[method], linewidth=5, alpha=0.45)
        ax.scatter(base[method][order], y, color=COLORS[method], s=34, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([teams[i] for i in order])
        ax.set_xlabel("Rank (dot = actual season, bar = 90% of resamples)")
        ax.set_title(title)
        ax.set_xticks([1, 5, 10, 15, 20])
    axes[0].invert_yaxis()
    saveChart(fig, "rank_stability.png")


def plotSlope(tables):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(METHODS))
    for offset, (cutoff, table), shade in zip([-0.2, 0.2], tables.items(), [0.5, 1.0]):
        bars = ax.bar(x + offset, table["realizedToPredicted"], width=0.38, color=[COLORS[m] for m in METHODS], alpha=shade)
        for bar, value in zip(bars, table["realizedToPredicted"]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, format(value, ".2f"), ha="center", fontsize=9)
    ax.axhline(1, color=INK, linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS)
    ax.set_ylabel("Actual gap / predicted gap")
    ax.set_title("Below 1 means the rating overstates its teams (light = 25% of season, dark = 50%)")
    saveChart(fig, "overstatement.png")


def main():
    matches = getMatches()
    early = matches[matches["season"] < FIRST_TEST]
    test = matches[matches["season"] >= FIRST_TEST]
    print("Matches: " + str(len(matches)) + ", tuning on " + str(len(early)) + ", testing on " + str(len(test)) + " (2014-15 to 2025-26)")

    tuned = {cutoff: tuneMethods(early, cutoff) for cutoff in CUTOFFS}
    for cutoff in CUTOFFS:
        print("Shrinkage picked at " + str(int(cutoff * 100)) + "% of a season: " + str(tuned[cutoff][0]))
    penalties, pointScale = tuned[0.50]

    league = matches[(matches["league"] == "Premier League") & (matches["season"] == LAST_SEASON)]
    teams, base, draws = bootstrapRanks(league, penalties, pointScale)
    stability = stabilityTable(teams, base, draws)
    print()
    print("Bootstrap, Premier League 2025-26:")
    print(stability.to_string())
    ranks = pd.DataFrame(base, index=teams)
    for method in ["points", "ridgeShots"]:
        ranks[method + "Low"] = np.quantile(draws[method], 0.05, axis=0).round(0).astype(int)
        ranks[method + "High"] = np.quantile(draws[method], 0.95, axis=0).round(0).astype(int)
    ranks = ranks.sort_values("points")
    print()
    print(ranks.to_string())

    tables = {}
    for cutoff in CUTOFFS:
        tables[cutoff], errors = scoreMethods(test, cutoff, *tuned[cutoff])
        print()
        print("Rate on the first " + str(int(cutoff * 100)) + "% of a season, predict the rest:")
        print(tables[cutoff].to_string())
        gap = errors["ridge"].reset_index(drop=True) - errors["ridgeShots"].reset_index(drop=True)
        print("Squared error saved by shots over goals: " + str(round(gap.mean(), 4)) + ", standard error " + str(round(gap.std() / np.sqrt(len(gap)), 4)))
        tables[cutoff].to_csv(os.path.join(OUTPUT_FOLDER, "out_of_sample_" + str(int(cutoff * 100)) + ".csv"))

    stability.to_csv(os.path.join(OUTPUT_FOLDER, "stability.csv"))
    ranks.to_csv(os.path.join(OUTPUT_FOLDER, "premier_league_ranks.csv"))
    plotRanks(teams, base, draws)
    plotSlope(tables)


if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    main()
