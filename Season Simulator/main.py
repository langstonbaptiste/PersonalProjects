'''
Season Simulator
Langston Baptiste

Question: with the 2026-27 season about half done, what are the real odds of winning the title,
finishing top four or finishing in the bottom three, in each of the top five leagues? And when this
model says 30%, does it happen 30% of the time?

Finishing in the bottom three works like a default: rare for most clubs, close to certain for a few,
and expensive. So the model is graded the way a bank grades default probabilities.

Steps
    1. Rate every team's attack and defense with a Poisson goals model on the last two seasons, recent
       matches counting more, shrunk toward average
    2. Play the remaining fixtures 20,000 times
    3. Backtest: stand on Dec 28 of each season from 2010-11, forecast the finish, compare with what happened
    4. Forecast 2026-27

Data: the datasets/football-datasets project on GitHub. Set UPDATE_DATA = True to download the latest matches.
'''

import os
import numpy as np
import pandas as pd
from scipy import optimize
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/"
LEAGUES = {"Premier League": "premier-league", "La Liga": "la-liga", "Bundesliga": "bundesliga", "Serie A": "serie-a", "Ligue 1": "ligue-1"}
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "matches.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
FIRST_SEASON = 2008               # seasons are named by the year they start
LAST_SEASON = 2026
FIRST_TEST = 2010
CUTOFF = "-12-28"
HALF_LIFE_DAYS = 240              # a match 240 days old counts half
SHRINK = 6.0                      # pulls attack and defense ratings toward average
RATING_NOISE = 0.10               # ASSUMPTION: how far a team's true level can drift from its rating
SIMULATIONS = 20000
BACKTEST_SIMULATIONS = 5000
SEED = 14
EVENTS = {"title": "Title", "topFour": "Top four", "bottomThree": "Bottom three"}

PAPER = "#fbf7f0"
INK = "#22223b"
PLUM = "#9a348e"
FOREST = "#2d6a4f"
GOLD = "#e09f3e"
STONE = "#9a8c98"


def getMatches():
    if UPDATE_DATA:
        parts = []
        for league, name in LEAGUES.items():
            for season in range(FIRST_SEASON, LAST_SEASON + 1):
                code = str(season)[2:] + str(season + 1)[2:]
                raw = pd.read_csv(DATA_URL + name + "/season-" + code + ".csv").dropna(subset=["FTHG", "FTAG"])
                parts.append(pd.DataFrame({"date": raw["Date"], "season": season, "league": league, "home": raw["HomeTeam"], "away": raw["AwayTeam"], "homeGoals": raw["FTHG"].astype(int), "awayGoals": raw["FTAG"].astype(int)}))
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


def fitGoals(history, teams, asOf):
    # log goals = base + homeEdge + attack of one side - defense of the other
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    home = history["home"].map(index).to_numpy()
    away = history["away"].map(index).to_numpy()
    homeGoals = history["homeGoals"].to_numpy()
    awayGoals = history["awayGoals"].to_numpy()
    weights = 0.5 ** ((asOf - history["date"]).dt.days.to_numpy() / HALF_LIFE_DAYS)

    def loss(params):
        base, edge = params[0], params[1]
        attack, defense = params[2:2 + n], params[2 + n:]
        homeLog = base + edge + attack[home] - defense[away]
        awayLog = base + attack[away] - defense[home]
        homeMiss = weights * (np.exp(homeLog) - homeGoals)
        awayMiss = weights * (np.exp(awayLog) - awayGoals)
        value = np.sum(weights * (np.exp(homeLog) - homeGoals * homeLog + np.exp(awayLog) - awayGoals * awayLog)) + SHRINK * (attack @ attack + defense @ defense)
        slope = np.concatenate([[homeMiss.sum() + awayMiss.sum(), homeMiss.sum()],
                                np.bincount(home, homeMiss, n) + np.bincount(away, awayMiss, n) + 2 * SHRINK * attack,
                                -np.bincount(away, homeMiss, n) - np.bincount(home, awayMiss, n) + 2 * SHRINK * defense])
        return value, slope

    result = optimize.minimize(loss, np.zeros(2 + 2 * n), jac=True, method="L-BFGS-B")
    return result.x[0], result.x[1], result.x[2:2 + n], result.x[2 + n:]


def currentTable(played, teams):
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    home = played["home"].map(index).to_numpy()
    away = played["away"].map(index).to_numpy()
    margin = (played["homeGoals"] - played["awayGoals"]).to_numpy()
    points = np.bincount(home, np.where(margin > 0, 3, np.where(margin == 0, 1, 0)), n) + np.bincount(away, np.where(margin < 0, 3, np.where(margin == 0, 1, 0)), n)
    difference = np.bincount(home, margin, n) - np.bincount(away, margin, n)
    games = np.bincount(home, minlength=n) + np.bincount(away, minlength=n)
    return points, difference, games


def forecastSeason(matches, league, season, asOf, simulations):
    leagueMatches = matches[matches["league"] == league]
    thisSeason = leagueMatches[leagueMatches["season"] == season]
    played = thisSeason[thisSeason["date"] < asOf]
    teams = sorted(set(thisSeason["home"]) | set(thisSeason["away"]))
    # last season's matches still help, including those against clubs that have since gone down
    history = leagueMatches[(leagueMatches["date"] < asOf) & (leagueMatches["season"] >= season - 2)]
    allTeams = teams + sorted((set(history["home"]) | set(history["away"])) - set(teams))
    base, edge, attack, defense = fitGoals(history, allTeams, asOf)
    n = len(teams)
    # every pair plays home and away, so what is missing is the fixture list
    done = set(zip(played["home"], played["away"]))
    left = [(i, j) for i in range(n) for j in range(n) if i != j and (teams[i], teams[j]) not in done]
    points, difference, games = currentTable(played, teams)
    rng = np.random.default_rng(SEED)
    simPoints = np.tile(points.astype(float), (simulations, 1))
    simDifference = np.tile(difference.astype(float), (simulations, 1))
    # each simulated season draws its own version of how good every team really is
    simAttack = attack[:n] + RATING_NOISE * rng.standard_normal((simulations, n))
    simDefense = defense[:n] + RATING_NOISE * rng.standard_normal((simulations, n))
    for i, j in left:
        homeGoals = rng.poisson(np.exp(base + edge + simAttack[:, i] - simDefense[:, j]))
        awayGoals = rng.poisson(np.exp(base + simAttack[:, j] - simDefense[:, i]))
        margin = homeGoals - awayGoals
        simPoints[:, i] += np.where(margin > 0, 3, np.where(margin == 0, 1, 0))
        simPoints[:, j] += np.where(margin < 0, 3, np.where(margin == 0, 1, 0))
        simDifference[:, i] += margin
        simDifference[:, j] -= margin
    # points first, then goal difference, then a coin flip
    order = simPoints * 1000 + simDifference + rng.random((simulations, n)) * 0.5
    ranks = (-order).argsort(axis=1).argsort(axis=1) + 1
    nowOrder = points * 1000 + difference
    return pd.DataFrame({"league": league, "season": season, "team": teams, "played": games, "points": points, "rankNow": (-nowOrder).argsort().argsort() + 1, "projectedPoints": simPoints.mean(axis=0),
                         "low90": np.quantile(simPoints, 0.05, axis=0), "high90": np.quantile(simPoints, 0.95, axis=0), "title": (ranks == 1).mean(axis=0) * 100, "topFour": (ranks <= 4).mean(axis=0) * 100,
                         "bottomThree": (ranks > n - 3).mean(axis=0) * 100, "strength": attack[:n] + defense[:n]})


def backtest(matches):
    parts = []
    for league in LEAGUES:
        for season in range(FIRST_TEST, LAST_SEASON):
            full = matches[(matches["league"] == league) & (matches["season"] == season)]
            teamCount = full["home"].nunique()
            if len(full) < teamCount * (teamCount - 1):
                # Ligue 1 stopped early in 2019-20
                continue
            forecast = forecastSeason(matches, league, season, pd.Timestamp(str(season) + CUTOFF), BACKTEST_SIMULATIONS)
            points, difference, games = currentTable(full, forecast["team"].tolist())
            finish = (-(points * 1000 + difference)).argsort().argsort() + 1
            forecast["finalPoints"] = points
            forecast["finish"] = finish
            forecast["titleHit"] = finish == 1
            forecast["topFourHit"] = finish <= 4
            forecast["bottomThreeHit"] = finish > teamCount - 3
            forecast["titleNow"] = forecast["rankNow"] == 1
            forecast["topFourNow"] = forecast["rankNow"] <= 4
            forecast["bottomThreeNow"] = forecast["rankNow"] > teamCount - 3
            parts.append(forecast)
    return pd.concat(parts, ignore_index=True)


def gradeEvents(results):
    rows = []
    for event, label in EVENTS.items():
        chance = results[event] / 100
        hit = results[event + "Hit"].astype(float)
        now = results[event + "Now"].astype(bool)
        # benchmark: how often a team in that spot on Dec 28 stayed there, and how often one outside it got in
        stay = hit[now].mean()
        enter = hit[~now].mean()
        rows.append({"event": label, "brier": round(((chance - hit) ** 2).mean(), 4), "tableOnlyBrier": round(((np.where(now, stay, enter) - hit) ** 2).mean(), 4), "stayedThere": round(stay * 100, 1),
                     "auc": round(rankScore(chance, hit), 3)})
    return pd.DataFrame(rows).set_index("event")


def rankScore(chance, hit):
    # chance that a random team that did it was rated above a random team that didn't
    order = chance.rank()
    hits = hit.sum()
    misses = len(hit) - hits
    return (order[hit == 1].sum() - hits * (hits + 1) / 2) / (hits * misses)


def calibration(results):
    chance = np.concatenate([results[e] for e in EVENTS])
    hit = np.concatenate([results[e + "Hit"] for e in EVENTS]).astype(float)
    bucket = pd.cut(chance, [-0.01, 1, 5, 15, 30, 50, 70, 90, 100], labels=["under 1%", "1 to 5%", "5 to 15%", "15 to 30%", "30 to 50%", "50 to 70%", "70 to 90%", "over 90%"])
    grouped = pd.DataFrame({"chance": chance, "hit": hit}).groupby(bucket, observed=True)
    return pd.DataFrame({"forecasts": grouped.size(), "predicted": grouped["chance"].mean().round(1), "actual": (grouped["hit"].mean() * 100).round(1)})


def plotCalibration(table):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.plot([0, 100], [0, 100], color=STONE, linestyle="--", linewidth=1, label="perfect")
    errors = np.sqrt(table["predicted"] * (100 - table["predicted"]) / table["forecasts"])
    ax.errorbar(table["predicted"], table["actual"], yerr=1.64 * errors, color=PLUM, marker="o", linewidth=1.5, capsize=3, label="model, 90% range from luck")
    ax.set_xlabel("Chance the model gave on Dec 28 (%)")
    ax.set_ylabel("How often it happened (%)")
    ax.set_title("Backtest, 2010-11 to 2025-26")
    ax.legend()
    saveChart(fig, "calibration.png")


def plotLeague(forecast, league, fileName):
    setChartStyle()
    table = forecast[forecast["league"] == league].sort_values("projectedPoints")
    fig, ax = plt.subplots(figsize=(10, 6.4))
    y = np.arange(len(table))
    ax.hlines(y, table["low90"], table["high90"], color=STONE, linewidth=5, alpha=0.5)
    ax.scatter(table["projectedPoints"], y, color=PLUM, s=36, zorder=3, label="projected (bar = 90% range)")
    ax.scatter(table["points"], y, color=GOLD, s=22, zorder=3, label="points now")
    ax.set_yticks(y)
    ax.set_yticklabels(table["team"])
    for i, row in enumerate(table.itertuples()):
        text = "title " + str(round(row.title)) + "%, top four " + str(round(row.topFour)) + "%" if row.topFour >= 5 else "bottom three " + str(round(row.bottomThree)) + "%" if row.bottomThree >= 1 else ""
        ax.text(102, i, text, va="center", fontsize=8)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Points")
    ax.set_title(league + " 2026-27 forecast")
    ax.legend(loc="lower left", bbox_to_anchor=(0.42, 0.01))
    saveChart(fig, fileName)


def main():
    matches = getMatches()
    print("Matches: " + str(len(matches)) + " through " + str(matches["date"].max().date()))
    results = backtest(matches)
    grades = gradeEvents(results)
    print("Backtest: " + str(results.groupby(["league", "season"]).ngroups) + " league seasons, " + str(len(results)) + " team seasons")
    print()
    print(grades.to_string())
    grades.to_csv(os.path.join(OUTPUT_FOLDER, "backtest_grades.csv"))
    table = calibration(results)
    print()
    print(table.to_string())
    table.to_csv(os.path.join(OUTPUT_FOLDER, "calibration.csv"))
    inside = ((results["finalPoints"] >= results["low90"]) & (results["finalPoints"] <= results["high90"])).mean()
    print("Final points landed inside the 90% range " + str(round(inside * 100, 1)) + "% of the time")
    print("Average miss on final points: " + str(round((results["finalPoints"] - results["projectedPoints"]).abs().mean(), 1)))
    print()
    print("Biggest escapes (highest bottom three chance on Dec 28 that didn't happen):")
    print(results[~results["bottomThreeHit"]].nlargest(4, "bottomThree")[["league", "season", "team", "points", "bottomThree", "finish"]].round(1).to_string(index=False))
    print("Biggest collapses (lowest chance that did):")
    print(results[results["bottomThreeHit"]].nsmallest(4, "bottomThree")[["league", "season", "team", "points", "rankNow", "bottomThree", "finish"]].round(1).to_string(index=False))
    print("Least likely champions on Dec 28:")
    print(results[results["titleHit"]].nsmallest(4, "title")[["league", "season", "team", "rankNow", "title"]].round(1).to_string(index=False))

    asOf = matches["date"].max() + pd.Timedelta(days=1)
    forecast = pd.concat([forecastSeason(matches, league, LAST_SEASON, asOf, SIMULATIONS) for league in LEAGUES], ignore_index=True)
    forecast = forecast.sort_values(["league", "projectedPoints"], ascending=[True, False])
    columns = ["team", "played", "points", "projectedPoints", "title", "topFour", "bottomThree"]
    for league in LEAGUES:
        print()
        print(league + " 2026-27, as of " + str(matches["date"].max().date()))
        print(forecast[forecast["league"] == league][columns].round(1).to_string(index=False))
    forecast.drop(columns="season").round(2).to_csv(os.path.join(OUTPUT_FOLDER, "forecast_2026_27.csv"), index=False)
    plotCalibration(table)
    plotLeague(forecast, "Premier League", "premier_league_forecast.png")


if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    main()
