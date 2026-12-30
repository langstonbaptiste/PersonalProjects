'''
Form Rules Since 1980
Langston Baptiste

Question: across the top five soccer leagues, does reacting to a team's recent form help predict its
next match, or does it just chase noise and miss the rebound?

Leagues: Premier League (First Division before 1992), La Liga, Bundesliga, Serie A, Ligue 1

Rules (each uses only matches played before kickoff)
    homeOnly     ignores the teams, home advantage only
    lastFive     points in each team's last 5 matches
    table        points per game so far this season
    elo          a long-memory rating updated after every match
    eloForm      Elo plus how far each team's last 5 results ran above or below what Elo expected

Each rule becomes win, draw and loss chances through an ordered logit fit on 1980-81 to 1999-00.
The rule is picked on those years, then run once on 2000-01 to 2026-27.

Data: 1978 to 2000 from the engsoccerdata project, 1993 onward from the datasets/football-datasets
project, both on GitHub. Set UPDATE_DATA = True to download the latest matches.
'''

import os
import numpy as np
import pandas as pd
from scipy import optimize
import matplotlib.pyplot as plt

UPDATE_DATA = False
OLD_URL = "https://raw.githubusercontent.com/jalapic/engsoccerdata/master/data-raw/"
NEW_URL = "https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/"
LAST_SEASON = 2026                # seasons are named by the year they start
FOLDER = os.path.dirname(os.path.abspath(__file__))
OLD_FILE = os.path.join(FOLDER, "data", "matches1978to1999.csv")
NEW_FILE = os.path.join(FOLDER, "data", "matches1993to2026.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
LEAGUES = {"Premier League": ("england", "premier-league"), "La Liga": ("spain", "la-liga"), "Bundesliga": ("germany", "bundesliga"),
           "Serie A": ("italy", "serie-a"), "Ligue 1": ("france", "ligue-1")}
TRAIN_START = 1980
TEST_START = 2000
RUN_TEST_SET = True
RULES = ["homeOnly", "lastFive", "table", "elo", "eloForm"]
START_ELO = 1500
PROMOTED_ELO = 1430               # a promoted team starts below the league average
ELO_K = 20
HOME_ELO = 65
FORM_GAMES = 5
SLUMP_GAMES = 10
SLUMP_COUNT = 8

COAL = "#283618"
OLIVE = "#606c38"
CLAY = "#bc6c25"
WHEAT = "#dda15e"
LINEN = "#fefae0"
COLORS = {"homeOnly": "#7f7f7f", "lastFive": WHEAT, "table": OLIVE, "elo": COAL, "eloForm": CLAY}


def updateData():
    old = []
    new = []
    for league, (oldName, newName) in LEAGUES.items():
        raw = pd.read_csv(OLD_URL + oldName + ".csv", low_memory=False)
        raw = raw[(raw["tier"] == 1) & raw["Season"].between(TRAIN_START - 2, TEST_START - 1)]
        old.append(pd.DataFrame({"date": raw["Date"], "season": raw["Season"], "league": league, "home": raw["home"], "away": raw["visitor"], "homeGoals": raw["hgoal"], "awayGoals": raw["vgoal"]}))
        for season in range(1993, LAST_SEASON + 1):
            code = str(season)[2:] + str(season + 1)[2:]
            raw = pd.read_csv(NEW_URL + newName + "/season-" + code + ".csv").dropna(subset=["FTHG", "FTAG"])
            new.append(pd.DataFrame({"date": raw["Date"], "season": season, "league": league, "home": raw["HomeTeam"], "away": raw["AwayTeam"], "homeGoals": raw["FTHG"].astype(int), "awayGoals": raw["FTAG"].astype(int)}))
    pd.concat(old).sort_values(["date", "league"]).to_csv(OLD_FILE, index=False)
    pd.concat(new).sort_values(["date", "league"]).to_csv(NEW_FILE, index=False)


def pointsFor(goals, against):
    return 3 if goals > against else 1 if goals == against else 0


def expectedPoints(edge):
    # rough points per match for a given Elo edge: win chance times 3 plus draw chance
    winShare = 1 / (1 + 10 ** (-edge / 400))
    draw = 0.27 * (1 - (2 * winShare - 1) ** 2)
    return 3 * (winShare - draw / 2) + draw


def buildSignals(matches):
    ratings = {}
    recent = {}
    seasonPoints = {}
    seen = {}
    rows = []
    for match in matches.itertuples():
        for team in (match.home, match.away):
            if team not in ratings:
                # the first season in the file has no promoted teams, everyone starts level
                ratings[team] = START_ELO if match.season == matches["season"].iloc[0] else PROMOTED_ELO
                recent[team] = []
            elif seen[team] < match.season - 1:
                # back in the top division after time away
                ratings[team] = PROMOTED_ELO
                recent[team] = []
            seen[team] = match.season
        edge = ratings[match.home] - ratings[match.away] + HOME_ELO
        homeSeason = seasonPoints.get((match.home, match.season), [])
        awaySeason = seasonPoints.get((match.away, match.season), [])
        homeRecent = recent[match.home][-FORM_GAMES:]
        awayRecent = recent[match.away][-FORM_GAMES:]

        def average(values, column):
            return np.mean([v[column] for v in values]) if len(values) > 0 else 0

        # points per game pulled toward the average team early in the season
        homeTable = (sum(homeSeason) + 1.35 * 3) / (len(homeSeason) + 3)
        awayTable = (sum(awaySeason) + 1.35 * 3) / (len(awaySeason) + 3)
        homePoints = pointsFor(match.homeGoals, match.awayGoals)
        awayPoints = pointsFor(match.awayGoals, match.homeGoals)
        rows.append({"date": match.date, "season": match.season, "league": match.league, "home": match.home, "away": match.away, "outcome": 2 if homePoints == 3 else 1 if homePoints == 1 else 0,
                     "homePoints": homePoints, "awayPoints": awayPoints, "homeExpected": expectedPoints(edge), "awayExpected": expectedPoints(-edge), "homeElo": ratings[match.home], "awayElo": ratings[match.away],
                     "lastFive": average(homeRecent, 0) - average(awayRecent, 0), "table": homeTable - awayTable, "elo": (edge - HOME_ELO) / 100,
                     "form": average(homeRecent, 1) - average(awayRecent, 1)})
        homeWin = 1 / (1 + 10 ** (-edge / 400))
        result = 1 if homePoints == 3 else 0.5 if homePoints == 1 else 0
        multiplier = np.log(abs(match.homeGoals - match.awayGoals) + 1) + 1
        change = ELO_K * multiplier * (result - homeWin)
        ratings[match.home] += change
        ratings[match.away] -= change
        recent[match.home].append((homePoints, homePoints - expectedPoints(edge)))
        recent[match.away].append((awayPoints, awayPoints - expectedPoints(-edge)))
        seasonPoints.setdefault((match.home, match.season), []).append(homePoints)
        seasonPoints.setdefault((match.away, match.season), []).append(awayPoints)
    return pd.DataFrame(rows)


def signalColumns(rule):
    return {"homeOnly": [], "lastFive": ["lastFive"], "table": ["table"], "elo": ["elo"], "eloForm": ["elo", "form"]}[rule]


def chances(params, x):
    # ordered logit: away win, draw, home win
    lowCut = params[0]
    highCut = params[0] + np.exp(params[1])
    index = x @ params[2:] if x.shape[1] > 0 else np.zeros(len(x))
    loss = 1 / (1 + np.exp(index - lowCut))
    lossOrDraw = 1 / (1 + np.exp(index - highCut))
    return np.column_stack([loss, lossOrDraw - loss, 1 - lossOrDraw])


def fitRule(signals, rule):
    x = signals[signalColumns(rule)].to_numpy()
    outcome = signals["outcome"].to_numpy()

    def negLogLike(params):
        return -np.log(chances(params, x)[np.arange(len(x)), outcome]).mean()

    start = np.concatenate([[-1.0, 0.1], np.full(x.shape[1], 0.3)])
    return optimize.minimize(negLogLike, start, method="BFGS").x


def scoreRules(signals, fits):
    rows = []
    losses = {}
    outcome = signals["outcome"].to_numpy()
    for rule in RULES:
        p = chances(fits[rule], signals[signalColumns(rule)].to_numpy())
        logLoss = -np.log(p[np.arange(len(p)), outcome])
        losses[rule] = pd.Series(logLoss, index=signals.index)
        # ranked probability score punishes calling a home win when the away team wins more than when it draws
        actual = np.eye(3)[outcome]
        rps = ((p.cumsum(axis=1) - actual.cumsum(axis=1)) ** 2).sum(axis=1) / 2
        rows.append({"rule": rule, "logLoss": round(logLoss.mean(), 4), "rps": round(rps.mean(), 4), "pickedRight": round((p.argmax(axis=1) == outcome).mean() * 100, 1),
                     "homeWinForecast": round(p[:, 2].mean() * 100, 1), "homeWinActual": round((outcome == 2).mean() * 100, 1)})
    table = pd.DataFrame(rows).set_index("rule")
    table.insert(1, "gainVsHomeOnly", ((1 - table["logLoss"] / table.loc["homeOnly", "logLoss"]) * 100).round(2))
    return table, losses


def teamView(signals):
    home = signals[["date", "season", "league", "home", "homePoints", "homeExpected", "homeElo"]].set_axis(["date", "season", "league", "team", "points", "expected", "elo"], axis=1)
    away = signals[["date", "season", "league", "away", "awayPoints", "awayExpected", "awayElo"]].set_axis(["date", "season", "league", "team", "points", "expected", "elo"], axis=1)
    return pd.concat([home, away]).sort_values(["league", "team", "date"], kind="stable").reset_index(drop=True)


def streakTable(view):
    # after losing or winning several in a row, what do the next 5 matches bring?
    rows = []
    for label, points, length in [("lost 3+ in a row", 0, 3), ("lost 5+ in a row", 0, 5), ("won 3+ in a row", 3, 3), ("won 5+ in a row", 3, 5)]:
        during = []
        actual = []
        expected = []
        for key, team in view.groupby(["league", "team", "season"]):
            values = team["points"].to_numpy()
            forecast = team["expected"].to_numpy()
            run = 0
            for i in range(len(values) - 5):
                run = run + 1 if values[i] == points else 0
                if run == length:
                    during.append(values[i - length + 1:i + 1].mean())
                    actual.append(values[i + 1:i + 6].mean())
                    expected.append(forecast[i + 1:i + 6].mean())
        gap = np.array(actual) - np.array(expected)
        rows.append({"streak": label, "times": len(actual), "pointsDuring": round(np.mean(during), 2), "nextFive": round(np.mean(actual), 2), "eloExpected": round(np.mean(expected), 2),
                     "gap": round(gap.mean(), 3), "standardError": round(gap.std(ddof=1) / np.sqrt(len(gap)), 3)})
    return pd.DataFrame(rows).set_index("streak")


def slumpTable(view):
    # the worst 10-match runs by strong teams, and the 10 matches after
    rows = []
    for key, team in view.groupby(["league", "team", "season"]):
        points = team["points"].to_numpy()
        expected = team["expected"].to_numpy()
        elo = team["elo"].to_numpy()
        for i in range(len(points) - 2 * SLUMP_GAMES + 1):
            middle = i + SLUMP_GAMES
            rows.append({"league": key[0], "team": key[1], "season": str(key[2]) + "-" + str(key[2] + 1)[2:], "eloBefore": elo[i], "expected": expected[i:middle].sum(), "slump": points[i:middle].sum(),
                         "nextTen": points[middle:middle + SLUMP_GAMES].sum(), "nextExpected": expected[middle:middle + SLUMP_GAMES].sum()})
    windows = pd.DataFrame(rows)
    windows["gap"] = windows["slump"] - windows["expected"]
    strong = windows[windows["eloBefore"] >= windows["eloBefore"].quantile(0.80)].sort_values("gap")
    # one slump per team-season
    return strong.drop_duplicates(["league", "team", "season"]).head(SLUMP_COUNT)


def cleanAxes(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plotTest(signals, losses):
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for rule in RULES[1:]:
        gain = (losses["homeOnly"] - losses[rule]).groupby(signals["season"]).mean() / losses["homeOnly"].groupby(signals["season"]).mean() * 100
        ax.plot(gain.index, gain, color=COLORS[rule], linewidth=1.8, marker="o", markersize=3, label=rule)
    ax.axhline(0, color=COAL, linewidth=0.8)
    ax.set_xlabel("Season starting")
    ax.set_ylabel("Better than home advantage alone (%)")
    ax.set_title("Test seasons, 2000-01 to 2026-27, five leagues")
    ax.legend(loc="upper left", ncol=4, frameon=False)
    ax.set_ylim(None, ax.get_ylim()[1] * 1.15)
    cleanAxes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "test_seasons.png"), dpi=150)
    plt.close(fig)


def plotSlumps(slumps):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(slumps))
    width = 0.27
    ax.bar(x - width, slumps["expected"], width, color="#b7b7a4", label="Elo expected")
    ax.bar(x, slumps["slump"], width, color=CLAY, label="the slump")
    ax.bar(x + width, slumps["nextTen"], width, color=OLIVE, label="next 10 matches")
    ax.set_xticks(x)
    ax.set_xticklabels([row.team + "\n" + row.season for row in slumps.itertuples()], fontsize=9)
    ax.set_ylabel("Points from 10 matches")
    ax.set_title("Eight worst slumps by strong teams since 2000")
    ax.set_ylim(0, 31)
    ax.legend(loc="upper left", ncol=3, frameon=False)
    cleanAxes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "slumps.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.facecolor": LINEN, "axes.facecolor": LINEN, "savefig.facecolor": LINEN,
                         "text.color": COAL, "axes.labelcolor": COAL, "xtick.color": COAL, "ytick.color": COAL})
    if UPDATE_DATA:
        updateData()
    old = pd.read_csv(OLD_FILE, parse_dates=["date"])
    new = pd.read_csv(NEW_FILE, parse_dates=["date"])
    # the two sources spell club names differently, so each period runs its own ratings with a warm-up
    train = pd.concat([buildSignals(group) for league, group in old.groupby("league")], ignore_index=True)
    train = train[train["season"] >= TRAIN_START].reset_index(drop=True)
    fits = {rule: fitRule(train, rule) for rule in RULES}
    trainScores, trainLosses = scoreRules(train, fits)
    print("Training, 1980-81 to 1999-00: " + str(len(train)) + " matches")
    print(trainScores.to_string())
    trainScores.to_csv(os.path.join(OUTPUT_FOLDER, "train_scores.csv"))
    pick = trainScores["logLoss"].idxmin()
    print("Picked on training log loss: " + pick)
    formWeight = fits["eloForm"][3]
    print("Form weight in eloForm: 1 extra point a match over the last 5 is worth " + str(round(formWeight / fits["eloForm"][2] * 100, 1)) + " Elo points")

    if RUN_TEST_SET:
        test = pd.concat([buildSignals(group) for league, group in new.groupby("league")], ignore_index=True)
        test = test[test["season"] >= TEST_START].reset_index(drop=True)
        testScores, testLosses = scoreRules(test, fits)
        print()
        print("Test, 2000-01 to 2026-27 (run once): " + str(len(test)) + " matches, through " + str(test["date"].max().date()))
        print(testScores.to_string())
        testScores.to_csv(os.path.join(OUTPUT_FOLDER, "test_scores.csv"))
        difference = testLosses["elo"] - testLosses["eloForm"]
        print("Log loss gain from adding form to Elo: " + str(round(difference.mean(), 5)) + ", standard error " + str(round(difference.std() / np.sqrt(len(difference)), 5)))

        byLeague = []
        for league, group in test.groupby("league"):
            scores, losses = scoreRules(group, fits)
            byLeague.append({"league": league, "matches": len(group), "homeWins": scores["homeWinActual"].iloc[0], **{rule: scores.loc[rule, "gainVsHomeOnly"] for rule in RULES[1:]}})
        leagueTable = pd.DataFrame(byLeague).set_index("league")
        print()
        print("Gain over home advantage alone, by league (%):")
        print(leagueTable.to_string())
        leagueTable.to_csv(os.path.join(OUTPUT_FOLDER, "by_league.csv"))
        for label, part in [("1980s", train[train["season"] < 1990]), ("1990s", train[train["season"] >= 1990]), ("2000s", test[test["season"] < 2010]), ("2010s", test[test["season"].between(2010, 2019)]), ("2020s", test[test["season"] >= 2020])]:
            print("  home wins " + label + ": " + str(round((part["outcome"] == 2).mean() * 100, 1)) + "%")

        view = teamView(test)
        streaks = streakTable(view)
        print()
        print("All matches, points minus Elo expectation: " + str(round((view["points"] - view["expected"]).mean(), 3)) + " a match")
        print("What happens after a streak (points per match):")
        print(streaks.to_string())
        streaks.to_csv(os.path.join(OUTPUT_FOLDER, "streaks.csv"))
        slumps = slumpTable(view)
        print()
        print("Worst 10-match slumps by strong teams, and the next 10:")
        print(slumps.round(1).to_string(index=False))
        slumps.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "slumps.csv"), index=False)
        plotTest(test, testLosses)
        plotSlumps(slumps)


if __name__ == "__main__":
    main()
