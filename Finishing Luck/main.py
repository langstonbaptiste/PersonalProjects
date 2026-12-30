'''
Finishing Luck
Langston Baptiste

Question: when a team is scoring more than its shots deserve, does it keep going? What forecasts a
team's goals over its next 10 matches best: the goals it has scored or the shots it has taken?

Forecasts of goals per match over the next 10 matches, made after each match:
    leagueAverage  one number for every team: last season's goals per team per match
    lastTen        the team's own goals in its last 10
    ewma           all past goals, recent ones counting more (lambda 0.94)
    shots          the same average on shots on target, times the league's usual conversion rate
    blend          a mix of ewma and shots, weighted on 2006-07 to 2013-14
Scores cover 2014-15 to 2026-27 only.

Leagues: Premier League, La Liga, Bundesliga, Serie A, Ligue 1.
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
FIRST_SEASON = 2006               # seasons are named by the year they start
LAST_SEASON = 2026
TEST_START = 2014
HORIZON = 10
LAMBDA = 0.94
FORECASTS = ["leagueAverage", "lastTen", "ewma", "shots", "blend"]

PAPER = "#ffffff"
INK = "#0d1b2a"
GRASS = "#1b998b"
CLAY = "#b5651d"
SAND = "#e9d8a6"
GREY = "#8d99ae"


def getMatches():
    if UPDATE_DATA:
        parts = []
        for league, name in LEAGUES.items():
            for season in range(FIRST_SEASON, LAST_SEASON + 1):
                code = str(season)[2:] + str(season + 1)[2:]
                raw = pd.read_csv(DATA_URL + name + "/season-" + code + ".csv").dropna(subset=["FTHG", "FTAG", "HST", "AST"])
                parts.append(pd.DataFrame({"date": raw["Date"], "season": season, "league": league, "home": raw["HomeTeam"], "away": raw["AwayTeam"], "homeGoals": raw["FTHG"].astype(int), "awayGoals": raw["FTAG"].astype(int), "homeShots": raw["HST"].astype(int), "awayShots": raw["AST"].astype(int)}))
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


def teamView(matches):
    # two rows per match, one from each side
    home = matches[["date", "season", "league", "home", "homeGoals", "awayGoals", "homeShots", "awayShots"]].set_axis(["date", "season", "league", "team", "goals", "against", "shots", "shotsAgainst"], axis=1)
    away = matches[["date", "season", "league", "away", "awayGoals", "homeGoals", "awayShots", "homeShots"]].set_axis(["date", "season", "league", "team", "goals", "against", "shots", "shotsAgainst"], axis=1)
    return pd.concat([home, away]).sort_values(["league", "team", "season", "date"], kind="stable").reset_index(drop=True)


def ewmaMean(values, startValue):
    path = np.zeros(len(values))
    current = startValue
    for i in range(len(values)):
        current = LAMBDA * current + (1 - LAMBDA) * values[i]
        path[i] = current
    return path


def buildTable(view):
    byLeague = view.groupby(["league", "season"])[["goals", "shots"]].mean()
    conversion = byLeague["goals"] / byLeague["shots"]
    parts = []
    for (league, team), group in view.groupby(["league", "team"]):
        group = group.copy()
        # only use what was known before the season: last season's league numbers
        prior = [(league, max(s - 1, FIRST_SEASON)) for s in group["season"]]
        group["leagueAverage"] = byLeague["goals"].reindex(prior).to_numpy()
        group["conversion"] = conversion.reindex(prior).to_numpy()
        # start every team from the league average so a promoted side isn't judged on three matches
        group["ewma"] = ewmaMean(group["goals"].to_numpy(), group["leagueAverage"].iloc[0])
        group["shots"] = ewmaMean((group["shots"] * group["conversion"]).to_numpy(), group["leagueAverage"].iloc[0])
        group["lastTen"] = group["goals"].rolling(HORIZON).mean()
        group["luck"] = (group["goals"] - view.loc[group.index, "shots"] * group["conversion"]).rolling(HORIZON).mean()
        group["realized"] = group["goals"][::-1].rolling(HORIZON).mean()[::-1].shift(-1)
        group["nextLuck"] = group["luck"].shift(-HORIZON)
        # both 10-match stretches have to sit inside one season
        sameNext = group["season"].shift(-HORIZON) == group["season"]
        sameLast = group["season"].shift(HORIZON - 1) == group["season"]
        group.loc[~sameNext, ["realized", "nextLuck"]] = np.nan
        group.loc[~sameLast, ["lastTen", "luck"]] = np.nan
        parts.append(group)
    return pd.concat(parts)


def blendWeight(early):
    # least squares weight on shots, the rest goes on goals
    gap = early["shots"] - early["ewma"]
    return float(np.clip((gap @ (early["realized"] - early["ewma"])) / (gap @ gap), 0, 1))


def score(test):
    rows = []
    for name in FORECASTS:
        error = test["realized"] - test[name]
        rows.append({
            "forecast": name,
            "avgForecast": round(test[name].mean(), 3),
            "avgRealized": round(test["realized"].mean(), 3),
            "rmse": round(np.sqrt((error ** 2).mean()), 4),
            "correlation": round(test[name].corr(test["realized"]), 3),
            # slope of actual on forecast: below 1 means the forecast overreacts
            "slope": round(np.polyfit(test[name], test["realized"], 1)[0], 2) if name != "leagueAverage" else np.nan,
        })
    return pd.DataFrame(rows).set_index("forecast")


def luckTable(test):
    # sort teams by how far goals ran ahead of shots over the last 10, then look at the next 10
    bucket = pd.qcut(test["luck"], 5, labels=["coldest fifth", "cold", "middle", "hot", "hottest fifth"])
    grouped = test.groupby(bucket, observed=True)
    return pd.DataFrame({"stretches": grouped.size(), "luckLastTen": grouped["luck"].mean(), "luckNextTen": grouped["nextLuck"].mean(), "goalsLastTen": grouped["lastTen"].mean(), "goalsNextTen": grouped["realized"].mean(),
                         "shotsForecast": grouped["shots"].mean()})


def plotLuck(table):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(10, 4.3))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["luckLastTen"], width=0.38, color=CLAY, label="last 10 matches")
    ax.bar(x + 0.2, table["luckNextTen"], width=0.38, color=GRASS, label="next 10 matches")
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.set_ylabel("Goals per match above what the shots deserve")
    ax.set_title("Hot finishing mostly disappears")
    ax.legend()
    saveChart(fig, "luck_fades.png")


def plotCurrent(current):
    setChartStyle()
    ordered = current.sort_values("goalsAboveShots")
    show = pd.concat([ordered.head(8), ordered.tail(8)])
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.barh([row.team + " (" + row.league + ")" for row in show.itertuples()], show["goalsAboveShots"], color=[GRASS if v < 0 else CLAY for v in show["goalsAboveShots"]])
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Goals scored minus goals the shots deserve, 2026-27 so far")
    ax.set_title("Who is running hot and who is owed goals")
    saveChart(fig, "current_season.png")


def main():
    matches = getMatches()
    view = teamView(matches)
    print("Matches: " + str(len(matches)) + " (" + str(matches["date"].min().date()) + " to " + str(matches["date"].max().date()) + ")")
    print("Goals per shot on target: " + str(round(view["goals"].sum() / view["shots"].sum(), 3)))
    table = buildTable(view)
    ready = table.dropna(subset=["realized", "lastTen", "luck"])
    weight = blendWeight(ready[ready["season"] < TEST_START])
    table["blend"] = weight * table["shots"] + (1 - weight) * table["ewma"]
    ready = table.dropna(subset=["realized", "lastTen", "luck"])
    test = ready[ready["season"] >= TEST_START]
    print("Test forecasts: " + str(len(test)) + ". Weight on shots in the blend: " + str(round(weight, 2)))
    scores = score(test)
    print()
    print(scores.to_string())
    scores.to_csv(os.path.join(OUTPUT_FOLDER, "forecast_scores.csv"))
    # resample whole team-seasons, because 10-match windows overlap
    rng = np.random.default_rng(9)
    perTeam = pd.DataFrame({"gain": (test["realized"] - test["ewma"]) ** 2 - (test["realized"] - test["shots"]) ** 2, "key": test["league"] + test["team"] + test["season"].astype(str)}).groupby("key")["gain"].agg(["sum", "size"])
    draws = [perTeam.iloc[rng.integers(0, len(perTeam), len(perTeam))].sum() for run in range(1000)]
    gains = np.array([d["sum"] / d["size"] for d in draws])
    print("Squared error saved by shots over goals: " + str(round(perTeam["sum"].sum() / perTeam["size"].sum(), 5)) + ", 90% range " + str(round(np.quantile(gains, 0.05), 5)) + " to " + str(round(np.quantile(gains, 0.95), 5)))

    luck = luckTable(test)
    print()
    print("Teams sorted by finishing luck over the last 10 matches:")
    print(luck.round(2).to_string())
    luck.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "luck_fades.csv"))
    print("Correlation of luck in one 10-match stretch with the next: " + str(round(test["luck"].corr(test["nextLuck"]), 3)))
    print("Correlation of shots on target per match, same test: " + str(round(test["shots"].corr(test["realized"]), 3)))

    # is finishing a club skill? compare whole seasons
    seasons = view.groupby(["league", "team", "season"])[["goals", "shots"]].sum().reset_index()
    seasons["rate"] = seasons["goals"] / seasons["shots"] - seasons.groupby(["league", "season"])["goals"].transform("sum") / seasons.groupby(["league", "season"])["shots"].transform("sum")
    pairs = seasons[seasons["season"] < LAST_SEASON].merge(seasons[seasons["season"] < LAST_SEASON].assign(season=lambda s: s["season"] - 1), on=["league", "team", "season"], suffixes=("", "Next"))
    print("Conversion rate, one season to the next: correlation " + str(round(pairs["rate"].corr(pairs["rateNext"]), 2)) + " over " + str(len(pairs)) + " pairs")
    best = seasons[seasons["season"] < LAST_SEASON].groupby(["league", "team"]).agg(seasons=("rate", "size"), rate=("rate", "mean")).query("seasons >= 10")["rate"].sort_values()
    print("Best long-run finishers: " + ", ".join(k[1] + " " + format(v * 100, "+.1f") for k, v in best.tail(4)[::-1].items()) + " points of conversion above their league")

    current = view[view["season"] == LAST_SEASON].groupby(["league", "team"])[["goals", "shots"]].sum().reset_index()
    rates = current.groupby("league")[["goals", "shots"]].transform("sum")
    current["goalsAboveShots"] = current["goals"] - current["shots"] * rates["goals"] / rates["shots"]
    current = current.sort_values("goalsAboveShots", ascending=False)
    print()
    print("2026-27, running hottest:")
    print(current.head(5).round(1).to_string(index=False))
    print("Owed goals:")
    print(current.tail(5).round(1).to_string(index=False))
    current.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "current_season.csv"), index=False)
    plotLuck(luck)
    plotCurrent(current)


if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    main()
