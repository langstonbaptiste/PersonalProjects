'''
NBA Blowout VaR Backtest
Langston Baptiste

Every NBA team carries the risk of a bad night. This treats a team's point margin the way a risk
desk treats daily P&L: the "return" is the margin minus what the matchup predicted.

Question: which 99% VaR model would have called an NBA team's worst nights from 2004 to 2026,
and what kind of games cause the breaches?

Expected margin comes from Elo ratings (updated after every game) plus home court.

Models (each uses only games from before the one it forecasts)
    historical   1st percentile of the team's last 250 games
    normal       250-game standard deviation times the normal quantile
    ewma         RiskMetrics volatility, lambda 0.94
    filtered     past surprises rescaled to today's EWMA volatility

Grades: Kupiec (breach count), Christoffersen (breach clustering), Basel traffic light,
and an expected shortfall check at 97.5%.

Data: ESPN box scores (via the sportsdataverse-data project on GitHub).
Set UPDATE_DATA = True to download the latest games.
'''

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_"
LAST_SEASON = 2027                # seasons are named by the year they end
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "nbaGames.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

CONFIDENCE = 0.99
ES_CONFIDENCE = 0.975
WINDOW = 250
LAMBDA = 0.94
MODELS = ["historical", "normal", "ewma", "filtered"]
START_ELO = 1500
ELO_K = 20
ELO_PER_POINT = 28                # 28 Elo points is worth about 1 point of margin
CARRYOVER = 0.75                  # share of last season's rating a team keeps

NAVY = "#14213d"
ORANGE = "#fca311"
STEEL = "#7d8597"
BACKGROUND = "#ffffff"


def getGames():
    if UPDATE_DATA:
        seasons = []
        for season in range(2002, LAST_SEASON + 1):
            raw = pd.read_csv(DATA_URL + str(season) + ".csv", low_memory=False)
            # team ids 1 to 30 are the real franchises, everything else is an All-Star team
            raw = raw[(raw["team_home_away"] == "home") & raw["team_id"].between(1, 30) & raw["season_type"].isin([2, 3])]
            seasons.append(raw)
        raw = pd.concat(seasons)
        games = pd.DataFrame({"date": raw["game_date"], "gameId": raw["game_id"], "season": raw["season"], "playoffs": (raw["season_type"] == 3).astype(int),
                              "homeId": raw["team_id"], "home": raw["team_abbreviation"], "awayId": raw["opponent_team_id"], "away": raw["opponent_team_abbreviation"],
                              "homePoints": raw["team_score"], "awayPoints": raw["opponent_team_score"]})
        games.sort_values(["date", "gameId"]).to_csv(DATA_FILE, index=False)
    return pd.read_csv(DATA_FILE, parse_dates=["date"])


def buildSurprises(games):
    # one row per team per regular season game: actual margin minus the Elo forecast
    ratings = {}
    homeEdge = 3.0
    seasonMargins = []
    lastDate = {}
    currentSeason = None
    rows = []
    for game in games.itertuples():
        if game.season != currentSeason:
            for team in ratings:
                ratings[team] = CARRYOVER * ratings[team] + (1 - CARRYOVER) * START_ELO
            if len(seasonMargins) > 0:
                # home court next season = average home margin over the last three seasons
                homeEdge = np.mean(np.concatenate(seasonMargins[-3:]))
            seasonMargins.append([])
            currentSeason = game.season
        homeElo = ratings.get(game.homeId, START_ELO)
        awayElo = ratings.get(game.awayId, START_ELO)
        expected = (homeElo - awayElo) / ELO_PER_POINT + homeEdge
        margin = game.homePoints - game.awayPoints
        if game.playoffs == 0:
            seasonMargins[-1].append(margin)
            for team, name, opponent, sign, atHome in [(game.homeId, game.home, game.away, 1, 1), (game.awayId, game.away, game.home, -1, 0)]:
                rest = (game.date - lastDate[team]).days if team in lastDate else 99
                rows.append({"date": game.date, "season": game.season, "teamId": team, "team": name, "opponent": opponent, "atHome": atHome, "backToBack": int(rest == 1),
                             "margin": sign * margin, "expected": sign * expected, "surprise": sign * (margin - expected)})
        lastDate[game.homeId] = game.date
        lastDate[game.awayId] = game.date
        # Elo update, with bigger wins counting more
        winChance = 1 / (1 + 10 ** (-expected * ELO_PER_POINT / 400))
        won = 1 if margin > 0 else 0
        winnerEdge = expected * ELO_PER_POINT * (1 if margin > 0 else -1)
        multiplier = (abs(margin) + 3) ** 0.8 / (7.5 + 0.006 * winnerEdge)
        change = ELO_K * multiplier * (won - winChance)
        ratings[game.homeId] = homeElo + change
        ratings[game.awayId] = awayElo - change
    return pd.DataFrame(rows)


def ewmaVol(values):
    variances = np.zeros(len(values))
    variances[0] = np.var(values[:WINDOW])
    for i in range(1, len(values)):
        variances[i] = LAMBDA * variances[i - 1] + (1 - LAMBDA) * values[i - 1] ** 2
    return np.sqrt(variances)


def buildForecasts(teamGames):
    values = teamGames["surprise"].to_numpy()
    vols = ewmaVol(values)
    scaled = values / vols
    zVar = stats.norm.ppf(1 - CONFIDENCE)
    zEs = stats.norm.ppf(1 - ES_CONFIDENCE)
    esFactor = -stats.norm.pdf(zEs) / (1 - ES_CONFIDENCE)

    rows = []
    for i in range(WINDOW, len(values)):
        past = values[i - WINDOW:i]
        pastRescaled = scaled[i - WINDOW:i] * vols[i]
        pastSd = np.std(past, ddof=1)
        histCut = np.quantile(past, 1 - ES_CONFIDENCE)
        filtCut = np.quantile(pastRescaled, 1 - ES_CONFIDENCE)
        rows.append({
            "historicalVar": np.quantile(past, 1 - CONFIDENCE),
            "normalVar": zVar * pastSd,
            "ewmaVar": zVar * vols[i],
            "filteredVar": np.quantile(pastRescaled, 1 - CONFIDENCE),
            "historicalEs": past[past <= histCut].mean(),
            "normalEs": esFactor * pastSd,
            "ewmaEs": esFactor * vols[i],
            "filteredEs": pastRescaled[pastRescaled <= filtCut].mean(),
            "historicalCut": histCut,
            "normalCut": zEs * pastSd,
            "ewmaCut": zEs * vols[i],
            "filteredCut": filtCut,
        })
    forecasts = pd.DataFrame(rows, index=teamGames.index[WINDOW:])
    return pd.concat([teamGames.iloc[WINDOW:], forecasts], axis=1)


def kupiec(breaches, p):
    n = len(breaches)
    x = int(breaches.sum())
    phat = x / n
    nullLike = (n - x) * np.log(1 - p) + x * np.log(p)
    altLike = (n - x) * np.log(1 - phat) + (x * np.log(phat) if x > 0 else 0)
    lr = -2 * (nullLike - altLike)
    return 1 - stats.chi2.cdf(lr, 1)


def christoffersen(breaches, teams):
    # count what follows a breach within each team's own run of games
    counts = {"00": 0, "01": 0, "10": 0, "11": 0}
    for team, hits in breaches.astype(int).groupby(teams):
        hits = hits.to_numpy()
        for i in range(1, len(hits)):
            counts[str(hits[i - 1]) + str(hits[i])] += 1
    n00, n01, n10, n11 = counts["00"], counts["01"], counts["10"], counts["11"]
    pi0 = n01 / (n00 + n01) if n00 + n01 > 0 else 0
    pi1 = n11 / (n10 + n11) if n10 + n11 > 0 else 0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def logOf(x):
        return np.log(x) if x > 0 else 0

    nullLike = (n00 + n10) * logOf(1 - pi) + (n01 + n11) * logOf(pi)
    altLike = n00 * logOf(1 - pi0) + n01 * logOf(pi0) + n10 * logOf(1 - pi1) + n11 * logOf(pi1)
    lr = -2 * (nullLike - altLike)
    return 1 - stats.chi2.cdf(lr, 1), pi1


def gradeModels(forecasts):
    rows = []
    for model in MODELS:
        breaches = forecasts["surprise"] < forecasts[model + "Var"]
        christP, afterBreach = christoffersen(breaches, forecasts["teamId"])
        rolling = breaches.astype(int).groupby(forecasts["teamId"]).rolling(250).sum().dropna()
        tailGames = forecasts["surprise"] < forecasts[model + "Cut"]
        esRatio = forecasts.loc[tailGames, "surprise"].mean() / forecasts.loc[tailGames, model + "Es"].mean()
        rows.append({
            "model": model,
            "breaches": int(breaches.sum()),
            "expected": round(len(breaches) * (1 - CONFIDENCE)),
            "breachRate": round(breaches.mean() * 100, 2),
            "kupiecP": round(kupiec(breaches, 1 - CONFIDENCE), 4),
            "christoffersenP": round(christP, 4),
            "breachAfterBreach": round(afterBreach * 100, 1),
            "redZoneGames": round((rolling >= 10).mean() * 100, 1),
            "esRatio": round(esRatio, 2),
        })
    return pd.DataFrame(rows).set_index("model")


def breachBlame(forecasts, model):
    # which kinds of games breach more often than 1 in 100?
    breaches = forecasts["surprise"] < forecasts[model + "Var"]
    month = forecasts["date"].dt.month
    situations = {
        "all games": breaches >= 0,
        "home": forecasts["atHome"] == 1,
        "away": forecasts["atHome"] == 0,
        "second night of a back-to-back": forecasts["backToBack"] == 1,
        "October to December": month.isin([10, 11, 12]),
        "January and February": month.isin([1, 2]),
        "March and April": month.isin([3, 4]),
        "seasons 2004-05 to 2014-15": forecasts["season"].between(2005, 2015),
        "seasons 2015-16 to 2026-27": forecasts["season"] >= 2016,
    }
    rows = []
    for name, mask in situations.items():
        rows.append({"situation": name, "games": int(mask.sum()), "breaches": int(breaches[mask].sum()), "breachRate": round(breaches[mask].mean() * 100, 2)})
    return pd.DataFrame(rows).set_index("situation")


def setStyle():
    plt.rcParams.update({"figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold",
                         "axes.edgecolor": NAVY, "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})


def plotTeam(forecasts, teamId, label, fileName):
    setStyle()
    team = forecasts[forecasts["teamId"] == teamId]
    breaches = team["surprise"] < team["filteredVar"]
    x = np.arange(len(team))
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.bar(x, team["surprise"], color=STEEL, width=1, alpha=0.6, label="margin vs expected")
    ax.plot(x, team["filteredVar"], color=NAVY, linewidth=1.1, label="filtered historical 99% VaR")
    ax.scatter(x[breaches], team["surprise"][breaches], color=ORANGE, s=22, zorder=3, label="breach (" + str(int(breaches.sum())) + ")")
    starts = np.where(team["season"].ne(team["season"].shift()))[0][::3]
    ax.set_xticks(starts)
    ax.set_xticklabels([str(s - 1) + "-" + str(s)[2:] for s in team["season"].iloc[starts]])
    ax.set_ylabel("Points vs Elo forecast")
    ax.set_title(label + ": every regular season game against its VaR")
    ax.legend(loc="upper left", ncol=3, frameon=False)
    ax.set_ylim(-62, 68)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def plotBySeason(forecasts):
    setStyle()
    fig, ax = plt.subplots(figsize=(11, 4))
    colors = {"historical": STEEL, "normal": ORANGE, "ewma": "#4361ee", "filtered": NAVY}
    for model in MODELS:
        breaches = forecasts["surprise"] < forecasts[model + "Var"]
        bySeason = breaches.groupby(forecasts["season"]).mean() * 100
        ax.plot(bySeason.index, bySeason, color=colors[model], linewidth=1.6, marker="o", markersize=3, label=model)
    ax.axhline(1, color="#2a9d8f", linewidth=1, linestyle="--")
    ax.set_ylim(0, 2.4)
    ax.set_ylabel("Games that breached (%)")
    ax.set_xlabel("Season ending")
    ax.set_title("Breach rate by season (dashed line = the 1% target)")
    ax.legend(loc="upper left", ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "breach_rate_by_season.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    games = getGames()
    surprises = buildSurprises(games)
    print("Games: " + str(len(games)) + " (" + str(games["date"].min().date()) + " to " + str(games["date"].max().date()) + "), " + str(len(surprises)) + " regular season team-games")
    checked = surprises[surprises["season"] >= 2004]
    print("Elo check from 2003-04: average miss " + str(round(checked["surprise"].abs().mean(), 2)) + " points, sd " + str(round(checked["surprise"].std(), 2)) + ", picks the winner " + str(round((np.sign(checked["expected"]) == np.sign(checked["margin"])).mean() * 100, 1)) + "%")
    print("Excess kurtosis of surprises: " + str(round(stats.kurtosis(checked["surprise"]), 2)))
    sdBySeason = checked.groupby("season")["surprise"].std().round(1)
    print("Surprise sd by season: " + ", ".join(str(s) + " " + str(v) for s, v in sdBySeason.items()))

    forecasts = pd.concat([buildForecasts(group.reset_index(drop=True)) for team, group in surprises.groupby("teamId")], ignore_index=True)
    print("Forecast games: " + str(len(forecasts)) + " (" + str(forecasts["date"].min().date()) + " to " + str(forecasts["date"].max().date()) + ")")
    grades = gradeModels(forecasts)
    print()
    print(grades.to_string())
    grades.to_csv(os.path.join(OUTPUT_FOLDER, "model_grades.csv"))

    blame = breachBlame(forecasts, "normal")
    print()
    print("When the normal model breaches:")
    print(blame.to_string())
    blame.to_csv(os.path.join(OUTPUT_FOLDER, "breach_blame.csv"))

    breaches = forecasts["surprise"] < forecasts["normalVar"]
    current = forecasts.sort_values("date").groupby("teamId")["team"].last()
    byTeam = breaches.groupby(forecasts["teamId"]).agg(["sum", "mean"])
    byTeam.index = current[byTeam.index]
    byTeam = byTeam.sort_values("sum", ascending=False)
    byTeam["mean"] = (byTeam["mean"] * 100).round(2)
    print()
    print("Breaches by team, most and fewest:")
    print(byTeam.head(5).to_string())
    print(byTeam.tail(5).to_string())
    byTeam.rename(columns={"sum": "breaches", "mean": "breachRate"}).to_csv(os.path.join(OUTPUT_FOLDER, "breaches_by_team.csv"))
    # would luck alone spread the breaches this unevenly?
    expectedCounts = forecasts.groupby("teamId").size() * breaches.mean()
    counts = breaches.groupby(forecasts["teamId"]).sum()
    chi = ((counts - expectedCounts) ** 2 / expectedCounts).sum()
    print("Chi-square test that every team breaches at the same rate: p = " + str(round(stats.chi2.sf(chi, len(counts) - 1), 3)))

    print()
    print("Biggest misses vs normal VaR:")
    misses = (forecasts["surprise"] - forecasts["normalVar"]).nsmallest(6)
    for i in misses.index:
        row = forecasts.loc[i]
        print("  " + str(row["date"].date()) + ": " + row["team"] + " vs " + row["opponent"] + ", margin " + str(int(row["margin"])) + ", expected " + str(round(row["expected"], 1)) + ", VaR " + str(round(row["normalVar"], 1)))

    latest = forecasts.sort_values("date").groupby("teamId").last().set_index("team")
    print()
    print("Latest filtered 99% VaR, widest and narrowest: " + ", ".join(t + " " + str(round(v, 1)) for t, v in latest["filteredVar"].sort_values().iloc[[0, 1, -2, -1]].items()) + ", ATL " + str(round(latest.loc["ATL", "filteredVar"], 1)))

    plotTeam(forecasts, 1, "Atlanta Hawks", "hawks_breaches.png")
    plotBySeason(forecasts)


if __name__ == "__main__":
    main()
