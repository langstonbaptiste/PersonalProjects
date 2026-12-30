'''
NBA Volatility Forecasting
Langston Baptiste

Question: what forecasts how erratic an NBA team will be over its next 10 games, and do teams get
more erratic after a bad loss, the way stocks do after a crash?

A team's "return" is its margin minus the Elo forecast for the matchup. Volatility is how far those
surprises swing, in points per game.

Forecasts of volatility over the next 10 games, made after each game:
    leagueAverage  one number for every team: the league's volatility over the last season
    trailing       the team's own last 10 games
    ewma           RiskMetrics, lambda 0.94
    garch          GARCH(1,1) by maximum likelihood, one set of parameters for all 30 teams
    gjr            GJR-GARCH(1,1): lets a bad game raise volatility more than a good one of the same size
GARCH models are refit before every season on all prior seasons. Scores cover 2010-11 to 2026-27 only.

Data: ESPN box scores (via the sportsdataverse-data project on GitHub).
Set UPDATE_DATA = True to download the latest games.
'''

import os
import numpy as np
import pandas as pd
from scipy import optimize, signal
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_"
LAST_SEASON = 2027                # seasons are named by the year they end
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "nbaGames.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

HORIZON = 10
LAMBDA = 0.94
FIRST_FIT_SEASON = 2008
TEST_START = 2011
FORECASTS = ["leagueAverage", "trailing", "ewma", "garch", "gjr"]
START_ELO = 1500
ELO_K = 20
ELO_PER_POINT = 28                # 28 Elo points is worth about 1 point of margin
CARRYOVER = 0.75                  # share of last season's rating a team keeps

BLACK = "#0d1b2a"
BALL = "#b5651d"
SEA = "#1b998b"
SAND = "#e9d8a6"
GREY = "#8d99ae"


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


def variancePath(returns, omega, alpha, beta, gamma, startVar):
    # sigma2[t] = omega + (alpha + gamma * bad[t-1]) * r[t-1]^2 + beta * sigma2[t-1]
    shocks = np.zeros(len(returns))
    bad = (returns < 0).astype(float)
    shocks[1:] = omega + (alpha + gamma * bad[:-1]) * returns[:-1] ** 2
    path, _ = signal.lfilter([1.0], [1.0, -beta], shocks, zi=[beta * startVar])
    path[0] = startVar
    return path


def negLogLike(params, teamReturns, startVar, asymmetric):
    omega, alpha, beta = params[:3]
    gamma = params[3] if asymmetric else 0.0
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + gamma < 0 or alpha + 0.5 * gamma + beta >= 1:
        return 1e10
    total = 0.0
    for returns in teamReturns:
        path = variancePath(returns, omega, alpha, beta, gamma, startVar)
        total += 0.5 * np.sum(np.log(path) + returns ** 2 / path)
    return total


def fitModel(teamReturns, asymmetric):
    startVar = np.var(np.concatenate(teamReturns))
    best = None
    # two starting points, because a flat likelihood can trap the search
    for alpha, beta in [(0.02, 0.95), (0.05, 0.60)]:
        guess = [startVar * (1 - alpha - beta), alpha, beta] + ([0.005] if asymmetric else [])
        result = optimize.minimize(negLogLike, guess, args=(teamReturns, startVar, asymmetric), method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-7, "fatol": 1e-6})
        if best is None or result.fun < best.fun:
            best = result
    return list(best.x) + ([] if asymmetric else [0.0]) + [startVar, best.fun]


def horizonVol(nextVariance, omega, alpha, beta, gamma):
    persistence = alpha + 0.5 * gamma + beta
    longRun = omega / (1 - persistence)
    steps = persistence ** np.arange(HORIZON)
    return np.sqrt(longRun + (nextVariance - longRun) * steps.mean())


def buildTable(surprises):
    surprises = surprises.sort_values(["teamId", "date"]).reset_index(drop=True)
    leagueVol = surprises.groupby("season")["surprise"].apply(lambda s: np.sqrt((s ** 2).mean()))
    parts = []
    for team, group in surprises.groupby("teamId"):
        group = group.copy()
        squared = group["surprise"] ** 2
        # realized vol only counts when all 10 games fall in the same season
        group["realized"] = np.sqrt(squared[::-1].rolling(HORIZON).mean()[::-1].shift(-1))
        group.loc[group["season"].shift(-HORIZON) != group["season"], "realized"] = np.nan
        group["trailing"] = np.sqrt(squared.rolling(HORIZON).mean())
        ewmaVar = np.zeros(len(group))
        values = group["surprise"].to_numpy()
        ewmaVar[0] = np.var(values[:250])
        for i in range(1, len(values)):
            ewmaVar[i] = LAMBDA * ewmaVar[i - 1] + (1 - LAMBDA) * values[i - 1] ** 2
        group["ewma"] = np.sqrt(LAMBDA * ewmaVar + (1 - LAMBDA) * values ** 2)
        group["leagueAverage"] = group["season"].map(leagueVol.shift(1))
        parts.append(group)
    table = pd.concat(parts)

    fits = []
    for name, asymmetric in [("garch", False), ("gjr", True)]:
        table[name] = np.nan
        for season in range(FIRST_FIT_SEASON, LAST_SEASON + 1):
            prior = table[table["season"] < season]
            teamReturns = [g["surprise"].to_numpy() for t, g in prior.groupby("teamId")]
            omega, alpha, beta, gamma, startVar, loss = fitModel(teamReturns, asymmetric)
            fits.append({"model": name, "season": season, "omega": omega, "alpha": alpha, "beta": beta, "gamma": gamma, "negLogLike": loss})
            for team, group in table[table["season"] <= season].groupby("teamId"):
                values = group["surprise"].to_numpy()
                path = variancePath(values, omega, alpha, beta, gamma, startVar)
                nextVar = omega + (alpha + gamma * (values < 0)) * values ** 2 + beta * path
                inSeason = (group["season"] == season).to_numpy()
                table.loc[group.index[inSeason], name] = horizonVol(nextVar[inSeason], omega, alpha, beta, gamma)
    return table, pd.DataFrame(fits)


def score(test):
    rows = []
    for name in FORECASTS:
        forecast = test[name]
        realized = test["realized"]
        ratio = realized ** 2 / forecast ** 2
        rows.append({
            "forecast": name,
            "avgForecast": round(forecast.mean(), 2),
            "avgRealized": round(np.sqrt((realized ** 2).mean()), 2),
            "rmse": round(np.sqrt(np.mean((forecast - realized) ** 2)), 2),
            "qlike": round(np.mean(ratio - np.log(ratio) - 1), 4),
            "rSquared": round(np.corrcoef(forecast, realized)[0, 1] ** 2, 3),
            "underForecastShare": round((forecast < realized).mean() * 100, 1),
        })
    return pd.DataFrame(rows).set_index("forecast")


def cleanAxes(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plotTeamSeason(table, teamId, season, title, fileName):
    window = table[(table["teamId"] == teamId) & (table["season"] == season)].dropna(subset=["realized"])
    x = np.arange(1, len(window) + 1)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.fill_between(x, window["realized"], color=SAND, label="realized, next 10 games")
    ax.plot(x, window["garch"], color=BALL, linewidth=1.8, label="GARCH")
    ax.plot(x, window["trailing"], color=GREY, linewidth=1.1, linestyle="--", label="trailing 10 games")
    ax.plot(x, window["leagueAverage"], color=SEA, linewidth=1.4, label="league average")
    ax.set_xlabel("Game of the season")
    ax.set_ylabel("Volatility (points per game)")
    ax.set_title(title)
    ax.set_ylim(0, 27)
    ax.legend(loc="upper left", ncol=4, frameon=False)
    cleanAxes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def plotLeagueVol(surprises):
    bySeason = surprises[surprises["season"] >= 2004].groupby("season")["surprise"].std()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(bySeason.index, bySeason, color=BALL)
    ax.set_ylim(9, None)
    ax.set_ylabel("Points per game (axis starts at 9)")
    ax.set_xlabel("Season ending")
    ax.set_title("League-wide volatility of margins against the Elo forecast")
    cleanAxes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "league_volatility.png"), dpi=150)
    plt.close(fig)


def plotNewsImpact(lastGarch, lastGjr, baseVar):
    shocks = np.linspace(-45, 45, 201)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for params, label, colorValue in [(lastGarch, "GARCH", GREY), (lastGjr, "GJR-GARCH", BALL)]:
        omega, alpha, beta, gamma = params
        ax.plot(shocks, np.sqrt(omega + (alpha + gamma * (shocks < 0)) * shocks ** 2 + beta * baseVar), color=colorValue, linewidth=2, label=label)
    ax.set_ylim(0, 20)
    ax.set_xlabel("Tonight's margin against the forecast (points)")
    ax.set_ylabel("Next game's vol forecast (points)")
    ax.set_title("How much one game changes the forecast")
    ax.legend(frameon=False)
    cleanAxes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "news_impact.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "text.color": BLACK, "axes.labelcolor": BLACK})
    surprises = buildSurprises(getGames())
    print("Team-games: " + str(len(surprises)) + " (" + str(surprises["date"].min().date()) + " to " + str(surprises["date"].max().date()) + ")")

    table, fits = buildTable(surprises)
    test = table[table["season"] >= TEST_START].dropna()
    print("Test forecasts: " + str(len(test)))
    scores = score(test)
    print()
    print(scores.to_string())
    scores.to_csv(os.path.join(OUTPUT_FOLDER, "forecast_scores.csv"))
    fits.round(5).to_csv(os.path.join(OUTPUT_FOLDER, "fits_by_season.csv"), index=False)

    # pure luck check: how much would realized vol move around if every game had the same volatility?
    noise = 1 / np.sqrt(2 * HORIZON)
    print("Spread of realized 10-game vol: " + str(round((test["realized"] / test.groupby("season")["realized"].transform("mean")).std() * 100, 1)) + "% of the season average, luck alone would give about " + str(round(noise * 100, 1)) + "%")

    columns = ["omega", "alpha", "beta", "gamma"]
    lastGarch = fits[fits["model"] == "garch"].iloc[-1]
    lastGjr = fits[fits["model"] == "gjr"].iloc[-1]
    persistence = lastGarch["alpha"] + lastGarch["beta"]
    print()
    print("GARCH fit for " + str(LAST_SEASON) + ": alpha " + str(round(lastGarch["alpha"], 4)) + ", beta " + str(round(lastGarch["beta"], 4)) + ", persistence " + str(round(persistence, 4)) + ", half-life " + str(round(np.log(0.5) / np.log(persistence))) + " games")
    print("GJR fit for " + str(LAST_SEASON) + ": alpha " + str(round(lastGjr["alpha"], 4)) + ", gamma " + str(round(lastGjr["gamma"], 4)) + ", beta " + str(round(lastGjr["beta"], 4)))
    print("Likelihood ratio for adding gamma: " + str(round(2 * (lastGarch["negLogLike"] - lastGjr["negLogLike"]), 2)) + " (needs 3.84 at the 5% level)")

    # asymmetry straight from the data: the next 10 games after the worst nights and the best nights
    recent = table[(table["season"] >= 2004)].dropna(subset=["realized"])
    relative = recent["realized"] ** 2 / recent.groupby("season")["realized"].transform(lambda r: (r ** 2).mean())
    worst = recent["surprise"] <= recent["surprise"].quantile(0.05)
    best = recent["surprise"] >= recent["surprise"].quantile(0.95)
    print("Next-10-game variance relative to the league that season: after the worst 5% of games " + str(round(relative[worst].mean(), 3)) + ", after the best 5% " + str(round(relative[best].mean(), 3)) + ", after all games " + str(round(relative.mean(), 3)))
    nextGame = recent.groupby("teamId")["surprise"].shift(-1)
    print("Next game vs forecast after a worst-5% night: " + format(nextGame[worst].mean(), "+.2f") + " points, after a best-5% night: " + format(nextGame[best].mean(), "+.2f"))

    current = table[table["season"] == LAST_SEASON].groupby("teamId").last().set_index("team")["garch"].sort_values()
    print()
    print("Latest GARCH forecast, calmest: " + ", ".join(t + " " + str(round(v, 1)) for t, v in current.head(3).items()) + "; wildest: " + ", ".join(t + " " + str(round(v, 1)) for t, v in current.tail(3).items()) + "; ATL " + str(round(current["ATL"], 1)))

    plotTeamSeason(table, 1, 2026, "Atlanta Hawks, 2025-26: the trailing forecast chases noise", "hawks_2026.png")
    plotLeagueVol(surprises)
    plotNewsImpact(lastGarch[columns].to_numpy(dtype=float), lastGjr[columns].to_numpy(dtype=float), (surprises[surprises["season"] == 2026]["surprise"] ** 2).mean())


if __name__ == "__main__":
    main()
