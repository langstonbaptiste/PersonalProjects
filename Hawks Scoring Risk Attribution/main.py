'''
Hawks Scoring Risk Attribution
Langston Baptiste

Question: which players and which kinds of shots make the Atlanta Hawks' scoring swing from night to
night, and who is behind the worst nights?

A box score shows who scores the points. A risk team asks who the swings come from.

Steps
    1. Points by player for every Hawks regular season game in 2025-26 (0 when a player sat out)
    2. Euler decomposition: split the volatility of team points into each player's contribution
    3. Split it again by shot type: threes, twos and free throws
    4. Factor view: regress team points on pace, shooting, shot mix, turnovers, rebounds and free throws
    5. Expected shortfall: who the missing points come from on the worst 10% of nights
    6. Replay 2026-27 so far against the 2025-26 numbers, and compare with the other 29 teams

Data: ESPN box scores (via the sportsdataverse-data project on GitHub).
Set UPDATE_DATA = True to download the latest games. Change TEAM to break down another team.
'''

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_"
TEAM = "ATL"
SEASON = 2026                     # 2025-26
NEXT_SEASON = 2027
MIN_GAMES = 40                    # players below this are grouped as "everyone else"
CONFIDENCE = 0.95
TAIL_SHARE = 0.10
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "playerGames.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

PAPER = "#f7f3e3"
INK = "#2f3e46"
RUST = "#a4161a"
BLUE = "#1e6091"
SAGE = "#52796f"
GREY = "#84a98c"


def getPlayerGames():
    if UPDATE_DATA:
        parts = []
        for season in [SEASON, NEXT_SEASON]:
            box = pd.read_csv(DATA_URL + str(season) + ".csv", low_memory=False)
            box = box[(box["season_type"] == 2) & box["team_id"].between(1, 30) & (box["minutes"] > 0)]
            parts.append(pd.DataFrame({"date": box["game_date"], "season": box["season"], "gameId": box["game_id"], "team": box["team_abbreviation"], "player": box["athlete_display_name"],
                                       "points": box["points"], "twos": box["field_goals_made"] - box["three_point_field_goals_made"], "twoTries": box["field_goals_attempted"] - box["three_point_field_goals_attempted"],
                                       "threes": box["three_point_field_goals_made"], "threeTries": box["three_point_field_goals_attempted"], "freeThrows": box["free_throws_made"], "freeThrowTries": box["free_throws_attempted"],
                                       "offRebounds": box["offensive_rebounds"], "turnovers": box["turnovers"]}))
        table = pd.concat(parts)
        numbers = table.columns[5:]
        table[numbers] = table[numbers].astype(int)
        table.sort_values(["date", "gameId", "team"]).to_csv(DATA_FILE, index=False)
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


def eulerSplit(parts):
    # parts has one column per source and adds up to team points, so covariance with the total splits the variance exactly
    total = parts.sum(axis=1)
    totalVol = total.std()
    contribution = parts.apply(lambda column: column.cov(total)) / totalVol
    return totalVol, contribution


def pointsByPlayer(games):
    wide = games.pivot_table(index=["date", "gameId"], columns="player", values="points", aggfunc="sum")
    played = wide.notna().sum()
    wide = wide.fillna(0)
    regulars = played.index[played >= MIN_GAMES]
    parts = wide[regulars].copy()
    parts["everyone else"] = wide.drop(columns=regulars).sum(axis=1)
    return parts, played


def pointsByShot(games):
    totals = games.groupby(["date", "gameId"])[["twos", "threes", "freeThrows"]].sum()
    return pd.DataFrame({"threes": totals["threes"] * 3, "twos": totals["twos"] * 2, "free throws": totals["freeThrows"]})


def factorTable(games):
    totals = games.groupby(["date", "gameId"])[["points", "twos", "twoTries", "threes", "threeTries", "freeThrows", "freeThrowTries", "offRebounds", "turnovers"]].sum()
    shots = totals["twoTries"] + totals["threeTries"]
    factors = pd.DataFrame({
        "pace": shots + 0.44 * totals["freeThrowTries"] - totals["offRebounds"] + totals["turnovers"],
        "three point %": totals["threes"] / totals["threeTries"] * 100,
        "two point %": totals["twos"] / totals["twoTries"] * 100,
        "share of shots from three": totals["threeTries"] / shots * 100,
        "free throws made": totals["freeThrows"],
        "offensive rebounds": totals["offRebounds"],
        "turnovers": totals["turnovers"],
    })
    y = totals["points"]
    x = np.column_stack([np.ones(len(factors)), factors.to_numpy()])
    coef = np.linalg.lstsq(x, y.to_numpy(), rcond=None)[0]
    pieces = factors * coef[1:]
    share = pieces.apply(lambda column: column.cov(y)) / y.var() * 100
    table = pd.DataFrame({"pointsPerUnit": coef[1:], "average": factors.mean(), "sd": factors.std(), "riskShare": share})
    table.loc["unexplained", "riskShare"] = 100 - share.sum()
    return table


def shortfallSplit(parts):
    # on the worst nights, how far below his own average was each player?
    total = parts.sum(axis=1)
    worst = total <= total.quantile(TAIL_SHARE)
    missing = parts.mean() - parts[worst].mean()
    return missing, worst


def plotPlayers(table, label):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["pointShare"], width=0.38, color=GREY, label="share of points")
    ax.bar(x + 0.2, table["riskShare"], width=0.38, color=RUST, label="share of risk")
    ax.set_xticks(x)
    ax.set_xticklabels([name.split(" ", 1)[1].replace("Alexander-Walker", "Alexander-\nWalker") if name != "everyone else" else "everyone\nelse" for name in table.index], fontsize=9)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_ylabel("%")
    ax.set_title(label + ": who scores the points vs who drives the swings")
    ax.legend()
    saveChart(fig, "points_vs_risk.png")


def plotShots(shotTable):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(9, 2.8))
    colors = {"threes": RUST, "twos": BLUE, "free throws": SAGE}
    for row, column in [(0, "riskShare"), (1, "pointShare")]:
        left = 0
        for shot in shotTable.index:
            value = shotTable.loc[shot, column]
            ax.barh(row, value, left=left, color=colors[shot], edgecolor=PAPER)
            if value > 6:
                ax.text(left + value / 2, row, shot + "\n" + str(round(value)) + "%", ha="center", va="center", fontsize=8, color="white")
            left += value
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["risk", "points"])
    ax.set_xlim(0, 100)
    ax.set_title("Threes are " + str(round(shotTable.loc["threes", "pointShare"])) + "% of the points and " + str(round(shotTable.loc["threes", "riskShare"])) + "% of the risk")
    saveChart(fig, "shot_split.png")


def main():
    allGames = getPlayerGames()
    games = allGames[(allGames["team"] == TEAM) & (allGames["season"] == SEASON)]
    label = TEAM + " 2025-26"
    parts, played = pointsByPlayer(games)
    total = parts.sum(axis=1)
    totalVol, contribution = eulerSplit(parts)
    z = stats.norm.ppf(CONFIDENCE)
    print(label + ": " + str(len(total)) + " games, " + str(round(total.mean(), 1)) + " points a game, volatility " + str(round(totalVol, 1)))
    print("95% scoring VaR: " + str(round(z * totalVol, 1)) + " points below average (normal), " + str(round(total.mean() - total.quantile(1 - CONFIDENCE), 1)) + " (actual)")

    missing, worst = shortfallSplit(parts)
    table = pd.DataFrame({
        "games": played.reindex(parts.columns),
        "ppg": parts.sum() / played.reindex(parts.columns),
        "pointShare": parts.mean() / total.mean() * 100,
        "standAloneVol": parts.std(),
        "riskShare": contribution / totalVol * 100,
        "worstNightGap": missing,
        "worstNightShare": missing / missing.sum() * 100,
    })
    table["riskToPoints"] = table["riskShare"] / table["pointShare"]
    order = table.drop("everyone else").sort_values("pointShare", ascending=False).index.tolist() + ["everyone else"]
    table = table.loc[order]
    print()
    print(table.round(2).to_string())
    print("Worst 10% of nights: " + str(int(worst.sum())) + " games averaging " + str(round(total[worst].mean(), 1)) + " points")
    print("Sum of stand-alone vols " + str(round(parts.std().sum(), 1)) + ", so diversification removes " + str(round((1 - totalVol / parts.std().sum()) * 100)) + "% of the swings")

    # one season is a small sample: how far do the risk shares move when the games are resampled?
    rng = np.random.default_rng(8)
    draws = []
    for run in range(1000):
        sample = parts.iloc[rng.integers(0, len(parts), len(parts))]
        vol, split = eulerSplit(sample)
        draws.append(split / vol * 100)
    draws = pd.DataFrame(draws)
    print("90% bootstrap range of risk share: " + ", ".join(name + " " + str(round(draws[name].quantile(0.05))) + " to " + str(round(draws[name].quantile(0.95))) + "%" for name in order[:4]))

    shots = pointsByShot(games)
    shotVol, shotContribution = eulerSplit(shots)
    shotTable = pd.DataFrame({"pointShare": shots.mean() / total.mean() * 100, "standAloneVol": shots.std(), "riskShare": shotContribution / shotVol * 100})
    shotTable["riskToPoints"] = shotTable["riskShare"] / shotTable["pointShare"]
    print()
    print(shotTable.round(2).to_string())

    factors = factorTable(games)
    print()
    print("Factor view:")
    print(factors.round(2).to_string())

    # the same three-way split for every team
    rows = []
    for team, group in allGames[allGames["season"] == SEASON].groupby("team"):
        teamShots = pointsByShot(group)
        teamVol, split = eulerSplit(teamShots)
        teamParts, teamPlayed = pointsByPlayer(group)
        rows.append({"team": team, "ppg": teamShots.sum(axis=1).mean(), "vol": teamVol, "threePointShare": teamShots["threes"].mean() / teamShots.sum(axis=1).mean() * 100, "threeRiskShare": split["threes"] / teamVol * 100})
    league = pd.DataFrame(rows).set_index("team").sort_values("vol")
    print()
    print("League: average vol " + str(round(league["vol"].mean(), 1)) + ", " + TEAM + " ranks " + str(league.index.get_loc(TEAM) + 1) + " of 30 (1 = steadiest). Steadiest " + league.index[0] + " " + str(round(league["vol"].iloc[0], 1)) + ", wildest " + league.index[-1] + " " + str(round(league["vol"].iloc[-1], 1)))
    print("League average: threes are " + str(round(league["threePointShare"].mean(), 1)) + "% of points and " + str(round(league["threeRiskShare"].mean(), 1)) + "% of risk. Correlation of three-point share with vol: " + str(round(league["threePointShare"].corr(league["vol"]), 2)))

    nextGames = allGames[(allGames["team"] == TEAM) & (allGames["season"] == NEXT_SEASON)]
    nextShots = pointsByShot(nextGames)
    nextVol, nextSplit = eulerSplit(nextShots)
    nextTotal = nextShots.sum(axis=1)
    cut = total.mean() - z * totalVol
    print()
    print("2026-27 so far: " + str(len(nextTotal)) + " games, " + str(round(nextTotal.mean(), 1)) + " a game, volatility " + str(round(nextVol, 1)) + ", threes " + str(round(nextSplit["threes"] / nextVol * 100)) + "% of risk")
    print("Games below last season's 95% VaR line of " + str(round(cut, 1)) + ": " + str(int((nextTotal < cut).sum())) + " (expected about " + str(round(len(nextTotal) * (1 - CONFIDENCE), 1)) + ")")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    table.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "risk_contributions.csv"))
    shotTable.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "shot_split.csv"))
    factors.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "factor_split.csv"))
    league.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "league_comparison.csv"))
    plotPlayers(table, "Hawks 2025-26" if TEAM == "ATL" else label)
    plotShots(shotTable)


if __name__ == "__main__":
    main()
