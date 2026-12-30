'''
Star Injury Stress Test
Langston Baptiste

Question: a team built around one star is short an injury. How much does a deep roster protect it when
the star actually goes down, and what does that protection cost while everyone is healthy?

Steps
    1. For every team-season since 2002-03, find the star (highest average Game Score) and measure the
       team's margin with him and without him, adjusted for opponent and home court
    2. Split teams by top-heaviness: the star's share of the team's total Game Score
    3. Replay 13 real absences: the best stars who missed 25 or more games and played at least 25
    4. Stress grid: wins lost by star share and by games missed
    5. Apply it to today's teams

Data: ESPN box scores (via the sportsdataverse-data project on GitHub).
Set UPDATE_DATA = True to download the latest games.
'''

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_"
LAST_SEASON = 2027                # seasons are named by the year they end
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
GAMES_FILE = os.path.join(FOLDER, "data", "teamGames.csv")
PLAYERS_FILE = os.path.join(FOLDER, "data", "playerSeasons.csv")
MISSED_FILE = os.path.join(FOLDER, "data", "starGames.csv")

MIN_STAR_GAMES = 25               # games the star has to play for the "with" side
MIN_MISSED = 8                    # games he has to miss for the "without" side
SHOCK_MISSED = 25
SHOCK_COUNT = 13
SEASON_GAMES = 82

INK = "#2b2d42"
RED = "#d90429"
TEAL = "#2a9d8f"
LIGHT = "#edf2f4"


def gameScore(box):
    # John Hollinger's Game Score: one number for a player's box score line
    return (box["points"] + 0.4 * box["field_goals_made"] - 0.7 * box["field_goals_attempted"] - 0.4 * (box["free_throws_attempted"] - box["free_throws_made"])
            + 0.7 * box["offensive_rebounds"] + 0.3 * box["defensive_rebounds"] + box["steals"] + 0.7 * box["assists"] + 0.7 * box["blocks"] - 0.4 * box["fouls"] - box["turnovers"])


def updateData():
    teamGames = []
    playerSeasons = []
    starGames = []
    for season in range(2003, LAST_SEASON + 1):
        box = pd.read_csv(DATA_URL + str(season) + ".csv", low_memory=False)
        box = box[(box["season_type"] == 2) & box["team_id"].between(1, 30)]
        games = box.groupby(["game_id", "team_id"]).agg(date=("game_date", "first"), season=("season", "first"), team=("team_abbreviation", "first"), opponentId=("opponent_team_id", "first"),
                                                        home=("home_away", lambda h: int(h.iloc[0] == "home")), points=("team_score", "first"), opponentPoints=("opponent_team_score", "first")).reset_index()
        games["margin"] = games["points"] - games["opponentPoints"]
        teamGames.append(games.drop(columns=["points", "opponentPoints"]))
        played = box[box["minutes"] > 0].copy()
        played["gameScore"] = gameScore(played)
        players = played.groupby(["season", "team_id", "athlete_id"]).agg(player=("athlete_display_name", "last"), games=("game_id", "size"), minutes=("minutes", "mean"), gameScore=("gameScore", "mean"),
                                                                             totalScore=("gameScore", "sum")).reset_index()
        playerSeasons.append(players)
        # the star has to be a regular: at least 25 minutes a night and 20 games (or 12 this season)
        minGames = 20 if season < LAST_SEASON else 12
        regulars = players[(players["minutes"] >= 25) & (players["games"] >= minGames)]
        stars = regulars.loc[regulars.groupby("team_id")["gameScore"].idxmax()]
        starRows = played.merge(stars[["team_id", "athlete_id"]], on=["team_id", "athlete_id"])
        starGames.append(starRows[["game_id", "team_id", "athlete_id"]])
    pd.concat(teamGames).to_csv(GAMES_FILE, index=False)
    pd.concat(playerSeasons).round(2).to_csv(PLAYERS_FILE, index=False)
    pd.concat(starGames).to_csv(MISSED_FILE, index=False)


def loadData():
    if UPDATE_DATA:
        updateData()
    return pd.read_csv(GAMES_FILE, parse_dates=["date"]), pd.read_csv(PLAYERS_FILE), pd.read_csv(MISSED_FILE)


def adjustMargins(games):
    # take out home court and the opponent's strength, so only the team's own level is left
    homeEdge = games[games["home"] == 1].groupby("season")["margin"].mean()
    games["neutral"] = games["margin"] - np.where(games["home"] == 1, 1, -1) * games["season"].map(homeEdge)
    strength = games.groupby(["season", "team_id"])["neutral"].mean()
    keys = pd.MultiIndex.from_arrays([games["season"], games["opponentId"]])
    games["adjusted"] = games["neutral"] + strength.reindex(keys).to_numpy()
    return games


def buildTeamSeasons(games, players, starGames):
    starGames = starGames.assign(starPlayed=1)
    games = games.merge(starGames, on=["game_id", "team_id"], how="left")
    games["starPlayed"] = games["starPlayed"].fillna(0)
    rows = []
    for (season, team), group in games.groupby(["season", "team_id"]):
        starId = group["athlete_id"].dropna().iloc[0]
        roster = players[(players["season"] == season) & (players["team_id"] == team)]
        star = roster[roster["athlete_id"] == starId].iloc[0]
        group = group.sort_values("date")
        # only count games between his first and last game or after his first: a midseason trade isn't an injury
        onTeam = group[group["date"] >= group.loc[group["starPlayed"] == 1, "date"].min()]
        withStar = group[group["starPlayed"] == 1]
        without = onTeam[onTeam["starPlayed"] == 0]
        lastDate = withStar["date"].max()
        otherTeams = players[(players["season"] == season) & (players["athlete_id"] == starId) & (players["team_id"] != team)]
        if len(otherTeams) > 0:
            without = without[without["date"] <= lastDate]
        # his share of the team's production in the average game he plays
        perGame = roster["totalScore"].sum() / len(group)
        rows.append({"season": season, "teamId": team, "team": group["team"].iloc[0], "star": star["player"], "starScore": star["gameScore"], "starGames": len(withStar), "missed": len(without),
                     "starShare": star["gameScore"] / perGame * 100, "marginWith": withStar["adjusted"].mean(), "marginWithout": without["adjusted"].mean() if len(without) > 0 else np.nan,
                     "winsWith": (withStar["margin"] > 0).mean() * 100, "winsWithout": (without["margin"] > 0).mean() * 100 if len(without) > 0 else np.nan})
    table = pd.DataFrame(rows)
    table["drop"] = table["marginWith"] - table["marginWithout"]
    return table, games


def fitDrop(injured):
    # weighted regression: how much margin does a team lose per point of star share?
    # seasons with more missed games say more, so they get more weight
    weights = 1 / (1 / injured["starGames"] + 1 / injured["missed"])
    x = np.column_stack([np.ones(len(injured)), injured["starShare"]])
    xw = x * weights.to_numpy()[:, None]
    coef = np.linalg.solve(x.T @ xw, xw.T @ injured["drop"])
    residuals = injured["drop"] - x @ coef
    sigma2 = (weights * residuals ** 2).sum() / (len(injured) - 2)
    errors = np.sqrt(np.diag(np.linalg.inv(x.T @ xw)) * sigma2)
    return coef, errors


def winChance(margin, gameSd):
    return stats.norm.cdf(np.asarray(margin) / gameSd)


def plotReplay(shocks):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ordered = shocks.iloc[::-1]
    y = np.arange(len(ordered))
    ax.hlines(y, ordered["marginWithout"], ordered["marginWith"], color="#8d99ae", linewidth=2)
    ax.scatter(ordered["marginWith"], y, color=TEAL, s=45, zorder=3, label="with the star")
    ax.scatter(ordered["marginWithout"], y, color=RED, s=45, zorder=3, label="without him")
    ax.set_yticks(y)
    ax.set_yticklabels([row.star + ", " + row.team + " " + str(row.season - 1) + "-" + str(row.season)[2:] for row in ordered.itertuples()])
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Team margin per game, adjusted for opponent and home court")
    ax.set_title("13 real star absences")
    ax.legend(loc="lower left", frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "injury_replay.png"), dpi=150)
    plt.close(fig)


def plotGrid(gridTable):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    image = ax.imshow(gridTable.to_numpy(), cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(gridTable.columns)))
    ax.set_xticklabels(gridTable.columns)
    ax.set_yticks(range(len(gridTable.index)))
    ax.set_yticklabels([str(i) + "%" for i in gridTable.index])
    middle = gridTable.to_numpy().max() * 0.6
    for i in range(len(gridTable.index)):
        for j in range(len(gridTable.columns)):
            value = gridTable.iloc[i, j]
            ax.text(j, i, "-" + str(round(value, 1)), ha="center", va="center", color="white" if value > middle else INK)
    ax.set_xlabel("Games the star misses")
    ax.set_ylabel("Star's share of team production")
    ax.set_title("Wins lost by a team that is +3 a night at full strength")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "stress_grid.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.facecolor": "white", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    games, players, starGames = loadData()
    games = adjustMargins(games)
    table, games = buildTeamSeasons(games, players, starGames)
    full = table[table["season"] < LAST_SEASON]
    print("Team-seasons: " + str(len(full)) + " (2002-03 to 2025-26), average star share " + str(round(full["starShare"].mean(), 1)) + "%")

    residual = games["adjusted"] - games.groupby(["season", "team_id"])["adjusted"].transform("mean")
    gameSd = residual[games["season"] >= 2022].std()
    print("Game-to-game sd of adjusted margin since 2021-22: " + str(round(gameSd, 1)) + " points")

    injured = full[(full["starGames"] >= MIN_STAR_GAMES) & (full["missed"] >= MIN_MISSED)]
    print("Team-seasons with a usable absence: " + str(len(injured)) + ", average drop " + str(round(np.average(injured["drop"], weights=injured["missed"]), 2)) + " points a night")

    # thirds by top-heaviness
    cuts = full["starShare"].quantile([1 / 3, 2 / 3]).to_numpy()
    rows = []
    for label, low, high in [("deep", 0, cuts[0]), ("middle", cuts[0], cuts[1]), ("top-heavy", cuts[1], 100)]:
        group = full[(full["starShare"] > low) & (full["starShare"] <= high)]
        hurt = injured[(injured["starShare"] > low) & (injured["starShare"] <= high)]
        rows.append({"roster": label, "teamSeasons": len(group), "starShare": round(group["starShare"].mean(), 1), "starScore": round(group["starScore"].mean(), 1), "marginWithStar": round(group["marginWith"].mean(), 2),
                     "absences": len(hurt), "with": round(np.average(hurt["marginWith"], weights=hurt["missed"]), 2), "without": round(np.average(hurt["marginWithout"], weights=hurt["missed"]), 2),
                     "drop": round(np.average(hurt["drop"], weights=hurt["missed"]), 2)})
    rosterTable = pd.DataFrame(rows).set_index("roster")
    print()
    print(rosterTable.to_string())
    rosterTable.to_csv(os.path.join(OUTPUT_FOLDER, "roster_types.csv"))

    coef, errors = fitDrop(injured)
    print()
    print("Each extra 1% of star share costs " + str(round(coef[1], 3)) + " points a night when he is out (standard error " + str(round(errors[1], 3)) + ")")
    print("Correlation of star share with the team's margin when he plays: " + str(round(full["starShare"].corr(full["marginWith"]), 2)))

    shocks = full[(full["starGames"] >= MIN_STAR_GAMES) & (full["missed"] >= SHOCK_MISSED)].nlargest(SHOCK_COUNT, "starScore")
    # wins lost over the games he missed, compared with playing at the "with" level
    shocks = shocks.assign(winsLost=(winChance(shocks["marginWith"], gameSd) - winChance(shocks["marginWithout"], gameSd)) * shocks["missed"])
    columns = ["star", "team", "season", "starShare", "missed", "marginWith", "marginWithout", "drop", "winsWith", "winsWithout", "winsLost"]
    print()
    print(shocks[columns].round(1).to_string(index=False))
    shocks[columns].round(2).to_csv(os.path.join(OUTPUT_FOLDER, "injury_replay.csv"), index=False)
    print("Average drop across the 13: " + str(round(shocks["drop"].mean(), 1)) + " points, wins lost " + str(round(shocks["winsLost"].mean(), 1)))

    shares = [16, 20, 24, 28, 32]
    missedLevels = [10, 20, 41, 60, 82]
    gridTable = pd.DataFrame({missed: [(winChance(3, gameSd) - winChance(3 - (coef[0] + coef[1] * share), gameSd)) * missed for share in shares] for missed in missedLevels}, index=shares)
    print()
    print("Wins lost (team at +3 a night):")
    print(gridTable.round(1).to_string())
    gridTable.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "stress_grid.csv"))

    today = table[table["season"] == LAST_SEASON].copy()
    today["modelDrop"] = coef[0] + coef[1] * today["starShare"]
    today["winsLostIn41"] = (winChance(today["marginWith"], gameSd) - winChance(today["marginWith"] - today["modelDrop"], gameSd)) * 41
    today = today.sort_values("starShare", ascending=False)
    todayColumns = ["team", "star", "starShare", "marginWith", "modelDrop", "winsLostIn41"]
    print()
    print("2026-27 so far, most exposed teams:")
    print(today[todayColumns].head(5).round(1).to_string(index=False))
    print("Least exposed:")
    print(today[todayColumns].tail(3).round(1).to_string(index=False))
    hawks = today.reset_index(drop=True)
    place = hawks.index[hawks["team"] == "ATL"][0]
    print("Hawks rank " + str(place + 1) + " of 30: " + hawks.loc[place, "star"] + ", share " + str(round(hawks.loc[place, "starShare"], 1)) + "%, wins lost in 41 games " + str(round(hawks.loc[place, "winsLostIn41"], 1)))
    today[todayColumns].round(2).to_csv(os.path.join(OUTPUT_FOLDER, "exposure_today.csv"), index=False)

    plotReplay(shocks)
    plotGrid(gridTable)


if __name__ == "__main__":
    main()
