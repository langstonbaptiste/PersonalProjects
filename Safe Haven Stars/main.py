'''
Safe Haven Stars
Langston Baptiste

Question: when the rest of an NBA team can't make a shot, which stars still produce? Do any of them
play better on those nights, does that change with age, and what is it worth to give them more shots?

The "market" is the teammates' shooting: their true shooting percentage in a game minus their average
that season. The "asset" is the star's own scoring efficiency and points against his season average.

Stars: Stephen Curry, LeBron James, Kevin Durant, Nikola Jokic, Giannis Antetokounmpo, Luka Doncic,
Shai Gilgeous-Alexander, James Harden, Trae Young. Regular season, every game with 20+ minutes.

Parts
    1. What each star did on his teammates' worst 5% and worst 1% of shooting nights
    2. Correlation with teammates in normal vs stress games, with the Forbes-Rigobon correction
    3. First half of each career vs second half
    4. A hedge test: move 10% of the teammates' shots to the star

Data: ESPN box scores (via the sportsdataverse-data project on GitHub).
Set UPDATE_DATA = True to download the latest games.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_"
LAST_SEASON = 2027                # seasons are named by the year they end
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "starGames.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
STARS = {"Stephen Curry": "Curry", "LeBron James": "LeBron", "Kevin Durant": "Durant", "Nikola Jokic": "Jokic", "Giannis Antetokounmpo": "Giannis",
         "Luka Doncic": "Doncic", "Shai Gilgeous-Alexander": "SGA", "James Harden": "Harden", "Trae Young": "Trae"}
MIN_MINUTES = 20
STRESS_SHARE = 0.05
CRASH_SHARE = 0.01
SHIFT = 0.10
BOOTSTRAPS = 2000
SEED = 6

NIGHT = "#1d3557"
RED = "#e63946"
CREAM = "#f1faee"
MID = "#457b9d"


def getStarGames():
    if UPDATE_DATA:
        parts = []
        for season in range(2004, LAST_SEASON + 1):
            box = pd.read_csv(DATA_URL + str(season) + ".csv", low_memory=False)
            box = box[(box["season_type"] == 2) & box["team_id"].between(1, 30) & (box["minutes"] > 0)]
            box["shots"] = box["field_goals_attempted"] + 0.44 * box["free_throws_attempted"]
            team = box.groupby(["game_id", "team_id"])[["points", "shots"]].sum().rename(columns={"points": "teamPoints", "shots": "teamShots"}).reset_index()
            # some box scores spell Doncic and Jokic with accents
            names = box["athlete_display_name"].str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
            star = box.assign(star=names.map(STARS)).dropna(subset=["star"]).merge(team, on=["game_id", "team_id"])
            parts.append(star[["game_date", "season", "star", "team_abbreviation", "minutes", "points", "shots", "teamPoints", "teamShots"]])
        pd.concat(parts).rename(columns={"game_date": "date", "team_abbreviation": "team"}).sort_values(["star", "date"]).round(2).to_csv(DATA_FILE, index=False)
    return pd.read_csv(DATA_FILE, parse_dates=["date"])


def buildReturns(games):
    games = games[games["minutes"] >= MIN_MINUTES].copy()
    games["matePoints"] = games["teamPoints"] - games["points"]
    games["mateShots"] = games["teamShots"] - games["shots"]
    keys = ["star", "season", "team"]
    sums = games.groupby(keys)[["points", "shots", "matePoints", "mateShots"]].transform("sum")
    counts = games.groupby(keys)["points"].transform("size")
    # points per 100 shooting chances (true shooting times two), against the season average
    games["market"] = (games["matePoints"] / games["mateShots"] - sums["matePoints"] / sums["mateShots"]) * 50
    games["efficiency"] = (games["points"] / games["shots"].clip(lower=1) - sums["points"] / sums["shots"]) * 50
    games["extraPoints"] = games["points"] - sums["points"] / counts
    games["extraShots"] = games["shots"] - sums["shots"] / counts
    return games[counts >= 10].reset_index(drop=True)


def forbesRigobon(rho, delta):
    return rho / np.sqrt(1 + delta * (1 - rho ** 2))


def stressTable(returns):
    rng = np.random.default_rng(SEED)
    rows = []
    for star, games in returns.groupby("star"):
        stressCut = games["market"].quantile(STRESS_SHARE)
        stress = games[games["market"] <= stressCut]
        crash = games[games["market"] <= games["market"].quantile(CRASH_SHARE)]
        calm = games[games["market"] > stressCut]
        delta = stress["market"].var() / calm["market"].var() - 1
        values = stress["extraPoints"].to_numpy()
        draws = values[rng.integers(0, len(values), (BOOTSTRAPS, len(values)))].mean(axis=1)
        rows.append({
            "star": star,
            "games": len(games),
            "stressGames": len(stress),
            "pointsOnStress": round(stress["extraPoints"].mean(), 1),
            "low90": round(np.quantile(draws, 0.05), 1),
            "high90": round(np.quantile(draws, 0.95), 1),
            "shotsOnStress": round(stress["extraShots"].mean(), 1),
            # pooled over the stress games, so a 4-shot night doesn't count as much as a 30-shot night
            "tsOnStress": round(np.average(stress["efficiency"], weights=stress["shots"]), 1),
            "pointsOnCrash": round(crash["extraPoints"].mean(), 1),
            "corrNormal": round(calm["efficiency"].corr(calm["market"]), 2),
            "corrStressAdjusted": round(forbesRigobon(stress["efficiency"].corr(stress["market"]), delta), 2),
        })
    return pd.DataFrame(rows).set_index("star")


def eraSplit(returns):
    rows = []
    for star, games in returns.groupby("star"):
        half = len(games) // 2
        row = {"star": star}
        for label, part in [("first", games.iloc[:half]), ("second", games.iloc[half:])]:
            stress = part[part["market"] <= part["market"].quantile(2 * STRESS_SHARE)]
            row[label + "Points"] = round(stress["extraPoints"].mean(), 1)
            row[label + "Ts"] = round(np.average(stress["efficiency"], weights=stress["shots"]), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("star")


def hedgeTest(returns):
    rows = []
    for star, games in returns.groupby("star"):
        # shots moved from teammates to the star, each side keeping that night's efficiency
        moved = SHIFT * games["mateShots"]
        mateRate = games["matePoints"] / games["mateShots"]
        starRate = games["points"] / games["shots"].clip(lower=1)
        before = games["teamPoints"]
        after = before + moved * (starRate - mateRate)
        # how much efficiency can he lose before the extra shots stop paying?
        breakEven = (np.average(starRate, weights=moved) - np.average(mateRate, weights=moved)) * 50
        cutBefore = before.quantile(STRESS_SHARE)
        cutAfter = after.quantile(STRESS_SHARE)
        rows.append({
            "star": star,
            "shotsMoved": round(moved.mean(), 1),
            "avgGain": round((after - before).mean(), 2),
            "sdBefore": round(before.std(), 1),
            "sdAfter": round(after.std(), 1),
            "worst5Before": round(before[before <= cutBefore].mean(), 1),
            "worst5After": round(after[after <= cutAfter].mean(), 1),
            "breakEvenTsDrop": round(breakEven, 1),
        })
    return pd.DataFrame(rows).set_index("star")


def cleanAxes(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plotStress(table):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ordered = table.sort_values("pointsOnStress")
    colors = [MID if v > 0 else RED for v in ordered["pointsOnStress"]]
    ax.barh(ordered.index, ordered["pointsOnStress"], color=colors)
    errors = [ordered["pointsOnStress"] - ordered["low90"], ordered["high90"] - ordered["pointsOnStress"]]
    ax.errorbar(ordered["pointsOnStress"], range(len(ordered)), xerr=errors, fmt="none", ecolor=NIGHT, elinewidth=1, capsize=3)
    ax.axvline(0, color=NIGHT, linewidth=0.8)
    ax.set_xlabel("Points against his season average (line = 90% bootstrap range)")
    ax.set_title("Each star on his teammates' worst 5% of shooting nights")
    cleanAxes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "stress_night_points.png"), dpi=150)
    plt.close(fig)


def plotBuckets(returns):
    # split every game into ten groups by how the teammates shot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    bucket = returns.groupby("star")["market"].transform(lambda m: pd.qcut(m, 10, labels=False))
    grouped = returns.groupby(bucket)
    x = np.arange(1, 11)
    axes[0].bar(x, grouped["extraPoints"].mean(), color=MID)
    axes[0].set_title("Star's points vs his average")
    axes[1].bar(x, grouped["extraShots"].mean(), color=NIGHT)
    axes[1].set_title("Star's shots vs his average")
    for ax in axes:
        ax.set_xticks(x)
        ax.axhline(0, color=NIGHT, linewidth=0.8)
        ax.set_xlabel("Teammates' shooting, worst (1) to best (10) tenth of games")
        cleanAxes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "by_teammate_shooting.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "text.color": NIGHT, "axes.labelcolor": NIGHT, "xtick.color": NIGHT, "ytick.color": NIGHT,
                         "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM})
    returns = buildReturns(getStarGames())
    print("Games: " + str(len(returns)) + " (" + str(returns["date"].min().date()) + " to " + str(returns["date"].max().date()) + ")")

    table = stressTable(returns)
    stressAverage = returns[returns["market"] <= returns.groupby("star")["market"].transform(lambda m: m.quantile(STRESS_SHARE))]
    print("On stress nights teammates shoot " + str(round(-stressAverage["market"].mean(), 1)) + " points of true shooting below average")
    print()
    print(table.sort_values("pointsOnStress", ascending=False).to_string())
    table.to_csv(os.path.join(OUTPUT_FOLDER, "stress_table.csv"))
    print("All nine together: " + str(round(stressAverage["extraPoints"].mean(), 2)) + " points, " + str(round(stressAverage["extraShots"].mean(), 2)) + " shots, " + str(round(np.average(stressAverage["efficiency"], weights=stressAverage["shots"]), 2)) + " points of true shooting on stress nights")
    print("Correlation across all games: efficiency vs teammates " + str(round(returns["efficiency"].corr(returns["market"]), 3)) + ", shots vs teammates " + str(round(returns["extraShots"].corr(returns["market"]), 3)) + ", points vs teammates " + str(round(returns["extraPoints"].corr(returns["market"]), 3)))

    eras = eraSplit(returns)
    print()
    print("Worst 10% of teammate nights, first vs second half of each career:")
    print(eras.to_string())
    eras.to_csv(os.path.join(OUTPUT_FOLDER, "career_halves.csv"))
    print("Correlation between halves: points " + str(round(eras["firstPoints"].corr(eras["secondPoints"]), 2)) + ", true shooting " + str(round(eras["firstTs"].corr(eras["secondTs"]), 2)))

    hedges = hedgeTest(returns)
    print()
    print("Move 10% of the teammates' shots to the star:")
    print(hedges.sort_values("avgGain", ascending=False).to_string())
    hedges.to_csv(os.path.join(OUTPUT_FOLDER, "hedge_test.csv"))

    # does efficiency actually fall when he shoots more? compare his high-shot and low-shot nights
    slopes = returns.groupby("star").apply(lambda g: np.polyfit(g["extraShots"], g["efficiency"], 1)[0], include_groups=False)
    print()
    print("True shooting change per extra shot he takes: " + ", ".join(s + " " + str(round(v, 2)) for s, v in slopes.items()))

    plotStress(table)
    plotBuckets(returns)


if __name__ == "__main__":
    main()
