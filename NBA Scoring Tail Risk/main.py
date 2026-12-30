'''
NBA Scoring Tail Risk
Langston Baptiste

Question: how often should an NBA star score 50, 60 or 80, which side of a scorer's night carries more
tail risk, and how wrong is a normal curve about it?

A defense is short the star (hurt when he explodes). His own team is long (hurt when he goes cold).
Extreme value theory is fit to each tail separately.

Steps
    1. Every regular season game by a 20+ point scorer, 2001-02 to 2026-27. The "return" is points minus
       his average in his other games that season
    2. Peaks over threshold: fit a Generalized Pareto Distribution to the biggest 5% of nights on each side
    3. Compare normal, actual and EVT estimates of VaR, ES and "once every N games" nights
    4. When do the extreme nights happen? (month of the season, and era)
    5. Repeat on points divided by minutes played, to see how much is just playing time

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
DATA_FILE = os.path.join(FOLDER, "data", "scorerGames.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
MIN_AVERAGE = 20                  # points per game to count as a scorer
MIN_GAMES = 20
TAIL_SHARE = 0.05
LEVELS = [0.99, 0.999]
MOVE_SIZES = [10, 15, 20, 30, 40]
POINT_TOTALS = [40, 50, 60, 70, 80]

FLAME = "#f77f00"
COURT = "#003049"
FROST = "#669bbc"
PAPER = "#fdf0d5"
DEEP_RED = "#c1121f"


def getScorerGames():
    if UPDATE_DATA:
        seasons = []
        for season in range(2002, LAST_SEASON + 1):
            raw = pd.read_csv(DATA_URL + str(season) + ".csv", low_memory=False)
            raw = raw[(raw["season_type"] == 2) & raw["team_id"].between(1, 30) & (raw["minutes"] > 0)]
            games = raw.groupby("athlete_id")["points"].agg(["mean", "size"])
            keep = games.index[(games["mean"] >= MIN_AVERAGE) & (games["size"] >= MIN_GAMES)]
            raw = raw[raw["athlete_id"].isin(keep)]
            seasons.append(pd.DataFrame({"date": raw["game_date"], "season": raw["season"], "playerId": raw["athlete_id"], "player": raw["athlete_display_name"],
                                         "team": raw["team_abbreviation"], "minutes": raw["minutes"].astype(int), "points": raw["points"].astype(int)}))
        pd.concat(seasons).sort_values(["date", "playerId"]).to_csv(DATA_FILE, index=False)
    return pd.read_csv(DATA_FILE, parse_dates=["date"])


def addSurprise(games):
    # leave the game itself out of the average, so an 81-point night doesn't raise its own bar
    grouped = games.groupby(["season", "playerId"])
    total = grouped["points"].transform("sum")
    count = grouped["points"].transform("size")
    games["average"] = (total - games["points"]) / (count - 1)
    games["surprise"] = games["points"] - games["average"]
    totalMinutes = grouped["minutes"].transform("sum")
    perMinute = (total - games["points"]) / (totalMinutes - games["minutes"])
    games["minuteSurprise"] = games["points"] - perMinute * games["minutes"]
    return games


def fitTail(losses, share):
    threshold = np.quantile(losses, 1 - share)
    excess = losses[losses > threshold] - threshold
    shape, location, scale = stats.genpareto.fit(excess, floc=0)
    return threshold, shape, scale, len(excess)


def tailQuantile(level, fit, n):
    threshold, shape, scale, nExceed = fit
    return threshold + scale / shape * (((n / nExceed) * (1 - level)) ** (-shape) - 1)


def tailShortfall(level, fit, n):
    threshold, shape, scale, nExceed = fit
    var = tailQuantile(level, fit, n)
    return var / (1 - shape) + (scale - shape * threshold) / (1 - shape)


def exceedProbability(size, fit, n):
    threshold, shape, scale, nExceed = fit
    if size <= threshold:
        return np.nan
    # a negative shape means the tail has a hard end point
    return nExceed / n * max(1 + shape * (size - threshold) / scale, 0) ** (-1 / shape)


def everyGames(probability):
    if np.isnan(probability):
        return np.nan
    return float("%.3g" % (1 / probability)) if probability > 0 else np.inf


def sideReport(label, moves):
    # moves are points past the player's average on this side (positive = extreme)
    n = len(moves)
    fit = fitTail(moves, TAIL_SHARE)
    mean = moves.mean()
    sd = moves.std(ddof=1)
    rows = []
    for level in LEVELS:
        rows.append({
            "side": label,
            "level": format(level * 100, "g") + "%",
            "normalVar": round(stats.norm.ppf(level, mean, sd), 1),
            "actualVar": round(np.quantile(moves, level), 1),
            "evtVar": round(tailQuantile(level, fit, n), 1),
            "actualEs": round(moves[moves >= np.quantile(moves, level)].mean(), 1),
            "evtEs": round(tailShortfall(level, fit, n), 1),
        })
    frequencyRows = []
    for size in MOVE_SIZES:
        count = int((moves >= size).sum())
        frequencyRows.append({
            "side": label,
            "move": ("-" if label == "cold" else "+") + str(size),
            "games": count,
            "actualOnceEvery": round(n / count) if count > 0 else np.nan,
            "evtOnceEvery": everyGames(exceedProbability(size, fit, n)),
            "normalOnceEvery": everyGames(stats.norm.sf(size, mean, sd)),
        })
    return fit, rows, frequencyRows


def bigGameTable(games, fit, ratioFit):
    # add up each player's own chance of reaching the total, given his average
    n = len(games)
    sd = games["surprise"].std()
    threshold = fit[0]
    ratios = games["points"] / games["average"]
    rows = []
    for total in POINT_TOTALS:
        needed = total - games["average"]
        # only games where the total sits past the EVT threshold can use the fit
        inTail = needed > threshold
        evt = sum(exceedProbability(size, fit, n) for size in needed[inTail]) + (games["surprise"][~inTail] >= needed[~inTail]).sum()
        # second version: the tail of points as a multiple of his average, so a 35 ppg scorer swings wider than a 20 ppg one
        multiple = total / games["average"]
        ratioTail = multiple > ratioFit[0]
        evtRatio = sum(exceedProbability(size, ratioFit, n) for size in multiple[ratioTail]) + (ratios[~ratioTail] >= multiple[~ratioTail]).sum()
        rows.append({"points": str(total) + "+", "actualGames": int((games["points"] >= total).sum()), "evtGames": round(evt, 1), "evtScaledGames": round(evtRatio, 1), "normalGames": float("%.2g" % stats.norm.sf(needed, 0, sd).sum())})
    return pd.DataFrame(rows).set_index("points")


def plotTails(surprises, coldFit, hotFit):
    n = len(surprises)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, moves, fit, label, colorValue, top in [(axes[0], -surprises, coldFit, "Cold nights (hurts his own team)", COURT, 40), (axes[1], surprises, hotFit, "Explosions (hurts the defense)", FLAME, 60)]:
        threshold, shape, scale, nExceed = fit
        ordered = np.sort(moves)[::-1]
        survival = np.arange(1, n + 1) / n
        mask = ordered > threshold * 0.7
        grid = np.linspace(threshold, top, 300)
        ax.scatter(ordered[mask], survival[mask], s=10, color=colorValue, alpha=0.7, label="actual games")
        ax.plot(grid, [exceedProbability(g, fit, n) if g > threshold else nExceed / n for g in grid], color=colorValue, linewidth=2, label="EVT fit, xi = " + str(round(shape, 2)))
        ax.plot(grid, stats.norm.sf(grid, moves.mean(), moves.std()), color=DEEP_RED, linewidth=1.5, linestyle="--", label="normal curve")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 0.2)
        ax.set_xlabel("Points " + ("below" if top == 40 else "above") + " his average")
        ax.set_title(label)
        ax.legend(loc="upper right" if top == 60 else "lower left", frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Share of games this extreme or more")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "tails.png"), dpi=150)
    plt.close(fig)


def plotEra(games):
    bySeason = games[games["season"] < LAST_SEASON].groupby("season").agg(scorers=("playerId", "nunique"), explosions=("surprise", lambda s: (s >= 20).mean() * 100))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].bar(bySeason.index, bySeason["explosions"], color=FLAME)
    axes[0].set_ylabel("Games 20+ above average (%)")
    axes[0].set_title("How often a scorer explodes")
    axes[1].bar(bySeason.index, bySeason["scorers"], color=COURT)
    axes[1].set_ylabel("Players averaging 20+")
    axes[1].set_title("How many scorers there are")
    for ax in axes:
        ax.set_xlabel("Season ending")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "by_season.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
                         "text.color": COURT, "axes.labelcolor": COURT, "xtick.color": COURT, "ytick.color": COURT})
    games = addSurprise(getScorerGames())
    surprises = games["surprise"].to_numpy()
    print("Games: " + str(len(games)) + " by " + str(games["playerId"].nunique()) + " scorers (" + str(games["date"].min().date()) + " to " + str(games["date"].max().date()) + "), " + str(round(len(games) / (games["season"].nunique() - 1 + 0.4))) + " a season")
    print("Spread " + str(round(surprises.std(), 2)) + " points, excess kurtosis " + str(round(stats.kurtosis(surprises), 2)) + ", skew " + str(round(stats.skew(surprises), 2)))

    coldFit, coldRows, coldFreq = sideReport("cold", -surprises)
    hotFit, hotRows, hotFreq = sideReport("hot", surprises)
    print()
    print("Tail shape xi: cold nights " + str(round(coldFit[1], 3)) + ", explosions " + str(round(hotFit[1], 3)))
    riskTable = pd.DataFrame(coldRows + hotRows)
    frequencyTable = pd.DataFrame(coldFreq + hotFreq)
    print()
    print(riskTable.to_string(index=False))
    print()
    print(frequencyTable.to_string(index=False))
    riskTable.to_csv(os.path.join(OUTPUT_FOLDER, "var_es.csv"), index=False)
    frequencyTable.to_csv(os.path.join(OUTPUT_FOLDER, "move_frequency.csv"), index=False)

    ratioFit = fitTail((games["points"] / games["average"]).to_numpy(), TAIL_SHARE)
    bigGames = bigGameTable(games, hotFit, ratioFit)
    print()
    print("Big games: actual count vs what each model expects from the same player-games")
    print(bigGames.to_string())
    print("Tail shape of points as a multiple of average: " + str(round(ratioFit[1], 3)))
    bigGames.to_csv(os.path.join(OUTPUT_FOLDER, "big_games.csv"))

    print()
    print("Biggest explosions:")
    top = games.nlargest(8, "surprise")
    for row in top.itertuples():
        print("  " + str(row.date.date()) + " " + row.player + " " + str(row.points) + " points (average " + str(round(row.average, 1)) + ", " + str(row.minutes) + " minutes), EVT once every " + str(everyGames(exceedProbability(row.surprise, hotFit, len(games)))) + " games, normal " + str(everyGames(stats.norm.sf(row.surprise, 0, surprises.std()))))

    month = games["date"].dt.month
    extreme = games["surprise"] >= games["surprise"].quantile(0.99)
    print()
    print("Share of games that are 1%-type explosions: Oct-Dec " + str(round(extreme[month.isin([10, 11, 12])].mean() * 100, 2)) + "%, Jan-Feb " + str(round(extreme[month.isin([1, 2])].mean() * 100, 2)) + "%, Mar-Apr " + str(round(extreme[month.isin([3, 4])].mean() * 100, 2)) + "%")
    for label, start, end in [("2002-2015", 2002, 2015), ("2016-2027", 2016, 2027)]:
        era = games[games["season"].between(start, end)]
        fit = fitTail(era["surprise"].to_numpy(), TAIL_SHARE)
        print(label + ": spread " + str(round(era["surprise"].std(), 2)) + ", 20+ above average in " + str(round((era["surprise"] >= 20).mean() * 100, 2)) + "% of games, 50+ points " + str(int((era["points"] >= 50).sum())) + " times in " + str(len(era)) + " games, xi " + str(round(fit[1], 3)))

    # take playing time out: points against what his scoring rate gives for the minutes he played
    perMinute = games["minuteSurprise"].to_numpy()
    cold = games["surprise"] <= games["surprise"].quantile(0.01)
    hot = extreme
    print("Minutes: average " + str(round(games["minutes"].mean(), 1)) + ", on the coldest 1% of nights " + str(round(games["minutes"][cold].mean(), 1)) + ", on the hottest 1% " + str(round(games["minutes"][hot].mean(), 1)))
    print("After removing minutes: spread " + str(round(perMinute.std(), 2)) + ", xi cold " + str(round(fitTail(-perMinute, TAIL_SHARE)[1], 3)) + ", hot " + str(round(fitTail(perMinute, TAIL_SHARE)[1], 3)))
    # bootstrap the hot-tail shape by player, so one player's games stay together
    rng = np.random.default_rng(4)
    groups = [g["surprise"].to_numpy() for p, g in games.groupby("playerId")]
    shapes = []
    for run in range(200):
        picks = rng.integers(0, len(groups), len(groups))
        shapes.append(fitTail(np.concatenate([groups[i] for i in picks]), TAIL_SHARE)[1])
    print("Explosion xi, 90% bootstrap range: " + str(round(np.quantile(shapes, 0.05), 3)) + " to " + str(round(np.quantile(shapes, 0.95), 3)))

    plotTails(surprises, coldFit, hotFit)
    plotEra(games)


if __name__ == "__main__":
    main()
