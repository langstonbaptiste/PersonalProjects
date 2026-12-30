'''
Hidden Playing Styles
Langston Baptiste

Question: a match box score has a dozen numbers per team. How many real differences between teams are
hiding in them, what are they, and do they say more about the future than the league table does?

This is factor risk modeling on soccer. A stock's return mixes a few hidden drivers with noise. So does
a team's stat line. A linear autoencoder squeezes the 14 stats through a small bottleneck and rebuilds
them, which keeps the shared structure and drops the noise.

Steps
    1. Average 14 stats for every team in every half season, five leagues, 2006-07 to 2026-27
    2. Fit the autoencoder with its closed-form solution (SVD), then train the same thing by gradient
       descent to confirm both land in the same place
    3. Pick the number of factors on seasons held out of training
    4. Explain each factor with exact Shapley values, checked against the brute-force definition
    5. Stability: refit on random halves of the data and see whether the factors come back
    6. Does it help? Forecast second-half points from first-half factors, raw stats, or the table

Fit on 2006-07 to 2015-16, tested on 2016-17 onward.
Data: the datasets/football-datasets project on GitHub. Set UPDATE_DATA = True to download the latest matches.
'''

import os
import itertools
import math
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
TRAIN_END = 2015
MIN_MATCHES = 12
STABILITY_RUNS = 200
SEED = 21
STATS = {"goals": "Goals", "shots": "Shots", "onTarget": "Shots on target", "corners": "Corners", "fouls": "Fouls", "yellows": "Yellow cards", "reds": "Red cards"}
FEATURES = [side + stat for side in ["", "opp_"] for stat in STATS]
LABELS = {**{s: l for s, l in STATS.items()}, **{"opp_" + s: "Opponent " + l.lower() for s, l in STATS.items()}}

PAPER = "#f8f9fa"
INK = "#212529"
BLUE = "#0077b6"
ACCENT = "#d00000"
GREEN = "#52b788"
GREY = "#adb5bd"


def getMatches():
    if UPDATE_DATA:
        parts = []
        for league, name in LEAGUES.items():
            for season in range(FIRST_SEASON, LAST_SEASON + 1):
                code = str(season)[2:] + str(season + 1)[2:]
                raw = pd.read_csv(DATA_URL + name + "/season-" + code + ".csv").dropna(subset=["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"])
                parts.append(pd.DataFrame({"date": raw["Date"], "season": season, "league": league, "home": raw["HomeTeam"], "away": raw["AwayTeam"], "homeGoals": raw["FTHG"].astype(int), "awayGoals": raw["FTAG"].astype(int),
                                           "homeShots": raw["HS"], "awayShots": raw["AS"], "homeOnTarget": raw["HST"], "awayOnTarget": raw["AST"], "homeCorners": raw["HC"], "awayCorners": raw["AC"],
                                           "homeFouls": raw["HF"], "awayFouls": raw["AF"], "homeYellows": raw["HY"], "awayYellows": raw["AY"], "homeReds": raw["HR"], "awayReds": raw["AR"]}))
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


def halfSeasons(matches):
    # one row per team per half season, each stat measured against that league and season's average
    names = {"goals": "Goals", "shots": "Shots", "onTarget": "OnTarget", "corners": "Corners", "fouls": "Fouls", "yellows": "Yellows", "reds": "Reds"}
    parts = []
    for side, other in [("home", "away"), ("away", "home")]:
        part = matches[["date", "season", "league"]].copy()
        part["team"] = matches[side]
        for stat, name in names.items():
            part[stat] = matches[side + name]
            part["opp_" + stat] = matches[other + name]
        margin = matches[side + "Goals"] - matches[other + "Goals"]
        part["points"] = np.where(margin > 0, 3, np.where(margin == 0, 1, 0))
        parts.append(part)
    rows = pd.concat(parts).sort_values(["league", "season", "team", "date"], kind="stable")
    number = rows.groupby(["league", "season", "team"]).cumcount()
    length = rows.groupby(["league", "season"])["team"].transform(lambda t: 2 * (t.nunique() - 1))
    rows["half"] = np.where(number < length / 2, 1, 2)
    table = rows.groupby(["league", "season", "team", "half"]).agg({**{f: "mean" for f in FEATURES}, "points": "mean", "date": "size"}).rename(columns={"date": "matches"}).reset_index()
    table = table[table["matches"] >= MIN_MATCHES].copy()
    average = table.groupby(["league", "season"])[FEATURES].transform("mean")
    table[FEATURES] = table[FEATURES] - average
    return table.reset_index(drop=True)


def fitAutoencoder(x, factors):
    # the best rank-k reconstruction of centered data is a projection onto its top singular vectors
    bias = x.mean(axis=0)
    left, sizes, right = np.linalg.svd(x - bias, full_matrices=False)
    encoder = right[:factors].T
    return encoder, bias, sizes


def rebuild(x, encoder, bias):
    return (x - bias) @ encoder @ encoder.T + bias


def trainByGradient(x, factors, steps=6000, rate=0.05):
    # the same autoencoder trained the slow way, from random weights
    rng = np.random.default_rng(SEED)
    centered = x - x.mean(axis=0)
    encoder = 0.1 * rng.standard_normal((x.shape[1], factors))
    decoder = 0.1 * rng.standard_normal((factors, x.shape[1]))
    for step in range(steps):
        code = centered @ encoder
        miss = code @ decoder - centered
        decoderSlope = code.T @ miss / len(x)
        encoderSlope = centered.T @ miss @ decoder.T / len(x)
        decoder -= rate * decoderSlope
        encoder -= rate * encoderSlope
    return encoder @ decoder


def explained(x, encoder, bias):
    return 1 - ((x - rebuild(x, encoder, bias)) ** 2).sum() / ((x - bias) ** 2).sum()


def shapleyLinear(x, weights, bias):
    # for a linear factor the exact Shapley value of a stat is its weight times its distance from average
    return (x - bias) * weights


def shapleyBruteForce(row, weights, bias):
    # the textbook definition: average the change from adding each stat over every possible coalition
    n = len(row)
    values = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for size in range(n):
            share = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            for group in itertools.combinations(others, size):
                filled = bias.copy()
                filled[list(group)] = row[list(group)]
                before = (filled - bias) @ weights
                filled[i] = row[i]
                values[i] += share * ((filled - bias) @ weights - before)
    return values


def factorStability(x, encoder, factors):
    # refit on random halves: does each factor come back pointing the same way?
    rng = np.random.default_rng(SEED)
    matches = []
    for run in range(STABILITY_RUNS):
        rows = rng.permutation(len(x))[:len(x) // 2]
        again, bias, sizes = fitAutoencoder(x[rows], factors)
        matches.append(np.abs((again * encoder).sum(axis=0)))
    return np.array(matches)


def forecastPoints(train, test, encoder, bias, scale):
    # first-half numbers in, second-half points per match out
    def inputs(table, kind):
        x = table[FEATURES].to_numpy() / scale
        if kind == "table only":
            return table[["points"]].to_numpy()
        if kind == "14 raw stats":
            return x
        if kind == "goal difference":
            return (table["goals"] - table["opp_goals"]).to_numpy()[:, None]
        codes = (x - bias) @ encoder
        if kind == "factors":
            return codes
        return np.column_stack([codes, table["points"]])

    rows = []
    errors = {}
    for kind in ["table only", "goal difference", "14 raw stats", "factors", "factors and table"]:
        a = np.column_stack([np.ones(len(train)), inputs(train, kind)])
        b = np.column_stack([np.ones(len(test)), inputs(test, kind)])
        coef = np.linalg.lstsq(a, train["nextPoints"].to_numpy(), rcond=None)[0]
        predicted = b @ coef
        errors[kind] = (test["nextPoints"].to_numpy() - predicted) ** 2
        rows.append({"input": kind, "numbers": a.shape[1] - 1, "rmseTrain": round(np.sqrt(np.mean((train["nextPoints"].to_numpy() - a @ coef) ** 2)), 4), "rmseTest": round(np.sqrt(errors[kind].mean()), 4),
                     "correlation": round(np.corrcoef(predicted, test["nextPoints"])[0, 1], 3)})
    return pd.DataFrame(rows).set_index("input"), errors


def plotFactors(encoder, names):
    setChartStyle()
    factors = encoder.shape[1]
    fig, axes = plt.subplots(1, factors, figsize=(3.6 * factors + 1.5, 5.4), sharey=True)
    y = np.arange(len(FEATURES))
    for k, ax in enumerate(axes):
        ax.barh(y, encoder[:, k], color=[BLUE if v > 0 else ACCENT for v in encoder[:, k]])
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_title(names[k], fontsize=10)
        ax.set_xlim(-0.85, 0.85)
        ax.set_xlabel("Weight")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[f] for f in FEATURES])
    axes[0].invert_yaxis()
    saveChart(fig, "factors.png")


def plotMap(current, names, league):
    setChartStyle()
    part = current[current["league"] == league]
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ax.scatter(part["factor1"], part["factor2"], color=BLUE, s=40)
    for row in part.itertuples():
        ax.annotate(row.team, (row.factor1, row.factor2), xytext=(5, 4), textcoords="offset points", fontsize=9)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_title(league + " 2026-27 so far, on the two biggest factors")
    saveChart(fig, "style_map.png")


def main():
    table = halfSeasons(getMatches())
    train = table[table["season"] <= TRAIN_END]
    test = table[table["season"] > TRAIN_END]
    scale = train[FEATURES].std().to_numpy()
    xTrain = train[FEATURES].to_numpy() / scale
    xTest = test[FEATURES].to_numpy() / scale
    print("Half seasons: " + str(len(table)) + " (" + str(len(train)) + " to fit, " + str(len(test)) + " held out), " + str(len(FEATURES)) + " stats each")

    # how many factors? a real one has to beat the same data with its links shuffled away
    rng = np.random.default_rng(SEED)
    encoder, bias, sizes = fitAutoencoder(xTrain, len(FEATURES))
    share = sizes ** 2 / (sizes ** 2).sum() * 100
    shuffled = []
    for run in range(100):
        fake = np.column_stack([rng.permutation(xTrain[:, j]) for j in range(xTrain.shape[1])])
        fakeSizes = fitAutoencoder(fake, 1)[2]
        shuffled.append(fakeSizes ** 2 / (fakeSizes ** 2).sum() * 100)
    limit = np.quantile(shuffled, 0.95, axis=0)
    rows = []
    for k in range(1, 9):
        part, bias, sizes = fitAutoencoder(xTrain, k)
        rows.append({"factors": k, "explainedTrain": round(explained(xTrain, part, bias) * 100, 1), "explainedHeldOut": round(explained(xTest, part, bias) * 100, 1), "thisFactor": round(share[k - 1], 1), "shuffledLimit": round(limit[k - 1], 1)})
    sizeTable = pd.DataFrame(rows).set_index("factors")
    print()
    print(sizeTable.to_string())
    sizeTable.to_csv(os.path.join(OUTPUT_FOLDER, "how_many_factors.csv"))
    keep = int(np.argmax(share <= limit))
    print("Factors that beat shuffled data: " + str(keep))

    encoder, bias, sizes = fitAutoencoder(xTrain, keep)
    # flip signs so a higher score reads as more of the thing, using the largest weight
    encoder = encoder * np.sign(encoder[np.abs(encoder).argmax(axis=0), np.arange(keep)])
    slow = trainByGradient(xTrain, keep)
    print("Largest gap between the closed-form and gradient-trained reconstruction weights: " + str(round(np.abs(slow - encoder @ encoder.T).max(), 5)))

    weights = pd.DataFrame(encoder, index=[LABELS[f] for f in FEATURES], columns=["factor" + str(k + 1) for k in range(keep)])
    print()
    print(weights.round(2).to_string())
    stability = factorStability(xTrain, encoder, keep)
    print("Match when refit on random halves (1 = identical), median and worst 5%: " + ", ".join("factor" + str(k + 1) + " " + str(round(np.median(stability[:, k]), 3)) + " / " + str(round(np.quantile(stability[:, k], 0.05), 3)) for k in range(keep)))
    later = fitAutoencoder(xTest, keep)[0]
    overlap = np.linalg.svd(encoder.T @ later)[1]
    print("Overlap between factors fit on 2006-2015 and on 2016-2026 (1 = same): " + ", ".join(str(round(v, 3)) for v in overlap))

    # Shapley values: closed form against brute force on one team (8 stats, since every coalition of 14 is slow)
    codes = (xTest - bias) @ encoder
    sample = xTest[0]
    small = list(range(8))
    brute = shapleyBruteForce(sample[small], encoder[small, 0], bias[small])
    print("Shapley check on 8 stats, largest gap between formula and brute force: " + format(np.abs(brute - shapleyLinear(sample, encoder[:, 0], bias)[small]).max(), ".1e"))
    importance = pd.DataFrame({"factor" + str(k + 1): np.abs(shapleyLinear(xTest, encoder[:, k], bias)).mean(axis=0) for k in range(keep)}, index=[LABELS[f] for f in FEATURES])
    importance = importance / importance.sum() * 100
    print()
    print("Share of each factor that comes from each stat, by Shapley value (%):")
    print(importance.round(1).to_string())
    weights.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "factor_weights.csv"))
    importance.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "shapley_importance.csv"))

    # which factors last from one half of the season to the next?
    allCodes = pd.DataFrame((table[FEATURES].to_numpy() / scale - bias) @ encoder, columns=weights.columns)
    full = pd.concat([table, allCodes], axis=1)
    first = full[full["half"] == 1]
    second = full[full["half"] == 2][["league", "season", "team", "points"] + list(weights.columns)]
    pairs = first.merge(second, on=["league", "season", "team"], suffixes=("", "Next")).rename(columns={"pointsNext": "nextPoints"})
    print()
    print("First half to second half of the same season, correlation: points " + str(round(pairs["points"].corr(pairs["nextPoints"]), 2)) + ", " + ", ".join(c + " " + str(round(pairs[c].corr(pairs[c + "Next"]), 2)) for c in weights.columns))
    print("Correlation with points in the same half: " + ", ".join(c + " " + str(round(full[c].corr(full["points"]), 2)) for c in weights.columns))

    forecast, errors = forecastPoints(pairs[pairs["season"] <= TRAIN_END], pairs[pairs["season"] > TRAIN_END], encoder, bias, scale)
    print()
    print("Forecasting second-half points per match, " + str((pairs["season"] > TRAIN_END).sum()) + " held-out team seasons:")
    print(forecast.to_string())
    forecast.to_csv(os.path.join(OUTPUT_FOLDER, "forecast_test.csv"))
    for kind in ["table only", "14 raw stats"]:
        gap = errors[kind] - errors["factors"]
        print("Squared error saved by factors over " + kind + ": " + str(round(gap.mean(), 4)) + ", standard error " + str(round(gap.std() / np.sqrt(len(gap)), 4)))

    current = full[full["season"] == LAST_SEASON]
    print()
    print("2026-27 so far, highest and lowest on each factor:")
    for c in weights.columns:
        ordered = current.sort_values(c)
        print("  " + c + ": high " + ", ".join(ordered["team"].tail(4)[::-1]) + "; low " + ", ".join(ordered["team"].head(4)))
    current[["league", "team", "matches", "points"] + list(weights.columns)].round(2).to_csv(os.path.join(OUTPUT_FOLDER, "teams_2026_27.csv"), index=False)
    names = NAMES[:keep] + ["Factor " + str(k + 1) for k in range(len(NAMES), keep)]
    plotFactors(encoder, names)
    plotMap(current, names, "Premier League")


# what I call each factor after reading its weights
NAMES = ["Dominance", "Rough matches", "Fouls more, allows less"]


if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    main()
