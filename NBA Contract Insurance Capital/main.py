'''
NBA Contract Insurance Capital
Langston Baptiste

Question: an insurer covers the 150 biggest NBA contracts of 2026-27 against long injuries. How much
capital does it need, and how much does the standard credit formula miss?

An injured player on a guaranteed contract works like a defaulted loan. The salary is the exposure,
the chance he misses half the season is the default probability, and the payout is the loss.

Model: one-factor Gaussian copula (Vasicek), the model behind Basel's bank capital formula. Every
player's health depends on one shared season factor plus his own luck.

Steps
    1. Measure the chance of missing more than half a season from 22 seasons of box scores, by how much
       the player appeared the season before (his "rating")
    2. Measure how much bad seasons cluster, which gives the correlation
    3. Simulate 200,000 seasons on the real 2026-27 salaries
    4. Compare with the Basel-style formula, which assumes infinitely many small contracts
    5. Sensitivity: equal salaries, higher correlation, a bad injury season

Policy: pays 80% of salary for every game missed past the 41st, the shape of the NBA's league-wide program.

Data: ESPN box scores (sportsdataverse-data project on GitHub) and 2026-27 salaries from Basketball-Reference
(via the nba-underpaid project on GitHub). Set UPDATE_DATA = True to rebuild the games file.
'''

import os
import unicodedata
import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib.pyplot as plt


UPDATE_DATA = False
DATA_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_"
SCENARIOS = 200000
SEED = 5
CONTRACTS = 150                   # five per team
COVERED = 0.80
DEDUCTIBLE = 0.50                 # share of the season missed before the policy pays
CONFIDENCE = 0.999
HIGH_CORRELATION = 0.03          # stress case: a season factor far stronger than the data shows
MIN_MINUTES = 24                  # a rotation player the season before
FIRST_SEASON = 2004               # seasons are named by the year they end
LAST_SEASON = 2026
RATINGS = {"A (played 85%+)": (0.85, 1.01), "B (70 to 85%)": (0.70, 0.85), "C (50 to 70%)": (0.50, 0.70), "D (under 50%)": (0.0, 0.50)}
FOLDER = os.path.dirname(os.path.abspath(__file__))
GAMES_FILE = os.path.join(FOLDER, "data", "gamesPlayed.csv")
SALARY_FILE = os.path.join(FOLDER, "data", "salaries2027.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
PAPER = "#ffffff"
INK = "#1b263b"
BLUE = "#415a77"
ACCENT = "#e76f51"
GREEN = "#2a9d8f"
GREY = "#a3a3a3"


def updateData():
    parts = []
    for season in range(FIRST_SEASON - 1, LAST_SEASON + 2):
        box = pd.read_csv(DATA_URL + str(season) + ".csv", low_memory=False)
        box = box[(box["season_type"] == 2) & box["team_id"].between(1, 30)]
        teamGames = box.groupby("team_id")["game_id"].nunique().median()
        played = box[box["minutes"] > 0].groupby("athlete_id").agg(player=("athlete_display_name", "last"), games=("game_id", "nunique"), minutes=("minutes", "mean")).reset_index()
        played.insert(0, "season", season)
        played["seasonGames"] = int(teamGames)
        parts.append(played)
    pd.concat(parts).round(1).to_csv(GAMES_FILE, index=False)


def setChartStyle():
    plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold", "legend.frameon": False})


def saveChart(fig, fileName):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def ratingOf(share):
    for rating, (low, high) in RATINGS.items():
        if low <= share < high:
            return rating


def buildHistory(games):
    # every rotation player, and how much of the next season he missed
    share = games.set_index(["athlete_id", "season"])["games"] / games.set_index(["athlete_id", "season"])["seasonGames"]
    share = share.clip(upper=1)
    lastSeen = games.groupby("athlete_id")["season"].max()
    rows = []
    for row in games[(games["season"].between(FIRST_SEASON - 1, LAST_SEASON - 1)) & (games["minutes"] >= MIN_MINUTES) & (games["games"] >= 10)].itertuples():
        nextSeason = row.season + 1
        if (row.athlete_id, nextSeason) in share.index:
            nextShare = share.loc[(row.athlete_id, nextSeason)]
        elif lastSeen[row.athlete_id] > nextSeason:
            # sat out the whole season and came back later: a full miss
            nextShare = 0.0
        else:
            # never came back: retired or left the league, not an insured injury we can see
            continue
        rows.append({"season": nextSeason, "player": row.player, "rating": ratingOf(share.loc[(row.athlete_id, row.season)]), "missed": 1 - nextShare})
    history = pd.DataFrame(rows)
    history["default"] = history["missed"] > DEDUCTIBLE
    # payout as a share of salary: 80% of every game past the halfway mark
    history["payout"] = COVERED * (history["missed"] - DEDUCTIBLE).clip(lower=0)
    return history


def estimateCorrelation(history):
    # bad seasons cluster: compare the season-to-season spread in default rates with what pure luck would give
    # adjusted for each season's rating mix
    pds = history.groupby("rating")["default"].mean()
    expected = history["rating"].map(pds)
    bySeason = pd.DataFrame({"actual": history["default"], "expected": expected, "luck": expected * (1 - expected)}).groupby(history["season"]).agg({"actual": "mean", "expected": "mean", "luck": "sum"})
    counts = history.groupby("season").size()
    luckVar = (bySeason["luck"] / counts ** 2).mean()
    spreadVar = ((bySeason["actual"] - bySeason["expected"]) ** 2).mean()
    extraVar = max(spreadVar - luckVar, 0)
    average = history["default"].mean()
    cutoff = stats.norm.ppf(average)

    def gap(rho):
        joint = stats.multivariate_normal.cdf([cutoff, cutoff], cov=[[1, rho], [rho, 1]])
        return joint - average ** 2 - extraVar

    rho = optimize.brentq(gap, 1e-6, 0.5) if extraVar > 1e-7 else 0.0
    return rho, np.sqrt(spreadVar), np.sqrt(luckVar), bySeason


def plainName(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower().replace(".", "").replace("'", "").replace("-", " ")
    for suffix in [" jr", " sr", " iii", " ii", " iv"]:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name


def buildBook(games, pds):
    # rookies have no NBA record to rate, so they are left out
    known = set(games["player"].map(plainName)[games["season"] <= LAST_SEASON])
    salaries = pd.read_csv(SALARY_FILE)
    salaries = salaries[salaries["player"].map(plainName).isin(known)].nlargest(CONTRACTS, "salary").copy()
    last = games[games["season"] == LAST_SEASON].copy()
    last["key"] = last["player"].map(plainName)
    last = last.drop_duplicates("key").set_index("key")
    keys = salaries["player"].map(plainName)
    salaries["lastShare"] = (keys.map(last["games"]) / last["seasonGames"].iloc[0]).clip(upper=1)
    # not in last season's box scores at all: he missed the whole season
    noGames = salaries["lastShare"].isna()
    salaries["lastShare"] = salaries["lastShare"].fillna(0)
    salaries["rating"] = salaries["lastShare"].map(ratingOf)
    salaries["pd"] = salaries["rating"].map(pds)
    return salaries.reset_index(drop=True), salaries.loc[noGames, "player"].tolist()


def formulaCapital(pd_, lgd, rho):
    # the Vasicek formula behind Basel's capital rule, per $1 of salary
    conditionalPd = stats.norm.cdf((stats.norm.ppf(pd_) + np.sqrt(rho) * stats.norm.ppf(CONFIDENCE)) / np.sqrt(1 - rho))
    return lgd * (conditionalPd - pd_)


def simulateLosses(book, payouts, rho, pdScale=1.0, keepRatings=False):
    rng = np.random.default_rng(SEED)
    cutoffs = stats.norm.ppf(np.minimum(book["pd"].to_numpy() * pdScale, 0.99))
    exposures = book["salary"].to_numpy()
    losses = np.zeros(SCENARIOS)
    byRating = {rating: np.zeros(SCENARIOS) for rating in RATINGS} if keepRatings else None
    chunk = 20000
    for start in range(0, SCENARIOS, chunk):
        season = rng.standard_normal((chunk, 1))
        own = rng.standard_normal((chunk, len(book)))
        hurt = (np.sqrt(rho) * season + np.sqrt(1 - rho) * own) < cutoffs
        # each long injury draws its payout from the real ones
        severity = payouts[rng.integers(0, len(payouts), hurt.shape)]
        loss = hurt * severity * exposures
        losses[start:start + chunk] = loss.sum(axis=1)
        if keepRatings:
            for rating in RATINGS:
                byRating[rating][start:start + chunk] = loss[:, (book["rating"] == rating).to_numpy()].sum(axis=1)
    return losses, byRating


def summarize(losses, label, bookSize):
    expectedLoss = losses.mean()
    var = np.quantile(losses, CONFIDENCE)
    return {
        "case": label,
        "expectedLoss": round(expectedLoss / 1e6, 1),
        "var999": round(var / 1e6, 1),
        "es999": round(losses[losses >= var].mean() / 1e6, 1),
        "capital": round((var - expectedLoss) / 1e6, 1),
        "capitalPct": round((var - expectedLoss) / bookSize * 100, 2),
    }


def plotLossDistribution(losses, formulaK, expectedLoss):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(losses / 1e6, bins=150, color=BLUE, alpha=0.85)
    var = np.quantile(losses, CONFIDENCE)
    ax.axvline(expectedLoss / 1e6, color=GREEN, linewidth=1.8, label="expected payout $" + str(round(expectedLoss / 1e6)) + "M")
    ax.axvline((formulaK + expectedLoss) / 1e6, color=INK, linewidth=1.5, linestyle="--", label="99.9% season (formula) $" + str(round((formulaK + expectedLoss) / 1e6)) + "M")
    ax.axvline(var / 1e6, color=ACCENT, linewidth=1.8, label="99.9% season (simulated) $" + str(round(var / 1e6)) + "M")
    ax.set_yscale("log")
    ax.set_xlabel("Payouts in one season on the 150 biggest contracts (millions)")
    ax.set_ylabel("Simulated seasons (log scale)")
    ax.set_title("What a season of injuries costs the insurer")
    ax.set_xlim(-110, None)
    ax.legend(loc="upper left")
    saveChart(fig, "loss_distribution.png")


def plotSeasons(bySeason):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(bySeason.index, bySeason["actual"] * 100, color=BLUE, label="actual")
    ax.plot(bySeason.index, bySeason["expected"] * 100, color=ACCENT, marker="o", markersize=4, linewidth=1.5, label="expected from last season's games")
    ax.set_xlabel("Season ending")
    ax.set_ylabel("Rotation players who missed half the season (%)")
    ax.set_title("Long absences are more common than they used to be")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left")
    saveChart(fig, "long_absences.png")


def main():
    if UPDATE_DATA:
        updateData()
    games = pd.read_csv(GAMES_FILE)
    history = buildHistory(games)
    pds = history.groupby("rating")["default"].mean()
    payouts = history.loc[history["default"], "payout"].to_numpy()
    lgd = payouts.mean()
    print("Player-seasons: " + str(len(history)) + " (2003-04 to 2025-26), " + str(round(history["default"].mean() * 100, 1)) + "% missed more than half the season")
    print("Average payout when that happens: " + str(round(lgd * 100, 1)) + "% of salary")
    rho, spread, luck, bySeason = estimateCorrelation(history)
    print("Season-to-season spread in the rate: " + str(round(spread * 100, 2)) + " points, luck alone gives " + str(round(luck * 100, 2)) + ". Implied correlation " + str(round(rho * 100, 1)) + "%")
    for label, start, end in [("2003-04 to 2012-13", 2004, 2013), ("2013-14 to 2025-26", 2014, 2026)]:
        era = history[history["season"].between(start, end)]
        print("  " + label + ": " + str(round(era["default"].mean() * 100, 1)) + "%")
    recent = history[history["season"].between(LAST_SEASON - 4, LAST_SEASON)]
    print("  last five seasons: " + str(round(recent["default"].mean() * 100, 1)) + "%")
    worst = (bySeason["actual"] / bySeason["expected"])
    print("Worst season: " + str(worst.idxmax()) + " at " + str(round(worst.max(), 2)) + "x its expected rate")

    book, noGames = buildBook(games, pds)
    bookSize = book["salary"].sum()
    print()
    print("Book: " + str(len(book)) + " contracts, $" + str(round(bookSize / 1e9, 2)) + "B, from $" + str(round(book["salary"].max() / 1e6, 1)) + "M to $" + str(round(book["salary"].min() / 1e6, 1)) + "M. Top 10 hold " + str(round(book["salary"].nlargest(10).sum() / bookSize * 100, 1)) + "%")
    print("No games in 2025-26: " + (", ".join(noGames) if len(noGames) > 0 else "none"))

    formulaK = np.sum(book["salary"] * formulaCapital(book["pd"].to_numpy(), lgd, rho))
    expected = np.sum(book["salary"] * book["pd"] * lgd)
    print("Expected payout $" + str(round(expected / 1e6, 1)) + "M, " + str(round(expected / bookSize * 100, 2)) + "% of salary")
    print("Formula capital: $" + str(round(formulaK / 1e6, 1)) + "M")

    losses, byRating = simulateLosses(book, payouts, rho, keepRatings=True)
    equalBook = book.assign(salary=book.groupby("rating")["salary"].transform("mean"))
    badSeason = worst.max()
    rows = [
        summarize(simulateLosses(equalBook, payouts, rho)[0], "equal salaries within each rating", bookSize),
        summarize(losses, "real salaries (base)", bookSize),
        summarize(simulateLosses(book, payouts, 0.0)[0], "no correlation", bookSize),
        summarize(simulateLosses(book, payouts, HIGH_CORRELATION)[0], "correlation of " + str(round(HIGH_CORRELATION * 100)) + "%", bookSize),
        summarize(simulateLosses(book, payouts, rho, pdScale=badSeason)[0], "injury rate x" + str(round(badSeason, 2)) + " (worst season on record)", bookSize),
    ]
    table = pd.DataFrame(rows).set_index("case")
    table["vsFormula"] = (table["capital"] / (formulaK / 1e6)).round(2)
    print()
    print(table.to_string())

    tail = losses >= np.quantile(losses, CONFIDENCE)
    ratingTable = pd.DataFrame({
        "historyCount": history.groupby("rating").size(),
        "pdPct": pds * 100,
        "contracts": book.groupby("rating").size(),
        "salaryShare": book.groupby("rating")["salary"].sum() / bookSize * 100,
        "expectedShare": pd.Series({r: byRating[r].mean() / losses.mean() * 100 for r in RATINGS}),
        "tailShare": pd.Series({r: byRating[r][tail].mean() / losses[tail].mean() * 100 for r in RATINGS}),
    }).loc[list(RATINGS.keys())]
    ratingTable["fairPremiumPct"] = pds * lgd * 100
    print()
    print(ratingTable.round(1).to_string())

    book["expectedPayout"] = book["salary"] * book["pd"] * lgd
    print()
    print("Most expensive contracts to insure:")
    print(book.nlargest(8, "expectedPayout")[["player", "team", "salary", "lastShare", "rating", "expectedPayout"]].round(2).to_string(index=False))

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    table.to_csv(os.path.join(OUTPUT_FOLDER, "capital_by_case.csv"))
    ratingTable.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "rating_mix.csv"))
    book.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "contract_book.csv"), index=False)
    plotLossDistribution(losses, formulaK, expected)
    plotSeasons(bySeason)


if __name__ == "__main__":
    main()
