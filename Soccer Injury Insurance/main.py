'''
Soccer Injury Insurance
Langston Baptiste

Question: an insurer covers the 150 highest-valued soccer players against long injuries. How much capital
does it need, how much does the standard credit formula miss, and did the model get 2025-26 right?

An injured player works like a defaulted loan. What he costs his club is the exposure, the chance of a
long injury is the default probability, and the payout is the loss.

Model: one-factor Gaussian copula (Vasicek), the model behind Basel's bank capital formula. Every
player's health depends on one shared season factor plus his own luck.

Steps
    1. Measure the chance of an injury longer than 28 days from real injury records, 2014-15 to 2024-25,
       by how many days the player missed the season before (his "rating")
    2. Measure how much bad seasons cluster, which gives the correlation
    3. Simulate 200,000 seasons for the 150 highest-valued players of July 2025
    4. Compare with the Basel-style formula, which assumes infinitely many small exposures
    5. Compare the forecast with what happened to those 150 players in 2025-26

Policy: pays a player's daily cost from day 29 of an injury, for up to 365 days, the shape of FIFA's Club
Protection Programme.

Data: Transfermarkt values and injuries, via the salimt/football-datasets project on GitHub.
'''

import os
import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib.pyplot as plt


SCENARIOS = 200000
SEED = 5
PLAYERS = 150
WAIT_DAYS = 28
MAX_DAYS = 365
DAILY_CAP = 20548                 # FIFA's cap in euros a day, used as one of the cases
YEARLY_COST = 0.20                # ASSUMPTION: a player costs his club a fifth of his value a year
CONFIDENCE = 0.999
HIGH_CORRELATION = 0.03           # stress case: a season factor far stronger than the data shows
FIRST_SEASON = 2014               # seasons are named by the year they start
TEST_SEASON = 2025
# not injuries
EXCLUDED = ["rest", "fitness", "corona", "quarantine", "suspen", "personal", "ill", "flu", "cold", "virus", "infection"]
RATINGS = {"A (no days missed)": (0, 1), "B (1 to 30 days)": (1, 31), "C (31 to 90 days)": (31, 91), "D (over 90 days)": (91, 10000)}
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
PAPER = "#ffffff"
INK = "#1b263b"
BLUE = "#415a77"
ACCENT = "#e76f51"
GREEN = "#2a9d8f"


def setChartStyle():
    plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold", "legend.frameon": False})


def saveChart(fig, fileName):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def ratingOf(days):
    for rating, (low, high) in RATINGS.items():
        if low <= days < high:
            return rating


def buildHistory():
    players = pd.read_csv(os.path.join(FOLDER, "data", "playerSeasons.csv"))
    injuries = pd.read_csv(os.path.join(FOLDER, "data", "injuries.csv"), parse_dates=["date"])
    reason = injuries["injury"].str.lower()
    injuries = injuries[~reason.apply(lambda r: any(r == word or r.startswith(word) for word in EXCLUDED))]
    # a season runs July to June
    injuries["season"] = injuries["date"].dt.year - (injuries["date"].dt.month < 7)
    injuries["paidDays"] = (injuries["days"].clip(upper=MAX_DAYS + WAIT_DAYS) - WAIT_DAYS).clip(lower=0)
    bySeason = injuries.groupby(["playerId", "season"]).agg(days=("days", "sum"), paidDays=("paidDays", "sum"))
    keys = pd.MultiIndex.from_arrays([players["playerId"], players["season"]])
    lastKeys = pd.MultiIndex.from_arrays([players["playerId"], players["season"] - 1])
    players["daysMissed"] = bySeason["days"].reindex(keys).fillna(0).to_numpy()
    players["paidDays"] = bySeason["paidDays"].reindex(keys).fillna(0).clip(upper=MAX_DAYS).to_numpy()
    players["lastDays"] = bySeason["days"].reindex(lastKeys).fillna(0).to_numpy()
    players["rating"] = players["lastDays"].map(ratingOf)
    players["claim"] = players["paidDays"] > 0
    players["payout"] = players["paidDays"] / 365
    return players[players["season"] >= FIRST_SEASON], injuries


def estimateCorrelation(history):
    # bad seasons cluster: compare the season-to-season spread in claim rates with what pure luck would give
    pds = history.groupby("rating")["claim"].mean()
    expected = history["rating"].map(pds)
    bySeason = pd.DataFrame({"actual": history["claim"], "expected": expected, "luck": expected * (1 - expected)}).groupby(history["season"]).agg({"actual": "mean", "expected": "mean", "luck": "sum"})
    counts = history.groupby("season").size()
    luckVar = (bySeason["luck"] / counts ** 2).mean()
    spreadVar = ((bySeason["actual"] - bySeason["expected"]) ** 2).mean()
    extraVar = max(spreadVar - luckVar, 0)
    average = history["claim"].mean()
    cutoff = stats.norm.ppf(average)

    def gap(rho):
        joint = stats.multivariate_normal.cdf([cutoff, cutoff], cov=[[1, rho], [rho, 1]])
        return joint - average ** 2 - extraVar

    rho = optimize.brentq(gap, 1e-6, 0.5) if extraVar > 1e-7 else 0.0
    return rho, np.sqrt(spreadVar), np.sqrt(luckVar), bySeason


def formulaCapital(pd_, lgd, rho):
    # the Vasicek formula behind Basel's capital rule, per euro of exposure
    conditionalPd = stats.norm.cdf((stats.norm.ppf(pd_) + np.sqrt(rho) * stats.norm.ppf(CONFIDENCE)) / np.sqrt(1 - rho))
    return lgd * (conditionalPd - pd_)


def simulateLosses(exposures, pds, payouts, rho, pdScale=1.0):
    rng = np.random.default_rng(SEED)
    cutoffs = stats.norm.ppf(np.minimum(pds * pdScale, 0.99))
    losses = np.zeros(SCENARIOS)
    chunk = 20000
    for start in range(0, SCENARIOS, chunk):
        season = rng.standard_normal((chunk, 1))
        own = rng.standard_normal((chunk, len(exposures)))
        hurt = (np.sqrt(rho) * season + np.sqrt(1 - rho) * own) < cutoffs
        # each long injury draws its length from the real ones
        severity = payouts[rng.integers(0, len(payouts), hurt.shape)]
        losses[start:start + chunk] = (hurt * severity) @ exposures
    return losses


def summarize(losses, label, bookSize):
    expectedLoss = losses.mean()
    var = np.quantile(losses, CONFIDENCE)
    return {"case": label, "expectedLoss": round(expectedLoss / 1e6, 1), "var999": round(var / 1e6, 1), "es999": round(losses[losses >= var].mean() / 1e6, 1),
            "capital": round((var - expectedLoss) / 1e6, 1), "capitalPct": round((var - expectedLoss) / bookSize * 100, 2)}


def plotLosses(losses, formulaK, actual):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(losses / 1e6, bins=150, color=BLUE, alpha=0.85)
    ax.axvline(losses.mean() / 1e6, color=GREEN, linewidth=1.8, label="expected payout \u20ac" + str(round(losses.mean() / 1e6)) + "M")
    ax.axvline(actual / 1e6, color="#e9c46a", linewidth=2.5, label="what 2025-26 really cost \u20ac" + str(round(actual / 1e6)) + "M")
    ax.axvline((formulaK + losses.mean()) / 1e6, color=INK, linewidth=1.5, linestyle="--", label="99.9% season (formula) \u20ac" + str(round((formulaK + losses.mean()) / 1e6)) + "M")
    ax.axvline(np.quantile(losses, CONFIDENCE) / 1e6, color=ACCENT, linewidth=1.8, label="99.9% season (simulated) \u20ac" + str(round(np.quantile(losses, CONFIDENCE) / 1e6)) + "M")
    ax.set_yscale("log")
    ax.set_xlim(0, losses.max() / 1e6 * 1.45)
    ax.set_xlabel("Payouts in one season on the 150 highest-valued players (millions of euros)")
    ax.set_ylabel("Simulated seasons (log scale)")
    ax.set_title("What a season of injuries costs the insurer")
    ax.legend(loc="upper right")
    saveChart(fig, "loss_distribution.png")


def plotRatings(table):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["chance"], width=0.38, color=BLUE, label="2014-15 to 2024-25")
    ax.bar(x + 0.2, table["chance2025"], width=0.38, color=ACCENT, label="2025-26 (not used in the model)")
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.set_ylabel("Players with an injury over 28 days (%)")
    ax.set_xlabel("Days missed the season before")
    ax.set_title("Last season's injuries predict this season's")
    ax.legend(loc="upper left")
    saveChart(fig, "claims_by_rating.png")


def main():
    players, injuries = buildHistory()
    history = players[players["season"] < TEST_SEASON]
    test = players[players["season"] == TEST_SEASON]
    pds = history.groupby("rating")["claim"].mean()
    payouts = history.loc[history["claim"], "payout"].to_numpy()
    lgd = payouts.mean()
    print("Player-seasons: " + str(len(history)) + " (2014-15 to 2024-25), players worth 15M euros or more")
    print("Chance of at least one injury over 28 days: " + str(round(history["claim"].mean() * 100, 1)) + "%, average paid days " + str(round(lgd * 365)) + " (" + str(round(lgd * 100, 1)) + "% of a year)")
    rho, spread, luck, bySeason = estimateCorrelation(history)
    print("Season-to-season spread in the rate: " + str(round(spread * 100, 2)) + " points, luck alone gives " + str(round(luck * 100, 2)) + ". Implied correlation " + str(round(rho * 100, 2)) + "%")
    print("Rate by season: " + ", ".join(str(s) + " " + str(round(v * 100)) + "%" for s, v in bySeason["actual"].items()))
    byAge = history.groupby(pd.cut(history["age"], [0, 22, 25, 28, 31, 50], right=False), observed=True)["claim"].mean() * 100
    print("By age: " + ", ".join(str(a) + " " + str(round(v, 1)) + "%" for a, v in byAge.items()))
    byPosition = history.groupby("position")["claim"].mean() * 100
    print("By position: " + ", ".join(str(a) + " " + str(round(v, 1)) + "%" for a, v in byPosition.items()))

    long = injuries[(injuries["paidDays"] > 0) & injuries["season"].between(FIRST_SEASON, TEST_SEASON - 1)]
    kinds = long.groupby("injury").agg(count=("days", "size"), medianDays=("days", "median")).sort_values("count", ascending=False)
    print()
    print("Most common long injuries:")
    print(kinds.head(8).to_string())
    kinds.head(25).to_csv(os.path.join(OUTPUT_FOLDER, "long_injuries.csv"))

    book = test.nlargest(PLAYERS, "value").reset_index(drop=True)
    book["exposure"] = book["value"] * YEARLY_COST
    book["pd"] = book["rating"].map(pds)
    exposures = book["exposure"].to_numpy()
    chances = book["pd"].to_numpy()
    bookSize = exposures.sum()
    print()
    print("Book: " + str(PLAYERS) + " players worth " + str(round(book["value"].sum() / 1e9, 2)) + "B euros, yearly cost " + str(round(bookSize / 1e6)) + "M. Top 10 hold " + str(round(np.sort(exposures)[-10:].sum() / bookSize * 100, 1)) + "%")
    formulaK = np.sum(exposures * formulaCapital(chances, lgd, max(rho, 1e-6)))
    losses = simulateLosses(exposures, chances, payouts, rho)
    capped = np.minimum(exposures, DAILY_CAP * 365)
    worst = (bySeason["actual"] / bySeason["expected"]).max()
    rows = [
        summarize(simulateLosses(np.full(PLAYERS, bookSize / PLAYERS), chances, payouts, rho), "every player costs the same", bookSize),
        summarize(losses, "real values (base)", bookSize),
        summarize(simulateLosses(capped, chances, payouts, rho), "FIFA's daily cap applied", bookSize),
        summarize(simulateLosses(exposures, chances, payouts, HIGH_CORRELATION), "correlation of " + str(round(HIGH_CORRELATION * 100)) + "%", bookSize),
        summarize(simulateLosses(exposures, chances, payouts, rho, pdScale=worst), "injury rate x" + str(round(worst, 2)) + " (worst season)", bookSize),
    ]
    table = pd.DataFrame(rows).set_index("case")
    table["vsFormula"] = (table["capital"] / (formulaK / 1e6)).round(2)
    print("Formula capital: " + str(round(formulaK / 1e6, 1)) + "M")
    print()
    print(table.to_string())
    table.to_csv(os.path.join(OUTPUT_FOLDER, "capital_by_case.csv"))

    ratingTable = pd.DataFrame({
        "history": history.groupby("rating").size(),
        "chance": (pds * 100).round(1),
        "chance2025": (test.groupby("rating")["claim"].mean() * 100).round(1),
        "inBook": book.groupby("rating").size(),
        "shareOfCost": (book.groupby("rating")["exposure"].sum() / bookSize * 100).round(1),
        "premium": (pds * lgd * 100).round(2),
    }).loc[list(RATINGS.keys())]
    print()
    print(ratingTable.to_string())
    ratingTable.to_csv(os.path.join(OUTPUT_FOLDER, "rating_mix.csv"))

    # the real test: what did these 150 players cost in 2025-26?
    actual = (book["exposure"] * book["payout"]).sum()
    print()
    print("2025-26, not used in the model: " + str(int(book["claim"].sum())) + " of 150 had a long injury, expected " + str(round(chances.sum(), 1)))
    print("Payout " + str(round(actual / 1e6, 1)) + "M against " + str(round(losses.mean() / 1e6, 1)) + "M expected. Share of simulated seasons that cost less: " + str(round((losses < actual).mean() * 100, 1)) + "%")
    print("All " + str(len(test)) + " players worth 15M or more: " + str(round(test["claim"].mean() * 100, 1)) + "% had a claim, model said " + str(round(test["rating"].map(pds).mean() * 100, 1)) + "%")
    book["cost"] = book["exposure"] * book["payout"]
    print()
    print("Biggest claims of 2025-26:")
    print(book.nlargest(8, "cost")[["player", "age", "value", "rating", "paidDays", "cost"]].round(1).to_string(index=False))
    book.drop(columns=["playerId"]).round(3).to_csv(os.path.join(OUTPUT_FOLDER, "player_book.csv"), index=False)
    plotLosses(losses, formulaK, actual)
    plotRatings(ratingTable)


if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    main()
