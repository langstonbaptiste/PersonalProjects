'''
Credit Portfolio Capital
Langston Baptiste

Question: how much capital should a bank hold against a corporate loan book, and how much
does the Basel formula miss when the book has a few very large borrowers?

Model: one-factor Gaussian copula (Vasicek), the model behind Basel's internal-ratings formula.
Every borrower's assets depend on one shared economy factor plus its own shock. A borrower
defaults when its assets fall below a cutoff set by its probability of default (PD).

Steps
    1. Build a 200-loan book across ratings, using S&P's long-term average default rates as PDs
    2. Simulate 200,000 one-year scenarios, record the loss in each
    3. Expected loss, 99.9% credit VaR, expected shortfall, and unexpected loss (= capital)
    4. Compare with the Basel IRB capital formula, which assumes infinitely many small loans
    5. Sensitivity: concentration, correlation, recession
'''

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


SCENARIOS = 200000
SEED = 5
LGD = 0.45                       # Basel foundation IRB, senior unsecured corporate
CONFIDENCE = 0.999
PD_FLOOR = 0.0003
BOOK_SIZE = 1000000000
# S&P global corporate weighted long-term average one-year default rates, 1981-2024 (%)
PD_BY_RATING = {"AA": 0.02, "A": 0.05, "BBB": 0.14, "BB": 0.56, "B": 2.93, "CCC": 26.12}
LOANS_BY_RATING = {"AA": 10, "A": 40, "BBB": 70, "BB": 50, "B": 25, "CCC": 5}
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
PAPER = "#ffffff"
INK = "#1b263b"
BLUE = "#415a77"
ACCENT = "#e76f51"
GREEN = "#2a9d8f"
GREY = "#a3a3a3"

def setChartStyle():
    plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold", "legend.frameon": False})


def saveChart(fig, fileName):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)



def baselCorrelation(pd_):
    weight = (1 - np.exp(-50 * pd_)) / (1 - np.exp(-50))
    return 0.12 * weight + 0.24 * (1 - weight)


def baselCapital(pd_, lgd):
    # IRB capital per $1 of exposure, one-year, no maturity adjustment
    rho = baselCorrelation(pd_)
    conditionalPd = stats.norm.cdf((stats.norm.ppf(pd_) + np.sqrt(rho) * stats.norm.ppf(CONFIDENCE)) / np.sqrt(1 - rho))
    return lgd * (conditionalPd - pd_)


def buildBook(concentrated=True, seed=SEED):
    rng = np.random.default_rng(seed)
    ratings = []
    for rating, count in LOANS_BY_RATING.items():
        ratings.extend([rating] * count)
    # loan sizes are lognormal: a few borrowers are much bigger than the rest
    sizes = rng.lognormal(0, 1.2, len(ratings))
    exposures = sizes / sizes.sum() * BOOK_SIZE
    if not concentrated:
        # same dollars in each rating, split evenly across that rating's loans
        ratingArray = np.array(ratings)
        for rating in LOANS_BY_RATING:
            mask = ratingArray == rating
            exposures[mask] = exposures[mask].sum() / mask.sum()
    pds = np.maximum(np.array([PD_BY_RATING[r] / 100 for r in ratings]), PD_FLOOR)
    return pd.DataFrame({"rating": ratings, "exposure": exposures, "pd": pds})


def simulateLosses(book, rhoScale=1.0, pdScale=1.0, seed=SEED):
    rng = np.random.default_rng(seed)
    pds = np.minimum(book["pd"].to_numpy() * pdScale, 0.99)
    rhos = np.minimum(baselCorrelation(book["pd"].to_numpy()) * rhoScale, 0.95)
    cutoffs = stats.norm.ppf(pds)
    exposures = book["exposure"].to_numpy()
    losses = np.zeros(SCENARIOS)
    chunk = 20000
    for start in range(0, SCENARIOS, chunk):
        economy = rng.standard_normal((chunk, 1))
        own = rng.standard_normal((chunk, len(book)))
        assets = np.sqrt(rhos) * economy + np.sqrt(1 - rhos) * own
        defaults = assets < cutoffs
        losses[start:start + chunk] = defaults @ (exposures * LGD)
    return losses


def summarize(losses, label):
    expectedLoss = losses.mean()
    var = np.quantile(losses, CONFIDENCE)
    tail = losses[losses >= var]
    return {
        "case": label,
        "expectedLoss": round(expectedLoss / 1e6, 2),
        "var999": round(var / 1e6, 2),
        "es999": round(tail.mean() / 1e6, 2),
        "capital": round((var - expectedLoss) / 1e6, 2),
        "capitalPct": round((var - expectedLoss) / BOOK_SIZE * 100, 2),
    }


def plotLossDistribution(losses, baselK, expectedLoss):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(losses / 1e6, bins=200, color=BLUE, alpha=0.85)
    var = np.quantile(losses, CONFIDENCE)
    ax.axvline(expectedLoss / 1e6, color=GREEN, linewidth=1.5, label="expected loss $" + str(round(expectedLoss / 1e6, 1)) + "M")
    ax.axvline(var / 1e6, color=ACCENT, linewidth=1.5, label="99.9% loss (simulated) $" + str(round(var / 1e6)) + "M")
    ax.axvline((baselK + expectedLoss) / 1e6, color=INK, linewidth=1.5, linestyle="--", label="99.9% loss (Basel formula) $" + str(round((baselK + expectedLoss) / 1e6)) + "M")
    ax.set_yscale("log")
    ax.set_xlabel("One-year credit loss on a 1 billion dollar book (millions)")
    ax.set_ylabel("Scenarios (log scale)")
    ax.set_title("Credit losses are skewed: most years are quiet, a few are not")
    ax.legend()
    saveChart(fig, "loss_distribution.png")


def plotRatingRisk(ratingTable):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(ratingTable))
    ax.bar(x - 0.2, ratingTable["exposureShare"], width=0.38, color=GREY, label="share of exposure")
    ax.bar(x + 0.2, ratingTable["capitalShare"], width=0.38, color=ACCENT, label="share of tail loss")
    ax.set_xticks(x)
    ax.set_xticklabels(ratingTable.index)
    ax.set_ylabel("%")
    ax.set_title("Where the capital goes, by rating")
    ax.legend()
    saveChart(fig, "capital_by_rating.png")


def main():
    book = buildBook(concentrated=True)
    granularBook = buildBook(concentrated=False)
    top10Share = book["exposure"].nlargest(10).sum() / BOOK_SIZE
    print("Loans: " + str(len(book)) + ", book $" + str(BOOK_SIZE / 1e9) + "B, largest 10 borrowers hold " + str(round(top10Share * 100, 1)) + "% of exposure")

    baselK = np.sum(book["exposure"] * baselCapital(book["pd"].to_numpy(), LGD))
    expected = np.sum(book["exposure"] * book["pd"] * LGD)
    print("Expected loss (formula): $" + str(round(expected / 1e6, 2)) + "M")
    print("Basel IRB capital (no maturity adjustment): $" + str(round(baselK / 1e6, 2)) + "M, " + str(round(baselK / BOOK_SIZE * 100, 2)) + "% of the book")

    losses = simulateLosses(book)
    rows = [
        summarize(simulateLosses(granularBook), "same ratings, equal-size loans"),
        summarize(losses, "concentrated book (base)"),
        summarize(simulateLosses(book, rhoScale=1.5), "correlation x1.5"),
        summarize(simulateLosses(book, pdScale=2.5), "recession: PDs x2.5"),
        summarize(simulateLosses(book, rhoScale=1.5, pdScale=2.5), "recession + correlation x1.5"),
    ]
    table = pd.DataFrame(rows).set_index("case")
    table["vsBasel"] = (table["capital"] / (baselK / 1e6)).round(2)
    print()
    print(table.to_string())

    # which ratings drive the tail: average loss by rating in the worst 0.1% of scenarios
    rng = np.random.default_rng(SEED)
    pds = book["pd"].to_numpy()
    rhos = baselCorrelation(pds)
    cutoffs = stats.norm.ppf(pds)
    exposures = book["exposure"].to_numpy()
    tailByRating = {r: 0.0 for r in LOANS_BY_RATING}
    allByRating = {r: 0.0 for r in LOANS_BY_RATING}
    var = np.quantile(losses, CONFIDENCE)
    tailCount = 0
    for start in range(0, SCENARIOS, 20000):
        economy = rng.standard_normal((20000, 1))
        own = rng.standard_normal((20000, len(book)))
        defaults = (np.sqrt(rhos) * economy + np.sqrt(1 - rhos) * own) < cutoffs
        scenarioLoss = defaults @ (exposures * LGD)
        inTail = scenarioLoss >= var
        tailCount += inTail.sum()
        for rating in LOANS_BY_RATING:
            mask = (book["rating"] == rating).to_numpy()
            tailByRating[rating] += (defaults[inTail][:, mask] @ (exposures[mask] * LGD)).sum()
            allByRating[rating] += (defaults[:, mask] @ (exposures[mask] * LGD)).sum()
    ratingTable = pd.DataFrame({
        "loans": pd.Series(LOANS_BY_RATING),
        "pdPct": pd.Series(PD_BY_RATING),
        "exposureShare": book.groupby("rating")["exposure"].sum() / BOOK_SIZE * 100,
    })
    tailTotal = sum(tailByRating.values())
    allTotal = sum(allByRating.values())
    ratingTable["expectedLossShare"] = pd.Series({r: allByRating[r] / allTotal * 100 for r in LOANS_BY_RATING})
    ratingTable["capitalShare"] = pd.Series({r: tailByRating[r] / tailTotal * 100 for r in LOANS_BY_RATING})
    ratingTable = ratingTable.loc[list(LOANS_BY_RATING.keys())]
    print()
    print("Rating mix (tail = worst 0.1% of scenarios, " + str(tailCount) + " of them):")
    print(ratingTable.round(2).to_string())

    largest = book.sort_values("exposure", ascending=False).head(5)
    print()
    print("Five largest borrowers:")
    for i, row in largest.iterrows():
        print("  " + row["rating"] + ": $" + str(round(row["exposure"] / 1e6, 1)) + "M")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    table.to_csv(os.path.join(OUTPUT_FOLDER, "capital_by_case.csv"))
    ratingTable.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "rating_mix.csv"))
    book.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "loan_book.csv"), index=False)
    plotLossDistribution(losses, baselK, expected)
    plotRatingRisk(ratingTable)


if __name__ == "__main__":
    main()
