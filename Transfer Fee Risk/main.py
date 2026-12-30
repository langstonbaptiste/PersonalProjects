'''
Transfer Fee Risk
Langston Baptiste

Question: when a club in the top five leagues pays a big fee, how often is the player still worth it
three years later, and which signings lose the most?

A transfer is an investment: the fee is the price, and the player's market value is the mark. This
treats every signing of 5M euros or more like a position and measures its return and its tail.

Steps
    1. Match each fee with the player's Transfermarkt value before the move and 1, 2 and 3 years after
    2. Return = value after three years divided by the fee, minus one
    3. VaR and expected shortfall of a single signing
    4. What predicts a bad one: age, size of the fee, and how far the club paid above market value
    5. Diversification: what happens to the worst case when a club splits its budget
    6. Pick a rule on 2005 to 2013 and test it on 2014 to 2022

Data: fees from the ewenme/transfers project, values from the salimt/football-datasets project, both
collected from Transfermarkt. Leagues: Premier League, La Liga, Bundesliga, Serie A, Ligue 1.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
TRAIN_END = "2013-12-31"
CONFIDENCE = 0.95
SIMULATIONS = 50000
SEED = 17
AGE_LABELS = ["under 21", "21 to 23", "24 to 26", "27 to 29", "30 and over"]
FEE_LABELS = ["5 to 10M", "10 to 20M", "20 to 40M", "40 to 70M", "over 70M"]
PREMIUM_LABELS = ["under value", "0 to 25% over", "25 to 75% over", "75 to 150% over", "over 150%"]

PAPER = "#fffdf8"
INK = "#3d2c2e"
BLUE = "#355070"
ACCENT = "#b56576"
GREY = "#a39fa1"


def setChartStyle():
    plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold", "legend.frameon": False})


def saveChart(fig, fileName):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def loadTransfers():
    table = pd.read_csv(os.path.join(FOLDER, "data", "transfers.csv"), parse_dates=["window"])
    # a value of zero three years on means retired, without a club or no longer valued
    for year in [1, 2, 3]:
        table["return" + str(year)] = table["valueYear" + str(year)] / table["fee"] - 1
    table["premium"] = table["fee"] / table["valueBefore"] - 1
    table["drift"] = table["valueYear3"] / table["valueBefore"] - 1
    table["ageGroup"] = pd.cut(table["age"], [0, 21, 24, 27, 30, 60], right=False, labels=AGE_LABELS)
    table["feeGroup"] = pd.cut(table["fee"] / 1e6, [0, 10, 20, 40, 70, 1000], right=False, labels=FEE_LABELS)
    table["premiumGroup"] = pd.cut(table["premium"], [-1, 0, 0.25, 0.75, 1.5, 1000], labels=PREMIUM_LABELS)
    return table


def groupReport(table, column):
    grouped = table.groupby(column, observed=True)
    return pd.DataFrame({
        "signings": grouped.size(),
        "medianReturn": (grouped["return3"].median() * 100).round(0),
        # euros back per euro spent, so big fees count more
        "moneyReturn": ((grouped["valueYear3"].sum() / grouped["fee"].sum() - 1) * 100).round(0),
        "stillWorthFee": (grouped["return3"].apply(lambda r: (r >= 0).mean()) * 100).round(0),
        "lostHalf": (grouped["return3"].apply(lambda r: (r <= -0.5).mean()) * 100).round(0),
    })


def tailReport(table):
    returns = table["return3"]
    cut = returns.quantile(1 - CONFIDENCE)
    return cut, returns[returns <= cut].mean()


def diversify(table, budget=100):
    # spend the same budget on 1, 2, 3, 5 or 10 random signings from the same windows
    rng = np.random.default_rng(SEED)
    returns = table["return3"].to_numpy()
    rows = []
    for count in [1, 2, 3, 5, 10]:
        outcome = returns[rng.integers(0, len(returns), (SIMULATIONS, count))].mean(axis=1)
        cut = np.quantile(outcome, 1 - CONFIDENCE)
        rows.append({"signings": count, "median": round(np.median(outcome) * 100), "worst5pct": round(cut * 100), "shortfall": round(outcome[outcome <= cut].mean() * 100), "chanceOfLoss": round((outcome < 0).mean() * 100)})
    return pd.DataFrame(rows).set_index("signings")


def fitReturns(table):
    # what moves the three-year return? logs keep one Mbappe from deciding the answer
    y = np.log(table["valueYear3"].clip(lower=0.05 * table["fee"]) / table["fee"]).to_numpy()
    x = np.column_stack([np.ones(len(table)), table["age"] - 25, np.log(1 + table["premium"]), np.log(table["fee"] / 2e7)])
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ coef
    # robust standard errors, since cheap signings swing more
    inverse = np.linalg.inv(x.T @ x)
    errors = np.sqrt(np.diag(inverse @ ((x * residual[:, None] ** 2).T @ x) @ inverse))
    names = ["base", "each year older", "log premium paid", "log fee"]
    return pd.DataFrame({"effect": coef.round(3), "standardError": errors.round(3)}, index=names), 1 - residual.var() / y.var(), coef


def plotAge(table):
    setChartStyle()
    grouped = table[table["age"].between(18, 32)].groupby("age")["return3"]
    middle = grouped.median() * 100
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.fill_between(middle.index, grouped.quantile(0.10) * 100, grouped.quantile(0.90) * 100, color=BLUE, alpha=0.2, label="middle 80% of signings")
    ax.plot(middle.index, middle, color=BLUE, marker="o", linewidth=2, label="median")
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Age at the transfer")
    ax.set_ylabel("Value three years later against the fee (%)")
    ax.set_title("What a transfer fee is worth three years later")
    ax.legend()
    saveChart(fig, "return_by_age.png")


def plotDistribution(table, cut):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.hist(table["return3"].clip(upper=3) * 100, bins=60, color=BLUE, alpha=0.85)
    ax.axvline(0, color=INK, linewidth=1, label="worth exactly the fee")
    ax.axvline(cut * 100, color=ACCENT, linewidth=1.8, label="worst 5% of signings start here")
    ax.set_xlabel("Three-year return (%), capped at 300")
    ax.set_ylabel("Signings")
    ax.set_title("Most signings lose value, a few multiply")
    ax.legend()
    saveChart(fig, "return_distribution.png")


def main():
    table = loadTransfers()
    print("Signings of 5M euros or more: " + str(len(table)) + " (" + str(table["window"].min().year) + " to " + str(table["window"].max().year) + "), " + str(round(table["fee"].sum() / 1e9, 1)) + "B euros")
    print("Median premium over market value: " + str(round(table["premium"].median() * 100)) + "%")
    for year in [1, 2, 3]:
        values = table["return" + str(year)]
        print("After " + str(year) + " years: median return " + str(round(values.median() * 100)) + "%, still worth the fee " + str(round((values >= 0).mean() * 100)) + "%, money-weighted " + str(round((table["valueYear" + str(year)].sum() / table["fee"].sum() - 1) * 100)) + "%")
    cut, shortfall = tailReport(table)
    print("One signing, three years: 95% VaR " + str(round(cut * 100)) + "%, expected shortfall " + str(round(shortfall * 100)) + "%")

    for column, fileName in [("ageGroup", "by_age.csv"), ("feeGroup", "by_fee.csv"), ("premiumGroup", "by_premium.csv"), ("league", "by_league.csv")]:
        report = groupReport(table, column)
        print()
        print(report.to_string())
        report.to_csv(os.path.join(OUTPUT_FOLDER, fileName))

    effects, fit, coef = fitReturns(table)
    print()
    print("What moves the three-year return (log scale), R2 " + str(round(fit, 2)) + ":")
    print(effects.to_string())
    effects.to_csv(os.path.join(OUTPUT_FOLDER, "what_moves_returns.csv"))

    spread = diversify(table)
    print()
    print("Same budget, split across more signings:")
    print(spread.to_string())
    spread.to_csv(os.path.join(OUTPUT_FOLDER, "diversification.csv"))

    # rule chosen on the early years: which age limit and premium limit had the best median return?
    early = table[table["window"] <= TRAIN_END]
    late = table[table["window"] > TRAIN_END]
    options = []
    for ageLimit in [21, 23, 25, 27, 40]:
        for premiumLimit in [0.25, 0.75, 1000]:
            picked = early[(early["age"] <= ageLimit) & (early["premium"] <= premiumLimit)]
            if len(picked) >= 50:
                options.append((picked["return3"].median(), ageLimit, premiumLimit, len(picked)))
    best = max(options)
    print()
    print("Rule picked on " + str(len(early)) + " signings to 2013: age " + str(best[1]) + " or under, premium up to " + str(round(best[2] * 100)) + "%, median return " + str(round(best[0] * 100)) + "% (" + str(best[3]) + " signings)")
    inRule = (late["age"] <= best[1]) & (late["premium"] <= best[2])
    rows = []
    for label, part in [("fits the rule", late[inRule]), ("everything else", late[~inRule])]:
        tail = tailReport(part)
        rows.append({"group": label, "signings": len(part), "medianReturn": round(part["return3"].median() * 100), "moneyReturn": round((part["valueYear3"].sum() / part["fee"].sum() - 1) * 100), "stillWorthFee": round((part["return3"] >= 0).mean() * 100), "worst5pct": round(tail[0] * 100)})
    ruleTable = pd.DataFrame(rows).set_index("group")
    print("Tested on " + str(len(late)) + " signings, 2014 to 2022:")
    print(ruleTable.to_string())
    ruleTable.to_csv(os.path.join(OUTPUT_FOLDER, "rule_test.csv"))

    lost = table.assign(change=table["valueYear3"] - table["fee"])
    columns = ["window", "club", "player", "age", "fee", "valueBefore", "valueYear3", "change"]
    print()
    print("Players with no value three years on: " + str(int((table["valueYear3"] == 0).sum())))
    print("Most value lost:")
    print((lost.nsmallest(8, "change")[columns]).to_string(index=False))
    print("Most value gained:")
    print((lost.nlargest(8, "change")[columns]).to_string(index=False))
    clubs = table.groupby("club").agg(signings=("fee", "size"), spent=("fee", "sum"), after=("valueYear3", "sum"))
    clubs = clubs[clubs["signings"] >= 25]
    clubs["moneyReturn"] = ((clubs["after"] / clubs["spent"] - 1) * 100).round(0)
    clubs = clubs.sort_values("moneyReturn", ascending=False)
    print()
    print("Clubs with 25+ signings, best and worst money-weighted return:")
    print(clubs.head(5).to_string())
    print(clubs.tail(5).to_string())
    clubs.to_csv(os.path.join(OUTPUT_FOLDER, "by_club.csv"))
    plotAge(table)
    plotDistribution(table, cut)


if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    main()
