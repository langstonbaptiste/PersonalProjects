'''
Art Lending Risk
Langston Baptiste

Question: how risky is a loan secured by a collection of paintings, and what loan-to-value (LTV)
keeps a private bank's expected loss near zero?

Art lending desks at private banks lend about 50% of a collection's appraised value. This model
asks why 50% and not 70%, using a Monte Carlo of the collateral's value over a two-year loan.

How each simulated loan works (monthly steps, 24 months)
    1. Each painting's value moves with a shared art-market factor plus its own random move
    2. If LTV rises past the margin-call level, the borrower must post more collateral or pay down.
       Some borrowers can't, and default.
    3. Borrowers can also default for reasons unrelated to art (a small yearly rate)
    4. On default, the bank waits for the next major auction season and sells the works at a discount,
       after auction costs
    5. Loss = what the bank is owed minus what the sale brings in, floored at zero

Inputs marked ASSUMPTION are my estimates. The README cites the sources behind the others.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PATHS = 100000
MONTHS = 24
SEED = 11
COLLECTION_VALUE = 10000000
WORKS = 10
LOAN_RATE = 0.06
ART_DRIFT = 0.063                 # selection-corrected art index return (Korteweg, Kraussl and Verwijmeren 2016)
MARKET_VOL = 0.15                 # ASSUMPTION: yearly vol of the art market factor
WORK_VOL = 0.30                   # ASSUMPTION: yearly vol of a single work beyond the market
MARGIN_CALL_LTV = 0.70            # ASSUMPTION
CURE_FAILURE = 0.30               # ASSUMPTION: share of margin calls the borrower can't meet
BASE_DEFAULT = 0.01               # ASSUMPTION: yearly default rate for unrelated reasons
SALE_WAIT_MONTHS = 6              # ASSUMPTION: time to the next major sale season
SALE_COST = 0.15                  # ASSUMPTION: seller's commission, insurance, shipping, legal
FORCED_SALE_DISCOUNT = 0.15       # ASSUMPTION: discount for a known forced seller
LTV_LEVELS = [0.30, 0.40, 0.50, 0.60, 0.70]
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
PAPER = "#fffdf8"
INK = "#3d2c2e"
BLUE = "#355070"
ACCENT = "#b56576"
GREEN = "#6d597a"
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



def simulateLoans(ltv, marketVol=MARKET_VOL, workVol=WORK_VOL, works=WORKS, marketShock=0.0, seed=SEED):
    rng = np.random.default_rng(seed)
    dt = 1 / 12
    totalMonths = MONTHS + SALE_WAIT_MONTHS
    workValue = COLLECTION_VALUE / works

    # log value of each work through the loan and the sale wait
    marketSteps = (ART_DRIFT - 0.5 * marketVol ** 2) * dt + marketVol * np.sqrt(dt) * rng.standard_normal((PATHS, totalMonths))
    # optional one-time crash spread over the first 12 months (a 2009-style year)
    marketSteps[:, :12] += np.log(1 + marketShock) / 12
    marketPath = np.cumsum(marketSteps, axis=1)
    collection = np.zeros((PATHS, totalMonths))
    for w in range(works):
        ownSteps = -0.5 * workVol ** 2 * dt + workVol * np.sqrt(dt) * rng.standard_normal((PATHS, totalMonths))
        collection += workValue * np.exp(marketPath + np.cumsum(ownSteps, axis=1))

    loan = COLLECTION_VALUE * ltv
    balance = np.full(PATHS, loan)
    alive = np.ones(PATHS, dtype=bool)
    defaultMonth = np.full(PATHS, -1)
    defaultBalance = np.zeros(PATHS)
    everCalled = np.zeros(PATHS, dtype=bool)
    paidDown = np.zeros(PATHS)
    for m in range(MONTHS):
        balance = balance * (1 + LOAN_RATE * dt)
        currentLtv = balance / collection[:, m]
        called = alive & (currentLtv > MARGIN_CALL_LTV)
        everCalled |= called
        fails = called & (rng.random(PATHS) < CURE_FAILURE)
        unrelated = alive & (rng.random(PATHS) < BASE_DEFAULT * dt)
        newDefaults = fails | unrelated
        defaultMonth[newDefaults] = m
        defaultBalance[newDefaults] = balance[newDefaults]
        alive &= ~newDefaults
        # a cured call means the borrower pays the loan back down to the starting LTV
        cured = called & alive
        target = ltv * collection[cured, m]
        paidDown[cured] += balance[cured] - target
        balance[cured] = target
    endLtv = balance / collection[:, MONTHS - 1]

    losses = np.zeros(PATHS)
    defaultRows = np.where(defaultMonth >= 0)[0]
    saleMonth = defaultMonth[defaultRows] + SALE_WAIT_MONTHS
    proceeds = collection[defaultRows, saleMonth] * (1 - FORCED_SALE_DISCOUNT) * (1 - SALE_COST)
    claim = defaultBalance[defaultRows] * (1 + LOAN_RATE * dt) ** SALE_WAIT_MONTHS
    losses[defaultRows] = np.maximum(claim - proceeds, 0)
    return {
        "lossRate": losses / loan,
        "defaultRate": (defaultMonth >= 0).mean(),
        "marginCallRate": everCalled.mean(),
        "endLtv": endLtv,
        "avgPaydown": paidDown.mean() / loan,
    }


def summarize(result):
    lossRate = result["lossRate"]
    return {
        "marginCallChance": round(result["marginCallRate"] * 100, 1),
        "defaultChance": round(result["defaultRate"] * 100, 2),
        "lossChance": round((lossRate > 0).mean() * 100, 2),
        "expectedLoss": round(lossRate.mean() * 100, 3),
        "loss99": round(np.percentile(lossRate, 99) * 100, 1),
        "loss999": round(np.percentile(lossRate, 99.9) * 100, 1),
        "avgPaydown": round(result["avgPaydown"] * 100, 1),
        "lossGivenLoss": round(lossRate[lossRate > 0].mean() * 100, 1) if (lossRate > 0).any() else 0,
    }


def plotLtv(baseTable, stressTable):
    setChartStyle()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = [str(int(l * 100)) + "%" for l in LTV_LEVELS]
    axes[0].plot(x, baseTable["expectedLoss"], color=BLUE, marker="o", label="normal market")
    axes[0].plot(x, stressTable["expectedLoss"], color=ACCENT, marker="o", label="art market -36% in year 1")
    axes[0].set_xlabel("Loan-to-value at origination")
    axes[0].set_ylabel("Expected loss (% of loan)")
    axes[0].set_title("Expected loss")
    axes[0].legend()
    axes[1].plot(x, baseTable["loss99"], color=BLUE, marker="o", label="normal market")
    axes[1].plot(x, stressTable["loss99"], color=ACCENT, marker="o", label="art market -36% in year 1")
    axes[1].set_xlabel("Loan-to-value at origination")
    axes[1].set_ylabel("99th percentile loss (% of loan)")
    axes[1].set_title("Tail loss (1 in 100 loans)")
    saveChart(fig, "loss_by_ltv.png")


def plotEndLtv(result):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(np.clip(result["endLtv"], 0, 1.2) * 100, bins=120, color=BLUE, alpha=0.85)
    ax.axvline(MARGIN_CALL_LTV * 100, color=ACCENT, linewidth=1.5, label="margin call at " + str(int(MARGIN_CALL_LTV * 100)) + "%")
    ax.axvline(100, color=INK, linewidth=1.2, linestyle="--", label="loan bigger than collateral")
    ax.set_xlabel("LTV after 2 years (%), loan made at 50%")
    ax.set_ylabel("Simulated loans")
    ax.set_title("Where a 50% LTV loan ends up after two years")
    ax.legend()
    saveChart(fig, "end_ltv_distribution.png")


def main():
    print("Paths: " + str(PATHS) + ", collection $" + str(COLLECTION_VALUE) + " in " + str(WORKS) + " works")
    baseRows = []
    stressRows = []
    for ltv in LTV_LEVELS:
        baseRows.append({"ltv": int(ltv * 100), **summarize(simulateLoans(ltv))})
        stressRows.append({"ltv": int(ltv * 100), **summarize(simulateLoans(ltv, marketShock=-0.36))})
    baseTable = pd.DataFrame(baseRows).set_index("ltv")
    stressTable = pd.DataFrame(stressRows).set_index("ltv")
    print()
    print("Normal market:")
    print(baseTable.to_string())
    print()
    print("Stress: art market falls 36% in year 1 (the 2009 drop in global art sales):")
    print(stressTable.to_string())

    # what drives risk at 50% LTV
    sensitivityRows = []
    tests = [
        ("base case", {}),
        ("one masterpiece instead of 10 works", {"works": 1}),
        ("art market vol 25%", {"marketVol": 0.25}),
        ("single-work vol 45%", {"workVol": 0.45}),
        ("art market vol 25% and one work", {"marketVol": 0.25, "works": 1}),
    ]
    for label, settings in tests:
        sensitivityRows.append({"case": label, **summarize(simulateLoans(0.50, **settings))})
    sensitivityTable = pd.DataFrame(sensitivityRows).set_index("case")
    print()
    print("At 50% LTV, what changes the risk:")
    print(sensitivityTable[["marginCallChance", "defaultChance", "expectedLoss", "loss99", "loss999"]].to_string())

    # the highest LTV that keeps expected loss under 0.25% of the loan in a normal market
    fineLevels = np.arange(0.30, 0.76, 0.05)
    maxLtv = None
    for ltv in fineLevels:
        if simulateLoans(ltv)["lossRate"].mean() < 0.0025:
            maxLtv = ltv
    print()
    print("Highest LTV with expected loss under 0.25%: " + (str(int(round(maxLtv * 100))) + "%" if maxLtv is not None else "none"))

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    baseTable.to_csv(os.path.join(OUTPUT_FOLDER, "loss_by_ltv_normal.csv"))
    stressTable.to_csv(os.path.join(OUTPUT_FOLDER, "loss_by_ltv_stress.csv"))
    sensitivityTable.to_csv(os.path.join(OUTPUT_FOLDER, "sensitivity_50ltv.csv"))
    plotLtv(baseTable, stressTable)
    plotEndLtv(simulateLoans(0.50))


if __name__ == "__main__":
    main()
