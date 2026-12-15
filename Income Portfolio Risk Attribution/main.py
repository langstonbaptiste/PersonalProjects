'''
Income Portfolio Risk Attribution
Langston Baptiste

Question: a 30/70 income portfolio is what an advisor gives a retiree who wants to play it safe.
Where does its risk actually come from, and why did it still lose double digits in 2022?

Steps
    1. Weekly covariance of 11 ETFs from the last 3 years, EWMA weighted so recent weeks count more
    2. Euler decomposition: split portfolio volatility (and 99% VaR) into each holding's contribution
    3. Factor view: regress every ETF on four factors (stocks, rates, credit, gold) and split risk by factor
    4. Marginal VaR: how much VaR falls per 1% moved out of each holding into cash
    5. Replay the portfolio's worst real weeks since 2015
'''

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


PORTFOLIO = {
    "SPY": 0.15, "EFA": 0.05, "VNQ": 0.05, "XLF": 0.05,
    "IEF": 0.25, "TLT": 0.10, "LQD": 0.20, "HYG": 0.10,
    "GLD": 0.05,
}
GROUPS = {"SPY": "equity", "EFA": "equity", "VNQ": "equity", "XLF": "equity",
          "TLT": "rates", "IEF": "rates", "LQD": "credit", "HYG": "credit", "GLD": "gold"}
PORTFOLIO_VALUE = 1000000
LOOKBACK_WEEKS = 156
LAMBDA = 0.97
CONFIDENCE = 0.99
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

PAPER = "#f7f3e3"
INK = "#2f3e46"
RUST = "#a4161a"
BLUE = "#1e6091"
SAGE = "#52796f"
GOLD = "#c9a227"
GREY = "#84a98c"


def getWeeklyReturns():
    # weekly log returns for 13 ETFs (Yahoo Finance adjusted closes), Jan 2015 to Dec 2026
    weekly = pd.read_csv(os.path.join(FOLDER, "data", "weeklyReturns.csv"), parse_dates=["date"])
    return weekly.set_index("date")


def setChartStyle():
    plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold", "legend.frameon": False})


def saveChart(fig, fileName):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def ewmaCov(returns):
    weeks = len(returns)
    weights = LAMBDA ** np.arange(weeks - 1, -1, -1)
    weights = weights / weights.sum()
    demeaned = returns - returns.mean(axis=0)
    return (demeaned * weights[:, None]).T @ demeaned


def eulerSplit(weights, cov):
    portfolioVol = np.sqrt(weights @ cov @ weights)
    marginal = cov @ weights / portfolioVol
    contribution = weights * marginal
    return portfolioVol, marginal, contribution


def buildFactors(weekly):
    factors = pd.DataFrame(index=weekly.index)
    factors["stocks"] = weekly["SPY"]
    factors["rates"] = weekly["IEF"]
    # credit = high yield minus duration-matched Treasuries (a rough spread factor)
    factors["credit"] = weekly["HYG"] - 0.5 * weekly["IEF"]
    factors["gold"] = weekly["GLD"]
    return factors


def factorSplit(weekly, weights, tickers):
    factors = buildFactors(weekly)
    x = np.column_stack([np.ones(len(factors)), factors.to_numpy()])
    betas = []
    residualVars = []
    for ticker in tickers:
        y = weekly[ticker].to_numpy()
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        betas.append(coef[1:])
        residualVars.append(np.var(y - x @ coef, ddof=x.shape[1]))
    betas = np.array(betas)
    portfolioBeta = weights @ betas
    factorCov = ewmaCov(factors.to_numpy())
    factorVar = portfolioBeta @ factorCov @ portfolioBeta
    specificVar = np.sum(weights ** 2 * np.array(residualVars) * 52)
    factorCovAnnual = factorCov * 52
    contributions = portfolioBeta * (factorCovAnnual @ portfolioBeta)
    totalVar = contributions.sum() + specificVar
    table = pd.DataFrame({"exposure": portfolioBeta, "riskShare": contributions / totalVar * 100}, index=factors.columns)
    table.loc["specific", "riskShare"] = specificVar / totalVar * 100
    betaTable = pd.DataFrame(betas, index=tickers, columns=factors.columns)
    return table, betaTable


def plotWeightVsRisk(table):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["weight"], width=0.38, color=GREY, label="share of capital")
    ax.bar(x + 0.2, table["riskShare"], width=0.38, color=RUST, label="share of risk")
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_ylabel("%")
    ax.set_title("Income portfolio: capital vs risk by holding")
    ax.legend()
    saveChart(fig, "weight_vs_risk.png")


def plotGroups(groupTable):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(9, 2.8))
    left = 0
    colors = {"equity": RUST, "rates": BLUE, "credit": SAGE, "gold": GOLD}
    for row, label in [(0, "share of risk"), (1, "share of capital")]:
        left = 0
        column = "riskShare" if row == 0 else "weight"
        for group in groupTable.index:
            value = groupTable.loc[group, column]
            ax.barh(row, value, left=left, color=colors[group], edgecolor=PAPER)
            if value > 4:
                ax.text(left + value / 2, row, group + "\n" + str(round(value)) + "%", ha="center", va="center", fontsize=8, color="white")
            left += value
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["risk", "capital"])
    ax.set_xlim(0, 100)
    ax.set_title("30% of the capital is in stocks, " + str(round(groupTable.loc["equity", "riskShare"])) + "% of the risk is")
    saveChart(fig, "group_split.png")


def main():
    weekly = getWeeklyReturns()
    tickers = list(PORTFOLIO.keys())
    weights = np.array([PORTFOLIO[t] for t in tickers])
    recent = weekly[tickers].iloc[-LOOKBACK_WEEKS:]
    cov = ewmaCov(recent.to_numpy()) * 52
    print("Covariance from " + str(recent.index[0].date()) + " to " + str(recent.index[-1].date()) + " (" + str(LOOKBACK_WEEKS) + " weeks, EWMA lambda " + str(LAMBDA) + ")")

    portfolioVol, marginal, contribution = eulerSplit(weights, cov)
    z = stats.norm.ppf(CONFIDENCE)
    weeklyVar = z * portfolioVol / np.sqrt(52) * PORTFOLIO_VALUE
    print("Portfolio vol: " + str(round(portfolioVol * 100, 2)) + "% a year")
    print("1-week 99% VaR on $" + str(PORTFOLIO_VALUE) + ": $" + str(round(weeklyVar)))

    table = pd.DataFrame({
        "weight": weights * 100,
        "standAloneVol": np.sqrt(np.diag(cov)) * 100,
        "riskShare": contribution / portfolioVol * 100,
        "componentVar": contribution / portfolioVol * weeklyVar,
        # VaR change from moving 1% of the portfolio out of this holding into cash
        "varPerPctSold": -marginal * z / np.sqrt(52) * PORTFOLIO_VALUE * 0.01,
    }, index=tickers)
    table["riskToCapital"] = table["riskShare"] / table["weight"]
    print()
    print(table.round(2).to_string())

    table["group"] = [GROUPS[t] for t in tickers]
    groupTable = table.groupby("group")[["weight", "riskShare"]].sum().loc[["equity", "rates", "credit", "gold"]]
    print()
    print(groupTable.round(1).to_string())

    diversified = np.sum(np.sqrt(np.diag(cov)) * weights)
    print()
    print("Sum of stand-alone vols: " + str(round(diversified * 100, 2)) + "%, so diversification removes " + str(round((1 - portfolioVol / diversified) * 100, 1)) + "% of risk")

    best = table["varPerPctSold"].idxmin()
    print("Best single trade to cut VaR: sell " + best + " (VaR falls $" + str(round(-table.loc[best, "varPerPctSold"])) + " per 1% of the portfolio moved to cash)")
    hedges = table[table["riskShare"] < 0]
    for ticker in hedges.index:
        print("Negative risk contribution (acts as a hedge): " + ticker + " " + str(round(hedges.loc[ticker, "riskShare"], 1)) + "%")

    factorTable, betaTable = factorSplit(recent, weights, tickers)
    print()
    print("Factor exposures and risk shares:")
    print(factorTable.round(2).to_string())

    # replay the worst real weeks since 2015 on today's weights
    history = weekly[tickers] @ weights
    worst = history.nsmallest(5)
    print()
    print("Worst weeks for these weights since 2015:")
    for day in worst.index:
        print("  week ending " + str(day.date()) + ": " + str(round(worst[day] * 100, 2)) + "% ($" + str(round(worst[day] * PORTFOLIO_VALUE)) + ")")
    breaches = (history * PORTFOLIO_VALUE < -weeklyVar).sum()
    print("Weeks worse than today's VaR: " + str(breaches) + " of " + str(len(history)) + " (expected about " + str(round(len(history) * (1 - CONFIDENCE), 1)) + ")")

    # 2022: the year bonds and stocks fell together
    year2022 = weekly.loc["2022-01-01":"2022-12-31", tickers]
    holdingLoss = (np.exp(year2022.sum()) - 1) * weights
    path = np.exp((year2022 @ weights).cumsum())
    print()
    print("2022 with today's weights: " + str(round((path.iloc[-1] - 1) * 100, 1)) + "%, worst point " + str(round((path / np.maximum.accumulate(np.maximum(path, 1)) - 1).min() * 100, 1)) + "%")
    groupLoss = holdingLoss.groupby([GROUPS[t] for t in tickers]).sum() * 100
    print("2022 loss by group (points of portfolio): " + ", ".join(g + " " + str(round(v, 1)) for g, v in groupLoss.items()))
    print("2022 SPY-IEF weekly correlation: " + str(round(year2022["SPY"].corr(year2022["IEF"]), 2)) + " vs " + str(round(weekly.loc[:"2021-12-31", "SPY"].corr(weekly.loc[:"2021-12-31", "IEF"]), 2)) + " in 2015-2021")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    table.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "risk_contributions.csv"))
    factorTable.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "factor_split.csv"))
    betaTable.round(3).to_csv(os.path.join(OUTPUT_FOLDER, "factor_betas.csv"))
    plotWeightVsRisk(table)
    plotGroups(groupTable)


if __name__ == "__main__":
    main()
