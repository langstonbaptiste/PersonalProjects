'''
Natural Gas Tail Risk
Langston Baptiste

Question: natural gas is one of the most volatile commodities traded. How big do its worst days
get, which side of the market carries more tail risk, and how wrong is a normal curve about it?

A producer is long gas (hurt when the price falls). A utility or a trader who sold forward is
short gas (hurt when it spikes). Extreme value theory is fit to each tail separately.

Steps
    1. Daily Henry Hub spot returns, 1997-2026
    2. Peaks over threshold: fit a Generalized Pareto Distribution to the worst 5% of days on each side
    3. Compare normal, actual and EVT estimates of VaR, ES and "once every N years" moves
    4. When do the extreme days happen? (month of year)
    5. Repeat on returns divided by EWMA volatility, to see how much is volatility clustering

Data: Henry Hub natural gas spot price, daily, from the US EIA via the datasets/natural-gas project on GitHub.
'''

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://raw.githubusercontent.com/datasets/natural-gas/main/data/daily.csv"
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "henryHub.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
TAIL_SHARE = 0.05
LAMBDA = 0.94
LEVELS = [0.99, 0.999]
MOVE_SIZES = [0.10, 0.20, 0.30, 0.50]

FLAME = "#f77f00"
GAS = "#003049"
FROST = "#669bbc"
PAPER = "#fdf0d5"
DEEP_RED = "#c1121f"


def getPrices():
    if UPDATE_DATA:
        pd.read_csv(DATA_URL).to_csv(DATA_FILE, index=False)
    prices = pd.read_csv(DATA_FILE, parse_dates=["Date"]).dropna()
    prices = prices[prices["Price"] > 0]
    return prices.set_index("Date")["Price"]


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
    return nExceed / n * (1 + shape * (size - threshold) / scale) ** (-1 / shape)


def everyYears(probability, daysPerYear):
    return 1 / (probability * daysPerYear) if probability > 0 else np.inf


def toPercent(logMove, label):
    # a log loss of x is a price drop of 1 - e^-x, and a log gain of x is a rise of e^x - 1
    return (1 - np.exp(-logMove)) * 100 if label == "drop" else (np.exp(logMove) - 1) * 100


def sideReport(label, moves, daysPerYear):
    # moves are losses for this side, in log terms (positive = loss)
    n = len(moves)
    fit = fitTail(moves, TAIL_SHARE)
    mean = moves.mean()
    sd = moves.std(ddof=1)
    rows = []
    for level in LEVELS:
        rows.append({
            "side": label,
            "level": format(level * 100, "g") + "%",
            "normalVar": round(toPercent(stats.norm.ppf(level, mean, sd), label), 1),
            "actualVar": round(toPercent(np.quantile(moves, level), label), 1),
            "evtVar": round(toPercent(tailQuantile(level, fit, n), label), 1),
            "actualEs": round(toPercent(moves[moves >= np.quantile(moves, level)].mean(), label), 1),
            "evtEs": round(toPercent(tailShortfall(level, fit, n), label), 1),
        })
    frequencyRows = []
    years = n / daysPerYear
    for size in MOVE_SIZES:
        logSize = -np.log(1 - size) if label == "drop" else np.log(1 + size)
        count = int((moves >= logSize).sum())
        frequencyRows.append({
            "side": label,
            "move": ("-" if label == "drop" else "+") + str(int(size * 100)) + "%",
            "days": count,
            "actualEveryYears": round(years / count, 1) if count > 0 else np.nan,
            "evtEveryYears": round(everyYears(exceedProbability(logSize, fit, n), daysPerYear), 1),
            "normalEveryYears": float("%.3g" % everyYears(stats.norm.sf(logSize, mean, sd), daysPerYear)),
        })
    return fit, rows, frequencyRows


def plotTails(returns, priceFit, spikeFit):
    n = len(returns)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, moves, fit, label, side, colorValue, top in [(axes[0], -returns, priceFit, "Price drops (hurts a producer)", "drop", GAS, np.log(10)), (axes[1], returns, spikeFit, "Price spikes (hurts a short seller)", "spike", FLAME, np.log(5))]:
        threshold, shape, scale, nExceed = fit
        ordered = np.sort(moves)[::-1]
        survival = np.arange(1, n + 1) / n
        mask = ordered > threshold * 0.7
        grid = np.linspace(threshold, top, 300)
        ax.scatter(toPercent(ordered[mask], side), survival[mask], s=10, color=colorValue, alpha=0.7, label="actual days")
        ax.plot(toPercent(grid, side), nExceed / n * (1 + shape * (grid - threshold) / scale) ** (-1 / shape), color=colorValue, linewidth=2, label="EVT fit, xi = " + str(round(shape, 2)))
        ax.plot(toPercent(grid, side), stats.norm.sf(grid, moves.mean(), moves.std()), color=DEEP_RED, linewidth=1.5, linestyle="--", label="normal curve")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 0.1)
        ax.set_xlabel("One-day " + side + " (%)")
        ax.set_title(label)
        ax.legend(loc="upper right", frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Share of days this big or bigger")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "tails.png"), dpi=150)
    plt.close(fig)


def plotSeason(returns):
    cut = returns.abs().quantile(0.99)
    extreme = returns[returns.abs() >= cut]
    counts = extreme.groupby(extreme.index.month).size().reindex(range(1, 13), fill_value=0)
    share = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(10, 3.8))
    colors = [FROST if m in [12, 1, 2] else GAS for m in range(1, 13)]
    ax.bar(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], share, color=colors)
    ax.axhline(100 / 12, color=DEEP_RED, linewidth=1, linestyle=":")
    ax.set_ylabel("Share of the 1% biggest moves (%)")
    ax.set_title("Extreme gas days by month (winter in light blue, dotted line = even spread)")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "by_month.png"), dpi=150)
    plt.close(fig)
    return share


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
                         "text.color": GAS, "axes.labelcolor": GAS, "xtick.color": GAS, "ytick.color": GAS})
    prices = getPrices()
    returns = np.log(prices / prices.shift(1)).dropna()
    daysPerYear = len(returns) / ((returns.index[-1] - returns.index[0]).days / 365.25)
    simple = np.exp(returns) - 1
    print("Days: " + str(len(returns)) + " (" + str(returns.index[0].date()) + " to " + str(returns.index[-1].date()) + "), about " + str(round(daysPerYear)) + " a year")
    print("Annualized vol " + str(round(returns.std() * np.sqrt(daysPerYear) * 100)) + "%, excess kurtosis " + str(round(stats.kurtosis(returns))) + ", skew " + str(round(stats.skew(returns), 2)))
    print("Worst day " + str(round(simple.min() * 100, 1)) + "% on " + str(simple.idxmin().date()) + ", best day +" + str(round(simple.max() * 100, 1)) + "% on " + str(simple.idxmax().date()))
    print("Highest price $" + str(prices.max()) + " on " + str(prices.idxmax().date()))

    dropFit, dropRows, dropFreq = sideReport("drop", -returns.to_numpy(), daysPerYear)
    spikeFit, spikeRows, spikeFreq = sideReport("spike", returns.to_numpy(), daysPerYear)
    print()
    print("Tail shape xi: drops " + str(round(dropFit[1], 3)) + ", spikes " + str(round(spikeFit[1], 3)))
    riskTable = pd.DataFrame(dropRows + spikeRows)
    frequencyTable = pd.DataFrame(dropFreq + spikeFreq)
    print()
    print(riskTable.to_string(index=False))
    print()
    print(frequencyTable.to_string(index=False))
    riskTable.to_csv(os.path.join(OUTPUT_FOLDER, "var_es.csv"), index=False)
    frequencyTable.to_csv(os.path.join(OUTPUT_FOLDER, "move_frequency.csv"), index=False)

    share = plotSeason(returns)
    print()
    print("Share of the 1% biggest moves that happened in Dec-Feb: " + str(round(share[[12, 1, 2]].sum(), 1)) + "%")

    values = returns.to_numpy()
    variances = np.zeros(len(values))
    variances[0] = np.var(values[:250])
    for i in range(1, len(values)):
        variances[i] = LAMBDA * variances[i - 1] + (1 - LAMBDA) * values[i - 1] ** 2
    standardized = values / np.sqrt(variances)
    print("After EWMA filtering, xi: drops " + str(round(fitTail(-standardized[250:], TAIL_SHARE)[1], 3)) + ", spikes " + str(round(fitTail(standardized[250:], TAIL_SHARE)[1], 3)))

    plotTails(returns.to_numpy(), dropFit, spikeFit)


if __name__ == "__main__":
    main()
