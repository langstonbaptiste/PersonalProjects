'''
HRP Stability
Langston Baptiste

Question: Algory's repo has a Hierarchical Risk Parity model. How much do its weights move when the
data changes a little, and does it hold up better than minimum variance out of sample?

This is the same test I ran on the MARTA station ranking for Invest Atlanta: change the inputs,
see if the answer holds.

Parts
    1. HRP written from scratch (Lopez de Prado, 2016) on 13 ETFs, weekly returns 2015-2026
    2. Bootstrap: resample the weeks 300 times, refit HRP and minimum variance, measure how far weights move
    3. Out of sample: refit every quarter on the last 2 years, hold for 13 weeks, compare realized risk
    4. Same out-of-sample test with a Ledoit-Wolf shrunk covariance matrix in place of the sample one
'''

import os
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt


BOOTSTRAP_RUNS = 300
BLOCK_LENGTH = 4
LOOKBACK_WEEKS = 104
HOLD_WEEKS = 13
SEED = 7
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

PAPER = "#fbf7f0"
INK = "#22223b"
PLUM = "#9a348e"
FOREST = "#2d6a4f"
GOLD = "#e09f3e"
STONE = "#9a8c98"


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


def ledoitWolf(returns):
    # shrink the sample covariance toward a scaled identity (Ledoit and Wolf, 2004)
    x = returns - returns.mean(axis=0)
    n, p = x.shape
    sample = x.T @ x / n
    mu = np.trace(sample) / p
    target = mu * np.eye(p)
    delta = np.sum((sample - target) ** 2) / p
    beta = 0.0
    for t in range(n):
        row = x[t:t + 1].T @ x[t:t + 1]
        beta += np.sum((row - sample) ** 2)
    beta = min(beta / n ** 2 / p, delta)
    shrink = beta / delta if delta > 0 else 0
    return shrink * target + (1 - shrink) * sample, shrink


def sampleCov(returns):
    return np.cov(returns, rowvar=False)


def clusterOrder(cov):
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    corr = np.clip(corr, -1, 1)
    distance = np.sqrt(0.5 * (1 - corr))
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method="single")
    return leaves_list(tree), tree


def clusterVariance(cov, items):
    subCov = cov[np.ix_(items, items)]
    inverseVol = 1 / np.diag(subCov)
    weights = inverseVol / inverseVol.sum()
    return weights @ subCov @ weights


def hrpWeights(cov):
    order, tree = clusterOrder(cov)
    weights = np.ones(len(order))
    clusters = [list(order)]
    while len(clusters) > 0:
        nextClusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            half = len(cluster) // 2
            left = cluster[:half]
            right = cluster[half:]
            leftVar = clusterVariance(cov, left)
            rightVar = clusterVariance(cov, right)
            alpha = 1 - leftVar / (leftVar + rightVar)
            weights[left] *= alpha
            weights[right] *= 1 - alpha
            nextClusters.append(left)
            nextClusters.append(right)
        clusters = nextClusters
    return weights / weights.sum()


def minVarWeights(cov):
    # long-only minimum variance: solve unconstrained, then drop negatives and re-solve
    active = list(range(len(cov)))
    while True:
        subCov = cov[np.ix_(active, active)]
        raw = np.linalg.solve(subCov, np.ones(len(active)))
        raw = raw / raw.sum()
        if (raw >= 0).all():
            break
        active = [active[i] for i in range(len(active)) if raw[i] > 0]
    weights = np.zeros(len(cov))
    weights[active] = raw
    return weights


def inverseVolWeights(cov):
    inverseVol = 1 / np.sqrt(np.diag(cov))
    return inverseVol / inverseVol.sum()


def equalWeights(cov):
    return np.ones(len(cov)) / len(cov)


def blockBootstrap(returns, rng):
    n = len(returns)
    starts = rng.integers(0, n - BLOCK_LENGTH, size=n // BLOCK_LENGTH + 1)
    rows = np.concatenate([np.arange(s, s + BLOCK_LENGTH) for s in starts])[:n]
    return returns[rows]


def bootstrapStability(returns, tickers):
    rng = np.random.default_rng(SEED)
    baseCov = sampleCov(returns)
    baseHrp = hrpWeights(baseCov)
    baseMinVar = minVarWeights(baseCov)
    hrpRuns = []
    minVarRuns = []
    for run in range(BOOTSTRAP_RUNS):
        resampled = blockBootstrap(returns, rng)
        cov = sampleCov(resampled)
        hrpRuns.append(hrpWeights(cov))
        minVarRuns.append(minVarWeights(cov))
    hrpRuns = np.array(hrpRuns)
    minVarRuns = np.array(minVarRuns)

    table = pd.DataFrame({
        "hrpWeight": baseHrp,
        "hrpLow": np.percentile(hrpRuns, 5, axis=0),
        "hrpHigh": np.percentile(hrpRuns, 95, axis=0),
        "minVarWeight": baseMinVar,
        "minVarLow": np.percentile(minVarRuns, 5, axis=0),
        "minVarHigh": np.percentile(minVarRuns, 95, axis=0),
    }, index=tickers)

    # turnover a fund would face if the true data were any of the resamples
    hrpShift = np.mean(0.5 * np.abs(hrpRuns - baseHrp).sum(axis=1))
    minVarShift = np.mean(0.5 * np.abs(minVarRuns - baseMinVar).sum(axis=1))
    # how often does each method keep the same top 3 holdings
    baseTopHrp = set(np.argsort(-baseHrp)[:3])
    baseTopMinVar = set(np.argsort(-baseMinVar)[:3])
    hrpSameTop = np.mean([set(np.argsort(-w)[:3]) == baseTopHrp for w in hrpRuns])
    minVarSameTop = np.mean([set(np.argsort(-w)[:3]) == baseTopMinVar for w in minVarRuns])
    return table, hrpShift, minVarShift, hrpSameTop, minVarSameTop, hrpRuns, minVarRuns


def outOfSample(returns, weightFunction, covFunction):
    portfolioReturns = []
    weightHistory = []
    shrinkValues = []
    predictedVols = []
    realizedVols = []
    for start in range(LOOKBACK_WEEKS, len(returns), HOLD_WEEKS):
        window = returns[start - LOOKBACK_WEEKS:start]
        if covFunction == "ledoitWolf":
            cov, shrink = ledoitWolf(window)
            shrinkValues.append(shrink)
        else:
            cov = sampleCov(window)
        weights = weightFunction(cov)
        weightHistory.append(weights)
        held = returns[start:start + HOLD_WEEKS]
        # simple returns for the hold period, weights drift is ignored for clarity
        heldReturns = np.log(np.exp(held) @ weights)
        portfolioReturns.extend(list(heldReturns))
        # what the model said the risk would be vs what showed up
        predictedVols.append(np.sqrt(weights @ cov @ weights))
        realizedVols.append(np.sqrt(np.mean(heldReturns ** 2)))
    portfolioReturns = np.array(portfolioReturns)
    weightHistory = np.array(weightHistory)
    turnover = np.mean(0.5 * np.abs(np.diff(weightHistory, axis=0)).sum(axis=1))
    wealth = np.exp(np.cumsum(portfolioReturns))
    peak = np.maximum.accumulate(wealth)
    maxDrawdown = (wealth / peak - 1).min()
    return {
        "annualReturn": np.mean(portfolioReturns) * 52,
        "annualVol": np.std(portfolioReturns, ddof=1) * np.sqrt(52),
        "maxDrawdown": maxDrawdown,
        "turnover": turnover,
        "shrink": np.mean(shrinkValues) if len(shrinkValues) > 0 else 0,
        "riskSurprise": np.sqrt(np.mean(np.array(realizedVols) ** 2)) / np.sqrt(np.mean(np.array(predictedVols) ** 2)),
        "effectiveHoldings": np.mean(1 / (weightHistory ** 2).sum(axis=1)),
        "wealth": wealth,
    }


def plotStability(table):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["hrpWeight"] * 100, width=0.38, color=PLUM, label="HRP")
    ax.errorbar(x - 0.2, table["hrpWeight"] * 100, yerr=[(table["hrpWeight"] - table["hrpLow"]).clip(lower=0) * 100, (table["hrpHigh"] - table["hrpWeight"]).clip(lower=0) * 100], fmt="none", ecolor=INK, capsize=2, linewidth=0.8)
    ax.bar(x + 0.2, table["minVarWeight"] * 100, width=0.38, color=GOLD, label="minimum variance")
    ax.errorbar(x + 0.2, table["minVarWeight"] * 100, yerr=[(table["minVarWeight"] - table["minVarLow"]).clip(lower=0) * 100, (table["minVarHigh"] - table["minVarWeight"]).clip(lower=0) * 100], fmt="none", ecolor=INK, capsize=2, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.set_ylabel("Weight (%)")
    ax.set_title("Weights with 90% bootstrap range (300 resamples of 2015-2026 weeks)")
    ax.legend()
    saveChart(fig, "weight_stability.png")


def plotDendrogram(cov, tickers):
    setChartStyle()
    order, tree = clusterOrder(cov)
    fig, ax = plt.subplots(figsize=(9, 4))
    dendrogram(tree, labels=tickers, ax=ax, color_threshold=0, above_threshold_color=INK)
    ax.set_title("How HRP groups the 13 ETFs (correlation distance)")
    ax.set_ylabel("Distance")
    saveChart(fig, "dendrogram.png")


def plotWealth(results, dates):
    setChartStyle()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    colors = {"HRP": PLUM, "HRP + Ledoit-Wolf": FOREST, "min variance": GOLD, "min variance + Ledoit-Wolf": "#c9184a", "equal weight": STONE}
    for name, colorValue in colors.items():
        wealth = results[name]["wealth"]
        ax.plot(dates[:len(wealth)], wealth, color=colorValue, linewidth=1.2, label=name)
    ax.set_ylabel("Growth of $1")
    ax.set_title("Out of sample: refit quarterly on the last 2 years")
    ax.legend(loc="upper left", ncol=2)
    saveChart(fig, "out_of_sample.png")


def main():
    weekly = getWeeklyReturns()
    tickers = list(weekly.columns)
    returns = weekly.to_numpy()
    print("Weeks: " + str(len(returns)) + ", assets: " + str(len(tickers)))

    table, hrpShift, minVarShift, hrpSameTop, minVarSameTop, hrpRuns, minVarRuns = bootstrapStability(returns, tickers)
    print()
    print((table * 100).round(1).to_string())
    print()
    print("Average weight shift per resample: HRP " + str(round(hrpShift * 100, 1)) + "%, min variance " + str(round(minVarShift * 100, 1)) + "%")
    print("Resamples with the same top 3 holdings: HRP " + str(round(hrpSameTop * 100)) + "%, min variance " + str(round(minVarSameTop * 100)) + "%")
    minVarZeroShare = (minVarRuns < 0.005).mean() * 100
    print("Min variance weights below 0.5%: " + str(round(minVarZeroShare)) + "% of all asset-resample pairs")

    results = {
        "HRP": outOfSample(returns, hrpWeights, "sample"),
        "HRP + Ledoit-Wolf": outOfSample(returns, hrpWeights, "ledoitWolf"),
        "min variance": outOfSample(returns, minVarWeights, "sample"),
        "min variance + Ledoit-Wolf": outOfSample(returns, minVarWeights, "ledoitWolf"),
        "inverse vol": outOfSample(returns, inverseVolWeights, "sample"),
        "equal weight": outOfSample(returns, equalWeights, "sample"),
    }
    rows = []
    for name, result in results.items():
        rows.append({"method": name, "annualReturn": round(result["annualReturn"] * 100, 2), "annualVol": round(result["annualVol"] * 100, 2), "returnPerVol": round(result["annualReturn"] / result["annualVol"], 2), "maxDrawdown": round(result["maxDrawdown"] * 100, 1), "quarterlyTurnover": round(result["turnover"] * 100, 1), "riskSurprise": round(result["riskSurprise"], 2), "effectiveHoldings": round(result["effectiveHoldings"], 1), "avgShrink": round(result["shrink"], 2)})
    oosTable = pd.DataFrame(rows).set_index("method")
    print()
    print("Out of sample, " + str(weekly.index[LOOKBACK_WEEKS].date()) + " to " + str(weekly.index[-1].date()) + ":")
    print(oosTable.to_string())

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    table.round(4).to_csv(os.path.join(OUTPUT_FOLDER, "bootstrap_weights.csv"))
    oosTable.to_csv(os.path.join(OUTPUT_FOLDER, "out_of_sample.csv"))
    plotStability(table)
    plotDendrogram(sampleCov(returns), tickers)
    plotWealth(results, weekly.index[LOOKBACK_WEEKS:])


if __name__ == "__main__":
    main()
