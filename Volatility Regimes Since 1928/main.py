'''
Volatility Regimes Since 1928
Langston Baptiste

Question: across almost a century of the S&P 500, does cutting exposure when volatility is high
actually reduce the damage of crashes, or does it just miss the rebounds?

Rules (decided at the close, applied to the next day)
    buyHold        always 100% stocks
    volTarget      exposure = 15% / EWMA vol forecast, capped at 100%
    highVolCash    cash when 21-day realized vol is above the 80th percentile of all vol seen so far
    trend          cash when the index is below its 200-day average
    volTrend       volTarget sizing, but cash when below the 200-day average

The rule is picked on 1928-1975 by Sharpe ratio, then run once on 1976-2026.
Cash earns the T-bill rate. Every change in exposure costs 5 basis points.

Data: S&P 500 total return and T-bill rate (us-market-data project on GitHub), extended with
SPY adjusted closes through Dec 11 2026.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
TRAIN_END = "1975-12-31"
TEST_START = "1976-01-01"
RUN_TEST_SET = True
VOL_TARGET = 0.15
LAMBDA = 0.94
VOL_PERCENTILE = 0.80
TREND_DAYS = 200
COST = 0.0005
RULES = ["buyHold", "volTarget", "highVolCash", "trend", "volTrend"]
CRASHES = {"1930-1932": ("1930-04-10", "1932-06-01"), "1937-1938": ("1937-03-06", "1938-03-31"), "1973-1974": ("1973-01-11", "1974-10-03"),
           "1987": ("1987-08-25", "1987-12-04"), "2000-2002": ("2000-03-24", "2002-10-09"), "2007-2009": ("2007-10-09", "2009-03-09"),
           "2020": ("2020-02-19", "2020-03-23"), "2022": ("2022-01-03", "2022-10-12")}

COAL = "#283618"
OLIVE = "#606c38"
CLAY = "#bc6c25"
WHEAT = "#dda15e"
LINEN = "#fefae0"


def loadMarket():
    table = pd.read_csv(os.path.join(FOLDER, "data", "sp500Daily.csv"), parse_dates=["date"]).set_index("date")
    table["ret"] = table["totalReturnIndex"].pct_change()
    table["cashRate"] = table["billRate"] / 100 / 252
    return table.dropna()


def buildExposures(table):
    logReturns = np.log(1 + table["ret"]).to_numpy()
    ewmaVar = np.zeros(len(logReturns))
    ewmaVar[0] = np.var(logReturns[:250])
    for i in range(1, len(logReturns)):
        ewmaVar[i] = LAMBDA * ewmaVar[i - 1] + (1 - LAMBDA) * logReturns[i - 1] ** 2
    nextVol = np.sqrt((LAMBDA * ewmaVar + (1 - LAMBDA) * logReturns ** 2) * 252)

    realized = pd.Series(logReturns, index=table.index).rolling(21).std() * np.sqrt(252)
    # threshold uses only the vol history up to that day
    threshold = realized.expanding(min_periods=500).quantile(VOL_PERCENTILE)
    average = table["totalReturnIndex"].rolling(TREND_DAYS).mean()
    aboveTrend = (table["totalReturnIndex"] > average).astype(float)

    exposure = pd.DataFrame(index=table.index)
    exposure["buyHold"] = 1.0
    exposure["volTarget"] = np.minimum(1.0, VOL_TARGET / nextVol)
    exposure["highVolCash"] = (realized <= threshold).astype(float)
    exposure["trend"] = aboveTrend
    exposure["volTrend"] = exposure["volTarget"] * aboveTrend
    # skip the first year while the signals warm up, then trade on the next day
    return exposure.shift(1).iloc[500:]


def runRule(table, weights):
    period = table.loc[weights.index]
    trades = weights.diff().abs().fillna(0)
    daily = weights * period["ret"] + (1 - weights) * period["cashRate"] - trades * COST
    wealth = (1 + daily).cumprod()
    excess = daily - period["cashRate"]
    return {
        "daily": daily,
        "wealth": wealth,
        "drawdown": wealth / wealth.cummax() - 1,
        "cagr": wealth.iloc[-1] ** (252 / len(daily)) - 1,
        "vol": daily.std() * np.sqrt(252),
        "sharpe": excess.mean() / excess.std() * np.sqrt(252),
        "exposure": weights.mean(),
        "trades": int((trades > 0.05).sum()),
    }


def scoreRules(table, exposure, start, end):
    period = exposure.loc[start:end]
    results = {}
    rows = []
    for rule in RULES:
        result = runRule(table, period[rule])
        results[rule] = result
        rows.append({"rule": rule, "cagr": round(result["cagr"] * 100, 2), "vol": round(result["vol"] * 100, 1), "sharpe": round(result["sharpe"], 2),
                     "maxDrawdown": round(result["drawdown"].min() * 100, 1), "worstDay": round(result["daily"].min() * 100, 1),
                     "avgExposure": round(result["exposure"] * 100), "bigTrades": result["trades"]})
    return pd.DataFrame(rows).set_index("rule"), results


def crashTable(table, exposure):
    rows = []
    for name, (start, end) in CRASHES.items():
        row = {"crash": name}
        for rule in RULES:
            weights = exposure.loc[start:end, rule]
            if len(weights) == 0:
                continue
            path = runRule(table, weights)["wealth"]
            row[rule] = round((path.iloc[-1] - 1) * 100, 1)
        # one year after the bottom: did the rule get back in?
        after = exposure.loc[end:pd.Timestamp(end) + pd.Timedelta(days=365)]
        if len(after) > 0:
            row["buyHoldNextYear"] = round((runRule(table, after["buyHold"])["wealth"].iloc[-1] - 1) * 100, 1)
            row["volTrendNextYear"] = round((runRule(table, after["volTrend"])["wealth"].iloc[-1] - 1) * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("crash")


def plotTest(results):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    colors = {"buyHold": "#7f7f7f", "volTarget": OLIVE, "highVolCash": WHEAT, "trend": CLAY, "volTrend": COAL}
    for rule in RULES:
        axes[0].plot(results[rule]["wealth"].index, results[rule]["wealth"], color=colors[rule], linewidth=1.2, label=rule)
        axes[1].plot(results[rule]["drawdown"].index, results[rule]["drawdown"] * 100, color=colors[rule], linewidth=0.9)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda value, position: "$" + format(value, "g")))
    axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
    axes[0].set_ylabel("Growth of $1 (log)")
    axes[0].set_title("Test years, 1976-2026")
    axes[0].legend(loc="upper left", ncol=5, frameon=False)
    axes[1].set_ylabel("Drawdown (%)")
    for ax in axes:
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "test_years.png"), dpi=150)
    plt.close(fig)


def plotCrashes(crashes):
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(crashes))
    width = 0.27
    ax.bar(x - width, crashes["buyHold"], width, color="#7f7f7f", label="buy and hold")
    ax.bar(x, crashes["volTarget"], width, color=OLIVE, label="vol target")
    ax.bar(x + width, crashes["volTrend"], width, color=COAL, label="vol target + trend")
    ax.set_xticks(x)
    ax.set_xticklabels(crashes.index)
    ax.axhline(0, color=COAL, linewidth=0.8)
    ax.set_ylabel("Return from peak to bottom (%)")
    ax.set_title("Eight crashes, peak to bottom")
    ax.legend(loc="lower right", frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "crashes.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.facecolor": LINEN, "axes.facecolor": LINEN, "savefig.facecolor": LINEN,
                         "text.color": COAL, "axes.labelcolor": COAL, "xtick.color": COAL, "ytick.color": COAL})
    table = loadMarket()
    exposure = buildExposures(table)
    print("Trading days: " + str(len(exposure)) + " (" + str(exposure.index[0].date()) + " to " + str(exposure.index[-1].date()) + ")")

    trainScores, trainResults = scoreRules(table, exposure, exposure.index[0], TRAIN_END)
    print()
    print("Training, " + str(exposure.index[0].year) + "-1975:")
    print(trainScores.to_string())
    trainScores.to_csv(os.path.join(OUTPUT_FOLDER, "train_scores.csv"))
    pick = trainScores.drop("buyHold")["sharpe"].idxmax()
    print("Picked on training Sharpe: " + pick)

    if RUN_TEST_SET:
        testScores, testResults = scoreRules(table, exposure, TEST_START, exposure.index[-1])
        print()
        print("Test, 1976-2026 (run once):")
        print(testScores.to_string())
        testScores.to_csv(os.path.join(OUTPUT_FOLDER, "test_scores.csv"))
        plotTest(testResults)

    crashes = crashTable(table, exposure)
    print()
    print("Peak to bottom, and the year after the bottom (%):")
    print(crashes.to_string())
    crashes.to_csv(os.path.join(OUTPUT_FOLDER, "crashes.csv"))
    plotCrashes(crashes)

    oct1987 = table.loc["1987-10-19"]
    print()
    print("Oct 19 1987: S&P 500 " + str(round(oct1987["ret"] * 100, 1)) + "%, volTarget exposure that day " + str(round(exposure.loc["1987-10-19", "volTarget"] * 100)) + "%, trend exposure " + str(round(exposure.loc["1987-10-19", "trend"] * 100)) + "%")


if __name__ == "__main__":
    main()
