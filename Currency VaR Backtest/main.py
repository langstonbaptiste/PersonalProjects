'''
Currency VaR Backtest
Langston Baptiste

A US investor holds $1M of foreign currency, split evenly across eight currencies
(the unhedged FX exposure an international fund carries without thinking about it).

Question: which one-day 99% VaR model would have held up on this basket from 2000 to 2026,
and which currencies cause the breaches?

Models (each uses only data from before the day it forecasts)
    historical   1st percentile of the last 250 days
    normal       250-day standard deviation times the normal quantile
    ewma         RiskMetrics volatility, lambda 0.94
    filtered     past returns rescaled to today's EWMA volatility

Grades: Kupiec (breach count), Christoffersen (breach clustering), Basel traffic light,
and an expected shortfall check at 97.5%.

Data: Federal Reserve H.10 daily exchange rates (via the datasets/exchange-rates project on GitHub).
Set UPDATE_DATA = True to download the latest file.
'''

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv"
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "exchangeRates.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

POSITION = 1000000
CURRENCIES = {"Euro": "EUR", "Japan": "JPY", "United Kingdom": "GBP", "Switzerland": "CHF",
              "Canada": "CAD", "Australia": "AUD", "Mexico": "MXN", "Brazil": "BRL"}
START_DATE = "1999-01-04"
CONFIDENCE = 0.99
ES_CONFIDENCE = 0.975
WINDOW = 250
LAMBDA = 0.94
MODELS = ["historical", "normal", "ewma", "filtered"]

NAVY = "#14213d"
ORANGE = "#fca311"
STEEL = "#7d8597"
BACKGROUND = "#ffffff"


def getRates():
    if UPDATE_DATA:
        raw = pd.read_csv(DATA_URL, parse_dates=["Date"])
        wide = raw.pivot_table(index="Date", columns="Country", values="Exchange rate")
        wide = wide.loc["1995-01-01":, list(CURRENCIES.keys())]
        wide.rename_axis("date").to_csv(DATA_FILE)
    rates = pd.read_csv(DATA_FILE, parse_dates=["date"]).set_index("date")
    return rates[list(CURRENCIES.keys())].rename(columns=CURRENCIES)


def basketReturns(rates):
    # rates are foreign units per dollar, so a long foreign position gains when the rate falls
    rates = rates.loc[START_DATE:].ffill().dropna()
    currencyReturns = rates.shift(1) / rates - 1
    currencyReturns = currencyReturns.dropna()
    weights = np.ones(len(CURRENCIES)) / len(CURRENCIES)
    portfolio = currencyReturns @ weights
    return portfolio, currencyReturns


def ewmaVol(values):
    variances = np.zeros(len(values))
    variances[0] = np.var(values[:WINDOW])
    for i in range(1, len(values)):
        variances[i] = LAMBDA * variances[i - 1] + (1 - LAMBDA) * values[i - 1] ** 2
    return np.sqrt(variances)


def buildForecasts(portfolio):
    values = portfolio.to_numpy()
    vols = ewmaVol(values)
    scaled = values / vols
    zVar = stats.norm.ppf(1 - CONFIDENCE)
    zEs = stats.norm.ppf(1 - ES_CONFIDENCE)
    esFactor = -stats.norm.pdf(zEs) / (1 - ES_CONFIDENCE)

    rows = []
    for i in range(WINDOW, len(values)):
        past = values[i - WINDOW:i]
        pastRescaled = scaled[i - WINDOW:i] * vols[i]
        pastSd = np.std(past, ddof=1)
        histCut = np.quantile(past, 1 - ES_CONFIDENCE)
        filtCut = np.quantile(pastRescaled, 1 - ES_CONFIDENCE)
        rows.append({
            "date": portfolio.index[i],
            "actual": values[i],
            "historicalVar": np.quantile(past, 1 - CONFIDENCE),
            "normalVar": zVar * pastSd,
            "ewmaVar": zVar * vols[i],
            "filteredVar": np.quantile(pastRescaled, 1 - CONFIDENCE),
            "historicalEs": past[past <= histCut].mean(),
            "normalEs": esFactor * pastSd,
            "ewmaEs": esFactor * vols[i],
            "filteredEs": pastRescaled[pastRescaled <= filtCut].mean(),
            "historicalCut": histCut,
            "normalCut": zEs * pastSd,
            "ewmaCut": zEs * vols[i],
            "filteredCut": filtCut,
        })
    return pd.DataFrame(rows).set_index("date")


def kupiec(breaches, p):
    n = len(breaches)
    x = int(breaches.sum())
    phat = x / n
    nullLike = (n - x) * np.log(1 - p) + x * np.log(p)
    altLike = (n - x) * np.log(1 - phat) + (x * np.log(phat) if x > 0 else 0)
    lr = -2 * (nullLike - altLike)
    return 1 - stats.chi2.cdf(lr, 1)


def christoffersen(breaches):
    hits = breaches.astype(int).to_numpy()
    counts = {"00": 0, "01": 0, "10": 0, "11": 0}
    for i in range(1, len(hits)):
        counts[str(hits[i - 1]) + str(hits[i])] += 1
    n00, n01, n10, n11 = counts["00"], counts["01"], counts["10"], counts["11"]
    pi0 = n01 / (n00 + n01) if n00 + n01 > 0 else 0
    pi1 = n11 / (n10 + n11) if n10 + n11 > 0 else 0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def logOf(x):
        return np.log(x) if x > 0 else 0

    nullLike = (n00 + n10) * logOf(1 - pi) + (n01 + n11) * logOf(pi)
    altLike = n00 * logOf(1 - pi0) + n01 * logOf(pi0) + n10 * logOf(1 - pi1) + n11 * logOf(pi1)
    lr = -2 * (nullLike - altLike)
    return 1 - stats.chi2.cdf(lr, 1), pi1


def gradeModels(forecasts):
    rows = []
    for model in MODELS:
        breaches = forecasts["actual"] < forecasts[model + "Var"]
        christP, afterBreach = christoffersen(breaches)
        rolling = breaches.rolling(250).sum().dropna()
        tailDays = forecasts["actual"] < forecasts[model + "Cut"]
        esRatio = forecasts.loc[tailDays, "actual"].mean() / forecasts.loc[tailDays, model + "Es"].mean()
        rows.append({
            "model": model,
            "breaches": int(breaches.sum()),
            "expected": round(len(breaches) * (1 - CONFIDENCE)),
            "breachRate": round(breaches.mean() * 100, 2),
            "kupiecP": round(kupiec(breaches, 1 - CONFIDENCE), 4),
            "christoffersenP": round(christP, 4),
            "breachAfterBreach": round(afterBreach * 100, 1),
            "redZoneDays": round((rolling >= 10).mean() * 100, 1),
            "esRatio": round(esRatio, 2),
        })
    return pd.DataFrame(rows).set_index("model")


def breachBlame(forecasts, currencyReturns, model):
    # on breach days, which currency lost the most?
    breachDays = forecasts.index[forecasts["actual"] < forecasts[model + "Var"]]
    dayLosses = currencyReturns.loc[breachDays] / len(CURRENCIES)
    shareOfLoss = dayLosses.clip(upper=0).sum() / dayLosses.clip(upper=0).sum().sum() * 100
    worstCount = dayLosses.idxmin(axis=1).value_counts()
    return pd.DataFrame({"shareOfBreachLosses": shareOfLoss.round(1), "daysAsWorstCurrency": worstCount}).fillna(0).sort_values("shareOfBreachLosses", ascending=False)


def setStyle():
    plt.rcParams.update({"figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold",
                         "axes.edgecolor": NAVY, "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})


def plotBreaches(forecasts, model, label, fileName):
    setStyle()
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(forecasts.index, forecasts["actual"] * POSITION / 1000, color=STEEL, linewidth=0.4, label="daily P&L")
    ax.plot(forecasts.index, forecasts[model + "Var"] * POSITION / 1000, color=NAVY, linewidth=1, label=label + " 99% VaR")
    breaches = forecasts["actual"] < forecasts[model + "Var"]
    ax.scatter(forecasts.index[breaches], forecasts["actual"][breaches] * POSITION / 1000, color=ORANGE, s=12, zorder=3, label="breach (" + str(int(breaches.sum())) + ")")
    ax.set_ylabel("Thousands of dollars on $1M")
    ax.set_title("Eight-currency basket vs " + label + " VaR")
    ax.legend(loc="lower left", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def plotRolling(forecasts):
    setStyle()
    fig, ax = plt.subplots(figsize=(11, 4))
    colors = {"historical": STEEL, "normal": ORANGE, "ewma": "#4361ee", "filtered": NAVY}
    for model in MODELS:
        breaches = forecasts["actual"] < forecasts[model + "Var"]
        ax.plot(breaches.rolling(250).sum(), color=colors[model], linewidth=1.1, label=model)
    ax.axhline(4.5, color="#2a9d8f", linewidth=0.8, linestyle="--")
    ax.axhline(9.5, color="#e63946", linewidth=0.8, linestyle="--")
    ax.text(1.005, 4.5 / 25, "yellow", transform=ax.transAxes, fontsize=8)
    ax.text(1.005, 9.5 / 25, "red", transform=ax.transAxes, fontsize=8)
    ax.set_ylim(0, 25)
    ax.set_ylabel("Breaches, trailing 250 days")
    ax.set_title("Basel traffic light by model")
    ax.legend(loc="upper left", ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "traffic_light.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    rates = getRates()
    portfolio, currencyReturns = basketReturns(rates)
    print("Basket days: " + str(len(portfolio)) + " (" + str(portfolio.index[0].date()) + " to " + str(portfolio.index[-1].date()) + ")")
    print("Basket vol: " + str(round(portfolio.std() * np.sqrt(252) * 100, 2)) + "% a year, worst day $" + str(round(portfolio.min() * POSITION)) + " on " + str(portfolio.idxmin().date()))
    print("Excess kurtosis: " + str(round(stats.kurtosis(portfolio), 1)))

    standAlone = (currencyReturns.std() * np.sqrt(252) * 100).round(1)
    print("Stand-alone vol by currency: " + ", ".join(c + " " + str(v) + "%" for c, v in standAlone.items()))

    forecasts = buildForecasts(portfolio)
    grades = gradeModels(forecasts)
    print()
    print(grades.to_string())
    grades.to_csv(os.path.join(OUTPUT_FOLDER, "model_grades.csv"))

    blame = breachBlame(forecasts, currencyReturns.loc[forecasts.index], "normal")
    print()
    print("Who caused the normal model's breaches:")
    print(blame.to_string())
    blame.to_csv(os.path.join(OUTPUT_FOLDER, "breach_blame.csv"))

    print()
    print("Biggest misses vs normal VaR:")
    misses = (forecasts["actual"] - forecasts["normalVar"]).nsmallest(5)
    for day in misses.index:
        worst = currencyReturns.loc[day].idxmin()
        print("  " + str(day.date()) + ": basket " + str(round(forecasts.loc[day, "actual"] * 100, 2)) + "%, VaR " + str(round(forecasts.loc[day, "normalVar"] * 100, 2)) + "%, worst currency " + worst + " " + str(round(currencyReturns.loc[day, worst] * 100, 1)) + "%")

    last = forecasts.iloc[-1]
    print()
    print("Latest forecast (" + str(forecasts.index[-1].date()) + "), on $1M:")
    for model in MODELS:
        print("  " + model + ": VaR $" + str(round(-last[model + "Var"] * POSITION)) + ", ES $" + str(round(-last[model + "Es"] * POSITION)))

    plotBreaches(forecasts, "normal", "normal", "breaches_normal.png")
    plotBreaches(forecasts, "filtered", "filtered historical", "breaches_filtered.png")
    plotRolling(forecasts)


if __name__ == "__main__":
    main()
