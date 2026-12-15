'''
Oil Volatility Forecasting
Langston Baptiste

Question: what forecasts the next month of Brent crude volatility best, and does oil
get more volatile after it falls (like stocks) or after it rises?

Forecasts of annualized volatility over the next 21 trading days, made at each close:
    trailing   last 21 days of realized vol
    ewma       RiskMetrics, lambda 0.94
    garch      GARCH(1,1) by maximum likelihood
    gjr        GJR-GARCH(1,1): lets a down day raise volatility more than an up day of the same size
GARCH models are refit every January on all prior data. Scores cover 2011-2026 only.

Data: Brent spot price, daily, from the US EIA via the datasets/oil-prices project on GitHub.
'''

import os
import numpy as np
import pandas as pd
from scipy import optimize, signal
import matplotlib.pyplot as plt

UPDATE_DATA = False
DATA_URL = "https://raw.githubusercontent.com/datasets/oil-prices/main/data/brent-daily.csv"
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "data", "brent.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

HORIZON = 21
LAMBDA = 0.94
FIRST_FIT_YEAR = 2000
TEST_START = "2011-01-01"
FORECASTS = ["trailing", "ewma", "garch", "gjr"]

BLACK = "#0d1b2a"
OIL = "#b5651d"
SEA = "#1b998b"
SAND = "#e9d8a6"
GREY = "#8d99ae"


def getBrent():
    if UPDATE_DATA:
        pd.read_csv(DATA_URL).to_csv(DATA_FILE, index=False)
    brent = pd.read_csv(DATA_FILE, parse_dates=["Date"]).dropna()
    return brent.set_index("Date")["Price"]


def variancePath(returns, omega, alpha, beta, gamma=0.0):
    # sigma2[t] = omega + (alpha + gamma * down[t-1]) * r[t-1]^2 + beta * sigma2[t-1]
    shocks = np.zeros(len(returns))
    down = (returns < 0).astype(float)
    shocks[1:] = omega + (alpha + gamma * down[:-1]) * returns[:-1] ** 2
    startVar = np.var(returns)
    path, _ = signal.lfilter([1.0], [1.0, -beta], shocks, zi=[beta * startVar])
    path[0] = startVar
    return path


def negLogLike(params, returns, asymmetric):
    omega, alpha, beta = params[:3]
    gamma = params[3] if asymmetric else 0.0
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + gamma < 0 or alpha + 0.5 * gamma + beta >= 1:
        return 1e10
    path = variancePath(returns, omega, alpha, beta, gamma)
    if np.any(path <= 0):
        return 1e10
    return 0.5 * np.sum(np.log(path) + returns ** 2 / path)


def fitModel(returns, asymmetric):
    guess = [np.var(returns) * 0.04, 0.06, 0.90] + ([0.04] if asymmetric else [])
    result = optimize.minimize(negLogLike, guess, args=(returns, asymmetric), method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-10, "fatol": 1e-8})
    params = list(result.x)
    return params + ([] if asymmetric else [0.0])


def horizonVol(nextVariance, omega, alpha, beta, gamma):
    persistence = alpha + 0.5 * gamma + beta
    longRun = omega / (1 - persistence)
    steps = persistence ** np.arange(HORIZON)
    average = longRun + (nextVariance - longRun) * steps.mean()
    return np.sqrt(average * 252)


def buildTable(returns):
    values = returns.to_numpy()
    table = pd.DataFrame({"ret": values}, index=returns.index)
    squared = pd.Series(values ** 2, index=returns.index)
    table["realized"] = np.sqrt(squared[::-1].rolling(HORIZON).sum()[::-1].shift(-1) * 252 / HORIZON)
    table["trailing"] = np.sqrt(squared.rolling(HORIZON).sum() * 252 / HORIZON)

    ewmaVar = np.zeros(len(values))
    ewmaVar[0] = np.var(values[:250])
    for i in range(1, len(values)):
        ewmaVar[i] = LAMBDA * ewmaVar[i - 1] + (1 - LAMBDA) * values[i - 1] ** 2
    table["ewma"] = np.sqrt((LAMBDA * ewmaVar + (1 - LAMBDA) * values ** 2) * 252)

    fits = []
    for name, asymmetric in [("garch", False), ("gjr", True)]:
        forecast = np.full(len(values), np.nan)
        for year in sorted(set(returns.index.year)):
            if year < FIRST_FIT_YEAR:
                continue
            omega, alpha, beta, gamma = fitModel(values[returns.index.year < year], asymmetric)
            fits.append({"model": name, "year": year, "omega": omega, "alpha": alpha, "beta": beta, "gamma": gamma})
            path = variancePath(values, omega, alpha, beta, gamma)
            down = (values < 0).astype(float)
            nextVar = omega + (alpha + gamma * down) * values ** 2 + beta * path
            for i in np.where(returns.index.year == year)[0]:
                forecast[i] = horizonVol(nextVar[i], omega, alpha, beta, gamma)
        table[name] = forecast
    return table, pd.DataFrame(fits)


def score(test):
    rows = []
    for name in FORECASTS:
        forecast = test[name]
        realized = test["realized"]
        ratio = realized ** 2 / forecast ** 2
        rows.append({
            "forecast": name,
            "avgForecast": round(forecast.mean() * 100, 1),
            "avgRealized": round(realized.mean() * 100, 1),
            "rmse": round(np.sqrt(np.mean((forecast - realized) ** 2)) * 100, 2),
            "qlike": round(np.mean(ratio - np.log(ratio) - 1), 4),
            "rSquared": round(np.corrcoef(forecast, realized)[0, 1] ** 2, 3),
            "underForecastShare": round((forecast < realized).mean() * 100, 1),
        })
    return pd.DataFrame(rows).set_index("forecast")


def plotWindow(test, start, end, title, fileName):
    window = test.loc[start:end]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.fill_between(window.index, window["realized"] * 100, color=SAND, label="realized, next 21 days")
    ax.plot(window.index, window["gjr"] * 100, color=OIL, linewidth=1.6, label="GJR-GARCH")
    ax.plot(window.index, window["ewma"] * 100, color=SEA, linewidth=1.2, label="EWMA")
    ax.plot(window.index, window["trailing"] * 100, color=GREY, linewidth=1, linestyle="--", label="trailing 21-day")
    ax.set_ylabel("Annualized vol (%)")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)


def plotNewsImpact(lastGarch, lastGjr, returns):
    shocks = np.linspace(-0.10, 0.10, 201)
    baseVar = np.var(returns.loc["2025-01-01":])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for params, label, colorValue in [(lastGarch, "GARCH", GREY), (lastGjr, "GJR-GARCH", OIL)]:
        omega, alpha, beta, gamma = params
        nextVol = np.sqrt((omega + (alpha + gamma * (shocks < 0)) * shocks ** 2 + beta * baseVar) * 252) * 100
        ax.plot(shocks * 100, nextVol, color=colorValue, linewidth=2, label=label)
    ax.set_xlabel("Today's Brent move (%)")
    ax.set_ylabel("Tomorrow's vol forecast (%)")
    ax.set_title("How a one-day move changes the forecast")
    ax.legend(frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "news_impact.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "text.color": BLACK, "axes.labelcolor": BLACK})
    prices = getBrent()
    returns = np.log(prices / prices.shift(1)).dropna()
    print("Brent days: " + str(len(returns)) + " (" + str(returns.index[0].date()) + " to " + str(returns.index[-1].date()) + ")")
    print("Full-sample vol: " + str(round(returns.std() * np.sqrt(252) * 100, 1)) + "%, worst day " + str(round((np.exp(returns.min()) - 1) * 100, 1)) + "% on " + str(returns.idxmin().date()) + ", best day " + str(round((np.exp(returns.max()) - 1) * 100, 1)) + "% on " + str(returns.idxmax().date()))

    table, fits = buildTable(returns)
    test = table.loc[TEST_START:].dropna()
    print("Test days: " + str(len(test)))

    scores = score(test)
    print()
    print(scores.to_string())
    scores.to_csv(os.path.join(OUTPUT_FOLDER, "forecast_scores.csv"))
    fits.round(6).to_csv(os.path.join(OUTPUT_FOLDER, "fits_by_year.csv"), index=False)

    lastGarch = fits[fits["model"] == "garch"].iloc[-1][["omega", "alpha", "beta", "gamma"]].to_numpy(dtype=float)
    lastGjr = fits[fits["model"] == "gjr"].iloc[-1][["omega", "alpha", "beta", "gamma"]].to_numpy(dtype=float)
    persistence = lastGjr[1] + 0.5 * lastGjr[3] + lastGjr[2]
    print()
    print("GJR fit for " + str(int(fits["year"].iloc[-1])) + ": alpha " + str(round(lastGjr[1], 3)) + ", gamma " + str(round(lastGjr[3], 3)) + ", beta " + str(round(lastGjr[2], 3)))
    print("A down day adds " + str(round((lastGjr[1] + lastGjr[3]) / max(lastGjr[1], 1e-9), 1)) + "x the variance of an up day of the same size")
    print("Persistence " + str(round(persistence, 4)) + ", half-life " + str(round(np.log(0.5) / np.log(persistence), 1)) + " days, long-run vol " + str(round(np.sqrt(lastGjr[0] / (1 - persistence) * 252) * 100, 1)) + "%")

    # asymmetry check straight from the data: vol after big down days vs big up days
    nextMonth = table["realized"]
    bigDown = returns <= returns.quantile(0.05)
    bigUp = returns >= returns.quantile(0.95)
    print("Average next-month vol after the worst 5% of days: " + str(round(nextMonth[bigDown].mean() * 100, 1)) + "%, after the best 5%: " + str(round(nextMonth[bigUp].mean() * 100, 1)) + "%")

    print()
    print("Latest (" + str(table.index[-1].date()) + "): GJR " + str(round(table["gjr"].iloc[-1] * 100, 1)) + "%, GARCH " + str(round(table["garch"].iloc[-1] * 100, 1)) + "%, EWMA " + str(round(table["ewma"].iloc[-1] * 100, 1)) + "%, trailing " + str(round(table["trailing"].iloc[-1] * 100, 1)) + "%")

    plotWindow(test, "2020-01-01", "2020-12-31", "Brent volatility forecasts through 2020", "forecasts_2020.png")
    plotWindow(test, "2022-01-01", "2022-12-31", "Brent volatility forecasts through 2022", "forecasts_2022.png")
    plotNewsImpact(lastGarch, lastGjr, returns)


if __name__ == "__main__":
    main()
