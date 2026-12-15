'''
Safe Haven Currencies
Langston Baptiste

Question: the yen and the Swiss franc are called safe havens. Do they actually go up when
US stocks crash, did that change after 2022, and is holding them worth what it costs?

Assets, all from a US investor's point of view (long the foreign currency against the dollar):
    havens        JPY, CHF
    the euro      EUR
    risk currencies AUD, CAD, NOK, MXN, KRW
    oil           Brent
Compared against S&P 500 total return, daily, 1999 to 2026.

Parts
    1. What each asset did on the S&P 500's worst 5% and worst 1% of days
    2. Correlation with stocks in normal vs stress days, with the Forbes-Rigobon correction
    3. Rolling one-year correlation of JPY and CHF with stocks
    4. A hedge test: S&P 500 alone vs S&P 500 plus a 30% overlay in each haven
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
CURRENCIES = {"Japan": "JPY", "Switzerland": "CHF", "Euro": "EUR", "Australia": "AUD", "Canada": "CAD", "Norway": "NOK", "Mexico": "MXN", "South Korea": "KRW"}
HAVENS = ["JPY", "CHF"]
STRESS_SHARE = 0.05
CRASH_SHARE = 0.01
ROLLING_DAYS = 252
OVERLAY = 0.30

NIGHT = "#1d3557"
RED = "#e63946"
ICE = "#a8dadc"
CREAM = "#f1faee"
MID = "#457b9d"


def loadReturns():
    sp500 = pd.read_csv(os.path.join(FOLDER, "data", "sp500.csv"), parse_dates=["date"]).set_index("date")["totalReturnIndex"]
    rates = pd.read_csv(os.path.join(FOLDER, "data", "exchangeRates.csv"), parse_dates=["date"]).set_index("date")
    brent = pd.read_csv(os.path.join(FOLDER, "data", "brent.csv"), parse_dates=["Date"]).dropna().set_index("Date")["Price"]
    days = sp500.index
    table = pd.DataFrame(index=days)
    table["SP500"] = sp500.pct_change()
    for country, code in CURRENCIES.items():
        # rates are foreign units per dollar: a long foreign position gains when the rate falls
        level = rates[country].reindex(days).ffill(limit=3)
        table[code] = level.shift(1) / level - 1
    oil = brent.reindex(days).ffill(limit=3)
    table["Brent"] = oil / oil.shift(1) - 1
    return table.dropna()


def forbesRigobon(rho, delta):
    return rho / np.sqrt(1 + delta * (1 - rho ** 2))


def stressTable(returns):
    stressCut = returns["SP500"].quantile(STRESS_SHARE)
    crashCut = returns["SP500"].quantile(CRASH_SHARE)
    stress = returns[returns["SP500"] <= stressCut]
    crash = returns[returns["SP500"] <= crashCut]
    calm = returns[returns["SP500"] > stressCut]
    delta = stress["SP500"].var() / calm["SP500"].var() - 1
    rows = []
    for asset in returns.columns.drop("SP500"):
        stressCorr = stress[asset].corr(stress["SP500"])
        rows.append({
            "asset": asset,
            "avgOnStressDays": round(stress[asset].mean() * 100, 3),
            "upOnStressDays": round((stress[asset] > 0).mean() * 100),
            "avgOnCrashDays": round(crash[asset].mean() * 100, 3),
            "corrNormal": round(calm[asset].corr(calm["SP500"]), 2),
            "corrStress": round(stressCorr, 2),
            "corrStressAdjusted": round(forbesRigobon(stressCorr, delta), 2),
        })
    return pd.DataFrame(rows).set_index("asset"), stressCut, crashCut, len(stress), len(crash)


def eraSplit(returns):
    rows = []
    for label, start, end in [("1999-2021", "1999-01-01", "2021-12-31"), ("2022-2026", "2022-01-01", "2026-12-31")]:
        part = returns.loc[start:end]
        stress = part[part["SP500"] <= part["SP500"].quantile(STRESS_SHARE)]
        row = {"era": label, "stressDays": len(stress)}
        for asset in HAVENS + ["EUR", "AUD"]:
            row[asset + "Avg"] = round(stress[asset].mean() * 100, 3)
            row[asset + "Corr"] = round(part[asset].corr(part["SP500"]), 2)
        rows.append(row)
    return pd.DataFrame(rows).set_index("era")


def hedgeTest(returns):
    rows = []
    portfolios = {"S&P 500 alone": returns["SP500"]}
    for haven in HAVENS:
        # a currency overlay: S&P 500 plus a 30% long position in the haven funded in dollars
        portfolios["plus 30% " + haven] = returns["SP500"] + OVERLAY * returns[haven]
    wealthPaths = {}
    for name, daily in portfolios.items():
        wealth = (1 + daily).cumprod()
        drawdown = wealth / wealth.cummax() - 1
        cut = daily.quantile(0.01)
        rows.append({
            "portfolio": name,
            "annualReturn": round(((wealth.iloc[-1]) ** (252 / len(daily)) - 1) * 100, 2),
            "annualVol": round(daily.std() * np.sqrt(252) * 100, 2),
            "maxDrawdown": round(drawdown.min() * 100, 1),
            "es99": round(daily[daily <= cut].mean() * 100, 2),
            "worstDay": round(daily.min() * 100, 2),
        })
        wealthPaths[name] = drawdown
    return pd.DataFrame(rows).set_index("portfolio"), wealthPaths


def plotStress(table):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ordered = table.sort_values("avgOnStressDays")
    colors = [MID if v > 0 else RED for v in ordered["avgOnStressDays"]]
    ax.barh(ordered.index, ordered["avgOnStressDays"], color=colors)
    ax.axvline(0, color=NIGHT, linewidth=0.8)
    ax.set_xlabel("Average return on the S&P 500's worst 5% of days (%)")
    ax.set_title("What each asset did on the worst days for US stocks, 1999-2026")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "stress_day_returns.png"), dpi=150)
    plt.close(fig)


def plotRolling(returns):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for asset, colorValue in [("JPY", RED), ("CHF", MID), ("AUD", "#b8b8b8")]:
        ax.plot(returns[asset].rolling(ROLLING_DAYS).corr(returns["SP500"]), color=colorValue, linewidth=1.2, label=asset)
    ax.axhline(0, color=NIGHT, linewidth=0.8)
    ax.set_ylabel("One-year correlation with S&P 500")
    ax.set_title("The yen hedged stocks less after 2022")
    ax.legend(loc="upper left", ncol=3, frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "rolling_correlation.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "text.color": NIGHT, "axes.labelcolor": NIGHT, "xtick.color": NIGHT, "ytick.color": NIGHT,
                         "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM})
    returns = loadReturns()
    print("Days: " + str(len(returns)) + " (" + str(returns.index[0].date()) + " to " + str(returns.index[-1].date()) + ")")

    table, stressCut, crashCut, stressDays, crashDays = stressTable(returns)
    print("Stress days: " + str(stressDays) + " (S&P 500 at or below " + str(round(stressCut * 100, 2)) + "%), crash days: " + str(crashDays) + " (at or below " + str(round(crashCut * 100, 2)) + "%)")
    print()
    print(table.sort_values("avgOnStressDays", ascending=False).to_string())
    table.to_csv(os.path.join(OUTPUT_FOLDER, "stress_table.csv"))

    eras = eraSplit(returns)
    print()
    print(eras.to_string())
    eras.to_csv(os.path.join(OUTPUT_FOLDER, "eras.csv"))

    hedges, drawdowns = hedgeTest(returns)
    print()
    print(hedges.to_string())
    hedges.to_csv(os.path.join(OUTPUT_FOLDER, "hedge_test.csv"))

    rolling = returns["JPY"].rolling(ROLLING_DAYS).corr(returns["SP500"])
    print()
    print("JPY one-year correlation with stocks: low " + str(round(rolling.min(), 2)) + " (" + str(rolling.idxmin().date()) + "), high " + str(round(rolling.max(), 2)) + " (" + str(rolling.idxmax().date()) + "), latest " + str(round(rolling.iloc[-1], 2)))
    print("Share of days the JPY correlation was positive: before 2022 " + str(round((rolling.loc[:"2021-12-31"] > 0).mean() * 100)) + "%, 2022 on " + str(round((rolling.loc["2022-01-01":] > 0).mean() * 100)) + "%")

    plotStress(table)
    plotRolling(returns)


if __name__ == "__main__":
    main()
