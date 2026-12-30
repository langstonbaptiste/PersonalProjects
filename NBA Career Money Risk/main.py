'''
NBA Career Money Risk
Langston Baptiste

Question: an NBA career pays a lot for a few years and then stops around age 30. How much can a player
spend a year for the next 50 years, and how much does the order of market returns decide whether it lasts?

A normal retiree plans for 30 years. A player who leaves the league at 30 has to plan for 50.

Data
    Salaries: every NBA player-season from 1990-91 to 2022-23 (HoopsHype, via a GitHub project)
    Markets: Robert Shiller's monthly US data, 1871-2026 (S&P composite price and dividends, 10-year
    Treasury yield, CPI). Bond returns are built from yield changes on a 10-year par bond.

Tests
    1. What NBA careers actually paid, in today's dollars
    2. Every 50-year stretch starting from 1872 to 1976 (historical rolling windows)
    3. Same returns, opposite order: the sequence effect with the average held fixed
    4. Block bootstrap Monte Carlo, 10,000 post-career lives
    5. Three spending rules: fixed real 4%, guardrails, and 4% of the current balance
    6. What each level of NBA career can safely spend
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


START_WEALTH = 10000000         # savings on the day he leaves the league
SPEND_RATE = 0.04
YEARS = 50
STOCK_SHARE = 0.60
FEE = 0.0075                      # yearly advisory and fund fees
SIMULATIONS = 10000
BLOCK_YEARS = 5
SEED = 3
TAKE_HOME = 0.50                  # ASSUMPTION: share of salary left after federal, state and jock taxes, escrow and agent fees
SAVED = 0.50                      # ASSUMPTION: share of take-home pay he saves while playing
GUARD_HIGH = 0.05                 # guardrails: cut spending 10% if it climbs above 5% of the balance
GUARD_LOW = 0.03                  # raise spending 10% if it falls below 3% of the balance
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
PAPER = "#f8f9fa"
INK = "#212529"
BLUE = "#0077b6"
ACCENT = "#d00000"
GREEN = "#52b788"
GREY = "#adb5bd"

def setChartStyle():
    plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold", "legend.frameon": False})


def saveChart(fig, fileName):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, fileName), dpi=150)
    plt.close(fig)



def bondReturn(oldYield, newYield, months=1):
    # buy a 10-year par bond at the old yield, sell it a month later at the new yield
    coupon = oldYield / 2
    periods = 20 - months / 6
    newRate = newYield / 2
    price = coupon * (1 - (1 + newRate) ** -periods) / newRate + (1 + newRate) ** -periods
    return price - 1 + oldYield * months / 12


def buildAnnualReturns():
    monthly = pd.read_csv(os.path.join(FOLDER, "data", "shillerMonthly.csv"), parse_dates=["date"]).set_index("date")
    stockMonthly = (monthly["price"] + monthly["dividend"] / 12) / monthly["price"].shift(1) - 1
    yields = monthly["longRate"] / 100
    bondMonthly = pd.Series([np.nan] + [bondReturn(yields.iloc[i - 1], yields.iloc[i]) for i in range(1, len(yields))], index=monthly.index)
    inflationMonthly = monthly["cpi"] / monthly["cpi"].shift(1) - 1
    table = pd.DataFrame({"stocks": stockMonthly, "bonds": bondMonthly, "inflation": inflationMonthly}).dropna()
    annual = (1 + table).groupby(table.index.year).prod() - 1
    # keep full calendar years only
    counts = table.groupby(table.index.year).size()
    return annual[counts == 12]


def runRetirement(stockReturns, bondReturns, inflation, rule):
    wealth = START_WEALTH
    spending = START_WEALTH * SPEND_RATE
    priceLevel = 1.0
    realSpending = []
    for year in range(YEARS):
        if rule == "percentOfBalance":
            spending = wealth * SPEND_RATE
        elif rule == "guardrails" and year > 0:
            rate = spending / wealth if wealth > 0 else 1
            if rate > GUARD_HIGH:
                spending *= 0.90
            elif rate < GUARD_LOW:
                spending *= 1.10
        withdrawal = min(spending, wealth)
        realSpending.append(withdrawal / priceLevel)
        wealth -= withdrawal
        portfolioReturn = STOCK_SHARE * stockReturns[year] + (1 - STOCK_SHARE) * bondReturns[year] - FEE
        wealth *= 1 + portfolioReturn
        priceLevel *= 1 + inflation[year]
        if rule != "percentOfBalance":
            spending *= 1 + inflation[year]
        if wealth <= 0:
            wealth = 0
    realSpending = np.array(realSpending)
    return {
        "endRealWealth": wealth / priceLevel,
        "failed": wealth <= 0,
        "yearsFunded": int((realSpending >= START_WEALTH * SPEND_RATE * 0.999).sum()) if rule == "fixed" else YEARS,
        "minRealSpending": realSpending.min(),
        "avgRealSpending": realSpending.mean(),
    }


def historicalWindows(annual, rule):
    rows = []
    years = annual.index.tolist()
    for start in range(0, len(years) - YEARS + 1):
        window = annual.iloc[start:start + YEARS]
        result = runRetirement(window["stocks"].to_numpy(), window["bonds"].to_numpy(), window["inflation"].to_numpy(), rule)
        result["startYear"] = years[start]
        result["avgReturn"] = (STOCK_SHARE * window["stocks"] + (1 - STOCK_SHARE) * window["bonds"]).mean()
        result["firstDecadeReal"] = np.prod(1 + STOCK_SHARE * window["stocks"].iloc[:10] + (1 - STOCK_SHARE) * window["bonds"].iloc[:10] - FEE) / np.prod(1 + window["inflation"].iloc[:10]) - 1
        rows.append(result)
    return pd.DataFrame(rows).set_index("startYear")


def bootstrap(annual, rule):
    rng = np.random.default_rng(SEED)
    values = annual[["stocks", "bonds", "inflation"]].to_numpy()
    rows = []
    for run in range(SIMULATIONS):
        blocks = []
        while len(blocks) < YEARS:
            start = rng.integers(0, len(values) - BLOCK_YEARS)
            blocks.extend(range(start, start + BLOCK_YEARS))
        path = values[blocks[:YEARS]]
        rows.append(runRetirement(path[:, 0], path[:, 1], path[:, 2], rule))
    return pd.DataFrame(rows)


def summarize(results, label):
    return {
        "rule": label,
        "successRate": round((~results["failed"]).mean() * 100, 1),
        "medianEndReal": round(results["endRealWealth"].median() / 1e6, 2),
        "worst10EndReal": round(results["endRealWealth"].quantile(0.10) / 1e6, 2),
        "avgRealSpend": round(results["avgRealSpending"].mean()),
        "worstYearSpend": round(results["minRealSpending"].quantile(0.05)),
    }


def careerTable(cpi):
    pay = pd.read_csv(os.path.join(FOLDER, "data", "salaries1991to2023.csv"))
    # put every season in today's dollars, using the January inside that season
    today = cpi.iloc[-1]
    pay["realSalary"] = pay["salary"] * pay["season"].map(lambda s: today / cpi.loc[str(s) + "-01-01"])
    careers = pay.groupby("player").agg(first=("season", "min"), last=("season", "max"), seasons=("season", "nunique"), earnings=("realSalary", "sum"))
    # only full careers: started after the data begins and gone for at least two seasons before it ends
    return careers[(careers["first"] >= 1992) & (careers["last"] <= 2020)]


def safeRate(annual, target, years):
    # highest first-year spending rate that lasted in at least this share of historical windows
    global YEARS, SPEND_RATE
    savedYears, savedRate = YEARS, SPEND_RATE
    YEARS = years
    best = 0
    for rate in np.arange(0.020, 0.0601, 0.001):
        SPEND_RATE = rate
        if (~historicalWindows(annual, "fixed")["failed"]).mean() >= target:
            best = rate
    YEARS, SPEND_RATE = savedYears, savedRate
    return best


def plotCareers(careers):
    setChartStyle()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    counts = careers["seasons"].clip(upper=16).value_counts().sort_index()
    axes[0].bar(counts.index, counts / len(careers) * 100, color=BLUE)
    axes[0].set_xlabel("Seasons with an NBA paycheck (16 = 16 or more)")
    axes[0].set_ylabel("Share of players (%)")
    axes[0].set_title("Most careers are short")
    axes[1].hist(np.log10(careers["earnings"].clip(lower=1e4)), bins=50, color=GREEN)
    axes[1].set_xticks([4, 5, 6, 7, 8])
    axes[1].set_xticklabels(["$10K", "$100K", "$1M", "$10M", "$100M"])
    axes[1].axvline(np.log10(careers["earnings"].median()), color=ACCENT, linewidth=2, label="median $" + str(round(careers["earnings"].median() / 1e6, 1)) + "M")
    axes[1].set_xlabel("Career salary in 2026 dollars, before tax")
    axes[1].set_ylabel("Players")
    axes[1].set_title("What a career pays")
    axes[1].legend()
    saveChart(fig, "career_earnings.png")


def plotWindows(windows):
    setChartStyle()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = [ACCENT if failed else BLUE for failed in windows["failed"]]
    axes[0].bar(windows.index, windows["endRealWealth"] / 1e6, color=colors, width=0.9)
    axes[0].set_xlabel("Year he leaves the league")
    failedYears = windows.index[windows["failed"]]
    axes[0].scatter(failedYears, np.zeros(len(failedYears)) + 0.15, color=ACCENT, marker="x", s=30, zorder=3, label="ran out of money")
    axes[0].legend(loc="upper left")
    axes[0].set_ylabel("Real wealth after 50 years (millions, started at 10)")
    axes[0].set_title("Every 50-year stretch since 1872")
    axes[1].scatter(windows["firstDecadeReal"] * 100, windows["endRealWealth"] / 1e6, color=colors, s=14)
    axes[1].set_xlabel("Cumulative real return in the first 10 years (%)")
    axes[1].set_ylabel("Real wealth after 50 years (millions)")
    axes[1].set_title("The first decade decides most of it")
    axes[1].axvline(0, color=INK, linewidth=0.6)
    saveChart(fig, "historical_windows.png")


def plotSequence(annual, startYear):
    setChartStyle()
    window = annual.loc[startYear:startYear + YEARS - 1]
    fig, ax = plt.subplots(figsize=(10, 4.3))
    for order, label, colorValue in [(1, "actual order from " + str(startYear), ACCENT), (-1, "same returns, reversed", BLUE)]:
        stocks = window["stocks"].to_numpy()[::order]
        bonds = window["bonds"].to_numpy()[::order]
        inflation = window["inflation"].to_numpy()[::order]
        wealth = START_WEALTH
        spending = START_WEALTH * SPEND_RATE
        priceLevel = 1.0
        path = [wealth]
        for year in range(YEARS):
            wealth = max(wealth - spending, 0) * (1 + STOCK_SHARE * stocks[year] + (1 - STOCK_SHARE) * bonds[year] - FEE)
            priceLevel *= 1 + inflation[year]
            spending *= 1 + inflation[year]
            path.append(max(wealth, 0) / priceLevel)
        ax.plot(range(YEARS + 1), np.array(path) / 1e6, color=colorValue, linewidth=2, label=label)
    ax.set_xlabel("Years after leaving the league")
    ax.set_ylabel("Real wealth (millions)")
    ax.set_title("Same 50 returns, same average, different order")
    ax.legend()
    saveChart(fig, "sequence_effect.png")


def main():
    monthly = pd.read_csv(os.path.join(FOLDER, "data", "shillerMonthly.csv")).set_index("date")
    careers = careerTable(monthly["cpi"].dropna())
    print("Finished careers: " + str(len(careers)) + " players who started 1991-92 or later and were gone by 2020-21")
    print("Seasons: median " + str(round(careers["seasons"].median())) + ", average " + str(round(careers["seasons"].mean(), 1)) + ", " + str(round((careers["seasons"] <= 3).mean() * 100)) + "% lasted 3 or fewer")
    print("Career salary in 2026 dollars: median $" + str(round(careers["earnings"].median() / 1e6, 1)) + "M, top 10% hold " + str(round(careers["earnings"].nlargest(len(careers) // 10).sum() / careers["earnings"].sum() * 100)) + "% of it")
    print()
    annual = buildAnnualReturns()
    print("Years of data: " + str(annual.index[0]) + "-" + str(annual.index[-1]) + " (" + str(len(annual)) + ")")
    print("Average real return: stocks " + str(round(((1 + annual["stocks"]) / (1 + annual["inflation"]) - 1).mean() * 100, 2)) + "%, bonds " + str(round(((1 + annual["bonds"]) / (1 + annual["inflation"]) - 1).mean() * 100, 2)) + "%")

    rules = [("fixed", "fixed real 4%"), ("guardrails", "guardrails 3-5%"), ("percentOfBalance", "4% of balance")]
    historicalRows = []
    bootstrapRows = []
    windowsByRule = {}
    for rule, label in rules:
        windows = historicalWindows(annual, rule)
        windowsByRule[rule] = windows
        historicalRows.append(summarize(windows, label))
        bootstrapRows.append(summarize(bootstrap(annual, rule), label))
    historicalTable = pd.DataFrame(historicalRows).set_index("rule")
    bootstrapTable = pd.DataFrame(bootstrapRows).set_index("rule")
    print()
    print("Historical 50-year windows (" + str(len(windowsByRule["fixed"])) + " start years):")
    print(historicalTable.to_string())
    print()
    print("Block bootstrap, " + str(SIMULATIONS) + " post-career lives:")
    print(bootstrapTable.to_string())

    fixed = windowsByRule["fixed"]
    failures = fixed[fixed["failed"]]
    print()
    print("Fixed 4% failed in start years: " + ", ".join(str(y) for y in failures.index))
    corrFirst = np.corrcoef(fixed["firstDecadeReal"], fixed["endRealWealth"])[0, 1]
    corrAvg = np.corrcoef(fixed["avgReturn"], fixed["endRealWealth"])[0, 1]
    print("Correlation with ending wealth: first-decade real return " + str(round(corrFirst, 2)) + ", 50-year average nominal return " + str(round(corrAvg, 2)))

    # pick the worst start year and show the reversed sequence
    worstYear = fixed["endRealWealth"].idxmin() if len(failures) == 0 else failures["avgReturn"].idxmax()
    window = annual.loc[worstYear:worstYear + YEARS - 1]
    forward = runRetirement(window["stocks"].to_numpy(), window["bonds"].to_numpy(), window["inflation"].to_numpy(), "fixed")
    backward = runRetirement(window["stocks"].to_numpy()[::-1], window["bonds"].to_numpy()[::-1], window["inflation"].to_numpy()[::-1], "fixed")
    print()
    print("Start " + str(worstYear) + ": actual order ends with $" + str(round(forward["endRealWealth"] / 1e6, 2)) + "M real (" + ("ran out" if forward["failed"] else "lasted") + "), reversed order ends with $" + str(round(backward["endRealWealth"] / 1e6, 2)) + "M")

    print(str(worstYear) + " window average yearly return " + str(round(fixed.loc[worstYear, "avgReturn"] * 100, 2)) + "% vs " + str(round(fixed["avgReturn"].median() * 100, 2)) + "% median window")

    # how much do fees matter for the fixed rule
    global FEE
    savedFee = FEE
    for testFee in [0.0, 0.0025, 0.0075, 0.0125]:
        FEE = testFee
        testWindows = historicalWindows(annual, "fixed")
        print("Fixed 4% with " + str(testFee * 100) + "% fees: historical success " + str(round((~testWindows["failed"]).mean() * 100, 1)) + "%")
    FEE = savedFee

    print()
    rates = {}
    for years in [30, 50]:
        for target in [0.95, 1.0]:
            rates[(years, target)] = safeRate(annual, target, years)
            print("Highest fixed spending rate that lasted " + str(years) + " years in " + str(round(target * 100)) + "% of windows: " + str(round(rates[(years, target)] * 100, 1)) + "%")
    rows = []
    for share in [0.25, 0.50, 0.75, 0.90, 0.99]:
        earnings = careers["earnings"].quantile(share)
        near = careers[(careers["earnings"].rank(pct=True) - share).abs() <= 0.02]
        savings = earnings * TAKE_HOME * SAVED
        rows.append({"careerRank": str(round(share * 100)) + "th percentile", "seasons": round(near["seasons"].mean(), 1), "careerSalary": round(earnings), "savedAtExit": round(savings), "safeYearlySpending": round(savings * rates[(50, 0.95)])})
    spendingTable = pd.DataFrame(rows).set_index("careerRank")
    print()
    print("What each career can spend for 50 years (saves half of take-home pay):")
    print(spendingTable.to_string())
    needed = 100000 / rates[(50, 0.95)] / SAVED / TAKE_HOME
    print("Career salary needed to spend $100K a year for 50 years: $" + str(round(needed / 1e6, 1)) + "M, reached by " + str(round((careers["earnings"] >= needed).mean() * 100)) + "% of players")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    spendingTable.to_csv(os.path.join(OUTPUT_FOLDER, "spending_by_career.csv"))
    plotCareers(careers)
    historicalTable.to_csv(os.path.join(OUTPUT_FOLDER, "historical_by_rule.csv"))
    bootstrapTable.to_csv(os.path.join(OUTPUT_FOLDER, "bootstrap_by_rule.csv"))
    fixed.round(4).to_csv(os.path.join(OUTPUT_FOLDER, "windows_fixed_4pct.csv"))
    plotWindows(fixed)
    plotSequence(annual, worstYear)


if __name__ == "__main__":
    main()
