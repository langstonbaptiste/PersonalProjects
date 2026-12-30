'''
Player Value Lending
Langston Baptiste

Question: if a soccer club borrowed against its players the way collectors borrow against art, what
loan-to-value (LTV) would keep the lender's expected loss near zero?

A top club's biggest asset is its squad. This model treats 10 players' transfer values as collateral
for a two-year loan and asks how much a lender could safely advance.

Part 1 measures the risk of the collateral from 20 years of Transfermarkt values.

Part 2 simulates the loans (monthly steps, 24 months)
    1. Each player's value moves with a shared transfer-market factor plus his own random move
    2. If LTV rises past the margin-call level, the club must pay the loan down. Some clubs can't, and default.
    3. Clubs can also default for reasons unrelated to player values (a small yearly rate)
    4. On default, the lender waits for the next transfer window and sells at a discount, after costs
    5. Loss = what the lender is owed minus what the sales bring in, floored at zero

Part 3 replays the same loan on real players: pick a date, pick 10 real players, follow their real values.

Inputs marked ASSUMPTION are my estimates.
Data: Transfermarkt player values, 2004 to Sep 2025, via the salimt/football-datasets project on GitHub.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PATHS = 100000
REPLAY_PATHS = 40000
MONTHS = 24
SEED = 11
SQUAD_VALUE = 300000000
PLAYERS = 10
MIN_VALUE = 10000000              # only players worth at least 10M euros count as collateral
LOAN_RATE = 0.08                  # ASSUMPTION
MARGIN_CALL_LTV = 0.70            # ASSUMPTION
CURE_FAILURE = 0.30               # ASSUMPTION: share of margin calls the club can't meet
BASE_DEFAULT = 0.02               # ASSUMPTION: yearly default rate for unrelated reasons
SALE_WAIT_MONTHS = 6              # time to the next transfer window, at most
SALE_COST = 0.10                  # ASSUMPTION: agents, solidarity payments, legal
FORCED_SALE_DISCOUNT = 0.20       # ASSUMPTION: buyers know the club has to sell
LTV_LEVELS = [0.20, 0.30, 0.40, 0.50, 0.60]
AGE_GROUPS = {"under 23": (0, 23), "23 to 26": (23, 27), "27 to 29": (27, 30), "30 and over": (30, 60)}
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")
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


def monthlyValues():
    raw = pd.read_csv(os.path.join(FOLDER, "data", "playerValues.csv"), parse_dates=["date", "birthDate"])
    raw["month"] = raw["date"].dt.to_period("M")
    births = raw.groupby("playerId")["birthDate"].first()
    wide = raw.groupby(["month", "playerId"])["value"].last().unstack()
    wide = wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq="M"))
    # carry each value forward until the next update, but no longer than 18 months
    # a value of zero means retired or without a club
    return wide.ffill(limit=18), births


def yearlyChanges(wide, births):
    # change in log value from each June to the next, for players worth 10M or more at the start
    rows = []
    for year in range(2006, 2025):
        start = wide.loc[pd.Period(str(year) + "-06")]
        end = wide.loc[pd.Period(str(year + 1) + "-06")]
        keep = start.index[(start >= MIN_VALUE)]
        # a player with no value a year later is counted at 5% of his old value, not dropped
        finish = end[keep].fillna(0).clip(lower=0.05 * start[keep])
        age = (pd.Timestamp(year, 6, 30) - births[keep]).dt.days / 365.25
        rows.append(pd.DataFrame({"year": year, "age": age, "change": np.log(finish / start[keep])}))
    changes = pd.concat(rows)
    changes["ageGroup"] = pd.cut(changes["age"], [0, 23, 27, 30, 60], right=False, labels=list(AGE_GROUPS.keys()))
    return changes


def measureRisk(changes):
    drift = changes.groupby("ageGroup", observed=True)["change"].mean()
    centered = changes["change"] - changes["ageGroup"].map(drift).astype(float)
    # the market factor is what all players share in a year after taking out age
    market = centered.groupby(changes["year"]).mean()
    own = centered - changes["year"].map(market)
    table = pd.DataFrame({
        "playerYears": changes.groupby("ageGroup", observed=True).size(),
        "medianChange": (np.exp(changes.groupby("ageGroup", observed=True)["change"].median()) - 1) * 100,
        "averageChange": changes.groupby("ageGroup", observed=True)["change"].apply(lambda c: (np.exp(c).mean() - 1) * 100),
        "ownVol": own.groupby(changes["ageGroup"], observed=True).std() * 100,
        "lostHalf": changes.groupby("ageGroup", observed=True)["change"].apply(lambda c: (c <= np.log(0.5)).mean() * 100),
    })
    return table, market, own


def runLoans(collection, ltv, rng):
    # collection is paths by months, already in euros
    paths = len(collection)
    dt = 1 / 12
    startValue = collection[0, 0]
    loan = startValue * ltv
    balance = np.full(paths, loan)
    alive = np.ones(paths, dtype=bool)
    defaultMonth = np.full(paths, -1)
    defaultBalance = np.zeros(paths)
    everCalled = np.zeros(paths, dtype=bool)
    for m in range(1, MONTHS + 1):
        balance = balance * (1 + LOAN_RATE * dt)
        currentLtv = balance / collection[:, m]
        called = alive & (currentLtv > MARGIN_CALL_LTV)
        everCalled |= called
        fails = called & (rng.random(paths) < CURE_FAILURE)
        unrelated = alive & (rng.random(paths) < BASE_DEFAULT * dt)
        newDefaults = fails | unrelated
        defaultMonth[newDefaults] = m
        defaultBalance[newDefaults] = balance[newDefaults]
        alive &= ~newDefaults
        # a cured call means the club pays the loan back down to the starting LTV
        cured = called & alive
        balance[cured] = ltv * collection[cured, m]
    losses = np.zeros(paths)
    defaultRows = np.where(defaultMonth >= 0)[0]
    proceeds = collection[defaultRows, defaultMonth[defaultRows] + SALE_WAIT_MONTHS] * (1 - FORCED_SALE_DISCOUNT) * (1 - SALE_COST)
    claim = defaultBalance[defaultRows] * (1 + LOAN_RATE * dt) ** SALE_WAIT_MONTHS
    losses[defaultRows] = np.maximum(claim - proceeds, 0)
    lossRate = losses / loan
    return {
        "marginCallChance": round(everCalled.mean() * 100, 1),
        "defaultChance": round((defaultMonth >= 0).mean() * 100, 1),
        "lossChance": round((lossRate > 0).mean() * 100, 2),
        "expectedLoss": round(lossRate.mean() * 100, 2),
        "loss99": round(np.quantile(lossRate, 0.99) * 100, 1),
        "loss999": round(np.quantile(lossRate, 0.999) * 100, 1),
    }


def simulateSquads(drift, marketVol, ownVol, players=PLAYERS, marketShock=0.0, seed=SEED):
    rng = np.random.default_rng(seed)
    dt = 1 / 12
    totalMonths = MONTHS + SALE_WAIT_MONTHS
    # drift is the average change in log value, so no volatility correction is needed
    marketSteps = marketVol * np.sqrt(dt) * rng.standard_normal((PATHS, totalMonths))
    # optional one-time drop in the first 3 months (a 2020-style repricing)
    marketSteps[:, :3] += np.log(1 + marketShock) / 3
    marketPath = np.cumsum(marketSteps, axis=1)
    collection = np.zeros((PATHS, totalMonths))
    for p in range(players):
        ownSteps = drift * dt + ownVol * np.sqrt(dt) * rng.standard_normal((PATHS, totalMonths))
        collection += SQUAD_VALUE / players * np.exp(marketPath + np.cumsum(ownSteps, axis=1))
    return np.column_stack([np.full(PATHS, float(SQUAD_VALUE)), collection]), rng


def realSquads(wide, births, players=PLAYERS, ages=(0, 60)):
    # squads of real players: a random start month, then what their values actually did
    rng = np.random.default_rng(SEED)
    totalMonths = MONTHS + SALE_WAIT_MONTHS
    values = wide.fillna(0).to_numpy()
    starts = [i for i in range(len(wide) - totalMonths) if wide.index[i] >= pd.Period("2006-01")]
    birthMonths = births.reindex(wide.columns)
    collections = []
    perStart = REPLAY_PATHS // len(starts)
    for start in starts:
        age = (wide.index[start].to_timestamp() - birthMonths).dt.days.to_numpy() / 365.25
        eligible = np.where((values[start] >= MIN_VALUE) & (age >= ages[0]) & (age < ages[1]))[0]
        if len(eligible) < 3 * players:
            continue
        for path in range(perStart):
            picks = rng.choice(eligible, players, replace=False)
            history = values[start:start + totalMonths + 1, picks] / values[start, picks]
            collections.append(np.maximum(history, 0.02).mean(axis=1) * SQUAD_VALUE)
    return np.array(collections), rng


def plotAges(changes):
    setChartStyle()
    grouped = changes[changes["age"].between(18, 35)].assign(ageYear=lambda c: c["age"].round()).groupby("ageYear")["change"]
    middle = (np.exp(grouped.median()) - 1) * 100
    low = (np.exp(grouped.quantile(0.10)) - 1) * 100
    high = (np.exp(grouped.quantile(0.90)) - 1) * 100
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.fill_between(middle.index, low, high, color=BLUE, alpha=0.2, label="middle 80% of players")
    ax.plot(middle.index, middle, color=BLUE, linewidth=2, marker="o", markersize=4, label="median")
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Age at the start of the year")
    ax.set_ylabel("Change in value over the next year (%)")
    ax.set_title("What happens to a 10M+ player's value in one year")
    ax.legend()
    saveChart(fig, "value_by_age.png")


def plotLtv(baseTable, stressTable, realTable):
    setChartStyle()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = [str(int(l * 100)) + "%" for l in LTV_LEVELS]
    for ax, column, title, label in [(axes[0], "expectedLoss", "Expected loss", "Expected loss (% of loan)"), (axes[1], "loss99", "Tail loss (1 in 100 loans)", "99th percentile loss (% of loan)")]:
        ax.plot(x, baseTable[column], color=BLUE, marker="o", label="model")
        ax.plot(x, realTable[column], color=INK, marker="s", linestyle="--", label="real players, replayed")
        ax.plot(x, stressTable[column], color=ACCENT, marker="o", label="model with a 2020-size market drop")
        ax.set_xlabel("Loan-to-value at the start")
        ax.set_ylabel(label)
        ax.set_title(title)
    axes[0].legend()
    saveChart(fig, "loss_by_ltv.png")


def main():
    wide, births = monthlyValues()
    changes = yearlyChanges(wide, births)
    riskTable, market, own = measureRisk(changes)
    drift = changes["change"].mean()
    marketVol = market.std()
    ownVol = own.std()
    print("Player-years: " + str(len(changes)) + " by " + str(changes.index.nunique()) + " players worth 10M euros or more")
    print(riskTable.round(1).to_string())
    print("Market factor vol " + str(round(marketVol * 100, 1)) + "%, own vol " + str(round(ownVol * 100, 1)) + "%, average log change " + str(round(drift * 100, 1)) + "% a year")
    print("Market factor by year: " + ", ".join(str(y) + " " + format(v * 100, "+.0f") for y, v in market.items()))
    skew = own.skew()
    print("Own moves: skew " + str(round(skew, 2)) + ", excess kurtosis " + str(round(own.kurt(), 1)))

    # the April 2020 repricing, measured the same way
    before = wide.loc[pd.Period("2020-03")]
    after = wide.loc[pd.Period("2020-04")]
    held = before.index[(before >= MIN_VALUE) & after.notna()]
    shock = after[held].sum() / before[held].sum() - 1
    print("April 2020: total value of " + str(len(held)) + " players fell " + str(round(-shock * 100, 1)) + "% in a month")

    baseSquads, rng = simulateSquads(drift, marketVol, ownVol)
    stressSquads, stressRng = simulateSquads(drift, marketVol, ownVol, marketShock=shock)
    replaySquads, replayRng = realSquads(wide, births)
    tables = {}
    for label, squads in [("model", baseSquads), ("stress", stressSquads), ("real", replaySquads)]:
        rows = []
        for ltv in LTV_LEVELS:
            rows.append({"ltv": int(ltv * 100), **runLoans(squads, ltv, np.random.default_rng(SEED))})
        tables[label] = pd.DataFrame(rows).set_index("ltv")
        print()
        print({"model": "Model, normal market:", "stress": "Model, 2020-size drop at the start:", "real": "Replay on " + str(len(replaySquads)) + " squads of real players:"}[label])
        print(tables[label].to_string())
    for label in ["model", "real"]:
        ends = (baseSquads if label == "model" else replaySquads)[:, 24] / SQUAD_VALUE
        print("Squad value after 2 years, " + label + ": median " + str(round(np.median(ends), 2)) + "x, worst 5% " + str(round(np.quantile(ends, 0.05), 2)) + "x")

    # the real replay again, changing who the players are
    rows = []
    for label, players, ages in [("10 players, any age", 10, (0, 60)), ("one star instead of 10 players", 1, (0, 60)), ("10 players under 23", 10, (0, 23)), ("10 players aged 23 to 26", 10, (23, 27)), ("10 players aged 27 to 29", 10, (27, 30)), ("10 players 30 and over", 10, (30, 60))]:
        squads, replayRng = realSquads(wide, births, players, ages)
        rows.append({"case": label, "medianValueAfter2Years": round(np.median(squads[:, 24]) / SQUAD_VALUE, 2), **runLoans(squads, 0.40, np.random.default_rng(SEED))})
    caseTable = pd.DataFrame(rows).set_index("case")
    print()
    print("Real players at 40% LTV:")
    print(caseTable.to_string())

    fine = {ltv: runLoans(replaySquads, ltv, np.random.default_rng(SEED))["expectedLoss"] for ltv in np.arange(0.20, 0.61, 0.05)}
    safe = [ltv for ltv, loss in fine.items() if loss < 0.25]
    print("Highest LTV with expected loss under 0.25% on real players: " + (str(int(round(max(safe) * 100))) + "%" if len(safe) > 0 else "none"))

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    riskTable.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "value_risk_by_age.csv"))
    for label, table in tables.items():
        table.to_csv(os.path.join(OUTPUT_FOLDER, "loss_by_ltv_" + label + ".csv"))
    caseTable.to_csv(os.path.join(OUTPUT_FOLDER, "cases_40ltv.csv"))
    plotAges(changes)
    plotLtv(tables["model"], tables["stress"], tables["real"])


if __name__ == "__main__":
    main()
