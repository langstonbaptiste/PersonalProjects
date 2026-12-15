'''
SPX Iron Condor Stress Test
Langston Baptiste

Question: an options fund sells 30-day SPX iron condors every month. How much do the long
wings actually protect it in real market shocks, compared with selling a naked strangle?

Steps
    1. Price both books at the Dec 11 2026 close with Black-Scholes and a volatility skew
    2. Replay 13 real shocks since 1997, 11 down and 2 up: move SPX and implied vol by what
       the S&P 500 and VIX actually did, let the days pass, and reprice every option
    3. Check how the loss depends on when in the month the shock hits
    4. Draw the P&L grid across SPX moves and vol moves for both books

SPX options are European and cash-settled, so Black-Scholes fits them better than SPY options.
'''

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(FOLDER, "output")

SPOT = 7050                # about 10x SPY's Dec 11 2026 close of 705.29
ATM_VOL = 0.21
PUT_SKEW = 1.0             # implied vol added per unit of log moneyness below spot
CALL_SKEW = 0.4            # implied vol removed per unit above spot
RATE = 0.04
MULTIPLIER = 100
CAPITAL = 250000
CONDORS = 3

CONDOR = [
    {"leg": "short 6700 put", "qty": -CONDORS, "type": "put", "strike": 6700, "days": 30},
    {"leg": "long 6500 put", "qty": CONDORS, "type": "put", "strike": 6500, "days": 30},
    {"leg": "short 7400 call", "qty": -CONDORS, "type": "call", "strike": 7400, "days": 30},
    {"leg": "long 7600 call", "qty": CONDORS, "type": "call", "strike": 7600, "days": 30},
]
STRANGLE = [leg for leg in CONDOR if leg["qty"] < 0]

# start and end dates of each shock (S&P 500 and VIX closes)
SHOCKS = {
    "Asian crisis, Oct 1997": ("1997-10-17", "1997-10-27"),
    "LTCM, Aug 1998": ("1998-08-14", "1998-08-31"),
    "9/11 reopening, Sep 2001": ("2001-09-10", "2001-09-21"),
    "Lehman, Sep-Oct 2008": ("2008-09-12", "2008-10-10"),
    "Flash crash, May 2010": ("2010-04-30", "2010-05-07"),
    "US downgrade, Aug 2011": ("2011-07-29", "2011-08-08"),
    "Volmageddon, Feb 2018": ("2018-02-01", "2018-02-08"),
    "COVID, Feb-Mar 2020": ("2020-02-21", "2020-03-16"),
    "Yen carry unwind, Aug 2024": ("2024-08-01", "2024-08-05"),
    "Tariff selloff, Apr 2025": ("2025-04-02", "2025-04-08"),
    "Nov 2026 selloff": ("2026-11-13", "2026-11-20"),
    "Rally: CPI surprise, Nov 2022": ("2022-11-09", "2022-11-11"),
    "Rally: tariff pause, Apr 2025": ("2025-04-08", "2025-04-09"),
}

INK = "#2b2d42"
RED = "#d90429"
TEAL = "#2a9d8f"
LIGHT = "#edf2f4"


def impliedVol(strike, spot, atmVol):
    moneyness = np.log(strike / spot)
    vol = atmVol - PUT_SKEW * moneyness if moneyness < 0 else atmVol - CALL_SKEW * moneyness
    return max(vol, 0.05)


def blackScholes(kind, spot, strike, years, vol):
    if years <= 0:
        return max(spot - strike, 0) if kind == "call" else max(strike - spot, 0)
    d1 = (np.log(spot / strike) + (RATE + 0.5 * vol ** 2) * years) / (vol * np.sqrt(years))
    d2 = d1 - vol * np.sqrt(years)
    if kind == "call":
        return spot * stats.norm.cdf(d1) - strike * np.exp(-RATE * years) * stats.norm.cdf(d2)
    return strike * np.exp(-RATE * years) * stats.norm.cdf(-d2) - spot * stats.norm.cdf(-d1)


def bookValue(book, spot, atmVol, daysPassed=0):
    total = 0.0
    for leg in book:
        years = max(leg["days"] - daysPassed, 0) / 365
        total += leg["qty"] * MULTIPLIER * blackScholes(leg["type"], spot, leg["strike"], years, impliedVol(leg["strike"], spot, atmVol))
    return total


def greeks(book):
    base = bookValue(book, SPOT, ATM_VOL)
    bump = SPOT * 0.01
    up = bookValue(book, SPOT + bump, ATM_VOL)
    down = bookValue(book, SPOT - bump, ATM_VOL)
    return {
        "premium": -base,
        "deltaPerPoint": (up - down) / (2 * bump),
        "gammaPerPoint": (up - 2 * base + down) / bump ** 2,
        "vegaPerVolPoint": bookValue(book, SPOT, ATM_VOL + 0.01) - base,
        "thetaPerDay": bookValue(book, SPOT, ATM_VOL, daysPassed=1) - base,
    }


def loadMarket():
    sp500 = pd.read_csv(os.path.join(FOLDER, "data", "sp500.csv"), parse_dates=["date"]).set_index("date")["totalReturnIndex"]
    vix = pd.read_csv(os.path.join(FOLDER, "data", "vix.csv"), parse_dates=["date"]).set_index("date")["close"]
    return sp500, vix


def shockMoves(sp500, vix):
    rows = []
    for name, (start, end) in SHOCKS.items():
        rows.append({
            "shock": name,
            "spxMove": sp500.loc[:end].iloc[-1] / sp500.loc[:start].iloc[-1] - 1,
            "vixChange": vix.loc[:end].iloc[-1] - vix.loc[:start].iloc[-1],
            "days": (pd.Timestamp(end) - pd.Timestamp(start)).days,
        })
    return pd.DataFrame(rows).set_index("shock")


def replay(book, moves, daysIntoTrade=0):
    start = bookValue(book, SPOT, ATM_VOL, daysIntoTrade)
    results = []
    for name, move in moves.iterrows():
        newSpot = SPOT * (1 + move["spxMove"])
        newVol = ATM_VOL + move["vixChange"] / 100
        end = bookValue(book, newSpot, newVol, daysIntoTrade + move["days"])
        results.append(end - start)
    return np.array(results)


def maxLoss():
    width = (6700 - 6500) * MULTIPLIER * CONDORS
    credit = greeks(CONDOR)["premium"]
    return width - credit


def grid(book):
    spxMoves = np.array([-0.20, -0.12, -0.08, -0.05, -0.03, 0, 0.03, 0.05, 0.08])
    volMoves = np.array([-5, 0, 5, 10, 20, 30])
    base = bookValue(book, SPOT, ATM_VOL)
    values = np.zeros((len(volMoves), len(spxMoves)))
    for i in range(len(volMoves)):
        for j in range(len(spxMoves)):
            values[i, j] = (bookValue(book, SPOT * (1 + spxMoves[j]), ATM_VOL + volMoves[i] / 100) - base) / CAPITAL * 100
    labels = [("+" if v > 0 else "") + str(v) for v in volMoves]
    return pd.DataFrame(values, index=labels, columns=[str(int(round(m * 100))) + "%" for m in spxMoves])


def plotReplay(table):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(table))
    ax.barh(y + 0.2, table["strangle"], height=0.38, color=RED, label="naked strangle")
    ax.barh(y - 0.2, table["ironCondor"], height=0.38, color=TEAL, label="iron condor")
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.axvline(-maxLoss() / CAPITAL * 100, color=TEAL, linewidth=1, linestyle=":")
    ax.text(-maxLoss() / CAPITAL * 100, len(table) - 0.4, " condor max loss", color=TEAL, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(table.index)
    ax.invert_yaxis()
    ax.set_xlabel("P&L, % of $250K capital")
    ax.set_title("Thirteen real shocks replayed on today's SPX books")
    ax.legend(loc="lower left", frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_FOLDER, "shock_replay.png"), dpi=150)
    plt.close(fig)


def plotGrids(condorGrid, strangleGrid):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    limit = max(np.abs(condorGrid.to_numpy()).max(), np.abs(strangleGrid.to_numpy()).max())
    for ax, frame, title in [(axes[0], strangleGrid, "Naked strangle"), (axes[1], condorGrid, "Iron condor")]:
        image = ax.imshow(frame.to_numpy(), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(frame.columns)))
        ax.set_xticklabels(frame.columns)
        ax.set_yticks(range(len(frame.index)))
        ax.set_yticklabels(frame.index)
        for i in range(frame.shape[0]):
            for j in range(frame.shape[1]):
                ax.text(j, i, str(round(frame.iloc[i, j])), ha="center", va="center", fontsize=8)
        ax.set_xlabel("SPX move")
        ax.set_title(title + ": instant P&L, % of capital")
    axes[0].set_ylabel("Implied vol shift (pts)")
    fig.colorbar(image, ax=axes, shrink=0.85)
    fig.savefig(os.path.join(OUTPUT_FOLDER, "pnl_grids.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    condorGreeks = greeks(CONDOR)
    strangleGreeks = greeks(STRANGLE)
    print("SPX " + str(SPOT) + ", ATM vol " + str(round(ATM_VOL * 100)) + "%, " + str(CONDORS) + " contracts per leg, capital $" + str(CAPITAL))
    for label, values in [("Iron condor", condorGreeks), ("Strangle", strangleGreeks)]:
        print(label + ": premium $" + str(round(values["premium"])) + ", delta " + str(round(values["deltaPerPoint"], 2)) + " $/pt, gamma " + str(round(values["gammaPerPoint"], 3)) + ", vega $" + str(round(values["vegaPerVolPoint"])) + "/vol pt, theta $" + str(round(values["thetaPerDay"])) + "/day")
    print("Wings cost " + str(round((1 - condorGreeks["premium"] / strangleGreeks["premium"]) * 100, 1)) + "% of the strangle's premium")
    print("Iron condor max loss: $" + str(round(maxLoss())) + " (" + str(round(maxLoss() / CAPITAL * 100, 1)) + "% of capital)")

    sp500, vix = loadMarket()
    moves = shockMoves(sp500, vix)
    table = pd.DataFrame({
        "spxMove": (moves["spxMove"] * 100).round(1),
        "vixChange": moves["vixChange"].round(1),
        "strangle": (replay(STRANGLE, moves) / CAPITAL * 100).round(1),
        "ironCondor": (replay(CONDOR, moves) / CAPITAL * 100).round(1),
    }, index=moves.index)
    table["savedByWings"] = (table["ironCondor"] - table["strangle"]).round(1)
    print()
    print(table.to_string())
    table.to_csv(os.path.join(OUTPUT_FOLDER, "shock_replay.csv"))

    downShocks = table[table["spxMove"] < 0]
    print()
    print("Down shocks: strangle average " + str(round(downShocks["strangle"].mean(), 1)) + "%, condor average " + str(round(downShocks["ironCondor"].mean(), 1)) + "%")
    print("Months of condor premium lost in the worst shock: " + str(round(-table["ironCondor"].min() * CAPITAL / 100 / condorGreeks["premium"], 1)))

    # the same shocks, but hitting with 25 days left vs 5 days left
    timingRows = []
    for daysIn in [0, 10, 20, 25]:
        timingRows.append({
            "daysIntoTrade": daysIn,
            "condorCovid": round(replay(CONDOR, moves.loc[["COVID, Feb-Mar 2020"]].assign(days=0), daysIn)[0] / CAPITAL * 100, 1),
            "condorVolmageddon": round(replay(CONDOR, moves.loc[["Volmageddon, Feb 2018"]].assign(days=0), daysIn)[0] / CAPITAL * 100, 1),
            "strangleVolmageddon": round(replay(STRANGLE, moves.loc[["Volmageddon, Feb 2018"]].assign(days=0), daysIn)[0] / CAPITAL * 100, 1),
        })
    timing = pd.DataFrame(timingRows).set_index("daysIntoTrade")
    print()
    print("Instant shock, by how far into the 30-day trade it hits (% of capital):")
    print(timing.to_string())
    timing.to_csv(os.path.join(OUTPUT_FOLDER, "timing.csv"))

    condorGrid = grid(CONDOR)
    strangleGrid = grid(STRANGLE)
    condorGrid.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "grid_condor.csv"))
    strangleGrid.round(2).to_csv(os.path.join(OUTPUT_FOLDER, "grid_strangle.csv"))
    plotReplay(table)
    plotGrids(condorGrid, strangleGrid)


if __name__ == "__main__":
    main()
