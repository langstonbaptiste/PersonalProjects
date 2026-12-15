# HRP Stability

**Question:** Algory's repo has a Hierarchical Risk Parity (HRP) model. How much do its weights move when the data changes a little, and does it hold up better than minimum variance out of sample?

At the Emory AI Data Lab I ranked MARTA stations for Invest Atlanta under four different factor weightings, then checked which stations stayed near the top under all four. This project applies the same test to HRP. I change the inputs and check whether the answer holds.

## Setup

- **Universe:** 13 ETFs: SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG, GLD, XLE, XLF, VNQ
- **Data:** weekly log returns, Jan 2015 to Dec 2026 (623 weeks)
- **HRP**, written from scratch following Lopez de Prado (2016): correlation distance, single-linkage tree, quasi-diagonal ordering, recursive bisection
- **Compared with:** long-only minimum variance, inverse vol and equal weight
- **Covariance:** sample covariance and Ledoit-Wolf shrinkage, both written from scratch

## Test 1: bootstrap stability

I resampled the 623 weeks 300 times (4-week blocks, so short-term clustering survives) and refit each method every time.

![weights](output/weight_stability.png)

| | HRP | Min variance |
|---|---|---|
| Average weight change vs the base fit | 15.2% | 9.9% |
| Resamples with the same top 3 holdings | 49% | 63% |
| Effective number of holdings | 4.7 | 1.7 |

**Min variance looks more stable, but only because it puts 75% into IEF and 0% into nine of the thirteen ETFs.** Its weights can't move much when most of them are stuck at zero. HRP spreads the risk out, and that means more of its weights can move.

**HRP's instability comes from the tree.** LQD's weight ranges from 6% to 29% across resamples. The dendrogram shows why. Single linkage joins LQD to the equity cluster rather than the bond cluster, and small changes in the data flip it between the two. When LQD changes side, every weight beneath that split moves with it.

![tree](output/dendrogram.png)

## Test 2: out of sample, 2017 to 2026

I refit every 13 weeks on the prior 104 weeks, then held the weights.

| Method | Return | Vol | Return/vol | Max drawdown | Turnover per quarter | Realized ÷ predicted risk | Effective holdings |
|---|---|---|---|---|---|---|---|
| HRP | 3.6% | 7.8% | 0.46 | -19.5% | 10.2% | 1.19 | 4.7 |
| HRP + Ledoit-Wolf | 4.9% | 8.0% | 0.60 | -20.1% | 9.2% | 1.11 | 5.8 |
| Min variance | 3.0% | 5.8% | 0.52 | -18.3% | 6.7% | 1.15 | 1.7 |
| Min variance + Ledoit-Wolf | 3.7% | 6.3% | 0.58 | -19.3% | 7.0% | **1.01** | 3.0 |
| Inverse vol | 6.6% | 9.9% | **0.67** | -20.6% | 2.3% | 1.05 | 9.9 |
| Equal weight | 8.3% | 12.5% | 0.66 | -26.0% | 0.0% | 1.01 | 13.0 |

![oos](output/out_of_sample.png)

## What I found

1. **Optimized portfolios understate their own risk.** Sample-covariance HRP had 19% more risk than it predicted, and min variance had 15% more. An optimizer favors assets whose risk looks lowest in the sample, and those are often the assets whose risk was underestimated.
2. **Ledoit-Wolf shrinkage fixes most of that.** With shrinkage, min variance's realized risk came within 1% of its forecast, and HRP's gap fell from 19% to 11%. Both also earned more return per unit of vol. The change is a single function.
3. **HRP did not beat simple inverse vol here.** Inverse vol had a better return/vol ratio, a quarter of HRP's turnover, and a more accurate risk forecast. HRP's tree adds complexity, and the bootstrap shows it also adds instability.
4. **Every low-risk method lost about 19% at its worst point.** That drawdown was 2022, when bonds and stocks fell together. Each method leaned on bonds to diversify, and in 2022 bonds stopped diversifying. The weekly SPY-TLT correlation was negative through most of 2015 to 2021 and turned positive in 2022.

## What I'd pitch to Algory

Keep HRP, but feed it a Ledoit-Wolf covariance matrix. Test a linkage other than single linkage, and report the bootstrap weight range next to each weight, so members can see which weights are reliable and which are noise.

## Run it

```
pip install -r requirements.txt
python main.py
```

**Data:** weekly log returns from Yahoo Finance adjusted closes, in `data/weeklyReturns.csv`.
