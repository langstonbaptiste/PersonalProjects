# Personal Projects

Langston Baptiste. Emory Goizueta BBA 2029, finance with a math minor and a visual arts major. Quantitative Investment Analyst, Algory Capital (risk division).

These are risk projects I built outside of class. Each folder is a standalone project with its own data, code (`main.py`), charts and write-up, and each one looks at a different market or portfolio.

| Project | Portfolio or market | Question |
|---|---|---|
| [Currency VaR Backtest](Currency%20VaR%20Backtest) | $1M basket of 8 currencies held by a US investor | Which VaR model held up from 2000 to 2026, and which currencies caused the breaches? |
| [Oil Volatility Forecasting](Oil%20Volatility%20Forecasting) | Brent crude | Does GARCH beat simpler forecasts, and does oil get more volatile after it falls? |
| [SPX Iron Condor Stress Test](SPX%20Iron%20Condor%20Stress%20Test) | Short-volatility SPX options book | How much do an iron condor's wings save in 13 real market shocks? |
| [HRP Stability](HRP%20Stability) | 13-ETF multi-asset portfolio | How stable are Hierarchical Risk Parity weights, and does shrinkage help? |
| [Safe Haven Currencies](Safe%20Haven%20Currencies) | Yen, franc and risk currencies against the S&P 500 | Do safe havens rise when stocks crash, and did that change after 2022? |
| [Volatility Regimes Since 1928](Volatility%20Regimes%20Since%201928) | S&P 500, 1928 to 2026 | Does cutting exposure in high volatility help, or does it miss the rebounds? |
| [Art Lending Risk](Art%20Lending%20Risk) | Loans secured by art collections | Why do private banks stop at 50% loan-to-value? |
| [Income Portfolio Risk Attribution](Income%20Portfolio%20Risk%20Attribution) | 30/70 income portfolio for a retiree | Where does a conservative portfolio's risk come from, and why did 2022 hurt? |
| [Natural Gas Tail Risk](Natural%20Gas%20Tail%20Risk) | Henry Hub natural gas | How big do the worst days get, and which side carries more tail risk? |
| [Retirement Sequence Risk](Retirement%20Sequence%20Risk) | $3M 60/40 retirement portfolio, 1871 to 2026 | How much does the order of returns decide whether the money lasts? |
| [Credit Portfolio Capital](Credit%20Portfolio%20Capital) | $1B corporate loan book | How much capital does a concentrated loan book need beyond the Basel formula? |

## Running a project

```
cd "Currency VaR Backtest"
pip install -r requirements.txt
python main.py
```

Every project runs from the data in its own `data/` folder and writes its tables and charts to `output/`. Projects that use public datasets have an `UPDATE_DATA` switch at the top of `main.py` that downloads the latest file.
