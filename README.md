# Personal Projects

Langston Baptiste. Emory Goizueta BBA 2029, finance with a math minor and a visual arts major. Quantitative Investment Analyst, Algory Capital (risk division).

These are projects I built outside of class. Each one takes a method from financial risk and runs it on professional basketball or soccer. Each folder is standalone, with its own data, code (`main.py`), charts and write-up.

| Project | Covers | Method | Question |
|---|---|---|---|
| [NBA Blowout VaR Backtest](NBA%20Blowout%20VaR%20Backtest) | NBA, all 30 teams | Value at risk | Which VaR model calls a team's worst nights, and what causes the breaches? |
| [NBA Volatility Forecasting](NBA%20Volatility%20Forecasting) | NBA, all 30 teams | GARCH | Are some teams really erratic, and does a bad loss make a team wilder? |
| [Star Injury Stress Test](Star%20Injury%20Stress%20Test) | NBA, 718 team-seasons | Stress testing | How much does a deep roster save when the star goes down? |
| [Power Rating Stability](Power%20Rating%20Stability) | Top five soccer leagues | Shrinkage and bootstrap | How much of a league table is luck, and does shrinking it predict better? |
| [Safe Haven Stars](Safe%20Haven%20Stars) | NBA, nine stars | Stress correlation | Who still produces when his teammates can't make a shot? |
| [Form Rules Since 1980](Form%20Rules%20Since%201980) | Top five soccer leagues, 1980 to 2026 | Rule backtest | Does recent form help predict the next match, or does it chase noise? |
| [Player Value Lending](Player%20Value%20Lending) | Soccer transfer values | Collateral Monte Carlo | What could a bank safely lend against a squad of players? |
| [Hawks Scoring Risk Attribution](Hawks%20Scoring%20Risk%20Attribution) | Atlanta Hawks, 2025-26 | Risk attribution | Which players and shots make the Hawks' scoring swing? |
| [NBA Scoring Tail Risk](NBA%20Scoring%20Tail%20Risk) | NBA, 187 scorers | Extreme value theory | How often should a star score 50, 60 or 80? |
| [NBA Career Money Risk](NBA%20Career%20Money%20Risk) | 1,732 NBA careers | Sequence risk | Can a short NBA career pay for the next 50 years? |
| [NBA Contract Insurance Capital](NBA%20Contract%20Insurance%20Capital) | The 150 biggest NBA contracts | Credit capital | How much capital does an insurer need against long injuries? |

## Running a project

```
cd "NBA Blowout VaR Backtest"
pip install -r requirements.txt
python main.py
```

Every project runs from the data in its own `data/` folder and writes its tables and charts to `output/`. Projects with an `UPDATE_DATA` switch at the top of `main.py` can download the latest games.
