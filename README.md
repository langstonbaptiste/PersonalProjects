# Personal Projects

Langston Baptiste. Emory Goizueta BBA 2029, finance with a math minor and a visual arts major. Quantitative Investment Analyst, Algory Capital (risk division).

These are projects I built outside of class. Each one takes a method from financial risk and runs it on professional soccer or basketball. Each folder is standalone, with its own data, code (`main.py`), charts and write-up.

## Soccer

Premier League, La Liga, Bundesliga, Serie A and Ligue 1.

| Project | Method | Question |
|---|---|---|
| [Season Simulator](Season%20Simulator) | Simulation, default calibration | Who wins, who goes down, and can the percentages be trusted? |
| [Transfer Fee Risk](Transfer%20Fee%20Risk) | VaR, diversification | How often is a signing still worth its fee three years later? |
| [Hidden Playing Styles](Hidden%20Playing%20Styles) | Linear autoencoder, Shapley values | How many real differences are hiding in a team's match stats? |
| [Finishing Luck](Finishing%20Luck) | Forecast comparison | Does a team that outscores its shots keep doing it? |
| [Empty Stadiums](Empty%20Stadiums) | Natural experiment | How much of home advantage is the crowd? |
| [Soccer Injury Insurance](Soccer%20Injury%20Insurance) | Credit capital | What would it cost to insure the 150 highest-valued players? |
| [Player Value Lending](Player%20Value%20Lending) | Collateral Monte Carlo | What could a bank safely lend against a squad of players? |
| [Power Rating Stability](Power%20Rating%20Stability) | Shrinkage, bootstrap | How much of a league table is luck? |
| [Form Rules Since 1980](Form%20Rules%20Since%201980) | Rule backtest | Does recent form help predict the next match, or does it chase noise? |

## Basketball

| Project | Method | Question |
|---|---|---|
| [NBA Blowout VaR Backtest](NBA%20Blowout%20VaR%20Backtest) | Value at risk | Which VaR model calls a team's worst nights, and what causes the breaches? |
| [Star Injury Stress Test](Star%20Injury%20Stress%20Test) | Stress testing | How much does a deep roster save when the star goes down? |
| [Safe Haven Stars](Safe%20Haven%20Stars) | Stress correlation | Who still produces when his teammates can't make a shot? |
| [Hawks Scoring Risk Attribution](Hawks%20Scoring%20Risk%20Attribution) | Risk attribution | Which players and shots make the Hawks' scoring swing? |
| [NBA Scoring Tail Risk](NBA%20Scoring%20Tail%20Risk) | Extreme value theory | How often should a star score 50, 60 or 80? |
| [NBA Career Money Risk](NBA%20Career%20Money%20Risk) | Sequence risk | Can a short NBA career pay for the next 50 years? |

## Running a project

```
cd "Season Simulator"
pip install -r requirements.txt
python main.py
```

Every project runs from the data in its own `data/` folder and writes its tables and charts to `output/`. Projects with an `UPDATE_DATA` switch at the top of `main.py` can download the latest games.
