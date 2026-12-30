# Transfer Fee Risk

**Question:** When a club in the top five leagues pays a big fee, how often is the player still worth it three years later, and which signings lose the most?

A transfer is an investment. The fee is the price and the player's market value is the mark. I treated every signing of €5M or more like a position and measured its return and its tail.

## Data

2,852 signings worth €43.9B by Premier League, La Liga, Bundesliga, Serie A and Ligue 1 clubs, 2005 to summer 2022. Fees come from the `ewenme/transfers` project and values from `salimt/football-datasets`, both collected from Transfermarkt. I matched players by name and age, which worked for about 9 in 10 signings.

**Return = value three years later ÷ fee - 1.**

## Results

| | After 1 year | After 2 years | After 3 years |
|---|---|---|---|
| Median return | -9% | -14% | **-23%** |
| Still worth the fee | 43% | 42% | **39%** |
| All the money together | -2% | +1% | -2% |

One signing has a 95% VaR of **-83%** over three years, and an expected shortfall of -90%.

![distribution](output/return_distribution.png)

| Age at signing | Signings | Median return | Still worth the fee | Lost half or more |
|---|---|---|---|---|
| Under 21 | 425 | **+4%** | 53% | 24% |
| 21 to 23 | 918 | -5% | 49% | 23% |
| 24 to 26 | 915 | -21% | 37% | 27% |
| 27 to 29 | 472 | -50% | 18% | 52% |
| 30 and over | 122 | **-76%** | 7% | 80% |

| Fee | Signings | Median return | Still worth the fee |
|---|---|---|---|
| €5 to 10M | 1,281 | -20% | 43% |
| €10 to 20M | 936 | -20% | 40% |
| €20 to 40M | 474 | -28% | 31% |
| €40 to 70M | 122 | -30% | 32% |
| Over €70M | 39 | **-40%** | **13%** |

![age](output/return_by_age.png)

## A rule, tested once

On 2005 to 2013 signings, the best simple rule was **age 21 or under, for no more than 25% above market value**. I then ran it on 2014 to 2022.

| 2014 to 2022 | Signings | Median return | Still worth the fee | Worst 5% |
|---|---|---|---|---|
| Fits the rule | 165 | **+32%** | 58% | -79% |
| Everything else | 1,809 | -29% | 36% | -85% |

## What I found

1. **The typical signing loses value, and a few pay for the rest.** The median is -23%, but all the money together roughly breaks even. Haaland, Salah, Bellingham and Caicedo each gained €75M or more, and they cover dozens of failures.
2. **Age is the biggest driver.** Each extra year costs about 12% of the three-year value, whatever the fee. A 27 to 29 year old loses half the fee at the median.
3. **Overpaying isn't made back.** Paying twice the market value cuts the three-year return by about 20%, with age and fee size held fixed.
4. **The most expensive signings are the worst.** Only 5 of the 39 players bought for more than €70M were still worth the fee three years later. Eden Hazard lost €103M and Neymar €94M.
5. **The rule held up, but it doesn't remove the tail.** Its edge shrank from +54% in the early years to +32%. The worst 5% of these young signings still lost 79%.
6. **Spreading the money works better than picking.** One signing has a 61% chance of a loss and a worst case of -84%. Splitting the same budget ten ways brings those to 44% and -37%.
7. **Some clubs are good at this.** Lille (+80%), Leverkusen (+52%) and Leipzig (+50%) got the most from 25 or more signings. Manchester United spent €1.9B on 57 players who were worth a third less three years later.

## Limits

- A market value isn't a sale price. Transfermarkt values are estimates, and clubs often sell for more or less.
- Return here means resale value only. A 30-year-old who wins a league can be worth every euro and still show -75%.
- Values across soccer rose for most of this period, which flatters every return.
- The club table is not a skill test. Some clubs buy young to sell and others buy to win now.
- The diversification test draws signings at random. Real clubs share a coach and a style, so their signings fail together more often.

## Run it

```
pip install -r requirements.txt
python main.py
```
