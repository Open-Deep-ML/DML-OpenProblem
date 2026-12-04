The **Grand Arena** tournament is about to begin! Every fighter has a power level, but anything can happen in a fight, and the tournament's **chaos level** decides how much luck matters.

Write a function `tournament_odds(power_levels, chaos)` that returns each fighter's probability of winning, using **softmax with temperature**:

$$P(i) = \frac{e^{p_i / T}}{\sum_j e^{p_j / T}}, \quad T = \text{chaos}$$

- **Low chaos** → the strongest fighter almost always wins.
- **High chaos** → every fighter has a similar chance.

Power levels can be huge, so your function must not overflow. Round each probability to 4 decimal places. You can assume `chaos > 0`.
