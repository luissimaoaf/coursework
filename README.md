# PhD coursework

Projects from PhD coursework by Luís Simão Ferreira, kept as originally written.
Some contain errors that were found later; they are listed below and corrected
in the successor repositories (private at the time of writing).

| Folder | Topic | Successor |
| --- | --- | --- |
| `american-options/` | American option pricing | `optionpricing` |
| `binomial-pricing-models/` | Binomial convergence to Black-Scholes | `optionpricing` |
| `real-options/` | McDonald-Siegel (1986) | `optionpricing` |
| `dynamic-hedging/` | Hedging under GBM and CEV | `cev-hedging` |
| `stochastic-volatility-study/` | Stochastic volatility for six indices | `index-sv` |
| `corporate-finance-reviews/` | Referee-style reviews (writing sample) | none |

## Known errors in the code here

- Binomial trees test early exercise against the wrong level.
- The integral method discounts the dividend term at the wrong rate.
- CEV experiments use one sigma for every elasticity, so they compare
  volatility levels; one script hedges on a time grid that differs from the
  simulation grid.
- The stochastic-volatility MCMC has a sign error in one acceptance ratio and
  updates all latent states simultaneously, so its estimates are not reliable.
