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
| `corporate-finance-reviews/` | Referee-style reviews (writing sample) and the nine individual reports | none |
| `corporate-finance-research/` | Research proposal on ESG ratings, bond spreads and market discipline of banks; M&A literature review and slides | none |
| `continuous-time-finance/` | Problem-set write-up; the code is in the four pricing and hedging folders above | `impliedriskpremium` (course project) |
| `numerical-methods-1/` | Root finding, implied volatility, iterative linear solvers, mean-variance (MATLAB) | none |
| `numerical-methods-2/` | Final exam project: ODE systems, line search and constrained optimization (MATLAB) | none |
| `time-series-econometrics/` | Structural breaks in expectations-augmented Phillips curves, FRED data (R) | none |
| `asset-pricing-1/` | Luck versus skill in mutual funds (report); Lucas (1978) exchange economy (slides) | none |
| `asset-pricing-2/` | Slides on Piazzesi (2005), bond yields and monetary policy | none |
| `mechanism-design/` | Report and slides on the Vickrey auction (Ausubel and Milgrom) | none |
| `seminar-reports/` | Reports on research seminars, two terms | none |
| `research-project/` | PhD research project: exact simulation of jump diffusions | `phd` |

The folders added after the six above have not yet been reviewed for errors.
Data in `time-series-econometrics/data/` are public FRED series. Course
materials, data sets supplied by instructors, and third-party papers are not
included.

## Known errors in the code here

- Binomial trees test early exercise against the wrong level.
- The integral method discounts the dividend term at the wrong rate.
- CEV experiments use one sigma for every elasticity, so they compare
  volatility levels; one script hedges on a time grid that differs from the
  simulation grid.
- The stochastic-volatility MCMC has a sign error in one acceptance ratio and
  updates all latent states simultaneously, so its estimates are not reliable.
