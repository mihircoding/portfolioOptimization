# The Variance Risk Premium Sleeve

**[Live site &rarr;](https://mihircoding.github.io/options-pricer/)** — prices an option three independent ways (closed form, Monte Carlo, binomial tree) live in the browser, with all five Greeks, the live SPY volatility surface, and the delta-hedging study below.

![tests](https://github.com/mihircoding/options-pricer/actions/workflows/ci.yml/badge.svg)

A Black-Scholes options pricing tool with an interactive Streamlit interface.
Prices calls and puts from scratch (with dividend adjustment), computes the
Greeks, builds ten classic multi-leg strategies, cross-checks the closed form
against a Monte Carlo simulator, and compares model prices against live
S&P 500 option quotes from Yahoo Finance - including the volatility smile
backed out of real market prices.

It also runs the model's own hedge. `hedging_study.py` sells a one-month
at-the-money SPY call every month from 2007 to 2024, delta-hedges it daily, and
decomposes the result: implied vol averaged 20.0% against 16.2% realized, the
seller made 0.405 per $100 a month at a Sharpe of 2.20, and lost 2.675 in March
2020. The gamma decomposition reproduces the realized P&L with r = 0.99, which
is what makes "a delta-hedged option is a bet on variance" a measurement rather
than a slogan. See below.

Built with Python, NumPy, SciPy, Matplotlib, Plotly and Streamlit.

## Running it locally

On Windows, just double-click `run.bat`. Or from a terminal:

```
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Your browser opens at http://localhost:8501 - that IS the website, served
from your machine. `streamlit_app.py` is the landing page; the five tool
pages live in `pages/` and show up in the left sidebar automatically.

Sanity-check the math (textbook values, put-call parity, greeks vs numerical
derivatives, implied-vol round trip):

```
python -m pytest tests/volcarry -q
```

83 checks, including the arbitrage conditions above run against a chain
generated from Black-Scholes (where they must all hold exactly) and against
the same chain with one quote bent (where the right one must fire).

(`python -m pytest test_sanity.py` runs the same checks.)

The project page in `docs/` computes most of itself in the browser. The
volatility surface and the hedging study are real data, written to
`docs/data.js` by `python docs/build_data.py` (or `... build_data.py hedging`
to redo just the hedging part and keep the surface as it is).

## Putting it on the internet (free, no server needed)

Streamlit Community Cloud hosts Streamlit apps straight from a GitHub repo:

1. Make this repo **public** on GitHub (Settings -> General -> Danger Zone
   -> Change visibility). Streamlit's free tier only deploys public repos.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "Create app" -> "Deploy a public app from GitHub".
4. Pick this repo, branch `main`, main file `streamlit_app.py`. Deploy.

A couple of minutes later you get a permanent public URL like
`https://<yourname>-options-pricer.streamlit.app` that anyone can open -
live market data included. It redeploys itself every time you push.

## What's on each page

**1. Options Pricer (main page)** - set spot, strike, expiry, rate and
volatility in the sidebar. You get the fair call/put value up top
(green/red), price heatmaps over a spot x volatility grid, PnL heatmaps
(green = profit, red = loss, relative to what you paid for the option), and
the five Greeks. Hover any heatmap cell for exact numbers; every sidebar
input has a (?) blurb explaining the parameter.

**2. Strategy Builder** - pick one of ten strategies (covered call, married
put, bull call spread, bear put spread, protective collar, long straddle,
long strangle, long call butterfly, iron condor, iron butterfly). The page
shows the legs, the net debit/credit, the payoff diagram at expiry (green
above breakeven, red below), max profit / max loss / break-evens, and a
spot x volatility PnL heatmap you can slide through time.

**3. Market Comparison** - pick any S&P 500 stock and expiration. The page
pulls the live option chain, prices every near-the-money strike with this
project's own Black-Scholes code (using 1-year historical volatility and the
stock's actual trailing dividend yield), and shows model vs. market side by
side. Green rows: the market pays more than history justifies; red: less. It
backs implied volatility out of market prices with the project's own
bisection solver and plots it per strike - the volatility smile.

**4. Monte Carlo** - prices the same option by simulating thousands of
random price paths under the model's own assumption (geometric Brownian
motion) and shows the estimate converging onto the closed-form price, along
with the simulated paths themselves and the terminal price distribution
split into in-the-money (green) and worthless (red) outcomes.

**5. Vol Surface** - builds the implied volatility surface from a live
chain: the smile per expiry plotted in log-moneyness, the term structure of
at-the-money vol, 25-delta risk reversal and butterfly per expiry, a
calendar no-arbitrage check, and a bar chart of what pricing the whole chain
with one flat volatility costs strike by strike. See below for what makes
this different from plotting Yahoo's IV column.

## How the code works

### `black_scholes.py` - the model

The Black-Scholes formula prices a European option under the assumption
that the stock follows a random walk with constant volatility. The whole
formula hangs on two numbers:

```
d1 = [ln(S/K) + (r + sigma^2/2) T] / (sigma sqrt(T))
d2 = d1 - sigma sqrt(T)
```

`N(d2)` is (roughly) the risk-neutral probability the option finishes in the
money; `N(d1)` weights that probability by how big the payoff is when it
happens. The prices are then:

```
call = S N(d1) - K e^(-rT) N(d2)        # what you get - what you pay, discounted
put  = K e^(-rT) N(-d2) - S N(-d1)
```

The only library math used is `scipy.stats.norm` for the normal CDF/PDF -
`d1`, `d2`, prices, all five Greeks and the implied-vol solver are hand-written.

The **Greeks** are the derivatives of that formula, i.e. sensitivity of the
price to each input: delta (per $1 of stock), gamma (delta's own rate of
change), vega (per vol point), theta (per day), rho (per rate point). The
test file verifies each one against a numerical bump-and-reprice derivative,
so the closed forms are provably consistent with the pricing function.

**Implied volatility** goes the other way: given a market price, find the
sigma that reproduces it. There's no closed form, so `implied_vol()` uses
bisection - price is monotonically increasing in volatility, so we keep
halving an interval [0.0001, 5.0] until model price matches market price.

### `strategies.py` - one representation, ten strategies

Every strategy is just a list of legs, e.g. an iron condor is:

```python
[ {kind: put,  strike: 80,  qty: +1},   # buy the far put   (wing)
  {kind: put,  strike: 90,  qty: -1},   # sell the near put
  {kind: call, strike: 110, qty: -1},   # sell the near call
  {kind: call, strike: 120, qty: +1} ]  # buy the far call  (wing)
```

Because of that one representation, three short generic functions do all the
work for all ten strategies:

- `strategy_cost()` - price each option leg with Black-Scholes, stock legs
  at spot, sum with signs. Negative total = you opened the trade for a credit.
- `strategy_payoff()` - value at expiry: `max(S-K, 0)` per call,
  `max(K-S, 0)` per put, times quantity, summed over legs.
- `strategy_value()` - value *before* expiry, repricing every leg with
  Black-Scholes at the remaining time. This is what makes the strategy PnL
  heatmap respond to volatility: an iron condor that's "safe" at expiry can
  still be underwater halfway there if volatility spikes.

PnL everywhere is just `value - cost`.

### Dividends (the `q` parameter)

Real stocks pay dividends, and holding an option doesn't entitle you to
them. The standard fix (Merton's extension) is to discount the spot price by
`e^(-qT)` everywhere it appears in the formulas, where q is the continuous
dividend yield. Every function in `black_scholes.py` takes `q` with a
default of 0, so the rest of the project works unchanged; the market page
estimates q from the stock's actual trailing 12 months of dividends.
Dividends drag the forward price down, so they make calls cheaper and puts
dearer - the test suite checks the dividend-adjusted put-call parity
`C - P = S e^(-qT) - K e^(-rT)` and re-verifies delta and theta against
numerical derivatives with q > 0.

### `monte_carlo.py` - the model priced a second way

Black-Scholes assumes the stock follows geometric Brownian motion. Under
the risk-neutral measure the terminal price is

```
S_T = S * exp( (r - q - sigma^2/2) T + sigma sqrt(T) Z ),   Z ~ N(0,1)
```

`terminal_prices()` draws thousands of those in one vectorized NumPy call;
`mc_price()` averages the payoffs, discounts by `e^(-rT)`, and reports a
standard error (payoff std / sqrt(n)) so you know how tight the estimate
is. `convergence_curve()` shows the running mean homing in on the closed
form - same assumption, completely different method, same answer. The test
suite requires the two prices to agree within 4 standard errors at 500k
paths, with and without dividends.

**Greeks by simulation, two different techniques.** `pathwise_delta()` and
`pathwise_vega()` differentiate the simulated PATH: `S_T` is a smooth
function of both spot and volatility (`dS_T/dS = S_T/S`,
`dS_T/dsigma = S_T*(sqrt(T)*Z - sigma*T)`), so the derivative can be pushed
inside the expectation and estimated straight from the same paths used for
pricing. That trick breaks for gamma - it needs the derivative of the
payoff's *slope*, and a call/put's slope jumps at the strike, so pathwise
differentiation would need to differentiate a discontinuity.
`likelihood_ratio_gamma()` sidesteps this by differentiating the
*probability density* of `S_T` instead of the payoff (the "score function"
method): the density stays smooth even where the payoff doesn't, so the
same trick that fails for gamma via one route works via the other. All
three are estimated from the same underlying draws (`_implied_z()` recovers
each path's `Z` algebraically from its `S_T` rather than redrawing it, so
there's no risk of the Greek estimators quietly using different randomness
than the price they're being compared against) and reported with their own
standard errors via `mc_greeks()`, same "estimate, not exact number"
discipline as `mc_price()`. Live on the Monte Carlo page, and in
`test_sanity.py` checked against the closed-form Greeks within 4 SE, with
and without dividends.

### `binomial.py` - American exercise, priced a third way

Black-Scholes and the Monte Carlo engine above both price *European*
exercise only - the model can't ask "what if I exercised early?" because
the closed-form solution assumes you can't. Most listed US equity options
are American-style, so this module builds a Cox-Ross-Rubinstein binomial
tree, which can: at every node, walking backward from expiry, it compares
holding the option against exercising it immediately and keeps whichever
is worth more.

Two things worth knowing from running it:

- **European binomial converges to Black-Scholes** as the tree gets more
  steps - a third method (discrete tree vs. Monte Carlo vs. closed form)
  landing in the same place, which is the whole point of cross-checking a
  pricing model three different ways instead of trusting one derivation.
- **The early-exercise premium is real and it isn't the same for calls and
  puts.** With no dividend, an American call is worth exactly the same as
  its European twin - there's nothing to gain by exercising early and
  giving up remaining time value for free. A deep in-the-money American
  put is a different story even with no dividend (locking in the strike
  early starts earning interest on it sooner), and once a dividend is
  added, American calls pick up a premium too. `test_sanity.py` checks
  all three of those directly instead of assuming they hold.

### `market_data.py` - live data


- S&P 500 tickers are scraped from Wikipedia with `pandas.read_html`
  (hardcoded 60-ticker fallback if offline).
- `historical_volatility()` computes the classic realized-vol estimate:
  standard deviation of daily log returns, annualized by sqrt(252 trading
  days). That's the sigma the model uses on the market page.
- Spot prices and option chains come from `yfinance`.

### `heatmaps.py` - the grids

`price_grid()` evaluates Black-Scholes over every (spot, vol) combination -
one vectorized NumPy call per row. `heatmap_figure()` renders it with Plotly
so cells respond to mouse-over. PnL mode uses a red-yellow-green colorscale
with the color range forced symmetric around zero, so yellow always sits
exactly on break-even and green/red always mean profit/loss.

### `vol_surface.py` - the smile, measured

Page 3 has always said the market prices a smile while the model uses one
flat volatility. This module turns that sentence into numbers, and three
decisions in it are most of the difference between a surface and a plot of
Yahoo's `impliedVolatility` column.

**The forward comes from put-call parity, not from the spot.** Black-Scholes
needs a forward, and a forward needs a dividend yield and a borrow rate that
nobody publishes. The options are already quoting both: `C - P = e^(-rT)(F - K)`
is a straight line in K, so regressing call-minus-put on strike gives the
discount factor as the slope and the forward from the intercept. No dividend
estimate, no borrow assumption. The fit's R² comes back with the answer, and
a poor fit means the chain is refused rather than quietly built on.

**Only out-of-the-money quotes are used** - puts below the forward, calls
above. In theory both legs carry the same information; in practice the OTM
one is liquid, tighter, and almost all time value, so its price is mostly a
statement about volatility rather than about intrinsic value.

**Mids, and the quotes are filtered first.** `lastPrice` is whenever that
contract last traded, which on a far strike can be days ago at a different
spot. Zero bids, crossed markets and spreads wider than half the mid are
dropped: a quote whose bid-ask straddles ten volatility points does not pin
down a volatility, and averaging it in is how a surface grows spikes that
get explained as skew.

What comes out of SPY on a normal day: ATM vol rising from about 14% at a
week to 17% at two years, a 25-delta risk reversal of +4 to +5 volatility
points at every expiry (downside protection is dearer than upside, which is
the equity skew), a positive butterfly, and forwards that rise with maturity
at roughly the financing rate. The calendar check - total variance must not
fall as maturity rises at fixed moneyness - is run and reported rather than
assumed.

The honest caveat, stated in the module too: US single-name and ETF options
are American and this inverts a European formula. Restricting to OTM quotes
keeps the early-exercise premium small, but it is not zero on deep strikes
and long maturities, so these IVs read slightly high. The fix is inverting
the binomial tree instead, at roughly 500x the cost per quote - a real
trade-off, not an oversight.

### `arbitrage.py` - does the chain price a distribution at all?

`vol_surface.py` checks the time direction: total variance must not fall as
maturity rises, or a calendar spread is free money. `arbitrage.py` checks the
strike direction, where three conditions follow from the payoff alone and need
no model: the call price falls as the strike rises, a call spread never costs
more than it can pay, and the call price is convex in the strike. Puts are
converted to calls through the parity forward first, so one continuous curve
spans the whole strike range.

Convexity is the interesting one, because the second derivative of the call
price *is* the risk-neutral density (Breeden-Litzenberger). A butterfly quoted
at a negative price is the market assigning negative probability to a range of
prices, which never happens - what happened is that three quotes were not alive
at the same instant, or one leg is stale, or the forward is off.

Which is why every violation here is measured against the bid-ask spread of the
legs you would have to trade. On SPY across six expiries:

```
expiry        days  strikes      verticals        butterflies      worst  density
                                raw  tradable     raw  tradable        $     mass
2026-10-01       8      110       1         0      34         0    -0.02    1.000
2026-10-16      22      157       4         0      48         4    -0.10    1.000
2026-11-20      58       82       0         0      11         1    -0.97    0.996
2027-01-29     128      169       8         8      44         5    -1.22    0.983
2027-09-17     358      120       1         1       9         1    -2.03    0.952
2029-01-19     848       80       1         0      28         0    -1.54    0.859
```

**189 conditions violated by the mid prices; 20 by more than the spread.** That
gap is what a screen built on mids with no spread filter reports as
opportunities, and it is the reason those screens produce no trades.

The density column is the implied distribution integrated over the quoted
strikes. It is 1.000 at a week and 0.859 at two years: the far-dated chain
simply does not quote enough of the tails to account for the distribution, so
anything computed from it - an expected value, a tail probability - is missing
14% of its mass, and would read as a confident number if nobody checked.

`arbitrage_study.py` also asks what happens between the quoted strikes, since a
surface quoted at 40 strikes gets used at any strike. Interpolating total
variance and interpolating volatility produce almost identical numbers of bad
butterflies (61 vs 54 on a 200-strike grid at one expiry) - the choice hardly
matters, because a straight line between two quoted IVs inherits whatever
non-convexity the quotes already had. A surface you can price a book with has
to be *fitted* under the convexity constraint rather than joined up dot to dot.

### Fitting it instead: SVI

`svi.py` is that fit. For log-moneyness k = log(K/F) it models total variance
w = sigma^2 T with Gatheral's raw SVI:

```
w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )
```

Five parameters, each one a feature of the smile you can point at: `a` the
level, `b` the wing slope, `rho` the tilt (negative for an equity index,
because the crash is on the put side), `m` where the minimum sits and `sigma`
how rounded the bottom is. The reason for this function rather than a spline
is its shape: it is a hyperbola, so it is convex in k by construction and goes
linear in both wings, which is exactly what the no-arbitrage conditions ask
for. A cubic spline has no such shape and will turn over in the wings however
well it fits the quoted points.

Two things make it work in practice.

**The fit is constrained, not checked afterwards.** Gatheral and Jacquier give
the risk-neutral density's sign in closed form from the parameters - g(k),
implemented as `durrleman_g` - so a candidate can be rejected before it is
ever accepted. The search only ever keeps parameters whose g stays
non-negative across the quoted range and beyond it. That is the whole
difference from interpolating: the surface cannot price a negative
probability, for a structural reason rather than a lucky one.

**The five-parameter fit is really a two-parameter search.** For fixed
(m, sigma) the model is linear in (a, b*rho, b), so those come from a small
weighted least-squares solve and only (m, sigma) get searched - a grid then a
local refine. SVI has well-documented local minima; reducing the non-convex
part to two dimensions removes that failure mode for about a thousand
three-parameter solves, which is microseconds.

On SPY across six expiries:

```
expiry          n   fit err   worst       in  bad butterflies    min g         wings
                    vol pts  vol pt   spread  linear      svi            left  right
2026-10-06    102      0.19    1.02    9/102      86        0    0.046   0.03   0.00
2026-10-16    156      0.32    1.86   12/156      69        0    0.050   0.05   0.00
2026-11-20    162      0.27    1.38    8/162      35        0    0.162   0.07   0.01
2027-01-29    169      0.13    0.60   25/169      27        0    0.198   0.11   0.01
2027-09-17    120      0.33    1.28    9/120      16        0    0.211   0.18   0.03
2029-01-19     98      0.38    1.24   89/98       53        0    0.089   0.43   0.00
```

**Zero bad butterflies at every expiry**, against 16 to 86 for the linear
interpolation of the same quotes on the same grid. That column is the point of
the exercise.

The `in spread` column is the part worth being honest about, and it is not
flattering. A single five-parameter function **cannot** reprice a liquid SPY
chain inside its own bid-ask spreads: at one week it lands between the bid and
the ask on 9 strikes out of 102, and the worst miss is 32 half-spreads. At two
years it is 89 out of 98 - not because the fit got better (the error in vol
points is *larger* there) but because the spreads got wide enough to hide it.

That is the real trade being made, and it is worth saying out loud rather than
quoting an r-squared: **SVI is a no-arbitrage interpolator, not a repricer.**
Its job is to give a usable surface at every strike that was never quoted, and
the price of guaranteeing no arbitrage everywhere is that it will not match the
most liquid strikes to the penny. A desk that needs both runs SVI for the
surface and carries a per-strike residual on top of it.

One smaller result along the way - weighting each quote by its vega. RMSE is in
volatility points:

```
expiry       weighting     rmse  worst miss  in spread
2026-10-07   vega          1.26       37.1x     11/99
2026-10-07   equal         1.03       78.8x      4/99
2026-10-16   vega          1.38       42.9x      9/156
2026-10-16   equal         1.26      171.0x     21/156
2026-11-20   vega          0.98       39.1x      7/162
2026-11-20   equal         0.57      149.2x      3/162
2027-01-29   vega          0.24       29.7x     20/170
2027-01-29   equal         0.22       36.9x     11/170
```

Equal weighting wins on RMSE and loses on the thing that matters, by a factor
of two to four on the worst repricing error.

Equal weighting spends its accuracy on deep wing quotes whose implied vol is
mostly rounding - the option barely responds to volatility at all, so inverting
its price for a vol produces a number with very little information in it - and
pays for that at the strikes anyone trades. Fitting in the right units is a
smaller decision than choosing the parameterization and a larger one than it
looks.

**And the rmse column above used to be wrong, by a factor that changed from row
to row.** `fit_svi` works in total variance and reported its residuals in
sqrt(total variance), which is sigma·sqrt(T) rather than a volatility - under the
name `rmse_vol_points`. So identical fit quality read as a different number at
every maturity, and the one-week expiry looked about seven times better fitted
than it was: 0.19 where the answer is 1.26. The fix is one division by sqrt(T),
placed in `fit_smile`, which is the first function in the chain that knows what T
is; `fit_svi` now returns `rmse_sqrt_total_var` under that name so nothing can
read a volatility out of it by accident again. The short end of this chain fits
considerably worse than this section used to claim, and a table whose unit
changes from row to row is worse than no table.

```
python arbitrage_study.py          # SPY by default, or pass tickers
```


### `ssvi.py` - one surface, so a calendar spread has a price too

Everything above fits **one expiry at a time**, under the constraint that its own
implied density stays positive. That removes butterfly arbitrage and says nothing
whatever about the direction strikes do not run in. Six slices each individually
sound can still cross each other in maturity, and total variance that falls as
maturity rises is a calendar spread with a negative price. `vol_surface.py` has
checked for that since it was written, and checking is not excluding.

It is not a theoretical worry. Taking the six independently fitted SVI slices and
reading them against each other on a common log-moneyness grid:

```
Every slice has a positive density on its own. Between slices, 27 of
405 grid points price a calendar spread at a negative value.
    2026-10-07 -> 2026-10-16: 27 points, worst total variance drop 0.00051 at k=+0.40
```

Excluding it needs the surface to be **one object with one set of parameters**.
`ssvi.py` is Gatheral and Jacquier's SSVI (2014):

```
w(k, theta) = theta/2 * { 1 + rho*phi(theta)*k
                          + sqrt( (phi(theta)*k + rho)^2 + 1 - rho^2 ) }
```

`theta` is the at-the-money total variance of that expiry - put k=0 and the
braces collapse to 2 - so the term structure is a parameter rather than an
output. Everything else is shared across the whole surface: one `rho` for the
skew's tilt and one `phi(theta)` for how the smile's width moves with variance,
taken as the usual power law. Nine parameters for 802 SPY quotes across six
expiries, against 30 for six independent slices.

On SPY, fitted jointly:

```
  rho     -0.4702     one skew tilt for the whole surface; negative is the equity sign
  eta      0.7587     smile width scale
  gamma    0.5843     how the width decays as variance grows

expiry        days     theta  atm vol
2026-10-07       8   0.00021   10.2%
2026-10-16      16   0.00067   12.2%
2026-11-20      52   0.00259   13.6%
2027-01-29     122   0.00701   14.5%
2027-09-17     352   0.02520   16.2%
2029-01-19     842   0.06417   16.7%

  negative-density grid points   0   (400 strikes x 6 expiries)
  negative calendar spreads      0   (81 strikes x 5 adjacent pairs)
```

Both no-arbitrage conditions are closed-form statements about those three shared
parameters, enforced during the search rather than checked afterwards. The
verification lines above are deliberately run with the project's *existing*
checkers - `svi.durrleman_g` through a conversion that writes each SSVI slice in
raw SVI parameters, and a direct reading of total variance between expiries -
because a theorem quoted from a paper and a theorem implemented correctly are
different claims.

**One thing came out differently from expected.** Of the two calendar conditions,
the exotic-looking one - a bound on d(theta·phi)/dtheta - is *free* for this
phi. Working the derivative through, the ratio it bounds collapses to
(1-gamma)/(1+theta), which is below 1 for any admissible gamma, while the bound
never falls below 1.04. It cannot bind. The entire calendar guarantee therefore
comes from the plain half - theta non-decreasing in maturity - which is exactly
the half a per-expiry fit cannot even express, because each slice solves for its
own level knowing nothing about the slice beside it.

And what it costs, in volatility points:

```
expiry        days   per-slice SVI   SSVI surface   worst SSVI
2026-10-07       8           1.26p          1.91p        5.55p
2026-10-16      16           1.39p          3.43p       12.92p
2026-11-20      52           0.98p          1.50p        5.86p
2027-01-29     122           0.24p          1.12p        4.08p
2027-09-17     352           0.35p          0.95p        1.62p
2029-01-19     842           0.25p          0.35p        0.62p
```

Nine parameters reprice a liquid SPY chain worse than 30 do, and dropping the
arbitrage conditions from the search improves total-variance RMSE by 7.2% - into
a surface that is arbitrageable, which is what enforcement is for. Same
conclusion as the SVI section, one level up: **the constrained surface is not a
better repricer, it is a surface you can differentiate.** Consistency across
expiries is what lets you price a calendar spread, a variance swap, or anything
else touching two maturities at once, and the per-strike residual is what a desk
carries on top.

```
python ssvi_study.py               # SPY by default, or pass a ticker
```

### The implied-vol solver

`bs.implied_vol` was bisection. It is now Newton-Raphson on vega with a
guarded bisection fallback: **6.4 pricing calls per solve instead of 31**,
same tolerance, which matters once a surface means a thousand inversions per
chain. Every Newton step is checked against the bracket and thrown away if
it lands outside it, so the guarantee bisection gives you is never given up.

Two things changed with it that are worth more than the speed:

- **It converges on sigma, not on price.** Stopping when the price error is
  small sounds right and is wrong for exactly the options where vega is
  small - a deep in-the-money call is worth intrinsic-plus-epsilon at 5% vol
  and at 40% vol alike, so "the price matches to a millionth" can be true a
  long way from the right volatility. The old solver returned the top of its
  search range in those cases, silently.
- **It returns `nan` when the quote determines no volatility at all.** Below
  intrinsic, above the underlying, or vega too small to invert. Real chains
  produce all three constantly, and a fabricated number is how a garbage IV
  ends up plotted as a spike on a surface.

`test_sanity.py` round-trips 400 random inputs across strikes from 60 to 160
and maturities from a week to two years (worst error ~1e-8), checks each
refusal case, and rebuilds a synthetic chain from a known smile to confirm
the surface code recovers the forward, the rate and every strike's
volatility from nothing but prices.

### `hedging.py` - what the price is actually worth

Every price in this repo rests on a claim buried in the derivation: that an
option can be replicated by continuously trading the underlying, so its value
is the cost of that replication and nothing more. Nobody trades continuously.
`hedging.py` runs the replication for real - discretely, on actual price paths -
and `hedging_study.py` does it on eighteen years of SPY.

The setup: short one at-the-money SPY call on the first trading day of every
month, sell it at VIX, delta-hedge daily to expiry 21 trading days later, repeat.
215 non-overlapping trades, 2007 to 2024. Everything below is per $100 of
underlying, so 2008 and 2024 are comparable.

```
average P&L                 0.405        average implied vol        20.01%
average premium sold        2.304        average realized vol       16.20%
std dev of P&L              0.640        implied above realized      82.8% of months
annualized Sharpe            2.20
months profitable           81.4%
worst month                -2.675  (March 2020)
best month                  3.692  (December 2008)
```

That is the variance risk premium, measured rather than cited: implied
volatility averaged 20.0% against 16.2% realized, and selling that gap
systematically returned 0.405 per $100 a month at a Sharpe of 2.20. Before
reading that as a strategy, look at the worst month, and note that the study
sells exactly one option a month with no leverage, no position sizing and no
stop. Selling variance is selling insurance: you are paid a small amount very
reliably, and the occasional bill is enormous. The four worst months here are
March 2020, September 2008, November 2008 and August 2011, which is the same
list a credit desk would give you.

**One cost in that table used to be missing: the option was sold at the mid.**
`cost_bps` charges bid-ask on every share the hedge trades, which is most of
the trading here but not all of it — there is also one option sale a month, and
nobody sells at the mid. `option_spread_vol_pts` charges half the option's
bid-ask on that sale, in vol points, selling at the bid while still hedging on
the mid (which is where a desk marks, and the two volatilities were already
separate arguments to `delta_hedge`).

The size is checkable rather than asserted: one-month ATM vega is about
`S·√(T/2π)`, which at SPY 580 and 21 trading days is **$0.67 per vol point**,
and the test suite verifies that against the pricer. SPY's front-month market
runs a penny or two wide, so a cent of half-spread is around 0.02 vol points.
The default charge is 0.10 — two to five times a calm day's width, because this
sleeve trades every month from 2007 and option markets in October 2008 were not
a penny wide. It costs **0.0115 per $100 a month**, taking the average P&L from
0.405 to 0.394 and the Sharpe from 2.20 to 2.13.

So the premium survives its own transaction costs by a wide margin, which is
worth knowing in the direction it points: the edge here is not a spread artifact.
The sweep in `multi_strategy.py` section 7 runs it out to 8.00 vol points and
finds the P&L only turns negative somewhere past 3 — thirty times SPY's quoted
width.

A constant could not capture that a real spread widens in exactly the months
this strategy is most exposed, and `option_spread_vix_anchor` now does: the
half-spread is `0.10 × VIX / 17.5`, so 0.07 vol points in 2017 and 0.39 in
March 2020. The reason it is proportional rather than a step function is that a
maker's bid-ask covers the risk of being wrong about fair value, and fair value
for an option IS a volatility.

What that turns out to be worth is the useful part, and it is less than the
caveat implied. The spread as a **share of the premium sold** comes out at 0.57%
in the calm third of months, the middle third and the loud third alike — flat to
four decimal places, because the premium is vega times sigma and the spread is
vega times a width proportional to sigma, so the ratio is sigma-free. The
constant charge is the regime-dependent one: 0.79% of premium in calm months and
0.37% in loud ones, which overcharges the quiet months and undercharges exactly
the ones with the most premium at risk. `multi_strategy.py` section 8 has the
table, and the control that matters — a constant spread set to the proportional
series' own average width gives the same answer to within 0.01 of a
t-statistic, so the timing is worth almost nothing here and the average width
is worth all of it.

**The point of the exercise is the decomposition, not the Sharpe.** In
continuous time the P&L of a delta-hedged option is exactly

```
integral of  1/2 * Gamma * S^2 * (implied_vol^2 - realized_vol^2) dt
```

so once the delta is hedged away, the direction of the stock is gone and what
remains is a bet on the *difference between two volatilities*, weighted by
gamma. `gamma_pnl()` computes the discrete version term by term. On the real
SPY trades it reproduces the simulated hedge P&L with a correlation of **0.9895**
and a mean absolute error of 0.066 against a 2.30 average premium - the residual
being the third-order terms the expansion drops. This is why traders say "long
gamma" instead of "long calls".

**And the gamma weighting is not a technicality.** Regress each month's P&L on
that month's variance gap alone - implied² minus realized², no gamma - and you
get r² = 0.51 with an intercept of 0.358, which is most of the average P&L.
Add the gamma weighting back and r² goes to 0.98. Half the variation in the
outcome is *not* about how much the stock moved; it is about *when* it moved,
because an option whose spot has drifted away from the strike has almost no
gamma left and stops caring. A delta-hedged option is a path-dependent
approximation to a variance bet, which is the entire reason variance swaps
exist.

**Hedging less often doesn't cost money, it costs certainty.** Boyle & Emanuel
(1980) say the error a discrete hedge adds should have zero mean and a standard
deviation growing like the square root of the rebalancing interval. Measured
against each month's own daily hedge, so the variance premium common to all
frequencies is differenced out:

```
   rebalance   mean P&L   vs daily  error std  / sqrt(n)     worst
    every 1d      0.405          -          -          -    -2.675
    every 2d      0.422     +0.016      0.327      0.231    -2.351
    every 5d      0.378     -0.028      0.659      0.295    -4.382
   every 10d      0.365     -0.041      0.932      0.295    -7.783
   every 21d      0.412     +0.007      1.057      0.231    -4.523
```

The mean change stays inside the noise at every frequency - hedging weekly
instead of daily is not a worse trade, it is the same trade with wider error
bars and a worst case three times as bad. The last column divides out
sqrt(interval) and is flat from 2 to 10 days, then falls off at 21 because the
option is then hedged once at inception and the error has nowhere left to grow.
At 1bp of transaction cost the average P&L goes from 0.405 to 0.382, and at 5bp
to 0.288 - so on this trade, at this size, costs matter less than the choice of
hedging frequency does.

**Caveats, because this one has more than most.** VIX is SPX's implied
volatility, not SPY's, and it is a variance-swap-style index across the whole
strike range rather than the at-the-money vol the study treats it as - it runs
roughly a point above ATM vol, so the measured premium is a touch generous.
Prices are dividend-adjusted and the risk-free rate is zero, folding both carry
terms into the path. ~~The hedge uses the vol the option was sold at and never
re-marks, where a desk would re-hedge on current implied, which damps the tails.~~
The next section runs the re-marked hedge and finds it does the opposite.
None of the others change the shape of any result above; all of them would move
the second decimal place.

The checks in `test_sanity.py` are the part worth reading. A motionless stock
pays the seller the entire premium to within 1e-9. A hedged call and a hedged
put on the same strike earn identical P&L on every path, because with zero rates
their deltas differ by exactly one share held statically - put-call parity
restated as a statement about hedging. Selling at 30% into a stock that realizes
10% wins on 100% of simulated paths and selling at 20% into a stock that realizes
40% loses on 100% of them. And hedging at the path's own volatility has a mean
P&L of zero to within three standard errors, which is the replication argument
itself, checked rather than assumed.

### `remark_study.py` - which vol goes in the delta

The caveat above said a desk re-hedges on current implied and that this damps
the tails. It was a sentence, not a measurement, and the one thing the study
holds fixed that a desk does not is exactly that: every month's option is sold
at VIX and then hedged to expiry at the delta computed from *that* VIX, never
re-marked. `remark_study.py` runs the same 238 months three ways on the same
cached tape (`results/spy_vix_daily.csv`, checked against the main study's
months to the fourth decimal) - the delta at the sold-at vol, the delta at
each day's VIX, and the delta at the vol the path turned out to have, which
is not tradable but is the textbook anchor. Same strike, same premium, so the
gap between implied and realized is the same in all three; only the path the
hedge takes to collect it changes. Four predictions were written first and the
two about the tails both failed.

```
                            sold-at  re-marked   realized
average P&L                   0.394      0.412      0.390
std dev of P&L                0.640      0.704      0.948
annualized Sharpe              2.13       2.03       1.42
months profitable             80.3%      81.5%      81.5%
worst month                  -2.697     -4.324     -6.920
best month                    3.647      3.567      3.750

price gap at inception        0.427   (std across months 1.001)
realized-vol hedge minus it  -0.037   (std 0.222)
```

**Hedging at the true vol has the largest variance, not the smallest.** The
prediction was Ahmad and Wilmott's: with the actual vol in the delta, the total
P&L is the difference between the two Black-Scholes prices at inception, path
by path, and only the daily-hedging error is left - so its standard deviation
should have been a fraction of the sold-at hedge's 0.64. The first half is
true on this tape. The realized-vol hedge's P&L is the inception price gap to
within an error of mean -0.04 and standard deviation 0.22, which is the
discrete-hedging noise and nothing else. The second half does not follow from
it, and the number that says why is in the last two lines: the price gap itself
has a standard deviation of 1.00 across months. The quantity the true-vol hedge
is guaranteed to collect is the most variable quantity in the trade, because
realized vol is. In March 2020 the gap between a 33% implied and a 90%
realized was -6.9 per $100, and the hedge that knows the true vol collected
all of it; the hedge that only knows the 33% it sold at lost 2.7. In October
2008 the figures are -5.8 against -1.2.

The sold-at hedge is smoother because its P&L is the gamma-weighted sum along
the path, sum over days of 1/2 Gamma S^2 (sigma_implied^2 dt - dS^2/S^2), and
Gamma is the gamma *at the implied vol*. When the spot runs away from the
strike, a 33%-vol gamma collapses and the position stops losing, whatever the
realized vol goes on to print. A 90%-vol gamma does not collapse, so that hedge
keeps trading the whole month and keeps paying. Knowing the P&L in advance is
not the same as the P&L being small: the true-vol hedge removes the path from
the P&L and leaves the realized vol in it whole, and the realized vol is where
the risk was.

**Re-marking fattens the left tail instead of damping it.** The re-marked hedge
has the same mean as the sold-at one (+0.02, noise), correlates with it at
0.957, and a standard deviation of 0.70 against 0.64 - with the worst month
60% worse, -4.32 against -2.70 in March 2020, and October 2008 at -2.26
against -1.18. The mechanism is what re-marking does to the delta of a short
call that has gone out of the money in a sell-off: a higher vol pushes the
delta back toward a half, so the desk that re-marks to a VIX of 83 *buys* more
stock on the way down, and when the spot keeps falling that is the loss. In
the 24 months where VIX rose more than ten points inside the trade, the
re-marked hedge beat the sold-at hedge in 10 and lost to it in 14, averaging
-0.76 against -0.59. The ten it won are the spikes that reversed inside the
month - April 2025 (+1.25 better), April 2020, October 2011, March 2009 -
where the higher delta caught the bounce. Re-marking is a bet that the spike
comes back before expiry, and on this tape that bet lost more often than it
won. The caveat had the sign wrong: re-hedging on current implied is what a
desk does, and on this trade it is a tail that is 60% longer for the same
mean.

What this does not settle: the re-marked arm uses VIX, a 30-day index of the
whole strip, as the day's at-the-money vol for an option with less than 30
days left; a desk would mark to the strike's own implied, which in a sell-off
is below VIX for a now-out-of-the-money call. ~~That would put the re-marked
delta between the two arms here, and the direction of the result would stand.~~
The next section runs it, and it does, for two weeks. The realized-vol arm is
run at the whole month's realized vol from day one, which is the textbook
experiment and not a strategy.

### The strike's own vol, and a cap on the re-mark

Two more arms on the same 238 months, each taking one thing away from the
re-marked hedge. The **strike-vol** arm marks the delta to the strike's own
implied instead of the index's: the day's VIX is the at-the-money level, and
the strike's vol is read off the SPY surface `ssvi_study.py` fitted (rho
-0.47, eta 0.76, gamma 0.58, the shape only - the level is reset to each
day's VIX) at the strike's log-moneyness and the time left. `strike_vol()` is
the one function, and at k = 0 it hands the at-the-money vol back exactly.
The **capped** arm marks to the day's VIX but never above the vol the option
was sold at: it may mark down, it may not mark up. The re-marked arm lost its
tail by marking up in a spike, so a cap on the vol is the one change that
asks whether the up-marks were the whole loss, without slowing the hedges that
were right - a cap on how far the delta may move per day would slow those
too. Four predictions written first; two failed.

```
                            sold-at  re-marked   realized strike-vol     capped
average P&L                   0.394      0.412      0.390      0.393      0.407
std dev of P&L                0.640      0.704      0.948      0.666      0.644
annualized Sharpe              2.13       2.03       1.42       2.05       2.19
months profitable             80.3%      81.5%      81.5%      81.9%      80.7%
worst month                  -2.697     -4.324     -6.920     -3.845     -2.702

March 2020                   -2.697     -4.324     -6.920     -3.845     -2.702
October 2008                 -1.184     -2.258     -5.827     -1.738     -1.184
24 months VIX rose >10 pts   -0.590     -0.759     -1.246     -0.609     -0.595
  ... of which beat sold-at                 10                     14          7
```

**The skew puts the strike below the money for two weeks and above it for
one.** The strike-vol arm sits between the other two on both the std (0.666)
and the worst month (-3.85), as predicted, and in the 24 spike months it beat
the sold-at hedge in 14, which the re-marked hedge managed in 10. But the
mechanism was only half what the caveat said. On the way down in March 2020
the strike's vol ran 2 to 8 points *below* VIX for thirteen days - a strike
20% above a spot whose at-the-money vol is 75% sits on the flat part of a
high-variance smile, below the level - and that is where the arm earned its
half-point over the re-marked one. Then with a week left the same strike was
3 to 21 points *above* VIX, because a smile with a few days to run is steep
in log-moneyness and a strike 16% from the money is on its call wing. Over
all 4,998 hedge days the strike's vol averaged 3.0 points over VIX, not
under: +0.8 with more than ten days left, +7.7 with five or fewer, and the
strike sat above the money on average in 173 of the 238 months. The caveat
imagined the skew as a tilt; the fitted surface says it is a tilt near the
money and a bowl away from it, and a strike that was at-the-money three
weeks ago is usually away from it by expiry. So the strike-vol hedge is not
"the re-marked hedge less a few points", and the correlation prediction
failed on that: 0.972 against the 0.98 called for. One caveat the number
carries: the surface's shortest fitted expiry was eight days, so the last
week of every trade is the power law extrapolated below the data, and the
+21 at one day left is the extrapolation, not a quote. It moves nothing
(a 16%-out call with a day left has no delta at either vol); the two weeks
of below-the-money marks are inside the fitted range.

**The up-marks were the whole tail, and the down-marks were worth a cent.**
The capped arm reproduces the sold-at arm in March 2020 (-2.702 against
-2.697; the cap bound on 19 of 21 days, the other two being the first day,
when the two vols are the same number, and 4 March, when VIX dipped to 32
under the 33.4% the call was sold at) and
in October 2008 to the third decimal (bound on 20 of 21). Across the tape
the cap binds on 42% of hedge days, in no month on every day and in 40
months on none, and the arm differs from sold-at in 221 of 238 months -
where it averaged +0.445 against +0.431. That is what the down-marks are
worth: the re-marked arm's +0.018 of extra mean over sold-at is +0.013 from
marking down when the market calms and +0.005 from marking up when it does
not, and the +0.005 came with the 60% longer tail. The std prediction
failed, though not by anything: 0.644 against 0.640. Marking down lowers
the delta of an out-of-the-money call in a calming month and that is a
smaller hedge, not a steadier one. The capped arm is the best Sharpe of
the five (2.19) by having the sold-at tail and a cent more carry, which is
the plain reading of the first section's finding: re-hedging on current
implied is a desk's practice, and the half of it that pays is the half that
reduces the position.

### Sticky strike, and a limit on the delta's move

The strike-vol arm was one of the two rules a desk uses, sticky moneyness:
the smile moves with the index and a strike that has gone out of the money
is read on the wing. The other is sticky strike: the smile is pinned in
strike space where it was sold, and a strike keeps its vol while the
at-the-money vol changes, because the money has moved to a different point
of the same smile. ~~A sticky-strike arm should sit between capped and
strike-vol.~~ `sticky_study.py` runs it, with the word made exact. The call
was sold at the money, so its strike *was* the level on the day it was
sold. Pin the fitted SPY smile at the strike. On a later day the index is
at S, VIX is the at-the-money vol at S, and on the pinned smile that is the
point k = log(S / K). The level of the pinned smile is the number L that
makes the smile read VIX there (`sticky_strike_level()` solves for it by
fixed point), and the strike's own vol is L, because the strike sits at
the pinned smile's money. In a sell-off S is under K, log(S / K) is on the
put side, and the put side is the high side, so the strike's vol sits
*below* VIX by the height of the put wing at that moneyness. The strike-vol
arm reads the call wing of a smile centred at S at the mirror-image
moneyness; the two rules disagree by the smile's asymmetry, not by the
smile.

The second thing is a limit on the hedge rather than on the vol. The
capped arm said the up-marks were the whole tail; the obvious cruder tool
is a cap on how far the delta may move in a day, which the last section
said would slow the hedges that were right as well as the ones that were
wrong. `delta_hedge(max_delta_move=...)` is that cap, on the re-marked arm,
at 0.05, 0.10 and 0.20 shares per option per day; the first hedge and the
liquidation are never limited. Four predictions written first; all four
failed, and two of them failed in the direction the write-up had argued
against.

```
                       sold-at  re-marked  strike-vol  sticky-strike  limit-0.05  limit-0.10  limit-0.20
average P&L              0.394      0.412       0.393          0.407       0.430       0.420       0.411
std dev of P&L           0.640      0.704       0.666          0.631       0.779       0.740       0.720
annualized Sharpe         2.13       2.03        2.05           2.23        1.91        1.97        1.98
months profitable        80.3%      81.5%       81.9%          84.0%       83.6%       83.2%       81.1%
worst month             -2.697     -4.324      -3.845         -3.247      -3.582      -3.802      -4.324

March 2020              -2.697     -4.324      -3.845         -3.247      -3.582      -3.802      -4.324
October 2008            -1.184     -2.258      -1.738         -0.926      -3.277      -2.339      -2.258
24 spike months         -0.590     -0.759      -0.609         -0.483      -0.724      -0.800      -0.793
  ... beat sold-at                     10          14             16          10           9           9
214 calm months          0.505      0.544       0.506          0.507       0.560       0.557       0.546
shares traded a month               2.30                                   1.90        2.15        2.27
```

**Under sticky strike the strike kept the vol it was sold at, and VIX's rise
was the smile being climbed.** In March 2020 the pinned level ran 33 to 50
through the first two weeks - the call was sold at 33.4, VIX ran to 83 -
so the re-mark that the re-marked arm read as "the strike's vol has
doubled" the sticky rule read as "the index has walked twenty points down
the put wing of the smile it was sold on, and the strike is where it was".
That is a delta of 0.13 on day five against 0.08 for sold-at and 0.21 for
re-marked, and March 2020 lands at -3.25, between the two. It is nearer the
sold-at end by 0.05, which is the letter of the prediction, but the
prediction's std bound failed in the other direction: 0.631 is *below* the
sold-at arm's 0.640, the lowest of any arm this sleeve has run, with the
best win rate (84.0%), the most spike months beaten (16 of 24) and the best
Sharpe (2.23, over the capped arm's 2.19). October 2008 is the month that
shows why: -0.93 against -1.18 for sold-at, because once the index was 15%
under the strike the pinned level sat at 37 against the 39.8 the call was
sold at - a put wing read at high variance is wide, so the level backed out
of VIX is *under* the sold-at vol - and the arm held less stock than the
sold-at hedge through the second leg down. Across the tape the strike's vol
under sticky strike sat 1.8 points *below* VIX on average, the opposite sign
to the strike-vol arm's +3.0 (held): -3.9 on the 1,816 hedge days the index
was under the strike (the strike-vol arm: -1.0), +0.5 on the 3,182 it was
over, and under the *sold-at* vol on 3,011 of the 4,998 days. The arm
correlates with re-marked at 0.954, under the 0.97 called for and under
even the sold-at arm's 0.957; it is nearer the sold-at arm (0.972) than the
rule it was meant to refine. The two rules, read on the same fitted smile,
are two different hedges, and the one that pins the smile where it was sold
is the steadier one on this tape.

The caveat the strike-vol arm carried applies here with the sign reversed.
The surface's shortest fitted expiry was eight days, so the last week is
the power law extrapolated, and under sticky strike that extrapolated wing
is subtracted rather than added: in the last week of March 2020 the level
was 17 to 23, under the 33 sold at. ~~It moves no delta in a crash (0.000
either way), but~~ in an ordinary month a level under the sold-at vol with
five days left lowers a near-the-money delta, and that is where part of
the std comes from. Re-marking the last five days plainly instead puts the
std at 0.650 - between 0.640 and 0.666, which is what was predicted - with
the same worst month and the same mean. So the arm's lowest-std title rests
on the extrapolated week, and its between-ness does not.

**A slow hedge is a reversal trade, and the limit cannot tell a right hedge
from a wrong one.** The delta limit got 46% of March 2020 back at 0.05 a
day (-3.58 against -4.32; "more than half" failed), and then everything
else went the other way. The std *rose*, 0.704 to 0.779, the mean rose,
0.412 to 0.430, the calm months paid *more* (+0.560 against +0.544 over 214
months) rather than less, and October 2008 went from -2.26 to -3.28. Two
mechanisms. The mean is the tape's own daily reversal: SPY's lag-one
autocorrelation over these 5,000 days is -0.10, and a hedge that may only
chase a fifth of the way toward its delta is short of target after an up
day and long of it after a down day, which is the position that collects a
reversal. 0.016 a month across 214 calm months is what the reversal is
worth, and the arm earned it while trading 17% less stock. The std is the
price: an under-chased delta is an unhedged position carried overnight, and
October 2008 is what that costs when the move does not reverse. The
re-marked delta went 0.52 to 0.06 in the seven days to 10 October; at 0.05 a
day the limited hedge was still at 0.17 on the day of the 14% bounce, long
stock into it, and then still long into the three down days after it. The
limit slowed the hedge that was wrong in March (the up-mark buying stock on
the way down) and the hedge that was right in October (a delta that had to
fall half a point in a week) by the same rule, which is the sentence the
last section wrote and this one measures. It also binds where the write-up
did not expect: on 40.7% of hedge days at 0.05 (held), 16.9% at 0.10 (over
the 15% called for) and 2.7% at 0.20, in March 2020 on 10, 5 and 0 of 20
days. The re-marked delta's biggest daily move in March 2020 was 0.172; the
median month's biggest daily move is 0.173. At a vol of 80 the delta of a
one-month option hardly moves for a 10% day, so a limit on the delta's
speed is not a spike-month tool at all - it binds in ordinary months with
ordinary gamma. The 0.20 arm is the re-marked arm within 0.001 on the mean
and 0.016 on the std (the 0.01 letter failed), which is the 149 months it
never bound against the 37% of months with a day over 0.20.

### The shipped arm: a plain last week, a cap, and both

The last section left two things on the table. The sticky arm's lowest std
rested on the surface's extrapolated week, and a quick check said
re-marking that week plainly put the std at 0.650; a second quick check
said capping the sticky level at the vol the call was sold at kept the
0.631 and brought the worst month back to the sold-at arm's. Neither was
an arm. `sticky_study.py` now builds them, behind `with_candidates=True` so
the first pass's row is unchanged. **sticky-plain** is sticky strike with
the last five hedge days marked to VIX, the re-marked arm's marks, so
nothing in it reads the power law below the surface's shortest fitted
expiry. **sticky-capped** is sticky strike never marked above the VIX the
call was sold at, the capped arm's rule (that arm caps at the day-one VIX,
not the VIX less the spread, and so does this one). **sticky-capped-plain**
is both, the cap applied last so a plain mark is capped too.
`sticky_hedge_vols()` is the one function, and with both switches off it
hands the pinned level back. The capped arm is run again so the table can
hold it.

Which arm ships was decided by a rule written before the run and kept in
`select_shipped_arm()`: the two arms that read the extrapolated week,
sticky-strike and sticky-capped, are not eligible whatever their numbers;
of the other six the best Sharpe ships, and two Sharpes within 0.02 of each
other go to the better worst month. Six predictions written first; three
failed.

One note on the tape. The first pass ran on the tape downloaded on 18
November; this one runs on the cached tape, which ends 13 November and
differs from that download by up to 1e-4 in any month's P&L, which is how
much Yahoo re-adjusts SPY's history between downloads. The first pass's
saved keys are kept as they were, the second pass's are new under
`candidates`, and the file records the gap.

```
                       sold-at  re-marked   capped  strike-vol  sticky-strike  sticky-plain  sticky-capped  capped-plain
months profitable        80.3%      81.5%    80.7%       81.9%          84.0%         84.9%          83.2%         83.2%
average P&L              0.394      0.412    0.407       0.393          0.407         0.407          0.400         0.403
std dev of P&L           0.640      0.704    0.644       0.666          0.631         0.650          0.631         0.635
annualized Sharpe         2.13       2.03     2.19        2.05           2.23          2.17           2.20          2.20
worst month             -2.697     -4.324   -2.702      -3.845         -3.247        -3.244         -2.698        -2.698
corr. with re-marked     0.957      1.000    0.965       0.972          0.954         0.965          0.938         0.949

2008-09  VIX to 47      -1.977     -2.395   -1.975      -2.337         -2.229        -2.727         -2.002        -2.070
2008-10  VIX to 80      -1.184     -2.258   -1.184      -1.738         -0.926        -0.962         -0.882        -0.882
2008-11  VIX to 81      -1.505     -1.682   -1.537      -1.332         -1.007        -1.410         -1.033        -1.481
2020-02  VIX to 40      -0.868     -1.507   -0.897      -1.079         -0.871        -1.402         -0.860        -0.885
2020-03  VIX to 83      -2.697     -4.324   -2.702      -3.845         -3.247        -3.244         -2.698        -2.698
2020-06  VIX to 41       0.039      0.234    0.047       0.510          0.376         0.352          0.050         0.050
2020-10  VIX to 40       0.536      0.609    0.541       0.722          0.685         0.625          0.556         0.536
2022-01  VIX to 32      -0.008     -0.376   -0.008      -0.212          0.107         0.120          0.110         0.110
2022-02  VIX to 33      -0.057     -0.100   -0.070      -0.018          0.027         0.086          0.004         0.004
2022-04  VIX to 34      -0.063     -0.327   -0.067      -0.201          0.130         0.041          0.134         0.121
24 spike months         -0.590     -0.759   -0.595      -0.609         -0.483        -0.572         -0.520        -0.552
  ... beat sold-at                     10        7          14             16            16             16            11
214 calm months          0.505      0.544    0.519       0.506          0.507         0.516          0.503         0.511
```

**The extrapolated week was a crash hedge in the months where the crash
came late.** Prediction 13 said the plain week would leave March 2020 and
October 2008 alone, since the last section had measured 0.000 of delta
either way in March. It left March alone to 0.003 and moved October by
0.036, and the months that moved were September 2008 (-2.23 to -2.73),
November 2008 (-1.01 to -1.41) and February 2020 (-0.87 to -1.40): the
months where the sell-off landed in the last five days. On 24 September
2008 the index was 6.5% under the strike with five days left, VIX was 35
and the pinned level was 19. A 6.5%-out call with five days to run has a
delta of 0.09 at 35 and 0.007 at 19, so the plain arm bought 0.08 of stock
that day and was long 0.09 into 29 September's -7.8%; the sticky arm held
0.005. February 2020 is the same shape: on 26 February the index was 4%
under the strike, VIX 28, the level 17.5, and the plain delta of 0.16
against the sticky arm's 0.06 was long into 27 February's -4.5%. The
struck sentence was right for a crash that comes in the first two weeks,
where the index is 20% out by the last week and no vol gives the call a
delta, and wrong for one that comes in the last. Over the tape the plain
week cost the sticky arm 2.14 across the 24 spike months and paid 2.12
back across the 214 calm months, so the mean is the same to the third
decimal and the win rate rises to 84.9%, the best of any arm, and the std
going 0.631 to 0.650 is the same money moved from the calm months into the
spike months. The correlation with re-marked rose to 0.965 as called for;
five of the twenty-one marks are now that arm's.

**The cap takes the plain week's loss back, and the two together are the
capped arm with the put wing kept.** sticky-capped held to the letter of
prediction 14: March 2020 at -2.698 against the sold-at arm's -2.697,
since the level ran over 33.4 on nearly every day and the cap held it
there; October 2008 at -0.88, better than the sticky arm's -0.93, because
the cap bound early in the month while the level was over 39.8 and then
let the put wing mark the strike down to 37 once the index was 15% under;
a mean 0.007 under the sticky arm's, the up-marks it gives away; and a
correlation with re-marked of 0.938, the lowest of any arm. The cap binds
on 35% of hedge days against the re-mark cap's 42%, because the level was
under the sold-at vol on 3,011 of the 4,998 days already. Then the
combination failed prediction 15 in the good direction: std 0.635 against
the 0.640 to 0.650 called for, Sharpe 2.20 against the capped arm's 2.19.
The plain week's half-point losses were up-marks, VIX at 35 against a
strike sold at 22, and the cap refuses them: September 2008 goes -2.73 to
-2.07 and February 2020 -1.40 to -0.89, and only November 2008 stays near
where the plain week put it (-1.48 against -1.41), because that call was
sold at 54 and a plain mark capped at 54 is still twice the 19 to 34 the
pinned smile read in its last week. What is left is the capped arm with one
change, that on the sixteen days the smile is read a sell-off marks the
strike down by the put wing instead of to VIX, which is October 2008 at
-0.88 against -1.18 and January 2008 better by 0.38. That change is worth
0.009 of std and 0.004 of mean the wrong way (0.403 against 0.407). The
extrapolated week is worth 0.004 of std once the cap is on (0.631 against
0.635), so the title the first pass worried about rests on the up-marks
the cap removes, not on the week.

2022 held (prediction 17): three spike months, VIX never past 34, every
arm within 0.5 of every other, and the four sticky arms the only ones in
the black in all three. A grind is where pinning the smile is at its best
and where it matters least.

**sticky-capped-plain ships, and prediction 18 was the wrong way round.**
The rule said best Sharpe; the Sharpes were 2.201 for sticky-capped-plain
and 2.166 for sticky-plain, outside the 0.02 band, so the cap wins without
the worst month having to decide it (it would have: -2.70 against -3.24).
The prediction said the cap would cost more mean than the plain week costs
std. It cost 0.004 of mean and bought 0.015 of std, because the mean the
cap gives up is the up-marks' half a cent and the std it takes back is the
whole of the plain week's loss in the late-crash months. The shipped arm
has the sold-at arm's worst month (-2.698), the best spike-month mean of
any arm that does not read the extrapolated week (-0.552), 83.2% of months
profitable against 80.3%, and a Sharpe of 2.20 against 2.13, on the same
premium and the same 238 months. It beats the sold-at hedge in 11 of the
24 spike months, five fewer than the sticky arm, and the five are the ones
the extrapolated week bought.

What it does not model. The cap is at the day-one VIX, not at a running
mark, so a call sold at 12 in a month that runs to 20 never marks above 12
whatever the smile says, which is what the capped arm assumed too. The
plain week is five hedge days, not the days past the surface's shortest
fitted expiry (eight), ~~so the sixth and seventh days before expiry still
read the extrapolation~~ - the eight is calendar days, and 8/365 of a year
sits between the sixth hedge day and the fifth, so in time the five-day
rule *is* that boundary; what the sixth and seventh days read below is the
smile's own axis, total variance, on the 18 days the next section counts;
moving the boundary is a one-constant change
(`PLAIN_LAST_DAYS`) and was not run. And the rule for shipping was a
Sharpe on 238 months, where the gap between 2.17 and 2.20 is well inside
the sampling error of either; what the rule guarantees is that the choice
was made before the numbers were seen, not that it was the right one. The
whole section was about ten minutes of compute.

### The boundary where the data ends, a cap that may rise, and a band on the gap

The three things the last section left. `boundary_study.py` runs them on
the same 238 months and writes `results/boundary_study.json`;
`sticky_study.json` is untouched, and the five arms the two files share
agree to the fifth decimal, which is how that file rounds.

The first is a question of units before it is one of P&L. The "eight
days" is the first row of `ssvi_study.py`'s table, T x 365 for the
2026-10-07 slice: eight *calendar* days, T = 8/365 = 0.0219. The hedge
runs 21 trading days over 21/252, so the hedge day with six days left is
at 6/252 = 0.0238, inside the fitted range, and the one with five is at
0.0198, outside it. In the surface's own units the five-day rule already
was the boundary at the shortest fitted expiry, and `extrapolated_in_time()`
says so in 238 of 238 months. But the shape the surface was fitted with is
not a function of T at all. SSVI's smile in log-moneyness depends on one
number, the at-the-money total variance theta, and the power law phi(theta)
was fitted over theta from 0.00021 (10.2% at eight days) to 0.064. That is
the axis the earlier sections meant by "the power law extrapolated below
the data", and on it the boundary moves with the level the smile is read
at: a level of 10% is out of range 5.3 trading days from expiry, 20% at
1.3 days, and past 23% the fitted range reaches expiry.
`extrapolated_in_variance()` is that boundary, read at the pinned level
each day, and **theta-plain** and **theta-capped** are the arms that use
it. **eight-capped** is the literal reading of the last section, a plain
boundary at eight hedge days (11.6 calendar days), with the cap.

The second is `rising_cap()`: the level is capped at the highest VIX seen
so far in the trade rather than the first day's, so the cap can only rise.
**rising-cap** is the shipped arm with that cap in place of the fixed one.
The third is a paired moving-block bootstrap of the monthly P&Ls, every
arm resampled on the same months, 2,000 draws of three-month blocks, the
allocator's `paired_sharpe_bootstrap()` scheme and seed, so every Sharpe
in the table has a 90% band and every gap between two arms has one. The
shipping rule is rewritten with the band in it
(`select_shipped_arm_banded()`): an arm that read the smile below the
fitted theta on any hedge day of the tape is not eligible, of the rest the
best Sharpe ships, and when the band on the paired gap to the runner-up
holds zero the better worst month ships instead. The last rule's 0.02 tie
band was a number with nothing behind it; this one is measured. Six
predictions written first; all six failed, most of them by the width of
the thing they were about.

```
                       sold-at   capped  sticky-plain  sticky-capped  shipped  eight-capped  theta-plain  theta-capped  rising-cap
months profitable        80.3%    80.7%         84.9%          83.2%    83.2%         82.4%        84.0%         83.2%       84.9%
average P&L              0.394    0.407         0.407          0.400    0.403         0.404        0.408         0.401       0.407
std dev of P&L           0.640    0.644         0.650          0.631    0.635         0.630        0.631         0.629       0.651
annualized Sharpe         2.13     2.19          2.17           2.20     2.20          2.22         2.24          2.21        2.16
  90% band, low           1.57     1.62          1.55           1.64     1.63          1.66         1.65          1.65        1.54
  90% band, high          2.84     2.92          2.99           2.90     2.94          2.95         3.01          2.92        2.99
worst month             -2.697   -2.702        -3.244         -2.698   -2.698        -2.698       -3.247        -2.698      -3.244
reads below fitted theta     0        0            18            609       18             0            0             0          18

2008-09  VIX to 47      -1.977   -1.975        -2.727         -2.002   -2.070        -2.068       -2.226        -2.002      -2.727
2008-10  VIX to 80      -1.184   -1.184        -0.962         -0.882   -0.882        -0.923       -0.926        -0.882      -0.962
2008-11  VIX to 81      -1.505   -1.537        -1.410         -1.033   -1.481        -1.359       -1.006        -1.033      -1.410
2020-02  VIX to 40      -0.868   -0.897        -1.402         -0.860   -0.885        -0.926       -1.024        -0.864      -1.457
2020-03  VIX to 83      -2.697   -2.702        -3.244         -2.698   -2.698        -2.698       -3.247        -2.698      -3.244
2020-06  VIX to 41       0.039    0.047         0.352          0.050    0.050         0.050        0.376         0.050       0.230
2022-04  VIX to 34      -0.063   -0.067         0.041          0.134    0.121        -0.077       -0.017         0.120       0.041
24 spike months         -0.590   -0.595        -0.572         -0.520   -0.552        -0.547       -0.495        -0.518      -0.581
  ... beat sold-at                    7            16             16       11            12           17            15          16
214 calm months          0.505    0.519         0.516          0.503    0.511         0.511        0.509         0.504       0.518

paired gap, shipped minus the arm, with its 90% band
                        +0.067   +0.012        +0.035         +0.004           -0.022       -0.039        -0.006      +0.037
                        +0.008   -0.049        -0.165         -0.061           -0.062       -0.194        -0.065      -0.162
                        +0.140   +0.080        +0.176         +0.083           +0.018       +0.107        +0.064      +0.179
shipped ahead in           97%      61%           63%            57%              18%          34%           48%         63%
```

**In variance the big crashes are inside the data and the small ones are
not, because the smile is read at the pinned level and not at VIX.**
Prediction 20 said the variance boundary would spare the spike months,
since at VIX 35 and up theta at one day left is over 0.00021. It takes
out 12.2% of hedge days (2.6 a month; none in 16 months, seven in six),
and 48 of them are in the 24 spike months: two a month, against 2.6 in a
calm one. The months the prediction was about are inside the data. March
2020 reads the smile to the last day (the level ran 17 to 36 in the last
week, and 0.17 squared times 2/252 is 0.00023), and so do October 2008
and June and October 2020. The days taken out are in the spikes that
stopped at 25 to 47: one each in September and November 2008, three in
August 2015, four in February 2018, six in October 2018. Once the index
is 5% under the strike with a week left, the level is VIX less a put wing
read at low variance, which is the steep kind: 6 to 11 against a VIX of
20 to 25 through the last six days of October 2018, and 0.08 squared
times 6/252 is 0.00015. So the power law is extrapolated in those months
by its own output, and the five-day arm's 18 reads below the data are the
same thing on the sixth and seventh days: 12 months, a level of 7.3 to
9.3 with VIX at 11 to 22, every one a month where the index was under the
strike with a week to run (2018-10, 2022-12, 2023-08 and -09 among them,
not the 2017 calm the prediction had in mind). A level of 9 under a VIX
of 22 is not a quote. It is the fixed point of a smile the fit never saw
at that variance, steep enough in log-moneyness to put a strike 6% away
thirteen points over the money. The eight-day arm is the first count of
days that reads nothing below on the tape (seven would do), which makes
it eligible, and nothing read at the five-day boundary is.

**Three more plain days moved 204 of 238 months, by 0.03 on average, and
the std by 0.005 the other way.** Prediction 19 put eight-capped's std between the shipped
arm's 0.635 and the capped arm's 0.644, on the argument that its last
eight marks are the capped arm's. It is 0.630, under both ends, and under
sticky-capped's 0.631 as well. The arms do not sit on a line. The sixth,
seventh and eighth days before expiry read the pinned smile at a level
under the sold-at vol on most days the index is under the strike, and the
capped arm's min(VIX, sold-at) is a higher vol there; swapping one for the
other moved November 2008 from -1.48 to -1.36 and 2022-04 from +0.12 to
-0.08, 2022-09 from +0.25 to +0.03 and 2007-11 from +0.28 to +0.04, in no
direction a month at a time, and the sum across 238 months is 0.001 of
mean and 0.005 of std. The gap's band is -0.062 to +0.018 and the shipped
arm is ahead in 18% of draws; the number to remember from this arm is that
it is the shipped arm with the three days the data did not cover taken
out, at the shipped arm's numbers.

**theta-capped is sticky-capped in 47 months and a cent or two from it in
most of the rest, and Brexit is the spike month that shows the
difference.** Prediction 21 asked theta-capped to match sticky-capped
within 0.01 in every spike month. It does in 23 of 24 and misses by 0.123
in June 2016: VIX to 26 on the 24th, the index 5% under the strike on the
27th with three days left and the level at 9.6 against a VIX of 24, so
theta-capped marked the last three days plainly and capped (-0.743, the
sold-at arm's number to the third decimal) where sticky-capped read the
smile (-0.867). March 2020 is -2.698 to the third decimal as called for, and the
std is 0.629 against the 0.631 to 0.633 band, the best of any arm the
sleeve has run, by 0.002, which the bands say is nothing. theta-plain
holds the sticky arm's worst month (-3.247) and std (0.631) and has the
best Sharpe in the file, 2.24, from the smile's marks on the days the
data covers and plain marks on the two it does not; it beats sold-at in
17 of 24 spike months, the most of any arm.

**A cap that may rise binds on 13% of days and changes nothing, because it
binds where the delta does not care.** Prediction 22 said under 10% and a
std between 0.645 and 0.650; it is 12.9% and 0.651, and the arm is
sticky-plain with noise: 0.407 against 0.407 of mean, March 2020 and
September 2008 the same to the third decimal, 120 months different, by
0.12 at most (June 2020) and a cent or two as a rule. The fixed cap binds on 35% of days, in the sell-offs, where
the level has run over the sold-at vol and the call is out of the money
with a delta that moves with its vol. The rising cap cannot bind there,
because the days VIX makes a new high are the days the index is under the
strike, on the put side of the pinned smile, where the level sits *under*
VIX. It binds in 106 months never and otherwise on rallies: the index over
the strike, VIX down from where it was, the level over the running high by
the call side's dip. The call is in the money there and its delta is near
one at any vol, so the cap moves the mark and the mark moves nothing. The
cap that did the work in the last section was the one that refused the
up-marks in a crash; a cap that can follow VIX up refuses none of them.

**The 0.07 to sold-at is a finding at 90% and the 0.03 to sticky-plain is
not, and neither is anything between the capped arms.** Prediction 23 said
both gaps would hold zero. The band on the shipped arm's own Sharpe is
1.63 to 2.94, 1.31 wide, so the 0.02 tie band was a sixty-fifth of it
(held), and the gap to sticky-plain is -0.165 to +0.176, ahead in 63% of
draws (held). The gap to sold-at is +0.008 to +0.140, ahead in 97% of
draws, and zero is outside the 90% band and on the edge of the 95% one
(-0.0004). The two arms share the worst month and the tail, so the band on
their paired gap is 0.13 wide against 0.34 for the gap to sticky-plain,
and 0.067 clears it.
What the pairing says about the plain week is the opposite: sticky-plain
and the shipped arm differ in the late-crash months by half a point each
way, and the band on their gap is wider than the gap to any other arm. A
rule that shipped on 2.20 over 2.17 shipped on a coin that came up 63-37.

**eight-capped ships, by the worst month, over an arm whose Sharpe it
cannot tell from its own.** Prediction 24 had theta-capped shipping over
theta-plain. The eligible arms are sold-at, capped, eight-capped,
theta-plain and theta-capped; theta-plain has the best Sharpe (2.24), the
runner-up is eight-capped (2.22) and not theta-capped (2.21), the band on
the gap is -0.116 to +0.165, and the rule hands it to eight-capped's
-2.698 over theta-plain's -3.247. Had theta-capped been second it would
have gone the same way at the same worst month to the fourth decimal, so
the prediction failed on which of two arms that agree to 0.001 of std
came second. The shipped arm is now sticky strike with the last eight
hedge days marked plainly and the level capped at the sold-at VIX: mean
0.404, std 0.630, Sharpe 2.22, worst month -2.698, 82.4% of months
profitable, 12 of 24 spike months beaten. Against the five-day arm it
shipped over, every one of those numbers is inside the band.

What this does not establish. The variance boundary is read at the pinned
level, which is the surface's own output, so an arm can be pushed below
the data by the extrapolation it is meant to avoid; the clean rule is a
boundary in both T and theta, and the eight-day arm happens to be one.
The bootstrap resamples months and keeps three of them together, which is
enough for a crash and the month after it and not for a regime; ~~a
twelve-month block would widen every band~~ - it does not: at six and
twelve the shipped arm's band is 1.65 to 3.00 and 1.64 to 2.95 against
1.63 to 2.94, and the band on the gap to sold-at is 0.13 wide at all three,
because the months the arms differ in do not come in runs (next section). The rule now has a band in it,
and a band at 90% on 238 months means an arm will ship over another on
the worst month more often than on the Sharpe, which is a choice about
what the rule is for. Next: the eight-day arm's three extra plain days
on the capped arm's marks are the cheapest place to put a cost (a vol
spread on the mark), and no arm in this file has paid one; the fitted
theta range is a 2026 chain's, and refitting the shape on a chain from a
high-vol day would move 0.00021 and the boundary with it; the band on
the sold-at gap is the first number in this sleeve that says the sticky
arms beat the hedge a textbook would run, and it should be re-run with
the block at 6 and 12 before it is quoted. The section was four seconds
of compute.

### A spread on every re-mark, and the band at six and twelve months

The two things the last section named. `spread_cost_study.py` runs them
on the same 238 months and writes `results/spread_cost_study.json`. At a
spread of zero its five arms are `boundary_study.json`'s to the fifth
decimal, which is how that file rounds, with a largest difference of 0.0
in every arm, and its block-3 gap to sold-at is that file's +0.008 to
+0.140 and 97.45% of draws to the digit, same draws and same seed; that is
the harness check, and the pinned test is the shipped arm's std 0.63477.

The cost first. No arm in the sleeve has paid anything for re-marking its
hedge vol: the sale pays 0.10 vol points of half-spread once, scaled by
VIX over 17.5 (0.013 a month on a premium of 2.27); the shares pay nothing;
and the sticky arms take their delta from a level that moves every day
without the move costing a cent. `remark_cost()` charges, on every hedge
day where the vol in the delta differs from the day before's
(`remark_days()`), a half-spread in vol points at that day's VIX on the
sale's own scale (`remark_charge_pts()` is `half_spread_vol_pts()` day by
day, so a re-mark at VIX 80 pays 4.6 times one at 17.5), converted to money
through the option's vega at that day's spot, time left and mark. It is a
penalty and not a trade. A desk that re-marks its delta has crossed no
market, but it has taken its hedge from a quote it did not trade, and the
charge is the price of asking that the quote be a traded one. The sold-at
arm never re-marks and never pays, so the table is the spread at which
each sticky arm's edge over the textbook hedge is gone. The charge is
linear in the spread, so each arm-month is one number, the unit cost at
one vol point, and the P&L at a spread s is the zero-cost P&L less s times
it; the grid is 0, 0.02, 0.05, 0.10 (what the sale pays), 0.25, 0.50 and
1.00, and the breakeven against sold-at is solved exactly,
`breakeven_spreads()`, in closed form on the mean and as a root on the
Sharpe. The arms are the five the question is about: sold-at, capped (the
mark the plain days are), sticky-plain, the five-day arm
`boundary_study.json` calls `shipped` (the name is kept so the file checks
against it), and eight-capped, which the last section shipped over it.
The second thing is `block_bootstrap_sharpes()` again, 2,000 draws, seed
0, the same months to every arm, at blocks of 3, 6 and 12, on every
spread of the grid. Six predictions written first; one held.

```
                               sold-at   capped  sticky-plain  shipped  eight-capped
re-marks, share of hedge days     0.0%    57.8%         95.1%    61.3%         59.7%
re-marks a month                   0.0     12.1          20.0     12.9          12.5
months with none                   238       17             0       13            17
unit cost at one vol point       0.000    0.784         1.312    0.823         0.824
  median                         0.000    0.711         1.222    0.762         0.769
  24 spike months                0.000    0.417         1.491    0.637         0.615
  2020-03 (re-marks)             0 (0)  0.431 (2)   1.530 (20) 0.431 (5)   0.431 (2)

annualized Sharpe, half-spread per re-mark of
  0.00                            2.13     2.19          2.17     2.20          2.22
  0.02                            2.13     2.13          2.04     2.13          2.15
  0.05                            2.13     2.03          1.84     2.01          2.03
  0.10                            2.13     1.86          1.50     1.81          1.83
  0.25                            2.13     1.27          0.44     1.15          1.17
  0.50                            2.13     0.10         -1.38    -0.05         -0.05
  1.00                            2.13    -2.23         -4.46    -2.09         -2.12
std dev of P&L
  0.00                           0.640    0.644         0.650    0.635         0.630
  0.10                           0.640    0.613         0.638    0.614         0.608
  0.25                           0.640    0.576         0.626    0.593         0.587
  1.00                           0.640    0.584         0.703    0.696         0.685
worst month
  0.00                          -2.697   -2.702        -3.244   -2.698        -2.698
  0.10                          -2.697   -2.745        -3.397   -2.741        -2.741
  0.25                          -2.697   -2.810        -3.627   -2.806        -2.806
  1.00                          -2.697   -3.133        -4.775   -4.101        -3.920
breakeven to sold-at, on the mean        0.016         0.009    0.011         0.012
                      on the Sharpe      0.018         0.005    0.018         0.024

paired gap to sold-at, 90% band at block 3, share of draws ahead
  0.00                shipped +0.067 [+0.008, +0.140]  97%   eight-capped +0.089 [+0.035, +0.155] 100%
  0.02                        -0.007 [-0.068, +0.061]  43%                +0.015 [-0.041, +0.078]  68%
  0.05                        -0.122 [-0.190, -0.057]   0%                -0.101 [-0.166, -0.035]   1%
  0.10                        -0.322 [-0.408, -0.248]   0%                -0.302 [-0.393, -0.223]   0%
  0.25                        -0.980 [-1.173, -0.841]   0%                -0.964 [-1.166, -0.820]   0%
```

**The whole edge over the sold-at hedge is a hundredth of a vol point.**
Prediction 27, the one that held: the shipped arm falls to the sold-at
arm's mean at 0.011 vol points of half-spread per re-mark and to its
Sharpe at 0.018, eight-capped at 0.012 and 0.024, sticky-plain at 0.009
and 0.005, the capped arm at 0.016 and 0.018. The arithmetic is short.
The shipped arm's mean is 0.009 a month over the sold-at arm's, less
than the 0.013 the sale's own half-spread already costs; it re-marks on
12.9 days a month at a vega of 0.4 sqrt(tau) per $100, 0.06 a point
averaged over a month and the moneyness, times VIX over 17.5, which is
0.82 a month at one vol point; and 0.009 over 0.82 is 0.011. At 0.02 the
shipped arm's Sharpe is the sold-at arm's (2.127 against 2.134) and the
band on the gap holds zero, -0.068 to +0.061, ahead in 43% of draws. At
0.05 the band is -0.190 to -0.057, entirely below zero, with the shipped
arm ahead in 7 draws of 2,000; prediction 30 had 0.05 holding zero and
0.25 as the finding against the sticky arms, and the finding comes at a
twentieth of the grid the section was asked for, so it failed. At 0.10,
the half-spread the sale pays, every arm that re-marks is 0.28 to 0.64 of
Sharpe under the hedge that never does, and beats it in 7 of the 24 spike
months against 11 at no cost; at 0.25 sticky-plain's Sharpe is 0.44; at
0.50 the shipped arm's mean is -0.008. The table past 0.05 is the same
sentence at larger type.

**The cap is what keeps the re-mark count down, and a re-mark on a call
25% out costs nothing.** Prediction 25 held on four arms of five. The
sold-at arm re-marks on no day; the capped arm on 57.8% of days, the
shipped arm on 61.3% (12.9 a month, none in 13 months) and eight-capped
on 59.7%, inside the bands called for, because on two consecutive days
the cap binds the mark is the sold-at vol both days. sticky-plain was
called at 20 of 20 in every month and is at 95.1%: 233 of 238 months,
and the other five have 19, one day each of the plain week on which VIX
closed to the hundredth where it closed the day before (16.86 on 28 June
2013, 12.69 on 28 November 2023), so the plain mark did not move. In
March 2020 the shipped arm re-marks on exactly five days, where
prediction 28 said under five: 4 and 5 March, when the level dipped to
33.1 under the 33.4 the call was sold at and came back, and 20, 23 and 24
March, when the level fell to 23, 17 and 21 with the index 25% under the
strike, where the call has no vega left, so those three cost nothing and
the shipped arm's March unit cost is the capped arm's two re-marks' to
the third decimal, 0.431. sticky-plain re-marks all 20 at VIX 40 to 80
and pays 1.53 a point there. The other half of 28 failed on the worst
month: at 1.0 vol point the shipped arm's March 2020 moves by 0.43 as
called for, but its worst month is November 2008 at -4.10. That call was
sold at 53.7, the level sat under the cap on 12 of 20 days (the put wing
read at high variance) and crossed it on three more, VIX ran 48 to 81 so
every re-mark paid three to four and a half times the spread, and the call
was near enough the money to have vega: 2.62 a point, six times March
2020's.

**The spread is a tax on the best months, which is why the std falls with
it.** The unit cost correlates 0.75 with the VIX the call was sold at.
The 24 months sold above 30 pay 1.84 a point against 0.71 elsewhere, and
earn 0.74 a month against 0.37. December 2008, sold at 68.5 with VIX
falling all month so the cap never bound, re-marks on all 20 days, pays
3.97 a point, the most on the tape, and is the shipped arm's best month
(+3.71); March 2009, November 2008 and November 2011 are the next three,
at 2.6 to 2.8, all sold above 34. So the std goes 0.635 to 0.614 to 0.593
from 0 to 0.10 to 0.25 while the mean goes 0.403 to 0.321 to 0.198: the
charge is proportional to VIX and so is the carry. Prediction 26 failed
on sticky-plain's unit cost, 1.31 against the 0.7 to 1.2 called for; 20
re-marks at a vega-times-anchor of 0.066, where I had put the vega at
0.08 and forgotten that the arm's own level under VIX puts its mark
further from the money. The shipped arm's 0.82 is inside its band, and
its mean at 0.25 (0.198) and 0.50 (-0.008) are where the prediction put
them.

```
no re-mark cost, 2,000 draws         block 3                 block 6                 block 12
shipped minus sold-at     +0.067     [+0.008, +0.140] 97.5%  [+0.013, +0.147] 97.7%  [+0.012, +0.141] 97.4%
  at 95%                             [-0.0004, +0.157]       [+0.0005, +0.163]       [-0.0003, +0.161]
shipped minus sticky-plain +0.035    [-0.165, +0.176] 63.0%  [-0.157, +0.172] 64.6%  [-0.167, +0.167] 67.3%
eight-capped minus sold-at +0.089    [+0.035, +0.155] 99.6%  [+0.041, +0.154] 99.9%  [+0.051, +0.149] 100.0%
shipped's own Sharpe                 1.63 to 2.94            1.65 to 3.00            1.64 to 2.95
sold-at's own Sharpe                 1.57 to 2.84            1.59 to 2.90            1.58 to 2.87
```

**The block does not move the band, because the months the two arms
differ in do not come in runs.** Prediction 29 failed in both halves. The
gap to sold-at at twelve-month blocks is +0.012 to +0.141 with the
shipped arm ahead in 97.4% of draws, against +0.008 to +0.140 and 97.5%
at three and +0.013 to +0.147 and 97.7% at six; the widths are 0.132,
0.134 and 0.129, and the 95% band has zero on its edge at every block
(-0.0004, +0.0005, -0.0003). The gap to sticky-plain is ahead in 63.0,
64.6 and 67.3%, width 0.34 at all three. The shipped arm's own band is
1.3 wide at every block. The reason is in the shape of the monthly gap.
shipped minus sold-at differs from zero by more than 0.05 in 85 of 238
months, has a lag-one autocorrelation of -0.16 and +0.06 at lags two and
three, and the five late-crash months hold 4.7% of its sum of squares
(the largest is May 2022 at +0.40; October 2008 is +0.30 and March 2020
-0.001): it is a
series of small, nearly independent differences, ~~and a block bootstrap of
an independent series is a plain bootstrap at any block length.~~ (Not
quite: the next section runs the plain bootstrap and it is 0.02 wider,
because -0.16 at lag one is not independence, and a block of three keeps
the month that gives back with the month that took.) The gap
to sticky-plain is the opposite shape, 45% of its sum of squares in those
five months (September 2008 +0.66, February 2020 +0.52, March 2020
+0.55), but they come as September-October-November 2008 and
February-March 2020, which a three-month block already keeps together, so
the longer blocks put the same months in the same draws. The share ahead
drifting from 63 to 67% at twelve is twenty blocks of twelve being a
coarser draw than eighty of three, not the band moving. The last
section's "a twelve-month block would widen every band" is struck above.

What this does not establish. The charge is a penalty with the sale's
scale and no market behind it; nobody quotes a bid-ask on a mark, and a
desk's real cost of re-marking is the stock it trades on the new delta,
which `cost_bps` has charged since hedging_study.py and which no sticky
arm has paid either. What the penalty measures is how small the sticky
arms' edge is in the units a desk pays in: 0.009 a month, a hundredth of
a vol point on thirteen re-marks, less than the sale's own spread. The
anchor is the sale's; a constant spread is the `vix_anchor=None` switch
in `remark_cost()` and was not run, and would move the cost out of
December 2008 and into the calm months, where the carry is smaller, so
the breakevens would fall, not rise. Zero sits on the edge of the 95%
band at every block, which says the 0.067 is a 95% finding by a hair and
no block length will make it more than that. Next: the stock cost on the
sticky arms, at the 1 and 5 bp of the first study, which is the cost that
is real; a re-mark that is charged only when the delta it implies moves
the hedge by more than a threshold, so a mark that changes nothing costs
nothing; and a paired bootstrap that resamples the gap's months with
replacement one at a time, ~~which this section says would give the same
band~~ (it does not; the next section finds it wider, and at 95% it
holds zero) and has not been run as such. Four seconds of compute.

### A re-mark charged only when it moves the hedge, the sale on the same scale, and the plain bootstrap

The three things the last section named, and a fourth it implied.
`remark_threshold_study.py` runs them on the same 238 months and writes
`results/remark_threshold_study.json`. At a threshold of zero its five
arms, their unit costs and their re-mark counts are
`spread_cost_study.json`'s month by month, with a largest difference of
0.0 in every column, its zero-threshold breakeven is that file's 0.0109
and its block-3 gap to sold-at that file's +0.008 to +0.140; that is the
harness check, and the pinned test is again the shipped arm's std
0.63477 and its March 2020 at -2.69806.

The threshold first. The last section charged a re-mark on every hedge
day the vol in the delta differed from the day before's, whatever the
change did. What it did is one number: the delta at today's spot and
time left under today's mark, less the delta at the same spot and time
left under yesterday's, in shares per option
(`implied_delta_moves()`). The charge is the same vega times the day's
half-spread on the sale's scale, but it falls only on the days where
that move is over a threshold (`remark_days_over()`); the grid is 0 (the
last section's rule), 0.001, 0.0025, 0.005, 0.01, 0.02 and 0.05 shares
per option, and the P&L does not change with it, because every arm
still takes every mark. What changes is what it is charged for. The
second arm takes the threshold as a rule rather than a charge:
`held_hedge_vols()` keeps the last mark it paid for until the delta a
new mark implies is more than the threshold from the delta the held
mark implies, at today's spot and time left, and takes the new mark
then and pays for it. Run on the shipped arm's vols at every threshold
over zero, it is the arm a desk would run if it only re-marked when the
re-mark mattered, and it is a different P&L series. The sale's own
half-spread is the second thing: every arm sells the same call at the
same price and the hedge vol goes to `delta_hedge()` on its own, so a
wider sale spread is the premium at that spread less the premium at
0.10, the same dollars off every arm's month, and `sale_breakeven()`
solves for the spread at which the sold-at arm's mean is zero and its
Sharpe is one, so the spread the sale survives and the spread the
re-marks survive sit in one table. The one-scale rows charge the sale
and the re-marks the same s on the last section's grid. The third is
`block_bootstrap_sharpes()` at a block of one month beside the 3, 6 and
12. Six predictions written first; four held. Eight seconds.

```
shipped arm's 3,062 re-marks: delta moved by  median 0.0029  mean 0.0064  p90 0.0169  max 0.1034 shares per option
  correlation of the move with the charge -0.16, with the vol change +0.61, with the distance from the money +0.11

threshold, shares         sold-at     capped  sticky-plain   shipped  eight-capped     shipped: share of     spike months'
                                                                                   re-marks     charge     share of charge
unit cost at one vol point (re-marks a month)
  0                         0.000  0.784 (12.1)  1.312 (20.0)  0.823 (12.9)  0.824 (12.5)   100%       100%        7.8%
  0.001                     0.000  0.580  (8.9)  0.930 (14.5)  0.558  (9.0)  0.561  (8.9)    70%        68%        8.4%
  0.0025                    0.000  0.425  (6.7)  0.680 (11.2)  0.393  (6.8)  0.394  (6.6)    53%        48%        9.5%
  0.005                     0.000  0.272  (4.4)  0.435  (7.7)  0.247  (4.7)  0.249  (4.5)    37%        30%        9.2%
  0.01                      0.000  0.107  (1.9)  0.219  (4.3)  0.125  (2.7)  0.120  (2.4)    21%        15%        8.8%
  0.02                      0.000  0.017  (0.3)  0.079  (1.7)  0.039  (0.9)  0.038  (0.8)     7%         5%       10.6%
  0.05                      0.000  0.001  (0.0)  0.013  (0.2)  0.004  (0.1)  0.002  (0.1)     1%         0.5%      4.3%
breakeven to sold-at, on the mean / on the Sharpe
  0                                0.016 / 0.018  0.009 / 0.005  0.011 / 0.018  0.012 / 0.024
  0.0025                           0.029 / 0.034  0.018 / 0.009  0.023 / 0.035  0.025 / 0.047
  0.005                            0.046 / 0.054  0.028 / 0.013  0.036 / 0.057  0.039 / 0.075
  0.01                             0.116 / 0.146  0.056 / 0.024  0.072 / 0.110  0.081 / 0.153
  0.02                             0.720 / 0.779  0.156 / 0.060  0.227 / 0.323  0.255 / 0.478
  0.05                            21.4   /  -     0.949 / 0.290  2.287 / 2.995  4.022 / 5.746
annualized Sharpe at the sale's own 0.10, and shipped's gap to sold-at with its block-3 band
  0                           2.13     1.86          1.50     1.81          1.83   -0.322 [-0.408, -0.248]   0%
  0.005                       2.13     2.09          1.92     2.08          2.10   -0.052 [-0.117, +0.012]  10%
  0.01                        2.13     2.15          2.03     2.14          2.17   +0.006 [-0.055, +0.072]  58%
  0.02                        2.13     2.18          2.11     2.18          2.21   +0.046 [-0.013, +0.117]  90%
  0.05                        2.13     2.19          2.16     2.20          2.22   +0.065 [+0.006, +0.138]  97%
```

**The charge and the move are on different days.** Prediction 31 held
on every clause. The delta a shipped-arm re-mark implies has a median of
0.0029 shares per option, a mean of 0.0064 and a ninetieth percentile
of 0.017, and it correlates -0.16 with what the re-mark is charged:
vega is largest at the money, where a change in the vol moves the delta
least (at the money the delta is a half at any vol), and the moves that
are large are on a call a few per cent from the money on a day the vol
jumped (the move correlates +0.61 with the size of the vol change and
+0.11 with the distance from the money; the median vol change behind a
re-mark is 0.54 points, and behind one over 0.01 it is 1.58). So the
threshold takes out more charge than re-marks at every step but the
last: at 0.01 shares per option, a hundredth of a hedge, 79% of the
shipped arm's re-marks go and 85% of its unit cost with them, 0.823 to
0.125; at 0.02, 93% and 95%. The unit cost per charged re-mark falls
from 0.064 to 0.047 at 0.01 and 0.039 at 0.05, because what survives is
away from the money. The mean day of a surviving re-mark moves from the
eleventh of the month to the thirteenth at 0.01 and the sixteenth at
0.05, for the same reason: a strike a few per cent off is further off
in the units that matter as the time runs out.

**The whole of March 2020 was for marks that did nothing.** Prediction
33 failed on both clauses, and the second one is the sentence. The
shipped arm's five March 2020 re-marks, which the last section priced
at 0.431, all moved the delta by under 0.0025 shares: the two early
ones (4 and 5 March, the level dipping 33.1 under 33.4 and back) were at
the money, where three tenths of a vol point is nothing to the delta,
and the three late ones (20, 23 and 24 March) were on a call the index
sat 25% under, where the delta is zero at 23 and at 17. At 0.001 one of
them is charged, 0.232; at 0.0025 none. The spike months' share of the
shipped arm's charge, which was to rise from 8% to over 25% as the
threshold found the moves away from the money, does not move: 7.8% at
zero, 8.8% at 0.01, 10.6% at 0.02, 4.3% at 0.05. The cap is the reason.
In a month sold above 30 the pinned level sits under the cap on most
days and the mark is the sold-at vol, so there is little to re-mark;
what there is, is at the money early and 20% out late, and neither
moves a delta. The months that pay at 0.01 are the ones where the vol
moved a point or two a day while the call stayed near the money:
December 2021 (0.72 at one vol point, 10 charged days), May 2022 (0.71,
9), December 2008 (0.65, 5), November 2022 (0.61, 7), April 2020 (0.58,
7). A spike month is a month the cap is doing the work, and a cap that
holds the mark is a mark that costs nothing to hold.

**The breakeven moves with the threshold, and at the hedge's own
spread the choice becomes a coin.** Prediction 32 held. The shipped
arm's breakeven to sold-at on the mean is 0.011 at zero, 0.036 at
0.005, 0.072 at 0.01, 0.227 at 0.02 and 2.29 at 0.05; on the Sharpe
0.018, 0.057, 0.110, 0.323 and 3.0. At the 0.10 the sale pays, the
shipped arm's Sharpe is 1.81 under the last section's rule, 2.08 at
0.005, 2.14 at 0.01, 2.18 at 0.02 and 2.20 at 0.05 against the sold-at
arm's 2.13, so it is behind at 0.005 and below and ahead from 0.01 up,
and the band on the gap at 0.01 is -0.055 to +0.072 with the shipped
arm ahead in 58% of draws. The reading is not that the sticky arm is
back. It is that the last section's charge was a tax on the number of
days the vol changed, and the arm that re-marks every day it can was
paying for 13 marks a month of which 2.7 did anything to the hedge; at
a hundredth of a hedge the edge over the textbook arm survives 0.07 of
a vol point, which is still under the sale's own 0.10, and the band at
that spread holds zero on both sides. Eight-capped is the best arm at
every threshold from 0.01 up (2.17, 2.21, 2.22), as it was at none.

```
the shipped arm held until the re-mark matters (threshold in shares per option)
                   re-marks   unit cost     mean      std   Sharpe   worst   2020-03   months   breakeven   at the
                   a month                                                            differ   mean/Sharpe  sale's 0.10
  0.001                9.17       0.566    0.403   0.6348    2.201  -2.697   -2.697      209   0.016/0.025   -0.207
  0.0025               7.09       0.414    0.403   0.6344    2.202  -2.697   -2.697      221   0.022/0.035   -0.131
  0.005                5.18       0.289    0.403   0.6340    2.203  -2.697   -2.697      222   0.030/0.051   -0.069
  0.01                 3.18       0.166    0.403   0.6336    2.205  -2.697   -2.697      225   0.054/0.092   -0.007
  0.02                 1.65       0.079    0.401   0.6374    2.182  -2.697   -2.697      225   0.089/0.134   +0.012
  0.05                 0.39       0.016    0.400   0.6367    2.176  -2.697   -2.697      225   0.348/0.619   +0.036
  shipped             12.87       0.823    0.403   0.6348    2.201  -2.698   -2.698        -   0.011/0.018   -0.322
  sold-at                 0           0    0.394   0.6400    2.134  -2.697   -2.697        -             -        -
```

**The edge was never in the re-marks.** Prediction 34 held on every
clause. The arm that keeps its mark until a new one would move the
hedge by 0.01 shares re-marks on 3.2 days a month against the shipped
arm's 12.9, differs from it in 225 months of 238 by up to 0.09, and on
the summary is the same arm: mean 0.403 against 0.403, std 0.634
against 0.635, Sharpe 2.205 against 2.201, worst month -2.697 against
-2.698, 83.6% of months profitable against 83.2%. Its March 2020 is
-2.697 at every threshold, because the cap holds the level under the
sold-at vol there and the two re-marks it refuses are three tenths of a
point at the money. At 0.05 it re-marks on 0.39 days a month, 92 of them
in 238 months, keeps 2.176 of the 2.201, and at the sale's 0.10 is 0.036
of Sharpe ahead of the sold-at arm where the shipped arm is 0.322
behind; its breakeven is 0.35 of a vol point on the mean and 0.62 on
the Sharpe. Between 0.01 and 0.02 the held arm's Sharpe steps from
2.205 to 2.182 and its std from 0.634 to 0.637, which is where the
marks it refuses start to matter; under 0.01 it is a quarter of the
re-marks for none of the P&L. The held arm's unit cost is higher than
the shipped arm's charge at the same threshold (0.166 against 0.125 at
0.01) for a reason worth a sentence: a held mark drifts further from
the live one than yesterday's did, so more days clear the bar, and the
arm pays for 3.2 re-marks where the charge counted 2.7. Its breakeven
is lower for the same reason, 0.054 against 0.072, and at the sale's
0.10 it is a coin either way (-0.007).

```
the sale's own half-spread, vol points at the anchor (the tape was run at 0.10)
                    sold-at        capped   sticky-plain      shipped   eight-capped
  0.00         0.407  2.20    0.420  2.25    0.420  2.23    0.416  2.27    0.417  2.29
  0.10         0.394  2.13    0.407  2.19    0.407  2.17    0.403  2.20    0.404  2.22
  0.25         0.375  2.03    0.387  2.09    0.387  2.07    0.384  2.10    0.385  2.12
  0.50         0.342  1.87    0.355  1.92    0.355  1.90    0.351  1.93    0.352  1.95
  1.00         0.277  1.52    0.289  1.58    0.289  1.57    0.286  1.59    0.287  1.61
  2.00         0.147  0.81    0.159  0.88    0.159  0.87    0.156  0.88    0.156  0.89
  4.00        -0.114 -0.63   -0.102 -0.57   -0.102 -0.56   -0.105 -0.59   -0.105 -0.60
  sold-at's mean is zero at 3.12, its Sharpe one at 1.74; premium 2.270 a month, 0.130 a vol point
on one scale, the sale and every re-mark charged s
  0.10         0.394  2.13    0.329  1.86    0.275  1.50    0.321  1.81    0.322  1.83
  1.00         0.277  1.52   -0.494 -2.82   -1.023 -4.91   -0.537 -2.59   -0.537 -2.63
```

**The sale survives a spread three hundred times the re-marks do.**
Prediction 35 held. The sold-at arm's mean falls to zero at a sale
half-spread of 3.12 vol points at the anchor and its Sharpe to one at
1.74; the premium is 2.27 a month and its vega 0.130 a vol point on the
sale's scale, so each vol point of spread is 0.13 of the 0.407 the
sleeve makes at no spread, and the exact re-pricing is linear in the
spread to 0.004% at one vol point, because an at-the-money call with a
month to run is priced at 0.4 of its vol. The ratio of that 3.12 to the
shipped arm's 0.011 is 287. The one-scale rows say the same thing from
the other side: the sale's spread is the same dollars off every arm,
the gaps between arms on one scale are the last section's to 2e-16 at
every s, and at s = 1.00 the sold-at arm still makes 0.277 a month at a
Sharpe of 1.5 while every arm that re-marks loses money. The sale and
the hedge are two different sizes of thing. The sale is a vol point of
carry a month paid once; the re-mark charge is a thirteenth of that
paid thirteen times, and the sticky arms' edge over the textbook hedge
is a hundredth of a vol point of it.

```
no cost, 2,000 draws              block 1 (plain)          block 3                 block 6                 block 12
shipped minus sold-at   +0.067    [+0.001, +0.152] 95.0%   [+0.008, +0.140] 97.5%  [+0.013, +0.147] 97.7%  [+0.012, +0.141] 97.4%
  width                            0.152                    0.132                   0.134                   0.129
  at 95%                          [-0.014, +0.174]         [-0.0004, +0.157]
shipped minus sticky-plain +0.035 [-0.144, +0.179] 63.9%   [-0.165, +0.176] 63.0%  [-0.157, +0.172] 64.6%  [-0.167, +0.167] 67.3%
  width                            0.322                    0.341                   0.329                   0.334
eight-capped minus sold-at +0.089 [+0.029, +0.161] 99.3%   [+0.035, +0.155] 99.6%  [+0.041, +0.154] 99.9%  [+0.051, +0.149] 100.0%
  width                            0.132                    0.120                   0.113                   0.097
gap series' autocorrelation, lags 1/2/3:  to sold-at -0.16/+0.06/+0.06   to sticky-plain +0.07/-0.10/-0.07   eight-capped -0.07/+0.01/+0.06
```

**The plain bootstrap is not the block one, and it goes the way the
autocorrelation says.** Prediction 36 failed on three clauses of four.
At a block of one month the band on shipped minus sold-at is +0.001 to
+0.152, 0.152 wide against 0.132 at three, with the shipped arm ahead
in 95.0% of draws against 97.5%, and the 95% band is -0.014 to +0.174:
zero is inside it by a hundredth and a half where the block-3 band had
it on the edge by four ten-thousandths. The last section said a series
with -0.16 at lag one was "nearly independent" and that a block
bootstrap of it would be a plain bootstrap; the first half is true and
the second does not follow from it. A month in which the shipped arm
gives back is followed, a little more often than not, by one in which
it takes, and a block of three keeps the two together so their sum is
what it was on the tape, while the plain draw frees them and the sum
has more variance than the tape's. The gap to sticky-plain goes the
other way, +0.07 at lag one: its band is 0.322 wide at a block of one
against 0.341 at three, narrower, because its months come in runs
(September to November 2008, February and March 2020) and the plain
draw breaks the runs. Eight-capped's is -0.07 at lag one and 0.132
against 0.120. Three gaps, three signs, and the plain band is wider on
the two that anti-correlate and narrower on the one that clusters. The
sentence in the last section is struck above. The clause that held is
the share ahead on the plain-week gap, 63.9%, inside the 60 to 66%
called for. The finding is a small one in the units of the question
(0.02 of Sharpe on the band's width) and a large one in what the
section can say: the 97% that has been quoted for the shipped arm over
the sold-at hedge since the boundary section is a block-3 number, the
plain bootstrap says 95%, and at 95% confidence the plain bootstrap
does not reject zero. The gap is 0.067 of Sharpe on 238 months, and
whether it clears a band depends on which band.

What this does not establish. The threshold is on the delta's move and
the charge is still vega times a spread; a desk that re-marks is
charged for the vega of a position it did not trade, and the number a
desk would recognise is the stock it buys or sells on the new delta,
which is the implied move times the spot times the stock's own cost,
and that is 1 to 5 bps of a hundredth of a hedge, ~~which is to say
nothing. On that cost the sticky arms' re-marks are free~~ (not quite:
the next section charges it and it is a tenth of the edge at 1 bp and
half of it at 5, where the band on the gap holds zero) and the whole
question of this section and the last is whether a mark should pay a
spread at all; the answer the two sections give together is that if it
does, it pays for the days it moves the hedge, and those are a fifth of
them. The held arm is the shipped arm's vols with marks refused, so its
plain week is still re-marked to VIX day by day and its cap still
binds; a held arm built on sticky-plain or on the capped arm was not
run. The sale's breakeven is on the sale's scale (a spread that is
VIX over 17.5 times the number), and at a constant spread the
breakeven would be lower, because the calm months, which are most of
them, would pay the same as the loud ones. The plain bootstrap finding
is one gap's lag-one autocorrelation of -0.16 on 238 months, whose own
standard error is 0.065; the sign is two and a half of those and the
difference in band width is 0.02 of Sharpe. Next: the stock cost on the
sticky arms at 1 and 5 bps, which has been next for two sections; a
held arm on the sticky-plain vols, where there is no cap to do the
work; and the gap's band at a block of two, between the plain draw and
the block-3 one, which is where a lag-one effect would show whole.
Eight seconds of compute.

### The stock a re-mark trades, the held arm on the plain vols, and the band at a block of two

The three things the last section named. `stock_cost_study.py` runs them
on the same 238 months and writes `results/stock_cost_study.json`. At no
cost its five arms, their zero-threshold unit costs and re-mark counts
are `remark_threshold_study.json`'s month by month with a largest
difference of 0.0 in every column, its held shipped arm at every
threshold is that file's `monthly_held` to the digit, and its bands at
blocks 1, 3, 6 and 12 are that file's to 1e-12, same draws and seed;
that is the harness check, and the pinned test is again the shipped
arm's std 0.63477 and March 2020 at -2.69806, with the held arm's
2.205 against the shipped arm's 2.201.

The stock first. Two sections have charged the sticky arms a vol-point
spread for re-marking their hedge vol, a penalty with the sale's scale
and no market behind it, and both closed on the cost that is real and
had been next since the first of them: the stock a desk trades on the
new delta. `delta_hedge()` has charged `cost_bps` on every share since
the first study, the first hedge and the liquidation included, and with
the rate at zero the P&L is exactly linear in it (to 6e-14 on the
tape), so each arm-month is one number again, the dollar turnover per
$100 of underlying at one basis point (`stock_unit_cost()`), and the
arms at 1 and 5 bps and the breakeven in bps (`breakeven_bps()`, which
scans before it roots, because past the point both arms lose money the
Sharpe gap turns back) come from it. The part of that turnover the
re-mark is responsible for is the implied delta move times the spot
(`remark_stock_unit_cost()`), the number the last section's close
called the real cost; it is put beside the vol-point charge at the
breakevens the last two sections found, so the two can be read in each
other's units. The second thing is `held_hedge_vols()` on the
sticky-plain vols, where nothing holds the mark but the threshold, and
on the capped arm, at the last section's grid, with the shipped-arm run
repeated so the three sit in one table. The third is
`block_bootstrap_sharpes()` at a block of two beside the 1, 3, 6 and
12, with the width a lag-one autocorrelation of rho predicts for a
block of L, the plain width times the root of 1 + 2 rho (L - 1) / L
(`block_width_from_lag_one()`), beside each measured one. Seven
predictions written first; three held. Twenty-seven seconds.

```
                                  sold-at   capped  sticky-plain  shipped  eight-capped
stock turnover a month, per bp     0.0234   0.0239       0.0237   0.0239        0.0239
  median                           0.0234   0.0241       0.0239   0.0241        0.0240
  24 spike months                  0.0191   0.0193       0.0190   0.0193        0.0192
  shares traded a month             2.319    2.367        2.351    2.367         2.366
stock the re-marks trade, per bp  0.00000  0.00063      0.00141  0.00083       0.00075
extra turnover over sold-at       0.00000  0.00049      0.00033  0.00049       0.00047
vol unit cost at one vol point      0.000    0.784        1.312    0.823         0.824
re-marks a month                      0.0     12.1         20.0     12.9          12.5

annualized Sharpe at bps on every share
  0                                  2.13     2.19         2.17     2.20          2.22
  1                                  2.01     2.06         2.04     2.07          2.10
  2                                  1.89     1.94         1.92     1.95          1.97
  5                                  1.51     1.56         1.55     1.56          1.58
  10                                 0.88     0.92         0.91     0.91          0.92
  20                                -0.41    -0.39        -0.37    -0.42         -0.41
mean
  0                                 0.394    0.407        0.407    0.403         0.404
  5                                 0.277    0.287        0.288    0.284         0.285
std dev
  0                                 0.640    0.644        0.650    0.635         0.630
  5                                 0.635    0.638        0.645    0.631         0.625
worst month
  0                                -2.697   -2.702       -3.244   -2.698        -2.698
  5                                -2.778   -2.783       -3.325   -2.779        -2.779
own mean is zero at, bps             16.8     17.0         17.1     16.9          16.9
breakeven to sold-at, bps, mean / Sharpe   25.6 / 25.8  37.7 / 108   18.1 / 18.0   20.7 / 19.1
  on the stock the re-marks trade alone    19.8 / 21.2   8.7 / 3.8   10.8 / 15.7   13.1 / 24.2
bps on the re-mark stock per hundredth of a vol point   12.4    9.3    9.9    11.0

shipped minus sold-at, block 3, by bps
  0      +0.067 [+0.008, +0.140]  97%        5      +0.047 [-0.008, +0.109]  92%
  1      +0.063 [+0.005, +0.133]  97%       10      +0.028 [-0.024, +0.083]  80%
  2      +0.059 [+0.002, +0.127]  96%       20      -0.006 [-0.065, +0.050]  43%
the shipped arm's vol-point charge, in bps on the stock its re-marks trade / on its extra turnover
  0.011 (its breakeven)   0.0091 a month   10.9 /  18.3 bps
  0.072 (at a hundredth)  0.0592           71.3 / 120.1
  0.10  (the sale's)      0.0823           99.0 / 166.8
```

**A hundredth of a vol point on the mark is ten basis points on the
stock.** Prediction 37 held on three clauses of four. The shipped arm's
re-marks move the delta by 0.0064 shares on average, 12.9 times a
month, at a spot of $100 per $100, so the stock they trade is 0.00083 a
month at one basis point and 0.0042 at five; the vol-point charge at
the shipped arm's breakeven of 0.011 is 0.0091 a month, which is 10.9
bps on that stock, and a hundredth of a vol point is 9.9 bps on the
shipped arm, 12.4 on capped, 9.3 on sticky-plain and 11.0 on
eight-capped. The clause that failed is sticky-plain's re-mark stock,
1.70 times the shipped arm's where 2 to 4 was called for: its re-marks
move the delta no more each (a median of 0.0032 shares against 0.0029),
only more often, 20 a month against 13, and the uncapped up-marks it
takes in a sell-off are on a call the index has already left. So the
sale's 0.10 vol points, charged on every re-mark, was 99 bps on the
stock the re-marks trade, and the 0.072 the shipped arm's edge
survived at a hundredth of a hedge is 71; a desk pays 1 to 5.

**The stock cost is the sleeve's, and the hedge's breakeven sits a
point past it.** Prediction 38 held and 39 failed on one clause. The
sold-at hedge trades 2.32 shares a month per option and pays 0.0234 per
basis point, the first study's 0.023 (0.405 to 0.382); the sticky arms
trade 2.35 to 2.37 and pay 0.0237 to 0.0239, 2% more. The extra is less
than their re-marks trade on their own, 0.00049 against 0.00083 on the
shipped arm, 0.59 of it, because the re-mark's trade and the spot
move's trade fall on the same day and partly cancel; on sticky-plain it
is 0.00033 against 0.00141, 0.23, because an uncapped up-mark in a
sell-off raises the delta the fall just lowered, so the arm with the
most re-marks trades the least stock of the four. The shipped arm's
0.009 a month over sold-at is gone at 18.1 bps on the mean and 18.0 on
the Sharpe, inside the 5 to 30 called for; eight-capped's at 20.7 and
19.1, capped's at 25.6, sticky-plain's at 37.7. But the sold-at arm's
own mean is zero at 16.8 bps and the shipped arm's at 16.9, so the
hedge's breakeven sits a basis point past the sleeve's: there is no
cost on the stock at which the sleeve makes money and the shipped arm's
mean is under the sold-at arm's. Where the vol charge picked between
hedges at 0.011 and the sale survived 3.12, a ratio of 287, the stock
cost picks between them at 18 and the sleeve survives 17, a ratio of
1.07. At 1 bp the gap is +0.063 of Sharpe with a block-3 band of +0.005
to +0.133, the shipped arm ahead in 97% of draws, within 0.01 of the
no-cost +0.067 as called for, and at 2 bps the band still clears zero
by 0.002; at 5 bps the gap is +0.047, over the 0.03 called for, and the
band is -0.008 to +0.109, zero inside, ahead in 92%. The clause that
failed is the ranking at 5 bps, where the capped arm passes the shipped
one by 0.001 of Sharpe (1.5603 against 1.5592); at 20 bps the ranking
inverts and sticky-plain is the best of five, for the reason above.

**The stock cost lands on the months that stay at the strike, which
are not the loud ones.** Prediction 40 failed on three clauses of four,
and the mechanism was wrong the way round. The shipped arm's turnover
correlates +0.04 with the VIX the call was sold at, where the vol
charge's was +0.75; the 24 spike months pay 0.0193 per bp against
0.0244 in the other 214, 0.79 of them where 1 to 2 was called for; and
March 2020 traded 1.70 shares against the 2.37 an average month does,
so at 5 bps it is worse by 0.081, -2.698 to -2.779, inside the 0.05 to
0.25 called for and the clause that held. A hedge's turnover is gamma
times the move, and a crash is a month the index leaves the strike:
with the call 25% out the delta is zero at any vol and the hedge stops
trading. The months that trade the most are the ones the index crossed
the strike repeatedly: March 2008 (0.040 per bp, four shares), February
2016, April 2013, October 2014, February 2013. Those are the months a
short gamma position earns its theta, so the turnover correlates +0.18
with the month's P&L (the vol charge +0.38) and -0.26 with the ratio of
realized to implied vol, and the std falls with the bps, 0.635 to 0.631
at 5, where the prediction had it not falling. The vol charge was a tax
on the loud months because it was proportional to VIX; the stock cost
is a tax on the chop months because that is where a hedge trades; both
land on the carry, and the one that lands on March 2020 is neither.

```
the held arm on three bases (threshold in shares per option); the shipped rows are the last section's
                   re-marks  vol unit   stock    mean     std  Sharpe   worst  2020-03  months  breakeven   at the
                   a month    cost      per bp                                           differ   on mean   sale's 0.10
shipped              12.87    0.823    0.0239   0.403  0.6348   2.201  -2.698   -2.698
  held 0.005          5.18    0.289    0.0239   0.403  0.6340   2.203  -2.697   -2.697     222     0.030     -0.069
  held 0.01           3.18    0.166    0.0238   0.403  0.6336   2.205  -2.697   -2.697     225     0.054     -0.007
  held 0.05           0.39    0.016    0.0235   0.400  0.6367   2.176  -2.697   -2.697     225     0.348     +0.036
sticky-plain         19.98    1.312    0.0237   0.407  0.6503   2.166  -3.244   -3.244
  held 0.001         14.63    0.940    0.0237   0.407  0.6505   2.165  -3.246   -3.246     235     0.013     -0.463
  held 0.0025        11.48    0.707    0.0237   0.407  0.6502   2.167  -3.249   -3.249     238     0.017     -0.346
  held 0.005          8.35    0.493    0.0237   0.406  0.6513   2.161  -3.285   -3.285     238     0.024     -0.246
  held 0.01           5.14    0.283    0.0237   0.406  0.6483   2.169  -3.276   -3.276     238     0.041     -0.128
  held 0.02           2.64    0.138    0.0236   0.404  0.6497   2.155  -3.194   -3.194     238     0.070     -0.062
  held 0.05           0.61    0.029    0.0235   0.400  0.6396   2.169  -2.697   -2.697     238     0.206     +0.015
capped               12.14    0.784    0.0239   0.407  0.6437   2.189  -2.702   -2.702
  held 0.005          4.64    0.291    0.0239   0.406  0.6439   2.184  -2.697   -2.697     219     0.040     -0.063
  held 0.01           2.49    0.156    0.0238   0.406  0.6434   2.187  -2.697   -2.697     221     0.075     -0.002
  held 0.02           0.97    0.063    0.0237   0.409  0.6437   2.203  -2.697   -2.697     221     0.238     +0.047
  held 0.05           0.24    0.015    0.0235   0.402  0.6423   2.167  -2.697   -2.697     221     0.513     +0.029
sold-at                  0        0    0.0234   0.394  0.6400   2.134  -2.697   -2.697
held sticky-plain 0.01, block 3: minus sticky-plain +0.003 [-0.014, +0.023] 60%; minus sold-at [-0.114, +0.247] 64%
March 2020 re-marks of the held plain arm: 11 at 0.001, 8 at 0.0025, 7 at 0.005, 6 at 0.01, 3 at 0.02, 0 at 0.05, of the plain arm's 20
```

**Without the cap the threshold keeps the marks that matter, and in
March 2020 those are the ones that hurt.** Predictions 41 and 42 held
on every clause. The plain arm held until a new mark would move the
hedge by 0.01 re-marks on 5.1 days a month against the plain arm's 20
and the held shipped arm's 3.2, and on more days than the held shipped
arm at every threshold on the grid, because the shipped arm's cap has
already refused the up-marks and there is less left for the threshold
to do. It is the plain arm on the summary: mean 0.406 against 0.407,
std 0.648 against 0.650, Sharpe 2.169 against 2.166, with the paired
band on the gap -0.014 to +0.023. It pays for 0.283 a month at one vol
point against 1.312, a fifth, and its breakeven to sold-at on the mean
is 0.041 against 0.009, four and a half times, where the held shipped
arm's is 0.054 on a base of 0.011. What it does not have is the shipped
arm's March 2020. The plain arm's -3.244 is what hedging at 40 to 80 on
a call the index is leaving costs, and at 0.01 the held arm takes six
of the plain arm's twenty March marks, the ones that moved the delta on
the way down, and is at -3.276; at 0.005 it is -3.285, worse than the
arm it is built on, because a held mark is a stale one. Only at 0.05,
where it refuses every mark that month and re-marks on 0.61 days a
month over the tape, is its March 2020 the sold-at arm's -2.697, and
there it keeps the plain arm's Sharpe (2.169) with a std of 0.640, the
lowest of the plain family; it differs from the plain arm in all 238
months and from the sold-at arm in the seven re-marks a year. The capped
arm held at 0.01 re-marks on 2.5 days, is 2.187 against 2.189, and at
0.02 is 2.203 on 0.97 re-marks a month, the best the capped vols give.
The reading is the last section's with the cap taken out: the edge is
not in the re-marks on any of the three bases, and the cap is what
makes March 2020 -2.70, not the threshold, which only reaches it where
it has stopped re-marking at all.

```
no cost, 2,000 draws      block 1 (plain)          block 2                  block 3                  block 6                  block 12
shipped minus sold-at     [+0.001, +0.152] 95.0%   [+0.008, +0.143] 96.9%   [+0.008, +0.140] 97.5%   [+0.013, +0.147] 97.7%   [+0.012, +0.141] 97.4%
  width / lag-one formula  0.152 / 0.152            0.135 / 0.139            0.132 / 0.134            0.134 / 0.129            0.129 / 0.127
  at 95%                  [-0.014, +0.174]         [-0.003, +0.160]         [-0.0004, +0.157]        [+0.0005, +0.163]        [-0.0003, +0.161]
shipped minus sticky-plain [-0.144, +0.179] 63.9%  [-0.159, +0.182] 62.3%   [-0.165, +0.176] 63.0%   [-0.157, +0.172] 64.6%   [-0.167, +0.167] 67.3%
  width / formula          0.322 / 0.322            0.341 / 0.334            0.341 / 0.337            0.329 / 0.341            0.334 / 0.343
eight-capped minus sold-at [+0.029, +0.161] 99.3%  [+0.036, +0.161] 99.5%   [+0.035, +0.155] 99.6%   [+0.041, +0.154] 99.9%   [+0.051, +0.149] 100.0%
  width / formula          0.132 / 0.132            0.125 / 0.128            0.120 / 0.126            0.113 / 0.124            0.097 / 0.123
lag-one autocorrelation of the gap: to sold-at -0.16, to sticky-plain +0.07, eight-capped to sold-at -0.07
```

**The lag-one effect shows whole at a block of two.** Prediction 43
failed, by 0.0002 and 0.001, both on the same side. The band on shipped
minus sold-at at a block of two is 0.135 wide, under the 0.135 to 0.147
called for and within 0.003 of the block-3 band's 0.132, where the plain
band is 0.152; the shipped arm is ahead in 96.9% of draws against 95.0
and 97.5, inside the band called for, and the 95% band is -0.003 to
+0.160, zero inside by 0.003 where the plain band had it by 0.014 and
block 3 by 0.0004. The gap to sticky-plain is 0.341 at two and 0.341 at
three, over the 0.325 to 0.340 called for, against 0.322 plain. The
formula puts a block of two halfway from the plain band to the block-3
one (it keeps half the lag-one pairs; 0.139 and 0.334) and the tape
puts it almost all the way, because the formula is lag one alone and
the gap to sold-at has +0.06 at lags two and three, which a block of
three also keeps. At blocks 2 and 3 the formula is within 0.006 of
every measured width on the two gaps that anti-correlate and within
0.007 on the one that clusters, and the same band on eight other seeds
has a width with a standard deviation of 0.003 and a range of 0.009, so
the formula is as close as a seed is; at 6 and 12 it is a lag-one
number and the measured bands move on, 0.097 against 0.123 on
eight-capped at twelve.
The point for the question since the boundary section is that the
narrowing from the plain 0.152 to the block 0.132 is a lag-one effect
and is in place by a block of two, so the choice of 3 over 6 or 12 was
never what the band depended on; the choice of a block over none was.

What this does not establish. The stock cost is charged through
`delta_hedge()` at a constant bps, and SPY's own spread is not constant
through March 2020 any more than the option's; a bps that scaled with
VIX the way the sale's spread does would put more of the cost in the
spike months, where the turnover is lowest, and the two would partly
cancel, which was not run. The exchange rate of ten bps to a hundredth
of a vol point is on the stock the re-marks trade and rises to 17 on
the extra turnover an arm actually pays, because the re-mark's trade
and the spot's partly cancel; which of the two a desk is charged
depends on whether its re-mark and its re-hedge are one ticket or two.
The held plain arm's March 2020 says a threshold under 0.05 does not
replace the cap, and 0.05 reaches the cap's worst month by re-marking
seven times a year; a held arm with the cap on it was the last
section's and a threshold between 0.02 and 0.05 on the plain vols, where
the March re-marks go from three to none, was not run. The block-2
finding is on the same 2,000 draws and seed as every band since the
boundary section, and the eight other seeds say a width at 2,000 draws
moves by 0.003 from seed to seed, which is the size of the gap between
the formula and the tape at blocks 2 and 3 and ten times the size of
the miss on prediction 43. Next: a stock cost on the sale's scale,
VIX over 17.5 times the bps, so the two costs are charged in the same
months; the held plain arm between 0.02 and 0.05; and a second seed on
the block bands, since the differences the last two sections have read
are of the size a seed moves them. Twenty-seven seconds of compute.

### The stock cost on the sale's scale, the re-mark's ticket, the held plain arm to 0.05, and a second seed

The four things the last section's close named. `vix_cost_study.py`
runs them on the same 238 months and writes `results/vix_cost_study.json`.
At no cost its five arms, their flat units and the stock their re-marks
trade are `stock_cost_study.json`'s month by month with a largest
difference of 0.0 in every column, its held plain arm at 0.02 and 0.05
is that file's to the digit with the same re-mark counts, its seed-0
bands at blocks 1, 2, 3, 6 and 12 are that file's to 1e-12 and its
seeds 1 to 8 at blocks 2 and 3 are that file's eight widths; the pinned
numbers are the shipped arm's 0.023910 a month per bp, its breakeven of
18.147 bps on the mean, March 2020's 1.70002 shares against the 2.36749
of an average month, and the block-2 width of 0.134802, each equal to
the saved one to 1e-12, with the std 0.63477 and March 2020 at -2.69806
again.

The scale first. The last section charged the stock at a flat basis
point on every share and found the cost lands on the chop months, 0.79
of the rest in the spike months and 1.7 shares in March 2020 against
2.4, and closed on the obvious objection: SPY's spread is not flat
through March 2020 any more than the option's, and the sale's spread
has scaled with VIX since the first study. So the stock is charged the
same way, k times VIX over 20 basis points on each day's shares. The
tape's mean VIX is 19.7, so k = 1 is one basis point on an average day
and three on an average day of March 2020. With the rate at zero
`delta_hedge()`'s cash is a plain sum, so a day-varying bps is the
dollar turnover by day (`turnover_by_day()`, which rebuilds
`delta_hedge()`'s own cost at one bp from its deltas to 1.6e-17) dotted
with the day's bps (`vix_bps()`); each arm-month is one number again,
and the arms at every k and the breakeven in k come through the last
section's `breakeven_bps()`, with the flat rows rebuilt beside them.
The second thing is the ticket. The last section's exchange rate was
ten bps per hundredth of a vol point on the stock the re-marks trade
and seventeen on the extra turnover an arm actually pays, because the
re-mark's trade and the spot move's fall on the same day and partly
cancel; which rate a desk is charged depends on whether its re-mark and
its re-hedge are one ticket or two. `ticket_turnover_by_day()` splits
each day's trade into the spot move's part at yesterday's mark and the
re-mark's part at today's spot, and charges them netted (one ticket,
the last section's number, which it reproduces to 2.4e-14) and
separately (two tickets, the two absolute values added). The third is
`held_hedge_vols()` on the sticky-plain vols at 0.025, 0.03, 0.035,
0.04 and 0.045, between the 0.02 where March 2020 kept three re-marks
and the 0.05 where it kept none. The fourth is seed 1 at every block
beside seed 0, with the band, the share ahead and the width on every
gap, and seeds 1 to 8 for a width at every block, so a difference read
between two blocks can be put against what nine seeds say. Seven
predictions written first; five held. Seventeen seconds.

```
                                     sold-at   capped  sticky-plain  shipped  eight-capped
flat unit, a month per bp             0.0234   0.0239       0.0237   0.0239        0.0239
VIX unit, a month per k               0.0227   0.0232       0.0231   0.0232        0.0232
  turnover-weighted VIX                19.42    19.43        19.42    19.42         19.42
two-ticket unit, per bp               0.0234   0.0242       0.0247   0.0243        0.0242
  the spot move's part                0.0234   0.0236       0.0233   0.0234        0.0235
  the re-mark's part                 0.00000  0.00063      0.00141  0.00083       0.00075
  two tickets minus one              0.00000  0.00029      0.00092  0.00035       0.00035
extra over sold-at, one ticket       0.00000  0.00049      0.00033  0.00049       0.00047
extra over sold-at, two tickets      0.00000  0.00077      0.00125  0.00084       0.00082
extra over sold-at, VIX scale        0.00000  0.00048      0.00032  0.00048       0.00046

annualized Sharpe, flat bps / VIX k
  1                            2.011 / 2.016  2.065 / 2.070  2.043 / 2.048  2.074 / 2.079  2.095 / 2.101
  2                            1.887 / 1.896  1.940 / 1.950  1.920 / 1.930  1.946 / 1.957  1.967 / 1.978
  5                            1.512 / 1.533  1.560 / 1.582  1.546 / 1.567  1.559 / 1.583  1.578 / 1.602
  10                           0.879 / 0.916  0.918 / 0.956  0.914 / 0.951  0.907 / 0.946  0.921 / 0.961
  20                          -0.409 /-0.328 -0.393 /-0.313 -0.371 /-0.291 -0.415 /-0.333 -0.413 /-0.330
std at 5                      0.6352 /0.6343 0.6380 /0.6365 0.6454 /0.6441 0.6306 /0.6289 0.6251 /0.6233
worst month at 5              -2.778 /-2.869 -2.783 /-2.875 -3.325 /-3.421 -2.779 /-2.870 -2.779 /-2.870
breakeven to sold-at, mean / Sharpe
  flat, bps                                 25.6 / 25.8   37.7 / 108    18.1 / 18.0   20.7 / 19.1
  VIX scale, k                              25.8 / 25.7   38.7 / none   18.7 / 18.4   21.2 / 19.4
  two tickets, bps                          16.1 / 16.1    9.8 / 5.7    10.7 / 11.6   11.9 / 13.4
own mean is zero at   flat 16.8  VIX 17.3      17.0 / 17.5   17.1 / 17.6   16.9 / 17.4   16.9 / 17.4
bps on the extra turnover per hundredth of a vol point
  one ticket / two / on the re-mark stock   16.1/10.1/12.4  40.3/10.5/9.3  16.7/9.8/9.9  17.4/10.0/11.0

shipped minus sold-at, block 3, by k on the VIX scale (flat beside)
  1   +0.064 [+0.005, +0.134]  97%   (flat +0.063 [+0.005, +0.133]  97%)
  2   +0.060 [+0.003, +0.129]  96%   (flat +0.059 [+0.002, +0.127]  96%)
  5   +0.049 [-0.007, +0.114]  92%   (flat +0.047 [-0.008, +0.109]  92%)
  and by bps on two tickets
  1   +0.061 [+0.003, +0.131]  96%;  2  +0.055 [-0.002, +0.123]  94%;  5  +0.038 [-0.018, +0.099]  87%
```

**The VIX scale is the flat scale on average, and the hedge choice does
not move with it.** Predictions 44 and 46 held on every clause. The
shipped arm's shares are traded at a turnover-weighted VIX of 19.42
against the tape's mean of 19.74, so its unit at k = 1 is 0.0232
against 0.0239 flat, 2.9% under, and the same 19.4 on all five arms:
the scale moves 13% of the flat cost between months and none between
arms. The extra the shipped arm pays over sold-at is 0.00048 on the VIX
scale against 0.00049 flat, so its breakeven to sold-at is 18.7 on the
mean and 18.4 on the Sharpe against 18.1 and 18.0, and the sleeve's own
mean is zero at 17.4 against 16.9; the hedge's breakeven sits a point
past the sleeve's on either scale, and the ratio is 1.07 on both. At
k = 1 the gap is +0.064 of Sharpe with the band +0.005 to +0.134, at 2
it clears zero by 0.003, at 5 it holds it with the shipped arm ahead in
92%; the no-cost ranking holds at k = 1, and at k = 5, where the flat
charge had put the capped arm 0.001 ahead of the shipped one, the VIX
scale puts the shipped arm back ahead, by 0.0001 (1.5825 against
1.5824), which is to say they are the same arm at five basis points on
either scale. At the sale's own anchor of 17.5 every k is 14% more
cost and every breakeven 14% less; the ratios do not move.

**The cost moves to the loud months, but the shares a crash month
trades are traded before the crash.** Prediction 45 failed on four
clauses of six. The shipped arm's VIX unit correlates +0.83 with the
VIX the call was sold at, above even the vol charge's +0.75, and the
spike months pay 1.15 times the rest per k against 0.79 per flat bp,
their share of the total cost 11.5% against 8.1% (they are 10.1% of the
months); the top months by cost are no longer March 2008 and the chop
of 2013 to 2016 but December 2008, March 2009, April 2020, November
2008 and April 2009, the months after a crash, with VIX averaging 38
to 63 and the index back at the strike. The clauses that failed
are the size. March 2020 pays 0.0345 per k against 0.0161 per flat bp,
2.13 times where 2.5 to 3.5 was called for from a VIX that averaged
57.7: 98% of the month's turnover is in its first ten trading days, at
VIX 32 to 55, before the index was 20% under the strike and the delta
was zero, so the month's turnover-weighted VIX is 42.7 and not 58, and
at k = 5 March 2020 is -2.870, worse than -2.698 by 0.172, inside the
0.15 to 0.30 called for. The correlation with the month's own P&L is
+0.16 and not negative, and the std at k = 5 is 0.6289, under the flat
0.6306 and not over the no-cost 0.635: the loud months are the carry
months, the sale is at a high vol and the month is paid for it, so a
cost that scales with VIX takes most from the months the sleeve earns
most and the std falls faster than it did flat, where the cost took
from the chop months that earn their theta. Neither scale puts the cost
on the month that loses. The flat one lands on the months the index
crossed the strike and the VIX one on the months after the crash; March
2020, where the hedge stops trading on the 16th, pays at k = 1 what 2.1
flat bps would, and its 0.172 at k = 5 is 6% of the month.

**On two tickets the exchange rate is ten and the stock cost can pick
between hedges.** Prediction 47 held on every clause. Split, the spot
move's part of the shipped arm's trade is 0.0234 a month per bp, the
sold-at arm's turnover to a hundredth of a basis point, and the
re-mark's part is the 0.00083 the last section measured; added, the two
tickets are 0.0243 against 0.0239 netted, 0.00035 more, 0.42 of the
re-mark's part, which is the share of the re-mark's trade the spot
move's cancelled on the same day. So the extra a two-ticket desk pays
over sold-at is 0.00084, the re-mark stock itself to 1%, and the
exchange rate is 9.8 bps per hundredth of a vol point on two tickets
against 16.7 on one, 10.1 against 16.1 on the capped arm and 10.5
against 40.3 on sticky-plain, whose re-marks net the most. The shipped
arm's breakeven to sold-at on two tickets is 10.7 bps on the mean and
11.6 on the Sharpe, six points under the sleeve's own 16.6: on two
tickets there is a cost on the stock, between 11 and 17 bps, at which
the sleeve makes money and the sold-at hedge makes more of it, where on
one ticket there was none. The band on the gap clears zero at 1 bp
(+0.003 to +0.131) and holds it at 2 (-0.002), where on one ticket it
cleared at 2 by 0.002, and at 5 bps the shipped arm is ahead by +0.038
in 87% of draws; on two tickets at 20 bps the sold-at arm is the best
of five and sticky-plain the worst, the one-ticket ranking inverted.
The vol-point charge's 0.011, which the last section read as 10.9 bps
on the re-mark stock and 18.3 on the extra turnover, is 10.9 on two
tickets (10.8 on the measured extra) and 18.3 on one: both numbers were
right, and the ticket is what picks.

```
the held plain arm between 0.02 and 0.05 (threshold in shares per option); 0.02 and 0.05 are the last section's
                  re-marks  vol unit   flat     VIX    mean     std  Sharpe   worst  2020-03  March   months  breakeven
                  a month    cost     per bp  per k                                           marks  differ   on mean
sticky-plain        19.98    1.312   0.0237  0.0231   0.407  0.6503   2.166  -3.244   -3.244     20
  held 0.02          2.64    0.138   0.0236  0.0230   0.404  0.6497   2.155  -3.194   -3.194      3     238     0.070
  held 0.025         1.92    0.099   0.0236  0.0229   0.405  0.6549   2.143  -3.379   -3.379      1     238     0.108
  held 0.03          1.50    0.077   0.0236  0.0229   0.400  0.6608   2.096  -3.379   -3.379      1     238     0.070
  held 0.035         1.16    0.061   0.0236  0.0229   0.397  0.6622   2.078  -3.379   -3.379      1     238     0.048
  held 0.04          0.91    0.048   0.0235  0.0229   0.398  0.6649   2.073  -3.379   -3.379      1     238     0.073
  held 0.045         0.73    0.037   0.0235  0.0229   0.399  0.6586   2.100  -3.379   -3.379      1     238     0.133
  held 0.05          0.61    0.029   0.0235  0.0228   0.400  0.6396   2.169  -2.697   -2.697      0     238     0.206
the plain arm's March 2020 re-marks that moved the delta by over 0.01, against the mark of the day before:
  Mar 5 0.013 (to 37.4), Mar 9 0.019 (40.7), Mar 10 0.011 (39.0), Mar 12 0.019 (48.6), Mar 13 0.048 (39.3); sold at 33.4
```

**Between 0.02 and 0.05 the held plain arm keeps one March mark, and
that one is the worst March in the sleeve.** Prediction 48 failed on
two clauses of four. The March re-marks do not go from three to none
across the grid; they go from three at 0.02 to one at 0.025 and stay at
one through 0.045, and the one is March 9, where the index was 11%
under the strike, VIX 54, and the mark of 40.7 moved the delta by 0.048
from the held 33.4 (0.019 from the day before's 37.7, which is why the
plain arm's own moves do not show it as the largest). Held at 40.7 the
arm has more stock than the sold-at hedge on every day of the fall that
followed, 0.26 against 0.21 shares on the 10th and 0.12 against 0.07 on
the 11th, before the index went to 11% and then 20% under the strike,
and never takes the plain
arm's 48.6 on the 12th, so it is at -3.379, worse than the plain arm's
-3.244 and the 0.02 arm's -3.194, the same month at every threshold
from 0.025 to 0.045 because the same single mark is taken. The clause
that held is that the way to 0.05 is not monotone; what failed is where
the marks go (0.05, not 0.03 to 0.04) and the Sharpe, which is not
within 0.03 of the plain arm's 2.166 but falls to 2.096 at 0.03 and
2.073 at 0.04 on a std of 0.665, the highest of any arm in this family,
before it comes back to 2.169 at 0.05 on 0.640. The re-marks a month
fall monotonically, 2.64 to 0.61, and the breakeven to sold-at on the
mean does not, 0.070 at 0.02, 0.108 at 0.025, back to 0.048 at 0.035
and 0.206 at 0.05. The reading sharpens the last section's: the cap is
what makes March 2020 -2.70 and a threshold reaches it only where it has
stopped re-marking that month, and in between, a threshold that keeps
the first big mark of a crash and refuses the rest is the one hedge
that is worse than taking every mark.

```
shipped minus sold-at, no cost, 2,000 draws, seed 0 / seed 1
                     block 1 (plain)           block 2                   block 3                   block 6                   block 12
seed 0               [+0.001, +0.152] 95.0%    [+0.008, +0.143] 96.9%    [+0.008, +0.140] 97.5%    [+0.013, +0.147] 97.7%    [+0.012, +0.141] 97.4%
seed 1               [+0.002, +0.155] 95.3%    [+0.007, +0.142] 96.7%    [+0.009, +0.139] 97.5%    [+0.010, +0.146] 97.5%    [+0.012, +0.142] 97.8%
width, seed 0 / 1     0.1518 / 0.1526           0.1348 / 0.1355           0.1318 / 0.1298           0.1341 / 0.1358           0.1289 / 0.1302
  over nine seeds     0.1516 (sd 0.0019)        0.1345 (0.0030)           0.1309 (0.0024)           0.1356 (0.0020)           0.1301 (0.0015)
low over nine seeds   +0.0001 (sd 0.0013)       +0.0067 (0.0019)          +0.0087 (0.0013)          +0.0097 (0.0015)          +0.0109 (0.0013)
seeds of 9 with zero inside     4                   0                         0                         0                         0
eight-capped minus sold-at, width over nine seeds
                      0.1326 (0.0024)           0.1231 (0.0027)           0.1172 (0.0028)           0.1132 (0.0009)           0.0943 (0.0024)
shipped minus sticky-plain
                      0.3194 (0.0054)           0.3416 (0.0040)           0.3404 (0.0084)           0.3398 (0.0057)           0.3436 (0.0072)
```

**The second seed is the first to within what a seed moves it, and the
band's clearing zero is the block's.** Predictions 49 and 50 held on
every clause. On seed 1 the band on shipped minus sold-at is 0.1526
wide plain and 0.1355 at a block of two, within 0.0008 of seed 0's at
both and within 0.002 at every block, with the shipped arm ahead in
97.5% of draws at block 3 on both seeds; blocks 2 and 3 are 0.1355 and
0.1298 on seed 1, 0.1348 and 0.1318 on seed 0, and over nine seeds
0.1345 and 0.1309 with a standard deviation of 0.003 and 0.002, so the
0.0036 between them is one seed, where the 0.017 from the plain band to
block 2 is six to nine. The eight-capped widths fall with the block on
eight seeds of nine (seed 7 has block 6 over block 3 by 0.001) and on
the nine-seed mean, 0.1326, 0.1231, 0.1172, 0.1132, 0.0943, each step
at least the seed's standard deviation and the last eight times it. The low end of the shipped-minus-sold-at band is +0.0001
plain over nine seeds with a standard deviation of 0.0013, so four
seeds of nine have zero inside the plain band and five do not, and the
plain band's holding zero is a coin flip over seeds; at a block of two
the low is +0.0067 with a standard deviation
of 0.0019, three and a half seed-deviations from zero, and no seed of
nine at any block of two or more has zero inside. The lag-one reading
of the last section stands on the nine-seed means, 0.1516 at one and
0.1345 at two, and the block-3 width's 0.004 under block 2's is one
seed's standard deviation. The point for the number quoted since the
boundary section is that the 97% at block 3 is 97.1% over nine seeds
with a range of 96.6 to 97.5 (the plain 95% is 94.0 to 95.4), and that
whether the gap's band holds zero is decided by the block and not the
draw: with no block it is the draw.

What this does not establish. The VIX scale is one scale; a spread that
scales with VIX is the sale's rule carried over, not a measurement of
SPY's, and SPY's quoted spread in March 2020 widened by more than VIX
over 20 on the days the hedge was not trading and less on the days it
was; a tape of SPY's own spread by day would put the cost where it fell,
and this section's finding that 98% of March's turnover is in its first
ten days says the answer depends on those ten days' spreads and not the
month's. The two-ticket cost charges the re-mark's trade and the spot
move's as if they were executed apart on the same day; a desk that
re-marks at the open and re-hedges at the close pays two tickets, and
one that marks and hedges in one order pays one, and which one the
sleeve's desk is was not a question the tape can answer. The fine grid
on the held plain arm is between 0.02 and 0.05 in steps of 0.005, and
the one March mark is kept from 0.025 to 0.045 because its move is
0.048; a grid with 0.048 on it would have found the edge, and the
finding that the held arm is worst with one mark is one month on one
arm. The nine seeds are nine draws of the same 2,000 from the same 238
months; they size the draw's noise and not the tape's, and a band that
clears zero on every seed at a block of two is still a band on 238
months whose gap's months anti-correlate at lag one, which is why it
needs the block. Next: SPY's own spread by day, from the quotes, in
place of VIX over 20, so the stock is charged what it cost; the ticket
question put to the sale, since the sale and the first hedge are also
one order or two; and the held plain arm on a grid that steps through
0.048, with the day each threshold's last March mark is taken.
Seventeen seconds of compute.

## Things to notice when comparing to the market


- Market prices rarely match the model exactly. The model uses one flat
  historical volatility; the market prices each strike with its own implied
  volatility (the "smile/skew" - downside puts usually carry higher IV
  because crash insurance is in demand). Page 5 measures that gap in dollars
  per contract rather than leaving it as a remark.
- `lastPrice` on illiquid strikes can be hours old - check volume before
  concluding an option is mispriced.
- The closed form prices European exercise only; US single stock options are
  American-style, so deep in-the-money puts on dividend payers will show the
  largest model-vs-market gaps. `binomial.py` prices the American version.
