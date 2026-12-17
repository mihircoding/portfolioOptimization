# Results

Three write-ups, in three files, because they answer three different questions.

- **[notes/statarb.md](notes/statarb.md)** — do cointegrated equity pairs mean
  revert out of sample? Screen 4,950 pairs of the S&P 100, trade the 930 that
  pass, and measure what the screen predicted. Includes the control group, the
  screen's own size distortion, and the survivorship bias priced rather than
  admitted.
- **[notes/volcarry.md](notes/volcarry.md)** — what is an option worth, and
  what does the hedge that justifies the price actually earn? Black-Scholes
  from scratch, an arbitrage-free SSVI surface, and a delta-hedging study that
  sells a one-month ATM SPY call every month from 2007.
- **[notes/allocator.md](notes/allocator.md)** — mean-variance, shrinkage, risk
  parity, CVaR, a factor risk model and hierarchical risk parity, each tested
  out of sample. Equal weighting beats all of them.
- **This file** — the question that needs all three, and could not be asked
  while they were separate repositories.

Interview notes: [notes/interview-statarb.md](notes/interview-statarb.md),
[notes/interview-volcarry.md](notes/interview-volcarry.md),
[notes/interview-allocator.md](notes/interview-allocator.md).

---

## The optimizer finally gets something worth optimizing

Reproduce with: `python multi_strategy.py`

The standing result of notes/allocator.md is that equal weighting beats
mean-variance out of sample, at every estimation window tested, on five ETFs
and on fifty US large caps. That result has always had an obvious rejoinder:
of course it does, because those are **assets**, and a risk allocator exists to
combine **strategies**. When everything in the book is 85% correlated with the
market there is no risk to diversify away, so no weighting scheme can earn
anything by trying.

This repository now holds two strategies, and they arrived from the two
projects that merged into it.

| sleeve | what it is | ann. return | ann. vol | Sharpe | worst month |
|---|---|---|---|---|---|
| `statarb` | 930 cointegrated equity pairs, long one leg, short the other | −0.67% | 1.53% | **−0.44** | −1.17% |
| `volcarry` | sell a one-month ATM SPY call monthly, delta-hedge daily | +4.44% | 1.66% | **2.68** | −0.79% |

46 overlapping months, 2021-02 to 2024-11. Correlation between them: **+0.029**.
Diversification ratio **1.39**, against a ceiling of 1.41 for two sleeves. By
the textbook this is as good as a two-strategy book gets.

### 1. For the first time here, the optimizer wins

Walk-forward: estimate on a trailing 24 months, hold for one, repeat. 22
out-of-sample months.

| scheme | ann. return | ann. vol | Sharpe | weight on `statarb` |
|---|---|---|---|---|
| **max Sharpe** | 3.39% | 1.33% | **2.55** | **0%** |
| risk parity | 1.42% | 0.94% | 1.51 | 43% |
| inverse vol | 1.42% | 0.94% | 1.51 | 43% |
| equal weight | 1.33% | 0.89% | 1.50 | 50% |
| HRP | 1.52% | 1.02% | 1.49 | 37% |
| min variance | 1.51% | 1.02% | 1.48 | 37% |

Mean-variance beats equal weighting by more than a full unit of Sharpe, and
every risk-based method lands in a dead heat with 1/N. That is the opposite of
every table in notes/allocator.md.

### 2. It does not win for the reason the diversification argument predicts

The reason is not that it found a clever combination of two good things. It is
that **one of the sleeves does not make money, and only mean-variance can see
it.**

Risk parity, inverse volatility, HRP and min variance never read an expected
return — the whole appeal of that family is that it does not need one, because
expected returns are the hardest thing to estimate. `allocators()` gives all six
schemes the same `(mu, cov)` signature so that the four which throw `mu` away
do so visibly, and `test_the_risk_based_schemes_ignore_expected_returns_entirely`
pins it: multiply every expected return by ten and those four weights do not
move at all.

Then the trap closes. The sleeve that earns nothing is also the **quieter** one —
1.53% annualized volatility against 1.66%:

```
statarb      1.53% vol,  -0.67% return      <- lower risk AND lower return
volcarry     1.66% vol,  +4.59% return
```

So every return-agnostic method allocates *toward* it. Inverse volatility and
risk parity put 43% of the book into a strategy with a negative Sharpe; HRP and
min variance put 37%; equal weighting puts 50% by definition. Mean-variance puts
zero.

This is a real blind spot and not a contrived one. The pitch for risk parity is
that it avoids the estimation error in expected returns. The cost of that, which
nobody puts on the slide, is that it has no mechanism whatsoever for declining
to fund something broken — and a broken strategy usually looks *calm*, because
a strategy with no edge has no edge to be volatile about. Hierarchical risk
parity does not help: notes/allocator.md already found that its tree-clustering
step is worth about 1% of the volatility it predicts, and clustering two sleeves
is clustering nothing.

### 3. The test that says which regime you are in, before you choose

The two findings are not in conflict, and the thing that reconciles them is one
number. Mean-variance beats equal weighting when the difference in expected
return is **large relative to the error on estimating it**, and loses when it is
not, because then it is allocating on noise.

```
return gap        +5.12% a year  (+0.4263% a month)
standard error     0.0960% a month, on 46 months
t-statistic           4.44
```

A t-statistic of 4.44 on the return difference. The sleeves are not similar
assets whose means cannot be told apart; one of them is reliably better, and 46
months is enough to know it. In notes/allocator.md's five-ETF problem the same
statistic is under 1 — which is why the optimizer loses there and wins here.

That is the useful version of the result, and it is computable **before**
picking an allocator rather than after. "Optimizers don't work" and "optimizers
work" are both wrong. The question is whether your assets differ by more than
your sample can resolve, and `return_gap_tstat()` answers it in one line.

### 4. What the overlap window leaves out, which is the check that matters

`statarb` only exists from 2021, so the two sleeves overlap over 2021-2024 —
and 2021-2024 contains no 2008 and no March 2020. Short volatility is a strategy
whose entire risk lives in months like those. The window was chosen by the other
sleeve's start date, which is a selection effect even though nobody selected it.

| `volcarry` over | months | ann. return | ann. vol | Sharpe | worst month |
|---|---|---|---|---|---|
| its full history | 215 | 4.71% | 2.21% | 2.13 | −2.70% |
| the overlap only | 46 | 4.44% | 1.66% | **2.68** | −0.79% |

Worst months excluded: 2020-03 (−2.70%), 2008-09 (−1.98%), 2008-11 (−1.51%).
The window inflates the sleeve's Sharpe by **+0.55**.

The important part is *where* the inflation is. The annualized return is almost
unchanged — 4.44% against 4.71% — and all of the difference is in volatility,
1.66% against 2.21%. So the quantity mean-variance actually acted on, the
**return gap**, is not a window artifact; what the window flattered is the risk.
The allocation conclusion survives. The 2.55 Sharpe does not, and the honest
number for the combined book is lower.

### 5. And it holds at every estimation window

A single lookback is a single draw, so the same move notes/allocator.md makes
for its own headline:

| lookback | OOS months | equal weight | inverse vol | risk parity | HRP | min variance | max Sharpe |
|---|---|---|---|---|---|---|---|
| 12m | 34 | 1.14 | 1.16 | 1.16 | 1.14 | 1.01 | **1.93** |
| 18m | 28 | 1.35 | 1.46 | 1.46 | 1.53 | 1.56 | **2.25** |
| 24m | 22 | 1.50 | 1.51 | 1.51 | 1.49 | 1.48 | **2.55** |
| 30m | 16 | 1.67 | 1.65 | 1.65 | 1.60 | 1.61 | **1.79** |

Max Sharpe wins at all four. The margin collapses at 30 months, where only 16
out-of-sample months are left and the comparison is close to meaningless — which
is the right place for it to collapse.

### 6. The cost the two sleeves were not matched on

Reproduce with: `python multi_strategy.py` (section 7)

Every version of this study until now carried a caveat that it could not
price: `statarb` pays bid-ask on every share it trades, while `volcarry`
charged its delta-hedging in basis points and then **sold the option itself at
the mid**. Nobody sells at the mid. So the gap between the sleeves was
measured with one of them paying its spreads and the other not, and the honest
sentence in that section said it was overstated "by an unmeasured amount". This
measures it — and every number in sections 1 to 5 above is now quoted with the
charge applied, so the 0.00 row below is what those sections used to say.

`option_spread_vol_pts` charges half the option's bid-ask on the monthly sale,
quoted in **vol points** because that is how an options market's width is
quoted and compared. The option is sold at the bid and hedged at the mid, which
is what a desk actually does — it crosses the spread to get the position on and
then marks and hedges on its own mid — and `delta_hedge` already took those two
volatilities as separate arguments, so it is one line.

The default is 0.10 vol points, and the arithmetic behind it is checkable
rather than asserted: one-month ATM vega is about `S·√(T/2π)`, which at SPY 580
and 21 trading days is **$0.67 per vol point** (the test suite verifies that
number against the pricer). SPY's front-month ATM market is a penny or two
wide, so a cent of half-spread is roughly 0.02 vol points. 0.10 is therefore
deliberately two to five times a calm day's quoted width, because this sleeve
trades every month from 2007 and option markets in October 2008 and March 2020
were not a penny wide.

The useful question is not what the spread really was — nobody has an
eighteen-year history of SPY option quotes to settle it — but **how large it
would have to be to change the answer.** That converts an unmeasured hole into
a bounded one, which is the most a study can do with a number it cannot
observe:

| half-spread (vol pts) | volcarry return | volcarry Sharpe | gap t-stat | max Sharpe | 1/N | weight on statarb: MV | IV |
|---|---|---|---|---|---|---|---|
| 0.00 (mid) | 4.59% | 2.77 | 4.57 | **2.64** | 1.57 | 0% | 43% |
| **0.10 (shipped)** | **4.46%** | **2.68** | **4.45** | **2.54** | 1.49 | 0% | 43% |
| 0.25 | 4.25% | 2.56 | 4.27 | **2.38** | 1.38 | 0% | 43% |
| 0.50 | 3.90% | 2.35 | 3.97 | **2.12** | 1.18 | 0% | 43% |
| 1.00 | 3.21% | 1.93 | 3.37 | **1.60** | 0.79 | 0% | 43% |
| 2.00 | 1.83% | 1.10 | 2.17 | −0.01 | 0.01 | 23% | 43% |
| 4.00 | −0.93% | −0.56 | −0.22 | −0.16 | −1.55 | 91% | 43% |
| 8.00 | −6.46% | −3.89 | −5.01 | −0.48 | −4.66 | 100% | 43% |

**At the realistic charge the caveat was worth 0.14% of annual return and 0.08
of Sharpe.** The return gap goes from 5.27% to 5.13%, its t-statistic from 4.57
to 4.45, the combined book's out-of-sample Sharpe from 2.64 to 2.54, and the
ranking of all six schemes is unchanged. Mean-variance still beats equal
weighting by more than a unit of Sharpe. Since the correction is small and
points the right way, the charge is now the default rather than a sensitivity,
which is why the tables above moved too. Section 7 then makes that default
proportional to the level of volatility, which moves them again by about a
hundredth of a Sharpe; the rows in this table are deliberately left on a
constant spread, because "how wide would it have to be" is a question about the
level and sweeping a proportional spread would answer two at once.

The gap stays significant out to a half-spread of **2.00 vol points — about
twenty times SPY's front-month market** — and mean-variance keeps zero weight
on the stat-arb sleeve all the way to that point. So the objection is real,
correctly stated, and bounded at roughly 20x. That is a better answer than
either pretending the cost away or quietly removing the caveat.

Two things in that table are worth more than the headline.

**The correlation and the diversification ratio do not move at all** — 0.029
and 1.393 at every row. A monthly half-spread is very nearly a constant drag,
so it shifts a mean and leaves the covariance alone. That is the mechanical
reason a cost correction cannot reorder the risk-based allocators against each
other: it only moves the input that mean-variance is the one to read. There is
a test on each half of that.

**And the last column is section 2's finding, harder.** Inverse volatility
holds 43% of the book in the stat-arb sleeve at *every* spread — including the
rows where the other sleeve has stopped making money altogether, and the row
where it loses 6.5% a year. It is not reacting slowly to the deterioration; it
is not reacting. Section 2 established that by multiplying expected returns by
ten and watching the weights not move, which is a synthetic test. This is the
same blind spot shown on a change that actually happened to the book, and it
is a sharper way to say it: a method that never reads a return cannot notice
that something it funds has stopped working, however far it falls.

### 7. And the spread is not the same width every month

Reproduce with: `python multi_strategy.py` (section 8)

Section 6 bounded how **wide** the option spread is. It left the objection's
sharper half standing, in the words the caveat list used: *the spread is a
constant, and a real one widens in exactly the months this sleeve is most
exposed.* That is the uncomfortable version, because it says the cost and the
risk arrive together, and no sweep over constants can see it.

The mechanism is worth a sentence, because it is the reason a constant is wrong
rather than just obviously wrong. A maker's bid-ask covers the risk of being
wrong about fair value, and fair value for an option **is** a volatility. So
the width scales with the level of volatility — which is the same statement as
"spreads widen in a crisis", said in units a reader can check. One line in the
sleeve: charge `0.10 × VIX / 17.5` instead of `0.10`. That is 0.10 vol points
at VIX 17.5, 0.07 in 2017 and 0.39 in March 2020. 17.5 is VIX's long-run median
to the nearest half point, picked because it is round and because it makes the
proportional model agree with the constant one on a typical month instead of
repricing everything at once. It is a normalisation, not a fit; the ratio is
what does the work.

| spread charged | avg half-spread | volcarry return | Sharpe | gap t-stat | weight on statarb: MV |
|---|---|---|---|---|---|
| mid (none) | 0.0000 | 4.59% | 2.77 | 4.57 | 0% |
| constant | 0.1000 | 4.46% | 2.68 | 4.45 | 0% |
| **proportional to VIX** | **0.1144** | **4.44%** | **2.68** | **4.44** | **0%** |
| constant, level-matched | 0.1144 | 4.44% | 2.67 | 4.43 | 0% |

The fourth row is the control, and it is the row that makes the section an
answer rather than a demonstration. A cost that moves with the market has a
**level** and a **co-movement**, and conflating them is how a small effect gets
written up as a large one. So: a *constant* spread set to the proportional
series' own realized average — same average cost, none of the timing. It lands
on 4.44% and a t-stat of 4.43 against the proportional model's 4.44%, 4.44. **So
essentially all of the difference is the average width, and the timing is worth
about 0.01 of a t-statistic.**

Which raises the obvious question of why, and the answer is the one table here
that is better than the headline:

| months | avg VIX | premium sold | half-spread | cost / premium, proportional | cost / premium, constant |
|---|---|---|---|---|---|
| 72 | 13.0 | 1.49 | 0.074 | **0.57%** | 0.79% |
| 71 | 17.8 | 2.03 | 0.101 | **0.57%** | 0.57% |
| 72 | 29.3 | 3.35 | 0.167 | **0.57%** | 0.37% |

Per $100 of underlying, months sorted into terciles by the VIX they sold at.

The proportional column is **flat to four decimal places**, and that is the
whole result. An at-the-money option's premium is about `0.4·S·σ·√T` and its
vega is the same quantity without the σ, so the spread costs vega times the
width, the premium is vega times σ, and a width proportional to σ makes the
ratio σ-free. The sleeve pays 0.57% of what it sold in every regime there is.
There is a test on that identity rather than on the figure.

And the flip side, which is the part that reframes the objection: **the constant
spread is the regime-dependent one.** 0.79% of premium in the calm third,
0.37% in the loud third. It overcharges quiet months and undercharges exactly
the months the sleeve has the most premium at risk in — the opposite of what the
caveat worried about, and the reason the caveat was pointing at the right thing
for not quite the right reason.

**The contrast with the market-simulation repo is the part worth being able to
say out loud.** The same question — what happens when a cost moves with
volatility — was asked there of an order book's depth, and came out the other
way: 81% of the extra cost was the co-movement rather than the level, because a
moving-average crossover trades a fixed number of shares and meets a book that
thins when it happens to be trading. Here the exposure moves with the same
variable the cost does, and they cancel. One sentence covers both: **a cost's
co-movement with volatility bites you only to the extent your position size
does not co-move with it too.** That generalises further than either project —
it is why a fixed-notional trend follower and a short-vol book have opposite
sensitivities to the same liquidity fact.

What this still does not settle:

- **The exponent is 1, and not measured.** Spread proportional to vol is what
  the risk argument predicts and what the quoted-width literature reports; it
  is not fitted to an option-quote history, because this project does not have
  one. A harder exponent would make loud months worse than linearly, and the
  constant-vs-proportional control above suggests that would still mostly show
  up as a change in the average.
- **VIX is the proxy for the width, and also for the price.** The option is
  sold at VIX and the spread is a fraction of VIX, so one series carries both
  jobs. Real quoted widths are not a clean function of the index level —
  they gap on event days in a way a smooth ratio cannot produce.
- **Nothing here widens the hedge's spread.** `cost_bps` on the share hedge is
  still a constant, and equity spreads widen with volatility for the same
  reason option spreads do. That is the next version of this section, and it
  is the one place the two repositories' corrections would actually meet.

### 8. A third sleeve, so that "allocation" is more than one number

Reproduce with: `python -m sleeves.xsmom.momentum`, then `python multi_strategy.py`

Every section above has been criticised in its own caveats for the same thing:
two sleeves is not a portfolio. With two, every allocator chooses one number,
the covariance matrix has one off-diagonal entry, and the difference between
risk parity and inverse volatility is nearly definitional. Including HRP at all
was fair game — a clustering algorithm with two things to cluster is not
clustering.

`sleeves/xsmom/` is the cheapest third stream this repository could build.
Cross-sectional momentum, Jegadeesh-Titman 12-1: rank every name on its return
from twelve months ago to one month ago, long the top fifth, short the bottom
fifth, equal weight inside each leg, one dollar against one dollar, rebalanced
monthly. Costs are the same `src/costs.py` bookkeeping as everywhere else —
drifted book, 10 bps a side — and momentum turns over 53% of the book a month,
so that is a third of the gross return. The universe is the same 102 names the
pairs scan screens, which is deliberate and is the point of the section.

**On its own, over 2014-02 to 2025-12 (143 months), it earns almost nothing.**

| | ann. return | ann. vol | Sharpe | worst month | turnover / month | beta to the universe |
|---|---|---|---|---|---|---|
| plain, gross | +2.57% | 15.89% | 0.16 | −18.87% | 52.6% | −0.30 |
| **plain, net** | **+1.30%** | **15.89%** | **0.08** | **−18.95%** | 52.6% | −0.30 |
| sector-neutral, net | +1.12% | 11.10% | 0.10 | −9.08% | 53.9% | −0.11 |

That is the known fact about momentum in mega-caps and it is worth stating
rather than tuning around: the anomaly lives in small and mid caps, and on a
hundred of the largest names a twelve-month signal is one bet a year. By
calendar year the sleeve goes +2, +12, −13, +10, +14, −10, +13, −15, +10, −15,
+12, −4 percent. The sign flips nine times in eleven steps.

Its three worst months are the check that it is the real thing:

| month | xsmom | universe, that month | universe, prior 3 months |
|---|---|---|---|
| 2023-01 | −19.0% | +6.5% | +13.2% |
| 2020-11 | −13.8% | +14.3% | +2.6% |
| 2021-02 | −11.3% | +4.7% | +17.3% |

Every one is a rally. Momentum does not lose in a crash; it loses in the month
the crash reverses, because by then the short leg is full of whatever fell
hardest, which is whatever bounces hardest. Daniel and Moskowitz call it a
momentum crash, it is the one risk the strategy is famous for, and the sleeve
built here has the scar in the same place. November 2020 is the vaccine
announcement; January 2023 is the junk rally after 2022.

A word on the universe, because it cuts an unusual way here. These are the
S&P 100 constituents as of 2025, so every name survived to the end of the
sample — survivorship bias. For a long-only strategy that flatters the result.
For a momentum short leg it does the opposite: the leg is a bet that last
year's losers keep losing, and in a universe where every loser recovered enough
to still be in the index a decade later, that bet is fighting the sample. The
figure above is more likely an understatement than an overstatement. It is
still a caveat.

**On the overlap, 2021-02 to 2024-11, 46 months:**

| sleeve | ann. return | ann. vol | Sharpe | corr. w/ statarb | corr. w/ volcarry |
|---|---|---|---|---|---|
| `statarb` | −0.67% | 1.53% | −0.44 | | +0.029 |
| `volcarry` | +4.44% | 1.66% | 2.68 | +0.029 | |
| `xsmom` | −2.98% | 18.36% | −0.16 | **−0.461** | −0.146 |

**−0.46 against statarb is the number to notice.** The pairs book is long the
lagging leg of a pair and short the leading leg; momentum is long the leaders
and short the laggards. On one universe they are opposite sides of the same
trade — a bet on relative performance, with the sign flipped — and the
correlation says how far that goes: a fifth of the stat-arb sleeve's
variance is explainable as a short-momentum position (r² = 0.21 — this
paragraph first said "nearly half", which was the correlation read as a share;
section 9 has the regression). That is a fact about the pairs sleeve that
nothing in notes/statarb.md could have shown, because that file never had a
momentum series to regress against.

Diversification ratio, which is where the vol mismatch starts to matter:

| weights | two sleeves | three sleeves |
|---|---|---|
| equal | 1.39 | **1.23** |
| inverse volatility | | **2.21** |

Equal weight gets *worse* with the third sleeve. The sleeve is ten times as
volatile as the other two, so 1/N is not a third each — it is the momentum
sleeve with a small hedge attached. Size by risk instead and the ratio goes to
2.21, which is past the √3 = 1.73 that three *uncorrelated* sleeves could ever
reach. Only negative correlation gets a book over that line, and the −0.46 is
what gets it there.

**Allocated out of sample — the same 24-month walk-forward as section 1, 22
months traded, three columns:**

| scheme | ann. return | ann. vol | Sharpe | Sharpe, 2 sleeves | w statarb | w volcarry | w xsmom |
|---|---|---|---|---|---|---|---|
| max Sharpe | 3.24% | 1.29% | **2.52** | 2.55 | 2% | 98% | 0.3% |
| inverse vol | 1.63% | 1.02% | 1.60 | 1.51 | 42% | 55% | 3.4% |
| HRP | 1.54% | 1.02% | 1.50 | 1.49 | 37% | 63% | 0.3% |
| risk parity | 1.46% | 1.05% | 1.39 | 1.51 | 46% | 50% | 3.9% |
| min variance | 1.40% | 1.06% | 1.32 | 1.48 | 40% | 58% | 1.6% |
| equal weight | 3.20% | 4.64% | **0.69** | 1.50 | 33% | 33% | 33.3% |

Three things in that table.

**Equal weight loses, cleanly, for the first time in this repository.** 1.50
to 0.69, with the volatility going from 0.89% to 4.64%. Every earlier table
here said 1/N beats the optimizer, and every one of them was a table of things
at similar scale — five ETFs, fifty stocks, two sleeves under 2% vol. Hand it
one stream ten times the size of the others and it is not diversified, it is
concentrated. Inverse volatility, which is exactly 1/N after scaling, holds
3.4% in the sleeve and is back to 1.60. So the standing result survives, with
its missing condition now written down: equal weighting beats optimization
among things of comparable risk, and the moment they are not, "equal" has to
mean equal risk rather than equal dollars.

**HRP finally has something to cluster, and look at what it does with it.**
0.3% in momentum, against risk parity's 3.9%. The tree puts momentum in a
cluster of its own, which is right — it is the one sleeve negatively
correlated with the others. Then recursive bisection splits capital between
the two clusters by inverse cluster variance *alone*. The correlation that
built the tree is not used at the step that sizes the branches, so the hedge
the −0.46 offers is never taken. Risk parity reads the whole matrix and takes
it; HRP reads it, orders by it, and then forgets it. That is the method's
known blind spot (`src/hrp.py` says as much about the split rule), and this is
the first panel in the repository where it had anything to be blind to.

**Mean-variance puts 0.3% in it, for the same reason it puts 2% in statarb.**
The sleeve does not make money, and that is the one thing mean-variance can
see and the risk-based four cannot. A sleeve with no return cannot diversify a
return. It can only diversify risk, and the risk-based four all land on the
same answer for how much of it to take for that: a few percent. Which is why
the headline from section 1 does not move — 2.55 to 2.52 — and why, honestly,
the third sleeve changed the *allocation* result less than it changed what the
repository knows about its other two sleeves.

What this does not settle:

- **It is still not a portfolio.** Three sleeves where two of them earn
  nothing is a volatility sleeve with two hedges on. The interesting version
  of this study needs sleeves that *all* make money, so the allocator has to
  trade off returns against each other rather than just decline to fund the
  broken ones.
- **22 months, still.** The overlap is set by the stat-arb sleeve's start date
  and a third sleeve with 143 months of history does nothing to extend it.
- **The momentum sleeve is the textbook version and nothing more.** No
  volatility scaling, no skip of the crash months, no dynamic weighting of
  the two legs — all of which are documented fixes for exactly the crash
  pattern above. They were left out so the sleeve measures the anomaly and not
  the engineering on top of it.

### 9. The −0.46 in return units

Reproduce with: `python multi_strategy.py` (section 10 of the printout)

Section 8 found a −0.46 correlation between the stat-arb and momentum sleeves
and said nearly half of the stat-arb variance was a short-momentum position.
That sentence read a correlation as a variance share, and they are not the
same number. The share of one series' variance that another explains is the
correlation *squared*: −0.46 is 21%, a fifth and not a half. The sentence in
section 8 is corrected rather than deleted, and this section is the
regression that should have been there in the first place, so the claim has a
standard error attached to it.

Everything below is OLS on the 46-month overlap, monthly and non-overlapping,
classical standard errors. "Hedged" is the sleeve minus its beta times the
factor — what a desk that neutralized the exposure would have been left with.

**Stat-arb on momentum.**

| | beta | t | alpha / yr | t | R² | Sharpe | hedged Sharpe |
|---|---|---|---|---|---|---|---|
| statarb on xsmom | −0.038 | −3.4 | −0.79% | −1.1 | 0.21 | −0.44 | −0.58 |

The beta is four cents: a dollar of stat-arb carries four cents short of the
momentum book. That sounds like nothing until it is set against a sleeve
running at 1.5% volatility, where four cents of an 18%-vol factor is a fifth of
everything that moves. The t-statistic of −3.4 says the tilt is real on 46
months, which was the one part of section 8 that was right.

**Hedging it would have made the sleeve worse, not better.** Volatility drops
from 1.53% to 1.36%, which is what removing a fifth of the variance should do,
and the Sharpe goes from −0.44 to −0.58. The sleeve was earning money from the
tilt. Over 2021–24 momentum lost 3% a year on these names, and a book that was
short it collected about 0.11% a year for the privilege — small, but the
stat-arb sleeve's whole return over the window is −0.67% a year, so the tilt
was the least bad thing in it. Take it out and what is left is a cleaner
series with less return. That is the general lesson about hedging a factor
exposure: it only helps if the factor was pure noise to you. If you were being
paid for it, however accidentally, the hedge costs exactly what it was paying.

**Market beta of all three, on the equal-weight universe.** Every sleeve is
market-neutral on paper — a dollar long against a dollar short, or an option
delta-hedged every day. This is the check that the paper is right. The factor
is the equal-weight average of the 102 names rather than SPY, because the
books cannot hold anything outside those names and a beta to an index with
400 other stocks in it would mix "is the book neutral" with "do these names
track the index".

| sleeve | beta | t | alpha / yr | t | R² | Sharpe | market-hedged |
|---|---|---|---|---|---|---|---|
| statarb | +0.029 | +2.1 | −1.14% | −1.4 | 0.09 | −0.44 | −0.78 |
| volcarry | +0.034 | +2.3 | +3.90% | +4.6 | 0.11 | +2.68 | +2.49 |
| xsmom | **−0.473** | −3.0 | +4.59% | +0.5 | 0.17 | −0.16 | +0.27 |

Two of the three are what the paper says. The volatility sleeve's beta of
0.03 is the short call being short the market on the way down whatever the
delta said at the open — and its alpha is 3.9% a year at a t of 4.6, which is
the variance risk premium surviving a market factor. The stat-arb beta of 0.03
is small and, as the next table shows, is not really its own.

**The momentum book is dollar-neutral and half a dollar short the market.**
A beta of −0.47 with a t of −3.0, on a book built to be a dollar long against
a dollar short. This is the known thing about momentum and it is worth being
able to explain: the signal ranks on trailing returns, so after a drawdown the
short leg fills with the names that fell hardest, which are the high-beta
names, and the long leg fills with whatever held up, which are the low-beta
names. Dollar-neutral then means beta-negative, and the size of it moves with
the cycle (Grundy and Martin 2001 is the reference). On 2021–24, a window the
market spent mostly going up, that is where the sleeve's −3% a year went:
hedge the market out and the Sharpe goes from −0.16 to +0.27. Which is also
the mechanical content of section 8's "momentum crash" table — the three
worst months were all rallies, and a book half a dollar short the market
loses in a rally by construction.

**Both factors at once.**

| sleeve | β market | t | β xsmom | t | alpha / yr | t | R² |
|---|---|---|---|---|---|---|---|
| statarb | +0.013 | +0.9 | −0.034 | −2.7 | −0.98% | −1.3 | 0.23 |
| volcarry | +0.033 | +2.1 | −0.001 | −0.1 | +3.90% | +4.6 | 0.11 |

The stat-arb sleeve's market beta goes from 0.029 (t 2.1) to 0.013 (t 0.9)
once momentum is in the regression. Its market exposure was never its own: it
was short a book that was short the market, which nets to a small long. The
volatility sleeve has no momentum exposure at all (t −0.1) and keeps its market
beta, so the two sleeves' small positive betas have different causes even
though they are the same size — one is a hedge-timing residual, the other is
a factor exposure once removed.

What this changes in the earlier sections: the correlation in section 8 was
real and the inference drawn from it was overstated by a factor of two and a
half. The allocator tables are unaffected — they read the covariance matrix,
and the covariance matrix was always right about the size of the comovement.
What was wrong was the sentence describing it. And the "what this does not
settle" list in section 8 gets one more entry, because it is now measurable:
the momentum sleeve as built has a market beta of −0.47, and a desk would
beta-hedge it before allocating to it, which would change the panel the
allocators see. Section 10 runs that.

### 10. Beta-hedge the momentum sleeve before it goes in

Reproduce with: `python multi_strategy.py` (section 11 of the printout)

Section 9 ended on a measurable question. The momentum book as built carries
a market beta of −0.47, a desk would hedge that before allocating to the
sleeve, and the hedge changes the panel every allocator above has been
looking at. This section runs it.

**The hedge has to be out of sample, and that rules out the −0.47.** It is a
full-window number: fitted on the same 46 months it would then be used to
hedge, which is the look-ahead the walk-forward in section 1 was built to
avoid. What a desk has at the start of a month is the beta the trailing
window said last month. So the hedge ratio here is a 36-month OLS beta on
the sleeve's own prior history, re-estimated every month, shifted one month
so nothing it uses is a return it is about to be applied to. The momentum
sleeve runs from 2014, so the first full window closes in early 2017 and a
ratio exists for every month of the overlap. `trailing_beta` is the
function, and the test that matters is the one that changes the last month
of the data and checks no earlier beta moves.

| | |
|---|---|
| full-window beta, section 9 | −0.47 (t −3.0) |
| trailing 36-month beta, mean over the overlap | −0.40 |
| range | −0.24 to −0.67 |
| at the start of the window / at the end | −0.24 / −0.51 |
| months with a negative hedge ratio | 46 of 46 |

The ratio a desk could have run was never the one the regression reports.
It starts at half the full-window figure and ends above it, and the only
thing stable about it is the sign — negative in every one of the 46 months,
which is the Grundy–Martin mechanism from section 9 showing up as a fact
about the path rather than an average. Hedging with −0.47 throughout would
have been a backtest hedging with a number it did not have yet.

**What the hedge does to the sleeve.**

| | ret / yr | vol | Sharpe | worst month |
|---|---|---|---|---|
| own history, 2017-02 to 2025-12, raw | +1.85% | 16.96% | +0.11 | −18.95% |
| same, hedged | **+6.64%** | 16.73% | **+0.40** | −16.63% |
| overlap, 46 months, raw | −2.98% | 18.36% | −0.16 | −18.95% |
| overlap, hedged | **+3.85%** | 17.52% | **+0.22** | −16.63% |

The return moves and the volatility does not, which is what hedging a factor
that *lost* money over the window should do: the sleeve was short a market
that went up, the short was costing it about 7% a year, and taking the short
out gives that back without taking much variance with it (the market
explained 17% of the sleeve's variance, so the vol can only fall by about
that much in the limit). On the overlap the sleeve goes from a losing
strategy to one with a Sharpe of 0.22, which is roughly what the literature
says mega-cap momentum earns net of costs — nothing to run a book on, but
not the negative number the allocators have been shown since section 8.

**The hedge is a trailing indicator, and the worst months show it.** The
beta measured on the hedged sleeve after the fact is −0.09, not zero. A
36-month window lags a beta that moves with the cycle, and it lags most
exactly when it matters: the ratio going into the sleeve's three worst
months was −0.36 (January 2023), −0.05 (November 2020) and −0.24 (February
2021). The November 2020 hedge was a twentieth of the full-window figure,
because the window ending October 2020 was mostly a bull market in which
the book's short leg was not yet full of high-beta names. The beta the
sleeve has in a crash reversal is built *during* the drawdown that precedes
it, and a trailing window cannot see a drawdown that has just started. The
worst month improves from −18.95% to −16.63%, which is the hedge helping
with a ratio a quarter of the size it should have been.

**What it does to the correlation matrix.** Stat-arb against momentum goes
from −0.46 to −0.39 once momentum is hedged, and volatility-carry against
momentum from −0.15 to −0.08. A sixth of the comovement between the pairs
book and the momentum book was the two of them sharing a market exposure
with opposite signs, not the relative-performance bet the write-up
describes. The rest of it — the −0.39 — is that bet, and it survives.

**And what it does to the allocators, which is the question.** Same 22
months, same 24-month window, the only change is the third column of the
panel.

| scheme | Sharpe, raw | hedged | vol, raw | hedged | weight on xsmom, raw | hedged |
|---|---|---|---|---|---|---|
| equal weight | +0.69 | **+1.30** | 4.64% | 5.05% | 0.33 | 0.33 |
| inverse vol | +1.60 | +1.90 | 1.02% | 1.06% | 0.03 | 0.04 |
| risk parity | +1.39 | +1.72 | 1.05% | 1.10% | 0.04 | 0.04 |
| HRP | +1.50 | +1.54 | 1.02% | 1.02% | 0.00 | 0.00 |
| min variance | +1.32 | +1.45 | 1.06% | 1.05% | 0.02 | 0.01 |
| max Sharpe | +2.52 | +2.58 | 1.29% | 1.27% | 0.00 | 0.01 |

Equal weight gains 0.6 of Sharpe and nobody else gains more than 0.3, and
the reason is the weight column: equal weight is the only scheme holding a
third of the momentum sleeve, so it is the only scheme whose P&L the hedge
can move much. The risk-based four hold 0–4% of it, because a 17%-vol
stream next to two 1.5%-vol streams gets a 17-to-1 haircut whatever its
return is, and their improvement is that small position earning +4% instead
of −3%. Max Sharpe does not move at all — 0.3% of the book before, 0.6%
after — and that is the finding. Mean-variance was already ignoring the
momentum sleeve, and it goes on ignoring it once hedged, because a
0.22-Sharpe sleeve does not earn a seat next to a 2.7-Sharpe sleeve at any
weight the covariance can justify. Hedging turned the sleeve from "loses
money" into "earns a little", and a little is not enough.

So the section 1 story is intact. The optimizer wins here because it reads
returns and the risk-based schemes do not, and the hedge, which changed the
returns of the sleeve the optimizer was already not holding, changed the
risk-based schemes more than it changed the optimizer. Equal weight is the
allocator the hedge rescued, from 0.69 to 1.30, and it is still last among
the six.

Two things this does not charge for. A desk short-hedging with index futures
pays financing on the short and a roll every quarter, which the hedged series
does not; and the hedge instrument here is the equal-weight average of the
102 names, which is not tradable — a real hedge would be an index future
whose beta to this basket is not one, so the residual beta of −0.09 would be
larger in practice.

### 11. Lever every sleeve to the same risk, and 1/N wins

Reproduce with: `python multi_strategy.py` (section 12 of the printout)

The last unticked item on the list below. The sleeves run at 1.6%, 1.5% and
17% volatility, and section 8 showed what that does to the one allocator that
does not read a covariance: equal weight was a momentum book with two small
positions attached, and it lost by 0.8 of Sharpe for that reason alone. Every
multi-strategy desk sizes its sleeves to a risk budget before any allocator
sees them. So this does that, with the same discipline as the hedge in
section 10: each sleeve is scaled month by month to a **10% annualized vol
target** using a trailing estimate, shifted one month, so nothing in the
scale factor has seen the return it multiplies. `trailing_vol` and
`vol_targeted` are the functions; the test that matters changes the last
month of the data and checks no earlier leverage moves.

The estimate is a 36-month window on the two sleeves that only exist
monthly, which both have history back before the overlap. The pairs book
does not — it starts in January 2021, and a 36-month window on its monthly
returns would close in 2024 and leave nothing to allocate. It has 1,250 daily
returns, though, and 63 of them pin a vol down better than 36 monthly ones
do, so `statarb_trailing_vol` reads the sleeve's daily equity curve and
stamps each month with the estimate at the close of the month before. That
window fills in April 2021, so the panel is three months shorter than
section 10's at the start: 43 months, 19 of them traded. The momentum sleeve
goes in already beta-hedged, because that is where section 10 left it.

**What the rule asks for, and what it does to each sleeve on its own.**

| sleeve | vol, raw | scaled | Sharpe, raw | scaled | worst month, raw | scaled | leverage, mean | range |
|---|---|---|---|---|---|---|---|---|
| statarb | 1.57% | 8.77% | −0.53 | −0.56 | −1.17% | −7.06% | 5.7× | 3.2× to **16.2×** |
| volcarry | 1.50% | 7.91% | **+2.56** | **+2.26** | −0.79% | −6.36% | 4.9× | 3.5× to 8.0× |
| xsmom | 17.00% | 9.54% | +0.43 | +0.40 | −16.63% | −9.67% | 0.6× | 0.5× to 0.6× |

Two things in that table before the allocators see it.

The first is that the rule asks the pairs book for 16× in its quietest month.
Nobody runs a pairs book at 16×, and the realized vol lands at 8.8% rather
than 10% because the months the rule levers hardest are not the months that
turn out loud. The leverage going into the sleeve's worst scaled month
(October 2021) was 7.7×, against 4.7× going into its worst raw month: the
scaled worst month is not the raw one, it is the one the rule walked into
with the most leverage on.

The second is that **vol-targeting costs the best sleeve 0.3 of Sharpe**, on
the overlap (2.56 to 2.26) and on its own history since 2010 (2.45 to 2.14).
Volatility-managed portfolios are supposed to help — the Moreira–Muir result
is that scaling the market by inverse trailing variance raises its Sharpe,
because vol clusters and return does not. A short-volatility sleeve is the
case where that logic runs backwards. Its trailing vol is highest right after
a crash, which is when the premium it sells is richest, and lowest after
three quiet years, which is when the premium is thinnest and the next spike
is nearest. The rule de-levers into the good months and levers into the bad
ones, and the worst month in the sample says so. The July 2024 trade sold a
call at a VIX of 12 on the first of the month and hedged it through a VIX of
18 three weeks later, and the ratio going into it was **8.0×, the maximum the
rule reached in 43 months**, because the 36-month window ending June 2024
held nothing but quiet. The next trade, sold at 18.6 on August 1 — the
session before the August 5 spike — broke even: that premium was priced for
what came. The July one was not, and the rule had the sleeve at its largest
exactly there. A vol forecast that is most confident after the quietest
three years is most confident when it is about to be most wrong.

**And what it does to the allocators.** Same 19 months, same 24-month
estimation window, raw sleeves against levered. The third column caps every
sleeve at 5× — a prime broker has a view on 16× — and the cap binds in 56% of
the pairs book's months and 47% of the vol sleeve's.

| scheme | Sharpe, raw | levered | capped 5× | vol, raw | levered | weight on statarb / volcarry / xsmom, levered |
|---|---|---|---|---|---|---|
| equal weight | +1.78 | **+2.51** | **+2.67** | 4.73% | 3.86% | 0.33 / 0.33 / 0.33 |
| inverse vol | +2.51 | +2.22 | +2.46 | 0.86% | 4.56% | 0.29 / 0.46 / 0.24 |
| risk parity | +2.46 | +2.23 | +2.43 | 0.85% | 4.31% | 0.31 / 0.43 / 0.26 |
| HRP | +1.61 | +1.92 | +2.19 | 0.95% | 5.46% | 0.25 / 0.59 / 0.16 |
| min variance | +1.75 | +1.98 | +2.20 | 0.91% | 5.00% | 0.28 / 0.53 / 0.19 |
| max Sharpe | +2.26 | +1.94 | +2.26 | 1.26% | 8.18% | 0.04 / **0.91** / 0.05 |

Equal weight goes from fourth to first and max Sharpe from third to fifth.
Three things to say about that, in order of how much they explain.

*The best sleeve was damaged by the scaling, and max Sharpe holds 91% of
it.* Section 10 guessed the optimizer would stop concentrating in the vol
sleeve once the others were at a comparable scale. It did not: 97% before,
91% after, because mean-variance reads returns and the pairs sleeve still
loses money at any scale. So max Sharpe's Sharpe is the vol sleeve's Sharpe,
and the vol sleeve's Sharpe is what the trailing window did to it. Cap the
leverage at 5× and the sleeve is back to 2.55 and max Sharpe is back to 2.26
— exactly its raw number — and still fourth of six.

*At equal risk, a third of a losing sleeve that hedges another is worth
holding.* Equal weight's levered volatility is 3.86%, *lower* than its raw
4.73%, from three sleeves that each run near 9%. Three uncorrelated sleeves
at that scale would combine to 5.2%; the −0.41 between the pairs book and
the momentum book takes it to 3.9%. That is the diversification section 8
measured and no allocator except 1/N has been collecting, because the
risk-based schemes size by the diagonal and the optimizer will not hold a
sleeve with a negative mean whatever it hedges. The pairs sleeve lost 4.9% a
year levered; it earned its place in the equal-weight book anyway, and the
capped equal-weight worst month is −1.43% against max Sharpe's −3.91% at
twice the vol.

*The risk-based four became equal weight.* Inverse vol and risk parity hold
29/46/24 and 31/43/26, which is 1/N with a tilt toward the one sleeve whose
scaled vol came in under target. They lost Sharpe against their own raw
columns — 2.51 to 2.22, 2.46 to 2.23 — for the same reason max Sharpe did:
the raw versions held 40–56% of a 1.5%-vol stream, which at a common scale is
a 46% position in the sleeve the rule damaged. A scheme that sizes by inverse
vol on top of sleeves already sized by inverse vol is doing the same thing
twice, and the second pass can only add the estimation noise of a second
window.

**Three months moved the table before any of this happened.** The raw column
here is not section 10's hedged column, and the difference is instructive:
dropping February–April 2023 from the traded months — the pairs book's daily
window filling — moved max Sharpe from 2.58 to 2.26 and equal weight from
1.30 to 1.78, with no change to any sleeve or any allocator. A ranking that
reorders on three months is what the "22 out-of-sample months" caveat below
looks like in a table, and it applies to this section as much as to the
ones above it. The direction of the result — 1/N first at a common scale,
last at a mismatched one — is the thing to take from it, not the second
decimal.

What this charges for and does not. The leverage is free: no financing on
the 5× to 16× the rule asks for, no margin on the short legs, no borrow. A
pairs book levered 6× pays for it, and a vol sleeve levered 5× is a margin
call in the month it is levered into. The cap column is the one to read as a
desk would, and even it is unfinanced.

### 12. Size the vol sleeve on the vol it sells, and the trailing rule's loss comes back — in one month

Reproduce with: `python multi_strategy.py` (section 13 of the printout)

Section 11 ended on a diagnosis: a trailing estimate is the wrong sizing
signal for a short-volatility sleeve, because it is lowest after the quiet
years that precede a spike and highest after the crash that makes the
premium rich. The obvious test is to size on the vol the sleeve is actually
selling. The call goes on at the first session of the month at a known
implied vol, so that number is the one thing about month *t* a desk has in
hand on day one — no window, no shift, no argument about lookahead.
`volcarry_implied` reads it off the trade log and `implied_vol_forecast`
turns it into a forecast of the sleeve's own vol:

    var_t = β_{t−1} · implied_t²

with β the ratio of the sleeve's summed squared returns to its summed squared
implieds over every month before *t* — an expanding regression through the
origin, so the ratio at *t* has not seen month *t*, and the only thing about
month *t* in the forecast is the implied. The sleeve's P&L is vega times the
gap between the vol sold and the vol that happened, so its scale should move
with the level of vol, and the ratio is what says by how much. It needs 36
months to fit, which puts its first forecast in January 2010, where the
36-month trailing rule's is, so the two run on the same 179 months.

**On the sleeve's own history, 2010–2024.** Both rules target 10%, both
uncapped; the capped column is the 5× cap of section 11. The last three
columns are the leverage each rule had on going into the sleeve's three
worst raw months.

| rule | Sharpe | capped 5× | vol | leverage, mean | range | corr(leverage, \|return\|) | Mar 2020 | Aug 2011 | Feb 2018 |
|---|---|---|---|---|---|---|---|---|---|
| none | +2.45 | | 1.87% | | | | | | |
| trailing 36-month | +2.14 | +2.37 | 10.81% | 5.5× | 2.9× to 10.4× | −0.15 | **6.0×** | 3.1× | 6.4× |
| implied, expanding β | **+2.66** | **+2.67** | 7.72% | 5.0× | 1.4× to 8.8× | **−0.41** | **2.5×** | 3.5× | 6.2× |

The prediction was that sizing on implied would put the Sharpe back above
2.5 at a constant risk. It does: 2.66, against 2.14 on trailing and 2.45
unsized, so the rule a desk would run beats the rule section 11 ran by half
a point of Sharpe over fifteen years, and beats no rule at all. The
correlation column is the mechanism. A sizing rule exists to be small in
the big months, so that number should be negative, and the implied rule's
is nearly three times the trailing rule's: it anticipates the big months
and the trailing rule remembers them.

Then the last three columns say where the half point came from, and it is
one month. The March 2020 trade sold a call on March 2 at an implied of 33
— the week of February 24 had already happened — and lost 2.7% raw, the
worst month in the sample. The trailing window ending February 2020 held
three quiet years and had the sleeve at 6.0×; the implied rule read the 33
and had it at 2.5×. That is the difference between a −16.2% month and a
−7.0% one, and it is most of the difference between 2.14 and 2.66. Take
2020 out and the two rules are 2.52 and 2.91, with the unsized sleeve at
2.85 between them: the implied rule still wins, by less, and the trailing
rule still loses to not sizing at all.

The other two columns are the limit of the method. August 2011 was sold at
24 after the debt-ceiling week, and both rules had it at 3×. February 2018
was sold at 13 on the first of the month and the VIX tripled on the fifth;
both rules had it at 6×, because an implied of 13 is a quiet market and
nothing about the morning of February 1 said otherwise. **The implied rule
knows about a crash that has started. It does not know about one that has
not**, and neither does anything else that is known on day one. The same
holds for July 2024, section 11's worst month on the overlap: sold at 12,
the implied rule had it at 6.9× against the trailing rule's 8.0×. Less, not
little.

One more number in that table to be honest about: the implied rule's
realized vol is 7.7%, not 10%. The ratio is a ratio of two sums of squares,
so it is dominated by the months that have the most of them, and 2008 sits
in every expanding window from 2010 on. In a quiet year the forecast runs
hot and the sleeve is undersized by a quarter. The rule got the Sharpe
right and the level wrong, and the level is what the allocators see.

**On the overlap, and what the allocators make of it.** The 19 traded
months are all after April 2021, and nothing in them is March 2020.

| | raw | trailing | implied | trailing, capped | implied, capped |
|---|---|---|---|---|---|
| volcarry Sharpe, overlap | +2.56 | +2.26 | +2.42 | +2.55 | +2.55 |
| volcarry vol, overlap | 1.50% | 7.91% | 6.53% | | |

| scheme | Sharpe: trailing | implied | trailing, capped 5× | implied, capped 5× | weight on volcarry, implied |
|---|---|---|---|---|---|
| equal weight | +2.51 | +2.51 | **+2.67** | +2.60 | 0.33 |
| inverse vol | +2.22 | +2.26 | +2.46 | +2.41 | 0.49 |
| risk parity | +2.23 | +2.25 | +2.43 | +2.37 | 0.46 |
| HRP | +1.92 | +1.97 | +2.19 | +2.12 | 0.65 |
| min variance | +1.98 | +2.02 | +2.20 | +2.14 | 0.59 |
| max Sharpe | +1.94 | +1.99 | +2.26 | +2.23 | 0.92 |

Uncapped, every allocator gains 0.04 or 0.05 from the better sizing rule,
which is the sleeve's 2.26 going to 2.42 passed through whatever weight it
holds. Capped, every allocator *loses* 0.03 to 0.07, and the reason is the
level, not the Sharpe: with the cap on, the sleeve's Sharpe is 2.55 under
either rule, but the implied rule runs it at 6.5% vol where the trailing
rule ran it at 7.9%, so a third of it is a smaller position in the best
sleeve and equal weight collects less of it. On these 19 months a 5× cap on
a trailing estimate already delivered everything implied sizing delivers,
because the months that separate the two rules are not in the sample. The
ranking is untouched: 1/N first, max Sharpe at 92% in the sleeve.

What to take from this, in order. The rule a desk would run is the implied
one; it is worth half a point of Sharpe on the sleeve over fifteen years and
all of it is in the one month the overlap does not contain. The rule's
failure mode is the one every sizing rule has — it cannot see a spike from a
quiet market — and it shares that with the cap, which is why the cap did as
well. And the thing the implied rule gets wrong, the level, is a one-number
calibration problem (a β that forgets 2008 would fix it and would also have
been at 6× into March 2020), which is the kind of trade-off a vol desk
argues about and this study now has a table for. The leverage is still
free: no financing, no margin, no borrow, on either rule. Section 13
charges it.

### 13. Charge the leverage, and the sleeve that pays is the one with a cash leg

Reproduce with: `python multi_strategy.py` (section 14 of the printout)

Sections 11 and 12 both end on the same sentence: the leverage is free. This
charges it, sleeve by sleeve, the way the account would, and reruns every
table on the net returns. Nothing about the sizing changes — the leverage a
month runs at is exactly what those two sections chose — so the only new
thing in any number below is what that leverage cost.

What each sleeve actually holds had to come first, because financing is
charged on positions and the sleeves report returns. `statarb_occupancy`
recomputes the pairs book's positions from the committed scan: each pair in
a position is half a dollar long and half a dollar short per dollar of its
capital, the book gives every pair 1/930, so the gross exposure at 1× is
the share of pairs with a position on, which averages 48% — the book is
half in cash by construction, which is a good part of why its vol is 1.6%.
The momentum sleeve is a dollar against a dollar. The vol sleeve is short a
call and long delta of stock against it, and `atm_call_delta` reads that
off the implied at the sale: 0.51 on average.

Then the charge, which is two different things. **A long/short book's
shorts fund its longs.** In a prime-brokerage account the short proceeds
sit against the long debit and Fed funds cancels; the desk pays the
broker's spread on each leg and the borrow fee on the shorts, and none of
it depends on the level of rates. `long_short_financing` charges 50bp a
side and 50bp of general-collateral borrow, scaled by the leverage. **The
vol sleeve's hedge is a margin loan.** Delta times leverage dollars of
stock on one dollar of capital, and everything past the first dollar is a
debit balance at Fed funds plus the spread. `margin_loan_financing` is
zero until the hedge outgrows the capital — 2× on a half-delta call — and
then has the rate in it. FRED's monthly Fed funds is the rate.

**On each sleeve's own history, the trailing rule of section 11.** Legs are
per dollar of capital at 1×; gross is leverage times both; the margin line
is 6.7× gross, which is a 15% portfolio-margin requirement.

| sleeve | legs, long / short | gross, mean | max | months over 6.7× | financing, a year | capped 5× | Sharpe, gross | net | capped, gross | net | Fed funds, mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| statarb | 0.24 / 0.24 | 2.6× | 8.1× | 2% | 1.92% | 1.62% | −0.36 | −0.59 | −0.34 | −0.56 | 3.45% |
| volcarry | 0.51 / — | 2.8× | 5.3× | 0% | **3.31%** | 2.36% | +2.14 | +1.81 | +2.37 | +2.06 | 1.21% |
| xsmom | 1.00 / 1.00 | 1.1× | 1.4× | 0% | 0.85% | 0.85% | +0.31 | +0.23 | +0.31 | +0.23 | 2.77% |

The prediction going in was that the pairs book, at 6× on average and 16×
at the extreme, would be the sleeve that hurt. It is not, and the legs
column says why: 6× of a book that is 48% invested is 2.6× gross, a quarter
of a dollar short per dollar of capital, and the borrow on that is small
change. Its 16× month is 8× gross — a lot, but a hedged book at 8× gross is
a margin conversation, not an impossibility, and it happens in 2% of
months. **The sleeve that pays is the one with a cash leg.** The vol
sleeve's hedge at 5× is two and a half dollars of SPY on one dollar of
capital, and the dollar and a half it borrows costs whatever Fed funds
costs. Since 2010 that averaged 1.2%, so on the sleeve's own history the
loan is 3.3% a year and the Sharpe goes from 2.14 to 1.81. On the months
the allocators are scored on, it is a different number.

**The overlap, and the months that are traded.** The 43-month overlap
averaged a 3.2% rate; the 19 traded months, May 2023 to November 2024,
averaged **5.2%**, the highest in the sample. Capped at 5×:

| sleeve, 19 traded months | Sharpe, gross | net | return, gross | net | vol | financing, a year |
|---|---|---|---|---|---|---|
| statarb | −0.05 | −0.28 | −0.4% | −2.0% | 7.4% | 1.7% |
| volcarry | **+2.24** | **+0.90** | 14.8% | 6.0% | 6.7% | **8.8%** |
| xsmom | +0.97 | +0.88 | 8.2% | 7.4% | 8.5% | 0.8% |

Eight and a half points of a fifteen-point return. The vol sleeve's Sharpe
over the traded months goes from 2.24 to 0.90, and the momentum sleeve,
which runs at 0.6× and borrows nothing, is now the best sleeve on the
sample by almost nothing. A short-vol sleeve levered through its hedge is a
carry trade funded at Fed funds, and in 2023–24 Fed funds was the premium.
In 2010–2016 the same loan cost 0.6% and the sleeve kept most of its
Sharpe. The sleeve did not get worse; the funding did, and the sizing rule
had no idea.

**And the allocators.** Same 19 months, same 24-month window, the trailing
rule, gross against net, uncapped and capped at 5×.

| scheme | Sharpe: gross | net | capped, gross | net | return, capped net | weight on statarb / volcarry / xsmom, net capped |
|---|---|---|---|---|---|---|
| equal weight | +2.51 | **+1.12** | +2.67 | **+1.42** | 4.4% | 0.33 / 0.33 / 0.33 |
| inverse vol | +2.22 | +0.67 | +2.46 | +1.01 | | 0.31 / 0.47 / 0.22 |
| risk parity | +2.23 | +0.67 | +2.43 | +1.00 | | 0.33 / 0.44 / 0.23 |
| HRP | +1.92 | +0.33 | +2.19 | +0.70 | | 0.26 / 0.60 / 0.14 |
| min variance | +1.98 | +0.39 | +2.20 | +0.72 | | 0.29 / 0.54 / 0.17 |
| max Sharpe | +1.94 | +0.38 | +2.26 | +0.93 | 5.7% | 0.00 / **0.92** / 0.08 |

Under the implied rule the same table reads 2.60 to 1.36 for equal weight
and 2.23 to 0.86 for max Sharpe, with the ranking identical.

Three things.

*1/N still wins, and now by more than it did.* Equal weight 1.42 against
max Sharpe 0.93, where the gap was 0.41 before the charge. The order of
the six does not change. What does change is the comparison that matters
more: before financing, the best single sleeve capped was 2.55 and equal
weight's 2.67 beat it by a tenth; after, the best sleeve on the traded
months is 0.90 and equal weight is 1.42. The allocation is now worth half
a point of Sharpe over just holding the thing that works, because a third
of the book is in the two sleeves that cost almost nothing to run. That is
diversification across a dimension section 8 never measured: the cost of
leverage is itself a sleeve characteristic, and the one sleeve the
optimizer wanted is the one with the bill.

*Max Sharpe holds 92% of the sleeve with the bill, on net returns.* It is
estimating on the trailing 24 months of net returns, and for the first
traded month those are May 2021 to April 2023, half of them at a zero rate.
The optimizer is sizing a 2023 position on a 2021 cost of funding. Twelve
months in, the window is all at 5% and the weight is still 92%, because the
net sleeve at 0.9 is still the best Sharpe in the window and the optimizer
reads Sharpe. It is right about the sleeve and wrong about the book, which
is the same mistake as section 11's at a lower level.

*The rate is most of the bill, and the broker is the rest.* The
sensitivity below runs the implied rule, capped, with the rate on or off and
the broker's terms at zero to four times the headline numbers.

| Fed funds | spread, a side | borrow | statarb | volcarry | xsmom | equal weight | max Sharpe | risk parity |
|---|---|---|---|---|---|---|---|---|
| off | 0 | 0 | −0.34 | +2.67 | +0.31 | +2.60 | +2.23 | +2.37 |
| on | 0 | 0 | −0.34 | +2.40 | +0.31 | **+1.73** | **+0.93** | +1.22 |
| on | 25bp | 25bp | −0.45 | +2.35 | +0.27 | +1.55 | +0.92 | +1.05 |
| on | 50bp | 50bp | −0.56 | +2.31 | +0.23 | +1.36 | +0.86 | +0.89 |
| on | 100bp | 100bp | −0.77 | +2.22 | +0.14 | +0.99 | +0.72 | +0.56 |
| on | 200bp | 200bp | −1.20 | +2.04 | −0.02 | +0.25 | +0.39 | −0.10 |

The first row is section 12's capped column to the decimal, which is the
check that nothing else moved. The second is the one to read: with no
broker at all — no spread, no borrow, just the rate on the vol sleeve's
loan — equal weight is already 1.73 and max Sharpe 0.93. Everything the
broker charges on top is worth another 0.37 to equal weight at the
headline terms, and at four times them the pairs book is at −1.20 and
risk parity is under water. The sleeve columns are the sleeves' own
histories, where the pairs book is the one that moves with the broker's
terms — 2.6× gross, every leg charged — and the vol sleeve is the one that
moves with the rate.

What this charges and does not. The vol sleeve's premium is not credited
against the loan (a month's premium is about 1.4% of notional, and the
broker holds it); the hedge is the opening delta, not the path; option
margin is a constraint and is not a charge; no interest is earned on the
capital, by any sleeve, which is symmetric and makes every Sharpe here an
excess-return Sharpe only if the capital would have earned nothing. The
beta hedge in section 10 is still free. The borrow is general collateral
at 50bp on every name; a 930-pair book has hard-to-borrow legs in it and
the 200bp row is what that looks like if there are enough of them. And the
margin line is one number; a real broker's is a schedule, and it is
tighter for a short option than for the stock that hedges it.

### 14. Let the optimizer see the bill, and find it was never the bill

Reproduce with: `python multi_strategy.py` (section 15 of the printout)

Section 13 ended with max Sharpe holding 92% of the vol sleeve on net
returns, and the explanation offered was that it was sizing a 2023 position
on a 2021 cost of funding: the 24-month window it estimated on was half
zero-rate months, so the net sleeve it saw was financed at an average of
1.6% when the desk was about to pay 4.8%. The rate is known on day one the
way the implied vol is — the Fed publishes it — so the obvious fix is to
re-charge the whole window at today's rate before the optimizer sees it,
and let it price the sleeve at the funding it is about to hold it at. The
prediction written down was: if max Sharpe drops the sleeve once it can see
the bill, the optimizer is finally doing what the textbook says.

`repriced_window` does the re-charging. For each month in the trailing
window it takes the leverage that month ran at and the hedge it held, and
charges the loan at one rate: last month's average, which is the latest
full month a desk has on the first of this one (`FUNDING_LAG_MONTHS = 1`).
Only the vol sleeve's charge has a rate in it, so the pairs and momentum
books come through exactly as they were financed — which is not a shortcut
but section 13's finding restated: a desk that watches the Fed is a desk
with a margin loan. `funding_aware_walk_forward` then runs the six
allocators on the re-charged window and holds the month net of what it
*actually* cost; `lag=None` hands the window over as financed and
reproduces section 13 to the decimal, and `lag=0` prices at this month's
own average, which the desk does not have yet, to bound what the lag costs.

**What the optimizer was reading.** The first traded month is May 2023.
Its window is May 2021 to April 2023; the rate averaged 1.63% over it,
with 13 of the 24 months at or under 1%, and the desk was about to pay
4.83%. The vol sleeve, capped, ran at 3.7× in that window and borrowed
0.88 dollars per dollar of capital, so re-charging it is worth 2.7 points
of return a year. Here is the window as max Sharpe saw it, and as it sees
it now:

| sleeve, in the window May 2021 – Apr 2023 | Sharpe, as financed (1.63%) | at today's rate (4.83%) |
|---|---|---|
| statarb | −0.92 | −0.92 |
| volcarry | +2.43 | **+2.02** |
| xsmom | −0.35 | −0.35 |

That table is the result. The loan takes four tenths off the vol sleeve,
and the vol sleeve at 2.0 is still the only thing in the window that made
money. The other two lost, at −0.92 and −0.35, and no price of funding
changes that. Max Sharpe was never mispricing the loan. It was reading a
window in which one sleeve earned and two did not, and it held the one that
earned, which is what it is for.

**And so the allocators do not move.** Same 19 months, same window,
trailing rule, capped at 5×, every Sharpe net of the rate each month
actually paid:

| scheme | Sharpe: as financed (section 13) | re-charged, last month's rate | re-charged, this month's | weight on volcarry, as financed → re-charged |
|---|---|---|---|---|
| equal weight | +1.42 | +1.42 | +1.42 | 0.33 → 0.33 |
| inverse vol | +1.01 | +1.01 | +1.01 | 0.47 → 0.47 |
| risk parity | +1.00 | +1.00 | +1.00 | 0.44 → 0.44 |
| HRP | +0.70 | +0.71 | +0.71 | 0.60 → 0.60 |
| min variance | +0.72 | +0.73 | +0.73 | 0.54 → 0.54 |
| max Sharpe | +0.93 | **+0.94** | +0.95 | 0.92 → **0.91** |

The textbook fix is worth a hundredth. Equal weight cannot move, because
it never reads the window; the four risk-based schemes cannot move much,
because the re-charge is a shift in a mean and they read only the
covariance; and max Sharpe, the one scheme the fix was for, goes from 0.92
to 0.91 on the sleeve and from 0.93 to 0.94 on the book. The implied rule
reads the same: 0.86 to 0.87, 0.92 to 0.91. Pricing this month's rate
rather than last month's adds another hundredth, and that is the whole
cost of the one-month lag — the two differ only in the months the Fed
moved, and the Fed moved slowly.

Month by month, the weight max Sharpe put on the vol sleeve was 1.00 for
the first nine months under both windows, and the months it did come down
— to 0.69 in September 2024 — are the months August 2024 entered the
window and the sleeve's own trailing Sharpe fell from 1.5 to 0.5 while the
momentum sleeve's turned positive. That is the sleeve's returns moving the
weight, not its funding. The funding never did.

**How dear the loan would have to be.** Since the known rate does not
move the optimizer, the next question is what rate would. This re-charges
every window at one constant rate, whatever the Fed actually did, from
zero to three times the 2023 peak. Not a rule anyone could run — the
realized month is still net of the real rate — just the sweep that finds
where the optimizer lets go:

| rate the window is charged at | volcarry in the first window | weight on volcarry, max Sharpe | max Sharpe, net | equal weight |
|---|---|---|---|---|
| 0% | +2.69 | 0.97 | +0.92 | +1.42 |
| 2% | +2.42 | 0.96 | +0.93 | +1.42 |
| 5% | +2.00 | 0.92 | +0.94 | +1.42 |
| 8% | +1.57 | 0.74 | +0.74 | +1.42 |
| 10% | +1.29 | **0.51** | +1.16 | +1.42 |
| 12% | +1.00 | 0.37 | **+1.38** | +1.42 |
| 15% | +0.56 | 0.21 | +1.34 | +1.42 |

The window has to be charged 10% — double the highest rate in the sample
— before max Sharpe holds less than half the sleeve, and 12% before it
catches equal weight. Under the implied rule it does better than catch it:
at 12% max Sharpe reads 1.53 against equal weight's 1.36, the first time
in this repository that mean-variance has beaten 1/N on sleeves levered to
a common risk. It gets there by being told the loan costs 12% when the
loan cost 5%. That is not a funding forecast. It is a haircut on the
winning sleeve's mean, and a haircut on the winning sleeve's mean is what
shrinking expected returns does — the fix the allocator notes reached for
on ETFs, arriving here through the back door of a financing line. The 8%
row, where the Sharpe falls before it rises, is nineteen months being
nineteen months.

So the honest reading of section 13's 92% is not that the optimizer was
wrong about the cost of leverage. It was right about the sleeve and wrong
about the book, and the book is wrong because two sleeves that lost money
for two years are still a third each of the thing that wins. Equal weight
holds them anyway, which is the only reason it is ahead, and no amount of
information about the funding changes what max Sharpe does with a window
that says they lost. The thing that would — a prior that a sleeve's two
bad years are not its expected return — is what every shrinkage estimator
in notes/allocator.md is, and what this section accidentally measured the
value of.

### 15. Shrink the mean on purpose, and find the strength that beats 1/N is one nobody could have set

Reproduce with: `python multi_strategy.py` (section 16 of the printout)

Section 14 ended by saying that the 12% loan — the one rate at which max
Sharpe caught equal weight — was not a funding forecast but a haircut on
the winning sleeve's mean, and that a haircut on the winning sleeve's mean
is what shrinkage is. That was a reading, not a measurement. This is the
measurement: the same net capped panel, the same 19 months, and max Sharpe
handed a mean that has been pulled toward a prior *before* it allocates,
through the front door. The prediction written down was that if any
strength of shrinkage beats 1/N here, it is the first honest mean-variance
win on levered sleeves in this repository; and if none does, the 12% row
was a curve fit with one knob.

Two priors, because the two textbook ones end in different places.
`min_variance_return` is Jorion's (1986) target: the expected return of
the unconstrained minimum-variance portfolio, the one portfolio return
that does not depend on which sleeve got lucky, and a mean shrunk all the
way to it is flat, so max Sharpe on it is min variance. `equal_weight_prior`
is the Black-Litterman one with 1/N standing in for the market — reverse
optimization, π = δΣw, the expected returns under which equal weight *is*
the max-Sharpe portfolio — so a mean shrunk all the way to it is equal
weight. `shrunk_mean` blends: (1 − s) × the window's mean + s × the prior.
`shrunk_walk_forward` runs max Sharpe on the blend, month by month, and at
s = 0 reproduces section 13's max Sharpe to the decimal (tested). For
Jorion's target there is also the strength the estimator picks from the
window on its own — `bayes_stein_strength`, (N + 2) / ((N + 2) + T·d′Σ⁻¹d),
which trusts the window's mean in proportion to how far it sits from the
target in standard errors — and that is the version nobody tuned.

**The sweep.** Trailing rule, capped 5×, Sharpe net of the rate each
month paid. Equal weight +1.42, max Sharpe +0.93, min variance +0.72:

| strength of the prior | toward min variance | weight on volcarry | toward 1/N | weight on volcarry |
|---|---|---|---|---|
| 0 (the window's mean) | +0.93 | 0.92 | +0.93 | 0.92 |
| 0.25 | +0.93 | 0.91 | +0.95 | 0.91 |
| 0.50 | +0.95 | 0.88 | +0.94 | 0.87 |
| 0.75 | +0.96 | 0.78 | +1.05 | 0.78 |
| 0.90 | +0.85 | 0.64 | +1.39 | 0.66 |
| 0.94 | +0.81 | 0.60 | +1.57 | 0.60 |
| 0.96 | +0.78 | 0.58 | **+1.62** | 0.55 |
| 0.98 | +0.75 | 0.56 | +1.56 | 0.48 |
| 1 (the prior) | +0.72 | 0.54 | +1.42 | 0.33 |
| Bayes-Stein, 0.56 on average | +0.86 | 0.83 | — | — |

Under the implied rule the same table reads +0.86 at zero, +1.40 at 0.96
and +1.36 at one, with Bayes-Stein at +0.79.

Four things to say, and the fourth is the one that matters.

**Toward min variance, there is nothing.** The sweep goes 0.93, 0.95,
0.96 and then down to 0.72. Its best is three hundredths over the
unshrunk mean, at a strength of 0.75, and every strength lands below
equal weight. Jorion's own strength — 0.27 in the first window, rising
to 0.88 by the autumn of 2024 as the three sleeves' means drift together — picks
0.56 on average and scores 0.86, which is *worse* than not shrinking at
all. The data-driven estimator, the one with no knob, costs 0.07 of
Sharpe here. Shrinking toward "every sleeve earns the same" moves the
book toward the pairs sleeve, from 0% to 29% of it, and the pairs sleeve
lost money in every window; the prior is wrong about the thing the
window was right about.

**Toward 1/N, there is a strength, and it is 0.96.** At 0.96 max Sharpe
reads 1.62 against equal weight's 1.42 under the trailing rule, 1.40
against 1.36 under implied. The book it holds is 20% pairs, 55% vol, 25%
momentum: equal weight tilted toward the sleeve that earned and away
from the one that did not, with all three kept. It beats 1/N by earning
0.8 points more a year at 1/N's own volatility (5.1% against 4.4%, at
3.2% against 3.1%) — which is the one thing a mean estimate is supposed to buy,
and the first time in this repository that a mean-variance book has
beaten equal weight on sleeves levered to a common risk without being
told something false about the funding.

**But look at where the sweep lives.** Between 0 and 0.75 the 1/N column
barely moves; everything happens above 0.9. That is a parameterization,
not a result: the prior's level is the 1/N return over the window, a one-
or two-percent number, and the window's means are ±7% to 15%, so the
blend is still mostly the window's mean until the window has lost nearly
all of its vote. The peak is at "4% of the vote". It is a hump, not a
spike — 0.92 to 0.98 all beat 1/N under trailing — but it is a hump at
the far end of a dial whose scale nothing sets in advance, and 0.96 was
read off the answer. Under the implied rule the whole hump is four
hundredths high.

**And the 12% row was not shrinkage.** Run alongside, the 12% loan's
book is 0% pairs, 37% vol, 63% momentum (26/74 under implied). No
shrinkage toward either prior holds that: the 1/N peak is 20/55/25 and
Bayes-Stein is 9/83/8. What charging the window 12% did was take six
points off one sleeve's mean and leave the other two alone — a *view*
against the vol sleeve, which pushed the optimizer into the momentum
sleeve, which then turned positive in 2024. A prior pulls every mean
toward a centre; a view moves one. Section 14 called the 12% row
shrinkage through the back door, and it was a view through the back
door, and it beat 1/N by being right about which sleeve was about to
earn for a reason the window did not contain. That is the thing to be
suspicious of, and the front door is the only way to tell the two
apart.

So the prediction held, and in both halves. There is a strength that
beats 1/N — the 12% row was not the only way to get there — and it is
not one anyone could have set: the estimator that chooses a strength
from the data chooses the wrong target and loses, and the target that
wins has its best strength at a point on the dial that only the answer
locates. On 19 months. What an honest test of it would need is the
strength chosen out of sample too — picked each month from how the
strengths had done up to then — and 19 months is not enough to run
that on top of a 24-month estimation window.

### 16. Choose the strength out of sample, and find the hump was the dial

Reproduce with: `python multi_strategy.py` (section 17 of the printout)

Section 15 ended on its own weakness: 0.96 was read off the answer, and
the honest test would choose the strength out of sample too, which 19
months was too few to run. This runs it anyway, and then runs it on a
sample that is not too few. `chosen_strength_walk_forward` is the nested
version: every strength in the sweep is walked forward as before, which
gives one realized return per strength per month, and on the first of each
month the strength traded is the one with the best Sharpe over the
previous twelve traded months. The first six traded months are spent
building that record and the chooser holds nothing in them, so every
comparison below — against 1/N, against the unshrunk mean, against the
single best strength — is on the months the chooser actually held
something. The prediction written down: if the chosen-strength book still
beats 1/N, section 15's win is real; if it does not, the hump was 19
months of one sample.

Two things were changed from section 15 at the same time, on purpose.
The estimation window is also run at 12 months, which trades 31 months
instead of 19 and so gives the chooser 25 to choose in rather than 13.
And the 1/N prior is also run at a second scale. Section 15's prior had
the level of the window's 1/N return, a one-percent number, against
sleeve means of ±7–15%, which is why its sweep lived above 0.9. The
second scale (`level="window norm"`) sets the prior to the mean's own
norm, so a strength of a half is the two vectors with an equal say. That
is not a different estimator — max Sharpe reads only the direction of the
mean, and the two priors point the same way, so every book on one dial is
somewhere on the other (tested). What differs is that the same number
means the same amount of shrinkage in every window.

**Section 15's own sample.** Trailing rule, capped 5×, 24-month window,
13 months chosen, November 2023 to November 2024:

| | Sharpe on the 13 chosen months |
|---|---|
| the chooser | +1.07 |
| equal weight | +1.57 |
| the window's mean, unshrunk | +0.53 |
| 0.96, section 15's strength, held throughout | +1.21 |
| the best single strength on these months | 1.00, i.e. equal weight |

The chooser found the hump. It picked 0.94 in its first month and 0.96
in its second, and held 0.96 for eight months running — exactly the
strength section 15 read off the full sample — and lost to equal weight
by half a point of Sharpe doing it. Over the 13 months anyone could have
traded, every strength below 1 loses to 1; the whole of 0.96's lead over
1/N in section 15's table was earned in the first six traded months, the
ones that built the record. Under the implied rule the same thing: the
chooser +0.68, equal weight +1.50, six months at 0.96. So on the sample
section 15 ran on, the out-of-sample answer is equal weight, and the
hump was the part of the sample nobody could have acted on.

**The sample that is not too few.** 12-month window, 25 months chosen,
November 2022 to November 2024:

| | trailing rule | implied rule |
|---|---|---|
| the chooser | **+0.66** | **+0.61** |
| equal weight | +0.61 | +0.56 |
| the window's mean, unshrunk | +0.57 | +0.51 |
| the best single strength on these months | 0.98 at +0.63 | 0.98 at +0.68 |

Here the chooser beats equal weight by five hundredths, and it beats every
fixed strength on the same months under the trailing rule. It did that
with four switches: five months at 1/N, eleven months at the window's own
unshrunk mean, one at 0.25, four at 0.98 and the last four back at 1/N.
Not a strength — a regime switch between the two ends of the dial, with
the months in the middle of the sweep never held at all. Read as a
sequence rather than as an average it says: trust the window through
2023, when the vol sleeve was the only thing that paid and the window
knew it; stop trusting it in 2024, when the momentum sleeve turned and
the window did not know. Five hundredths on 25 months is not a result
anyone should quote; the shape of the path is the result.

**And the hump was the dial.** On section 15's scale, `0.96` means "the
prior gets 0.96 of the vote" only if the prior and the mean are the same
size, and they are not: the prior's level is |the window's 1/N return|,
which is tiny in a window where the sleeves cancelled, and ordinary
where they did not. Translating 0.96 window by window onto the dial
where the two are the same size, it was 0.80 of the vote in the first
window, **0.16** in the third, 0.21 in the fifth, and 0.91–0.94 from
the tenth onward. Section 15's "one strength" was the window's own mean
with a nudge in the early-2022 windows — where 1/N had lost over the
window and the prior all but vanished — and equal weight in the 2024
windows. Which is the chooser's 12-month path, found by hand: unshrunk
first, 1/N later. On the norm-scaled dial, where 0.96 is 0.96 in every
window, the 24-month sweep is monotone — 0.93, 0.95, 1.08, 1.21, 1.33,
1.37, 1.38, 1.40, 1.42 — and no strength between the two ends beats the
better end, under either rule. At 12 months the middle of that dial is
*below* both ends (0.53 at a half, against 0.65 unshrunk and 0.76 at
1/N). A blend of a mean that is right and a prior that is right is not
a mean that is more right; it is a book that is neither.

So the prediction's second branch is the one that held. The chosen
strength does not beat 1/N on section 15's sample, and on the longer one
it beats it by a margin that is noise and does so by switching, not by
shrinking. The strength that beat equal weight in section 15 was not a
strength; it was the window's 1/N return changing sign under a dial that
quoted the prior's share in units of that return. That is the kind of
thing a sweep over a fixed parameter cannot show and a nested walk-forward
shows in one table — and it is the third time in this file that what
looked like an estimator was a regime (sections 3, 14, 16). The sleeves
have had two regimes in four years, and every allocator here is a bet on
which one the next month is in.

### 17. Run the regime test on the window, and find it is a clock

Reproduce with: `python multi_strategy.py` (section 18 of the printout)

Section 16 ended on a reading. The chooser's 12-month path was a regime
switch — trust the window through 2023, stop in 2024 — and the honest
allocator might be the section 3 test run on the trailing window: hold
the window's mean when the sleeves can be told apart, 1/N when they
cannot. If the test alone reproduced the chooser's path, the strength
machinery of sections 15 and 16 was that test wearing a hat, and three
sections of finding would collapse into one rule known on day one.
That is the prediction written down, and this section builds the
allocator and checks it.

`pairwise_gap_tstat` is section 3's Welch statistic over every pair of
sleeves, the largest kept. `regime_gate_walk_forward` runs it on the
same trailing window the optimizer estimates on, and the month is
unshrunk max Sharpe's if the statistic clears a line and equal weight's
if not. No record of realized returns is needed, which is what the
chooser spent its first six months building, so the gate trades every
month the two endpoint books do. The line is swept from 0.5 to 2.5; 1.0
is where section 3's docstring drew it ("under 1 the optimizer is
allocating on noise").

**At section 3's line it loses everywhere.** Capped 5×, Sharpe over all
traded months:

| | trailing, 24-mo | trailing, 12-mo | implied, 24-mo | implied, 12-mo |
|---|---|---|---|---|
| equal weight | +1.42 | +0.76 | +1.36 | +0.70 |
| the window's mean, unshrunk | +0.93 | +0.65 | +0.86 | +0.57 |
| the gate at 1.0 | +0.72 | **+0.22** | +0.65 | **+0.08** |
| the gate at 1.5 | +0.51 | +0.42 | +1.18 | +0.35 |
| the gate at 2.0 | +1.46 | +0.56 | +1.40 | +0.63 |
| the gate at 2.5 | +2.01 | +0.75 | +1.96 | +0.68 |
| the gate at 1.0, inverted | +1.43 | **+1.34** | +1.42 | **+1.27** |
| a perfect switch every month | +2.39 | +2.13 | +2.41 | +2.01 |

The perfect-switch row is the prize: an allocator that knew which end
of the dial to hold each month would roughly double the better end.
The gate at 1.0 is not that allocator. It is below *both* ends on
every panel, and on the 12-month windows it is the worst book in this
file — +0.22 and +0.08, against 1/N's +0.76 and +0.70. Invert it, so
the window's mean is held when the statistic is *under* the line, and
the 12-month book reads +1.34 and +1.27, the best on those panels by
half a point. The inversion is not a rule — it was found by reading the
table, the same way 0.96 was — but it is the evidence for what the
statistic actually measures.

**Which is how long the current run has lasted.** The 12-month `|t|`
path: 4.1, 3.5, 3.1, 2.7, 2.3, 2.3, 2.1 through November 2022, then
1.1, 0.9, 0.7, 0.6 into March 2023, then 0.9, 1.0, 1.3, 1.6 and
between 1.4 and 1.9 for the following year. That is not a signal
flipping between two regimes; it is the vol sleeve's 2021–22 run
leaving the window month by month, then the 2023 run entering it. On
24 months the path decays monotonically from 3.3 to 0.8 over the whole
19 traded months, which is one event aging out of a window. The
statistic is high at the *end* of a run, because a run is what makes
two means separable, and here every sleeve's trailing mean is
negatively correlated with its next month: −0.35 for pairs, −0.22 for
the vol sleeve, −0.16 for momentum on the 12-month window. The
window's edge over 1/N averages −0.09% a month when `|t|` is above its
median and +0.18% a month when it is below. Separable means, on this
sample, are means about to converge.

**And it does not reproduce the chooser.** On the 12-month window the
gate at 1.0 agrees with the chooser's end of the dial in 14 of 25
months, a coin flip, and the best line (1.5) agrees in 18. At the two
dates the chooser switched it points the other way. In April 2023 the
chooser started trusting the window, and `|t|` was at its lowest of the
whole sample (0.6 to 1.0, March to May); those were the three best
months the window's mean ever had over 1/N, +3.1%, +1.5% and +2.0%. In
March 2024 the chooser stopped, and `|t|` was at its highest in a year
(1.85); the window's mean then lost to 1/N in seven of the next nine
months. The chooser was reading the realized record of each strength,
which is the window's mean lagged by its own payoff; the gate reads the
window. They are different clocks, and neither is a regime test.

The lines that beat 1/N on the 24-month window — 2.0 and 2.5 — need
saying, because they look like the rule working. They trust the window
in the first six to eight traded months only (May to October or
December 2023), when the 24-month window still held the whole of the
2021–22 vol run and the vol sleeve happened to pay again in 2023; 2.5
clears +2.01 because it stops trusting in November 2023, the month the
window's mean lost 2.3% to 1/N, and 2.0 does not. Under the implied
rule the same two lines, the same months. That is one event, caught by
a threshold placed where it ends, on a window the chooser had not yet
begun trading. On the months the chooser did trade (November 2023 on),
both lines are 1/N in every month, which is the whole reason they
agree with it 11 and 13 times out of 13.

So the prediction's first branch failed, and the reading at the end of
section 16 was wrong in a useful way. The section 3 statistic is a
description of the overlap — on 46 months in sample it says the two
sleeves differed, which was true — and it is not a forecast of the
next month, because on a trailing window it rises as a run lengthens
and this sample's runs end. The honest allocator is not "run the test,
then trust the window". On what is here, it is still 1/N, and the one
thing that would beat it by a point is a regime test nobody has.

### 18. Ask the market instead of the window, and find nothing tells 1/N apart

Reproduce with: `python multi_strategy.py` (section 19 of the printout)

Section 17's gate read the window and turned out to be a clock. The one
number here that is known on day one and is not built from the window is
the implied vol the vol sleeve sells on the first session of the month.
So this section gates on that instead, with the rule written down before
it was run:

> In a calm month the run the window recorded is still going, so hold the
> window's mean. In a stressed month the window is stale, so hold 1/N.

"Calm" is defined two ways, both fixed in advance with the line at zero:
`level`, this month's implied at or under the median of the previous
twelve, and `change`, implied down over the last three months.
`implied_gate_walk_forward` holds the same two endpoint books as section
17 on the same months. New this time: every gate is scored against 1/N
with `paired_sharpe_bootstrap`, a moving-block bootstrap (3-month blocks,
2,000 draws) of the Sharpe gap with both paths resampled together.

| | trailing, 24-mo | trailing, 12-mo | implied, 24-mo | implied, 12-mo |
|---|---|---|---|---|
| equal weight | +1.42 | +0.76 | +1.36 | +0.70 |
| calm gate, `level` | +0.48 | +0.80 | +0.43 | +0.70 |
| calm gate, `change` | +0.58 | +0.39 | +0.52 | +0.30 |
| stressed gate (inverted), `level` | +1.67 | +0.58 | +1.66 | +0.53 |
| stressed gate (inverted), `change` | +1.56 | +1.10 | +1.55 | +1.07 |
| a perfect switch | +2.39 | +2.13 | +2.41 | +2.01 |

**The prediction failed.** The calm gate is below 1/N in six of eight
cells and level with it in the other two (+0.80 against +0.76, bootstrap
P(not ahead) 0.50). On the 24-month windows it loses by close to a full
point.

**The inversion looks better and isn't distinguishable either.** Holding
the window's mean in *stressed* months reads +1.67 on the 24-month
window, and there is a story for it: when implied vol has just risen, the
premium the vol sleeve sells is richer, and the window's book is mostly
that sleeve. In the five stressed months the window beat 1/N by 1.0% a
month. But it is five months, and the bootstrap's 90% interval on the gap
is −0.29 to +0.55. No variant in either direction has an interval that
excludes zero.

That is the result: on 19 to 31 traded months, no day-one signal tried
here — the window's statistic in section 17, the market's implied vol in
this one — can be told apart from 1/N. The perfect-switch row says a
regime test would be worth about a point of Sharpe; the bootstrap says
this sample is too short to recognise one if it had been found.

### 19. Open the thirteen months nobody had seen, and find the first stress test since 2020 was the one the sample needed

Reproduce with: `python holdout.py` (its own file, on purpose; see below)

Every section above ends in November 2024, because that is where the vol
sleeve's cached P&L ends — the December 2024 option needed 21 trading days
the download did not have — while the other two sleeves run through
December 2025. So the allocator has been judged on 47 months with 13 more
sitting in two of the three files, and section 18 closed on the
observation that more months are the only thing that would let a test tell
signals apart.

`holdout.py` is not a section of `multi_strategy.py`, and that is the
design. The main study reads its vol sleeve from a cache that stops in
2024 and this file does not touch it, so nothing that chose a method above
can have seen 2025. The sleeve is re-run here on a download that goes a
month past 2025 — same trade, same spread, same anchor — and the
three-sleeve walk-forward of sections 11–18 (vol-targeted, capped at 5×,
24- and 12-month windows) is run on the extended panel, with every number
split three ways: the months the main study saw, the thirteen it did not,
and both. On the 215 months both series have, the re-run matches the
shipped one to 0.008 basis points — the P&L is per $100 of underlying, so
Yahoo's re-adjusted prices scale out — and on the 19 seen months the
walk-forward reproduces section 11's capped table to the digit, which is
the check that the only thing different here is the tape.

Written before it ran: (1) thirteen months will not tell any allocator
from 1/N; (2) the full-sample ranking will not change, 1/N stays ahead of
the window's max-Sharpe book; (3) April 2025, the first VIX-above-50 month
since March 2020, is taken worse by the optimizer than by 1/N — the 2022
shape from section 18.

**The sleeve's thirteen new months.** Sharpe +1.29 against +2.13 on the
history, eleven up months of thirteen, and April 2025 at −2.22% per $100,
which only one month of the previous 215 (March 2020) beats on the
downside:

| | 2024-12 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vol sleeve, % | −0.31 | +0.34 | +0.34 | +0.27 | **−2.22** | +0.42 | +0.66 | +0.82 | +0.74 | +0.62 | +0.27 | +0.93 | +1.18 |

**Sharpe, capped 5×, and the bootstrap gap to equal weight (90% interval,
P(not ahead)):**

| 24-month window | seen, 19 mo | holdout, 13 mo | all, 32 mo |
|---|---|---|---|
| equal weight | +2.67 | +1.34 | +1.84 |
| inverse vol | +2.46 [−0.53, +0.57] .69 | +0.91 [−0.90, −0.13] .99 | +1.56 [−0.55, −0.01] .96 |
| risk parity | +2.43 [−0.47, +0.35] .74 | +0.92 [−0.90, −0.12] .99 | +1.53 [−0.56, −0.06] .98 |
| HRP | +2.19 [−1.03, +0.87] .77 | +0.54 [−1.58, −0.23] .99 | +1.29 [−1.03, −0.06] .97 |
| min variance | +2.20 [−0.92, +0.66] .78 | +0.56 [−1.58, −0.21] .99 | +1.26 [−1.02, −0.12] .98 |
| max Sharpe | +2.26 [−1.52, +1.36] .75 | **+0.40** [−1.64, +0.68] .86 | +1.28 [−1.24, +0.37] .86 |

| 12-month window | seen, 31 mo | holdout, 13 mo | all, 44 mo |
|---|---|---|---|
| equal weight | +1.57 | +1.34 | +1.46 |
| inverse vol | +1.74 [−0.35, +0.63] .25 | +0.86 [−1.17, −0.21] 1.00 | +1.36 [−0.47, +0.24] .67 |
| risk parity | +1.58 [−0.41, +0.39] .41 | +0.90 [−1.12, −0.19] 1.00 | +1.28 [−0.49, +0.09] .85 |
| HRP | +1.74 [−0.73, +1.21] .32 | +0.54 [−1.85, −0.33] 1.00 | +1.23 [−0.87, +0.40] .72 |
| min variance | +1.38 [−1.00, +0.71] .55 | +0.61 [−1.77, −0.28] 1.00 | +1.07 [−0.97, +0.12] .88 |
| max Sharpe | +1.71 [−1.17, +1.52] .44 | **+0.18** [−2.06, +0.29] .91 | +0.91 [−1.32, +0.74] .77 |

**Prediction 3 held, and it is the month that matters.** Going into April
2025 the max-Sharpe book had 75% of its weight on the vol sleeve on the
24-month window and 90% on the 12-month one — it had been 93–95% in
December and January — because the window's mean belonged to the sleeve
that had been winning. April cost it −7.2% and −9.6% in the month against
−1.8% for equal weight, which held a third of a sleeve that lost 2.2% per
$100 at the 5× cap, −11% on the sleeve. That is section 18's 2022 to the shape: a calm
stretch, a window that concentrates, one month that charges for it. The
sample now has two such months instead of one, and the optimizer took
both the same way.

**Prediction 1 failed, which is the surprise.** On the thirteen months the
four risk-based rules are behind 1/N with intervals that exclude zero at
both windows — not because of April, which they took only a little worse
than 1/N (37–41% on the sleeve against 33%), but because of what they did
*after* it. The row of weights on the vol sleeve tells it: inverse vol and
risk parity hold 37% going into April, 27% in May, 25% from July on; HRP
and min variance go from 41% to 22% to 17–19%. The sleeve's worst month
raised its trailing variance, the risk-based rules did what they are
built to do and cut it, and the sleeve then had eight up months in a row,
+0.4% to +1.2% per $100, its best run in the sample. Every risk-based
book lagged 1/N in every one of those months. De-risk after the loss, miss
the recovery — the rule a risk-based allocator cannot help following, on
a sleeve whose losses and recoveries both come from the same place. Equal
weight held a third throughout and had the best holdout of the six.

Thirteen months is thirteen months, and a block bootstrap on four blocks
is not a proof; the honest reading of the interval is that the gap is
large and every scheme lost it in the same direction for the same reason,
not that the rules are refuted. But the second half of section 18's
closing sentence — that the sample was too short to recognise a signal —
now has a counterexample: a sample this short *did* separate the
risk-based rules from 1/N, because the separating event is a single
mechanism acting over eight consecutive months, not a mean to be
estimated.

**Prediction 2 held, and widened.** On the whole 32 or 44 months 1/N is
ahead of every rule on both windows; the gap to max Sharpe is +0.56 and
+0.55 against +0.41 and −0.14 on the seen months alone, and the 24-month
window now puts 1/N ahead of the four risk-based rules with intervals
that just exclude zero. Max Sharpe's own interval still straddles it, as
it has in every section since 11: it is the noisiest book here, and the
noise is the window.

What this does not do: the extension is the vol sleeve only — the other
two already ran through 2025 — and the section 12 implied-vol sizing, the
section 15 shrinkage dial and the section 17–18 gates are not re-run on
the new months; they are the next things to open. The panel's capped
leverage and the 36-month vol windows are as shipped. And one stress
month is one stress month: the finding is that it repeated the first
one's shape, not that the next will.

### 20. Sweep the window the cut was made on, and find one month was worth twenty-six — no window the panel can hold dilutes it, and the ones that shipped were the worst two

Reproduce with: `python holdout.py` (the sweep is written beside the
section 19 study, in the same results file)

Section 19's finding was a mechanism: the four risk-based rules cut the
vol sleeve after April and lagged 1/N through the eight up months that
followed. A cut like that is one month entering a variance estimate, so its
size should be a question of how long the window is — April is one month
in six or one in forty-two. The walk-forward is re-run on the extended
panel at every window from 6 to 42 months (the panel is 56 months, and 42
is the longest that still trades the 13 holdout months), and each book's
holdout is read three ways: what it held going into the sleeve's worst
month, how much it cut the month after, and how many of the eight months
after that it finished behind equal weight. Section 19's 12 and 24 sit in
the middle of the sweep.

Written before it ran: (1) the cut shrinks with the window roughly as one
over it, for all four risk-based rules — at 6 months April is a sixth of
the variance and the weight should roughly halve, at 42 it is a
forty-second and the weight after should be within a few points of the
weight before; (2) the holdout Sharpe gap to 1/N shrinks toward zero as
the window lengthens and stays negative at every window, because any
window that includes April cuts something and 1/N cuts nothing; (3) max
Sharpe's weight going in has no clean prediction, since it comes off the
mean, but the 6-month window — October to March, the sleeve's best run —
should be the heaviest, and its April loss goes with the weight.

**Weight on the vol sleeve going into April 2025 → the month after, and
the cut in points:**

| window | inverse vol | risk parity | HRP | min variance | max Sharpe |
|---|---|---|---|---|---|
| 6 mo | 37% → 22% (16) | 38% → 24% (14) | 42% → 14% (28) | 42% → 17% (24) | 98% → 0% (98) |
| 12 mo | 33% → 22% (11) | 33% → 22% (11) | 32% → 14% (18) | 32% → 14% (18) | 90% → 12% (78) |
| 18 mo | 35% → 24% (11) | 35% → 24% (11) | 36% → 16% (20) | 36% → 16% (20) | 75% → 17% (57) |
| 24 mo | 37% → 27% (10) | 37% → 27% (10) | 41% → 22% (19) | 41% → 22% (19) | 75% → 36% (39) |
| 36 mo | 42% → 32% (10) | 41% → 32% (9) | 50% → 30% (20) | 48% → 30% (18) | 92% → 70% (22) |
| 42 mo | 42% → 32% (9) | 40% → 32% (8) | 49% → 31% (19) | 48% → 31% (17) | 95% → 81% (14) |

**Prediction 1 failed, and the reason is the size of the month.** The cut
at 42 months is 0.6 to 0.7 of the cut at 6, not the 0.14 that one-over-
the-window would give. April was −11.1% on the capped sleeve, and its
square is 26 times the mean square of the 47 months before it: one month
worth twenty-six ordinary ones. The sleeve's vol estimate goes ×2.32 the
month April enters a six-month window, which makes the one month four
fifths of that window's variance, and ×1.46 when it enters a 42-month one,
which still makes it half. To get April down to a tenth of the variance
would take a window of about 230 months — nineteen years, the whole of the
sleeve's history from 2007 — and the longest the panel can hold is three
and a half. The cut does not shrink with the window because the
window is not the quantity that sets it; the ratio of the month to an
ordinary one is, and no window in reach changes that ratio much. What the
window does change is the weight *going in*: the long windows have more of
the sleeve's calm 2023–24 in them and hold more of it — 49% at 42 months
against 42% at 6 for HRP — so they lose more in April (−4.3% against
−3.3%) for the same reason they cut less after it.

**April 2025, months behind 1/N of the eight after it, and the holdout
Sharpe gap to equal weight [bootstrap 90%]:**

| window | inverse vol | risk parity | HRP | min variance | max Sharpe |
|---|---|---|---|---|---|
| 6 mo | −2.5% · 5/8 · −0.36 [−1.11, −0.16] | −2.6% · 5/8 · −0.28 [−0.83, −0.11] | −3.3% · 5/8 · −0.54 [−1.56, −0.23] | −3.3% · 5/8 · −0.44 [−1.40, −0.14] | −10.8% · 4/8 · −1.04 [−2.15, −0.03] |
| 12 mo | −1.8% · 7/8 · −0.48 [−1.17, −0.21] | −1.8% · 7/8 · −0.45 [−1.12, −0.19] | −1.8% · 7/8 · −0.80 [−1.85, −0.33] | −1.8% · 7/8 · −0.74 [−1.77, −0.28] | −9.5% · 2/8 · −1.16 [−2.06, +0.29] |
| 18 mo | −2.3% · 7/8 · −0.45 [−1.02, −0.14] | −2.3% · 7/8 · −0.44 [−1.01, −0.13] | −2.6% · 7/8 · −0.79 [−1.72, −0.24] | −2.6% · 7/8 · −0.77 [−1.72, −0.21] | −7.2% · 2/8 · −0.91 [−1.70, +0.38] |
| 24 mo | −2.5% · 7/8 · −0.43 [−0.90, −0.13] | −2.5% · 7/8 · −0.42 [−0.90, −0.12] | −3.1% · 7/8 · −0.80 [−1.58, −0.23] | −3.1% · 7/8 · −0.79 [−1.58, −0.21] | −7.2% · 2/8 · −0.94 [−1.64, +0.68] |
| 36 mo | −3.1% · 7/8 · −0.27 [−0.65, +0.19] | −3.0% · 7/8 · −0.26 [−0.60, +0.14] | −4.3% · 7/8 · −0.55 [−1.11, +0.29] | −4.1% · 7/8 · −0.52 [−1.06, +0.20] | −9.8% · 0/8 · −0.36 [−1.09, +5.01] |
| 42 mo | −3.1% · 6/8 · −0.25 [−0.62, +0.20] | −2.9% · 6/8 · −0.23 [−0.56, +0.15] | −4.3% · 6/8 · −0.51 [−1.07, +0.33] | −4.0% · 6/8 · −0.47 [−1.01, +0.24] | −10.2% · 0/8 · −0.34 [−1.06, +5.97] |

(Equal weight: −1.8% in April, 0/8 behind itself, gap zero.)

**Prediction 2 held, but the shape is a hump, not a slope.** The gap to
1/N is negative at every window for every rule, as it had to be. It closes
with the window for three of the four — inverse vol −0.36 at 6 months,
−0.48 at 12, −0.25 at 42 — and is flat for min variance, whose best window
is 6. But the path between the ends is the finding: the gap is *widest* at
12 to 24 months, which are the two windows section 19 ran and the two
every section since 11 has used. At 6 months the rules cut hardest — HRP
to 7% of the book at the bottom — and then April rolled out of the window
in October and the weight came back to 62%; the short window forgets as
fast as it panics, and on the eight months after April the four rules
finished within 1.3% of 1/N, three of them ahead of it. At 36 and 42 months the rules barely cut, held 28–32%
through the recovery, and finished 0.3–1.0% behind. At 12 to 24 months
the window is long enough to remember April all year and short enough
for April to be most of what it remembers, and the books finished 2.2% to
5.2% behind on the recovery, lagging 1/N in seven of the eight months at
every one of the three. The bootstrap says the same thing from the other
side: at 12, 18 and 24 months every risk-based interval excludes zero; at
36 and 42 every one straddles it. Section 19's "thirteen months *did*
separate the rules from 1/N" was true of the windows it ran, and those
were the windows at which the separation is largest.

**Prediction 3 held, and the long-window optimizer is the other hump.**
Max Sharpe is heaviest in the sleeve at 6 months, 98%, and April takes
−10.8% off it; the cut is to zero. At 36 and 42 months it goes in at
92–95% — the mean over three years belongs to the sleeve as surely as the
mean over six months does — takes −9.8% and −10.2%, and then cuts only to
70–81%, because one month moves a 42-month mean by a fortieth of itself.
It holds 77–80% through the recovery, finishes 12.3% *ahead* of 1/N on
the eight months after April, 0/8 behind, and its holdout Sharpe gap is
−0.34, the smallest in its row — with an interval of [−1.06, +5.97] that
says what fourteen traded months of a 95%-concentrated book are worth as
evidence. The optimizer at a long window is the one book here that took
the whole of April and the whole of the recovery; it was still behind
equal weight on the thirteen months, because April was −10% and the
recovery was +23% on a book that had started 10% down.

So: the cut is not a window-length question, because the month that made
it was worth twenty-six ordinary months and no window short of two decades
makes that small. The window sets how long the cut *lasts* — six months at
6, all year at 12 to 42 — and how much the book held going in, and the
two windows this repository has used since section 11 are the ones at
which the cut lasted all year on a book that was not large to begin with.
That is not a reason to change the window; it is a reason to know that
"the risk-based rules lag 1/N after a stress month" is, on this sample, a
statement about a window of one to two years, and that at three the rules
and 1/N are thirteen months apart and the bootstrap cannot tell them
apart.

What this does not do: the sweep is on the allocator's window only — the
sleeves' own 36-month vol-targeting window, which also de-levers the vol
sleeve after April inside the panel, is as shipped at every row, and is
the next dial. The 36- and 42-month rows trade 20 and 14 months in all,
so their seen-sample figures are not worth reporting and are not; the
holdout is the same 13 months in every row. And a hump in six points is a
hump in six points: the 12-to-24 trough is three windows wide and the
ends are one each.

### 21. Sweep the window the sleeve sizes itself on, and find the dial was pinned — the 5× cap binds going into April at every window, and at the shipped one it never lets go

Reproduce with: `python holdout.py` (written beside sections 19 and 20 in
the same results file)

Section 20 closed on the other dial. Before the allocator sees the vol
sleeve, the sleeve sizes itself: section 12 scales every month by a 10%
target over its trailing vol, on a 36-month window, capped at 5×. So April
2025 enters two variance estimates, the sleeve's and the allocator's, and
section 20 only swept the second. Here the sleeve's window is run at 6,
12, 24, 36 and 60 months — the sleeve has history from 2007, so five years
is available before the panel starts in 2021 — with the allocator's held
at the shipped 24, and the thing read is the product the earlier sections
never wrote down: each book's *exposure* to the raw strategy, the
allocator's weight times the sleeve's leverage, going into April and the
month after.

Written before it ran: (1) the sleeve's own cut is set by the same ratio
section 20 found — April worth k ordinary months of variance moves the
estimate by √((w − 1 + k) / w) and the leverage by the inverse — so the
sleeve should cut itself by about 56% at 6 months, 43% at 12, 30% at 24,
23% at 36 and 16% at 60, and nothing the allocator does can put that back;
(2) equal weight is not immune: sections 19 and 20 said it "cuts nothing",
and it cuts no *weight*, but the sleeve under it cut itself by a quarter at
the shipped window, so every book's exposure fell by at least that and the
risk-based books' by that compounded with their own, roughly half at
36/24; (3) the window sets what the sleeve took into April — a short
window is the calm of late 2024 and levers up into it, a long one still
remembers 2022 — so the scaled April loss is largest at 6 months and the
sleeve's own holdout Sharpe rises with the window; (4) the allocator's cut,
as a share of its weight, is deepest at the shortest sleeve window, because
the April its variance sees is the scaled one.

**The sleeve by itself, going into April 2025 and out of it** — the vol it
saw, the leverage the target asks for, the leverage the cap allows, its own
cut (and what the ratio predicted), how often the target asks for more than
the cap, and the scaled sleeve's April, recovery and holdout Sharpe:

| window | vol in | asks | gets | vol out | asks | gets | own cut | predicted | cap binds (panel / holdout) | April | 8 months after | holdout Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 mo | 1.57% | 6.4× | 5.0× | 3.64% | 2.7× | 2.7× | 45% | 46% | 84% / 38% | −11.1% | +21.6% | +0.79 |
| 12 mo | 1.69% | 5.9× | 5.0× | 2.98% | 3.4× | 3.4× | 33% | 36% | 86% / 38% | −11.1% | +20.8% | +0.79 |
| 24 mo | 1.33% | 7.5× | 5.0× | 2.13% | 4.7× | 4.7× | 6% | 28% | 66% / 38% | −11.1% | +28.6% | +1.16 |
| 36 mo | 1.27% | 7.9× | 5.0× | 1.89% | 5.3× | 5.0× | **0%** | 24% | 59% / **100%** | −11.1% | +31.9% | +1.29 |
| 60 mo | 1.77% | 5.6× | 5.0× | 2.11% | 4.7× | 4.7× | 5% | 12% | 4% / 15% | −11.1% | +31.4% | +1.24 |

**The dial was pinned.** The vol sleeve has made 1.9% a year of volatility
over its whole history, and a 10% target on 1.9% asks for 5.2×. So the cap
is not an edge case of the vol targeting on this sleeve; it is the usual
case — the sleeve asks for more than 5× in 59% of the panel's months at the
shipped window (section 12 had it at 47% on the shorter panel) and in
every one of the 13 holdout months. Going into April the sleeve was at the
cap at all five windows: the 36-month estimate was 1.27% and asked for
7.9×, the 60-month 1.77% and asked for 5.6×, and both got 5.0×. So the
window set nothing about April. The sleeve went in at 5× whatever the
window and lost 11.1% whatever the window, and prediction 3's "largest at
6 months, smallest at 60" is wrong because the five numbers are the same
number. Section 20's closing line — that the sleeve's own 36-month window
"also de-levers the vol sleeve after April" — is wrong too, and it is the
more useful miss: at 36 months the estimate after April is 1.89%, which
asks for 5.3×, which is still over the cap, so the sleeve the shipped
settings traded did not de-lever at all. Its own cut was zero. The one
sleeve-side cut on the sweep is at the short windows, where April pushes
the estimate over 2% and the cap lets go — 2.7× at 6 months, 3.4× at 12 —
and there the ratio's prediction is right to within a point, 45% against
46% and 33% against 36%. The ratio was right about the estimate at every
window; what it did not know is that the estimate was not the leverage.

**Each book's exposure to the raw strategy, weight × leverage, going into
April → the month after, and the cut as a share:**

| window | equal weight | inverse vol | HRP | min variance | max Sharpe |
|---|---|---|---|---|---|
| 6 mo | 1.67 → 0.92 (45%) | 1.88 → 0.76 (60%) | 2.10 → 0.61 (71%) | 2.10 → 0.61 (71%) | 3.74 → 0.97 (74%) |
| 12 mo | 1.67 → 1.12 (33%) | 1.87 → 0.92 (51%) | 2.07 → 0.74 (64%) | 2.07 → 0.74 (64%) | 3.73 → 1.19 (68%) |
| 24 mo | 1.67 → 1.56 (6%) | 1.87 → 1.29 (31%) | 2.07 → 1.04 (50%) | 2.07 → 1.04 (50%) | 3.73 → 1.67 (55%) |
| 36 mo | 1.67 → 1.67 (**0%**) | 1.87 → 1.37 (26%) | 2.07 → 1.10 (47%) | 2.07 → 1.10 (47%) | 3.73 → 1.78 (52%) |
| 60 mo | 1.67 → 1.58 (5%) | 2.04 → 1.35 (34%) | 2.42 → 1.13 (53%) | 2.42 → 1.13 (53%) | 3.86 → 1.51 (61%) |

(Risk parity is inverse vol to the second decimal at every window; it is
in the results file.)

**Prediction 2 was right about the arithmetic and wrong about the number.**
Equal weight's exposure cut is the sleeve's own cut at every window, to
the sixth decimal — it has to be, a third of the book times whatever the
sleeve does — and every risk-based book's cut is above it at every window,
because it is the sleeve's cut compounded with the allocator's. But at the
shipped 36/24 the sleeve's cut was zero, so equal weight's exposure after
April was its exposure before, 1.67 raw dollars per dollar of book, and
"1/N cuts nothing" was literally true at the settings that shipped rather
than true only of the weight. The compounding is visible where the cap
lets go: at 6 months inverse vol keeps 73% of its weight and 55% of its
leverage and ends with 40% of its exposure, HRP 53% of its weight and
29% of its exposure. The quarter that prediction 2 attributed to the
sleeve at 36 months went into the risk-based books' 47% as zero; all 47
points of it are the allocator's.

**Prediction 4 fails for the same reason.** The allocator's cut as a share
of its weight is 26–27% for inverse vol and 47% for HRP at every window
from 6 to 36, and deepest at 60 (30% and 51%), not at 6: the April the
allocator's variance sees is the scaled one, the scaled April is −11.1% at
every window because the leverage into it was 5× at every window, and so
the allocator sees the same month whatever the sleeve's window and cuts
the same share. The 60-month row is the one row the cap mostly does not
bind on (4% of the panel), so its scaled series has a different history
behind April, and the allocator holds more going in (2.42 against 2.07 for
HRP) and cuts more after.

**And the sleeve's holdout Sharpe is best at 36 months, not 60, with the
same five Aprils.** The window decides the recovery: at 6 and 12 months
the sleeve has de-levered itself to 2.7× and 3.4× for the eight up months
and takes +21–22% out of them; at 36 it is still at 5× and takes +31.9%;
at 60 the estimate stays over 2% and it runs the recovery at 4.7× for
+31.4%. Prediction 3's "rises with the window" is a hump with the shipped
window on top, and the reason is not that 36 months is a good estimate —
it is that 36 months is the window at which the cap binds through the
whole holdout, so the sleeve that "targets 10%" ran a fixed 5× through
April and the recovery alike. Which is the finding, put plainly: at the
settings sections 12 through 20 shipped, the vol sleeve's vol targeting
is a 5× fixed leverage with a floor on the estimate, and in the thirteen
holdout months the floor never came off. The cut after April was the
allocator's and only the allocator's, and section 20's sweep of the
allocator's window was, as it happens, the sweep of the only dial that
was turning.

So: the sleeve's window is not the next dial, because the cap is standing
on it. Every number sections 19 and 20 report about the risk-based rules
cutting after April is a number about those rules alone, and the sleeve
under 1/N was the same 5× sleeve throughout. The window would matter at a
lower target, a higher cap, or on a sleeve with more vol in it, and in all
three the ratio in section 20 says what it would do.

What this does not do: the sweep holds the allocator at 24 months and the
momentum sleeve at 36, ~~and it does not move the target or the cap, which
is what would unpin the dial — a 5% target asks for 2.6× on this sleeve
and would bind rarely, and that is the obvious next row.~~ Section 22
moves both. And a sleeve
that runs at a fixed 5× through a month the VIX printed 50 in is a
statement about the cap's size as much as the window's: section 12
chose 5× against a prime broker's 16×, and this is the section that says
what the number was doing.

### 22. Unpin the dial, and find the ratio was written on the wrong variance — the sleeve cuts itself ten points more than section 20 said, because the estimator throws away the mean, and a Sharpe-2 sleeve keeps a third of its variance there

Reproduce with: `python holdout.py` (written beside sections 19–21 in the
same results file)

Section 21 found the sleeve's window set nothing because the 5× cap was
standing on it. This takes the cap off, two ways, and runs the same
sweep: the shipped 10% target at a 10× cap and uncapped, and a 5% target
at the shipped 5× and at 10×. The target and the cap are the book's and
move every sleeve, so each row is still a book against a book. Four
predictions, written first: (1) with the cap off going in and coming
out, the sleeve's own cut is section 20's ratio within five points at
every window — the 46/36/28/24/12% section 21 predicted and could not
see; (2) the hump goes, and the sleeve's holdout Sharpe rises with the
window as section 21's prediction 3 said; (3) the April is worse at 10× —
7.9× into it instead of 5× at the shipped window, about −17% against
−11% — so the allocator cuts deeper than section 21's 47% at every
window; (4) nothing here rescues the risk-based books from 1/N.

Three of the four failed, and the fourth held.

**The sleeve by itself, at each setting** — leverage into April and out
of it, the cut it made on its own, its scaled April, the eight months
after, and its holdout Sharpe. The settings are scale-invariant in pairs:
5% / 5× is 10% / 10× to the digit and 5% / 10× is 10% / uncapped except
at 6 months, because halving the target and halving the cap is the same
sleeve, so only the three distinct rows are shown.

| window | 10% / 5× (shipped) | | | | 10% / 10× | | | | 10% / uncapped | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | in → out | own cut | April / after | Sharpe | in → out | own cut | April / after | Sharpe | in → out | own cut | April / after | Sharpe |
| 6 mo | 5.0 → 2.7× | 45% | −11.1% / +21.6% | +0.79 | 6.4 → 2.7× | 57% | −14.1% / +34.1% | +0.90 | 6.4 → 2.7× | 57% | −14.1% / +42.9% | +1.05 |
| 12 mo | 5.0 → 3.4× | 33% | −11.1% / +20.8% | +0.79 | 5.9 → 3.4× | 43% | −13.2% / +20.8% | +0.59 | 5.9 → 3.4× | 43% | −13.2% / +20.8% | +0.59 |
| 24 mo | 5.0 → 4.7× | 6% | −11.1% / +28.6% | +1.16 | 7.5 → 4.7× | 37% | −16.6% / +28.6% | +0.65 | 7.5 → 4.7× | 37% | −16.6% / +28.6% | +0.65 |
| 36 mo | 5.0 → 5.0× | 0% | −11.1% / +31.9% | **+1.29** | 7.9 → 5.3× | 33% | −17.4% / +33.8% | +0.76 | 7.9 → 5.3× | 33% | −17.4% / +33.8% | +0.76 |
| 60 mo | 5.0 → 4.7× | 5% | −11.1% / +31.4% | +1.24 | 5.6 → 4.7× | 16% | −12.5% / +31.4% | +1.06 | 5.6 → 4.7× | 16% | −12.5% / +31.4% | +1.06 |

The cap binds in 84 / 86 / 66 / 59 / 4% of panel months at the shipped
setting, in 32 / 14 / 2 / 0 / 0% at 10×, and nowhere uncapped. The 60-month
row barely moves between settings because the cap barely bound there to
begin with.

**Prediction 1 failed, and section 21's "within a point" was the cap.**
Unpinned, the sleeve cuts itself by 57 / 43 / 37 / 33 / 16% at 6 / 12 /
24 / 36 / 60 months. The ratio said 46 / 36 / 28 / 24 / 12. It is under
by eight to eleven points at every window but 60, and it was under in
section 21 too: the measured vol multiplier there was 2.32 at 6 months
against the ratio's 1.84, 1.49 at 36 against 1.32. The agreement section
21 reported at 6 and 12 months — 45% against 46%, 33% against 36% — was
1 − 2.75 / 5 and 1 − 3.36 / 5, the capped leverage going in over the
uncapped leverage coming out, and that happened to land near the ratio.
Take the cap off the numerator and the cut is 1 − 2.75 / 6.38, which is
57%.

The ratio is wrong because it was written on the mean square and the
sleeve sizes itself on the sample variance. `trailing_vol()` is
`rolling(window).std(ddof=1)`, which subtracts the window's mean, and
this sleeve has a Sharpe of 2: its monthly mean is about 0.6 of its
monthly standard deviation, so the mean is a third of its mean square.
Subtract it and the ordinary month April is measured against shrinks by
a third, and April is worth more of them — 33 instead of 15 at 6 months,
25 instead of 18 at 12, 41 instead of 23 at 24, 44 instead of 28 at 36.
Put the demeaned k into the same formula and the multiplier is 1.74 /
1.64 / 1.48 / 1.20 at 12 / 24 / 36 / 60 months against the measured
1.77 / 1.60 / 1.49 / 1.20. At 6 months it overshoots, 2.52 against 2.32,
because a six-month mean moves when April enters it, which the formula
holds fixed; everywhere else the ratio is right once it is given the
variance the sleeve actually uses. So section 20's "one month was worth
twenty-six" is the mean-square figure; on the estimator the sleeve
sizes on, April 2025 was worth forty-four ordinary months at the
shipped window. A sleeve that makes its volatility in its mean carries a
third of its variance where the vol estimator cannot see it, and loses
that third the month a loss arrives.

**Prediction 2 failed: the hump did not go, it moved.** Unpinned, the
sleeve's holdout Sharpe is +1.05 / +0.59 / +0.65 / +0.76 / +1.06 — a
trough at 12 months, not a line rising to 60. The two ends are the two
ways to survive April: a 6-month window cuts hardest (57%) and then
forgets April by October, re-levers, and takes +42.9% out of the
recovery; a 60-month window never levered up much to begin with (5.6×
into April, −12.5%) and barely cuts (16%). The windows between cut by a
third and remember it all year, which is section 20's finding about the
allocator's window now standing on the sleeve's own: 12 to 36 months is
long enough to carry April through the whole recovery and short enough
for April to be most of what is carried. And every unpinned row is
below the shipped one except 6 months. The cap was not only pinning the
dial; at 36 months it was holding the sleeve at 5× through an April the
target would have sent it into at 7.9×, and the +1.29 section 21 called
the top of the hump was the cap's.

**Prediction 3 failed where the sleeve had already cut itself.** The
allocator's cut as a share of its HRP weight, shipped against unpinned:

| sleeve window | 6 | 12 | 24 | 36 | 60 |
|---|---|---|---|---|---|
| shipped, 10% / 5× | 47% | 47% | 47% | 47% | 51% |
| 10% / uncapped | **20%** | **22%** | 47% | 58% | 56% |
| HRP weight into April, shipped → uncapped | 0.42 → 0.11 | 0.41 → 0.12 | 0.41 → 0.19 | 0.41 → 0.27 | 0.48 → 0.50 |

Deeper at 24, 36 and 60, as predicted, and the deepest cut on the whole
sweep is now at the shipped 36 months, 58%, where the sleeve went in at
7.9× and handed the allocator a −17.4% month that is 49 ordinary months
of the scaled series' 24-month variance. But at 6 and 12 months the
allocator cut *less* — 20% and 22% — and the reason is in the third row.
Uncapped on a 6-month window, the sleeve's leverage swings between 2.7×
and 6.4× with the calm of each half-year, and the "10% target" sleeve
the allocator was handed ran at 16.7% of trailing vol going into April.
The allocator had already given it 0.11 of the book instead of 0.42,
and a −14.1% month in a series that volatile is twelve ordinary months,
not forty-nine. The sleeve's own dial and the allocator's are not two
cuts that compound; the first changes what the second is looking at.
Section 21 found the risk-based books' exposure cut was the allocator's
alone, 47% at every window, because the sleeve's was zero. Unpinned it
is 66 / 56 / 67 / 72 / 63% for HRP — the sleeve's 57% and the allocator's
20% at 6 months, the sleeve's 33% and the allocator's 58% at 36 — and
the shipped window is now where the book cuts most.

**Prediction 4 held.** Every risk-based book is behind equal weight at
every window at every setting: the HRP gap is −0.66 / −0.42 / −0.57 /
−0.76 / −0.92 uncapped against −0.60 / −0.60 / −0.75 / −0.80 / −0.86
shipped. Unpinning the dial changed how the sleeve sizes itself and how
hard the allocator cut it, and in no row did that make cutting it the
right call: the eight months after April were up at every setting, and
the book that held on took them.

So: the sleeve's window does turn once the cap comes off, and what it
sets is the shape section 20 found on the other window — a short window
forgets and re-levers, a long one never levered, and the ones between
carry the month. The ratio that predicts the cut is section 20's with
one correction, the variance the sleeve actually sizes on, and that
correction is not small on a sleeve like this one: a third of its
variance is its mean, and the estimator starts from the other two
thirds. And the cap, which section 21 found was pinning the dial, was
also the best setting on the sweep — not because 5× is a good estimate
of anything, but because the target would have sent a 1.9%-vol sleeve
into a VIX-50 month at eight times, and the cap would not let it.

What this does not do: the allocator stays at 24 months and the momentum
sleeve at 36 throughout; the five settings are the vol target and the
cap, not the estimator — ~~an EWMA, or a mean-square estimator that keeps
the third the sample variance throws away, is the row this section
points at;~~ section 23 runs both; and the 6-month overshoot (2.52
predicted against 2.32) is left as the formula's error, not corrected
for the moving mean.

### 23. Keep the mean, and find the ratio counts the month that comes in and not the month that goes out — on the mean square the formula is exact once the month leaving the window is in it, and an EWMA with the same weight on April is a different sleeve, because matching the newest month doubles the memory

Reproduce with: `python holdout.py --estimator` (written beside sections
19–22 in the same results file, without re-running them)

Section 22 found the ratio that predicts the sleeve's own cut after April
was written on the mean square while the sleeve sizes on a sample standard
deviation, which subtracts the mean first, and that a Sharpe-2 sleeve keeps
a third of its variance there. This runs the same sweep with the sleeve
sizing on an estimator that keeps the mean, two ways: a root mean square
over the same window (`trailing_rms_vol`), and a RiskMetrics EWMA
(`ewma_vol`) with λ = 1 − 1/w, so the newest month carries the weight it
would in a w-month window — the weight the ratio acts on — and the older
ones decay instead of dropping off a cliff; its half-life is w ln 2
months, 25 at the shipped 36. Two settings from section 22, the ones
where the cap is off the leverage going into April: 10% / 10× and
5% / 10×. The second is the first at half the leverage wherever the cap
does not bind, which on the two new estimators is everywhere, so the
tables show the first and the second is in the results file. Five
predictions, written first: (1) on the rms estimator the original ratio
is right — its k *is* the mean-square k — so the sleeve's own cut is
within three points of section 20's 46 / 36 / 28 / 24 / 12% at every
window, six months included, because this estimator has no mean to move;
(2) the rms sleeve is a smaller sleeve, the vol about 15% higher and the
leverage 13% lower at every window, so a shallower April and a holdout
Sharpe within 0.10 of the std row; (3) the EWMA cuts what the rms window
cuts, within two points, because April enters both at 1/w; (4) and then
holds on — the window drops April after w months and the EWMA only decays
it, so at the 6- and 12-month equivalents the EWMA re-levers less and its
Sharpe is below the window's, and within 0.05 of it at 24 months and up;
(5) the allocator barely notices, its HRP cut within five points of the
std row at every window on both.

One held, on its first half. The other four failed, and three of them
failed because the formula was missing a term it is now given.

**The sleeve by itself at 10% / 10×** — the ratio as section 20 wrote it,
section 22's demeaned correction, and then for each estimator the cut the
sleeve made on its own after April and the vol multiplier it was made
from, and the leverage it took into April:

| window | ratio | demeaned | std cut | × | rms cut | × | ewma cut | × | std in | rms in | ewma in |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 mo | 46% | 60% | 57% | 2.32 | 42% | 1.72 | 52% | 2.10 | 6.4× | 5.1× | 6.1× |
| 12 mo | 36% | 42% | 43% | 1.77 | 37% | 1.59 | 38% | 1.62 | 5.9× | 5.6× | 5.9× |
| 24 mo | 28% | 39% | 37% | 1.60 | 26% | 1.34 | 21% | 1.27 | 7.5× | 6.3× | 5.2× |
| 36 mo | 24% | 33% | 33% | 1.49 | 25% | 1.33 | 14% | 1.16 | 7.9× | 6.8× | 4.8× |
| 60 mo | 12% | 20% | 16% | 1.20 | 7% | 1.07 | 8% | 1.08 | 5.7× | 4.3× | 4.4× |

The scaled April, the holdout Sharpe, and the allocator's HRP cut as a
share of its weight:

| window | std April | Sharpe | rms April | Sharpe | ewma April | Sharpe | std HRP cut | rms | ewma |
|---|---|---|---|---|---|---|---|---|---|
| 6 mo | −14.1% | +0.90 | −11.3% | +0.74 | −13.4% | +0.57 | 38% | 24% | 40% |
| 12 mo | −13.2% | +0.59 | −12.3% | +0.68 | −13.1% | +0.73 | 34% | 31% | 48% |
| 24 mo | −16.6% | +0.65 | −13.9% | +0.84 | −11.5% | +0.98 | 49% | 46% | 49% |
| 36 mo | −17.4% | +0.76 | −15.1% | +0.87 | −10.6% | **+1.10** | 58% | 57% | 47% |
| 60 mo | −12.5% | +1.06 | −9.5% | +1.22 | −9.7% | +1.18 | 56% | 45% | 44% |

The 10× cap binds in 32 / 14 / 2 / 0 / 0% of panel months on the sample
std, 21 / 5 / 0 / 0 / 0% on the rms, and 5 / 0 / 0 / 0 / 0% on the EWMA.

**Prediction 1 failed at two windows, and the reason makes it exact at
all five.** The rms cut is 42 / 37 / 26 / 25 / 7% against the ratio's
46 / 36 / 28 / 24 / 12. Within a point at 12 and 36, four points under at
6, five under at 60. The ratio writes the estimate after April as
(w − 1 + k) / w times the estimate before: w − 1 ordinary months and one
April. But a window is a queue, and when April comes in, the month w
months before it goes out, and the formula has that month down as
ordinary. For a window that is a whole number of years that month is an
earlier April: 12 months drops April 2024 (+0.01%, nothing), 36 drops
April 2022 (−0.06%, nothing), and those are the two windows where the
ratio is within a point. 24 drops April 2023, +0.92%, four ordinary months
of the window's mean square; 60 drops April 2020, +0.97%, the month after
the crash, two of them; and 6 drops October 2024, +1.08% into the
election, three and a half. Put the month going out in the formula — the estimate
after is 1 + (k − k<sub>out</sub>) / w times the estimate before — and the
multiplier is 1.72 / 1.59 / 1.34 / 1.33 / 1.07 against the measured
1.72 / 1.59 / 1.34 / 1.33 / 1.07. Not close: the same number, because on
the mean square that is the whole arithmetic. (The 60-month row has a
second thing in it: section 21's 12% was computed on the fifty months the
panel holds, where April is 18 ordinary months; on the sixty the sleeve's
own window reaches, back to April 2020, it is 11, and the formula without
the month going out says 7.4%.) The sample std has no exact form, because
its mean moves too; section 22's demeaned k is within three points of it
at the same three windows the mean-square ratio is within three of the
rms.

**Prediction 2 held on the leverage and failed on the Sharpe.** The rms
sleeve went into April at 0.80 / 0.94 / 0.84 / 0.87 / 0.76 of the std
sleeve's leverage — lower at every window, as predicted, but not by a
flat 13%, because "a third of the variance" was the whole-history figure
(26% of the mean square since 2007) and window by window the mean's share
going into April was 47 / 19 / 32 / 27 / 43%, a fifth to a half. The
12-month window had the mixed second half of 2024 in it and almost no
mean; the 6- and 60-month windows were the sleeve's best runs. And the
holdout Sharpe is not within 0.10 anywhere but 12 months: the rms row is
0.09 to 0.19 *better* at 12, 24, 36 and 60, and 0.16 worse at 6. Where it
is better it is the same mean at less variance — in at 6.8× instead of
7.9× at the shipped window, April −15.1% instead of −17.4%, the eight
months after +31.7% against +33.8%. Where it is worse is the clearest
statement of what the mean does to the sample std. In November 2025 the
6-month window is May to October 2025: six up months, 0.27% to 0.82%,
every one of them positive, and their sample standard deviation is 0.71%
a year. A 10% target on 0.71% asks for 14.2×, the cap gave 10×, and the
std sleeve ran November and December at 10× for +9.3% and +11.8%. The rms
of the same six months is 2.14% a year and asks for 4.7×. Six similar
wins have no dispersion, so on the sample std they have no risk, and
the cap is what stood between that estimate and the book: it bound in
32% of panel months for the std at 6 months against 21% for the rms.

**Prediction 3 failed because the same weight on April is not the same
k.** The EWMA cut 52 / 38 / 21 / 14 / 8% against the rms window's 42 / 37
/ 26 / 25 / 7. April enters both at 1/w; what differs is the variance it
is measured against. With λ = 1 − 1/36 a month three years back still
carries 36% of the newest month's weight in the EWMA and March 2020 18%
of it — its mean age is w − 1 months against (w − 1) / 2 for the window,
so matching the newest month's weight doubles the memory — and it went
into April with an
estimate of 2.09% against the window's 1.46%, at 4.8× instead of 6.8×.
To that estimate April was 13 ordinary months, not 28, and
√((35 + 13) / 36) is 1.16: a 14% cut. At 6 months it runs the other way.
The EWMA has 1/6 on March 2025 but only (5/6)<sup>5</sup> / 6, under 7%,
on October 2024, where the window has a full sixth; so it carried less of
October's vol, went in at 6.1× against 5.1×, and April was 22 of its
ordinary months against the window's 15. The EWMA's own formula,
√((w − 1 + k) / w) on k against its own estimate, gives 2.10 / 1.62 /
1.27 / 1.16 / 1.08 — exact, as it must be, since that is the recursion.

**Prediction 4 failed in both halves, and the EWMA at 24 and 36 months
is the best sleeve on the sweep.** EWMA minus rms Sharpe is −0.17 /
+0.05 / +0.14 / +0.22 / −0.04. At 6 months the "holds on" story is not
what happened: both sleeves made +20.9% in the eight months after April,
to the decimal — the window dropped April in November and re-levered to
4.7×, the EWMA decayed it and crept from 2.9× to 3.8×, and the two paths
compound to the same number. The EWMA's lower Sharpe there is the months
*before* April, where its lighter weight on October had it at 4.8× to
5.7× against the window's 4.2× to 4.7×. At 24 and 36 months the EWMA is
the sleeve that never got excited: 5.2× and 4.8× going in, April −11.5%
and −10.6%, a cut of 21% and 14%, and then the recovery at 4.1× — at the
shipped window its leverage sat between 4.1× and 4.8× through all
thirteen holdout months, the narrowest range on the sweep. And across the windows its Sharpe is
0.57 / 0.73 / 0.98 / 1.10 / 1.18 — rising with the window, which is the
shape section 21's prediction 3 called for and section 22 found a trough
in instead. The trough was the cliff. A window forgets April all at once
when it falls off the back, and the 6-month window did that in time to
re-lever into the recovery; the EWMA has no back to fall off, so no
window forgets early, and the line rises with the memory.

**Prediction 5 failed on the short windows and on the EWMA, for section
22's reason.** The HRP cut is 38 / 34 / 49 / 58 / 56% on the std, 24 /
31 / 46 / 57 / 45 on the rms, 40 / 48 / 49 / 47 / 44 on the EWMA — within
five points at 12, 24 and 36 for the rms, at 6 and 24 for the EWMA. What
it tracks is the scaled April in ordinary months of the scaled series'
own 24-month mean square, the thing the allocator's variance sees: 15 /
11 / 20 / 31 / 40 on the std, 10 / 11 / 20 / 34 / 30 on the rms, 16 / 23
/ 27 / 26 / 26 on the EWMA. The rms sleeve at 6 months handed the
allocator a −11.3% month in a series it had already seen swing (10 of its
ordinary months) and was cut 24%; the EWMA sleeve at 36 handed it −10.6%
in a series whose leverage had sat between 4.0× and 4.8× for two years,
26 ordinary months, and was cut 47% — the same 47% at 24, 48% at 12, 44%
at 60, because an EWMA sleeve is nearly the same series at every window
(its mean holdout leverage is 4.1× to 4.5× at all five). The allocator
gives that smoother sleeve more of the book going in — HRP 0.48 at 36
months against 0.27 for the std — and cuts it by the share April is of
what it had seen. Every risk-based book is behind equal weight at every
window on all three estimators; the gap for HRP is −0.43 to −0.92.

So: the ratio from section 20 is right on the mean square, and exact
once it counts the month the window drops as well as the month it takes
in, which for a window of whole years is an earlier April. The sample
std's error is not an approximation error; it is a sleeve whose mean is a
fifth to a half of its mean square being measured on the rest, and on six
similar months the rest is nothing. And the EWMA that gives April the
same weight is not the window with soft edges: it is an estimator with
twice the memory, which at the shipped window still remembers 2022 and a
fifth of March 2020, goes into a VIX-50 month at 4.8× instead of 7.9×,
and holds the narrowest leverage on the sweep through it. Section 21's
hump, section 22's trough and this section's rising line are the same
thirteen months under three ways of forgetting.

What this does not do: two settings, both with the cap at 10×; the
momentum sleeve sizes on the sample std throughout; λ was set by the
weight on the newest month, and setting it by the mean age instead
(λ = 1 − 2/(w + 1), a half-life of 12.5 months at the shipped 36) is the
other row, ~~and it would behave like the rms window, not like this~~
(section 24: it does not — it is the worst sleeve on the sweep at every
window but one, and the reason is that an exponential has a tail and a
window has an edge); and thirteen months is thirteen months. The best sleeves on the sweep are the
two with the longest memory, 1.22 and 1.18 at 60 months, and the sample
that says so has one bad month in it.

### 24. Match the age instead, and find the mean-age EWMA is the worst sleeve on the sweep — same mean age is not same estimate, because an exponential puts half its weight on the newest third of the window and an eighth past its edge, and twice the weight on the month coming in is twice the reaction to a month that is already over

Reproduce with: `python holdout.py --age` (written beside sections 19–23
in the same results file, without re-running them; the rms and ewma rows
are re-run and checked against section 23's to the digit)

Section 23 closed with the row it had not run: an EWMA whose λ is set by
the mean age of what it remembers rather than the weight on the newest
month — λ = 1 − 2/(w + 1), so the mean age is (w − 1)/2 as the window's
is, a half-life of 12.5 months at the shipped 36 against 24.6 — and said
it "would behave like the rms window, not like this." It also left the
momentum sleeve sizing on the sample std, as every section since 11 has.
This runs both: the mean-age EWMA (`ewma_age_vol`) beside section 23's
rms and newest-weight rows at the same two settings, and then every row
again with the momentum sleeve sized on the same estimator as the vol
sleeve (`frames(..., xsmom_estimator=...)`). Five predictions, written
first: (1) the mean-age EWMA is not the window with soft edges either —
an exponential can match the window's mean age or its newest weight, not
both, and matching the age puts 2/(w + 1) on the month coming in, twice
the window's 1/w, so its cut is √((w − 1 + 2k)/(w + 1)) on its own k,
deeper than the rms window's at every w, and with the window's k in it
56 / 48 / 40 / 36 / 13% — within five points of the sample std's
57 / 43 / 37 / 33 / 16, reached by a different road; (2) its estimate
going into April is the window's, same mean age, same level: leverage in
within 10% of the rms window's, k within three ordinary months of it;
(3) its holdout Sharpe sits between the rms window and the newest-weight
EWMA at 24 and 36 months and within 0.10 of the window at 6; (4) sizing
the momentum sleeve on the rms moves nothing — its mean is under 1% of
its mean square, so its leverage moves under half a percent, the HRP
weight on it under a point, every book's Sharpe under 0.02; on the two
EWMAs its leverage stays within 10% and the book within 0.05; (5) the
allocator's HRP cut on the mean-age row is within five points of the rms
row's, because the series it is handed into April is the window's.

One held, on its first half. One held on three of its four letters. The
other three failed, and the failures are one fact about where an
exponential puts its weight.

**The three kept-mean sleeves at 10% / 10×** — the weight each estimator
puts on the month coming in, its half-life, and for each the cut it made
after April, the vol multiplier it was made from, and April in ordinary
months of its own estimate going in; the sample std's cut from section
23 for reference:

| window | 1/w | age weight | half-life | rms cut | × | k | ewma cut | × | k | age cut | × | k | std cut |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 mo | 0.167 | 0.286 | 2.1 mo | 42% | 1.72 | 15 | 52% | 2.10 | 22 | **64%** | 2.80 | 25 | 57% |
| 12 mo | 0.083 | 0.154 | 4.1 | 37% | 1.59 | 18 | 38% | 1.62 | 21 | **51%** | 2.04 | 21 | 43% |
| 24 mo | 0.042 | 0.080 | 8.3 | 26% | 1.34 | 23 | 21% | 1.27 | 16 | **37%** | 1.60 | 20 | 37% |
| 36 mo | 0.028 | 0.054 | 12.5 | 25% | 1.33 | 28 | 14% | 1.16 | 13 | **28%** | 1.38 | 18 | 33% |
| 60 mo | 0.017 | 0.033 | 20.8 | 7% | 1.07 | 11 | 8% | 1.08 | 11 | **17%** | 1.20 | 14 | 16% |

The leverage into April, the scaled April, the holdout Sharpe, and the
allocator's HRP cut as a share of its weight:

| window | rms in | April | Sharpe | ewma in | April | Sharpe | age in | April | Sharpe | std Sharpe | rms HRP cut | ewma | age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 mo | 5.1× | −11.3% | +0.74 | 6.1× | −13.4% | +0.57 | **6.5×** | **−14.4%** | **+0.45** | +0.90 | 24% | 40% | 41% |
| 12 mo | 5.6× | −12.3% | +0.68 | 5.9× | −13.1% | +0.73 | **6.0×** | **−13.4%** | **+0.58** | +0.59 | 31% | 48% | 41% |
| 24 mo | 6.3× | −13.9% | +0.84 | 5.2× | −11.5% | +0.98 | 5.9× | −13.1% | **+0.74** | +0.65 | 46% | 49% | 48% |
| 36 mo | 6.8× | −15.1% | +0.87 | 4.8× | −10.6% | +1.10 | 5.5× | −12.2% | +0.89 | +0.76 | 57% | 47% | 49% |
| 60 mo | 4.3× | −9.5% | +1.22 | 4.4× | −9.7% | +1.18 | **4.9×** | **−10.9%** | **+1.06** | +1.06 | 45% | 44% | 47% |

The multiplier is the recursion, as it must be: √(λ + (1 − λ)k) on the
estimator's own k lands on the measured 2.80 / 2.04 / 1.60 / 1.38 / 1.20
to the digit. Everything below is about which k.

**Prediction 1 held on its first half and failed on the letter, and the
letter is the finding.** The mean-age cut is deeper than the rms
window's at all five windows — 64 / 51 / 37 / 28 / 17 against 42 / 37 /
26 / 25 / 7 — and within five points of the sample std's at only two
(24 and 60). The prediction's 56 / 48 / 40 / 36 / 13 was the mean-age
formula on the *window's* k, and the mean-age EWMA does not go into
April with the window's k: it goes in with 25 / 21 / 20 / 18 / 14
ordinary months against the window's 15 / 18 / 23 / 28 / 11. Same month,
different "ordinary."

**Prediction 2 failed, and the reason is the whole section.** The
mean-age sleeve went into April at 1.28 / 1.08 / 0.94 / 0.80 / 1.14 of
the rms window's leverage — within 10% at two windows, and the two are
the ones where it happens to cross. Matching the mean age matches the
first moment of the weights and nothing about their shape. An
equal-weight window puts a third of its weight on each third of itself
and nothing past its edge; the mean-age exponential, at every w, puts
49% on the newest third, 25% on the middle, 13% on the oldest, and 14%
*past the edge*, on months the window does not hold at all. So which of
the two goes into a crash higher is decided by where the last big month
sits. At 6 months the window is October 2024 (+1.08%, into the election)
and five quiet ones: October is 60% of the window's mean square, and
16.7% of its weight; the exponential has 5.3% on it, five months back
with a two-month half-life, and October is 31% of its estimate. So it
went in 28% higher. At 36 months the window runs April 2022 to March
2025 and holds nothing older; the exponential's estimate was 36% months
before April 2022 — March 2020 alone, at 0.19% of the weight, is 5% of
it, because March 2020 is 41 ordinary months of the window's own mean
square. So it went in 20% lower. (The newest-weight EWMA's estimate was
67% pre-2022, which is why the three sleeves went in at 6.8× / 5.5× /
4.8× in the order of their tails: 0% / 14% / 47% of the weight past the
window's edge.) At 60 the window reaches back to April 2020, the month
after the crash, and 76% of its mean square is the two years that
follow it; the exponential has those at 61% and has decayed them, and
went in 14% higher. Three windows, three answers, one shape.

**Prediction 3 failed everywhere, and the mean-age EWMA is the worst
sleeve on the sweep at every window but one.** Sharpe against the rms
window: −0.29 / −0.10 / −0.10 / +0.02 / −0.17; against the newest-weight
EWMA: −0.12 / −0.15 / −0.24 / −0.21 / −0.13. Below the sample std too at
every window but 24 and 36. And the recovery had nothing to do with it:
the eight months after April compound to +20.2% on the mean-age sleeve
at 6 months against +20.9% for the window and +20.9% for the other EWMA,
and at 36 months to +25.3% against +26.0% for the newest-weight EWMA
whose path it shadows a quarter-turn lower (3.98× to 4.15× against 4.12×
to 4.19×, May to December). The whole gap is April. The mean-age sleeve
is the one that cuts deepest after the loss *and* went in highest at
three of the five windows, and a deeper cut after a bigger loss into the
same recovery is a lower line, whatever the half-life. Vol targeting's
cut is a reaction to a month that is over; it only pays if the next
months are like it, and in this sample the eight months after April were
the sleeve's best run since 2021. Twice the weight on the month coming
in is twice the reaction, and section 23's EWMA was the best sleeve for
the opposite reason — it reacted least, 14%, because it went in
remembering the most.

**Prediction 4 held on three letters of four, and the fourth is a
decimal.** The momentum sleeve's mean is 1.3% of its mean square on the
panel (1.1% on the 36 months into April — a Sharpe-0.3 sleeve keeps
s²/12 there, as a Sharpe-2 sleeve keeps a third), so on the rms it runs
at 0.545× instead of 0.540×: 0.9% more, not under 0.5%. The HRP weight
on it moves by under a point at every window (0.33 / 0.34 / 0.31 /
0.28 / 0.18 to 0.33 / 0.34 / 0.31 / 0.27 / 0.18), and the largest change
in any book's holdout Sharpe is 0.006. On the two EWMAs the sleeve's
leverage is 0.572× and 0.563× — 6% and 4% more than the std's, within
the 10% — because the 36-month window into April holds January 2023
(−16.6%, the sleeve's worst month) and November 2023 (+10.3%) at a full
1/36 each, and both EWMAs have decayed them; the HRP weight moves two
points at most and the book's Sharpe 0.011 and 0.022 at most. A sleeve
that runs at 0.55× of a 10% target, with no cap in sight and a mean the
estimator cannot see, is the same sleeve on any estimator. Every
risk-based book is behind equal weight at every window with both sleeves
re-sized, on all three.

**Prediction 5 failed at three windows, for section 23's reason.** The
HRP cut on the mean-age row is 41 / 41 / 48 / 49 / 47% against the rms
row's 24 / 31 / 46 / 57 / 45 — within five at 24 and 60. It is the
newest-weight EWMA's 40 / 48 / 49 / 47 / 44 with the edges shaved: an
exponential sleeve is nearly the same series at every window, because
the thing that differs between windows is the edge, and it has none. The
scaled April in ordinary months of the allocator's own 24-month mean
square is 19 / 17 / 23 / 26 / 27 on the mean-age row against 10 / 11 /
20 / 34 / 30 for the window, and the HRP weight going in 0.24 / 0.25 /
0.33 / 0.40 / 0.46 against 0.22 / 0.21 / 0.27 / 0.35 / 0.57 — the
allocator gives the smoother series more of the book at the short
windows and less at 60, and cuts it by the share April is of what it had
seen.

So: section 23's "would behave like the rms window" was wrong, and the
arithmetic that would have said so was already in section 23. There are
two numbers an exponential can be set by, and neither one makes it a
window. Set by the newest weight it has twice the window's memory, goes
into a crash remembering the last one, and reacts least; set by the mean
age it has the window's memory on average and none of its shape — half
on the newest third, an eighth past the edge — so it goes into the crash
wherever the last big month happens to put it, and reacts twice as hard
to the month that is already over. On this sample the first is the best
sleeve on the sweep and the second is the worst, and the thirteen months
that separate them are one April and one recovery. The momentum sleeve
does not care, and the reason it does not is the reason the vol sleeve
does: a sleeve's mean is s²/12 of its mean square, and 0.3² is nothing.

What this does not do: the same two settings, the same thirteen months,
the same one April; the mean-age EWMA's deeper cut would be the right
cut in a sample where the month after April was another April, and this
one had the opposite; and the third thing an exponential could be set by
— the weight on a chosen month, March 2020 or October 2024 — is a
backtest of where the big months sit, which is the thing none of these
estimators is allowed to know (section 25 names the month anyway, and
finds the weight is λ with a label: it adds a ceiling and a second root,
and the second root is the best sleeve in the file because it does not
size).

### 25. Name the month, and find the weight on it is λ with a label — it adds a ceiling no exponential crosses and a second root that does not decay, and the second root is the best sleeve in the file because it does not size; in the sleeve's other V, 2020, every estimator at every window is below the unsized sleeve too, and in 2022 the cuts were the months going out

Reproduce with: `python holdout.py --month` (written beside sections 19–24
in the same results file, without re-running them; the four estimators'
holdout rows are re-run and checked against sections 23 and 24's to the
digit)

Section 24 closed on the third thing an exponential could be set by: the
weight it puts on a chosen month, which it called a backtest of where
the big months sit. This runs it anyway, with the month named. The
estimate that went into April 2025 was made at the close of March 2025,
and March 2020 is sixty months back from there; `ewma_lambda(match=
"month", lag=60, weight=...)` solves (1 − λ)λ<sup>60</sup> = weight for
λ, and the sleeve runs at a sweep of weights on that one month at the
10% / 10× setting of sections 23 and 24, allocator at 24 months, the
recursion seeded on 36 months as before. The function itself has two
things in it that the sweep then reads. The weight on a month L back
rises with λ from zero, peaks at λ = L/(L + 1) at L<sup>L</sup>/(L + 1)
<sup>L+1</sup>, and falls back to zero, so it has a ceiling, and every
weight under the ceiling is reached by two decays, one each side of the
peak (`branch="steep"` or `"flat"`). Then the same four estimators —
sample std, rms window, newest-weight EWMA, mean-age EWMA — are run
through the sleeve's other years and read the way sections 23 and 24
read April 2025: the worst month of the span, the leverage into it, the
cut after it, the Sharpe over it (`stress_sweep`). 2020 holds the
sleeve's worst month and 2022 is the year it made nothing. The sleeve
alone: the pairs book starts in 2021 and the allocator's window closes
in 2023, so no book existed to cut anything in either year. Five
predictions, written first: (1) the ceiling at 60 months back is 0.61%,
at λ = 60/61 — a third of the 1/60 a 60-month window gives its oldest
month — and that λ is section 23's 60-month EWMA's 59/60 to the third
decimal, so the ceiling row is that row within 0.1×, two points and
0.05 of Sharpe; and the second decay that reaches the mean-age EWMA's
0.19% is above 0.997, a half-life over twenty years, so the weight on a
chosen month does not pin an estimator; (2) on the steep side the
weight is λ with a different name, so leverage into April falls with
it, the cut falls, the holdout Sharpe rises, at every step; the two
weights sections 23 and 24 set by accident, 0.51% and 0.19%, give back
their 36-month rows to the digit, and 0.05% lands within 0.3×, five
points and 0.10 of section 24's mean-age row at 24 months, whose λ it
is to the third decimal; (3) 2020 is the sleeve's other V — one month
and nine up months — so it keeps the 2025 ranking at 24 and 36, the
newest-weight EWMA best of the kept-mean rows and the mean-age worst;
the mean-age cuts deepest after March at every window and the
newest-weight least, and at 36 the newest-weight goes in lowest because
it still has 2015 and 2011; (4) 2022 is not a stress year: its worst
month, June at −0.48%, is under one ordinary month of every estimator's
estimate at every window, so the cut after it is under three points
everywhere; what separates the rows is what they remember of March
2020, so at 36 the window runs the lowest mean leverage, both EWMAs
above it by more than 10% and within 10% of each other; (5) a flat year
is a flat year at any leverage: the raw 2022 is a Sharpe near 1.1, half
the sleeve's history, every row at 24, 36 and 60 is within 0.3 of it,
and at 12 months the sample std's leverage is within 30% of flat across
the year while the rms sleeve's more than doubles, because 2021's
twelve similar wins had a mean the std never saw and a dispersion like
2022's — so the std's 2022 Sharpe at 12 is within 0.1 of the raw.

Two held whole. Two held on three letters of four. One failed on both
letters, and the way it failed is the half of the section that was not
in the arithmetic.

**The weight on March 2020, 10% / 10×, seeded on 36** — the decay it
solves to, the half-life, the leverage into April, the scaled April,
the sleeve's own cut and the multiplier it was made from, April in
ordinary months of the estimate going in, the holdout Sharpe, and the
allocator's HRP cut as a share of its weight. The three rows the file
already had are named; the last row is the same weight from the flat
side:

| row | weight | λ | half-life | in | April | cut | × | k | Sharpe | HRP cut |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05% | 0.050% | 0.9186 | 8.2 mo | 5.9× | −13.1% | 38% | 1.61 | 21 | +0.74 | 48% |
| 0.10% | 0.100% | 0.9321 | 9.9 | 5.8× | −12.8% | 33% | 1.50 | 20 | +0.80 | 49% |
| mean-age at 36 | 0.193% | 0.9459 | 12.5 | 5.5× | −12.2% | 28% | 1.38 | 18 | +0.89 | 49% |
| 0.30% | 0.300% | 0.9564 | 15.5 | 5.2× | −11.6% | 22% | 1.29 | 16 | +0.97 | 49% |
| 0.40% | 0.400% | 0.9641 | 18.9 | 5.0× | −11.1% | 18% | 1.22 | 15 | +1.03 | 48% |
| newest at 36 | 0.512% | 0.9722 | 24.6 | 4.8× | −10.6% | 14% | 1.16 | 13 | +1.10 | 47% |
| ceiling | 0.608% | 0.9836 | 41.9 | 4.4× | −9.7% | 7% | 1.08 | 11 | +1.19 | 44% |
| mean-age, flat root | 0.193% | 0.9978 | 315 | 3.0× | −6.7% | 0% | 1.00 | 5 | **+1.28** | 33% |

The multiplier is the recursion on every row, √(λ + (1 − λ)k) to the
digit. The raw sleeve's holdout Sharpe is +1.29.

**2020** — the same four estimators through the sleeve's worst year,
the leverage into March 2020, the cut after it, March in ordinary months
of the estimate going in, and the Sharpe over the twelve months. The
raw sleeve's 2020 Sharpe is +0.98, March −2.70%, April to December
+8.0%:

| window | std in | cut | k | Sharpe | rms in | cut | k | Sharpe | ewma in | cut | k | Sharpe | age in | cut | k | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 mo | 4.6× | 51% | 18 | +0.37 | 4.6× | 49% | 18 | +0.17 | 4.9× | 52% | 21 | +0.10 | 4.7× | **60%** | 19 | +0.08 |
| 12 mo | 5.4× | 46% | 25 | **−0.05** | 5.2× | 42% | 24 | +0.09 | 5.1× | 40% | 23 | +0.24 | 4.9× | 51% | 21 | +0.11 |
| 24 mo | 5.8× | 36% | 29 | +0.30 | 5.2× | 29% | 24 | +0.42 | 5.1× | 28% | 23 | +0.46 | 5.1× | 40% | 23 | +0.25 |
| 36 mo | 6.0× | 30% | 32 | +0.36 | 5.4× | 23% | 25 | +0.50 | 4.9× | 20% | 21 | +0.61 | 5.1× | 32% | 23 | +0.37 |
| 60 mo | 5.7× | 20% | 28 | +0.62 | 4.9× | 14% | 21 | +0.72 | 4.4× | 11% | 17 | **+0.77** | 5.0× | 23% | 22 | +0.55 |

**2022** — the leverage into June 2022, the worst month of the year at
−0.48%, the change in leverage after it (a negative cut is a re-lever),
June in ordinary months, the Sharpe over the year, the mean leverage
across it and the largest over the smallest. The raw sleeve's 2022
Sharpe is +1.09:

| window | std in | cut | k | Sharpe | mean | max/min | rms in | cut | k | Sharpe | mean | max/min | ewma in | cut | k | Sharpe | mean | max/min | age in | cut | k | Sharpe | mean | max/min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 mo | 5.3× | −4% | 0.8 | +1.09 | 6.0× | 1.53 | 4.4× | **−30%** | 0.5 | +1.17 | 5.5× | 2.10 | 4.2× | −5% | 0.5 | +1.05 | 4.5× | 1.85 | 4.8× | −6% | 0.6 | +1.06 | 5.4× | 2.38 |
| 12 mo | 6.3× | **10%** | 1.1 | +1.04 | 5.9× | 1.14 | 4.4× | −7% | 0.5 | +1.04 | 4.4× | 1.80 | 3.6× | −3% | 0.4 | +1.07 | 3.7× | 1.41 | 4.1× | −4% | 0.5 | +1.06 | 4.4× | 1.78 |
| 24 mo | 5.5× | 7% | 0.8 | +0.97 | 4.7× | 1.76 | 3.3× | 1% | 0.3 | +1.04 | 3.3× | 1.39 | 3.5× | −1% | 0.3 | +1.08 | 3.6× | 1.19 | 3.6× | −3% | 0.4 | +1.07 | 3.7× | 1.39 |
| 36 mo | 3.6× | 2% | 0.4 | +1.09 | 3.6× | 1.03 | 3.1× | 0% | 0.3 | +1.09 | 3.1× | 1.03 | 3.6× | −1% | 0.4 | +1.09 | 3.6× | 1.12 | 3.5× | −2% | 0.3 | +1.08 | 3.6× | 1.25 |
| 60 mo | 4.2× | 1% | 0.5 | +1.09 | 4.2× | 1.04 | 3.6× | 0% | 0.4 | +1.09 | 3.6× | 1.01 | 3.7× | −1% | 0.4 | +1.09 | 3.7× | 1.07 | 3.6× | −1% | 0.4 | +1.08 | 3.6× | 1.14 |

**Prediction 1 held, and the second root is the finding.** The ceiling
at sixty months back is 0.608% at λ = 0.9836, against 1.667% for the
window: an exponential that reaches sixty months cannot put a third of
what a sixty-month window puts on its last month, because to carry that
month at all it has to carry everything since at more. The ceiling row
is section 23's 60-month EWMA — 4.4× against 4.4×, 7% against 8%, +1.19
against +1.18 — since 60/61 and 59/60 are the same decay. And the flat
root of the mean-age EWMA's 0.19% is λ = 0.9978: a 315-month half-life,
0.22% on the month coming in, and an estimate that is the sleeve's mean
square since 2010 with a slow tilt to recent years. It went into April
at 3.0×, cut nothing after it (0.5%), ran every one of the thirteen
months between 2.98× and 3.02×, and its holdout Sharpe is +1.28 — above
every row on every sweep in sections 21 to 24, and one hundredth under
the unsized sleeve's +1.29. Two decays put 0.19% on March 2020. One is
the worst sleeve on section 24's sweep and the other is the best in the
file, and the second is best because it is not sizing: 3× is a number,
not a rule.

**Prediction 2 held whole.** Leverage 5.9 / 5.8 / 5.5 / 5.2 / 5.0 / 4.8
/ 4.4×, cut 38 / 33 / 28 / 22 / 18 / 14 / 7%, Sharpe 0.74 / 0.80 / 0.89
/ 0.97 / 1.03 / 1.10 / 1.19 — one way along the weight at every step.
The 0.512% row is section 23's newest-weight EWMA at 36 and the 0.193%
row is section 24's mean-age EWMA at 36, both to the ninth decimal on
the cut, the leverage and the Sharpe, through a λ that was solved by
bisection rather than written down. The 0.05% row's λ is 0.9186 and the
mean-age EWMA's at 24 months is 0.92, and the rows are 5.9× / 38% /
+0.74 against 5.9× / 37% / +0.74. Which is the plain statement of what
the label is: the sleeve does not know which month its λ was set by.
The HRP column barely moves — 48 / 49 / 49 / 49 / 48 / 47 / 44% — for
section 24's reason: an exponential sleeve is nearly the same series at
every decay, and the allocator cuts it by the share April is of what it
had seen.

**Prediction 3 held on three letters of four, and the fourth failed at
6 months the way section 23's did.** At 24 and 36 the kept-mean rows
rank newest-weight, rms, mean-age in 2020 as they did in 2025: +0.46 /
+0.42 / +0.25 and +0.61 / +0.50 / +0.37 against 2025's +0.98 / +0.84 /
+0.74 and +1.10 / +0.87 / +0.89. The mean-age cut deepest after March at
all five windows, 60 / 51 / 40 / 32 / 23% — its k is the highest of
the three at one window only, its weight on the month is twice the
window's at all of them. The
newest-weight went into March at 36 lowest of the four, 4.9× against
5.4 / 5.1 / 6.0, with k 21 against the window's 25: it still had
September 2015 (+2.03%, the decade's biggest month on the mean square)
at 0.6% of its weight and August 2011 (−1.36%) at 0.2%. But it did
not cut least at 6 months: 52% against the window's 49%. Going into
March the six-month window is September 2019 to February 2020, rms
0.63% a month; the EWMA has a third of its weight past that edge, on
March to August 2019 at 0.47%, so it went in at 4.9× against 4.6×, March
was 21 of its ordinary months against 18, and it cut harder. Section
23's prediction 4 found the same thing at the same window for the same
reason — at 6 months the exponential's tail is the quiet months before
the window, and a quieter tail is a higher leverage in. What the
section did not predict is the row above all of these. The sample std
at 12 months went into January 2020 at 7.2×, on a 2019 of twelve months
between −0.59% and +0.85% whose sample std is 1.38% a year against an
rms of 1.80%, was at 5.4× by March, took −14.5%, cut 46%, and its 2020
Sharpe is −0.05 on a year the raw sleeve made +0.98 and +8.0% after
March. And no sized sleeve beat the unsized one: the best 2020 row is
+0.77 at 60 months on the newest-weight EWMA, against +0.98. In 2025 it
is +1.22 against +1.29. In both V years, at every window on every
estimator, sizing on the sleeve's own history cost Sharpe, and the
estimators differ in how much.

**Prediction 4 failed on both letters, and the mechanism is the one
section 23 wrote down for the rms.** k is under one in nineteen cells of
twenty — June 2022 is 0.3 to 0.6 of an ordinary month on the three
kept-mean estimators, 0.4 to 0.8 on the sample std at four windows —
and 1.09 on the one: the std at 12 months, which measures June against
the dispersion of a window whose mean was +0.5%, so a −0.48% month is a full ordinary month to it and the window's
mean fell when it came in. That is the 10% cut at 12 months on the std,
with the rms at the same window re-levering 7%. And the cuts are not
cuts. The rms at 6 months re-levered by 43% after June: the window
going in was December 2021 to May 2022, and when June came in at 0.5
ordinary months December 2021 went out at 3.0 of them (+1.14%, the
sleeve's last big month of 2021), and 1 + (0.53 − 2.98)/6 is 0.59, a
multiplier of 0.77 to the digit. Nothing happened in June 2022; the
window dropped December. In a year without a loss to react to, what
moves a window's estimate is what leaves it, and the four rows at 6 and
12 months are stories about late 2021. The second half held: at 36
months the window ran 2022 at 3.1× against 3.6× and 3.6× for the two
EWMAs, 17% and 14% under them and 2% apart, because it holds March 2020
at 2.8% of its weight and 24% of its estimate through the whole year,
and the EWMAs had decayed it to 1.5% and 1.7% by January and 1.1% and
0.9% by December, 13 to 16% of theirs.

**Prediction 5 held on three letters of four.** Raw 2022 Sharpe +1.09
(the prediction said near 1.1). At 24, 36 and 60 the twelve rows sit
between +0.97 and +1.09, and at 36 and 60 every estimator is +1.08 or
+1.09: at those windows the leverage path across 2022 moved by 3% to
25%, and a year whose months are a few tenths either side of zero has
the same Sharpe at any level. At 12 months the std's leverage ran 6.1×
to 5.8× across the year, max over min 1.14, and its Sharpe is +1.04
against the raw +1.09 — the 2021 window's sample std was 1.63% and the
2022 window's 1.40%, and the mean that went from +0.82% a month to
+0.13% was never in the estimate. The rms sleeve's did not double: 3.1×
in January to 5.5× in December, 1.79, because December's window still
holds December 2021; it is 7.1× in January 2023 when that month leaves,
2.3× January 2022's. The sleeve that kept the mean saw 2021 leave one
month at a time and re-levered by it; the sleeve that threw the mean
away never had 2021 and ran the year at twice the leverage, 5.9× to
4.4× on the mean, which is the same Sharpe on a flat year and a June at
−3.0% against −2.1%.

So: the weight on a chosen month is λ with a label, and what the label
adds is the ceiling and the second root. No exponential reaching sixty
months back can put more than 0.6% on the month there, and the row at
the ceiling is section 23's 60-month row. Every weight under the
ceiling is two decays, and for the mean-age EWMA's 0.19% the other one
is a 315-month half-life — a constant 3× with a slow tilt — which is the
best sleeve on any sweep in this file at +1.28, a hundredth under the
sleeve unsized. The pattern in sections 21 through 24, Sharpe rising
with memory, ends where memory is everything: in a sample of one loss
and one recovery the right amount of reaction to the loss is none, and
the longest memory is the closest thing to none the sweep contained.
2020 is the same sample twice: the same ranking at the long windows,
the mean-age cutting deepest everywhere, and no estimator at any window
above the unsized sleeve's +0.98. 2022 has nothing in it to react to,
and what the estimators did there was drop 2021 — the window on a
schedule, the EWMAs on a curve, and the sample std not at all, because
it never held the part of 2021 that left.

What this does not do: the stress rows are the sleeve alone, with no
allocator behind them, because no allocator existed in 2020 or 2022;
~~the flat root's 3× is a level read off the sleeve's whole tape~~
(section 26: it is not — the whole tape's rms asks for 3.8×, and the
flat root's estimate at the end of 2025 is still two thirds the 36
months it seeded on, 2007 to 2009, so 3× is mostly a level read off the
first three years), and a
level is a choice, not an estimate — its +1.28 is section 15's view,
not a rule a desk could have set in 2010 (section 26 sets one: 2.67×,
and it has the raw sleeve's Sharpe to the digit, because a constant
has no Sharpe of its own); the three stretches are two
V's and a flat year, and the sleeve's history has the other shape too —
September, October and November 2008 at −1.98%, −1.18% and −1.51%, three
losses in a row, the sample the mean-age cut is built for — but only the
6- and 12-month frames reach back that far, and this section did not
run them (section 26 does, and finds the cut never saves the month
that causes it); and sixty months is one lag. The month-matched row is a
backtest of where the big month sits, as section 24 said, and what it
found by running it is that the sleeve cannot tell.

### 26. Run the three losses, and find the cut never saves the month that causes it — the first cut is the whole cut, because the second loss is one ordinary month of an estimate that already holds the first, and the one sized row above the raw year is the sample std that read two losses as a mean and re-levered into December; and the flat root's 3× was two thirds 2007–2009, so the level set on the first 36 months is 2.67×, has the raw Sharpe to the digit, and delivers half the target

Reproduce with: `python holdout.py --stress-2008` (written beside sections
19–25 in the same results file, without re-running them; the flat root's
holdout row is re-run and checked against section 25's to the digit)

Section 25 ran the four estimators through 2020 and 2022 and found that
in both V years no sized sleeve at any window beat the unsized one,
because the month after the loss was the recovery, and a vol-targeting
cut is a reaction to a month that is over. It closed on the stretch the
cut is built for and had not run — September, October and November
2008, −1.98%, −1.18%, −1.51%, the only place on the tape where the month
after a loss was another loss — and on the flat root's 3×, which it
called a level read off the whole tape. This runs both. The tape starts
in January 2007, so a 24-month window's first estimate is for January
2009 and only the 6- and 12-month frames were there; they run through
2008 with section 25's four estimators and the two roots of its
month-matched decay (the steep root is the mean-age EWMA's λ, 0.9459,
seeded here on six or twelve months rather than 36; the flat root is
the 315-month half-life), and the run is read month by month
(`loss_run_sweep`): leverage into each loss, the cut after it, what the
cuts saved over the run against holding September's leverage, and what
they gave back in December 2008, +3.65%, the biggest month on the tape,
which is the month after the run. Then the level (`honest_level_study`):
the rule every section since 21 sets leverage by, the 10% target over
the sleeve's root mean square capped at 10×, on the only months a desk
had at the start — the first 36, which are the months the flat root's
recursion seeds on, so the honest level is the flat root's first
estimate held forever (`level_from_first_months`), and the flat root is
that level with a tilt. It runs from January 2010 through the holdout
beside the sleeve unsized, the flat root's own path, and the whole
tape's rms, scored on the number that sees a level, the drawdown
(`max_drawdown`). The sleeve alone throughout, as in section 25's stress
rows. Seven predictions, written first: (1) the cuts compound — every
estimator but the flat root cuts after each of the three losses at both
windows, and takes into December under 60% of what it took into
September; (2) the mean-age EWMA cuts deepest after September at both
windows, saves the most over the run and gives back the most in
December, and the net is negative for every estimator at both windows,
because December alone is bigger than the three losses together; (3)
so no estimator beats the unsized sleeve's 2008 Sharpe at either window
— three years, three V's, no exception; (4) the flat root is a constant
through 2008 at either seed, max over min under 1.03, Sharpe within
0.02 of the raw; (5) the first 36 months are the noisier ones — they
hold September to December 2008 — so the level they set is at least 10%
under the whole tape's; (6) Sharpe does not see a constant, so at the
first-36 level the holdout Sharpe is the raw +1.29 to the digit, above
the flat root's +1.28 by exactly the tilt, and the flat root's leverage
stays within 20% of that level in every month from 2010 to 2025; (7)
what a level decides is the vol it delivers — at the first-36 level the
realized vol over 2010 to 2025 is under 9% against the 10% target, and
over the holdout under the flat root's by the ratio of the levels.

Four held. One held on the net and failed on the reason it gave. Two
failed, and the two failures are the same sentence.

**2008 at the 6-month frame, 10% / 10×** — the leverage into each of the
three losses and into December, the cut after each (a negative cut is a
re-lever), what the cuts saved over September to November against
holding September's leverage, what they gave back in December, the net,
and the year's Sharpe and drawdown. The raw year: Sharpe +0.35,
drawdown −4.6%, the run −4.67% summed, December +3.65%:

| row | Sep in | cut | Oct in | cut | Nov in | cut | Dec in | cut | saved | back | net | Sharpe | maxDD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| std | 4.08× | 38% | 2.53× | **−5%** | 2.66× | **−4%** | 2.77× | 49% | +4.0% | +4.8% | −0.8% | **+0.36** | −14.4% |
| rms | 3.92× | 30% | 2.75× | −2% | 2.82× | 11% | 2.51× | 39% | +3.0% | +5.2% | −2.1% | +0.31 | −14.5% |
| newest | 4.36× | 34% | 2.86× | 3% | 2.78× | 8% | 2.55× | 38% | +4.2% | +6.6% | −2.4% | +0.28 | −15.4% |
| mean-age | 4.66× | **47%** | 2.45× | 0% | 2.45× | 8% | 2.25× | 43% | **+5.9%** | **+8.8%** | −2.8% | +0.23 | −15.1% |
| steep root | 4.49× | 17% | 3.72× | 3% | 3.59× | 6% | 3.37× | 28% | +2.3% | +4.1% | −1.8% | +0.32 | −17.6% |
| flat root | 4.95× | 1% | 4.89× | 0% | 4.88× | 1% | 4.85× | 4% | +0.2% | +0.4% | −0.2% | +0.35 | −21.2% |

**And at 12 months:**

| row | Sep in | cut | Oct in | cut | Nov in | cut | Dec in | cut | saved | back | net | Sharpe | maxDD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| std | **4.96×** | **35%** | 3.21× | 7% | 2.98× | 10% | 2.70× | 28% | **+5.0%** | **+8.2%** | −3.2% | +0.23 | −17.1% |
| rms | 3.99× | 19% | 3.25× | 4% | 3.10× | 9% | 2.81× | 28% | +2.2% | +4.3% | −2.1% | +0.33 | −15.6% |
| newest | 4.39× | 23% | 3.40× | 4% | 3.27× | 7% | 3.04× | 32% | +2.9% | +4.9% | −2.1% | +0.31 | −16.7% |
| mean-age | 4.44× | 34% | 2.95× | 3% | 2.85× | 8% | 2.62× | 37% | +4.2% | +6.7% | −2.5% | +0.29 | −15.7% |
| steep root | 4.40× | 17% | 3.67× | 3% | 3.55× | 6% | 3.34× | 28% | +2.1% | +3.9% | −1.7% | +0.32 | −17.3% |
| flat root | 4.46× | 1% | 4.42× | 0% | 4.41× | 0% | 4.39× | 3% | +0.1% | +0.3% | −0.1% | +0.35 | −19.3% |

Each month in ordinary months of the estimate the sleeve went into it
with, 6-month frame first:

| row | Sep | Oct | Nov | Dec | | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|
| std | 7.8 | 1.1 | 1.9 | 12.2 | | 11.5 | 1.7 | 2.4 | 11.6 |
| rms | 7.2 | 1.3 | 2.2 | 10.0 | | 7.5 | 1.8 | 2.6 | 12.6 |
| newest | 8.9 | 1.4 | 2.1 | 10.4 | | 9.0 | 1.9 | 2.9 | 14.7 |
| mean-age | 10.2 | 1.0 | 1.6 | 8.1 | | 9.2 | 1.5 | 2.2 | 10.9 |
| steep root | 9.5 | 2.3 | 3.5 | 18.2 | | 9.1 | 2.3 | 3.4 | 17.8 |
| flat root | 11.5 | 4.0 | 6.5 | 37.5 | | 9.3 | 3.3 | 5.3 | 30.8 |

**The level** — the first-36 rule, the flat root's path, and the whole
tape's rms, beside the sleeve unsized, on the months the main study saw,
the holdout, and both; the level is 10% over the rms of the months
named, capped at 10×, and the cap never comes near:

| row | level | span | ann ret | vol | vol / target | Sharpe | worst | maxDD |
|---|---|---|---|---|---|---|---|---|
| unsized | 1.00× | seen (Jan 2010 – Nov 2024, 179 mo) | +4.6% | 1.9% | 0.19 | +2.45 | −2.7% | −3.7% |
| first 36 months | **2.67×** | | +12.3% | **5.0%** | 0.50 | +2.45 | −7.2% | −9.6% |
| flat root | 2.67× → 2.99× | | +12.9% | 5.3% | 0.53 | +2.42 | −7.9% | −10.5% |
| whole tape | 3.82× | | +17.5% | 7.2% | 0.72 | +2.45 | −10.3% | −13.7% |
| unsized | 1.00× | holdout (Dec 2024 – Dec 2025, 13 mo) | +3.8% | 2.9% | 0.29 | +1.29 | −2.2% | −2.2% |
| first 36 months | 2.67× | | +10.1% | 7.8% | 0.78 | **+1.29** | −5.9% | −5.9% |
| flat root | 2.99× → 3.01× | | +11.3% | 8.8% | 0.88 | +1.28 | −6.7% | −6.7% |
| whole tape | 3.82× | | +14.4% | 11.2% | 1.12 | +1.29 | −8.5% | −8.5% |
| unsized | 1.00× | all (192 mo) | +4.5% | 2.0% | 0.20 | +2.32 | −2.7% | −3.7% |
| first 36 months | 2.67× | | +12.1% | 5.2% | 0.52 | +2.32 | −7.2% | −9.6% |
| flat root | 2.67× → 3.01× | | +12.8% | 5.6% | 0.56 | +2.29 | −7.9% | −10.5% |
| whole tape | 3.82× | | +17.3% | 7.5% | 0.75 | +2.32 | −10.3% | −13.7% |

**Prediction 1 failed on both letters, and the reason is the section.**
The cut after September is 17 to 47%; the cut after October is −5% to
+7%, and after November −4% to +11%. The leverage into December is 48
to 76% of September's, under 60% at four cells of ten — the mean-age at
both frames, the newest-weight at 6 and the sample std at 12. The cuts did not compound
because there was nothing left to cut: September was 7 to 12 ordinary
months of every estimate it went into, and by the time October came the
estimate held September. October, −1.18%, was 1.0 to 2.3 ordinary months
of that estimate; November, −1.51%, 1.6 to 3.5. A month worth one ordinary month moves an estimate
by nothing, whatever the estimator — the rms by √(1 + (k − k<sub>out</sub>)/w),
the EWMAs by √(λ + (1 − λ)k), both 1 at k = 1 — and the window has a
month going out as well: the 6-month rms re-levered 2% after October
because April 2008 (+1.31%, 1.9 ordinary months) left as October (1.3)
came in, section 23's queue. So the first cut is the whole cut, and the
second and third losses were taken at the leverage the first one set.
The biggest cut of the year then came after the gain: 28 to 49% after
December, which was 8 to 18 ordinary months of an estimate that
already held three losses. On every row the sleeve went into
January 2009 lower than it went into any month of the run, one month
after its best month ever.

**Prediction 2 held on the net and failed on the reason it gave.** The
net of cutting is negative at every cell: −0.8% to −2.8% at 6 months,
−1.7% to −3.2% at 12. The mean-age EWMA did cut deepest after September
at the 6-month frame, 47%, saved the most there, +5.9%, and gave back the
most, +8.8%; at 12 months all three went to the sample std, 35% / +5.0%
/ +8.2%, because the std went in highest — 4.96× on a window, September
2007 to August 2008, whose mean was +0.46% a month and whose sample
std, with that mean removed, was 0.58% against an rms of 0.72% — and the row that goes in highest has the
most to save and the most to give back. But the reason the prediction
wrote down was wrong: December's +3.65% is not bigger than the run's
−4.67%. The net is negative anyway, because the cut never saves the
month that causes it. September was taken at full leverage on every
row; what a cut can save is the losses after the first, October and
November, −2.69% together, and what it costs is the leverage it took
off times the month after the run, +3.65%. Three losses in a row are two
that the cut can see, and the gain that followed was bigger than the two.

**Prediction 3 failed by a hundredth and a half, and the row that beat
the raw year is the one that sized wrong.** The sample std at 6 months
has a 2008 Sharpe of +0.36 against the raw +0.35 — the first sized row
in three years to beat the sleeve unsized — and every other
cell is below. It got there by re-levering through the run: into October
at 2.53×, into November at 2.66×, into December at 2.77×, the only row
whose leverage rose across the three losses. Its window into November
was May to October 2008, mean −0.27%, and into December June to
November, mean −0.65%; the sample std measures dispersion around that
mean, and three losses in a row around a mean of −0.65% are a trend,
and a trend has no dispersion. The rms of the same six months rose from
1.02% to 1.15% a month and cut 11%; the sample std fell from 1.08% to
1.04% and re-levered 4%. Section 23 found six similar wins have no
risk on the sample std; this is the same estimator on three similar
losses, and it was right by accident for one month, because the month
after was a gain. The flat root, which cut nothing, is +0.35 at both
seeds, the raw year to the second decimal, and its drawdown is the
deepest in the table, −21.2% and −19.3%, because it carried 4.9× and
4.5× through the whole run.

**Prediction 4 held.** Max over min 1.03 and 1.02 across the year;
Sharpe +0.3459 and +0.3461 against the raw +0.3485. A 0.22% weight on
the month coming in makes September, at 11 ordinary months, a 1.1%
cut.

**Prediction 5 held, and the finding under it corrects section 25.**
The first 36 months set 2.67×; the whole tape's rms sets 3.82×, so the
honest level is 0.70 of the whole tape's. The seed's rms is 1.08% a
month against 0.68% for the 192 months since, and the gap is four
months: September to December 2008 are half the seed's mean square,
December alone a third — December 2008 is 29 ordinary months of the
rest of the tape, September 9, December 2009 6, November 5. And the
flat root's 3.0×, which section 25 called a level read off the whole
tape and "the sleeve's mean square since 2010 with a slow tilt", is
neither. λ = 0.9978 to the 192nd power is 0.655: at the close of 2025
the flat root's estimate is still two thirds the 36 months it seeded on
and one third everything since. It ran 2.67× in January 2010 and 3.00×
in December 2025, never under the seed's level and never more than 13%
over it. 3× is 2007 to 2009 with sixteen years of tilt, and the
sixteen years, which would ask for 4.26× on their own, moved it a
third of the way there on the variance, a fifth on the leverage.

**Prediction 6 held, which is arithmetic.** The first-36 level's
holdout Sharpe is +1.2853, the raw sleeve's +1.2853, the flat root's
+1.2818; on the seen span +2.4468 against +2.4468 and +2.4224. Sharpe
is a ratio of two things that scale together, so every constant level
has the raw sleeve's, and the only thing on section 25's row that is
not the raw sleeve is the tilt, which cost 0.0035. The flat root's
leverage over the first-36 level is between 1.00 and 1.13 in every one
of the 192 months. A level does not have a Sharpe; what it has is a
vol and a drawdown.

**Prediction 7 held, and the vol column is the section.** At 2.67× the
sleeve delivered 5.0% a year on the seen span and 5.2% over everything,
half the 10% target; the holdout's 7.8% is 0.89 of the flat root's
8.8%, which is 2.67 over 3.00. Even the whole tape's 3.82× delivered
7.2% on the seen span, 0.72 of target, and that is the other half of
the gap: the level is set on the rms and the vol it delivers is the
std, and on this sleeve the std is 0.82 of the rms (its mean is a third
of its mean square, section 22's number at Sharpe 2.4). A target over
the rms delivers 0.82 of itself with a perfect forecast; with the first
36 months as the forecast it delivers 0.82 × 0.63. The drawdown is
where the levels differ: −9.6% at 2.67×, −10.5% on the flat root,
−13.7% at 3.82×, all of them January to March 2020, the raw sleeve's −3.7% at a
leverage.

So: the stretch the cut was built for does not pay it either, and the
reason is not that the recovery came. The first loss sets the estimate,
the second and third are one or two ordinary months of what the first
one set, and the cut is already made; three losses in a row are two
the cut can see, at a leverage the first one chose, and the gain after
the run is one month at the leverage the three of them chose. In 2025
and 2020 the month after the loss was the recovery, and in 2008 it was
two more losses and then the biggest month on the tape, and the net of
cutting is negative on every row in all three. The one row above the
raw year read the losses as a mean, which is the wrong reading for a
risk estimator and happened to be the right trade for December. And
the level section 25 found at the top of the file was not read off the
whole tape; it was two thirds read off 2007 to 2009, the three years a
desk starting in 2010 would have had, and the honest version of it —
those three years and nothing after — is 2.67×, with the raw sleeve's
Sharpe, half the target's vol, and a 9.6% drawdown. A level is a bet on
the next sixteen years' mean square, and the first three years' was
1.6× too high because one December is a third of it.

What this does not do: one run, three months long, at two frames,
with no allocator behind it because none existed in 2008; the 10× cap
never binds in 2008, so the rows are the estimators and not the cap;
the level is a leverage on the sleeve alone, and what 1/N does on three
sleeves each at a level set on its first 36 months is the allocator
question this file has not asked; the level is set on the rms and
delivers the std, so a target over the rms is 0.82 of a target on this
sleeve by construction, and a rule that sets the level on the std of
the first 36 months would deliver more of it and be section 22's
estimator again; and a cut that waits for the second loss — which in
2008 would have saved November and cost December, ~~and in 2025 and 2020
would have cut nothing~~ (section 27: in 2025 it cut nothing, and in 2020
it cut into March and again into April, because January and February
2020 were losses of −0.11% and −0.87%, and a sign gate cannot tell a
basis point from a crash) — is the one rule none of these sections has
run (section 27 runs it, and finds it is a ratchet).

### 27. Wait for the second loss, and find the cut that waits is a ratchet — between one pair of losses and the next it holds the highest leverage any estimate has asked for, so it went into September 2008 at twice the sized row and into April 2025 at 6 to 10×, and it opened into March 2020 because January and February were losses of eleven and eighty-seven basis points; and the level set on the std is 8% above the rms level, because the seed's Sharpe was 1.5, while 1/N at three first-36 levels hands the most vol to the sleeve whose seed was quietest, the pairs book at 6.3×

Reproduce with: `python holdout.py --second-loss` (written beside sections
19–26 in the same results file, without re-running them; the sized 2008
rows, the shipped book's holdout and the 2.67× are re-run and checked
against sections 26 and 19 to the digit)

Section 26 found the cut never saves the month that causes it, and
closed on the rule none of these sections had run: a cut that waits for
the second loss, "which in 2008 would have saved November and cost
December, and in 2025 and 2020 would have cut nothing." It also set the
vol sleeve's level on the rms of its first 36 months, 2.67×, found it
delivered half the target, and left two things beside it: the same
level set on the std, which it said "would deliver more of it," and
what 1/N does on three sleeves each at a level set on its own first 36
months. This runs all three. The rule (`wait_for_second_loss`) is a
gate on any estimator's leverage: month by month the estimator's
leverage passes when it is a re-lever, or when the two months before
were both losses on the raw tape; any other cut is refused and last
month's leverage is held. The gate is on the sign of the month rather
than on the estimate rising two months in a row, section 26's other
wording, because the sign is on the tape before any estimator reads it
and so is one gate for all six rows — on the estimate it would be a
different gate per row, and for a window a statement about the month
leaving as much as the month arriving (section 23's queue: the 6-month
rms re-levered 2% after October 2008 because April left, and would
never have cut at all). Section 26's six rows at the 6- and 12-month
frames, each beside its gated arm (`second_loss_sweep`): 2008 read
month by month as section 26 read it, then 2020, 2022 and the holdout
as section 25 read them. Then the levels (`levels_book_study`,
`level_from_first_months_std`): the vol sleeve at 2.67× and at the std
level from January 2010 as section 26's table ran, and every sleeve the
allocator holds — the pairs book from February 2021, the hedged
momentum sleeve from February 2017, the vol sleeve from January 2007 —
at 10% over the rms and over the std of its own first 36 months, capped
at 10×, combined 1/N and scored from the first month all three levels
exist, February 2024, and on the holdout, beside the sleeves unsized and
section 19's book at its 5× cap and at 10×. Seven predictions, written
first: (1) in 2008 the gate refuses the cut after September on every
row at both frames and lets the cut into November through, so the
leverage into November and December is the ungated row's to the digit;
what it saves is the November leg alone, positive and under the ungated
row's at every cell, and the net is more negative than the ungated's at
every cell; (2) so no gated row beats the raw 2008 Sharpe of +0.35, and
every gated row is below its ungated row, the sample std at 6 months
included; (3) section 26's sentence at its word: the gate does not open
after March 2020 or April 2025, each a loss after a gain, so the cut
after each is refused, the sleeve runs the recovery at the leverage it
took into the loss, and its Sharpe over the span is within 0.10 of the
raw, +0.98 and +1.29, and above the ungated row's at every cell; (4)
two losses in a row are rare on a tape with an 80% hit rate — the gate
opens into fewer than 10% of months and the month it opens into is a
loss in no more than a third of them — and 2022 has no two losses in a
row, so the gated 2022 is the ungated with every cut refused, mean
leverage at or above it and a Sharpe within 0.10 of the raw +1.09; (5)
the seed's std is within 5% of its rms, because the seed holds 2008 and
its Sharpe is under 1, so the std level is 2.67× to 2.80×, delivers
under 0.55 of the target on the seen span, and its drawdown is within
half a point of the rms level's −9.6%; (6) the momentum sleeve's level
is under 1× and the pairs book's asks for more than the 10× cap, both
sleeves' std levels are within 5% of their rms levels, and the 1/N book
at the rms levels delivers under 7% on the holdout, under the vol
sleeve alone at its level, with the std-level book within half a point;
(7) the levels book's holdout Sharpe is below the shipped 1/N's +1.34,
its drawdown within a point of the shipped book's and its vol within a
point and a half of the shipped 6.0%.

Two held whole. One held on the net and failed on a letter. One held
on four letters of five. Three failed, and the first of the three is
the section. (Before any of it: the sized arm gives back section 26's
twelve 2008 rows to the digit, the shipped book's holdout is section
19's equal weight at +1.34 to the digit, and the rms level is section
26's 2.671203×.)

**2008, sized and gated** — the leverage into September, into October,
and the cut after October (the gate's first cut; the cut after
September is zero on every gated row), then what the cuts saved over
the run against holding September's leverage, what they gave back in
December, the net, the year's Sharpe and drawdown; the sized numbers
are section 26's to the digit. The raw year: Sharpe +0.35, drawdown
−4.6%:

| frame | row | Sep in | gated | Oct in | gated | cut after Oct | saved | gated | back | gated | net | gated | Sharpe | gated | maxDD gated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 mo | std | 4.08× | **8.33×** | 2.53× | 8.33× | 68% | +4.0% | +8.5% | +4.8% | **+20.3%** | −0.8% | **−11.8%** | +0.36 | +0.11 | **−27.7%** |
| | rms | 3.92× | **7.67×** | 2.75× | 7.67× | 63% | +3.0% | +7.3% | +5.2% | +18.9% | −2.1% | −11.5% | +0.31 | +0.09 | −26.2% |
| | newest | 4.36× | 5.33× | 2.86× | 5.33× | 48% | +4.2% | +3.8% | +6.6% | +10.1% | −2.4% | −6.3% | +0.28 | +0.17 | −19.7% |
| | mean-age | 4.66× | 5.63× | 2.45× | 5.63× | 57% | +5.9% | +4.8% | +8.8% | +12.3% | −2.8% | −7.5% | +0.23 | +0.13 | −20.1% |
| | steep root | 4.49× | 5.09× | 3.72× | 5.09× | 29% | +2.3% | +2.2% | +4.1% | +6.2% | −1.8% | −4.0% | +0.32 | +0.24 | −20.0% |
| | flat root | 4.95× | 4.98× | 4.89× | 4.98× | 2% | +0.2% | +0.2% | +0.4% | +0.5% | −0.2% | −0.3% | +0.35 | +0.34 | −21.4% |
| 12 mo | std | 4.96× | 6.62× | 3.21× | 6.62× | 55% | +5.0% | +5.5% | +8.2% | +14.3% | −3.2% | −8.8% | +0.23 | +0.07 | −23.5% |
| | rms | 3.99× | 5.08× | 3.25× | 5.08× | 39% | +2.2% | +3.0% | +4.3% | +8.3% | −2.1% | −5.3% | +0.33 | +0.18 | −19.4% |
| | newest | 4.39× | 4.66× | 3.40× | 4.66× | 30% | +2.9% | +2.1% | +4.9% | +5.9% | −2.1% | −3.8% | +0.31 | +0.24 | −18.5% |
| | mean-age | 4.44× | 4.85× | 2.95× | 4.85× | 41% | +4.2% | +3.0% | +6.7% | +8.2% | −2.5% | −5.1% | +0.29 | +0.19 | −18.4% |
| | steep root | 4.40× | 4.59× | 3.67× | 4.59× | 23% | +2.1% | +1.6% | +3.9% | +4.6% | −1.7% | −3.0% | +0.32 | +0.26 | −18.6% |
| | flat root | 4.46× | 4.47× | 4.42× | 4.47× | 1% | +0.1% | +0.1% | +0.3% | +0.3% | −0.1% | −0.2% | +0.35 | +0.34 | −19.4% |

**The holdout and 2020, sized and gated** — the leverage into the worst
month, the scaled worst month, the cut after it, the Sharpe over the
span and the drawdown; "refused" is the number of the span's months in
which the gate refused a cut. The raw holdout Sharpe is +1.29 and the
raw 2020 is +0.98:

| frame | row | Apr 2025 in | gated | April | gated | cut | gated | Sharpe | gated | maxDD | gated | refused | | Mar 2020 in | gated | Sharpe | gated | mean lev | gated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 mo | std | 6.38× | 6.91× | −14.1% | −15.3% | 57% | 0% | +0.90 | **+1.44** | −14.1% | −15.3% | 11 | | 4.57× | 4.57× | +0.37 | +0.15 | 3.47× | 4.36× |
| | rms | 5.10× | 7.57× | −11.3% | −16.8% | 42% | 0% | +0.74 | +1.29 | −11.3% | −16.8% | 13 | | 4.60× | 4.60× | +0.17 | +0.03 | 3.04× | 3.69× |
| | newest | 6.05× | 7.79× | −13.4% | −17.3% | 52% | 0% | +0.57 | +1.29 | −13.4% | −17.3% | 13 | | 4.92× | 4.92× | +0.10 | +0.03 | 3.26× | 3.51× |
| | mean-age | 6.51× | 7.31× | −14.4% | −16.2% | 64% | 0% | +0.45 | +1.29 | −14.4% | −16.2% | 13 | | 4.67× | 4.67× | +0.08 | −0.04 | 3.18× | 3.63× |
| | steep root | 5.49× | 5.75× | −12.2% | −12.7% | 28% | 0% | +0.89 | +1.29 | −12.2% | −12.7% | 13 | | 5.14× | 5.14× | +0.37 | +0.40 | 3.81× | 3.96× |
| | flat root | 4.51× | 4.51× | −10.0% | −10.0% | 1% | 0% | +1.27 | +1.29 | −10.0% | −10.0% | 11 | | 4.62× | 4.62× | +0.94 | +0.95 | 4.53× | 4.56× |
| 12 mo | std | 5.93× | **9.56×** | −13.2% | −21.2% | 43% | 0% | +0.59 | +1.29 | −13.2% | −21.2% | 13 | | 5.39× | 5.39× | −0.05 | +0.04 | 3.59× | 3.83× |
| | rms | 5.57× | **9.72×** | −12.3% | **−21.5%** | 37% | 0% | +0.68 | +1.29 | −12.3% | **−21.5%** | 13 | | 5.21× | 5.21× | +0.09 | +0.17 | 3.39× | 3.78× |
| | newest | 5.92× | 6.86× | −13.1% | −15.2% | 38% | 0% | +0.73 | +1.29 | −13.1% | −15.2% | 13 | | 5.11× | 5.11× | +0.24 | +0.23 | 3.57× | 3.70× |
| | mean-age | 6.03× | 7.80× | −13.4% | −17.3% | 51% | 0% | +0.58 | +1.29 | −13.4% | −17.3% | 13 | | 4.95× | 4.95× | +0.11 | +0.05 | 3.28× | 3.51× |
| | steep root | 5.49× | 5.75× | −12.2% | −12.7% | 28% | 0% | +0.89 | +1.29 | −12.2% | −12.7% | 13 | | 5.14× | 5.14× | +0.37 | +0.40 | 3.81× | 3.96× |
| | flat root | 4.26× | 4.26× | −9.4% | −9.4% | 1% | 0% | +1.27 | +1.29 | −9.4% | −9.4% | 10 | | 4.31× | 4.31× | +0.95 | +0.96 | 4.24× | 4.26× |

**The levels** — each sleeve's first 36 months, their rms and std, the
mean's share of the mean square, the seed's Sharpe, the level each rule
sets, and the vol each sleeve delivered at the rms level since February
2024 and on the holdout; then 1/N on the three sleeves, five ways, on
both spans:

| sleeve | seed | rms | std | mean² / ms | seed Sharpe | rms level | std level | vol at rms level, since Feb 2024 | holdout |
|---|---|---|---|---|---|---|---|---|---|
| pairs book | Feb 2021 – Jan 2024 | 1.6% | 1.6% | 2.0% | −0.49 | **6.30×** | 6.27× | 10.4% | **12.1%** |
| vol sleeve | Jan 2007 – Dec 2009 | 3.7% | 3.5% | **16.8%** | **+1.53** | 2.67× | **2.89×** | 6.5% | 7.8% |
| momentum | Feb 2017 – Jan 2020 | 14.6% | 14.6% | 3.4% | +0.64 | 0.68× | 0.68× | 10.5% | 11.4% |

| book | since Feb 2024 (23 mo): vol | Sharpe | maxDD | holdout (13 mo): vol | Sharpe | worst | maxDD | sleeve vols on the holdout (pairs / vol / momentum) |
|---|---|---|---|---|---|---|---|---|
| unsized | 5.1% | +0.86 | −4.3% | 5.6% | +0.53 | −2.9% | −4.3% | 1.9 / 2.9 / 16.7% |
| shipped sizing, 5× | 5.0% | **+1.56** | −4.2% | 6.0% | **+1.34** | −2.0% | −4.2% | 7.8 / **14.7** / 9.2% |
| shipped sizing, 10× | 6.3% | +1.30 | −5.8% | 7.3% | +0.96 | −3.9% | −5.8% | 8.1 / 20.7 / 9.2% |
| first-36 rms levels | 5.3% | +1.05 | **−3.7%** | 6.7% | +0.81 | −2.8% | **−3.7%** | **12.1** / 7.8 / 11.4% |
| first-36 std levels | 5.3% | +1.09 | −3.6% | 6.7% | +0.84 | −2.8% | −3.6% | 12.0 / 8.5 / 11.5% |

The vol sleeve alone at the std level, 2.89×, on section 26's spans:
seen, +13.2% a year at 5.4% of vol, 0.54 of the target, Sharpe +2.45,
drawdown −10.4%; holdout, 8.5%, +1.29, −6.4%; all 192 months, 5.6%,
+2.32, −10.4%. The rms level's rows are section 26's: 5.0% / −9.6%,
7.8% / −5.9%, 5.2% / −9.6%.

**Prediction 1 held on the net and failed on the letter, and the
letter is the rule.** The cut after September is zero on every gated
row at both frames, October was taken at September's leverage, and the
leverage into November and December is the sized row's to the ninth
decimal: the gate opened into November (September and October were
losses) and let the estimator's cut through, and the estimator by then
held both. The net of cutting is below the sized row's at every cell,
−0.2% to −11.8% against −0.1% to −3.2%. But the gated row did not save
less than the sized one; it saved more at four cells of twelve, the
sample std and the rms at both frames, +8.5% against +4.0% on the
sample std at 6 months, because what a cut saves
is measured against the leverage the sleeve took into September, and
the gated sleeve took 8.33× there against the estimator's 4.08×. That
is the rule. A cut that waits for two losses refuses every other cut,
and a re-lever always passes, so between one pair of losses and the
next the sleeve runs the highest leverage any estimate has asked for
since the pair. The last pair before September 2008 was June and July
2007, −0.15% and −0.29%; the gate opened into August 2007 and then
closed, and in September 2007 the 6-month sample std read March to
August 2007 — six months between −0.29% and +0.60% — and asked for
8.33×. The gated sleeve took it, and refused the thirteen cuts that
followed, October 2007 to October 2008, while the estimator came down
to 4.08×. The rms asked 7.68× the same month and held it the same
thirteen. The exponentials ratchet less, because they ask for less in
a quiet month — 5.33× and 5.63× into September against 4.36× and
4.66× — and the flat root does not ratchet, because it does not cut.
So what October cost at the held leverage was −6.9% on the std at 6
months, −5.8% on the rms, −2.9% to −3.8% on the two EWMAs, −1.6% on the
steep root; at 12 months −4.0%, −2.2%, −1.5%, −2.3%, −1.1%. Section
26's sentence held in letter — November was saved, +1.6% to +8.5% on
the sizing rows, and December cost, +4.6% to +20.3% — and the saving
on November is bigger than section 26's because the sleeve cut from
higher, and so is the cost of December, by more.

**Prediction 2 held.** No gated row is above the raw +0.35 — the best
is the steep root at 12 months, +0.26 — and every gated row is below
its sized row at both frames, the sample std at 6 months from +0.36 to
+0.11. The drawdowns run −18.4% to −27.7% against the sized rows'
−14.4% to −21.2%: the sample std at 6 months took September at 8.33×
(−16.5%) and October at 8.33× (−9.9%), and no December recovers that.

**Prediction 3 failed on 2020 on every letter, and on the holdout on
one, and the 2020 failure is the one the section was asked to test.**
The gate opened into March 2020. January 2020 was −0.11% and February
−0.87%, and the sign gate does not know a basis point from a crash:
two losses are two losses. So the February cut passed, and every gated
row went into March at the sized row's leverage to the digit — 4.31×
to 5.39× — took the same −11.6% to −14.5%, and then the gate was open
again (February and March) and the cut after March passed as well.
From April on the two arms are nearly the same sleeve, and the 2020
Sharpe of the gated rows is within 0.22 of the sized at every cell,
−0.04 to +0.40 on the ten sizing rows against −0.05 to +0.37, nowhere
near the raw +0.98, with the mean leverage 4% to 26% above the sized
row's from the cuts it refused in 2019 and after May. The one thing
the gate did in 2020 that the sized rows did not was before March: the
sample std at 6 months asked 10× in October 2018, on a window of six
quiet months, and the gated sleeve held 10× from October 2018 to
February 2020, seventeen months, while the estimator came down to
5.37× — so it took January and February 2020 at 10×, −9.8% on a loss
of nothing and a loss of under one percent. On the holdout the
sentence held: Dec 2024 to Dec 2025
has no two losses in a row (April 2025 followed +0.27% and preceded
+0.42%), the gate refused the cut after April on every row, and nine of
the twelve gated rows have the raw +1.29 to the digit, because their
leverage did not move in thirteen months and a constant has the raw
Sharpe; the two flat roots moved by 0.1% and round to it. The twelfth
is the sample std at 6 months at +1.44, 0.15 above
the raw, which re-levered to 10× for November and December (section
23's six similar months). What held the leverage was September 2024:
July and August 2024 were −0.79% and −0.01%, the gate opened, the
estimators had just asked for their year's high — 7.57× and 9.72× on
the rms at 6 and 12, 7.79× and 6.86× on the newest-weight EWMA, 9.56×
on the sample std at 12 — and the gated sleeve ran at that for the
next fifteen months. It took April 2025 at 5.8× to 9.7× against the
sized rows' 5.1× to 6.5×: −12.7% to −21.5% in a month the sized rows
lost −11.3% to −14.4%, and a drawdown of the same, since nothing came
back.

**Prediction 4 held on four letters of five.** The gate opened into
11 of the 226 months it could see, 4.9%: August 2007, November and
December 2008, February and March 2016, April 2018, March and April
2020, March 2022, January 2023, September 2024. Three of the eleven
were losses, 27% against 20% for any month on the tape — November
2008, February 2016 at −0.12%, March 2020 — and the mean of the eleven
is +0.40% against +0.39%. A sign is not a forecast. The letter that
failed is 2022: January and February 2022 were −0.01% and −0.06%, one
basis point and six, and the gate opened into March, +0.98%. It made
no difference — every gated 2022 row is within 0.10 of the raw +1.09
and the mean leverage at or above the sized row's at every cell — but
the tape has more pairs of small losses than it has pairs of losses,
and the rule cannot tell them apart. On the whole tape from July 2007
the gate refused a cut in 58% to 75% of months, the gated sleeve ran
2% to 36% above the estimator on average and up to 3.9× it, its Sharpe
is within 0.07 of the sized row's on every row, its vol 1% to 31%
higher, and its drawdown deeper at all twelve cells.

**Prediction 5 failed on the ratio and the drawdown, and held on the
vol.** The seed's std is 3.46% a year against an rms of 3.74%, 0.93 of
it and not within 5%: the mean of January 2007 to December 2009 is 16.8% of
its mean square, and the seed's Sharpe is +1.53, not under 1 — 2008 is
a third of the seed's months and a Sharpe of +0.35, and 2007 and 2009
are the other two thirds. So the std level is 2.89×, 8.1% above the
rms level, and the drawdown at it is −10.4% against −9.6%, 0.8 points.
It delivers 5.4% on the seen span, 0.54 of the target, and that is the
letter that held: section 26's "would deliver more of it" is true by
0.41 points of vol, 5.0% to 5.4%, on a target of 10%. The shortfall is
the seed. December 2008 is 29 ordinary months of the tape since, and
no estimator on the first 36 months gets past it.

**Prediction 6 failed on the pairs book and on the vol sleeve's std
level.** The momentum sleeve's level is 0.68× — its first 36 months
ran at 14.6% a year, above the target — and the pairs book's is 6.30×,
under the cap. The prediction took section 13's 16×, which is what the
63-day daily vol asked in the book's quietest month; on average it
asked 6×, and 36 monthly returns of the book have an rms of 1.6% a
year, which is 6.3×. The std levels are within 0.4% of the rms levels
on the pairs book and the momentum sleeve, whose seeds have means of
2.0% and 3.4% of their mean squares — a Sharpe-0.3 sleeve keeps s²/12
there, and a seed Sharpe of −0.49 keeps as little — and 8.1% above it
on the vol sleeve, prediction 5's number. The book held: 1/N at the
rms levels delivered 6.7% on the holdout, under 7% and under the vol
sleeve alone at 7.8%, and the std-level book 6.7%, the same to the
first decimal, because the only level the std moves is the vol
sleeve's and it is a third of the book.

**Prediction 7 held, and the sleeve vols are the finding under it.**
The levels book's holdout Sharpe is +0.81 against the shipped book's
+1.34, its drawdown −3.7% against −4.2%, its vol 6.7% against 6.0%.
The shipped book holds the vol sleeve at its 5× cap in every holdout
month, 14.7% of vol on a sleeve whose holdout Sharpe is +1.29, and the
pairs book and the momentum sleeve at 7.8% and 9.2% on Sharpes of
+0.37 and +0.27; the levels book holds the vol sleeve at 2.67×, 7.8%,
and the pairs book at 6.30×, 12.1%, the most vol of the three. A level
set on each sleeve's first 36 months is a level set on how quiet the
sleeve's start was, and the pairs book's start was the quietest and
the worst: 1.6% of vol at a Sharpe of −0.49. Since February 2024 it is
+1.05 against +1.56, the drawdown −3.7% against −4.2% — the shallowest
of the five books, because the vol sleeve at 2.67× took April 2025 at
−5.9% where the shipped book's 5× took it at −11.1% — and the vol 5.3%
against 5.0%. The levels miss in both directions on the holdout: the
pairs book's vol rose from 1.6% to 1.9% and the momentum sleeve's from
14.6% to 16.7%, so both delivered more than the target asked, 12.1%
and 11.4%; the vol sleeve delivered 7.8%, section 26's 0.78. The 10×
cap binds on none of the three.

So: a cut that waits for the second loss is a rule about what to do in
the other 95% of months, and in those it is a ratchet. The only cuts
it makes are the ones after a pair of losses, eleven times in nineteen
years, and the leverage it holds between them is the highest any
estimate asked for since the last pair — a quiet six months in 2007
set 8.33× on the sample std and the sleeve carried it into September
2008; a quiet six months in 2018 set 10× and the sleeve carried it into
January 2020; the estimators' highs of September 2024 went into April
2025 at 6 to 10×. It saved November 2008 and cost December, as section
26 said, and the net is four to fifteen times the sized rows' because
the cut it finally made was from a leverage the ratchet had set. And
the sign cannot tell a pair of crashes from a pair of basis points: it
opened into March 2020 on −0.11% and −0.87%, into March 2022 on −0.01%
and −0.06%, and the month after it opened was a loss 27% of the time
against 20% for any month. The std level is section 22's estimator on
the seed, and on this seed the mean is a sixth of the mean square, so
it sits 8% above the rms level and delivers 0.4 points more of a
target it still misses by half. And 1/N at three first-36 levels is a
book sized by how quiet each sleeve's first three years were, which on
these three means the pairs book, at 6.3×, gets the most vol, and the
book's Sharpe is +0.81 where the shipped book, with the vol sleeve at
its cap, is +1.34; what the levels buy is the drawdown, −3.7% against
−4.2%, because the vol sleeve at 2.67× is the vol sleeve at half the
cap.

What this does not do: one gate, on the sign, waiting for two; a gate
on the size of the loss — two months that each cost more than an
ordinary month of the estimate — would not have opened into March
2022 ~~and would still have opened into March 2020~~ (section 29 runs
it: it did not open into March 2020 either, because January 2020's
−0.11% is under an estimator-sigma month on any row, and it took March
at 10× on the sample rows), and the ratchet is
in the rule and not the gate: a version that defers a cut by one
month rather than refusing it, so the cut arrives a month late unless
a gain cancels it, is the rule that would not have carried 8.33× for
thirteen months, and this section did not run it (section 28 runs it,
and it carried 4.08× for one month; the gate on the estimate, the other
wording, is run beside it and is the ratchet again); the levels are one
seed length, 36 months, on three sleeves whose first 36 months were a
crash, a drawdown and a quiet stretch, and a seed of 60 or 120 would
be a different book (section 28 sets both on the vol sleeve, 2.98× and
3.64×; the book cannot be run, since the pairs book has 59 months); and
the books are the sleeve levels and 1/N with no allocator behind them,
because the allocator's question — what a risk-based rule does with
three constants — is the one section 11 answered when the constants
were the trailing estimates, and it has not been asked of these
(section 28 asks it, and two of the four rules cannot see the
constants at all).

### 28. Gate the cut on the estimate and defer it a month, and find a ratchet is what every refusal becomes — the estimate gate never opened through the three losses of 2008 on the 6-month sample rows and held 4.08× into a March 2009 the estimator sized at 1.39×, while the deferral never holds twice and buys the month after the first ask, which was May 2025 at April's leverage and not April 2020; and two of the four risk-based rules cannot see a constant level at all, because scaling a sleeve scales their weight on it by the inverse, so the levels set the gross and nothing else, while min variance and HRP budget in dollars and move their mix from the pairs book to the vol sleeve

Reproduce with: `python holdout.py --confirm` (written beside sections
19–27 in the same results file, without re-running them; section 27's
sized and sign-gated arms, its three levels and its levels book on the
holdout, and section 26's 2.67×, are re-run and checked against the file
to the digit)

Section 27 gated the cut on the sign of the tape, found the gate is a
ratchet — between one pair of losses and the next it holds the highest
leverage any estimate has asked for since — and closed by asking whether
that is what every confirmation rule becomes. It named two it had not
run. The first is section 26's other wording of the rule, a gate on the
estimate: a cut passes only when the estimate it was read from has risen
two months running, which is a different gate for every row and, for a
window, as much about the month leaving as the month arriving. The
second is the rule section 27 said "would not have carried 8.33× for
thirteen months": a cut deferred by a month rather than refused. The
first month the estimator asks for a cut below what the sleeve is
running, the sleeve holds; if it still asks the month after, the cut is
taken at that month's ask, which by then holds the month the sleeve
waited through; a re-lever always passes and clears whatever was
pending. So nothing is refused twice in a row, and the month after any
first ask is run at the leverage the sleeve took into the month that
asked. Both run beside section 27's two arms (`confirmation_sweep`,
`wait_for_estimate_rise`, `defer_cut`), on its six rows at its two
frames, through 2008 month by month and 2020, 2022 and the holdout as
before — and this time the whole frame is read too, from July 2007 or
January 2008 to December 2025: how often each rule opens, how often it
refuses, how many months it holds the sleeve above the estimator, by how
much on average, by how much at most and when, and the longest hold.
Then the two questions section 27 left beside the levels. The allocator
proper on three constants (`levels_allocator_study`): from February
2024, the first month all three first-36 levels exist, every scheme in
`allocators()` is run on the sleeves unsized, on the sleeves at their rms
levels, and on the shipped sizing at its 5× cap, at section 20's 6- and
12-month windows, since 24 would leave nothing of a 23-month panel to
trade; the three are scored on the months all three trade, and beside
the scores what each rule actually held — the weight on each sleeve
times the sleeve's level is the exposure to the raw sleeve, and the
exposures are compared month by month with the weights the same rule put
on the sleeves unsized, with the shrinkage on as section 11 runs it and
with it off. And the seed (`level_seed_study`): the vol sleeve, the one
with the tape for it, at a level set on its first 36, 60 and 120 months,
rms and std, each run forward from the month it exists. Seven
predictions, written first: (1) on the estimate gate the cut into
November 2008 passes on every row at both frames, so the leverage into
November is the sized row's to the digit at all twelve cells and into
December at ten or more; the leverage into September is under 1.5 times
the sized row's at every cell, where the sign gate took 1.0 to 2.0; and
its net of cutting sits below the sized row's and above the sign gate's
at every cell; (2) the deferral takes October at September's leverage
and November at the sized row's, both to the digit at every cell, its
net sits between the sized row's and the sign gate's at every cell, no
confirmation row beats the raw 2008 Sharpe of +0.35, and the order
sized, deferred, sign holds at nine cells of twelve or more; (3) the
estimate gate opens into 15% to 35% of the tape's months on the sample
std and the rms at 6 months and into 8% to 25% on the other rows, holds
the sleeve above the estimator in 30% to 55% of months and the deferral
in under 35%, both under the sign gate's 58% to 75% at every row, and
the most either runs above the estimator in any month is under 2.0
times for the estimate gate and 1.5 for the deferral, where the sign
gate reached 3.9; (4) into April 2025 the estimate-gated leverage is
within 15% of the sized row's at ten cells of twelve and the deferred
within 20% above it at every cell, so each row's April is within 2.5
points of the sized row's, and the sign gate's 5.8× to 9.7× is
reproduced by neither; (5) the deferral runs the month after a loss at
the leverage it took into the loss, so its Sharpe is above the sized
row's in 2020 and on the holdout at every cell and below it in 2008 at
every cell, and the estimate gate goes the same way in 2020 and on the
holdout at ten cells of twelve or more; (6) a rule that sets weights
from the covariance alone cannot see a constant, since scaling a sleeve
by L scales its weight by 1/L before the weights are renormalized, so
for inverse vol, risk parity, HRP, min variance and max Sharpe the
exposures on the levels panel are the unsized panel's weights to within
1e-3 in every month at both lookbacks and each rule's Sharpe on the
levels panel is within 0.10 of its Sharpe on the sleeves unsized over
the same months, what the levels set is one number a month, the gross,
which moves by under 1.5 times on every rule, equal weight is the one
rule that sees the levels and section 27's +0.81 is its holdout row to
the digit, and the shipped sizing, not being a constant, differs from
the unsized panel by more than 0.10 of Sharpe at most of the ten
rule-lookback cells; (7) each longer seed sets a higher level because
the months it adds are quieter than 2008 — 2.9× to 3.5× at 60 months
and 3.3× to 4.2× at 120 on the rms, under the whole tape's 3.82× at 60
and within 15% of it at 120 — the std level sits above the rms level by
less at each longer seed, 8% at 36, under 8% at 60, under 5% at 120, as
the seed's mean becomes a smaller share of its mean square, the vol
each level delivers on the holdout is the level times the raw sleeve's
2.9% to within 1%, and on the span from January 2017 the 120-month
level's drawdown is 20% to 40% deeper than the 36-month level's.

One held whole. Two held on the letters that could only hold and failed
on the ones that could not. Four failed, and three of the four failed on
the clause that was the point. (Before any of it: the sized and
sign-gated arms give back section 27's Sharpe, mean leverage, drawdown
and leverage into the worst month at every cell of every span to the
digit, the three levels are section 27's, equal weight on the levels
panel over the holdout is section 27's levels book at +0.81 and 6.7%,
and the 36-month level is section 26's 2.671203×.)

**2008, four arms** — the leverage into each month of the run and into
December, the net of cutting, the year's Sharpe and drawdown; in each
cell the sized row, then the sign gate, the estimate gate, the deferral.
The sized and sign columns are section 27's. The raw year: Sharpe +0.35,
drawdown −4.6%:

| frame | row | into Sep (sized / sign / estimate / deferred) | into Oct | into Nov | into Dec | net of cutting | Sharpe | maxDD |
|---|---|---|---|---|---|---|---|---|
| 6 mo | std | 4.08× / 8.33× / 4.08× / 4.08× | 2.53× / 8.33× / **4.08×** / 4.08× | 2.66× / 2.66× / **4.08×** / 2.66× | 2.77× / 2.77× / **4.08×** / 2.77× | −0.8% / −11.8% / **+0.0%** / −2.7% | +0.36 / +0.11 / +0.33 / +0.27 | −14.4% / −27.7% / −17.9% / −16.0% |
|  | rms | 3.92× / 7.67× / 3.92× / 3.92× | 2.75× / 7.67× / **3.92×** / 3.92× | 2.82× / 2.82× / **3.92×** / 2.82× | 2.51× / 2.51× / **3.92×** / 2.82× | −2.1% / −11.5% / **+0.0%** / −2.4% | +0.31 / +0.09 / **+0.48** / +0.30 | −14.5% / −26.2% / −17.2% / −15.8% |
|  | newest | 4.36× / 5.33× / 4.36× / 4.36× | 2.86× / 5.33× / 4.36× / 4.36× | 2.78× / 2.78× / 2.78× / 2.78× | 2.55× / 2.55× / 2.55× / 2.78× | −2.4% / −6.3% / −4.2% / −3.4% | +0.28 / +0.17 / +0.16 / +0.24 | −15.4% / −19.7% / −17.0% / −17.0% |
|  | mean-age | 4.66× / 5.63× / 4.66× / 4.66× | 2.45× / 5.63× / 4.66× / 4.66× | 2.44× / 2.44× / 2.44× / 2.44× | 2.25× / 2.25× / 2.25× / 2.44× | −2.8% / −7.5% / −5.4% / −4.7% | +0.23 / +0.13 / +0.05 / +0.14 | −15.1% / −20.1% / −17.4% / −17.4% |
|  | steep root | 4.49× / 5.09× / 4.49× / 4.49× | 3.72× / 5.09× / 4.49× / 4.49× | 3.59× / 3.59× / 3.59× / 3.59× | 3.37× / 3.37× / 3.37× / 3.59× | −1.8% / −4.0% / −2.7% / −1.9% | +0.32 / +0.24 / +0.27 / +0.31 | −17.6% / −20.0% / −18.4% / −18.4% |
|  | flat root | 4.95× / 4.98× / 4.95× / 4.95× | 4.89× / 4.98× / 4.95× / 4.95× | 4.88× / 4.88× / 4.88× / 4.88× | 4.85× / 4.85× / 4.85× / 4.88× | −0.2% / −0.3% / −0.3% / −0.2% | +0.35 / +0.34 / +0.34 / +0.35 | −21.2% / −21.4% / −21.3% / −21.3% |
| 12 mo | std | 4.96× / 6.62× / 4.96× / 4.96× | 3.21× / 6.62× / 4.96× / 4.96× | 2.98× / 2.98× / 2.98× / 2.98× | 2.70× / 2.70× / 2.70× / 2.98× | −3.2% / −8.8% / −5.3% / −4.2% | +0.23 / +0.07 / +0.20 / +0.25 | −17.1% / −23.5% / −18.9% / −18.9% |
|  | rms | 3.99× / 5.08× / 3.99× / 3.99× | 3.25× / 5.08× / 3.99× / 3.99× | 3.10× / 3.10× / 3.10× / 3.10× | 2.81× / 2.81× / 2.81× / 3.10× | −2.1% / −5.3% / −3.0% / −1.9% | +0.33 / +0.18 / +0.30 / **+0.34** | −15.6% / −19.4% / −16.3% / −16.3% |
|  | newest | 4.39× / 4.66× / 4.39× / 4.39× | 3.40× / 4.66× / 4.39× / 4.39× | 3.27× / 3.27× / 3.27× / 3.27× | 3.04× / 3.04× / 3.04× / 3.27× | −2.1% / −3.8% / −3.2% / −2.4% | +0.31 / +0.24 / +0.24 / +0.30 | −16.7% / −18.5% / −17.7% / −17.7% |
|  | mean-age | 4.44× / 4.85× / 4.44× / 4.44× | 2.95× / 4.85× / 4.44× / 4.44× | 2.85× / 2.85× / 2.85× / 2.85× | 2.62× / 2.62× / 2.62× / 2.85× | −2.5% / −5.1% / −4.3% / −3.4% | +0.29 / +0.19 / +0.18 / +0.26 | −15.7% / −18.4% / −17.3% / −17.3% |
|  | steep root | 4.40× / 4.59× / 4.40× / 4.40× | 3.67× / 4.59× / 4.40× / 4.40× | 3.55× / 3.55× / 3.55× / 3.55× | 3.34× / 3.34× / 3.34× / 3.55× | −1.7% / −3.0% / −2.6% / −1.8% | +0.32 / +0.26 / +0.27 / +0.31 | −17.3% / −18.6% / −18.1% / −18.1% |
|  | flat root | 4.46× / 4.47× / 4.46× / 4.46× | 4.42× / 4.47× / 4.46× / 4.46× | 4.41× / 4.41× / 4.41× / 4.41× | 4.39× / 4.39× / 4.39× / 4.41× | −0.1% / −0.2% / −0.2% / −0.1% | +0.35 / +0.34 / +0.34 / +0.35 | −19.3% / −19.4% / −19.4% / −19.4% |

**2020 and the holdout, four arms** — the leverage into the worst month,
the cut after it, the Sharpe over the span and the drawdown, in the same
order. The raw 2020 Sharpe is +0.98 and the raw holdout +1.29:

| frame | row | 2020: into March (sized / sign / estimate / deferred) | cut after March | Sharpe | maxDD |
|---|---|---|---|---|---|
| 6 mo | std | 4.57× / 4.57× / 4.57× / 4.57× | 51% / 51% / 51% / **0%** | +0.37 / +0.15 / +0.36 / **+0.48** | −16.4% / −19.9% / −16.6% / −16.6% |
|  | rms | 4.60× / 4.60× / 5.05× / 5.05× | 49% / 49% / 53% / 53% | +0.17 / +0.03 / +0.09 / +0.10 | −16.3% / −18.5% / −17.4% / −17.4% |
|  | newest | 4.92× / 4.92× / 5.63× / 5.63× | 52% / 52% / 58% / 58% | +0.10 / +0.03 / −0.01 / −0.01 | −17.5% / −18.4% / −19.3% / −19.3% |
|  | mean-age | 4.67× / 4.67× / **5.98×** / 5.98× | 60% / 60% / 69% / 69% | +0.08 / −0.04 / −0.10 / −0.10 | −17.1% / −18.7% / −20.5% / −20.5% |
|  | steep root | 5.14× / 5.14× / 5.36× / 5.36× | 32% / 32% / 35% / 35% | +0.37 / +0.40 / +0.34 / +0.34 | −17.9% / −18.0% / −18.4% / −18.4% |
|  | flat root | 4.62× / 4.62× / 4.62× / 4.62× | 2% / 2% / 2% / 2% | +0.94 / +0.95 / +0.94 / +0.94 | −16.0% / −16.0% / −16.0% / −16.0% |
| 12 mo | std | 5.39× / 5.39× / 5.39× / 5.39× | 46% / 46% / 46% / **0%** | −0.05 / +0.04 / −0.06 / **+0.07** | −19.6% / −19.9% / −19.9% / −19.9% |
|  | rms | 5.21× / 5.21× / 5.59× / 5.59× | 42% / 42% / 46% / 46% | +0.09 / +0.17 / +0.04 / +0.05 | −18.2% / −18.8% / −19.2% / −19.2% |
|  | newest | 5.11× / 5.11× / 5.46× / 5.46× | 40% / 40% / 44% / 44% | +0.24 / +0.23 / +0.19 / +0.19 | −17.9% / −18.2% / −18.8% / −18.8% |
|  | mean-age | 4.95× / 4.95× / 5.61× / 5.61× | 51% / 51% / 57% / 57% | +0.11 / +0.05 / +0.01 / +0.01 | −17.6% / −18.3% / −19.3% / −19.3% |
|  | steep root | 5.14× / 5.14× / 5.36× / 5.36× | 32% / 32% / 35% / 35% | +0.37 / +0.40 / +0.34 / +0.34 | −17.9% / −18.0% / −18.4% / −18.4% |
|  | flat root | 4.31× / 4.31× / 4.31× / 4.31× | 2% / 2% / 2% / 2% | +0.95 / +0.96 / +0.95 / +0.95 | −14.9% / −14.9% / −14.9% / −14.9% |

| frame | row | holdout: into April 2025 (sized / sign / estimate / deferred) | cut after April | Sharpe | maxDD |
|---|---|---|---|---|---|
| 6 mo | std | 6.38× / 6.91× / 6.38× / 6.38× | 57% / 0% / 0% / 0% | +0.90 / +1.44 / +1.18 / +0.97 | −14.1% / −15.3% / −14.1% / −14.1% |
|  | rms | 5.10× / 7.57× / 5.10× / 5.10× | 42% / 0% / 0% / 0% | +0.74 / +1.29 / +1.01 / +0.83 | −11.3% / −16.8% / −11.3% / −11.3% |
|  | newest | 6.05× / 7.79× / 6.05× / 6.05× | 52% / 0% / 0% / 0% | +0.57 / +1.29 / **+1.28** / +0.65 | −13.4% / −17.3% / −13.4% / −13.4% |
|  | mean-age | 6.51× / 7.31× / 6.51× / 6.51× | 64% / 0% / 0% / 0% | +0.45 / +1.29 / **+1.27** / +0.57 | −14.4% / −16.2% / −14.4% / −14.4% |
|  | steep root | 5.49× / 5.75× / 5.49× / 5.49× | 28% / 0% / 0% / 0% | +0.89 / +1.29 / +1.09 / +0.93 | −12.2% / −12.7% / −12.2% / −12.2% |
|  | flat root | 4.51× / 4.51× / 4.51× / 4.51× | 1% / 0% / 0% / 0% | +1.27 / +1.29 / +1.28 / +1.27 | −10.0% / −10.0% / −10.0% / −10.0% |
| 12 mo | std | 5.93× / 9.56× / 5.93× / 5.93× | 43% / 0% / 0% / 0% | +0.59 / +1.29 / +0.66 / +0.66 | −13.2% / −21.2% / −13.2% / −13.2% |
|  | rms | 5.57× / 9.72× / 5.57× / 5.57× | 37% / 0% / 0% / 0% | +0.68 / +1.29 / +0.74 / +0.73 | −12.3% / −21.5% / −12.3% / −12.3% |
|  | newest | 5.92× / 6.86× / 5.92× / 5.92× | 38% / 0% / 0% / 0% | +0.73 / +1.29 / **+1.28** / +0.79 | −13.1% / −15.2% / −13.1% / −13.1% |
|  | mean-age | 6.03× / 7.80× / 6.03× / 6.03× | 51% / 0% / 0% / 0% | +0.58 / +1.29 / **+1.28** / +0.66 | −13.4% / −17.3% / −13.4% / −13.4% |
|  | steep root | 5.49× / 5.75× / 5.49× / 5.49× | 28% / 0% / 0% / 0% | +0.89 / +1.29 / +1.09 / +0.93 | −12.2% / −12.7% / −12.2% / −12.2% |
|  | flat root | 4.26× / 4.26× / 4.26× / 4.26× | 1% / 0% / 0% / 0% | +1.27 / +1.29 / +1.28 / +1.27 | −9.4% / −9.4% / −9.4% / −9.4% |

**The whole frame** — July 2007 (6-month) or January 2008 (12-month) to
December 2025, 222 and 216 months: the share of months each rule opened
into, the share it held the sleeve above the estimator, by how much on
average and at most, the longest hold, and the frame's Sharpe and vol
on all four arms:

| frame | row | opens (sign / estimate / deferred) | months above the estimator | mean over the estimator | most over it, and when | longest hold | Sharpe (sized / sign / estimate / deferred) | vol |
|---|---|---|---|---|---|---|---|---|
| 6 mo | std | 5.0% / 26.1% / 22.1% | 58% / 25% / 27% | 1.21 / 1.04 / 1.04 | 3.39 (2012-02) / **2.94 (2009-03)** / 2.32 (2025-05) | 15 / 9 / **1** | +2.25 / +2.24 / +2.25 / +2.25 | 13.4% / 16.3% / 14.1% / 13.9% |
|  | rms | 5.0% / 23.9% / 24.3% | 74% / 36% / 34% | 1.30 / 1.07 / 1.04 | 3.26 (2015-10) / 2.10 (2015-10) / 2.10 (2015-10) | 26 / 6 / 1 | +2.05 / +1.98 / +2.00 / +2.04 | 10.2% / 13.4% / 11.1% / 10.6% |
|  | newest | 5.0% / 10.4% / 14.9% | 64% / 39% / 27% | 1.16 / 1.09 / 1.03 | 2.71 (2025-05) / 2.10 (2025-05) / 2.10 (2025-05) | 23 / **18** / 1 | +1.93 / +1.92 / +1.93 / +1.89 | 10.0% / 11.7% / 10.8% / 10.3% |
|  | mean-age | 5.0% / 10.4% / 19.8% | 69% / 46% / 29% | 1.23 / 1.12 / 1.05 | 3.85 (2015-10) / 2.80 (2025-05) / 2.80 (2025-05) | 23 / 18 / 1 | +1.94 / +2.01 / +1.94 / +1.87 | 10.3% / 12.4% / 11.6% / 11.0% |
|  | steep root | 5.0% / 11.3% / 14.9% | 63% / 36% / 24% | 1.07 / 1.03 / 1.01 | 1.45 (2025-05) / 1.38 (2025-05) / 1.38 (2025-05) | 41 / 18 / 1 | +1.90 / +1.95 / +1.89 / +1.88 | 9.5% / 10.1% / 9.7% / 9.7% |
|  | flat root | 5.0% / 15.8% / 21.2% | 73% / 37% / 26% | 1.03 / 1.00 / 1.00 | 1.08 (2012-03) / 1.01 (2025-05) / 1.01 (2025-05) | 85 / 11 / 1 | +2.08 / +2.11 / +2.08 / +2.08 | 10.4% / 10.6% / 10.5% / 10.5% |
| 12 mo | std | 4.6% / 23.6% / 20.8% | 65% / 27% / 29% | 1.20 / 1.03 / 1.02 | 2.92 (2025-07) / 1.77 (2025-05) / 1.86 (2020-04) | 18 / 8 / 1 | +1.98 / +2.04 / +1.96 / +1.95 | 12.4% / 15.4% / 12.9% / 12.9% |
|  | rms | 4.6% / 25.5% / 22.2% | 75% / 29% / 32% | 1.23 / 1.02 / 1.02 | 2.95 (2025-09) / 1.71 (2015-10) / 1.69 (2015-10) | 23 / 6 / 1 | +1.89 / +1.85 / +1.88 / +1.87 | 10.2% / 13.0% / 10.6% / 10.6% |
|  | newest | 4.6% / 11.1% / 14.8% | 60% / 35% / 23% | 1.08 / 1.06 / 1.01 | 1.88 (2025-05) / 1.62 (2025-05) / 1.62 (2025-05) | 24 / 18 / 1 | +1.86 / +1.89 / +1.87 / +1.84 | 9.7% / 10.5% / 10.2% / 9.9% |
|  | mean-age | 4.6% / 10.6% / 14.4% | 62% / 38% / 25% | 1.15 / 1.09 / 1.03 | 2.63 (2025-05) / 2.04 (2025-05) / 2.04 (2025-05) | 23 / 18 / 1 | +1.88 / +1.90 / +1.89 / +1.85 | 10.0% / 11.5% / 10.8% / 10.3% |
|  | steep root | 4.6% / 10.6% / 14.4% | 62% / 35% / 23% | 1.06 / 1.03 / 1.01 | 1.45 (2025-05) / 1.38 (2025-05) / 1.38 (2025-05) | 41 / 18 / 1 | +1.87 / +1.94 / +1.86 / +1.85 | 9.5% / 9.9% / 9.7% / 9.6% |
|  | flat root | 4.6% / 13.0% / 17.6% | 68% / 36% / 24% | 1.02 / 1.00 / 1.00 | 1.06 (2012-03) / 1.01 (2025-05) / 1.01 (2025-05) | 85 / 20 / 1 | +2.06 / +2.08 / +2.06 / +2.06 | 9.7% / 9.8% / 9.7% / 9.7% |

**The allocator on three constants** — the levels are section 27's,
6.30× on the pairs book, 2.67× on the vol sleeve, 0.68× on the momentum
sleeve; the 6-month window trades August 2024 to December 2025, 17
months, the 12-month window February to December 2025, 11. Each rule's
Sharpe, vol and drawdown on the three panels over the same months; the
largest gap in any month between the rule's exposures on the levels
panel (weight times level, over their sum) and its weights on the
sleeves unsized, with the shrinkage on and off; and the gross the levels
panel's weights add up to in raw-sleeve terms:

| rule | unsized: Sharpe / vol / maxDD | first-36 levels | shipped sizing at 5× | mix gap to unsized, shrunk / unshrunk | gross on the levels, min–max |
|---|---|---|---|---|---|
| 6 mo: equal weight | +0.94 / 5.0% / −4.3% | +1.07 / 5.8% / −3.7% | +1.78 / 5.4% / −4.2% | 3e-01 / 3e-01 | 3.22–3.22× |
| inverse vol | +1.28 / 1.9% / −1.4% | +1.24 / 5.9% / −4.4% | +1.33 / 6.3% / −5.3% | 1e-04 / **2e-16** | 2.68–3.48× |
| risk parity | +1.34 / 1.9% / −1.5% | +1.35 / 5.7% / −4.5% | +1.36 / 6.3% / −5.4% | 3e-02 / **1e-14** | 2.68–3.46× |
| HRP | +0.99 / 1.9% / −1.3% | **+1.31** / 6.5% / −5.5% | +1.03 / 7.4% / −6.5% | 3e-01 / 3e-01 | 2.55–3.49× |
| min variance | +1.06 / 2.0% / −1.3% | **+1.31** / 6.6% / −5.6% | +1.11 / 7.4% / −6.5% | 4e-01 / 8e-01 | 2.55–3.58× |
| max Sharpe | +0.86 / 4.7% / −3.0% | +0.27 / 9.5% / −10.6% | +0.51 / 12.7% / −12.4% | 2e-01 / 5e-07 | **0.68–6.30×** |
| 12 mo: equal weight | +0.06 / 5.5% / −2.9% | +0.47 / 6.5% / −2.8% | +1.16 / 5.9% / −3.7% | 3e-01 / 3e-01 | 3.22–3.22× |
| inverse vol | +0.61 / 1.9% / −1.0% | +0.60 / 6.0% / −3.2% | +0.59 / 5.9% / −3.9% | 8e-05 / 2e-16 | 3.09–3.39× |
| risk parity | +0.68 / 1.9% / −1.0% | +0.68 / 6.0% / −3.2% | +0.62 / 5.9% / −3.9% | 2e-02 / 4e-15 | 2.96–3.39× |
| HRP | +0.49 / 1.8% / −1.1% | +0.77 / 6.5% / −4.1% | +0.21 / 6.1% / −3.9% | 3e-01 / 3e-01 | 2.93–3.51× |
| min variance | +0.51 / 1.8% / −1.1% | +0.72 / 6.4% / −4.1% | +0.27 / 6.2% / −3.9% | 4e-01 / 5e-01 | 2.60–3.51× |
| max Sharpe | +0.59 / 3.7% / −2.3% | +0.04 / 8.7% / −6.7% | −0.01 / 12.4% / −10.3% | 4e-02 / 5e-07 | 1.44–3.78× |

The mean weights at the 6-month window, pairs / vol / momentum: inverse
vol 52 / 42 / 6% on the sleeves unsized, 26 / 49 / 26% on the levels
panel, which is 1.64 / 1.30 / 0.17 of the raw sleeves, the same 52 / 42
/ 6 of a 3.1× gross; risk parity the same to the point. HRP 60 / 39 /
1% unsized and 1.24 / 1.68 / 0.12 on the levels, 41 / 55 / 4 of its
gross; min variance 59 / 41 / 1% and 1.28 / 1.64 / 0.12, 42 / 54 / 4.
Max Sharpe 31 / 55 / 14% unsized and 1.29 / 1.43 / 0.18.

**The seed** — the vol sleeve's level on its first 36, 60 and 120
months; the whole tape's rms sets 3.82×:

| seed | months | rms | std | mean² / ms | seed Sharpe | rms level | std level | std over rms | over the whole tape's | vol at the rms level, seen (from) | holdout | maxDD since the level | maxDD from Jan 2017 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 36 | Jan 2007 – Dec 2009 | 3.7% | 3.5% | 16.8% | +1.53 | 2.67× | 2.89× | 1.081 | 0.70 | 5.0% (Jan 2010) | 7.8% | −9.6% | −9.6% |
| 60 | Jan 2007 – Dec 2011 | 3.4% | 3.0% | 23.5% | +1.90 | 2.98× | 3.38× | **1.133** | 0.78 | 5.5% (Jan 2012) | 8.7% | −10.7% | −10.7% |
| 120 | Jan 2007 – Dec 2016 | 2.7% | 2.3% | **28.8%** | **+2.20** | 3.64× | 4.30× | **1.180** | 0.95 | 7.5% (Jan 2017) | 10.7% | −13.0% | −13.0% |

At the std levels: 5.4%, 6.2% and 8.9% of vol on the seen span, 8.5%,
9.9% and 12.6% on the holdout, drawdowns of −10.4%, −12.1% and −15.3%.

**Prediction 1 failed on the clause it was written for, and the failure
is the section.** On the two sample rows at 6 months the estimate gate
never opened through the run: the cut after September is zero, the cut
after October is zero, the cut after November is zero, and the sleeve
took September, October, November and December at 4.08× on the sample
std and 3.92× on the rms — the leverage it had going in, which was the
sized row's to the digit, because August 2008 was a re-lever on both.
The net of cutting is zero because nothing was cut. The reason is what
section 27 said the gate on the estimate would be: for a window, a
statement about the month leaving as much as the month arriving, and
through a run of losses of the same size a window's estimate does not
rise two months running. The 6-month sample std rose into October,
September having come in for March; into November it fell, because
October was a loss near the mean of six months that were now mostly
losses, and section 26's sentence about the std reading three losses as
a trend with no dispersion is the same fact seen from the other side
(the sized row's cut after October was −5%, a re-lever); into December
it rose again, and one rise is not two. The 6-month rms rose into
October, fell into November (its cut after October was −2%) and rose
into December, and so cut after December, 61%, into a January that was
a gain. The 12-month sample rows and the four exponentials did open —
their estimates hold twelve or thirty-six months and a second loss
cannot push a mean out — so on those ten cells the cut after October
passed and the leverage into November and December is the sized row's
to the digit, which is the ten of twelve the prediction's first clause
got. Into September every row is the sized row's to the digit (held),
because the estimate gate's hold before September was the estimator's
own ask and the sign gate's was August 2007's. The net is between the
sized row's and the sign gate's at the ten cells where the gate opened,
and above the sized row's at the two where it did not, so the clause
failed by those two cells, and they are the two the prediction was
about.

**Prediction 2 held on the deferral's two letters and failed on the
rest, and the rest is the deferral's own rule.** The deferral took
October at September's leverage to the digit at every cell — section
27's "the rule that would not have carried 8.33× for thirteen months"
is right, it carried 4.08× for one — and November at the sized row's to
the digit at every cell, since the ask into November was the second ask
in a row. December is where the deferral is not the sized row: the cut
the estimator asked for after November was a first ask again at every
sizing row, so the deferral refused it and took December's +3.65% at
November's leverage, 2.82× against 2.51× on the 6-month rms, 3.10×
against 2.81× at 12 months, and that is why its net sits above the
sized row's at one cell, the 12-month rms, −1.9% against −2.1%, and
between the sized row's and the sign gate's at the other nine. On the
year's Sharpe the 12-month std and rms deferred are +0.25 and +0.34
against +0.23 and +0.33, the two deferred rows above their sized rows,
so the order sized, deferred, sign holds at eight cells of ten. And a
confirmation row is above the raw +0.35: the 6-month rms estimate gate
at +0.48, which is not a cut that helped but a sleeve that held 3.92×
through four months the estimator sized at 2.5× to 2.8× — the raw year
at a constant leverage has the raw Sharpe, and the gated row's year is
not constant, since from January to August it held above the estimator
where the estimator's cuts were into gains. The best confirmation row in
2008 is a row that did nothing in the months the rule was built for.

**Prediction 3 failed on the estimate gate and held on the deferral,
and together they answer section 27's question.** The estimate gate
opens into 24% to 26% of months on the sample rows at both frames (the
prediction's band for 12 months was 8% to 25%, so the 12-month rms
failed it by half a point) and into 10% to 16% on the exponentials
and the roots; it holds the sleeve above the estimator in 25% to 46% of
months, under 30% on three rows; and the most it ran above the
estimator in a month is 2.94 times, on the 6-month sample std in March
2009, with holds of 6 to 20 months. That is a ratchet. The 6-month
sample std went into September 2008 at 4.08×, refused every cut for
nine months while the estimator went to 1.39× in March 2009, and was
still at 4.08× in June; the exponentials refused the cut after April
2025 and every cut since, eight months to the end of the tape at the
April leverage, because a 36-month exponential rises only when a
month's square is above its running estimate and two such months in a
row have not come — and their longest hold, eighteen months, was March
2018 to August 2019, a quiet stretch in which the same thing was true. So the estimate gate is the sign gate with the opening rate
set by the estimator instead of by the tape: opens five times as often
on a window and twice as often on an exponential, holds for a third to
a half of the months instead of two thirds, and reaches 2.9 times the
estimator instead of 3.9. The deferral is the other thing. Its longest
hold is one month at every row, by construction, and its mean over the
estimator is 1.00 to 1.05; the most it ran above the estimator is 2.80
times, in May 2025 on the 6-month mean-age row, which is one month at
the April leverage the estimator wanted to cut 64% from. Both rules hold
the sleeve above the estimator less often than the sign gate at every
row, and the under-2 and under-1.5 clauses failed because a single
month at a refused 64% cut is 2.8 times, whichever rule refused it.

**Prediction 4 held, and trivially.** Into April 2025 the estimate gate
and the deferral are the sized row's leverage to the digit at all twelve
cells, because March 2025's ask was a re-lever or the same ask on every
row and a re-lever always passes; the sign gate's 5.8× to 9.7× came
from refusing the cuts of October 2024 to March 2025, which these two
rules let through within a month or two. The April loss is the sized
row's at every cell.

**Prediction 5 held on the holdout, failed in 2020 on eight cells of
ten and in 2008 on one, and the 2020 failure is the deferral's rule
read correctly.** On the holdout the deferral is above the sized row at
every cell, +0.57 to +0.97 against +0.45 to +0.90 on the sizing rows:
the cut after April 2025 was a first ask on every row, it was deferred,
May 2025 was run at April's leverage, and May was a gain. In 2020 the
same thing happened on two rows only, the sample std at 6 and 12 months
(+0.48 against +0.37, +0.07 against −0.05), where the cut after March
was zero on the deferred arm. On the other eight the estimator had
already asked for a cut into March — the rms, the exponentials and the
steep root were all coming down from a quiet 2019 — so the ask into
April was the second in a row and the cut passed on time, 53% to 69%,
and the deferred row is the sized row's April and worse than it over
the year because the ask into March had been refused: into March at
5.05× to 5.98× against 4.60× to 5.21×. A deferral defers the first ask,
and whether the month after a loss is run at the loss's leverage depends
on whether the estimator was already cutting when the loss came. In
2008 it was not — August was a re-lever on every row — so October was
run at September's leverage and the deferral is below the sized row at
nine cells of ten, the 12-month rms being the tenth, by December. The
estimate gate went the same way as the deferral on the holdout at every
cell (above the sized row, and further: +1.27 and +1.28 on the four
exponential cells, within two hundredths of the raw, because the gate
closed after April and never reopened, so the holdout from May is a
constant) and in 2020 at eight of ten, where both were below the sized
row for the same refused cut into March.

**Prediction 6 failed on two of the five rules and on the shrinkage,
and held on the three it is true of.** With the shrinkage off, inverse
vol, risk parity and max Sharpe hand back the unsized panel's weights
from the levels panel to 2e-16, 1e-14 and 5e-7 in every month at both
windows: scaling a sleeve by L scales its variance by L², the inverse
vol weight by 1/L, the risk-parity weight by 1/L because a risk
contribution is invariant to the scale of the asset that carries it,
and the tangency weight by 1/L because Σ⁻¹μ scales that way, and the
exposure — the weight times the level — is the unsized weight. Min
variance and HRP do not: 0.8 and 0.3 at the 6-month window with the
shrinkage off. The prediction said a rule that sets weights from the
covariance alone cannot see a constant, and that is wrong for a rule
whose budget constraint is in dollars. Min variance minimizes the
variance of a dollar of book and a dollar of the pairs book at 6.3×
carries forty times the variance it carries unsized, so the rule that
put 59% on the pairs book and 1% on momentum unsized puts 20% and 18% on
the levels panel, 42 / 54 / 4 of its gross on the raw sleeves, and HRP's
inverse-variance bisection does the same, 60 / 39 / 1 to 41 / 55 / 4.
The levels moved both rules' mix off the pairs book and onto the vol
sleeve, and over these 17 months that was worth +0.99 to +1.31 and
+1.06 to +1.31. And the shrinkage is not scale-free either: the
Ledoit–Wolf intensity pools the off-diagonal entries' squared sizes, the
levels weight the pairs–vol pair 86 times more than the vol–momentum
pair, so with the shrinkage on the risk-parity gap is 3e-2 and the
max-Sharpe gap 2e-1 and 4e-2, which is the intensity and not the rule.
What held: inverse vol and risk parity on the levels panel are the
unsized books' Sharpe within 0.04 and 0.01 at both windows and 5.7% to
6.0% of vol instead of 1.9%, so for them the levels are one number a
month, the gross, 2.7× to 3.5× — the 1.5 clause held on all five
rules but max Sharpe, whose gross runs 0.68× to 6.30× because the
tangency weights sum to one in level space and a month on the pairs
book alone is 6.3× while a month on momentum alone is 0.68×; equal
weight is the one rule that cannot renormalize, so its exposures are the
levels themselves and its holdout row at the 6-month window is section
27's levels book to the digit; and the shipped sizing differs from the
unsized panel by more than 0.10 at four cells of ten and not most, since
over 17 and 11 months the trailing estimates moved the inverse-vol and
risk-parity books by 0.02 to 0.06.

**Prediction 7 held on the levels and the drawdown and failed on the
std margin, in the other direction.** Longer seeds set higher levels,
2.98× and 3.64× on the rms against 2.67×, 0.78 and 0.95 of the whole
tape's 3.82× — the 120-month level is within 5% of the whole tape's,
so by 2016 the sleeve's first decade had nearly the rms of its two. The vol delivered on the holdout is the level times the
raw sleeve's 2.9% at every row. On the span from January 2017 the
120-month level's drawdown is −13.0% against the 36-month level's −9.6%,
1.35 times, March 2020 at 3.64× instead of 2.67×. The std level sits
above the rms level by more at each longer seed, not less: 8.1%, 13.3%,
18.0%. The prediction took the seed's mean for a fixed share that the
added months would dilute; the added months were 2010 to 2016, the
sleeve's best years, and the seed's Sharpe went +1.53, +1.90, +2.20, so
the mean became a larger share of the mean square, 16.8%, 23.5%, 28.8%,
and the std threw more of it away. A longer seed on this sleeve is a
seed with more of the sleeve's mean in it, and the std level on 120
months is 4.30×, which on the holdout is 12.6% of vol on a 10% target.

So: a ratchet is what every refusal becomes. The gate on the estimate
refuses whenever its own estimate has not risen two months running, and
on a window through a run of same-sized losses it never does, so the
6-month sample rows carried September's leverage through October,
November and December 2008 and the sample std carried it into May 2009
against an estimator at 1.39×; on an exponential it refused the cut
after April 2025 and every cut since. It opens two to five times as
often as the sign gate and holds half as long, and that is the whole
difference. The deferral refuses once and never twice, so its holds are
a month and its mean over the estimator is under 1.05, and what it buys
is the month after the first ask: May 2025 on every row, April 2020 on
two rows of ten, and nothing in 2008, where the first ask was
September's and the month it bought was October. The allocator cannot
see a constant level if it budgets in risk — inverse vol and risk parity
give the unsized mix back to machine precision and the levels are a
gross — and can if it budgets in dollars: min variance and HRP moved a
third of their book from the pairs book to the vol sleeve, and the
shrinkage intensity moved everyone a little. And the seed: five and ten
years set 2.98× and 3.64×, and because the years added were the good
ones, the std level is 13% and 18% above the rms level and delivers
12.6% on a 10% target at ten years.

What this does not do: the gate on the size of the loss — two months
that each cost more than an ordinary month of the estimate — is still
unrun, and it is the one gate on the tape that would not have opened
into March 2022 on a basis point and six (section 29 runs it: it did
not, and it did not open into March 2020 either; it is the sign gate
with three openings in nineteen years instead of eleven); the deferral is one month, and
a deferral of two is the rule that would have run November 2008 at
September's leverage too (section 29: it did, at every cell, and saved
nothing); the allocator on three constants is 17 and 11
months, and the levels panel exists only since February 2024, so the
claim about min variance and HRP is the algebra and the mix, not a
Sharpe (section 29 runs the same rules on the sleeves at unit trailing
vol, where the dollar budget is a risk budget, and the mix comes back
to within 0.10 of the unsized); and the seed is the vol sleeve's alone, since the pairs book has
59 months and a 60-month seed on it leaves nothing to trade — a 60-month
levels book is a book no sleeve but one can be in yet.

### 29. Gate the cut on the size of the loss and defer it two months, and find the size gate is the sign gate with three openings in nineteen years instead of eleven — 2008 to the digit at every cell, and March 2020 at 10× on the sample rows, because a basis point is not a sigma and the one gate that would not have opened into March 2022 did not open into March 2020 either; the second deferral buys April 2020 on eight rows of ten and May and June 2025 on every row, and in 2008 saves nothing, so on the exponentials it is below the sign gate's ratchet; and on sleeves at unit trailing vol min variance and HRP hand the unsized mix back to within 0.10, so the sizing section 11 ran on moved their dollars and not their book, and the one rule it moved was equal weight

Reproduce with: `python holdout.py --size-gate` (written beside sections
19–28 in the same results file, without re-running them; section 28's
four arms at every cell of every span, its whole-frame statistics, its
three allocator panels and their mean weights, its three levels and
section 26's 2.67× are re-run and checked against the file to the digit)

Section 28 found a ratchet is what every refusal becomes and closed on
two rules it had not run. The first is the gate on the size of the loss,
which section 27 named when the sign gate opened into March 2022 on one
basis point and six: a cut passes only after two months that each cost
more than an ordinary month of the estimate. "Ordinary" is set by the
estimator's own window — a month is a large loss when its raw return is
below minus the vol the month was sized on divided by root twelve, one
estimator-sigma month — so it is a different gate for every row, as the
estimate gate is, and a loss that is large on a quiet window is ordinary
on a window that holds 2008. A pair of large losses is a pair of losses,
so every month this gate opens the sign gate opens too, and the gated
leverage is never below the sign gate's in any month. The second is the
deferral of two: the first two consecutive asks for a cut are refused
and the third is taken at its own ask, a re-lever clearing the count, so
the sleeve is never more than two months behind the estimator on the way
down; at a wait of one it is section 28's `defer_cut` to the digit. Both
run beside section 28's four arms (`size_gate_sweep`,
`wait_for_large_losses`, `defer_cut_months`) on the same six rows, two
frames and four spans, 2008 month by month and 2020, 2022 and the
holdout, with the whole frame read as section 28 read it. Then section
28's other open item. It found min variance and HRP budget in dollars,
so a constant level moves their mix, and said the claim was the algebra;
section 11's result — 1/N first once every sleeve is levered to the same
risk — was read on sleeves sized by trailing estimates, a sizing the
budget sees too. So a fourth panel beside section 28's three
(`normalised_allocator_study`): the sleeves at unit trailing vol, the
shipped sizing with the cap off, every sleeve scaled to the same forecast
vol so that a dollar of each carries the same ex-ante variance and the
dollar budget is a risk budget. It is shown at the 10% target, which is
the same book, since every rule in `allocators()` is invariant to a
common scalar — the weights at a target of 1.0 are checked against the
weights at 10% and agree to 1e-4, the rounding — and a tangency solve
the solver refuses is counted and left out rather than raised, as
section 28's fix did. Same months, same lookbacks; each rule's weights
on the panel, its exposure to the raw sleeves (weight times that month's
leverage), and the exposure mix against the weights it put on the sleeves
unsized, its mix on the levels panel and its mix under the cap. Six
seconds. Eight predictions, written first: (1) the size gate is the sign
gate in 2008 — from the frame's start to September 2008 the tape has no
two losses in a row of any size, so both gates are closed from the same
month and pass the same re-levers, and the leverage into September and
October is the sign gate's to the digit at all twelve cells; September
and October each cost more than a sigma-month on every row, so the gate
opens into November and December and the leverage into both is the sized
row's at eleven cells of twelve or more, and the net, Sharpe and
drawdown are the sign gate's at eleven or more; (2) the gate does not
open into March 2020 at any cell, since January 2020's −0.11% is under a
sigma-month at any leverage the cap allows (10% / 10× / √12 is 0.29%),
so it holds what the sleeve has carried since its last pair of large
losses: above the sized row at every sizing cell, at the cap on the
6-month sample std, so that row's March is −25% or worse; its 2020
Sharpe is below the sign gate's at eight sizing cells of ten and its
drawdown the deepest of the six arms at every cell; on the holdout it
never opens, so into April 2025 it is at or above the sign gate at every
cell and at the cap at two or more, the April loss at or below the sign
gate's, and the holdout Sharpe the raw +1.29 to the digit at ten cells
or more; it does not open into March 2022 at any cell and every 2022 row
is within 0.10 of the raw +1.09; (3) on the whole frame it opens into
under 3% of months at every cell, with November and December 2008 and
April 2020 in its pairs at eleven cells or more and August 2007, March
2020, March 2022 and September 2024 in them nowhere; it holds the sleeve
above the estimator in 70% of months or more at nine cells of twelve,
above the sign gate's share everywhere, its longest hold is 30 months or
more at every cell, its most over the estimator is above 4.0 somewhere
where the sign gate's was 3.9, and the frame's Sharpe is within 0.15 of
the sized row's at every cell with the vol 10% to 60% higher; (4) the
two-month deferral takes October and November 2008 at September's
leverage and December at the sized row's, both to the digit at every
cell, so it saves nothing over the run and its net is minus the sized
row's give-back exactly, below the one-month deferral's and above the
sign gate's at every sizing cell, with its 2008 Sharpe below the
one-month's at nine of ten or more; (5) in 2020 the second refusal buys
April, the recovery, at every row — the cut after March is refused at
all twelve cells, the 2020 Sharpe is above the one-month deferral's at
every sizing cell and above the sized row's at eight of ten or more —
and on the holdout the cut after April 2025 is refused into May and
June, April is the sized row's at every cell and the holdout Sharpe is
at or above the one-month's at every sizing cell; (6) on the whole frame
the two-month deferral holds the sleeve above the estimator in 30% to
50% of months, above the one-month's share and under the sign gate's at
every cell, its longest hold is two, its mean over the estimator under
1.10, and its most over the estimator at or above the one-month's and
under 3.0; (7) on the unit-vol panel min variance and HRP put under 25%
of the book on the vol sleeve and over 40% on the pairs book at both
lookbacks, because the vol sleeve's 36-month std under-forecast its vol
most, and their exposure mix sits between the unsized mix and the levels
mix — within 0.15 of the unsized mean weights on every sleeve and more
than 0.15 from the levels panel's mean mix on at least one — while
inverse vol and risk parity are within 0.10 of the unsized weights on
the mean mix and under 0.20 month by month; (8) equal weight on the
unit-vol panel is the shipped book with the cap off, so its Sharpe is
below the 5×-capped book's at both lookbacks and its vol at least 1.5
points higher, the vol sleeve's realised vol on the panel is over 15%
against the 10% every sleeve was scaled to and the pairs book's under
10%.

Three held whole. Three held on every letter but one. One failed on
three clauses and one on two rows. (Before any of it: section 28's four arms
give back their Sharpe, mean leverage, drawdown, leverage into the worst
month, leverage into each month of the run and net of cutting at every
cell of every span to the digit, the whole-frame statistics the same,
its three panels give back every rule's Sharpe, vol and drawdown on
every sample and its mean weights, the levels are section 28's and the
vol sleeve's is section 26's 2.671203×.)

**2008, six arms** — the leverage into each month of the run and into
December, the net of cutting, the year's Sharpe and drawdown; in each
cell the sized row, the sign gate, the one-month deferral, then the size
gate and the two-month deferral. The first three columns are section
28's (its estimate gate is left out of the table and is in the file).
The raw year: Sharpe +0.35, drawdown −4.6%:

| frame | row | into Sep (sized / sign / deferred / size / deferred2) | into Oct | into Nov | into Dec | net of cutting | Sharpe | maxDD |
|---|---|---|---|---|---|---|---|---|
| 6 mo | std | 4.08× / 8.33× / 4.08× / **8.33×** / 4.08× | 2.53× / 8.33× / 4.08× / **8.33×** / **4.08×** | 2.66× / 2.66× / 2.66× / 2.66× / **4.08×** | 2.77× / 2.77× / 2.77× / 2.77× / 2.77× | −0.8% / −11.8% / −2.7% / **−11.8%** / **−4.8%** | +0.36 / +0.11 / +0.27 / +0.11 / +0.25 | −14.4% / −27.7% / −16.0% / −27.7% / −17.9% |
|  | rms | 3.92× / 7.67× / 3.92× / 7.67× / 3.92× | 2.75× / 7.67× / 3.92× / 7.67× / 3.92× | 2.82× / 2.82× / 2.82× / 2.82× / 3.92× | 2.51× / 2.51× / 2.82× / 2.51× / 2.51× | −2.1% / −11.5% / −2.4% / −11.5% / −5.2% | +0.31 / +0.09 / +0.30 / +0.09 / +0.19 | −14.5% / −26.2% / −15.8% / −26.2% / −17.2% |
|  | newest | 4.36× / 5.33× / 4.36× / 5.33× / 4.36× | 2.86× / 5.33× / 4.36× / 5.33× / 4.36× | 2.78× / 2.78× / 2.78× / 2.78× / 4.36× | 2.55× / 2.55× / 2.78× / 2.55× / 2.55× | −2.4% / −6.3% / −3.4% / −6.3% / **−6.6%** | +0.28 / +0.17 / +0.24 / +0.17 / +0.09 | −15.4% / −19.7% / −17.0% / −19.7% / −19.0% |
|  | mean-age | 4.66× / 5.63× / 4.66× / 5.63× / 4.66× | 2.45× / 5.63× / 4.66× / 5.63× / 4.66× | 2.44× / 2.44× / 2.44× / 2.44× / 4.66× | 2.25× / 2.25× / 2.44× / 2.25× / 2.25× | −2.8% / −7.5% / −4.7% / −7.5% / **−8.8%** | +0.23 / +0.13 / +0.14 / +0.13 / **−0.04** | −15.1% / −20.1% / −17.4% / −20.1% / −20.2% |
|  | steep root | 4.49× / 5.09× / 4.49× / 5.09× / 4.49× | 3.72× / 5.09× / 4.49× / 5.09× / 4.49× | 3.59× / 3.59× / 3.59× / 3.59× / 4.49× | 3.37× / 3.37× / 3.59× / 3.37× / 3.37× | −1.8% / −4.0% / −1.9% / −4.0% / −4.1% | +0.32 / +0.24 / +0.31 / +0.24 / +0.22 | −17.6% / −20.0% / −18.4% / −20.0% / −19.6% |
|  | flat root | 4.95× / 4.98× / 4.95× / 4.98× / 4.95× | 4.89× / 4.98× / 4.95× / 4.98× / 4.95× | 4.88× / 4.88× / 4.88× / 4.88× / 4.95× | 4.85× / 4.85× / 4.88× / 4.85× / 4.85× | −0.2% / −0.3% / −0.2% / −0.3% / −0.4% | +0.35 / +0.34 / +0.35 / +0.34 / +0.34 | −21.2% / −21.4% / −21.3% / −21.4% / −21.4% |
| 12 mo | std | 4.96× / 6.62× / 4.96× / 6.62× / 4.96× | 3.21× / 6.62× / 4.96× / 6.62× / 4.96× | 2.98× / 2.98× / 2.98× / 2.98× / 4.96× | 2.70× / 2.70× / 2.98× / 2.70× / 2.70× | −3.2% / −8.8% / −4.2% / −8.8% / −8.2% | +0.23 / +0.07 / +0.25 / +0.07 / +0.12 | −17.1% / −23.5% / −18.9% / −23.5% / −21.4% |
|  | rms | 3.99× / 5.08× / 3.99× / 5.08× / 3.99× | 3.25× / 5.08× / 3.99× / 5.08× / 3.99× | 3.10× / 3.10× / 3.10× / 3.10× / 3.99× | 2.81× / 2.81× / 3.10× / 2.81× / 2.81× | −2.1% / −5.3% / −1.9% / −5.3% / −4.3% | +0.33 / +0.18 / +0.34 / +0.18 / +0.26 | −15.6% / −19.4% / −16.3% / −19.4% / −17.5% |
|  | newest | 4.39× / 4.66× / 4.39× / 4.66× / 4.39× | 3.40× / 4.66× / 4.39× / 4.66× / 4.39× | 3.27× / 3.27× / 3.27× / 3.27× / 4.39× | 3.04× / 3.04× / 3.27× / 3.04× / 3.04× | −2.1% / −3.8% / −2.4% / −3.8% / **−4.9%** | +0.31 / +0.24 / +0.30 / +0.24 / +0.15 | −16.7% / −18.5% / −17.7% / −18.5% / −19.1% |
|  | mean-age | 4.44× / 4.85× / 4.44× / 4.85× / 4.44× | 2.95× / 4.85× / 4.44× / 4.85× / 4.44× | 2.85× / 2.85× / 2.85× / 2.85× / 4.44× | 2.62× / 2.62× / 2.85× / 2.62× / 2.62× | −2.5% / −5.1% / −3.4% / −5.1% / **−6.7%** | +0.29 / +0.19 / +0.26 / +0.19 / +0.06 | −15.7% / −18.4% / −17.3% / −18.4% / −19.3% |
|  | steep root | 4.40× / 4.59× / 4.40× / 4.59× / 4.40× | 3.67× / 4.59× / 4.40× / 4.59× / 4.40× | 3.55× / 3.55× / 3.55× / 3.55× / 4.40× | 3.34× / 3.34× / 3.55× / 3.34× / 3.34× | −1.7% / −3.0% / −1.8% / −3.0% / **−3.9%** | +0.32 / +0.26 / +0.31 / +0.26 / +0.20 | −17.3% / −18.6% / −18.1% / −18.6% / −19.2% |
|  | flat root | 4.46× / 4.47× / 4.46× / 4.47× / 4.46× | 4.42× / 4.47× / 4.46× / 4.47× / 4.46× | 4.41× / 4.41× / 4.41× / 4.41× / 4.46× | 4.39× / 4.39× / 4.41× / 4.39× / 4.39× | −0.1% / −0.2% / −0.1% / −0.2% / −0.3% | +0.35 / +0.34 / +0.35 / +0.34 / +0.34 | −19.3% / −19.4% / −19.4% / −19.4% / −19.4% |

**2020 and the holdout, five arms** — the leverage into the worst month,
the scaled worst month, the Sharpe over the span and the drawdown, in
the same order. The raw 2020 Sharpe is +0.98, March 2020 is −2.70% raw;
the raw holdout is +1.29, April 2025 is −2.22%:

| frame | row | 2020: into March (sized / sign / deferred / size / deferred2) | March | Sharpe | maxDD |
|---|---|---|---|---|---|
| 6 mo | std | 4.57× / 4.57× / 4.57× / **10.00×** / 5.57× | −12.3% / −12.3% / −12.3% / **−27.0%** / −15.0% | +0.37 / +0.15 / +0.48 / **−0.38** / +0.19 | −16.4% / −19.9% / −16.6% / **−33.3%** / −19.1% |
|  | rms | 4.60× / 4.60× / 5.05× / **10.00×** / 5.05× | −12.4% / −12.4% / −13.6% / −27.0% / −13.6% | +0.17 / +0.03 / +0.10 / −0.52 / **+0.24** | −16.3% / −18.5% / −17.4% / −33.3% / −17.4% |
|  | newest | 4.92× / 4.92× / 5.63× / 8.33× / 5.63× | −13.3% / −13.3% / −15.2% / −22.5% / −15.2% | +0.10 / +0.03 / −0.01 / −0.39 / **+0.16** | −17.5% / −18.4% / −19.3% / −28.1% / −19.3% |
|  | mean-age | 4.67× / 4.67× / 5.98× / 9.70× / 5.98× | −12.6% / −12.6% / −16.1% / −26.2% / −16.1% | +0.08 / −0.04 / −0.10 / −0.53 / **+0.10** | −17.1% / −18.7% / −20.5% / −32.4% / −20.5% |
|  | steep root | 5.14× / 5.14× / 5.36× / 5.68× / 5.36× | −13.9% / −13.9% / −14.4% / −15.3% / −14.4% | +0.37 / +0.40 / +0.34 / +0.30 / **+0.43** | −17.9% / −18.0% / −18.4% / −19.5% / −18.4% |
|  | flat root | 4.62× / 4.62× / 4.62× / 4.85× / 4.62× | −12.5% / −12.5% / −12.5% / −13.1% / −12.5% | +0.94 / +0.95 / +0.94 / +0.88 / +0.95 | −16.0% / −16.0% / −16.0% / −16.7% / −16.0% |
| 12 mo | std | 5.39× / 5.39× / 5.39× / **10.00×** / **7.24×** | −14.5% / −14.5% / −14.5% / −27.0% / −19.5% | −0.05 / +0.04 / +0.07 / −0.47 / −0.26 | −19.6% / −19.9% / −19.9% / −33.3% / −24.6% |
|  | rms | 5.21× / 5.21× / 5.59× / 9.73× / 5.59× | −14.1% / −14.1% / −15.1% / −26.3% / −15.1% | +0.09 / +0.17 / +0.05 / −0.41 / **+0.18** | −18.2% / −18.8% / −19.2% / −32.5% / −19.2% |
|  | newest | 5.11× / 5.11× / 5.46× / 6.41× / 5.46× | −13.8% / −13.8% / −14.7% / −17.3% / −14.7% | +0.24 / +0.23 / +0.19 / +0.01 / **+0.30** | −17.9% / −18.2% / −18.8% / −21.9% / −18.8% |
|  | mean-age | 4.95× / 4.95× / 5.61× / 8.07× / 5.61× | −13.3% / −13.3% / −15.1% / −21.8% / −15.1% | +0.11 / +0.05 / +0.01 / −0.35 / **+0.17** | −17.6% / −18.3% / −19.3% / −27.2% / −19.3% |
|  | steep root | 5.14× / 5.14× / 5.36× / 5.68× / 5.36× | −13.9% / −13.9% / −14.4% / −15.3% / −14.4% | +0.37 / +0.40 / +0.34 / +0.30 / **+0.43** | −17.9% / −18.0% / −18.4% / −19.5% / −18.4% |
|  | flat root | 4.31× / 4.31× / 4.31× / 4.39× / 4.31× | −11.6% / −11.6% / −11.6% / −11.8% / −11.6% | +0.95 / +0.96 / +0.95 / +0.93 / +0.95 | −14.9% / −14.9% / −14.9% / −15.2% / −14.9% |

| frame | row | holdout: into April 2025 (sized / sign / deferred / size / deferred2) | April | Sharpe | maxDD |
|---|---|---|---|---|---|
| 6 mo | std | 6.38× / 6.91× / 6.38× / **10.00×** / 6.38× | −14.1% / −15.3% / −14.1% / **−22.2%** / −14.1% | +0.90 / +1.44 / +0.97 / +1.29 / +1.05 | −14.1% / −15.3% / −14.1% / −22.2% / −14.1% |
|  | rms | 5.10× / 7.57× / 5.10× / **10.00×** / 5.10× | −11.3% / −16.8% / −11.3% / −22.2% / −11.3% | +0.74 / +1.29 / +0.83 / +1.29 / +0.88 | −11.3% / −16.8% / −11.3% / −22.2% / −11.3% |
|  | newest | 6.05× / 7.79× / 6.05× / **10.00×** / 6.05× | −13.4% / −17.3% / −13.4% / −22.2% / −13.4% | +0.57 / +1.29 / +0.65 / +1.29 / +0.72 | −13.4% / −17.3% / −13.4% / −22.2% / −13.4% |
|  | mean-age | 6.51× / 7.31× / 6.51× / **10.00×** / 6.51× | −14.4% / −16.2% / −14.4% / −22.2% / −14.4% | +0.45 / +1.29 / +0.57 / +1.29 / +0.67 | −14.4% / −16.2% / −14.4% / −22.2% / −14.4% |
|  | steep root | 5.49× / 5.75× / 5.49× / 5.82× / 5.49× | −12.2% / −12.7% / −12.2% / −12.9% / −12.2% | +0.89 / +1.29 / +0.93 / +1.29 / +0.97 | −12.2% / −12.7% / −12.2% / −12.9% / −12.2% |
|  | flat root | 4.51× / 4.51× / 4.51× / 4.53× / 4.51× | −10.0% / −10.0% / −10.0% / −10.0% / −10.0% | +1.27 / +1.29 / +1.27 / +1.29 / +1.27 | −10.0% / −10.0% / −10.0% / −10.0% / −10.0% |
| 12 mo | std | 5.93× / 9.56× / 5.93× / **10.00×** / 5.93× | −13.2% / −21.2% / −13.2% / −22.2% / −13.2% | +0.59 / +1.29 / +0.66 / +1.29 / +0.71 | −13.2% / −21.2% / −13.2% / −22.2% / −13.2% |
|  | rms | 5.57× / 9.72× / 5.57× / **10.00×** / 5.57× | −12.3% / −21.5% / −12.3% / −22.2% / −12.3% | +0.68 / +1.29 / +0.73 / +1.29 / +0.77 | −12.3% / −21.5% / −12.3% / −22.2% / −12.3% |
|  | newest | 5.92× / 6.86× / 5.92× / 7.36× / 5.92× | −13.1% / −15.2% / −13.1% / −16.3% / −13.1% | +0.73 / +1.29 / +0.79 / +1.29 / +0.84 | −13.1% / −15.2% / −13.1% / −16.3% / −13.1% |
|  | mean-age | 6.03× / 7.80× / 6.03× / **10.00×** / 6.03× | −13.4% / −17.3% / −13.4% / −22.2% / −13.4% | +0.58 / +1.29 / +0.66 / +1.29 / +0.73 | −13.4% / −17.3% / −13.4% / −22.2% / −13.4% |
|  | steep root | 5.49× / 5.75× / 5.49× / 5.82× / 5.49× | −12.2% / −12.7% / −12.2% / −12.9% / −12.2% | +0.89 / +1.29 / +0.93 / +1.29 / +0.97 | −12.2% / −12.7% / −12.2% / −12.9% / −12.2% |
|  | flat root | 4.26× / 4.26× / 4.26× / 4.26× / 4.26× | −9.4% / −9.4% / −9.4% / −9.4% / −9.4% | +1.27 / +1.29 / +1.27 / +1.29 / +1.28 | −9.4% / −9.4% / −9.4% / −9.4% / −9.4% |

**The whole frame** — July 2007 (6-month) or January 2008 (12-month) to
December 2025, 222 and 216 months: how many of the frame's months were
large losses on the row's own estimate (losses of any size are 19.8% and
19.9%), the share of months the size gate and the two-month deferral
opened into and held the sleeve above the estimator, by how much on
average and at most, the longest hold, and the frame's Sharpe and vol
beside the sized row's and the sign gate's. The size gate opened into
November 2008, December 2008 and April 2020 at every cell, and into
nothing else:

| frame | row | large losses | opens (size / deferred2) | above the estimator (sign / size / deferred2) | mean over it (size / deferred2) | most over it, and when | longest hold | Sharpe (sized / sign / size / deferred2) | vol |
|---|---|---|---|---|---|---|---|---|---|
| 6 mo | std | 14 (6.3%) | 1.4% / 12.6% | 58% / 63% / 37% | 1.30 / 1.07 | 4.08 (2025-10) / 2.93 (2011-09) | 26 / 2 | +2.25 / +2.24 / +2.09 / +2.17 | 13.4% / 16.3% / **18.4%** / 14.6% |
|  | rms | 12 (5.4%) | 1.4% / 15.8% | 74% / 80% / 46% | **1.47** / 1.07 | 3.78 (2025-10) / 2.13 (2020-04) | 76 / 2 | +2.05 / +1.98 / **+1.79** / +2.05 | 10.2% / 13.4% / 16.3% / 10.8% |
|  | newest | 12 (5.4%) | 1.4% / 9.5% | 64% / 74% / 37% | 1.33 / 1.06 | 3.48 (2025-05) / 2.39 (2020-04) | 73 / 2 | +1.93 / +1.92 / +1.78 / +1.91 | 10.0% / 11.7% / 14.1% / 10.5% |
|  | mean-age | 12 (5.4%) | 1.4% / 12.2% | 69% / 78% / 41% | 1.43 / 1.09 | **4.30 (2025-05)** / **3.18 (2020-04)** | 73 / 2 | +1.94 / +2.01 / +1.82 / +1.91 | 10.3% / 12.4% / 15.5% / 11.3% |
|  | steep root | 12 (5.4%) | 1.4% / 9.5% | 63% / 74% / 34% | 1.10 / 1.02 | 1.46 (2025-05) / 1.54 (2020-04) | 54 / 2 | +1.90 / +1.95 / +1.94 / +1.89 | 9.5% / 10.1% / 10.3% / 9.7% |
|  | flat root | 12 (5.4%) | 1.4% / 15.3% | 73% / **98%** / 36% | 1.04 / 1.00 | 1.08 (2012-03) / 1.04 (2009-01) | **135** / 2 | +2.08 / +2.11 / +2.11 / +2.08 | 10.4% / 10.6% / 10.8% / 10.5% |
| 12 mo | std | 14 (6.5%) | 1.4% / 12.5% | 65% / 74% / 39% | 1.32 / 1.04 | 3.05 (2025-07) / 2.24 (2011-09) | 32 / 2 | +1.98 / +2.04 / +1.95 / +1.88 | 12.4% / 15.4% / 17.4% / 13.5% |
|  | rms | 12 (5.6%) | 1.4% / 14.8% | 75% / 80% / 45% | 1.43 / 1.04 | 3.04 (2025-09) / 1.84 (2020-04) | 73 / 2 | +1.89 / +1.85 / +1.74 / +1.89 | 10.2% / 13.0% / 15.5% / 10.6% |
|  | newest | 12 (5.6%) | 1.4% / 9.3% | 60% / 71% / 34% | 1.15 / 1.03 | 2.02 (2025-05) / 1.79 (2020-04) | 59 / 2 | +1.86 / +1.89 / +1.85 / +1.84 | 9.7% / 10.5% / 11.3% / 10.0% |
|  | mean-age | 12 (5.6%) | 1.4% / 8.8% | 62% / 74% / 36% | 1.31 / 1.05 | 3.38 (2025-05) / 2.30 (2020-04) | 73 / 2 | +1.88 / +1.90 / +1.76 / +1.86 | 10.0% / 11.5% / 13.9% / 10.5% |
|  | steep root | 12 (5.6%) | 1.4% / 8.8% | 62% / 73% / 34% | 1.09 / 1.02 | 1.46 (2025-05) / 1.54 (2020-04) | 54 / 2 | +1.87 / +1.94 / +1.93 / +1.85 | 9.5% / 9.9% / 10.2% / 9.7% |
|  | flat root | 12 (5.6%) | 1.4% / 11.1% | 68% / 95% / 34% | 1.03 / 1.00 | 1.06 (2012-03) / 1.03 (2009-01) | 135 / 2 | +2.06 / +2.08 / +2.08 / +2.06 | 9.7% / 9.8% / 9.9% / 9.7% |

**The allocator on sleeves at unit trailing vol** — section 28's three
panels and the fourth, over the same 17 and 11 months; each rule's
Sharpe, vol and drawdown, and on the fourth panel what each sleeve
actually delivered against the 10% it was scaled to, with the leverage
that scaled it. On the unit panel the cap would have bound on the vol
sleeve in every traded month and on the pairs book in 29% and 27%:

| rule | unsized: Sharpe / vol / maxDD | first-36 levels | shipped sizing at 5× | unit trailing vol |
|---|---|---|---|---|
| 6 mo: equal weight | +0.94 / 5.0% / −4.3% | +1.07 / 5.8% / −3.7% | **+1.78** / 5.4% / −4.2% | +1.50 / 6.7% / −5.8% |
| inverse vol | +1.28 / 1.9% / −1.4% | +1.24 / 5.9% / −4.4% | +1.33 / 6.3% / −5.3% | +1.09 / 7.0% / −6.3% |
| risk parity | +1.34 / 1.9% / −1.5% | +1.35 / 5.7% / −4.5% | +1.36 / 6.3% / −5.4% | +1.11 / 6.9% / −6.3% |
| HRP | +0.99 / 1.9% / −1.3% | +1.31 / 6.5% / −5.5% | +1.03 / 7.4% / −6.5% | +0.90 / 7.6% / −6.6% |
| min variance | +1.06 / 2.0% / −1.3% | +1.31 / 6.6% / −5.6% | +1.11 / 7.4% / −6.5% | +0.97 / 7.6% / −6.6% |
| max Sharpe | +0.86 / 4.7% / −3.0% | +0.27 / 9.5% / −10.6% | +0.51 / 12.7% / −12.4% | +0.12 / **17.0%** / −18.2% |
| sleeve vols, pairs / vol / momentum | 1.7 / 2.7 / 15.0% | 11.0 / 7.1 / 10.2% | 7.2 / 13.3 / 8.3% | 7.5 / **19.2** / 8.3% at 4.42× / 6.38× / 0.54× |
| 12 mo: equal weight | +0.06 / 5.5% / −2.9% | +0.47 / 6.5% / −2.8% | **+1.16** / 5.9% / −3.7% | +0.76 / 7.2% / −5.6% |
| inverse vol | +0.61 / 1.9% / −1.0% | +0.60 / 6.0% / −3.2% | +0.59 / 5.9% / −3.9% | +0.17 / 6.3% / −4.6% |
| risk parity | +0.68 / 1.9% / −1.0% | +0.68 / 6.0% / −3.2% | +0.62 / 5.9% / −3.9% | +0.20 / 6.3% / −4.6% |
| HRP | +0.49 / 1.8% / −1.1% | +0.77 / 6.5% / −4.1% | +0.21 / 6.1% / −3.9% | −0.14 / 6.3% / −3.7% |
| min variance | +0.51 / 1.8% / −1.1% | +0.72 / 6.4% / −4.1% | +0.27 / 6.2% / −3.9% | −0.08 / 6.4% / −3.7% |
| max Sharpe | +0.59 / 3.7% / −2.3% | +0.04 / 8.7% / −6.7% | −0.01 / 12.4% / −10.3% | −0.63 / 16.4% / −15.2% |
| sleeve vols | 2.0 / 3.1 / 16.6% | 12.3 / 8.4 / 11.3% | 7.6 / 15.7 / 9.1% | 8.0 / **22.3** / 9.1% at 4.18× / 5.89× / 0.54× |

The weights, pairs / vol / momentum: what each rule held in dollars on
the sleeves unsized and on the unit panel, and what the dollars were in
raw-sleeve terms — the exposure mix, weight times that month's leverage
over their sum — on the unit panel, under the cap and on the levels
panel; then the largest gap between the unit panel's mean mix and the
unsized mean weights on any sleeve, the same against the levels panel's
mean mix, and the largest month-by-month gap to the unsized weights:

| rule | unsized weights | unit-vol weights | unit-vol mix | shipped 5× mix | levels mix | gap to unsized, mean / monthly max | gap to levels |
|---|---|---|---|---|---|---|---|
| 6 mo: equal weight | 33 / 33 / 33 | 33 / 33 / 33 | **39 / 56 / 5** | 43 / 51 / 6 | 65 / 28 / 7 | 0.28 / 0.34 | 0.29 |
| inverse vol | 52 / 42 / 6 | 41 / 22 / 36 | 53 / 41 / 6 | 51 / 43 / 6 | 52 / 42 / 6 | **0.01** / 0.17 | 0.01 |
| risk parity | 52 / 43 / 5 | 42 / 23 / 36 | 53 / 41 / 6 | 51 / 43 / 5 | 52 / 43 / 5 | 0.02 / 0.20 | 0.02 |
| HRP | 60 / 39 / 1 | 48 / 17 / 35 | 64 / 30 / 6 | 58 / 37 / 5 | 40 / 56 / 4 | 0.09 / 0.18 | **0.26** |
| min variance | 59 / 41 / 1 | 49 / 18 / 34 | 64 / 31 / 6 | 58 / 38 / 5 | 40 / 55 / 4 | 0.10 / 0.16 | 0.25 |
| max Sharpe | 31 / 55 / 14 | 32 / 34 / 34 | 43 / 45 / 12 | 38 / 50 / 12 | 32 / 55 / 13 | 0.12 / **0.74** | 0.11 |
| 12 mo: equal weight | 33 / 33 / 33 | 33 / 33 / 33 | 39 / 56 / 5 | 42 / 53 / 6 | 65 / 28 / 7 | 0.28 / 0.34 | 0.28 |
| inverse vol | 57 / 38 / 6 | 45 / 18 / 37 | 59 / 35 / 6 | 54 / 40 / 6 | 57 / 38 / 6 | 0.03 / 0.14 | 0.03 |
| risk parity | 55 / 39 / 6 | 45 / 19 / 37 | 58 / 35 / 6 | 53 / 41 / 6 | 54 / 40 / 6 | 0.04 / 0.17 | 0.05 |
| HRP | 68 / 31 / 1 | 54 / 10 / 36 | 74 / 20 / 7 | 65 / 29 / 5 | 44 / 51 / 4 | 0.11 / 0.20 | **0.32** |
| min variance | 68 / 31 / 0 | 54 / 10 / 36 | 73 / 21 / 7 | 64 / 30 / 5 | 43 / 52 / 5 | 0.11 / 0.19 | 0.31 |
| max Sharpe | 13 / 75 / 11 | 12 / 32 / 56 | 18 / 64 / 17 | 13 / 75 / 11 | 13 / 76 / 11 | 0.11 / 0.36 | 0.11 |

**Prediction 1 held whole, and the sentence it was written to test is
the section.** The size gate is the sign gate in 2008 at all twelve
cells: the leverage into September and October is the sign gate's to the
digit, 8.33× on the 6-month sample std where the estimator asked 4.08×,
the cut after October passed on every row because September's −1.98%
and October's −1.18% were both over an estimator-sigma month — 0.71%
and 1.14% on the 6-month std; 1.18% on the 6-month mean-age, where
October was a large loss by four thousandths of a sigma, the closest
call of the run — and so did the cut after November, −1.51% against a
sigma-month of 0.59% to 1.18%, and the net, the Sharpe and the drawdown
are the sign gate's at every cell, −11.8% and −27.7% on the 6-month std.
The reason is the one the prediction gave. From July 2007 the tape has no
two losses in a row of any size until September and October 2008 — the
sign gate's one opening before then, into August 2007, is before the
12-month frame starts and in the 6-month frame's second month, where it
cannot open — so both gates were closed from the same month, both passed
the same re-levers, the 6-month std's 8.33× of September 2007 among
them, and both held the same thirteen refusals. A gate on the size of the
loss is a gate on a subset of the sign gate's pairs, and in the year the
gate was built for the subset was the whole set. What the size of the
loss adds is in the other eighteen years.

**Prediction 2 held whole, and what it says is that the subset is three
pairs.** The gate did not open into March 2020 at any cell. ~~It cannot:
January 2020 was −0.11% and a sigma-month at the 10× cap is 0.29%.~~
(Section 30: the cap is not a floor on the sigma-month — a window under
1% of vol is capped at 10× with a sigma-month under 0.29% — and the
reason it did not open is that the sigma-month into January 2020 was
0.40% to 0.67% on these rows, so January was 0.17 to 0.29 of one.) So
every row went into March 2020 at whatever it had carried since its last
pair of large losses, which was December 2008 — above the sized row at
all ten sizing cells, at the cap on three of the four sample rows and
9.73× on the fourth, 10.00× on the 6-month std where the sized row took
4.57× and the sign gate, which had opened on January and February, took
4.57× too. March 2020 at 10× is −27.0%, the worst month in this file by
five and a half points;
the 2020 Sharpe is below the sign gate's at every sizing cell, −0.38 to
−0.53 on the sample rows and the exponentials, and the drawdown is the
deepest of the six arms at every cell, −33.3%. The 6-month std had been
at 10× for 111 of the 135 months from January 2009 to March 2020, the
12-month std for 105, and the mean ratio to the estimator across
2009–2019 was 1.15 to 1.50 on the sample rows and the exponentials.
Then the gate opened into April 2020, February and March being −0.87%
and −2.70% against sigma-months of 0.42% to 0.67%, took the estimator's
cut — 2.25× on the 6-month std — and never opened again. On the holdout
it is at or above the sign gate at every cell and above it at eleven, at
the cap at seven, and April 2025 at 10× is −22.2% on seven rows against
the sign gate's −12.7% to −21.5%; the seven reached 10× between
January 2023 and June 2024, the 6-month sample rows first, and stayed. The holdout Sharpe is
the raw +1.29 at all twelve cells, a constant's Sharpe, since no cut
passed and no re-lever came. It did not open into March 2022, and every
2022 row is within 0.10 of the raw, as the sign gate's was. Section 27's
sentence, that the size gate would still have opened into March 2020,
is struck in its close.

**Prediction 3 held on the opening rate, the share, the sign gate and
the 4.0, and failed on the hold, the Sharpe and the vol, all three in
the same direction.** The gate opens into 1.4% of months at every cell —
three of 222 and three of 216, November and December 2008 and April
2020, the sign gate's eleven with eight taken out — and only 12 to 14
months of the frame are large losses on any row, 5.4% to 6.5% against
19.8% that are losses. It holds the sleeve above the estimator in 63% to
98% of months, over 70% at eleven cells of twelve and above the sign
gate's share at every cell; its most over the estimator is 4.30, on the
6-month mean-age in May 2025, against the sign gate's 3.85. The longest
hold is 26 months on the 6-month std, not 30 — because the hold is
counted on months the sleeve is above the estimator, and on that row the
estimator itself asked 10× for stretches of the quiet years, which ends
a hold without ending the ratchet; it is 54 to 135 on the other rows,
and 135 on the flat root is eleven years. The frame's Sharpe is more than
0.15 under the sized row's at four cells, −0.26 on the 6-month rms, and
the vol is 2% to 4% higher on the flat roots and 8% to 9% on the steep
root, not 10%, because those rows barely cut and a gate on a cut that is
not asked for holds nothing. The failures say the same thing as the
holds: fewer openings is a longer ratchet, and on the sample rows and
the exponentials the vol is 16% to 60% higher and the drawdown −22% to
−34% against −17% to −20%.

**Prediction 4 held on the deferral's own letters and failed on the
sign gate.** October and November 2008 were taken at September's
leverage to the digit at every cell, December at the sized row's to the
digit at every cell — the third ask in a row on every row, since the
estimator asked into October, November and December and nothing in
between was a re-lever against what the sleeve held — so the saving over
the run is zero everywhere and the net is minus the sized row's give-back
exactly, −4.8% on the 6-month std against the sized row's −0.8% and the
one-month deferral's −2.7%. It is below the one-month deferral at every
sizing cell, as predicted, and below the sign gate's at six of ten: the
exponentials and the steep root at both frames, −6.6% against −6.3% on
the 6-month newest-weight row, −8.8% against −7.5% on the mean-age,
−4.9% against −3.8% and −6.7% against −5.1% at 12 months. On those rows
the sign gate's ratchet into September was small, 5.33× against 4.36×,
and it cut into November at the sized level and saved November — the
two-month deferral took November at September's leverage and saved
nothing, and then took December at the sized level and gave back the
same. A rule that refuses twice is worse than a ratchet that refuses
thirteen times whenever the ratchet did not get far, and on an
exponential it does not. The 2008 Sharpe is below the one-month
deferral's at all ten sizing cells, and the 6-month mean-age row is
−0.04, the first 2008 row under zero in this file.

**Prediction 5 failed on the two sample-std rows in 2020 and held on
the other eight and on the holdout.** The cut after March 2020 was
refused at ten cells of twelve, and on those ten April — +0.97% raw, the
recovery — was run at the leverage the sleeve took into March: 5.05× to
5.98× on the eight rows where the ask into March had been the first,
which is the one-month deferral's March at the one-month deferral's
April too, so the two-month deferral's 2020 Sharpe is above the one-month
deferral's at those eight and above the sized row's at eight, +0.24
against +0.10 and +0.17 on the 6-month rms. The two that failed are the
sample std at both frames, and the reason is the same count read from
the other side: on the std rows the ask into February was the first and
the ask into March the second — the one-month deferral took it, which is
why section 28 found those two rows at the sized row's 4.57× — so the
two-month deferral refused it and went into March at 5.57× and 7.24×,
−15.0% and −19.5%, and the ask into April was its third and passed on
time. A deferral of two buys the second month after the first ask, and
which month that is depends on when the estimator started asking. On the
holdout the cut after April 2025 was refused into May and June at every
cell, +0.42% and +0.66% raw at April's 5.1× to 6.5×, July's ask was the
third and passed, and the holdout Sharpe is above the one-month
deferral's at all ten sizing cells, +1.05 against +0.97 on the 6-month
std, +0.88 against +0.83 on the rms.

**Prediction 6 held on every letter but the 3.0.** The two-month
deferral holds the sleeve above the estimator in 34% to 46% of months,
above the one-month deferral's 23% to 34% and under the sign gate's 58%
to 75% at every cell; its longest hold is two everywhere, by
construction; its mean over the estimator is 1.00 to 1.09; and its most
over the estimator is 3.18, on the 6-month mean-age in April 2020, which
is the recovery month run at 5.98× against an estimator at 1.88×. The
one-month deferral's 2.80 was the same row in May 2025, one refused 64%
cut; the second refusal is one more month of the same cut, deeper.

**Prediction 7 held whole, and it is section 28's open question
answered.** On the sleeves at unit trailing vol, min variance holds 49 /
18 / 34 and HRP 48 / 17 / 35 at the 6-month lookback, 54 / 10 / 36 at
12 — under 25% on the vol sleeve and over 40% on the pairs book — where
section 28 found them at 59 / 41 / 1 unsized and 20 / 62 / 18 on the
levels. The reason is the one the prediction gave: at the shipped 36-month
std the vol sleeve's leverage ran 5.2× to 7.9× over these months, the
cap would have bound in every one of them, and the sleeve delivered
19.2% and 22.3% on a 10% target; the pairs book delivered 7.5% at 4.4×
and the momentum sleeve 8.3% at 0.54×. A rule that budgets in dollars on
sleeves scaled to the same forecast vol puts the fewest dollars on the
sleeve whose forecast was worst. But the dollars are not the book. In
raw-sleeve terms the unit panel's min variance is 64 / 31 / 6 and HRP
64 / 30 / 6 at 6 months, 73 / 21 / 7 and 74 / 20 / 7 at 12, against 59
/ 41 / 1 and 68 / 31 / 0 unsized: the mean mix is within 0.10 and 0.11
of the unsized weights on every sleeve, and 0.25 to 0.32 from the levels
panel's 40 / 55 / 4. Under the 5× cap it is nearer still, 58 / 38 / 5.
Inverse vol and risk parity are within 0.01 to 0.04 on the mean mix at
both lookbacks and under 0.20 in any month — 0.197 on risk parity at 6
months, by three thousandths — where on the levels they were exact; the
sizing moves inside the window, so a six-month covariance of sized
sleeves is not a diagonal scaling of the unsized one, and the 0.14 to
0.20 is the size of that. So the three panels are not three books for
the risk-based four. A constant level that differs forty-fold in
variance per dollar between two sleeves moves min variance and HRP by
0.25 to 0.32 of the book; a trailing sizing that puts every sleeve at the
same forecast vol moves them by 0.10. Section 11's dollar weights on the
sized panel — a third of the book on the momentum sleeve for rules that
held 1% of it unsized — were the sizing's inverse, not a new mix: 0.54×
of a sleeve that is 15% a year is the same exposure as 1% of it at 1×.

**Prediction 8 held on the Sharpe and the sleeves and failed on the
vol, by two tenths of a point.** Equal weight on the unit panel is +1.50
and +0.76 against the capped book's +1.78 and +1.16, its vol 6.7% and
7.2% against 5.4% and 5.9%, which is 1.3 points, not 1.5; the vol sleeve
on the panel is 19.2% and 22.3%, the pairs book 7.5% and 8.0%. Equal
weight is the rule the sizing moves. Its exposure mix on the unit panel
is 39 / 56 / 5 — a third of each dollar is 56% of the raw-sleeve
exposure in the vol sleeve at 6.4× and 5% in the momentum sleeve at
0.54× — and 43 / 51 / 6 under the cap, where the risk-based four moved
by under 0.11. The best book in section 28's table, the capped 1/N at
+1.78, is the vol sleeve at 5× with two sleeves beside it, and the cap
was worth 0.28 of Sharpe against the uncapped 6.4×: April 2025 at
−11% on a third of the book rather than −14%. Max Sharpe on the unit panel is
+0.12 at 17.0% of vol, its month-by-month mix gap 0.74, and at 12 months
−0.63; the tangency on a six-month window of sleeves at 4× to 8× is the
same unstable thing it was on the levels, scaled up.

So: the gate on the size of the loss is the sign gate with three
openings in nineteen years instead of eleven, and that is the whole
difference, in both directions. In 2008 the two are the same sleeve to
the digit at every cell, because September and October were each over a
sigma-month on every row and no pair of losses of any size had come
since the frame began; so it took September at the 8.33× a quiet 2007
had set and the net was −11.8%. In 2020 it did not open into March —
January's −0.11% is under a sigma-month at the cap, and the gate that
cannot be fooled by a basis point is fooled by the month before the
crash being a basis point — so the 6-month std, which had been at 10×
for 111 of the 135 months since December 2008, took March 2020 at 10×,
−27.0%, and every row's 2020 drawdown is the deepest of the six arms.
It did not open into March 2022, as section 28 said, and it did not open
into September 2024 either, so into April 2025 it carried 10× on seven
rows of twelve. Fewer openings is a longer ratchet. The two-month
deferral is the one-month deferral one month later: it ran November
2008 at September's leverage, saved nothing and gave back December, and
on the exponentials that is below the sign gate; it bought April 2020
on the eight rows whose first ask came into March and lost March on the
two whose first ask came into February; and it bought May and June 2025
on every row. On sleeves at unit trailing vol the dollar budget is a
risk budget, and min variance and HRP come back to within 0.10 of their
unsized mix, where three constant levels moved them 0.25 to 0.32 and the
shipped cap 0.05; inverse vol and risk parity are within 0.04. The
sizing section 11 ran on moved those four rules' dollars and not their
book, and the one rule whose book it moved is equal weight, which on the
unit panel is 56% in the vol sleeve at 6.4×, and under the cap 51% at
5×, which is the +1.78.

What this does not do: the size gate is one sigma, and this section
ran one — whether at two sigmas any pair but 2008's is left, whether at
a half the gate is the sign gate's eleven less its two basis-point
pairs, and whether any threshold opens into March 2020 on a January of
−0.11% without opening into March 2022 on a January of −0.01%, is a
sweep over the threshold, and it has not been run (section 30 runs it:
at two sigmas 2008's pair is not left either on eleven rows, since
October was 1.0 to 1.8 sigma-months, and the gate never opens on ten; at
a half it is this section's gate to the digit, because no pair on any
row lies between 0.38 and 1.00 sigma-months; and the threshold that
opens into March 2020 and not March 2022 is a fifth of a sigma, which
takes February 2016 with it); every confirmation rule in
sections 27 to 29 refuses and then passes the estimator's own ask, and a
rule that passes a cut to the midpoint, or cuts by a fixed fraction when
the gate opens, has not been run (section 30: the midpoint is the first
rule above both the sign gate and the sized row in 2020, by holding
4.8× through the recovery; the halved cut is the sign gate at eight
cells of twelve); the unit panel is 17 and 11 months of
2024–2025 with the cap binding on the vol sleeve in every one of them,
so the 0.10 is one stretch of one sizing, and the same comparison on the
seen span, where section 11's result was read, would be the test of what
this section says about it (section 30: on the seen span the mix comes
back to within 0.08 and the vol sleeve delivered 9.8% on a 10% target);
and the exposure mix is read on the mean
weights and the month-by-month gap, not on a Sharpe, since over 17
months the unit panel's min variance is +0.97 against +1.06 unsized and
at 11 months −0.08 against +0.51, and neither gap is a number this many
months can tell from zero.

### 30. Sweep the size gate's threshold and cut to the midpoint, and find half a sigma is the one-sigma gate on every row and two sigmas is no gate at all — the ten pairs the frame can see sit in three tiers, 2008 and April 2020 at 1.0 to 2.1 sigma-months, February and March 2016 and March 2020 at 0.14 to 0.38 and the basis-point pairs under 0.08, so nothing between 0.4 and 1.0 changes an opening, and the threshold that opens into March 2020 without opening into March 2022 is a fifth of a sigma and takes February 2016 with it; at two sigmas October 2008 is 1.0 to 1.9 sigma-months on eleven rows, the gate never opens on ten, and a sleeve that never cuts has the raw Sharpe in 2008 and in 2020 and a higher frame Sharpe than the sized row on eleven rows of twelve, at a −34% drawdown; and the cut that stops at the midpoint is the first rule in four sections above both the sign gate and the sized row in 2020, because April to December 2020 at twice the ask was worth more than March at 7.3× cost, while the halved cut is the sign gate at eight cells of twelve

Reproduce with: `python holdout.py --threshold-gate` (written beside sections
19–29 in the same results file, without re-running them; section 29's
sized row, sign gate and one-sigma gate at every cell of every span, its
whole-frame statistics and the months its gate opened into, and section
19's shipped panel on the seen, holdout and whole samples are re-run
and checked against the file — the four closed-form rules to the digit,
the two SLSQP rules to 2e-8, which is the solver and not the data)

Section 29 ran the gate on the size of the loss at one sigma and closed
on two things it had not run. The threshold: whether at two sigmas any
pair but 2008's is left, whether at a half the gate is the sign gate's
eleven less its basis-point pairs, and whether any threshold opens into
March 2020 on a January of −0.11% without opening into March 2022 on a
January of −0.01%. And the cut: every confirmation rule in sections 27
to 29 refuses and then passes the estimator's own ask whole, so the
month a gate opens is run at whatever the estimate says, which by then
holds the losses that opened it. So the size gate at half and two sigmas
beside section 29's one (`threshold_gate_sweep`, seven arms through
`_rules_sweep`), and two rules on the sign gate — the gate with an
opening in every span — that stop short when it opens
(`partial_cut`): to the midpoint between what the sleeve ran and the
ask, and by half of what it ran, floored at the ask so the cut is never
deeper than the estimator's own. A re-lever passes whole and a cut on a
closed gate is refused, as before, so the midpoint is at or above the
halved cut, the halved cut at or above the sign gate, and the sign gate
at or above the ask, in every month. Same six rows, two frames and
four spans, 2008 month by month and 2020, 2022 and the holdout, with the
whole frame read as sections 28 and 29 read it. Then the sweep over
the threshold done properly, which is one number a month
(`opening_threshold`, `gate_thresholds`): the smaller of the two losses
before a month in estimator-sigma months is the largest sigma at which
the gate opens into it, so the months with a finite value are the sign
gate's pairs, the gate at any sigma opens into exactly the months above
it, and a sigma between two pairs is a gate that opens into one and not
the other — read at the three months section 29's gate opened into, the
two it was built not to and the month before the holdout's loss, and
counted on a grid from 0.1 to 3.0. Then section 29's other open item
(`seen_unit_panel_study`): the unit-vol panel on the span section 11
was read on, the three sleeves from May 2021 at section 11's 24- and
12-month lookbacks, unsized, under the shipped sizing at 5× and at unit
trailing vol, split as section 19 split them into the 19 and 31 months
the main study saw, the thirteen it did not, and both; the shipped
panel's paths are section 19's. Five seconds. Seven predictions, written
first: (1) half a sigma is the sign gate in 2008 to the digit at all
twelve cells, since every pair of 2008 was over a sigma-month; at two
sigmas October 2008's −1.18% is under two estimator-sigma months at
eleven cells or more — between 1.0 and 1.9 everywhere but the 6-month
flat root, where it is 2.0 — so the two-sigma gate does not open into
November or December at those cells, carries September's leverage
through December, saves nothing and gives nothing back, its 2008 Sharpe
is above the sign gate's at every sizing cell and its 2008 drawdown the
deepest of the seven arms at every cell, −33% or worse on the 6-month
std; (2) the largest sigma that opens into March 2020 is January's
−0.11% in sigma-months, between 0.3 and 0.8 on every sizing row, and
the largest that opens into March 2022 is under 0.1 on every row, so on
every row there is a band of thresholds that opens into March 2020 and
not March 2022, and half a sigma is inside it at four cells or more:
the half-sigma gate opens into March 2020 at four cells or more and into
March 2022 at none, wherever it opens its March is the sized row's to
the digit, and its 2020 drawdown is between the sized row's and the
one-sigma gate's at every sizing cell; (3) on the whole frame the
half-sigma gate opens into 4 to 10 months at every cell — the sign
gate's eleven less March 2022 and at least one more — and the two-sigma
gate into April 2020 at six cells or fewer and nothing else, so at six
cells or more it never opens in nineteen years and is the highest
leverage any estimate has asked for since the frame began: above the
estimator in 90% of months or more at those cells, its mean over the
estimator above the one-sigma gate's at every cell, its frame drawdown
the deepest of the seven arms at every cell, and its frame Sharpe within
0.25 of the sized row's at every cell, because a near-constant has near
the raw Sharpe; (4) in 2008 the midpoint rule goes into November at the
midpoint of September's leverage and the ask to the digit at every cell,
5.50× on the 6-month std, and into December at the midpoint of that and
December's ask, 4.13×; the halved rule's November is half of
September's at the four cells where September's leverage was over twice
the ask — the 6-month sample rows, the 12-month std and the 6-month
mean-age — and the ask at the other eight, its December the ask at every
cell, so at those eight cells it is the sign gate to the digit on every
2008 number and at the four its net of cutting is below the sign
gate's; the midpoint's net is above the sign gate's at every cell, since
it gives back a quarter less of September's leverage in December than it
saved in November, and the 2008 Sharpe of the three sign-gate rules is
within 0.10 of each other at every cell; (5) in 2020 the midpoint rule
goes into March at the midpoint of what the sign gate held into
February and the ask, 7.3× on the 6-month std, so its March and its
2020 drawdown sit between the sign gate's and the one-sigma gate's at
every sizing cell; the halved rule's March is within 2 points of the
sign gate's at every cell; both run April 2020 above the sign gate's
leverage at every sizing cell, and the 2020 Sharpe order is sign,
halved, midpoint at eight sizing cells or more; on the holdout both run
April 2025 at or above the sign gate's leverage at every cell and within
1.0× of it at ten or more, and in 2022 every row of the three is within
0.10 of the raw; (6) on the whole frame the midpoint and halved rules
open where the sign gate opens, the same months at every cell; the
midpoint holds the sleeve above the estimator more often than the sign
gate at every cell, by 2 to 15 points, and the halved within 5 points of
the sign gate's share; the midpoint's most over the estimator is above
the sign gate's at some cell, its vol above the sign gate's at every
cell and under the one-sigma gate's at ten cells or more, and the frame
Sharpe of both is within 0.15 of the sign gate's at every cell; (7) the
shipped panel gives section 19's seen, holdout and all Sharpes to the
digit at both lookbacks; the cap binds on the vol sleeve in over 90% of
the seen months at the 24-month lookback, where the 36-month window had
dropped March 2020 before the first traded month, and in 55% to 75% at
12 months, where it had not; on the unit panel over the seen months min
variance and HRP's mean exposure mix is within 0.15 of their unsized
mean weights on every sleeve at both lookbacks and inverse vol and risk
parity within 0.10, so the sizing moved the dollars and not the book on
the seen span as on the holdout; equal weight's mix is over 50% in the
vol sleeve at 24 months; and equal weight on the unit panel is above the
capped book's seen Sharpe at 24 months, since the cap cost nothing
before April 2025, and below it on the holdout at both.

One held whole. Four held on every letter but one or two. Two failed on
the clause that was the point, and the two failures are the section.
(Before any of it: section 29's sized row, sign gate and one-sigma gate
give back their Sharpe, mean leverage, drawdown, leverage into the worst
month, the worst month, the leverage into each month of the run and the
net of cutting at every cell of every span to the digit, the whole-frame
statistics the same, the months the gate opened into and the count of
large losses the same; section 19's shipped panel gives back the seen,
holdout and whole-sample Sharpe, vol and return of equal weight, inverse
vol, risk parity and HRP to the digit, and of min variance and max
Sharpe to 2.3e-8 — that file was written on 9 November on another
scipy build, and SLSQP's stopping point moves at the eighth decimal
between builds, which is the Dec 15 CI failure's cause seen from the
other side.)

**2008, six arms** — the leverage into each month of the run and into
December, the net of cutting, the year's Sharpe and drawdown; in each
cell the sized row, the sign gate, section 29's one-sigma gate, then
the gate at two sigmas, the midpoint cut and the halved cut. The
half-sigma gate is the one-sigma column to the digit at every cell and
is left out. The raw year: Sharpe +0.35, drawdown −4.6%:

| frame | row | into Sep (sized / sign / 1σ / 2σ / midpoint / halved) | into Oct | into Nov | into Dec | net of cutting | Sharpe | maxDD |
|---|---|---|---|---|---|---|---|---|
| 6 mo | std | 4.08× / 8.33× / 8.33× / 8.33× / 8.33× / 8.33× | 2.53× / 8.33× / 8.33× / 8.33× / 8.33× / 8.33× | 2.66× / 2.66× / 2.66× / **8.33×** / **5.50×** / **4.16×** | 2.77× / 2.77× / 2.77× / **8.33×** / **4.13×** / 2.77× | −0.8% / −11.8% / −11.8% / **0.0%** / −11.0% / **−14.0%** | +0.36 / +0.11 / +0.11 / **+0.35** / +0.12 / +0.03 | −14.4% / −27.7% / −27.7% / **−34.1%** / −30.9% / −29.4% |
|  | rms | 3.92× / 7.67× / 7.67× / 7.67× / 7.67× / 7.67× | 2.75× / 7.67× / 7.67× / 7.67× / 7.67× / 7.67× | 2.82× / 2.82× / 2.82× / 7.67× / 5.25× / 3.84× | 2.51× / 2.51× / 2.51× / 7.67× / 3.88× / 2.51× | −2.1% / −11.5% / −11.5% / 0.0% / −10.2% / −13.1% | +0.31 / +0.09 / +0.09 / +0.35 / +0.12 / +0.03 | −14.5% / −26.2% / −26.2% / −31.8% / −29.0% / −27.3% |
|  | newest | 4.36× / 5.33× / 5.33× / 5.33× / 5.33× / 5.33× | 2.86× / 5.33× / 5.33× / 5.33× / 5.33× / 5.33× | 2.78× / 2.78× / 2.78× / 5.33× / 4.05× / 2.78× | 2.55× / 2.55× / 2.55× / 5.33× / 3.30× / 2.55× | −2.4% / −6.3% / −6.3% / 0.0% / −5.5% / −6.3% | +0.28 / +0.17 / +0.17 / +0.35 / +0.19 / +0.17 | −15.4% / −19.7% / −19.7% / −22.9% / −21.3% / −19.7% |
|  | mean-age | 4.66× / 5.63× / 5.63× / 5.63× / 5.63× / 5.63× | 2.45× / 5.63× / 5.63× / 5.63× / 5.63× / 5.63× | 2.44× / 2.44× / 2.44× / 5.63× / 4.04× / 2.81× | 2.25× / 2.25× / 2.25× / 5.63× / 3.14× / 2.25× | −2.8% / −7.5% / −7.5% / 0.0% / −6.7% / −8.1% | +0.23 / +0.13 / +0.13 / +0.35 / +0.15 / +0.10 | −15.1% / −20.1% / −20.1% / −24.1% / −22.1% / −20.6% |
|  | steep root | 4.49× / 5.09× / 5.09× / 5.09× / 5.09× / 5.09× | 3.72× / 5.09× / 5.09× / 5.09× / 5.09× / 5.09× | 3.59× / 3.59× / 3.59× / 5.09× / 4.34× / 3.59× | 3.37× / 3.37× / 3.37× / 5.09× / 3.86× / 3.37× | −1.8% / −4.0% / −4.0% / 0.0% / −3.4% / −4.0% | +0.32 / +0.24 / +0.24 / +0.35 / +0.25 / +0.24 | −17.6% / −20.0% / −20.0% / −21.9% / −21.0% / −20.0% |
|  | flat root | 4.95× / 4.98× / 4.98× / 4.98× / 4.98× / 4.98× | 4.89× / 4.98× / 4.98× / 4.98× / 4.98× / 4.98× | 4.88× / 4.88× / 4.88× / **4.88×** / 4.93× / 4.88× | 4.85× / 4.85× / 4.85× / 4.85× / 4.89× / 4.85× | −0.2% / −0.3% / −0.3% / −0.3% / −0.3% / −0.3% | +0.35 / +0.34 / +0.34 / +0.34 / +0.34 / +0.34 | −21.2% / −21.4% / −21.4% / −21.4% / −21.5% / −21.4% |
| 12 mo | std | 4.96× / 6.62× / 6.62× / 6.62× / 6.62× / 6.62× | 3.21× / 6.62× / 6.62× / 6.62× / 6.62× / 6.62× | 2.98× / 2.98× / 2.98× / 6.62× / 4.80× / 3.31× | 2.70× / 2.70× / 2.70× / 6.62× / 3.75× / 2.70× | −3.2% / −8.8% / −8.8% / 0.0% / −7.7% / −9.3% | +0.23 / +0.07 / +0.07 / +0.31 / +0.11 / +0.05 | −17.1% / −23.5% / −23.5% / −27.9% / −25.7% / −23.9% |
|  | rms | 3.99× / 5.08× / 5.08× / 5.08× / 5.08× / 5.08× | 3.25× / 5.08× / 5.08× / 5.08× / 5.08× / 5.08× | 3.10× / 3.10× / 3.10× / 5.08× / 4.09× / 3.10× | 2.81× / 2.81× / 2.81× / 5.08× / 3.45× / 2.81× | −2.1% / −5.3% / −5.3% / 0.0% / −4.4% / −5.3% | +0.33 / +0.18 / +0.18 / +0.34 / +0.20 / +0.18 | −15.6% / −19.4% / −19.4% / −21.9% / −20.7% / −19.4% |
|  | newest | 4.39× / 4.66× / 4.66× / 4.66× / 4.66× / 4.66× | 3.40× / 4.66× / 4.66× / 4.66× / 4.66× / 4.66× | 3.27× / 3.27× / 3.27× / 4.66× / 3.97× / 3.27× | 3.04× / 3.04× / 3.04× / 4.66× / 3.50× / 3.04× | −2.1% / −3.8% / −3.8% / 0.0% / −3.2% / −3.8% | +0.31 / +0.24 / +0.24 / +0.35 / +0.25 / +0.24 | −16.7% / −18.5% / −18.5% / −20.3% / −19.4% / −18.5% |
|  | mean-age | 4.44× / 4.85× / 4.85× / 4.85× / 4.85× / 4.85× | 2.95× / 4.85× / 4.85× / 4.85× / 4.85× / 4.85× | 2.85× / 2.85× / 2.85× / 4.85× / 3.85× / 2.85× | 2.62× / 2.62× / 2.62× / 4.85× / 3.23× / 2.62× | −2.5% / −5.1% / −5.1% / 0.0% / −4.4% / −5.1% | +0.29 / +0.19 / +0.19 / +0.35 / +0.21 / +0.19 | −15.7% / −18.4% / −18.4% / −21.0% / −19.7% / −18.4% |
|  | steep root | 4.40× / 4.59× / 4.59× / 4.59× / 4.59× / 4.59× | 3.67× / 4.59× / 4.59× / 4.59× / 4.59× / 4.59× | 3.55× / 3.55× / 3.55× / 4.59× / 4.07× / 3.55× | 3.34× / 3.34× / 3.34× / 4.59× / 3.70× / 3.34× | −1.7% / −3.0% / −3.0% / 0.0% / −2.5% / −3.0% | +0.32 / +0.26 / +0.26 / +0.35 / +0.27 / +0.26 | −17.3% / −18.6% / −18.6% / −20.0% / −19.3% / −18.6% |
|  | flat root | 4.46× / 4.47× / 4.47× / 4.47× / 4.47× / 4.47× | 4.42× / 4.47× / 4.47× / 4.47× / 4.47× / 4.47× | 4.41× / 4.41× / 4.41× / 4.47× / 4.44× / 4.41× | 4.39× / 4.39× / 4.39× / 4.47× / 4.41× / 4.39× | −0.1% / −0.2% / −0.2% / 0.0% / −0.2% / −0.2% | +0.35 / +0.34 / +0.34 / +0.35 / +0.34 / +0.34 | −19.3% / −19.4% / −19.4% / −19.5% / −19.4% / −19.4% |

**2020 and the holdout, six arms** — the leverage into the worst month,
the scaled worst month, the Sharpe over the span and the drawdown, in
the same order. The raw 2020 Sharpe is +0.98, March 2020 is −2.70% raw;
the raw holdout is +1.29, April 2025 is −2.22%:

| frame | row | 2020: into March (sized / sign / 1σ / 2σ / midpoint / halved) | March | Sharpe | maxDD |
|---|---|---|---|---|---|
| 6 mo | std | 4.57× / 4.57× / 10.00× / 10.00× / **7.28×** / 5.00× | −12.3% / −12.3% / −27.0% / −27.0% / −19.6% / −13.5% | +0.37 / +0.15 / −0.38 / **+0.98** / +0.29 / +0.14 | −16.4% / −19.9% / −33.3% / −33.3% / −26.6% / −21.0% |
|  | rms | 4.60× / 4.60× / 10.00× / 10.00× / 6.31× / 4.60× | −12.4% / −12.4% / −27.0% / −27.0% / −17.0% / −12.4% | +0.17 / +0.03 / −0.52 / +0.98 / **+0.37** / +0.03 | −16.3% / −18.5% / −33.3% / −33.3% / −22.8% / −18.5% |
|  | newest | 4.92× / 4.92× / 8.33× / 8.33× / 5.84× / 4.92× | −13.3% / −13.3% / −22.5% / −22.5% / −15.8% / −13.3% | +0.10 / +0.03 / −0.39 / +0.98 / **+0.43** / +0.04 | −17.5% / −18.4% / −28.1% / −28.1% / −20.7% / −18.4% |
|  | mean-age | 4.67× / 4.67× / 9.70× / 9.70× / 6.38× / 4.67× | −12.6% / −12.6% / −26.2% / −26.2% / −17.2% / −12.6% | +0.08 / −0.04 / −0.53 / +0.98 / **+0.29** / +0.01 | −17.1% / −18.7% / −32.4% / −32.4% / −23.0% / −18.7% |
|  | steep root | 5.14× / 5.14× / 5.68× / 5.68× / 5.35× / 5.14× | −13.9% / −13.9% / −15.3% / −15.3% / −14.4% / −13.9% | +0.37 / +0.40 / +0.30 / +0.98 / **+0.69** / +0.40 | −17.9% / −18.0% / −19.5% / −19.5% / −18.6% / −18.0% |
|  | flat root | 4.62× / 4.62× / 4.85× / 4.85× / 4.62× / 4.62× | −12.5% / −12.5% / −13.1% / −13.1% / −12.5% / −12.5% | +0.94 / +0.95 / +0.88 / +0.98 / +0.97 / +0.95 | −16.0% / −16.0% / −16.7% / −16.7% / −16.0% / −16.0% |
| 12 mo | std | 5.39× / 5.39× / 10.00× / 10.00× / 6.77× / 5.39× | −14.5% / −14.5% / −27.0% / −27.0% / −18.3% / −14.5% | −0.05 / +0.04 / −0.47 / **−0.47** / **+0.44** / +0.04 | −19.6% / −19.9% / −33.3% / −33.3% / −24.1% / −19.9% |
|  | rms | 5.21× / 5.21× / 9.73× / 9.73× / 5.95× / 5.21× | −14.1% / −14.1% / −26.3% / −26.3% / −16.1% / −14.1% | +0.09 / +0.17 / −0.41 / +0.98 / **+0.54** / +0.17 | −18.2% / −18.8% / −32.5% / −32.5% / −20.9% / −18.8% |
|  | newest | 5.11× / 5.11× / 6.41× / 6.41× / 5.50× / 5.11× | −13.8% / −13.8% / −17.3% / −17.3% / −14.8% / −13.8% | +0.24 / +0.23 / +0.01 / +0.98 / **+0.60** / +0.23 | −17.9% / −18.2% / −21.9% / −21.9% / −19.2% / −18.2% |
|  | mean-age | 4.95× / 4.95× / 8.07× / 8.07× / 5.79× / 4.95× | −13.3% / −13.3% / −21.8% / −21.8% / −15.6% / −13.3% | +0.11 / +0.05 / −0.35 / +0.98 / **+0.45** / +0.05 | −17.6% / −18.3% / −27.2% / −27.2% / −20.5% / −18.3% |
|  | steep root | 5.14× / 5.14× / 5.68× / 5.68× / 5.35× / 5.14× | −13.9% / −13.9% / −15.3% / −15.3% / −14.4% / −13.9% | +0.37 / +0.40 / +0.30 / +0.98 / **+0.69** / +0.40 | −17.9% / −18.0% / −19.5% / −19.5% / −18.6% / −18.0% |
|  | flat root | 4.31× / 4.31× / 4.39× / 4.47× / 4.31× / 4.31× | −11.6% / −11.6% / −11.8% / −12.1% / −11.6% / −11.6% | +0.95 / +0.96 / +0.93 / +0.98 / +0.97 / +0.96 | −14.9% / −14.9% / −15.2% / −15.5% / −14.9% / −14.9% |

| frame | row | holdout: into April 2025 (sized / sign / 1σ / 2σ / midpoint / halved) | April | Sharpe | maxDD |
|---|---|---|---|---|---|
| 6 mo | std | 6.38× / 6.91× / 10.00× / 10.00× / **8.45×** / 6.91× | −14.1% / −15.3% / −22.2% / −22.2% / −18.7% / −15.3% | +0.90 / +1.44 / +1.29 / +1.29 / +1.36 / +1.44 | −14.1% / −15.3% / −22.2% / −22.2% / −18.7% / −15.3% |
|  | rms | 5.10× / 7.57× / 10.00× / 10.00× / 8.78× / 7.57× | −11.3% / −16.8% / −22.2% / −22.2% / −19.5% / −16.8% | +0.74 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −11.3% / −16.8% / −22.2% / −22.2% / −19.5% / −16.8% |
|  | newest | 6.05× / 7.79× / 10.00× / 10.00× / 8.90× / 7.79× | −13.4% / −17.3% / −22.2% / −22.2% / −19.7% / −17.3% | +0.57 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −13.4% / −17.3% / −22.2% / −22.2% / −19.7% / −17.3% |
|  | mean-age | 6.51× / 7.31× / 10.00× / 10.00× / 8.66× / 7.31× | −14.4% / −16.2% / −22.2% / −22.2% / −19.2% / −16.2% | +0.45 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −14.4% / −16.2% / −22.2% / −22.2% / −19.2% / −16.2% |
|  | steep root | 5.49× / 5.75× / 5.82× / 5.82× / 5.78× / 5.75× | −12.2% / −12.7% / −12.9% / −12.9% / −12.8% / −12.7% | +0.89 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −12.2% / −12.7% / −12.9% / −12.9% / −12.8% / −12.7% |
|  | flat root | 4.51× / 4.51× / 4.53× / 4.85× / 4.51× / 4.51× | −10.0% / −10.0% / −10.0% / −10.7% / −10.0% / −10.0% | +1.27 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −10.0% / −10.0% / −10.0% / −10.7% / −10.0% / −10.0% |
| 12 mo | std | 5.93× / 9.56× / 10.00× / 10.00× / 9.78× / 9.56× | −13.2% / −21.2% / −22.2% / −22.2% / −21.7% / −21.2% | +0.59 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −13.2% / −21.2% / −22.2% / −22.2% / −21.7% / −21.2% |
|  | rms | 5.57× / 9.72× / 10.00× / 10.00× / 9.86× / 9.72× | −12.3% / −21.5% / −22.2% / −22.2% / −21.9% / −21.5% | +0.68 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −12.3% / −21.5% / −22.2% / −22.2% / −21.9% / −21.5% |
|  | newest | 5.92× / 6.86× / 7.36× / 7.36× / 7.11× / 6.86× | −13.1% / −15.2% / −16.3% / −16.3% / −15.8% / −15.2% | +0.73 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −13.1% / −15.2% / −16.3% / −16.3% / −15.8% / −15.2% |
|  | mean-age | 6.03× / 7.80× / 10.00× / 10.00× / 8.90× / 7.80× | −13.4% / −17.3% / −22.2% / −22.2% / −19.7% / −17.3% | +0.58 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −13.4% / −17.3% / −22.2% / −22.2% / −19.7% / −17.3% |
|  | steep root | 5.49× / 5.75× / 5.82× / 5.82× / 5.78× / 5.75× | −12.2% / −12.7% / −12.9% / −12.9% / −12.8% / −12.7% | +0.89 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −12.2% / −12.7% / −12.9% / −12.9% / −12.8% / −12.7% |
|  | flat root | 4.26× / 4.26× / 4.26× / 4.47× / 4.26× / 4.26× | −9.4% / −9.4% / −9.4% / −9.9% / −9.4% / −9.4% | +1.27 / +1.29 / +1.29 / +1.29 / +1.29 / +1.29 | −9.4% / −9.4% / −9.4% / −9.9% / −9.4% / −9.4% |

**The whole frame** — July 2007 (6-month) or January 2008 (12-month) to
December 2025, 222 and 216 months: how many months each rule opened
into, the share of months it held the sleeve above the estimator, by
how much on average and at most, the longest hold, and the frame's
Sharpe, vol and drawdown beside the sized row's; the sign gate, the
one-sigma gate, the two-sigma gate, the midpoint and the halved cut, in
that order (the half-sigma gate is the one-sigma gate at every cell).
The two-sigma gate opened into April 2020 on the 12-month std, into
November and December 2008 on the 6-month flat root, and into nothing
on the other ten rows:

| frame | row | opens (sign / 1σ / 2σ / midpoint / halved) | above the estimator | mean over it | most over it | longest hold | Sharpe (sized / sign / 1σ / 2σ / midpoint / halved) | vol | maxDD |
|---|---|---|---|---|---|---|---|---|---|
| 6 mo | std | 11 / 3 / **0** / 11 / 11 | 58% / 63% / 70% / 64% / 60% | 1.21 / 1.30 / 1.42 / 1.27 / 1.22 | 3.39 / 4.08 / **5.99** / 3.45 / 3.39 | 15 / 26 / 41 / 21 / 16 | +2.25 / +2.24 / +2.09 / +2.17 / +2.19 / +2.22 | 13.4% / 16.3% / 18.4% / **21.0%** / 17.4% / 16.4% | −17% / −28% / −34% / −34% / −31% / −29% |
|  | rms | 11 / 3 / 0 / 11 / 11 | 74% / 80% / 91% / 83% / 75% | 1.30 / 1.47 / **1.82** / 1.38 / 1.30 | 3.26 / 3.78 / 5.13 / 3.32 / 3.26 | 26 / 76 / 109 / 40 / 27 | +2.05 / +1.98 / +1.79 / **+2.14** / +1.97 / +1.97 | 10.2% / 13.4% / 16.3% / 20.1% / 14.7% / 13.4% | −17% / −26% / −34% / −34% / −29% / −27% |
|  | newest | 11 / 3 / 0 / 11 / 11 | 64% / 74% / 93% / 78% / 65% | 1.16 / 1.33 / 1.58 / 1.24 / 1.16 | 2.71 / 3.48 / 3.55 / 3.10 / 2.71 | 23 / 73 / 118 / 40 / 23 | +1.93 / +1.92 / +1.78 / **+2.09** / +1.94 / +1.92 | 10.0% / 11.7% / 14.1% / 16.5% / 12.8% / 11.7% | −18% / −20% / −29% / −29% / −21% / −20% |
|  | mean-age | 11 / 3 / 0 / 11 / 11 | 69% / 78% / 92% / 82% / 71% | 1.23 / 1.43 / 1.68 / 1.32 / 1.24 | 3.85 / 4.30 / 5.15 / 3.85 / 3.85 | 23 / 73 / 106 / 41 / 24 | +1.94 / +2.01 / +1.82 / **+2.11** / +1.99 / +2.01 | 10.3% / 12.4% / 15.5% / 18.2% / 13.7% / 12.4% | −18% / −20% / −33% / −33% / −24% / −21% |
|  | steep root | 11 / 3 / 0 / 11 / 11 | 63% / 74% / 95% / 76% / 63% | 1.07 / 1.10 / 1.29 / 1.12 / 1.07 | 1.45 / 1.46 / 2.09 / 1.59 / 1.45 | 41 / 54 / 104 / 66 / 41 | +1.90 / +1.95 / +1.94 / **+2.12** / +2.00 / +1.95 | 9.5% / 10.1% / 10.3% / 12.2% / 10.7% / 10.1% | −18% / −20% / −20% / −22% / −21% / −20% |
|  | flat root | 11 / 3 / **2** / 11 / 11 | 73% / 98% / 98% / 94% / 73% | 1.03 / 1.04 / 1.06 / 1.03 / 1.03 | 1.08 / 1.08 / 1.10 / 1.09 / 1.08 | 85 / 135 / 204 / 149 / 85 | +2.08 / +2.11 / +2.11 / +2.12 / +2.11 / +2.11 | 10.4% / 10.6% / 10.8% / 10.9% / 10.7% / 10.6% | −21% / −21% / −21% / −21% / −21% / −21% |
| 12 mo | std | 10 / 3 / **1** / 10 / 10 | 65% / 74% / 77% / 73% / 66% | 1.20 / 1.32 / 1.37 / 1.26 / 1.20 | 2.92 / 3.05 / 3.47 / 2.98 / 2.92 | 18 / 32 / 32 / 37 / 18 | +1.98 / +2.04 / +1.95 / +1.99 / **+2.08** / +2.04 | 12.4% / 15.4% / 17.4% / 18.5% / 16.3% / 15.4% | −20% / −23% / −34% / −34% / −26% / −24% |
|  | rms | 10 / 3 / 0 / 10 / 10 | 75% / 80% / 93% / 84% / 75% | 1.23 / 1.43 / 1.72 / 1.30 / 1.23 | 2.95 / 3.04 / 4.34 / 3.00 / 2.95 | 23 / 73 / 122 / 51 / 24 | +1.89 / +1.85 / +1.74 / **+2.07** / +1.92 / +1.84 | 10.2% / 13.0% / 15.5% / 18.1% / 13.8% / 13.0% | −19% / −22% / −33% / −33% / −22% / −22% |
|  | newest | 10 / 3 / 0 / 10 / 10 | 60% / 71% / 91% / 75% / 60% | 1.08 / 1.15 / 1.35 / 1.14 / 1.08 | 1.88 / 2.02 / 2.36 / 1.95 / 1.88 | 24 / 59 / 106 / 41 / 24 | +1.86 / +1.89 / +1.85 / **+2.08** / +1.95 / +1.89 | 9.7% / 10.5% / 11.3% / 13.1% / 11.2% / 10.5% | −18% / −19% / −22% / −22% / −20% / −19% |
|  | mean-age | 10 / 3 / 0 / 10 / 10 | 62% / 74% / 92% / 77% / 63% | 1.15 / 1.31 / 1.54 / 1.23 / 1.15 | 2.63 / 3.38 / 3.38 / 3.00 / 2.63 | 23 / 73 / 118 / 40 / 23 | +1.88 / +1.90 / +1.76 / **+2.05** / +1.92 / +1.90 | 10.0% / 11.5% / 13.9% / 16.0% / 12.6% / 11.5% | −18% / −19% / −28% / −28% / −21% / −19% |
|  | steep root | 10 / 3 / 0 / 10 / 10 | 62% / 73% / 92% / 75% / 62% | 1.06 / 1.09 / 1.26 / 1.12 / 1.06 | 1.45 / 1.46 / 1.92 / 1.53 / 1.45 | 41 / 54 / 104 / 58 / 41 | +1.87 / +1.94 / +1.93 / **+2.10** / +1.99 / +1.94 | 9.5% / 9.9% / 10.2% / 11.8% / 10.5% / 9.9% | −18% / −19% / −20% / −20% / −19% / −19% |
|  | flat root | 10 / 3 / 0 / 10 / 10 | 68% / 95% / **99%** / 87% / 68% | 1.02 / 1.03 / 1.06 / 1.02 / 1.02 | 1.06 / 1.06 / 1.08 / 1.06 / 1.06 | 85 / 135 / **214** / 119 / 85 | +2.06 / +2.08 / +2.08 / +2.10 / +2.09 / +2.08 | 9.7% / 9.8% / 9.9% / 10.1% / 9.9% / 9.8% | −19% / −19% / −19% / −19% / −19% / −19% |

**The threshold** — on every row, the largest sigma at which the size
gate opens into each month the sign gate opens into: the smaller of the
two losses before it in estimator-sigma months. The ten pairs the frame
can see (August 2007 is the 6-month frame's second month, before the
estimate exists), with January 2020's sigma-month and January and
February 2020 in sigma-months, and the band of thresholds that opens into
March 2020 and not March 2022:

| frame | row | Nov 2008 / Dec 2008 / Apr 2020 | Feb 2016 / Mar 2016 | Mar 2020 / Apr 2018 / Jan 2023 | Mar 2022 / Sep 2024 | Jan 2020: sigma-month, in sigmas; Feb 2020 in sigmas | band |
|---|---|---|---|---|---|---|---|
| 6 mo | std | **1.04** / 1.04 / 1.62 | 0.27 / 0.14 | **0.22** / 0.06 / 0.05 | 0.018 / 0.014 | 0.52%, 0.22; 1.62 | 0.018 to 0.22 |
|  | rms | 1.13 / 1.13 / 1.52 | 0.26 / 0.14 | 0.18 / 0.06 / 0.06 | 0.011 / 0.015 | 0.64%, 0.18; 1.52 | 0.011 to 0.18 |
|  | newest | 1.17 / 1.17 / 1.69 | 0.31 / 0.18 | 0.20 / 0.06 / 0.04 | 0.009 / 0.014 | 0.56%, 0.20; 1.69 | 0.009 to 0.20 |
|  | mean-age | **1.00** / 1.00 / 1.80 | 0.31 / 0.19 | 0.20 / 0.05 / 0.05 | 0.010 / 0.012 | 0.57%, 0.20; 1.80 | 0.010 to 0.20 |
|  | steep root | 1.53 / 1.53 / 1.61 | 0.36 / 0.20 | 0.21 / 0.06 / 0.03 | 0.009 / 0.011 | 0.55%, 0.21; 1.61 | 0.009 to 0.21 |
|  | flat root | **2.01** / 2.01 / 1.39 | 0.37 / 0.20 | 0.18 / 0.06 / 0.03 | 0.012 / 0.009 | 0.62%, 0.18; 1.39 | 0.012 to 0.18 |
| 12 mo | std | 1.32 / 1.32 / **2.07** | 0.38 / 0.19 | **0.29** / 0.08 / 0.04 | 0.017 / 0.019 | 0.40%, 0.29; 2.07 | 0.017 to 0.29 |
|  | rms | 1.33 / 1.33 / 1.68 | 0.33 / 0.17 | 0.22 / 0.07 / 0.04 | 0.009 / 0.019 | 0.52%, 0.22; 1.68 | 0.009 to 0.22 |
|  | newest | 1.39 / 1.39 / 1.64 | 0.35 / 0.19 | 0.21 / 0.06 / 0.03 | 0.009 / 0.013 | 0.55%, 0.21; 1.64 | 0.009 to 0.21 |
|  | mean-age | 1.21 / 1.21 / 1.69 | 0.32 / 0.18 | 0.21 / 0.06 / 0.04 | 0.009 / 0.014 | 0.56%, 0.21; 1.69 | 0.009 to 0.21 |
|  | steep root | 1.50 / 1.50 / 1.61 | 0.36 / 0.20 | 0.21 / 0.06 / 0.03 | 0.009 / 0.011 | 0.55%, 0.21; 1.61 | 0.009 to 0.21 |
|  | flat root | 1.81 / 1.81 / 1.30 | 0.34 / 0.18 | 0.17 / 0.05 / 0.03 | 0.012 / 0.008 | 0.67%, 0.17; 1.30 | 0.012 to 0.17 |

On the 6-month std the gate opens into six months at a tenth of a
sigma, five at two tenths, three from three tenths to one sigma, one
from 1.1 to 1.6, and none from 1.7 on; on the 6-month flat root six,
four, four, three from 0.4 to 1.3, two from 1.4 to 2.0, none from 2.1.

**The unit panel on the seen span** — the three sleeves from May 2021,
56 months, at the 24- and 12-month lookbacks, traded from May 2023 and
May 2022; each rule's Sharpe on the seen months, the holdout and both,
unsized, under the shipped sizing at 5× (section 19's numbers) and at
unit trailing vol, with what each sleeve delivered on the unit panel
over the seen months and the leverage that scaled it. The cap would
have bound on the vol sleeve in 100% and 65% of the seen months, and on
the pairs book in 63% and 52%:

| rule | unsized: seen / holdout / all | shipped sizing at 5× | unit trailing vol |
|---|---|---|---|
| 24 mo: equal weight | +1.78 / +0.53 / +1.22 | **+2.67** / +1.34 / +1.84 | +2.51 / +0.96 / +1.59 |
| inverse vol | +2.51 / +0.90 / +1.49 | +2.46 / +0.91 / +1.56 | +2.22 / +0.50 / +1.32 |
| risk parity | +2.46 / +0.91 / +1.47 | +2.43 / +0.92 / +1.53 | +2.23 / +0.51 / +1.30 |
| HRP | +1.61 / +0.59 / +1.00 | +2.19 / +0.54 / +1.29 | +1.92 / +0.20 / +1.10 |
| min variance | +1.75 / +0.61 / +1.05 | +2.20 / +0.56 / +1.26 | +1.98 / +0.21 / +1.10 |
| max Sharpe | +2.26 / +0.75 / +1.29 | +2.26 / +0.40 / +1.28 | +1.94 / **−0.23** / +0.86 |
| seen sleeve vols, pairs / vol / momentum | 1.5 / 1.3 / 14.7% | 7.3 / 6.6 / 8.0% | 7.7 / **9.8** / 8.0% at 5.69× / 6.48× / 0.54× |
| 12 mo: equal weight | +0.69 / +0.53 / +0.65 | +1.57 / +1.34 / +1.46 | **+1.64** / +0.96 / +1.33 |
| inverse vol | +1.77 / +0.86 / +1.31 | +1.74 / +0.86 / +1.36 | +1.73 / +0.53 / +1.24 |
| risk parity | +1.51 / +0.92 / +1.22 | +1.58 / +0.90 / +1.28 | +1.64 / +0.55 / +1.20 |
| HRP | +1.60 / +0.63 / +1.15 | +1.74 / +0.54 / +1.23 | +1.66 / +0.31 / +1.14 |
| min variance | +1.28 / +0.68 / +1.02 | +1.38 / +0.61 / +1.07 | +1.37 / +0.36 / +1.00 |
| max Sharpe | +1.63 / +0.77 / +1.04 | +1.71 / +0.18 / +0.91 | +1.46 / −0.39 / +0.46 |
| seen sleeve vols | 1.6 / 1.3 / 18.4% | 7.3 / 6.2 / 10.3% | 8.2 / 8.5 / 10.3% at 5.32× / 5.42× / 0.55× |

The weights over the seen months, pairs / vol / momentum: what each
rule held in dollars on the sleeves unsized and on the unit panel, and
what the dollars were in raw-sleeve terms on the unit panel and under
the cap; then the largest gap between the unit panel's mean mix and the
unsized mean weights, the same for the capped book, and the largest
month-by-month gap:

| rule | unsized weights | unit-vol weights | unit-vol mix | shipped 5× mix | gap to unsized, unit / 5× | monthly max |
|---|---|---|---|---|---|---|
| 24 mo: equal weight | 33 / 33 / 33 | 33 / 33 / 33 | **45 / 51 / 4** | 47 / 48 / 5 | 0.29 / 0.28 | 0.29 |
| inverse vol | 40 / 56 / 4 | 29 / 46 / 24 | 35 / 62 / 3 | 39 / 58 / 3 | 0.06 / 0.02 | 0.13 |
| risk parity | 44 / 52 / 4 | 31 / 43 / 26 | 38 / 59 / 3 | 42 / 55 / 3 | 0.07 / 0.03 | 0.13 |
| HRP | 34 / 65 / 0 | 25 / 59 / 16 | 27 / 72 / 2 | 31 / 67 / 2 | **0.08** / 0.04 | 0.22 |
| min variance | 36 / 63 / 1 | 28 / 53 / 19 | 31 / 67 / 2 | 35 / 63 / 2 | 0.05 / 0.01 | 0.19 |
| max Sharpe | 2 / 97 / 1 | 4 / 91 / 5 | 3 / 97 / 0 | 2 / 98 / 0 | 0.01 / 0.01 | 0.05 |
| 12 mo: equal weight | 33 / 33 / 33 | 33 / 33 / 33 | 47 / 48 / 5 | 48 / 46 / 6 | 0.28 / 0.28 | 0.32 |
| inverse vol | 40 / 56 / 4 | 29 / 45 / 26 | 38 / 59 / 4 | 40 / 56 / 4 | 0.03 / 0.01 | 0.16 |
| risk parity | 43 / 53 / 4 | 30 / 43 / 27 | 40 / 56 / 4 | 42 / 54 / 4 | 0.03 / 0.01 | 0.16 |
| HRP | 36 / 64 / 0 | 24 / 56 / 19 | 30 / 67 / 3 | 33 / 64 / 3 | 0.06 / 0.03 | 0.28 |
| min variance | 37 / 62 / 1 | 26 / 52 / 22 | 32 / 64 / 3 | 36 / 61 / 3 | 0.04 / 0.02 | 0.28 |
| max Sharpe | 7 / 92 / 1 | 6 / 84 / 10 | 8 / 91 / 1 | 7 / 92 / 1 | 0.01 / 0.00 | 0.20 |

**Prediction 1 held on every letter but one, and the letter is the
flat root.** Half a sigma is the sign gate in 2008 at all twelve cells,
because every pair of 2008 is over a sigma-month and so over half of
one. October 2008's −1.18% is 1.00 to 1.81 estimator-sigma months on
eleven rows — 1.04 on the 6-month std, where the sigma-month into
October was 1.14%, 1.00 on the 6-month mean-age, section 29's
closest call, and 1.81 on the 12-month flat root — and 2.01 on the
6-month flat root, whose estimate had barely moved on September. So at two sigmas the gate did not open into
November or December at eleven cells: the two-sigma row carried
September's leverage through December at those eleven, 8.33× on the
6-month std, saved nothing, gave nothing back, and its 2008 Sharpe is
+0.35, the raw year's, at nine of them and +0.31 and +0.34 on the
12-month sample rows, which had re-levered once before September —
above the sign gate's +0.07 to +0.26 at all ten sizing cells, since a
constant has the raw Sharpe and the sign gate cut at the bottom and ran
December's +3.65% at 2.66×. The drawdown is the deepest of the seven
arms at eleven cells, −34.1% on the 6-month std, which is September,
October and November at 8.33×. The twelfth cell is the 6-month flat
root, where October was over two sigma-months by a hundredth and the
two-sigma gate is the sign gate to the digit; its drawdown there is
−21.4% against the midpoint's −21.5%.

**Prediction 2 failed on the clause that was the point, and what it
says is where the pairs are.** The largest sigma that opens into March
2020 is 0.17 to 0.29 on every row, not 0.3 to 0.8: January 2020's
−0.11% was 0.17 to 0.29 of an estimator-sigma month, because the
sigma-month into January was 0.40% to 0.67% on these rows — 1.4% to
2.3% of vol, the sized row asking 4.3× to 7.2×, not the cap. The
largest that opens into March 2022 is 0.008 to 0.019, under 0.1 as
predicted, so the band exists on every row, 0.018 to 0.22 on the
6-month std, and half a sigma is not in it anywhere. The half-sigma
gate opened into March 2020 at no cell and into March 2022 at none; it
is the one-sigma gate to the digit at every cell of every span and on
every whole-frame number, three openings in nineteen years, November
and December 2008 and April 2020. The reason is in the threshold table.
The ten pairs the frame can see sit in three tiers on every row:
November 2008, December 2008 and April 2020 at 1.00 to 2.07
sigma-months; February 2016, March 2020 and March 2016 at 0.14 to 0.38;
April 2018, January 2023, March 2022 and September 2024 at 0.008 to
0.08. Nothing lies between 0.38 and 1.00 on any row, so every threshold
from four tenths of a sigma to one is the same gate — the one section
29 ran — and the sweep the brief asked for is a sweep over a gap. The
threshold that opens into March 2020 without opening into March 2022 is
a fifth of a sigma, 0.17 to 0.29 depending on the row, and at that
threshold the gate also opens into February 2016, on December 2015 and
January 2016 at −0.37% and −0.23%, and on the flat roots into March
2016 too. A gate that takes a January of eleven basis points is a gate
that takes a December of thirty-seven, since the estimate behind both
was under 2%.

**Prediction 3 held on the two-sigma gate's letters and failed on the
half-sigma gate's and on the 90%.** The half-sigma gate opens into
three months at every cell, not 4 to 10 — it is the one-sigma gate. The
two-sigma gate opened into April 2020 on one row, the 12-month std,
where February 2020's −0.87% was 2.07 sigma-months, into November and
December 2008 on the 6-month flat root, and into nothing on the other
ten rows: at ten cells of twelve it never opened in nineteen years, and
the sleeve ran the highest leverage any estimate had asked for since
the frame began, 10× from the first month the cap bound, March 2009 on
the 6-month std, where it was 5.99 times the estimator. It holds the
sleeve above the estimator in 70% to 99% of months, under 90% on the
sample std at both frames because the estimator itself asked 10× for
stretches of the quiet years, as section 29 found of the hold count;
its mean over the estimator is above the one-sigma gate's at every cell,
1.42 against 1.30 on the 6-month std, 1.82 against 1.47 on the rms. Its
drawdown is the deepest of the seven arms at eleven cells, −34% on the
sample rows, and that is the one-sigma gate's drawdown too, since both
took March 2020 at 10×. And its frame Sharpe is within 0.25 of the sized
row's at every cell, −0.08 to +0.23 — above the sized row's at eleven
cells of twelve, above the one-sigma gate's at all twelve and above the
sign gate's at ten: +2.14 against +2.05 and +1.79 on the 6-month rms,
+2.12 against +1.90 and +1.94 on the steep root. The rule that never
cuts is a near-constant, a near-constant has near the raw Sharpe, and
on this tape the raw Sharpe is above the sized row's on eleven rows of
twelve. What the sizing buys is the vol, 10% to 13% against 16% to 21% on
the sample rows and the exponentials, and the drawdown, −17% to −20%
against −28% to −34%; what it does not buy on this sleeve is Sharpe.

**Prediction 4 held whole.** The midpoint rule went into November 2008
at the midpoint of September's leverage and the ask to the digit at
every cell — 5.50× on the 6-month std, (8.33 + 2.66) / 2 — and into
December at the midpoint of that and December's ask, 4.13×. The halved
rule's November is half of September's at the four cells predicted and
no other, 4.16× on the 6-month std, 3.84× on the rms, 2.81× on the
mean-age, 3.31× on the 12-month std, and the ask at the other eight,
where half of September's leverage was under what the estimator asked;
its December is the ask at all twelve. So the halved rule is the sign
gate to the digit on every 2008 number at eight cells, and at the four
its net is below the sign gate's, −14.0% against −11.8% on the 6-month
std, since it saved less of November and gave back the same of December.
The midpoint's net is above the sign gate's at all twelve, −11.0%
against −11.8% on the 6-month std: it saved +4.3% of November where the
sign gate saved +8.5%, and gave back 15.3% of December where the sign
gate gave back 20.3%, because December's ask was a third of what the
sleeve held and the midpoint cut only to half of that gap. The 2008
Sharpe of the three sign-gate rules is within 0.10 at every cell, and
the order is midpoint, sign, halved at the four cells where they differ.
A cut that stops short saves less on the way down and gives back less
on the way up, and in 2008 the second was the larger number.

**Prediction 5 held on March 2020 and failed on the Sharpe, in the
direction nothing in four sections had gone.** The midpoint went into
March 2020 at 7.28× on the 6-month std, the midpoint of the 10× the
sign gate had held into February and the 4.57× ask, and its March and
its 2020 drawdown sit between the sign gate's and the one-sigma gate's
at all ten sizing cells, −19.6% and −26.6% against −12.3% and −19.9%
and −27.0% and −33.3%. The halved rule's March is within 2 points of the
sign gate's everywhere: 5.00× on the 6-month std, −13.5% against −12.3%,
and the sign gate's leverage to the digit at the other eleven cells.
Both run April above the sign gate's leverage at the ten sizing cells
for the midpoint, 4.77× against 2.25× on the 6-month std, and at four
of ten for the halved — the other six cells half of what it held was
under the ask, so it took the ask. And then the order on the 2020
Sharpe is not sign, halved, midpoint at any cell. It is midpoint first
at all twelve: +0.29 against the sign gate's +0.15 on the 6-month std,
+0.37 against +0.03 on the rms, +0.43 against +0.03 on the
newest-weight row, +0.54 against +0.17 and +0.60 against +0.23 at 12
months, +0.69 against +0.40 on the steep root — and above the sized row
at eleven cells of twelve, the 6-month std at +0.29 against +0.37 the
exception. The reason is the shape of the year: April to December 2020
was +7.74% raw with one loss of a basis point, and a rule that cut to
the midpoint in March and again in April was at 4.77× for the
recovery, twice the ask, with nothing in the gate to stop it re-levering
after, while the sign gate and the sized row ran April at 2.25× and
re-levered from there. March at 7.28× cost 7.3 points more than the
sign gate's March; April to December at twice the leverage earned more
than that back. This is the first rule in sections 27 to 30 above both
the sign gate and the sized row in 2020, and it is above them by holding
more into the crash, not less. On the holdout both rules are at or above
the sign gate's leverage into April 2025 at every cell and within 1.0×
of it at seven, not ten: the midpoint had cut into September 2024 only
halfway, from 10× to the midpoint of that and the ask, and went into
April 2025 at 8.45× to 8.90× on the 6-month sizing rows against the sign
gate's 6.91× to 7.79×, −18.7% to −19.7% against −15.3% to −17.3%; the
holdout Sharpe is the raw +1.29 at eleven cells, a constant's, and +1.36
on the 6-month std against the sign gate's +1.44 and the sized row's
+0.90. In 2022 every row of the three is within 0.10 of the raw +1.09.

**Prediction 6 held on every letter but the 15 points and the 3.85.**
The midpoint and halved rules open where the sign gate opens, eleven
months at 6 months and ten at 12, at every cell. The midpoint cut short
of the ask in eight or nine of those openings on every row — the
others were asks at or above what it held — and the halved rule in zero
to five, since a cut by half is the ask whenever the ask is over half.
The midpoint holds the sleeve above the estimator more often than the
sign gate at every cell, by 5.4 to 20.7 points, not 2 to 15; the 20.7
is the 6-month flat root, 94% against 73%, where a cut to the midpoint
of two numbers a few hundredths apart leaves the sleeve a hundredth
above the estimator for years. The halved rule's share is within 2.3
points of the sign gate's everywhere. The midpoint's most over the
estimator is 3.85, the sign gate's 3.85, the same month on the same
row — October 2015 on the 6-month mean-age, a ratchet month with no cut
in it, which no partial cut can move. Its vol is above the sign gate's
at every cell and under the one-sigma gate's at ten, the steep roots
the two where it is not; its frame Sharpe and the halved rule's are
within 0.08 and 0.03 of the sign gate's at every cell, and the
midpoint's is above the sign gate's at nine cells of twelve and above
the sized row's at ten.

**Prediction 7 held on the pin, the cap and the mix, and failed on the
seen Sharpe at 24 months.** The shipped panel is section 19's: equal
weight, inverse vol, risk parity and HRP on the seen months, the holdout
and both at both lookbacks to the digit, min variance and max Sharpe to
2.3e-8 — the solver's stopping point on a build that is not the one
section 19 ran on, and the same thing that broke CI on 15 December,
seen from the other side. The cap would have bound on the vol sleeve in
100% of the seen months at the 24-month lookback and 65% at 12, as
predicted, and on the pairs book in 63% and 52%, which was not — the
pairs book's shipped sizing asked 5.7× on average over those months. On
the unit panel over the seen months min variance's exposure mix is 31 /
67 / 2 against 36 / 63 / 1 unsized and HRP's 27 / 72 / 2 against 34 /
65 / 0, gaps of 0.05 and 0.08 at 24 months and 0.04 and 0.06 at 12;
inverse vol and risk parity are within 0.07. The dollars moved more
than that: the unit panel put 16% to 27% of each of those four rules on
a momentum sleeve that held 0% to 4% unsized, at 0.54× of a sleeve that
is 15% to 18% a year. So on the seen span, as on the holdout, the
sizing section 11 ran on moved the dollars and not the book, and the
rule it moved is equal weight, whose exposure mix is 45 / 51 / 4 at 24
months and 47 / 48 / 5 at 12, a third of each dollar being half the
raw-sleeve exposure in the vol sleeve at 6.5×. And the vol sleeve on
the unit panel delivered 9.8% and 8.5% on a 10% target over the seen
months — the 36-month std had this sleeve right on the span section 11
was read on, and wrong by a factor of two on the thirteen months after
it. The Sharpe letter failed: equal weight on the unit panel is +2.51
against the capped book's +2.67 on the seen months at 24 months, and
every rule is under its capped Sharpe there by 0.16 to 0.32; at 12
months it is +1.64 against +1.57, above. On the holdout the unit panel
is under the capped book by 0.38 on equal weight and 0.2 to 0.4 on the
risk-based four at both lookbacks. The cap was worth something before
April 2025 on the 24-month lookback and nothing on the 12, and a lot
after it on both, and a difference of 0.16 over 19 months is not a
number 19 months can tell from zero.

So: half a sigma is the one-sigma gate on every row, because the ten
pairs the frame can see sit in three tiers — 2008's and April 2020 at
1.0 to 2.1 estimator-sigma months, February and March 2016 and March
2020 at 0.14 to 0.38, and the four basis-point pairs under 0.08 — and
nothing on any row lies between 0.38 and 1.00. The threshold that opens
into March 2020 without opening into March 2022 is a fifth of a sigma,
and it takes February 2016 with it; a threshold is a line through a
list of ten numbers, and the question is which neighbours a month has.
Two sigmas is no gate at all on ten rows of twelve, since October 2008
was 1.0 to 1.8 sigma-months on eleven, and a gate that never opens is
the highest leverage any estimate has asked for: it ran 2008 at
September's 8.33× for the raw +0.35, 2020 at 10× for the raw +0.98
with a −27% March, and the whole frame at a Sharpe above the sized
row's on eleven rows of twelve, at 16% to 21% of vol and a −34%
drawdown. The cut that stops at the midpoint is the first rule in four
sections above both the sign gate and the sized row in 2020, at all
twelve cells and eleven, and it is above them by holding more into
March, not less: April to December 2020 at twice the ask was worth more
than March at 7.3× cost. In 2008 it was above the sign gate's net at
every cell because December's ask was a third of what the sleeve held
and it gave back half the gap, and on the holdout it carried 8.5× to
8.9× into April 2025 on the 6-month sizing rows because it had cut only
halfway into September 2024. The halved cut is the sign gate at eight
cells of twelve in 2008, at eleven in March 2020 and within 0.03 of it
on every frame Sharpe, since a cut by half floored at the ask is the
ask whenever the ask is over half. And on the span section 11 was read
on, the unit panel hands min variance and HRP's mix back to within
0.08 of the unsized and moves equal weight's by 0.29, as it did on the
holdout; the 36-month std had the vol sleeve at 9.8% on a 10% target
over those months, and the cap it never needed there was worth 0.38 on
the thirteen months after.

What this does not do: the midpoint's 2020 is one year's shape — nine
months of gains after the crash — and a crash followed by a second leg
down would charge the same rule twice at twice the leverage, which
nothing on this tape tests; the fraction is a half, and the sweep over
it, from the sign gate at one to the pure ratchet at zero, has not been
run, nor has the midpoint on the one-sigma gate, where in 2008 it is
this section's midpoint to the digit and in 2020 it would be the
midpoint of 10× and 2.25× into April with no cut into March; the
threshold's three tiers are ten pairs on one sleeve, and a tape with a
pair of losses at half a sigma would be the test of whether the gap
between 0.38 and 1.00 is the sleeve's or the tape's; the two-sigma
gate's Sharpe above the sized row's is the sleeve's raw Sharpe above its
sized Sharpe, which sections 19 to 29 have found of every constant, and
says nothing about a sleeve whose sizing adds Sharpe; and the seen
span's 0.16 is 19 months.

### What this does not establish

- ~~**Two sleeves is not a portfolio.**~~ Partly answered in section 8. A
  third sleeve — cross-sectional momentum on the same universe — gives the
  covariance something to do, and what it mostly does is show that the pairs
  sleeve carries a short-momentum position (correlation −0.46; section 9
  puts it at a fifth of the variance, not the half this bullet first said) and that 1/N
  loses the moment the sleeves are not at comparable scale. Three sleeves where
  two earn nothing is still not the eight-or-ten-sleeve book this study wants.
- **22 out-of-sample months.** Everything in section 1 rests on fewer than two
  years. Section 5 is the only reason to take it at all seriously, and it is a
  weak reason. Section 19 opens thirteen more, held out by construction, and
  they move the answer in the same direction.
- ~~**The sleeves are not cost-matched.**~~ Measured in section 6.
  `option_spread_vol_pts` charges the option's half-spread on the monthly sale,
  and at a realistic 0.10 vol points it costs the sleeve 0.14% a year and 0.08
  of Sharpe. The gap stays significant out to twenty times SPY's quoted width.
- ~~**And that spread is a constant, while a real one widens in exactly the
  months this sleeve is most exposed.**~~ Measured in section 7.
  `option_spread_vix_anchor` scales the width with VIX, and it turns out to cost
  0.02% a year beyond its own change in average width, because the premium sold
  scales with the same variable and the two cancel to four decimal places. The
  constant spread is the regime-dependent one. What is still not matched: the
  SHARE hedge's bid-ask is still a constant, and equity spreads widen for the
  same reason option spreads do.
- **The hedge in section 10 is free and the instrument is not tradable.**
  No financing on the short, no roll, and the factor is the equal-weight
  universe rather than a future on it. Both make the hedged sleeve look a
  little better than a desk would find it.
- ~~**Nothing here is levered to a common risk target.**~~ Done in section
  11, and it reorders the table: at 10% vol each, equal weight goes from
  fourth to first and max Sharpe from third to fifth, mostly because a trailing vol estimate
  de-levers a short-vol sleeve after the crash that makes it rich and levers
  it up after the quiet years that precede the next one — 8× going into the
  worst month in the sample. Section 12 sizes that sleeve on the implied vol
  it sells instead, which is known on day one, and gets the half point of
  Sharpe back on the sleeve's own history — in March 2020, which the overlap
  does not contain, so the allocators barely move.
- ~~**And the leverage is free.**~~ Charged in section 13: spreads and
  borrow on the two long/short books, a margin loan at Fed funds on the
  vol sleeve's hedge. The pairs book's 16× turned out to be 8× gross on a
  book that is half in cash, and it was never the sleeve that paid. The
  vol sleeve was — its hedge is a loan, and on the traded months the loan
  cost 8.8% a year at a 5.2% rate, taking the sleeve from 2.24 to 0.90.
  Equal weight goes from 2.67 to 1.42 and still wins, by more. What is
  still not charged: the section 10 hedge, option margin, and the
  capital's own interest. Section 14 then lets the optimizer see the bill
  before it allocates — the window re-charged at the rate known on day one
  — and it changes nothing: max Sharpe goes from 0.92 to 0.91 on the
  sleeve, because the sleeve after the loan is still the only thing in its
  window that made money. The window has to be charged 10% before it holds
  less than half. Section 15 then shrinks the mean on purpose, and finds
  the 12% row was a view, not a prior: no shrinkage toward either textbook
  target holds the book it held. There is a strength toward 1/N that
  beats equal weight — 1.62 against 1.42 — and it is 0.96 on a dial whose
  scale nothing sets in advance, read off the answer; the estimator that
  picks a strength from the data picks the other target and loses.
- ~~**The strength in section 15 was chosen after the fact.**~~ Chosen out
  of sample in section 16, where it loses on section 15's sample and wins
  by noise on a longer one, by switching between the ends of the dial
  rather than holding a strength. Section 17 then builds the switch the
  chooser seemed to be making — section 3's test on the trailing window,
  the window's mean when it clears a line and 1/N when it does not — and
  at section 3's own line it is below both ends on every panel, the worst
  book in this file on the 12-month windows. The statistic on a trailing
  window counts how long a run has lasted, and this sample's runs end.
  Section 18 gates on the market's implied vol instead, with the rule
  fixed in advance, and scores every gate against 1/N with a paired block
  bootstrap: the pre-registered rule loses, the inversion wins on five
  months, and no interval excludes zero. What is still not here: a regime
  test that works, or enough months to recognise one.
