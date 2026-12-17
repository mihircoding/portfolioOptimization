# Results

## The scan

4,950 pairs tested across the S&P 100 (`scan.py`, formation window
2013-01-01 - 2020-12-31, Engle-Granger p-value on each pair's OLS residuals).

| | |
|---|---|
| Pairs tested | 4,950 |
| Passed at 5% | 930 (18.8%) |
| Expected false positives at 5%, by chance alone | ~247.5 |
| Bonferroni threshold (0.05 / 4,950) | 1.01e-05 |
| Pairs surviving Bonferroni | **1** (ACN / LIN) |

930 pairs "pass" a 5% threshold when random chance alone predicts ~248 false
positives out of 4,950 tests - the multiple-comparisons problem the
project's own pitfalls checklist warns about, made concrete. Almost all of
those 930 are noise. Only one pair, ACN/LIN, survives correcting for testing
4,950 hypotheses at once.

## Trading the one pair that's statistically real

Formation-window OLS gives ACN/LIN a hedge ratio of 0.9317. Trading that
fixed beta out of sample (2021-01-04 - 2025-12-30, same z-score rule as
every other pair in the scan: 60-bar window, entry 2.0, exit 0.5, 5bps cost):

| | |
|---|---|
| Total return | **-6.06%** |
| Sharpe | **-0.11** |
| Max drawdown | -23.54% |
| Round trips | 23 |
| Out-of-sample ADF p-value | 0.179 |

The pair that passed the hardest statistical bar available didn't just lose
money out of sample - it doesn't even test as cointegrated anymore in the
trading window (p=0.18, nowhere near 0.05). Whatever tied ACN and LIN
together in 2013-2020 either weakened or the fixed beta stopped describing
it. Either way, this is the project's honest headline: passing a
Bonferroni-corrected test on formation data is necessary for "this pair
isn't noise," but it is nowhere near sufficient for "this pair is
tradeable."

## Is that the fixed hedge ratio's fault?

`kalman_vs_static.py` asks that directly instead of assuming an answer.
Same pair, same trading-window prices, same z-score rule, same costs - the
only change is a from-scratch Kalman filter (`src/pairs.ipynb ::
kalman_hedge_ratio`, the stretch goal below) tracking beta continuously
through formation *and* trading, instead of freezing it at the end of
formation.

| | total return | Sharpe | max dd | round trips |
|---|---|---|---|---|
| Static beta (0.9317, frozen) | -6.06% | -0.11 | -23.54% | 23 |
| Kalman beta (continuously updated) | **+3.79%** | **+0.16** | **-10.97%** | 37 |

The Kalman beta starts trading at 0.976 - close to the static value, as it
should be, since it's seen the same formation data - and drifts to 0.632 by
the end of 2025. That's a real, substantial move in the actual relationship
between these two stocks, not filter noise: a hedge ratio frozen in 2020
was pricing the spread against a relationship that had already changed by
2023-2025. Letting beta track that drift turns a losing strategy into a
small winner with roughly half the drawdown - at the cost of 14 extra round
trips (37 vs 23), which is exactly what you'd expect from a beta that's
allowed to keep moving.

**What this does and doesn't show.** One pair, one delta setting, no
transaction-cost sensitivity on the extra turnover, no walk-forward
validation of the Kalman parameters themselves. It does not rescue the
project's headline finding - a single pair flipping from a small loss to a
small gain under a smarter estimator is not evidence that stat-arb "works,"
and 4,949 other pairs still failed the Bonferroni bar entirely regardless
of what hedge ratio they'd have used. What it does show: for the one pair
that cleared the statistical bar, the specific way it lost money out of
sample (a stale hedge ratio, not a broken relationship) was diagnosable and
partially fixable. That distinction - "this pair is real but was traded
wrong" vs. "this pair was never real" - is exactly the kind of honest
follow-up question a scan like this one should raise.

## Trading all of them at once

Everything above rests on one pair. That is a fair headline and a fragile
one - ACN/LIN is a single draw, and a single draw can say anything. The
README has listed the fix as a stretch goal from the start: trade the
survivors as a portfolio and ask whether *any* aggregate edge is there once
you stop picking one pair to look at. `portfolio.py` does that.

Every one of the 930 survivors, re-run through the same backtest (same
formation beta, same 60-bar z-score, same entry 2.0 / exit 0.5, same 5bps),
then equal-weighted. Taking the top N by formation p-value:

| N pairs | total return | Sharpe | max dd | ann vol |
|---|---|---|---|---|
| 1 | −6.06% | −0.11 | −23.54% | 8.30% |
| 5 | +4.46% | 0.17 | −9.68% | 6.59% |
| 10 | +6.44% | 0.32 | −6.35% | 4.19% |
| 25 | +5.45% | **0.34** | −5.21% | 3.29% |
| 50 | +1.74% | 0.12 | −6.02% | 3.20% |
| 100 | +0.97% | 0.08 | −4.42% | 2.75% |
| 250 | −1.06% | −0.07 | −4.26% | 2.49% |
| 500 | −1.25% | −0.10 | −2.78% | 2.18% |
| 930 | −2.14% | −0.19 | −4.04% | 2.13% |

The top-25 book at 0.34 is the most flattering number this project has
produced, and it is the one to be most careful with: N was chosen after
seeing the column. The honest reading of that table is the whole shape, and
the whole shape says the peak is where a peak has to be when you sweep a
parameter over noise.

### Does the screen rank anything?

If the formation p-value carries information, the strongest survivors should
out-trade the weakest. Split the 930 into five equal buckets by p-value and
trade each as its own book:

| Bucket | p-value range | total return | Sharpe |
|---|---|---|---|
| 1 (strongest) | 6.8e-08 – 3.8e-03 | −2.50% | −0.17 |
| 2 | 3.9e-03 – 1.1e-02 | +0.41% | 0.05 |
| 3 | 1.1e-02 – 2.3e-02 | −1.90% | −0.15 |
| 4 | 2.3e-02 – 3.5e-02 | −3.32% | −0.28 |
| 5 (weakest) | 3.5e-02 – 5.0e-02 | −3.51% | −0.28 |

There is a hint of a gradient in the bottom half and none at the top: the
strongest bucket does worse than the second. Across all 930 pairs the rank
correlation between formation p-value and out-of-sample Sharpe is **−0.053**
(z = −1.6 against the null of no association) - the direction you would want,
and nowhere near large enough to act on.

That −0.05 has been quoted in this repo's README since the first scan.
What's new is that it is now reproducible from `portfolio.py` rather than an
unsourced number, and that it comes with the thing it implies: a book built
from the strongest fifth of the survivors does not beat a book built from
the weakest fifth. **The screen does not rank.** Eight years of formation
data, a test with a Nobel in its ancestry, 4,950 hypotheses - and the
resulting ordering carries about as much information as a coin.

That is a stronger statement than the ACN/LIN result, because it is made
across 930 pairs instead of one.

### The control group: trade the pairs the screen threw away

Everything above describes the 930 pairs that passed. Compared to what? A
screen that keeps 930 of 4,950 is only worth running if the 4,020 it rejected
would have done worse, and nobody checks, because the rejects are by definition
the ones you don't trade. `control.py` trades them anyway — same window, same
hedge ratios from the same formation regression, same 60-day z-score, same
2.0/0.5 thresholds, same 5bps a side. The only difference between the groups is
which side of p = 0.05 they landed on.

| | passed the screen | rejected |
|---|---|---|
| pairs | 930 | 4,020 |
| mean Sharpe | −0.009 | **+0.009** |
| median Sharpe | −0.008 | **+0.010** |
| median total return | −3.66% | **−2.78%** |
| share profitable | 41.8% | **45.5%** |
| mean round trips | 20.9 | 20.5 |

**The pairs that failed the cointegration test did slightly better than the
ones that passed.** The difference in mean Sharpe is −0.018 in favour of the
rejects, and a permutation test over 10,000 relabellings puts it at p = 0.21 —
so the honest reading is not "the screen is backwards", it is that the two
groups are the same group. A t-test would be the wrong tool here: each ticker
appears in 99 pairs, so the samples overlap heavily and the usual standard
errors are too small in the direction that flatters the screen.

As books:

| Book | Pairs | Total return | Sharpe |
|---|---|---|---|
| screened (passed) | 930 | −2.14% | −0.19 |
| rejected | 4,020 | −1.30% | −0.10 |
| everything | 4,950 | −1.45% | −0.12 |

And the ranking question, now over the full range of the test instead of the
tenth of it the survivors occupy — out-of-sample Sharpe by formation p-value
decile:

```
 decile          p-value range   pairs  mean sharpe  median ret  profitable
      1     0.0000-0.0190          495        0.011      -2.80%       43.4%
      2     0.0190-0.0551          495       -0.039      -4.87%       39.2%
      3     0.0551-0.1013          495        0.020      -1.15%       47.9%
      4     0.1016-0.1631          495        0.017      -2.91%       44.8%
      5     0.1631-0.2309          495        0.004      -2.91%       45.7%
      6     0.2318-0.3166          495        0.015      -2.35%       46.1%
      7     0.3166-0.4345          495        0.026      -1.14%       48.1%
      8     0.4348-0.6024          495        0.036      -0.85%       48.5%
      9     0.6024-0.8450          495       -0.012      -4.29%       43.4%
     10     0.8455-1.0000          495       -0.020      -5.62%       41.2%
```

No gradient anywhere in it, and the Spearman correlation between p-value and
out-of-sample Sharpe across all 4,950 pairs is **−0.001**. The −0.05 measured
on the survivors alone was the interesting tenth of a flat line.

This is the cleanest result in the project. The bucket table earlier shows the
screen doesn't rank the pairs it keeps; this shows it doesn't separate the ones
it keeps from the ones it discards either. Everything else here — the single
pair, the Kalman filter, the quarterly refits — is an argument about how to
trade a signal. This is the check on whether there is a signal, and it is the
one experiment in the repo that a desk would ask for first.

### Where the book's Sharpe comes from

| | |
|---|---|
| Mean single-pair Sharpe | −0.009 |
| Median single-pair Sharpe | −0.008 |
| Share of pairs with positive Sharpe | 48.8% |
| Share of pairs that actually made money | 41.8% |
| Average pairwise correlation of pair returns | 0.033 |
| Book Sharpe, predicted by the arithmetic | −0.05 |
| Book Sharpe, realized equal-risk | −0.05 |
| Book Sharpe, realized equal-weight | −0.19 |

Just under half the pairs have a positive Sharpe. That is a coin, and it is
the finding: the survivors' returns are centered on zero, so averaging them
gives zero however many you average.

The two "share" rows are worth separating, because they are not the same
test and the repo has quoted both. 48.8% have a positive mean daily return;
only 41.8% finish the trading window above where they started. The seven
points in between are volatility drag - a spread strategy that averages zero
compounds to slightly less than zero, and the wider the swings the more it
loses to that. Nothing is wrong with either number; they answer different
questions, and the second is the one an investor would ask.

The arithmetic is worth spelling out because it is the reason a portfolio
cannot rescue this. Averaging N equally-risked series with mean pairwise
correlation ρ multiplies Sharpe by `sqrt(N) / sqrt(1 + (N-1)ρ)`. At ρ = 0.033
and N = 930 that factor is about 5.4, and it is applied to a mean pair
Sharpe of −0.009. Diversification works exactly as advertised here - it
faithfully magnifies a number that is zero.

The gap between the two realized rows is its own small lesson. The prediction
is about equally-*risked* series, and these pairs' volatilities span 6.8x. The
correlation between a pair's volatility and its out-of-sample Sharpe is −0.27:
the noisier pairs did worse. Equal *dollar* weighting therefore hands the most
risk to the pairs that deserve the least, which is where −0.05 becomes −0.19.
Equal-risk weighting uses trading-window volatility and so isn't a strategy
anyone could have run - it is a diagnostic, and what it diagnoses is that
even the sizing question was working against the book.

### And it isn't 930 independent bets anyway

930 pairs drawn from 100 tickers is 1,860 legs over 100 names. The most
frequent leg is GILD at 65 pairs - 3.5% of the book's gross exposure in one
stock, before counting the 64 different things it is paired against. A book
like this is a handful of concentrated single-name positions wearing 930
labels, and the ρ = 0.033 above is small largely because the legs point in
different directions, not because the bets are unrelated.

## Re-estimating every quarter

Every result above this line estimates once. One formation window picks the
pairs, fixes each hedge ratio, and then five years are traded without ever
looking again. That is the single most obvious objection to the whole study,
because it is not how anyone runs a pairs book: a relationship that was
cointegrated over 2015-2020 has no obligation to stay that way, and a hedge
ratio estimated in 2020 is a statement about 2020.

`walkforward.py` settles it. Every quarter, re-scan all 4,950 pairs on the
trailing three years, keep whatever passes, re-estimate its hedge ratio on the
same window, and trade that book for one quarter. Nothing ever sees data from
its own quarter. 20 quarterly re-estimates, 99,000 cointegration tests, on the
identical 2021-2025 window as everything above.

| Variant | Return | Sharpe | Vol | Max DD | Pairs held | Roster churn |
|---|---|---|---|---|---|---|
| frozen selection, frozen beta | −1.27% | −0.12 | 1.98% | −4.16% | 930 | 0% |
| frozen selection, quarterly beta | +0.08% | 0.02 | 2.11% | −3.12% | 930 | 0% |
| quarterly selection and beta | −0.57% | −0.04 | 2.26% | −2.99% | 876 | 55% |
| quarterly, p ≤ 0.01 | +0.06% | 0.02 | 2.53% | −3.92% | 278 | 66% |
| quarterly, z-window from half-life | −0.02% | 0.01 | 2.25% | −3.69% | 876 | 55% |

The first row reproduces the frozen book from the section above. It reads
−1.27% here against −2.14% there because this driver restarts each pair's
z-score at every quarter boundary with a trailing warmup, which is a slightly
different rule, not a different result — both are zero.

**Refitting does not rescue it, and the interesting part is how completely it
fails to matter.** Five different answers to "what should we re-estimate, and
how often" produce five numbers between −1.27% and +0.08% over five years.
Nothing helps. Nothing hurts. Tightening the screen from 5% to 1% cuts the book
from 876 pairs to 278 and the five-year return comes out at +0.06%. Replacing
the fixed 60-bar z-score window with each pair's own measured half-life — the
last open stretch goal in this file — gives −0.02%. Each is about half a point
away from the 5% book it modifies, over five years.

That is what it looks like when a signal is zero rather than mis-implemented.
A parameter genuinely on the wrong setting shows up as a result that changes
when you change it.

### The number that explains the whole project

```
Pairs passing at 5% per quarter:  min 651, median 799, max 1555  (out of 4,950)

Of 4,950 pairs:      856  never pass in any of the 20 quarters
                       0  pass in all 20
                   4,094  pass in some quarters and not others

Median quarters passed, among pairs that ever pass:  4 of 20
```

**Not one pair out of 4,950 is cointegrated in all twenty quarters.** The
typical pair that passes at all passes in four quarters out of twenty and fails
in the other sixteen. The roster turns over 55% every three months.

Cointegration is supposed to be a property of a relationship, not of a window.
Two stocks that are genuinely tied together — same business, same inputs, same
customers — do not become untied for nine months and then tied again. A screen
whose verdict survives one quarter in five is not measuring a property of the
pair; it is measuring which noise happened to look like reversion in the last
three years of data, and re-running it quarterly just draws a fresh sample of
noise.

This is the same conclusion the p-value quintile test reached from the other
direction. That one showed the screen cannot *rank* pairs: the strongest fifth
did worse out of sample than the second, and the rank correlation between
formation p-value and out-of-sample Sharpe was −0.05. This one shows it cannot
*repeat*. Between them there is not much left of the screen, and the honest
summary is that 930 pairs "passing at 5%" was always a statement about testing
4,950 hypotheses rather than about 930 relationships.

Worth being precise about what is and is not being claimed: 651 to 1,555 pairs
pass per quarter against the ~248 that pure chance predicts, so there is
genuine common structure in the universe — 100 large-cap US stocks share
sectors, factors and a market. The claim is narrower. That structure is not
stable at the pair level, on this horizon, at a strength this screen can find,
and none of the standard fixes change that.

### Is the screen's p-value a p-value?

Everything above takes the screen's own arithmetic at face value and shows
the arithmetic does not pay. This asks the question underneath it: is the
number being thresholded the thing it claims to be?

The screen does what nearly every pairs tutorial does. Regress one log price
on the other, take the residual, run an augmented Dickey-Fuller test on it:

```
beta   = OLS(y ~ x)
spread = y - a - beta * x
p      = adfuller(spread).pvalue
```

**The residual is not data.** It is the output of a regression chosen to make
that residual as small as possible, so it looks more stationary than a series
of the same statistical character would — the fit has already spent some of
the wandering. Dickey-Fuller's tables were computed for a series nobody fitted
anything to. This is exactly why Engle and Granger, and then Phillips and
Ouliaris, published *separate* critical values for the case where beta is
estimated, and why statsmodels ships `coint()` alongside `adfuller()`.

`screen_validity.py` measures what that costs, starting with the only
definition of a test's size that needs no theory: feed it pairs of independent
random walks, where there is nothing to find, and count how often it says
there is.

```
test                                         rejects at 5%    at 1%
adfuller on the OLS residual (the screen)           15.3%     4.5%
Engle-Granger critical values (coint)                5.7%     1.1%
                                   (2,000 simulated pairs, 1,384 observations)
```

**A test labelled 5% rejects 15.3% of the time on data with nothing in it.**
Three times its nominal size. The screen's `p < 0.05` is, in truth, roughly
`p < 0.011`.

Re-running all 4,950 real pairs through the correct table:

```
passed the screen as written         930  (18.8%)
pass with the right table            541  (10.9%)
pass both                            486
rank correlation of the two p-values  0.909
```

**Four hundred of the 930 were an artefact of the wrong lookup table**, and the
two p-values rank pairs almost identically (0.91), so nothing above changes
qualitatively — the screen was reading the same evidence, just calling more of
it significant than it was.

Then multiple testing on top, on the corrected p-values:

```
estimated share of pairs with nothing there    73.7%
expected false positives at a flat 5%            182
survive Benjamini-Hochberg at FDR 5%               8
survive Benjamini-Hochberg at FDR 10%             17
survive Benjamini-Hochberg at FDR 20%             41
survive Bonferroni                                 1
```

**Seventeen.** Of 4,950 pairs, seventeen clear a false-discovery rate of 10%.
This project has been trading 930. Bonferroni's answer of one was already in
`meta.json` and is easy to dismiss as too blunt to be useful — it asks whether
*any* of the discoveries might be false. Benjamini-Hochberg asks the question
with money attached: of the pairs I take, what share are noise? A book where
one pair in ten is noise is still a business. A book where 98% of it is noise
is not, and that is what 17-out-of-930 says.

### This corrects a number stated earlier in this document

The quarterly re-estimation section above notes that 651 to 1,555 pairs pass
per quarter "against the ~248 that pure chance predicts", and reads the excess
as evidence of genuine common structure in the universe. That 248 is
4,950 × 5% — the nominal size. The measured size is 15.3%, so **chance predicts
about 757 passes per quarter, not 248**, and the median quarter's 799 is barely
above it.

The claim that there is real shared structure among 100 large-cap US stocks is
still true — they share sectors, factors and a market, and nobody needs a
cointegration test to know that. What is not true is that the pass counts were
evidence of it. They were mostly the test's own mis-sizing, and the paragraph
above overstated the case by roughly a factor of three. It is left standing
with this correction attached rather than quietly edited, because the mistake
is the more useful artefact: the nominal size of a test is an assumption, and
this one had never been checked against the procedure that was actually run.

### And fixing the statistics does not rescue the strategy

The tempting conclusion is that the screen was reading the wrong table and the
seventeen survivors are the real pairs. They are not. Same trading window, same
rules, same costs:

```
group                             pairs  mean sharpe  book sharpe
survive BH at 10%                    17        -0.03        -0.19
passed the old screen, not BH       913        -0.01        -0.19
rejected by the old screen        4,020         0.01        -0.10
```

**The seventeen best-evidenced pairs in the universe trade no better than the
4,020 the screen threw away.** This is the control-group result again, at the
other end of the evidence scale: the earlier section showed the screen cannot
rank within the pairs it kept, and this shows that making the screen
statistically correct — and then demanding far more of it — still selects
nothing that trades.

Which is the cleanest statement of what this project found. The screen had two
separate problems: it was mis-sized, so it kept three times as many pairs as
its own threshold implied; and the property it tests for, even measured
correctly, does not survive into the next five years at a strength worth
trading. Fixing the first does not touch the second. That is worth knowing
before building anything on top of a cointegration screen, and it is not what
the tutorials say.

### What would be next, and why it isn't more refitting

Having ruled out the estimation schedule, and now the screen's own statistics,
the remaining candidates are the data and the universe rather than the method:
point-in-time index membership (the survivorship caveat below is real and
unaddressed), intraday rather than daily bars, and a universe chosen by
economic relationship rather than by running every pair through a test. All
three are ways of making the *screen* unnecessary. (The third is tested in the
next section, on the one proxy for it the project has, and it comes out
backwards: the same-sector pairs are the ones that do not revert.) That is probably the actual
lesson of this project, and the size measurement above is the sharpest version
of it: the screen was not merely unhelpful, it was miscalibrated by a factor of
three, and correcting it changed nothing about what trades.

## The universe by economic relationship, instead of by the screen

The paragraph above names three ways of making the screen unnecessary, and the only one this
project can test with the data it has is the third. GICS sector is the one proxy for "an economic
reason these two should track" on hand, and until now it had only been read on the 930 survivors,
where the 119 same-sector pairs did a little worse than the 811 cross-sector ones — a reading on the
screen's sample, not the sector's. `sector_study.py` reads it on all 4,950 pairs with the control
group's backtest, so that "trade same-sector pairs and skip the test" is a book that can be put next
to the screened one. Four predictions were written before the backtest ran and three failed.

| group | pairs | passed the screen | mean Sharpe | profitable | round trips | book Sharpe | book return |
|---|---|---|---|---|---|---|---|
| same sector | 585 | 20.3% | **−0.043** | 39.1% | 20.6 | **−0.37** | −3.43% |
| cross sector | 4,365 | 18.6% | +0.013 | 45.6% | 20.6 | −0.09 | −1.19% |
| same sector, passed | 119 | — | −0.094 | 31.1% | 21.1 | −0.49 | −4.95% |
| same sector, rejected | 466 | — | −0.030 | 41.2% | 20.4 | −0.31 | −3.06% |
| cross sector, passed | 811 | — | +0.004 | 43.4% | 20.9 | −0.15 | −1.72% |
| cross sector, rejected | 3,554 | — | +0.015 | 46.1% | 20.6 | −0.07 | −1.08% |
| screened (the 930) | 930 | — | −0.009 | 41.8% | 20.9 | −0.19 | −2.14% |
| everything | 4,950 | 18.8% | +0.006 | 44.8% | 20.6 | −0.12 | −1.45% |

### Same-sector pairs are the worse pairs, and it is not the screen's doing

The prediction was that, with the screen out of the way, same-sector pairs would be no better and
no worse than cross-sector ones — the gap inside permutation noise. The gap is −0.056 in mean
out-of-sample Sharpe and the permutation test over 10,000 relabellings puts it at p = 0.002. Same-
sector pairs are profitable 39% of the time against 46%, and the equal-weight book of all 585,
with no screen at all, has a Sharpe of −0.37 against −0.09 for the cross-sector book and −0.19 for
the screened 930. The third prediction — that the sector would be at least as good a filter as the
test — fails in the direction nobody would have picked: the sector is a *worse* filter than the
test, and the test, as every section above found, is not a filter at all.

Two things the 585 could have been that they are not. They are not one bad sector: within every
sector with more than a handful of pairs, the pairs with both legs in it do worse than the pairs
with one leg in it — Financials −0.027 against +0.062, Information Technology −0.058 against
+0.005, Health Care −0.059 against +0.013, Consumer Staples −0.085 against +0.058, Communication
Services −0.287 against −0.132 — and dropping any one sector leaves the gap between −0.036 and
−0.073. And they are not costlier to trade: same-sector pairs round-trip 20.6 times in the window,
the same as cross-sector pairs to the decimal (the second prediction said they would trip more, and
they do not), and at zero cost the gap is −0.050, so the 5bps a side is not where it comes from.
They lose gross.

### Where it comes from: a two-sigma move between peers does not come back

The backtest's edge, measured directly. For every fresh crossing of |z| = 2 in the trading window —
191,500 of them across the cross-sector pairs, 25,761 across the same-sector ones — the spread's
move over the next 5, 10 and 20 days, in units of the 60-day standard deviation the z-score was
built on, signed so that positive means the spread kept going the way it had gone. A mean-reversion
trade is paid when this number is negative. (This measurement was made after the backtest, to find
out why, and is labelled post hoc in the code.)

| after a fresh entry | 5 days | 10 days | 20 days |
|---|---|---|---|
| cross-sector spread | −0.002σ | **−0.026σ** | −0.021σ |
| same-sector spread | +0.007σ | −0.006σ | **+0.018σ** |

Cross-sector spreads come back, by a few hundredths of a sigma — which is all the edge this
strategy has ever had, and it is the edge that nets to a Sharpe of +0.01 after costs. Same-sector
spreads do not come back at all: at 20 days they have kept going, and the share of entries that
continued is 50.0%, a coin. The reading is the one the pairs-trading literature would give and this
project had been arguing against since the 12-ticker version: a two-sigma relative move between
two names in different sectors is mostly the 60-day window mis-estimating its own mean, and noise
reverts; a two-sigma relative move between two names in the *same* sector is more often the market
re-ranking two competitors, and a re-ranking sticks. The economic relationship is real. It is why
the spread does not revert.

The one prediction that held is the fourth: inside the 585 the formation p-value still ranks
nothing, Spearman +0.041 against out-of-sample Sharpe. And the sector dummy, put on the same
footing as the p-value, has a rank correlation of −0.046 with the Sharpe — which makes it the
best ranker this project has found, and it points the wrong way.

### What this does not fix

GICS sector is still a blunt instrument, the 585 are concentrated in four sectors, and the
permutation test treats pairs that share tickers and sectors as exchangeable, so its p = 0.002
is the p-value of a test whose independence assumption is wrong in the direction that flatters
it; the within-sector comparison, which holds in five of seven sectors, is the better evidence.
And "economic relationship" here means a classification code. A universe built from actual
business links — suppliers and customers, the two halves of a duopoly — is a different proxy,
and this result says to expect it to behave like the same-sector pairs, not like the
cross-sector ones.

## The sector as a sign, instead of as a filter

If the section above is right — a two-sigma move between two competitors is a re-ranking and
sticks, a two-sigma move between two unrelated names is noise and comes back — then the sector
is not a filter on which pairs to trade. It is the sign of the trade. A cross-sector pair should
be traded against the move, as everything here trades it, and a same-sector pair should be traded
with the move. `continuation_study.py` runs that on all 4,950 pairs with the control group's rules
and costs, three ways, because the exit matters: *mirrored* is the shipped rules with the sign
flipped (enter at |z| = 2 in the direction of the move, exit when |z| is back under 0.5 — the same
turnover and the same costs, so the gross P&L is exactly the negative of the reverting trade's);
*held h days* enters on a fresh crossing and goes flat after 5, 10 or 20 days, which is the after-
entry table of the last section turned into a trade with costs on it; and *sign by sector* is the
mixed book, cross-sector pairs reverting and same-sector pairs mirrored. (There is no finer GICS
field than the sector in `universe.py`, so the split by industry group that the last section
suggested is not made; it would mean inventing a mapping.) Five predictions were written before
the run and three failed.

| book | pairs | gross Sharpe | gross return | net Sharpe | net return |
|---|---|---|---|---|---|
| screened, reverting (shipped) | 930 | +0.01 | −0.04% | −0.19 | −2.14% |
| cross sector, reverting | 4,365 | +0.09 | +0.89% | −0.09 | −1.19% |
| same sector, reverting | 585 | −0.14 | −1.40% | −0.37 | −3.43% |
| same sector, mirrored | 585 | **+0.14** | +1.25% | **−0.08** | −0.83% |
| cross sector, mirrored | 4,365 | −0.09 | −1.17% | −0.26 | −3.20% |
| same sector, held 20 days | 585 | +0.17 | +1.07% | −0.18 | −1.19% |
| cross sector, held 20 days | 4,365 | −0.14 | −1.27% | −0.41 | −3.48% |
| sign by sector | 4,950 | +0.11 | +0.98% | −0.11 | −1.10% |
| sign by sector, screened | 930 | +0.25 | +2.69% | +0.06 | +0.55% |

### The sign is right, and it is the sign of a zero

The first prediction held: traded with the move, the 585 same-sector pairs make money gross, +1.25%
over the five years at a Sharpe of +0.14, and give it back to costs, −0.83% net at −0.08. Held for a
fixed twenty days instead of until the window absorbs the move, the same: +1.07% gross, −1.19% net,
and the cross-sector continuation trade loses gross at every horizon (−0.27%, −0.47%, −1.27% at 5,
10 and 20 days), which is the fourth prediction and it held too. The reading survives being traded.
What it is worth is a quarter of a percent a year before costs.

Then the number that says what the reading is worth per pair. The mean out-of-sample Sharpe of a
same-sector pair is −0.043 reverting, and it is −0.043 mirrored. Its mean *gross* Sharpe is −0.0001.
The −0.056 gap against cross-sector pairs that the last section put at p = 0.002 is not a same-sector
pair losing gross; it is a same-sector pair having no gross edge in either direction, so that the
whole of its net is the cost, while a cross-sector pair has +0.050 of gross to pay the cost with.
Flipping the sign of a zero gives a zero. The book still makes +1.25% gross because the pairs that
lost most reverting were the higher-vol ones (a pair's vol and its gross return correlate at −0.25
inside the 585), and a book is dollar-weighted where a mean of Sharpes is not: the average
same-sector pair lost 1.96% gross reverting at a Sharpe of nothing.

### The mixed book is not better than the plain one

The third prediction — that the sign-by-sector book beats the shipped book by more than 0.10 and
beats the everything book — failed on both counts, narrowly: −0.11 against −0.19 and −0.12. Trading
each pair in the direction its sector says is worth one hundredth of a Sharpe over trading every
pair the same way. The second prediction failed too, and in a way that is worth reading: mirroring
the cross-sector pairs is a bad trade (−0.26 net against −0.09), but the gap is 0.17, not the 0.20
predicted, because the entire gross edge of cross-sector reversion is a Sharpe of +0.09, and
flipping it is a swing of 0.18. There is not 0.20 of edge in this book to lose.

One cell in the table is positive net, the first in this project: the screened sign-by-sector book,
the 811 cross-sector survivors reverting and the 119 same-sector survivors mirrored, at +0.06 and
+0.55%. It is the mirror of the worst cell of the last section's table — the same-sector survivors,
at −0.49 reverting — and the mirror of the worst cell in a table is the best cell in its mirror by
construction. It was not predicted, it is 119 pairs, and it is reported here so that it is not
reported anywhere else as a result.

### Which is the lumpy one

The fifth prediction was structural: if a re-ranking is an event, the continuation book is paid on
a few days and should have the fatter tails, while the reversion book is paid by a small drift. It
failed, inverted. The same-sector continuation book has an excess kurtosis of 4.6 in its gross daily
P&L and its best 5% of days are 29% of its gains; the cross-sector *reverting* book has a kurtosis
of 9.1 and takes 37% of its gains on its best 5% of days. Its best day, 9 April 2025, made +1.33%
gross, which is more than that book made in any calendar year, and its worst, 3 April 2025, lost
−1.03%. Those are the two days of the tariff announcement and the pause, and they are the best and
worst days of the *same-sector mirrored* book with the signs reversed.

That is the finding. The daily gross P&L of the same-sector continuation book has a correlation of
**−0.89** with the cross-sector reverting book's — which is to say the two reverting books, same-
sector and cross-sector, are the same book, 0.89 correlated, and the sector sign only decides which
side of it you hold. A hundred names make one cross-section, every name sits in 99 pairs, and a day
on which the market reverses a factor move reverses most of the 4,950 spreads at once. The reversion
book is lumpy because it is paid on those days. The continuation book is smooth because it is paid
in the median 22 trading days it takes the 60-day window to absorb a move, and that is drift, not
an event. "The re-ranking sticks" was right about the sign and wrong about the shape: what sticks is
not a jump in two names but the slow part of a factor move that the window has not caught up with.

### What this does not fix

The same things as before, plus one. A sign that is right by a quarter of a percent a year is a
reading, not a trade, and the one positive cell is selection. And the correlation says the sector
was never a property of the pair at all: it is a property of which side of the cross-section's
reversal days a book of these 100 names ends up on. ~~The direct test of that is a book that is
hedged against the first principal component of the 4,950 spreads, where the sector sign should be
worth nothing — or a book that only trades the days the factor is quiet, where it should be worth
whatever the pair-level re-ranking actually is.~~ (Both run in the next section. The sign is worth
nothing hedged, but not because of the factor: the two books hold the same names.)

## Hedging the factor out, and finding the factor was never the point

The last section ended on a correlation of −0.89 between the same-sector continuation book and
the cross-sector reverting book, and read it as the cross-section's reversal days: a hundred names
make one factor, and the sector only picks which side of that factor's reversals a book is on. The
direct test is to take the factor out. `factor_study.py` fits the first principal component of the
hundred names' daily returns on the trailing 250 days ending the day before, refits it monthly, and
reads every name's loading on it over the same window, so nothing in the fit has seen the day it is
applied to (the first year runs into the formation tape, so the hedge is on from the first day of
2021). The component is scaled to a basket — loadings sum to one — so a loading is a notional. Each
pair's P&L is then its spread return less its net loading times the basket's return, with the hedge
charged 5bps a side on changes in its notional like any other leg. The positions are the shipped
ones; the z-score is still read on the raw spread, so the only thing that changes is what the trade
is paid in. Two more views: the shipped positions traded *only in a quiet regime* (the factor's
trailing 20-day vol under its trailing-year median, known the day before — on 54% of days), and the
raw book's gross P&L *attributed* to quintiles of the factor's move that day. Six predictions were
written before the run and two failed, and the two that failed are the section.

| book | pairs | raw gross Sh | raw net Sh | hedged gross Sh | hedged net Sh | quiet gross Sh | quiet net Sh |
|---|---|---|---|---|---|---|---|
| everything, reverting | 4,950 | +0.07 | −0.12 | +0.14 | −0.14 | −0.45 | −0.74 |
| screened, reverting (shipped) | 930 | +0.01 | −0.19 | +0.16 | −0.13 | −0.15 | −0.45 |
| cross sector, reverting | 4,365 | +0.09 | −0.09 | +0.17 | −0.10 | −0.41 | −0.69 |
| same sector, reverting | 585 | −0.14 | −0.37 | −0.17 | −0.47 | −0.78 | −1.09 |
| same sector, mirrored | 585 | +0.14 | −0.08 | +0.17 | −0.13 | +0.78 | +0.46 |
| sign by sector | 4,950 | +0.11 | −0.11 | +0.21 | −0.13 | −0.35 | −0.70 |
| sign by sector, screened | 930 | +0.25 | +0.06 | +0.39 | +0.09 | −0.11 | −0.42 |

### The hedge takes the tails and leaves the correlation

The component explains 34% of the trailing-year variance on average and the hedge removes 35% of the
everything-book's daily variance, which is the hedge doing its job. The cross-sector reverting
book's gross daily P&L goes from an excess kurtosis of 9.1 to 3.3; 3 and 9 April 2025 stop being its
worst and best days (the worst is now 6 November 2024, the election, at −0.53%, the best 4 April
2025 at +0.83% — still the tariff week, half the size); and the gross Sharpe of every reverting book
goes *up*, +0.09 to +0.17 cross-sector, because the net loading the book carried — 0.24 of notional
per pair on average, short the high-loading names after a rally — was losing money. The fourth
prediction, that the hedged gross would land between 0 and +0.20 and the hedge's tickets would
cost more than that, held: −0.10 net against −0.09. The second failed on one of three counts: the
best 5% of days are still 34% of the gains, not under 30%, because the days that are left are
still the days the cross-section reverses, only without the market in them.

And the first prediction failed by the whole of its range. The same-sector continuation book and
the cross-sector reverting book were −0.89 correlated raw. Hedged, they are **−0.87**. Taking out
the component that explains a third of the cross-section's variance moves the number the last
section was built on by two hundredths.

### What the two books actually hold

So the thing the two books share is not the factor. It is the names. A book of pairs is, name by
name, a net position: each pair puts +½ on one leg and −½ on the other, and a name in 99 pairs is
held 99 times. Written out that way, the cross-sector reverting book's weights and the same-sector
reverting book's weights correlate at **+0.76 across the hundred names on an average day, and are
positively correlated on every one of the 1,254 days**. The cross-sector book's weight on a name
correlates at −0.73 with that name's trailing 60-day return. It is a reversal portfolio: short what
went up over the z-score window, long what went down, in every name at once. A long-the-worst-ten,
short-the-best-ten 60-day reversal portfolio with no pairs in it at all correlates at +0.86 with the
cross-sector reverting book and +0.79 with the same-sector one, and has a Sharpe of −0.12 over the
five years.

That is why the sector sign could never be worth anything, and why hedging the market out of it
could not change that. Reverting 4,365 pairs and reverting 585 pairs are the same trade, the
60-day cross-sectional reversal of the S&P 100, held at two sizes; mirroring one of them is holding
the trade at +1 and −0.13 at once. The −0.89 was never two books reacting to a factor's reversal
days. It was one portfolio and a fraction of its own short. The third prediction — that the sector
sign is worth nothing hedged — held, at a hundredth of a Sharpe, for that reason and not for the
reason it was written down.

### The loud days are the trade

The sixth prediction held and says the same thing from the other side. The raw everything-book's
gross P&L, split by quintile of the factor's absolute move that day: +0.45% and +0.50% in the two
quietest fifths, **−2.22% and −2.59% in the middle two, +4.61% in the loudest fifth**, against a
total of +0.62%. The book earns on the days the factor is quiet enough to leave the names to each
other, loses on the ordinary days a trend is running, and makes it all back and more on the days the
trend reverses. Traded only in the ex-ante quiet regime, it is out on exactly those days, and the
everything-book goes from +0.07 gross to −0.45. The one cell that improves is the same-sector
mirrored book in the quiet regime, +0.78 gross and **+0.46 net** on 54% of days — and it is the
mirror of the same-sector reverting book's worst cell, −1.09, which is the same thing that made the
screened sign-by-sector cell look good in the last section. A regime filter picks the half of the
tape where continuation beats reversion, and then the sign that was worth nothing is worth a lot,
in both directions.

### What this does not fix

The reading the project has carried for three sections — that something happens between two
competitors after a two-sigma move — has now been tested with the factor hedged out and with the
loud days removed, and what is left is a cross-sectional reversal portfolio and a sector sign that
chooses a fraction of it. A pairs trade on a full cross-section with a shared window is not 4,950
spreads; it is one portfolio. ~~Testing a pair-level mechanism needs a pair-level book: pairs that
share no names, or a spread hedged against the *rest of the book* rather than against the market,
so that what is traded is actually the residual between two names.~~ (The next section runs the
first of those, 200 times over. Fifty pairs that share no names hold half the reversal tilt and
carry 85% of the correlation with the reversal portfolio: the residual is there and it is small.)

## Fifty pairs that share no names, drawn two hundred times

The last section ended on the names. A name in 99 pairs is held 99 times, its partners average
out, and what is left is the name's own move against its own 60-day window, in every name at
once: a book of all 4,950 pairs is a cross-sectional reversal portfolio, and the sector reading was
only ever tested on two sizes of it. So `disjoint_study.py` takes the partners away. A draw is a
perfect matching of the hundred names — 50 pairs, every name in exactly one of them — and its book
is the equal-weight book of those 50 under the shipped rules (60-day z-score, enter at 2, exit at
0.5, 5bps a side). A draw is repeated 200 times with a fresh matching, so the answer is a
distribution and not a number, and there are four kinds: *random* (sectors ignored; about six of
the fifty land in the same sector by chance), *cross* (a random matching with no same-sector pair,
by rejection, so it is uniform over the matchings that qualify), *same* (a random matching inside
each sector — 47 pairs on 94 names, since Materials has one name and five sectors have an odd
count), and *overlap* (50 pairs drawn from the 4,950 with no constraint, as the control for whether
it is the overlap that matters or just the count). Every pair's daily P&L is computed once and a
draw is a column selection, so the whole run is about a minute; 200 draws is where the 5th and 95th
percentiles stopped moving. The first thing to know about the random draws is a symmetry: every
pair sits in a uniform random matching with probability 1/99, so the mean of their returns is the
full book's return in expectation, and whatever differs is the vol and the holdings. Seven
predictions were written before the run (they are in the script's docstring) and two failed.

| book | pairs | gross Sharpe | net Sharpe | gross return | daily vol | kurtosis | corr with reversal | weight tilt |
|---|---|---|---|---|---|---|---|---|
| everything, reverting | 4,950 | +0.07 | −0.12 | +0.62% | 0.145% | 8.7 | +0.87 | −0.73 |
| cross sector, reverting | 4,365 | +0.09 | −0.09 | +0.89% | 0.151% | 9.1 | +0.86 | −0.73 |
| same sector, reverting | 585 | −0.14 | −0.37 | −1.40% | 0.116% | 4.6 | +0.79 | −0.60 |
| same sector, mirrored | 585 | +0.14 | −0.08 | +1.25% | 0.116% | 4.6 | −0.79 | +0.60 |
| random, disjoint (mean of 200) | 50 | +0.06 (−0.31 to +0.48) | −0.10 (−0.48 to +0.31) | +0.64% | 0.170% | 6.9 | +0.74 | −0.40 |
| cross sector, disjoint | 50 | +0.09 (−0.24 to +0.41) | −0.07 (−0.38 to +0.25) | +0.99% | 0.174% | 6.7 | +0.75 | −0.41 |
| same sector, disjoint, reverting | 47 | −0.05 (−0.44 to +0.33) | −0.24 (−0.63 to +0.13) | −0.64% | 0.138% | 3.3 | +0.65 | −0.36 |
| same sector, disjoint, mirrored | 47 | +0.05 (−0.33 to +0.44) | −0.14 (−0.53 to +0.26) | +0.48% | 0.138% | 3.3 | −0.65 | +0.36 |
| 50 pairs, overlap allowed | 50 | +0.05 (−0.34 to +0.44) | −0.10 (−0.47 to +0.31) | +0.48% | 0.180% | 6.3 | +0.70 | −0.36 |

The parentheses are the 5th and 95th percentiles across draws. *Corr with reversal* is the book's
gross daily P&L against the long-worst-ten short-best-ten 60-day portfolio of the last section;
*weight tilt* is the correlation, across names on an average day, of the book's weight on a name
with that name's trailing 60-day return.

### Fifty pairs cost almost nothing in vol, and the draws disagree about everything

The first two predictions held. The random draws average +0.64% gross against the full book's
+0.62%, which is the symmetry, at a gross Sharpe of +0.06 against +0.07 and a net of −0.10 against
−0.12: the same money on a bigger vol, with the same tickets. The number to read is the vol. A
book of 50 pairs on 100 names has a daily vol of 0.170%; the book of 4,950 pairs has 0.145%.
**Adding 4,900 pairs to the book removes 15% of its vol.** Pairs are not independent bets to be
diversified across; the vol of a pairs book on one cross-section is the cross-section's reversal
days, and 50 pairs with one partner each carry nearly all of it. And the draws disagree: the 5th to
95th percentile of gross Sharpe across random matchings runs from −0.31 to +0.48, a range of 0.79,
with a standard deviation of 0.24 across draws, and 35% of them are positive net. The full book's
+0.07 is one number from the middle of that. Any 50-pair book this project could have shipped is
a draw from a distribution several times wider than anything the sector, the screen or the hedge
has moved it by.

### Half the tilt, most of the correlation

The third prediction failed, and the way it failed is the section. With one partner, the partner's
move counts as much as the name's own, so the holdings should be half as much a reversal portfolio,
and they are: the weight tilt goes from −0.73 to −0.40, inside the −0.35 to −0.60 that was
predicted. The P&L does not follow. The correlation of a disjoint book's daily P&L with the
reversal portfolio is +0.74, not the +0.25 to +0.55 predicted, against +0.87 for the full book. The
holdings are half as reversal-like and the returns are six-sevenths as reversal-like, and the vol
says why: a book's P&L is dominated by the days the cross-section moves most, 9 April 2025 is the
best day in 86% of random draws and 3 April 2025 the worst in 68%, and on a day when the
cross-section reverses its 60-day move, a book with half a reversal tilt moves with the reversal
portfolio nearly as well as a book with the whole of it, because that day's return is almost
entirely that reversal. The pair-level residual that a disjoint book was meant to isolate is there
— the tilt is lower — but it is small, and the loud days are not. The seventh prediction held and
agrees: 50 pairs drawn with overlap allowed correlate at +0.70 with the reversal portfolio, within
0.04 of the disjoint 50. It is the number of partners that decides how much of a reversal
portfolio the holdings are, and it is the days that decide how much of one the P&L is.

The fourth prediction failed the same way. The same-sector continuation book and the cross-sector
reverting book, now drawn independently with every name in one pair of each, hold names at +0.26
instead of +0.76 — written out as weights, the two reverting books now share a third of what
they shared. Their daily P&L still correlates at **−0.63** (−0.70 to −0.55 across draws), not the
−0.50 to −0.20 predicted, against −0.89 for the full books. The last section said the two books
moved together because they held the same names. They did, and taking two-thirds of that away
takes away a third of the correlation. What is left is not names and not the market factor, which
the last section hedged out to no effect; it is that any book tilted toward the cross-section's
60-day reversal, in any names, is paid or charged on the same few days, and the sector sign only
chooses which.

### The sector reading, on the book it was meant for

The fifth and sixth predictions held. Same-sector disjoint books reverting have the lower gross
Sharpe in 68% of paired draws, −0.05 against +0.09, a mean gap of 0.13 (the per-pair means were
−0.0001 against +0.050, and a book is dollar-weighted where a mean of Sharpes is not, as before).
Mirrored, the 47 same-sector pairs make +0.48% gross and −1.6% net over five years, +0.05 and
−0.14, positive net in 29% of draws against 43% for the cross-sector reverting book. The reading
survives on a pair-level book, in the direction it always had, and it is worth what it was always
worth: a gap of 0.13 of gross Sharpe whose draw-to-draw standard deviation is 0.29.
Kurtosis comes down from 8.7 to 6.9 on the random draws and the April days keep their places,
which is the sixth prediction and the same mechanism as the third.

### What this does not model

A spread hedged against the rest of the book, the other half of what the last section asked for,
~~is not run; the result here says what it would find, since the thing the books share is the
reversal days and not the names, but it is a claim and not a measurement.~~ Run in the next
section: the hedge is a scalar of 0.4 on the book, and the correlation moves by 0.03. The matchings are
uniform, so a same-sector draw holds Financials at 9 pairs and Utilities at 1, and a sector with an
odd count drops a different name each draw. 200 draws put the standard error on the means at
about 0.02 of Sharpe, which is enough for the ranges above and not enough to rank anything inside
them. And nothing here changes what a pair is: the question from the start of this project was
whether two names tied by a cointegration test, or by a sector, revert to each other, and the
answer across seven sections is that on this universe with this window the thing that reverts is
the cross-section, a 50-pair book holds most of that and the rest is a reading, not a trade.

## Hedge every spread against the rest of its book, and find the hedge is a scalar

Reproduce with: `python -m sleeves.statarb.book_hedge_study` (reads the scan and the universe
tape from `results/` and `data/`; every pair's P&L is computed once, a draw is a column selection,
about a minute). Output: `results/book_hedge_study.json`.

The last section closed on two things it had not run. The factor section hedged every spread
against the market's first principal component and found the two books' correlation did not move;
the natural rejoinder was that the right hedge for a pair is not the market but the rest of its own
book, which is what "the books share the days" means if it means anything. And the same-sector
matching was uniform, which put Financials in 9 of its 47 pairs and Utilities in 1, so the 0.13 of
gross Sharpe the sector sign was worth might have been one sector's. Both are run here on the same
cache: 200 random matchings of the hundred names, 50 pairs each, under the shipped rules and 5 bps
a side, plus 200 cross-sector matchings.

The hedge. For every pair in a draw, its gross daily P&L is regressed on the equal-weight gross P&L
of the other 49 over the trailing 250 days ending the day before, refit monthly, and what is traded
is the residual. The hedge is a position in the other 49 pairs — beta/49 of each — so it pays 5 bps
on its own changes like any other leg. It is on from the first day with 250 traded days behind it,
28 March 2022, and raw and hedged are read on those 944 days, which is why the raw numbers below
differ from the last section's (gross Sharpe +0.17 on these days against +0.06 on the whole span).
One piece of algebra was written down before the run, because it decides what the hedge can do.
With R_i the mean of the other 49 and S the sum of all 50, R_i = (S − G_i)/49, so

    Σ_i β_i R_i = β̄ S − Σ_i (β_i − β̄) G_i / 49,

and the hedged book is (1 − β̄) times the raw book less a term that is a fiftieth of a sum weighted
by each beta's distance from the mean. Unless the betas spread very wide, hedging every pair against
the rest of the book is multiplying the book by a number. So three arms: the hedge as described, the
same at a 120-day window, and a *shared* arm where every pair is hedged at the day's cross-sectional
mean beta, which is the scalar on its own.

Seven predictions, written first. A pair's beta on the rest of its book averages 0.40–0.80 with a
cross-sectional std over 0.20 (for 50 pairs at a common pairwise correlation ρ, β = 49ρ/(1+48ρ)).
Hedged, the correlation with the 60-day reversal portfolio stays within 0.10 of raw. The hedged
gross Sharpe stays within 0.10 of raw and the net falls by at least 0.20, because the hedge pays
β̄ of the book's tickets again on a book (1 − β̄) the size. 9 April 2025 is still the best day and
3 April the worst in over half the hedged draws. The shared arm correlates above +0.99 with the
hedge in every draw and (1 − β̄) × raw explains over 95% of the hedged variance. Capping every
sector at four pairs moves the same-minus-cross gap by under 0.05 and leaves same lower in 55–75%
of paired draws. Dropping the Financials pairs moves the gap by under 0.05. Six held; the cap
failed.

### The hedge is 0.4 times the book, and it costs more than it leaves

```
                                  raw           hedged (250d)    shared beta     hedged (120d)
   random draws, 944 days
   daily vol                    0.175%           0.073%           0.072%          0.078%
   gross return (span)          +1.64%           +0.79%           +0.78%          -0.20%
   net return (span)            -0.02%           -2.16%           -1.88%          -3.87%
   gross Sharpe (mean)          +0.17            +0.18            +0.18           -0.04
   net Sharpe (mean)            +0.01            -0.50            -0.45           -0.75
   corr with reversal decile    +0.75            +0.72            +0.72           +0.71
   best day = 9 Apr 2025         86%              94%              93%             68%
   worst day = 3 Apr 2025        68%              54%              51%             30%
   excess kurtosis               7.2              8.7              8.6             6.4
```

The mean beta is 0.60 (p05–p95 across draws 0.51–0.67) and the common-correlation formula gives
0.58 from a measured pairwise correlation of 0.028 — the first prediction held, and so did the
closed form, which says the loading is not a property of any pair but of fifty pairs on one
cross-section. The cross-sectional std of the betas is 0.81, four times the 0.20 floor, so the
distance term in the algebra is not small by the betas' standard; it is small because it is
divided by 49. The shared arm correlates at +0.9994 with the per-pair hedge (min 0.9991 across
draws) and (1 − β̄) × raw explains 99.8% of the hedged variance. Hedging every spread against the
rest of its book is multiplying the book by 0.4, refit monthly (β̄ by year: 0.67, 0.61, 0.49, 0.65).

Which is why the correlation did not move: +0.75 to +0.72, and the April days are *more* dominant
hedged, not less — 9 April is the best day in 94% of draws against 86%, kurtosis 8.7 against 7.2.
A scalar on the book cannot change what the book correlates with; what the hedge took out is the
component of each pair that is *not* in the rest of the book, and that is the quiet part. The vol
falls by 58%, the gross return falls by 52%, the gross Sharpe is unchanged to the second decimal,
and the net Sharpe goes from +0.01 to −0.50 because the hedge's own tickets cost 1.33% over the
span against 1.65% for the pairs themselves — β̄ of the book's turnover again, as predicted, on a
book 0.4 the size. The 120-day window is the same thing with a noisier beta (dispersion 0.97, β̄
from 0.24 to 0.82 across days) and loses the gross too.

### The cap moved the gap, and Financials was not the reason

```
                                   same-sector     cross-sector     gap (same − cross)    same lower
   uniform matching (47 / 50)         -0.05           +0.09              -0.13                68%
   capped at 4 per sector (31 / 31)   -0.06           +0.02              -0.08                57%
   uniform, Financials pairs out (38)  -0.07           +0.12 (subset)     -0.16                72%
```

A stratification by share of names changes nothing — in a uniform matching each sector already
gives floor(n/2) pairs, so Financials' 9 of 47 *is* its 18 of 100 names. What changes something is
a cap: every sector with eight or more names gives four pairs, the three small ones what they have,
31 pairs on 62 names, and the paired cross draw is a matching of the same 62 names with no
same-sector pair. The gap goes from −0.13 to −0.08 and same-lower from 68% to 57% of paired draws,
outside the 0.05 predicted — but the same-sector book barely moved (−0.05 to −0.06). It was the
cross book that fell, +0.09 to +0.02, because 31 pairs on 62 names is a noisier book than 50 on
100 (std of gross Sharpe across draws 0.25 against 0.20) and because the names the cap leaves out
are the big sectors' — Financials, Tech, Health Care — whose cross-sector pairs were the best ones
(a cross pair with a Financials leg has a mean Sharpe of +0.10, without one +0.02). Dropping the
Financials pairs from the uniform same-sector draw moves the gap the other way, to −0.16 (72%): the
same-sector book is worse without Financials, not better. The sector reading is not one sector's.
It is also, as the last section said, 0.1 of Sharpe on a spread of ±0.4 across equally valid
books, and nothing here makes it bigger.

### What this does not model

The hedge is contemporaneous and linear, and a scalar refit monthly is the only shape a book-mean
hedge can take; a hedge that could tell the loud days from the quiet ones — the cross-section's own
reversal, as a factor built from the hundred names' 60-day returns rather than from the book — is
the version that might move the correlation, and it is the factor section's hedge with the
right factor. The cap was one cap; a sweep from 2 to 9 pairs per sector would say whether the
cross book's fall is the names or the count. And the span is the 944 days a 250-day window
leaves, which holds April 2025 and not the quiet half of 2021; the last section's numbers are on
the whole span and the two are not to be read against each other.

## Hedge every spread against the cross-section's own reversal, and find the loud days go and the tickets do not

Reproduce with: `python -m sleeves.statarb.reversal_hedge_study` (reads the scan and the universe
tape from `results/` and `data/`; every pair's P&L is computed once, a draw is a column selection,
about 75 seconds). Output: `results/reversal_hedge_study.json`.

The last section closed on two things it had not run. The book hedge was a scalar, and a scalar
on the book cannot change what the book correlates with, so the hedge that might was named and
not run: the cross-section's own 60-day reversal, as a factor built from the hundred names and not
from the book, which is the factor section's hedge with the right factor. And the sector cap was
one cap, four pairs a sector, which moved the same-minus-cross gap from −0.13 to −0.08 by making
the cross book worse; a sweep from 2 to 9 would say whether that was the names or the count. Both
run here on the same cache and in the disjoint study's random sequence, so the raw arm is the last
section's raw arm to the digit (gross Sharpe +0.169726 on the 944 days from 28 March 2022, both
here and in `book_hedge_study.json`), which is the check on the harness.

The hedge. The factor is the long-worst-ten short-best-ten 60-day portfolio every section since
the factor one has read the books against, written out as name weights: +1/10 on ten names and
−1/10 on ten, known the day before, rebuilt daily, which the weights say is a turnover of 0.50 of
notional a day. For every pair in a draw, its gross P&L is regressed on that portfolio's return
over the trailing 250 days ending the day before, refit monthly, and what is traded is the
residual; the hedge is a position of −β in the portfolio and pays 5 bps on its own changes, most
of which are the portfolio's. One identity before the run, the mirror of the last section's: with
one regressor, the mean of fifty residuals is the book less the mean beta times the factor, so the
per-pair hedge and a hedge on the book at β̄ have the same gross P&L and differ only in tickets.
A *netted* arm is that second hedge, the fifty positions in the one portfolio netted before they
are charged.

Seven predictions, written first. The mean beta is between 0.05 and 0.12 (the book's +0.75 on a
vol of 0.175% against the portfolio's 1.62% implies 0.08) with a cross-sectional std above 0.05.
Hedged, the correlation with the reversal portfolio is within 0.20 of zero. The vol falls by 25–45%
(√(1 − 0.75²) = 0.66). 9 April 2025 is the best day and 3 April the worst in fewer than half the
hedged draws. The gross Sharpe stays within 0.10 of raw, the net falls by at least 0.20, and the
hedge's tickets exceed the book's own. The gap is negative at every cap from 2 to 9 with same lower
in more than half of paired draws at every cap, and the cap-9 gap is within 0.03 of the uniform
−0.134. The cross book on the capped names rises with the cap (Spearman above 0.7) and sits below
the cross book on as many random names at every cap from 2 to 6. Six held; the sixth failed, at
cap 2.

### The hedge is 0.08 of the reversal portfolio, and this time it is the factor

```
                                  raw          book-hedged     reversal-hedged    netted
   random draws, 944 days                      (last section)
   daily vol                    0.175%           0.073%           0.117%          0.117%
   gross return (span)          +1.64%           +0.79%           +1.40%          +1.40%
   net return (span)            -0.02%           -2.16%           -2.46%          -2.11%
   gross Sharpe (mean)          +0.17            +0.18            +0.21           +0.21
   net Sharpe (mean)            +0.01            -0.50            -0.35           -0.30
   corr with reversal decile    +0.75            +0.72            +0.02           +0.02
   best day = 9 Apr 2025         86%              94%               0%              0%
   worst day = 3 Apr 2025        68%              54%              22%             22%
   excess kurtosis               7.2              8.7              1.9             1.9
   best 5% of days' share        33%              35%              29%             29%
   hedge tickets (span)           -               1.33%            2.23%           1.88%
```

The mean beta is 0.079 (p05–p95 across draws 0.065–0.093), the ex post beta of the book on the
factor over the same days is 0.081, and the back-of-envelope said 0.08: the first prediction held
and so did the arithmetic. The betas are noisy where the last section's were wide — the
cross-sectional std is 0.104, larger than the mean, and 16% of pair-days carry a negative beta,
since a pair that is flat on 53% of its days gives 250 days of regression about 120 days of signal
— but β̄ is steady: 0.076, 0.080, 0.073 and 0.088 by year, never outside 0.062–0.098 on any day.
And it works. The correlation with the reversal portfolio goes from +0.75 to +0.02 (−0.05 to +0.09
across draws), the vol falls by a third, which is the 0.75² of the variance the factor explained,
and the gross Sharpe rises from +0.17 to +0.21 because the portfolio's own Sharpe on these 944
days is +0.04: the hedge takes out 0.08 of a trade that made nothing and leaves the return on
two-thirds of the vol. The cross-sector draws say the same at every line (β 0.081, correlation
+0.75 to +0.02, gross +0.19 to +0.24, net +0.04 to −0.32).

The net is the fourth line of the fifth prediction, and it held for the reason given: the deciles
rebalance daily, so a position of 0.08 in them trades 0.04 of notional a day, and over the span
the hedge's tickets come to 2.23% against the book's own 1.65% — the hedge costs more to hold than
the thing it hedges. Netting the fifty positions into one before charging them takes that to 1.88%
(the per-pair betas of mixed sign hedge each other and pay twice for it), and the net Sharpe from
−0.35 to −0.30, still 0.31 under the raw. The book hedge paid 1.33% to multiply the book by 0.4;
this pays 1.9–2.2% to take the factor out, and the two are not alternatives: one removes the quiet
part of each pair and the other the loud part of the book.

### The loud days are spread, not gone

The fourth prediction held by more than it asked. 9 April 2025 was the best day in 86% of raw
draws and 94% of book-hedged ones; it is the best day in none of the reversal-hedged draws. 3 April
goes from the worst in 68% to the worst in 22%. Kurtosis goes from 7.2 to 1.9, under the 3.3 the
factor hedge got to on the full book, and the best 5% of days hold 29% of the gains instead of
33%. What replaces April is not one day: 10 November 2022 is the best day in 24% of hedged draws
(it was already second, in 13%, raw), 31 July 2024 and 10 September 2025 in 10% each; the worst is
3 April in 22%, 30 July 2024 in 16%, 12 May 2025 in 8%. These are the days the cross-section
moved most and a beta of 0.08 did not quite cover: ex post, the book's beta on the factor's loudest
5% of days is 0.090 against 0.074 on the rest, the hedged book still correlates at +0.22 with the
factor on those days, and they hold 15% of its squared P&L against 35% of the raw's and the 5%
that an even spread would give. So the residual is not the pair-level trade with the cross-section
removed; it is the cross-section's reversal on the days the trailing beta understates it, in
smaller pieces. The draws disagree about it more than they did about the raw: the 5th–95th
percentile range of gross Sharpe across random draws is −0.55 to +0.98 hedged against −0.33 to
+0.67 raw, since what fifty pairs shared is out and what is left is the fifty pairs.

### The cap curve: the cross book is the names, the same book is three pairs

| cap | pairs | names | same | cross, on the names | cross, on as many names | gap | same lower | same, big sectors only | gap |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 17 | 34 | +0.05 | −0.03 | +0.07 | +0.08 | 41% | −0.14 (14) | −0.11 (61%) |
| 3 | 24 | 48 | −0.02 | +0.02 | +0.12 | −0.05 | 56% | −0.17 (21) | −0.20 (72%) |
| 4 | 31 | 62 | −0.06 | +0.01 | +0.11 | −0.08 | 60% | −0.19 (28) | −0.20 (73%) |
| 5 | 37 | 74 | −0.05 | +0.07 | +0.08 | −0.12 | 62% | −0.16 (34) | −0.23 (76%) |
| 6 | 41 | 82 | −0.05 | +0.06 | +0.09 | −0.11 | 62% | −0.15 (38) | −0.22 (72%) |
| 7 | 44 | 88 | −0.07 | +0.06 | +0.08 | −0.12 | 64% | −0.16 (41) | −0.22 (75%) |
| 8 | 46 | 92 | −0.07 | +0.08 | +0.07 | −0.15 | 67% | −0.16 (43) | −0.24 (77%) |
| 9 | 47 | 94 | −0.07 | +0.09 | +0.10 | −0.16 | 72% | −0.16 (44) | −0.25 (79%) |

Gross Sharpe, mean of 200 draws on the whole span; the eight caps of a draw share its within-sector
permutation, so cap c+1's book is cap c's with one more pair in every sector that has one to give.
Cap 9 is the uniform matching (−0.16 here against −0.134 in the last section, a different random
stream and 0.7 of a standard error apart) and cap 4 is the last section's 31 pairs (−0.08, 60%,
against −0.083, 57%). The curve is monotone: −0.05 at 3, −0.08 at 4, −0.12 at 5, −0.16 at 9, and the
share of paired draws with same lower runs 56% to 72%. Then at cap 2 the gap is +0.08 and same is
lower in 41% of draws, which is the sixth prediction failing, and the two columns say what each
side did.

The cross side is the seventh prediction, which held: the cross book on the capped names goes from
−0.03 at cap 2 to +0.09 at cap 9 (Spearman +0.88 against the cap), while the cross book on as
many names drawn at random sits at +0.07 to +0.12 at every cap, with no trend. A cross book of 17
pairs on 34 random names is within 0.03 of one of 47 on 94. A cross book on the 34 names a cap of 2
leaves — two pairs' worth of every big sector, all of every small one — is 0.11 worse, and the
difference is gone by cap 5, when the capped names are three-quarters of the universe. The fall
the last section saw was the names, not the count, and it was 0.09 of Sharpe at cap 4 where it
said 0.10.

The same side is three pairs. A cap cannot touch a sector with fewer than four names, so Energy,
Utilities and Real Estate give one pair each at every cap, and those three pairs are 18% of a
cap-2 book and 6% of a uniform one. Real Estate's one pair, AMT–SPG, has a gross Sharpe of +0.78
on the whole span, in every same-sector draw there is; the three Energy pairs make +0.35 as a book
(COP–CVX +0.38, COP–XOM +0.34, CVX–XOM −0.04); Utilities' three make −0.02. Take the three small
sectors out and the same-sector book is −0.14 to −0.19 at every cap, with no trend, and the gap
against the same cross book is −0.11 at cap 2 and −0.20 to −0.25 at every cap above it, same lower
in 61–79% of draws. The same-sector book of the big eight sectors is a worse book than the uniform
one shows, and it is the same book at every cap; what the uniform −0.07 is reporting is 44 pairs at
−0.16 and three at the top of the scan. The last section said the reading was not one sector's,
and it is not: it is every big sector's, lifted by a pair of towers and two oil majors.

### What this does not model

The hedge is on whether or not the pair is, since a regression beta does not know the pair is flat;
~~a hedge that is on only while the pair holds a position would pay fewer tickets and hedge the same
days, and it is not run.~~ (Run in the next section: at the regression beta it pays 59% of the tickets
and is half a hedge, since that beta is the on-day loading times the share of days on; sized on the
days it is on it pays 113% of them and takes two thirds of the gross, because what a pair earns while
it is on is the reversal.) The beta is one number per pair; the loud-day beta of 0.090 against 0.074
says the loading is bigger when the factor is, and a hedge that scales with the factor's own
trailing vol would be the next thing to try before giving up on the net. Nothing here changes what
the net is: the raw book was +0.01 net, every hedge this project has run has made it worse, and the
cheapest of them, netted, pays 1.9% over the span to take the book from +0.75 correlated with a
reversal portfolio to +0.02 — which is the first time a hedge has done what it was for, and it is
still a book that does not pay for its own tickets. The cap sweep is on the whole span and the
hedge on the 944 days, as before, and the two are not to be read against each other.

## Turn the hedge on only while the pair is, and find a hedge sized on the days it is on takes the pair's return with it

Reproduce with: `python -m sleeves.statarb.position_hedge_study` (reads the scan and the universe
tape from `results/` and `data/`; every pair's P&L is computed once, a draw is a column selection,
about three minutes). Output: `results/position_hedge_study.json`.

The last section's hedge did what it was for and did not pay for itself: the correlation with the
reversal portfolio went from +0.75 to +0.02 and the net from +0.01 to −0.35, because a position of
0.08 in a portfolio that turns over half its notional a day costs 2.23% over the span to hold,
against the book's own 1.65%. It closed on two things it had not run. The hedge is on whether or
not the pair is — a regression beta does not know the pair is flat, and a pair here is flat on 52%
of its days — so a hedge that is on only while the pair holds a position was named as the one that
would pay fewer tickets. And the beta is one number per pair while the book's loading on the
factor's loudest 5% of days is 0.090 against 0.074 on the rest, so a beta that scales with the
factor's trailing vol was named as the thing to try before giving up on the net. Both run here in
the disjoint study's random sequence on the same cache, and the raw and always-on arms are the last
section's to the digit on every column (gross +0.169726 and +0.206333, net −0.351968 on the 944
days from 28 March 2022, both here and in `reversal_hedge_study.json`), which is the check on the
harness before anything new is read.

The gate is the pair's own overnight position: a pair's P&L on day t comes from `lagged[t]`, and the
hedge is a position of −β in the reversal portfolio on the days that is non-zero and nothing on the
days it is not, paying 5 bps on its own changes as before, which now include going on at every
entry and off at every exit — 16.5 entries a pair over the span. There are two betas to gate, and
an identity says how they differ. The last section's beta is read on 250 days of which about half
are zeros, and cov(g, f) is a sum over the days the pair is on, so the regression beta is the beta
fit on the on-days alone times the share of days on, up to the ratio of the factor's variance on
those days to its variance on all of them. `conditional_betas` fits the on-day beta inside the same
250-day window, refit monthly, and the gate runs at both: at the regression beta, which the
identity says is half a hedge, and at the conditional one. The scale is the factor's trailing
21-day vol over its trailing 250-day vol, known the day before, multiplying every beta; it runs on
the always-on hedge, so that arm is the last section's with one dial added, and on the gated
conditional hedge, so the two ideas are seen together.

Seven predictions, written first. The identity holds within 10% summed over every pair-fit and the
conditional beta is 0.14–0.20. The gate at the regression beta leaves a correlation of +0.30 to
+0.55 with the portfolio and the gate at the conditional beta puts it back within 0.10 of zero. The
conditional gate's vol is under the always-on's by less than 10%. The regression-beta gate pays
40–65% of the always-on tickets and the conditional gate 80–120%. The regression-beta gate's net
Sharpe sits between the raw and the always-on, and the conditional gate's is within 0.10 of the
always-on. The vol-scaled hedge takes the loud days a flat beta left (their correlation under +0.10
from +0.22, their share of squared P&L under 12% from 15%) at a gross within 0.05 of the always-on
and tickets up by a tenth. 9 April 2025 is the best day in under a tenth of conditional-gated draws
and in over 30% of regression-gated ones. Five held; the fifth failed on its second clause and the
sixth on three of its four, and the two that failed are the section.

### The regression beta is the on-day beta times the share of days on

```
                                      raw       always on   gated, regr.  gated, cond.  vol-scaled  gated, cond., scaled
   random draws, 944 days                    (last section)     beta          beta       always on
   daily vol                         0.175%     0.117%        0.130%        0.113%       0.126%        0.128%
   gross return (span)               +1.64%     +1.40%        +1.10%        +0.60%       -0.03%        -0.80%
   net return (span)                 -0.02%     -2.46%        -1.85%        -3.51%       -3.97%        -4.97%
   gross Sharpe (mean)               +0.17      +0.21         +0.15         +0.10        +0.01         -0.09
   net Sharpe (mean)                 +0.01      -0.35         -0.24         -0.53        -0.53         -0.66
   corr with reversal decile         +0.75      +0.02         +0.50         +0.07        -0.08         -0.06
   corr, factor's loudest 5% of days +0.92      +0.22         +0.78         +0.22        -0.14         -0.18
   loud days' share of squared P&L    35%        15%           23%           13%          20%           25%
   excess kurtosis                    7.2        1.9           3.2           1.7          3.8          15.7
   best day = 9 Apr 2025              86%         0%           36%            0%           0%            0%
   worst day = 9 Apr 2025              0%         0%            0%            1%          66%           95%
   hedge tickets (span)                -        2.23%         1.32%         2.52%        2.38%         2.65%
```

The identity held and the arithmetic with it: the mean regression beta is 0.079, the mean
conditional beta 0.148 (0.124–0.171 across draws), the share of days on 0.476, and summed over every
pair-fit the regression beta is 1.078 times the share on times the conditional beta (1.042–1.109
across draws). The 8% over unity is the factor's variance on the on-days: its daily vol is 1.90% on
the quarter of days when the most pairs are in and 1.37% on the quarter when the fewest are,
because a pair goes in after a two-sigma move and the days after a two-sigma move are the loud
ones. So a gate at the regression beta is a hedge at half the loading, and the second prediction
held on both clauses: the correlation with the portfolio comes back to +0.50 (from +0.02 always-on
and +0.75 raw), kurtosis to 3.2, the loud days' share of squared P&L to 23%, and 9 April 2025 is
the best day again in 36% of draws (the seventh prediction's second clause). The tickets are 59%
of the always-on's, 1.32%, inside the 40–65% the fourth prediction gave, since the hedge sits on
48% of pair-days and pays its way in and out 16 times a pair on top. And the net is −0.24, between
the raw and the always-on as the fifth prediction said — but it is between them because it is
half a hedge paying half the tickets, and a half of the last section's hedge is not a finding.

Sized on the days it is on, the gate hedges: the correlation is +0.07 (the second prediction's
second clause), the vol 0.113% against the always-on 0.117%, a ratio of 0.965 inside the third
prediction's bound and for its reason — on a flat day the always-on hedge is −β times the factor
against a P&L of zero, and the book's share of pairs on moves with a daily std of 0.09 around 0.47,
so there is little of that noise to remove — and 9 April 2025 is the best day in no draw. The
tickets are 2.52%, 113% of the always-on's and inside the fourth prediction's band: a loading twice
the size held half the days rebalances the same notional, and the 16 entries and exits a pair are
the 0.3% on top. What the prediction did not have is the gross. The gated conditional hedge makes
+0.60% over the span against the always-on's +1.40% and the raw +1.64%, its gross Sharpe is +0.10
against +0.21, and the net Sharpe is −0.53, 0.18 under the always-on and outside the fifth
prediction's 0.10. The reason is in the factor's own ledger. The reversal portfolio made +3.97% on
the 944 days; weighted by the share of pairs on each day it made +7.48%, and on the flat share it
made −3.51%. A pair is on after the cross-section has moved, which is when the reversal pays, so
the factor's return lands on the days the pairs are in and its losses on the days they are out.
The always-on hedge is short 0.079 of all of it, which costs the book 0.079 × 3.97% ≈ 0.31% (the
gross went from 1.64% to 1.40%); it was short a losing trade on the flat days and was paid 0.28%
for it. The conditional gate is short 0.148 of the on-day part only, 0.148 × 7.48% ≈ 1.1%, and the
gross goes from 1.64% to 0.60%. What a pair earns while it is on is two thirds the cross-section's
reversal, and a hedge sized on those days takes two thirds of the gross with it. The last section's
hedge looked cheaper than it was because half of it was on the wrong days.

### The scale arrives the day after the day it was for

The sixth prediction failed on three of its four clauses, in the direction the table shows. The
vol-scaled hedge takes the loud days' correlation from +0.22 to −0.14, through zero and out the
other side, their share of squared P&L from 15% to 20%, kurtosis from 1.9 to 3.8, and the gross
Sharpe from +0.21 to +0.01; its tickets rise 7%, not a tenth, because the scale moves slowly on
most days (0.49 to 1.50 on 90% of them, over 1.5 on 52 days). The loud-day loading the last
section measured was 0.090 against 0.074, a fifth more; the scale asks for more than that whenever
the trailing three weeks have been louder than the year, and in the one episode that decides the
span it asks at the wrong time. The factor fell 8.3% on 3 April 2025 and the 21-day vol read the
day after put the scale at 1.83; on 9 April, the book's best day, the factor rose 13.4% and the
hedge was 1.77 times its size, and on 10 April the scale reached 2.26, after the move it was for.
So 9 April 2025, the best day in 86% of raw draws and in none of the always-on ones, is the worst
day in 66% of the vol-scaled draws, and in 95% of the gated, conditional, scaled ones, whose
kurtosis is 15.7 — the two ideas together are a hedge at a loading of 0.148 × 1.77 on the day
the reversal paid. A trailing vol is a reading of the move that already happened, and the loading
it is meant to track is a property of the move that has not.

### What this does not model

The gated hedge is sized once a month on a 250-day window and is not a different hedge on the day
the pair enters; ~~a hedge that enters at the pair's own entry z-score, bigger for a wider
divergence, would be the version that follows the on-day loading inside the position rather than
across it.~~ (Run in the next section: the on-day loading is 0.16 at every |z|; what a wider
divergence carries is a bigger factor return, not a bigger loading, so a hedge sized at entry is
this one again and a hedge that tracks |z| is worse on both sides.) The on-day ledger above is ex
post: it says the pair's return while on is the cross-section's reversal, which is the disjoint
section's finding on the P&L and not a reason the hedge should be smaller, since a hedge that
leaves the loading in to keep the return is not a hedge. The scale was one window, 21 over 250
days; a scale on the day's own move is not possible without the day, and a scale on 5 days would
arrive sooner and overshoot more. Nothing here moves the net: the raw book was +0.01, every hedge
this project has run has made it worse, and the one that hedges what the pair is actually loaded
with while it is loaded costs 2.5% in tickets and two thirds of the gross.

## Write the on-day ledger pair by pair and size the hedge on the z-score, and find the hedge takes a level and the z-score times the factor

Reproduce with: `python -m sleeves.statarb.entry_hedge_study` (reads the scan and the universe tape
from `results/` and `data/`; every pair's P&L and z-score is computed once, a draw is a column
selection, about three minutes). Output: `results/entry_hedge_study.json`.

The last section's gated hedge, sized on the days the pair is on, hedged — correlation +0.07 with
the reversal portfolio, vol 0.113% against 0.117% — and took two thirds of the gross with it, +1.64%
to +0.60% over the span, because the reversal portfolio made +7.48% weighted by the share of pairs
on and −3.51% on the flat share. It closed on three things it had not run. That ledger was at the
book level; pair by pair, on the days each pair is on, it would say which pairs have any return
left once the reversal is taken out and how much of the gross sits in how few of them. The hedge
was sized once a month on a 250-day window and was not a different hedge on the day the pair
entered, so a hedge that enters at the pair's own entry z-score, bigger for a wider divergence, was
named as the one that would follow the loading inside the position. And the vol scale was one
window, 21 days, and arrived the day after the day it was for; a scale on 5 days would arrive sooner
and overshoot more. All three run here in the disjoint study's random sequence on the same cache,
so the raw, always-on, gated-conditional and 21-day-scaled arms are the last section's to the digit
on every column (gross +0.169726, +0.206333, +0.095507 and +0.005256, net −0.351968 and −0.526605,
tickets 2.5234%, both here and in `position_hedge_study.json`), which is the check on the harness.

The ledger. For every pair in a draw, on the 944 days from 28 March 2022, the gross P&L is split
into the part the gated conditional hedge takes — the trailing on-day beta times the factor, on the
days the pair is on — and the residual, which is what that arm trades, so the fifty ledgers add up
to the arm. Per pair there is a sum of each and a Sharpe of the daily gross and the daily residual
on the same days; the standard error of a Sharpe on 944 days is √(252/944) = 0.52, so two standard
errors is 1.03. The same ledger is written once over all 4,950 pairs so the pairs can be named. The
shapes. A pair's z-score is known the day before its position is, so the hedge on day t can be
shaped by |z[t−1]|: `entry_shape` is |z| on the day the position was taken over the entry threshold
2.0, carried through the position (a pair enters at 2.38 on average, a shape of 1.21), and
`tracked_shape` is |z[t−1]| over 2.0 on every day the pair is on, which shrinks as the spread closes
toward the exit at 0.5 (0.83 on average). Each shape multiplies the factor into a shaped regressor,
the beta is fit on that regressor on the on-days inside the same 250-day window, refit monthly, and
the hedge is minus that beta times the shape times the factor, gated and charged as before. The
pooled on-day loading by |z| bin is the ex post check on whether a wider divergence carries a
bigger loading at all. The scales are the last section's always-on vol-scaled hedge with the
factor's 5-day and 10-day vol over its 250-day vol in place of the 21-day.

Seven predictions, written first. The hedge explains 50–75% of a draw's gross summed over the
on-days, the per-pair residual Sharpe averages within 0.10 of zero, and the share of pairs above
+1.03 is under 10% and within 5 points of the share below −1.03. The top 5 of 50 pairs hold over
40% of the positive gross, the residual's top-5 share is within 10 points of it, and the rank
correlation between gross and residual Sharpe across the fifty is above +0.6. On the whole scan the
same, and the raw top decile keeps under half its Sharpe in the residual. The pooled on-day beta at
|z| > 2.5 is at least 1.5 times the beta at |z| in (0.5, 1.5]. The entry-sized hedge is the gate
again: loading within 10%, correlation within 0.10 of zero, gross Sharpe within 0.05, tickets within
10%. The tracked hedge pays 15% more tickets, has a lower gross Sharpe than the gate's and a loud-day
share of squared P&L under 13%. The 5-day scale is above the 21-day's 1.77 on 9 April 2025, 9 April
is the worst day in at least as many 5-day draws as 21-day ones, the 10-day sits between, and the
5-day arm's gross Sharpe is under the 21-day's +0.01 with a kurtosis over 3.8. Two held, the first
and the fifth. Five failed: the second by 0.2 points on its first clause, the third, fourth, sixth
and seventh on a clause each, and the three clauses that failed are the section.

### The hedge takes a level, not a ranking

```
                                        random draws, 50 pairs, 944 days          whole scan, 4,950 pairs
                                        gross       explained    residual         gross       residual
   sum over the span (book units)      +1.73%       +1.12%       +0.62%          +1.65%       +0.56%
     5th-95th pct across draws      -3.5 / +7.1   +0.1 / +2.2  -4.5 / +5.6
   pairs with a positive sum            56%            -           54%             55%          53%
   top 5 pairs' share of the positive   40%            -           41%
   pairs for half the positive sum      7.5            -           7.2             657          631
   per-pair Sharpe, mean +/- std    +0.08 +/- 0.47     -      +0.05 +/- 0.48   +0.07 +/- 0.47  +0.05 +/- 0.48
   share above +1.03 (2 SE)            2.5%            -           2.4%            2.4%         2.3%
   share below -1.03                    0.9%            -           1.1%            0.9%         1.0%
   Spearman, gross vs residual Sharpe              +0.97                                 +0.98
```

The first prediction held on every clause and the ledger adds up: +1.73% of gross summed over the
on-days is +1.12% the hedge takes and +0.62% it leaves, 64%, the whole scan says 66%, and the +0.60%
the gated arm compounded to in the last section is the residual. What the draws disagree about is
the residual: across 200 draws the explained part runs from +0.08% to +2.22% and the residual from
−4.5% to +5.6%, so the thing fifty random pairs share is the reversal, at 0.15 of a trade that made
+7.48% on the days they were in, and the thing that makes one draw +7% and another −3.5% is the
names. Then the second and third predictions failed, and on the clause that matters. The hedge takes
a level and leaves the ranking where it was: the rank correlation between a pair's gross Sharpe and
its residual Sharpe is +0.97 inside a draw and +0.98 across the scan, the top decile of the scan by
raw Sharpe averages +0.92 raw and +0.90 residual (the prediction had it keeping under half), the
bottom decile −0.74 and −0.77. The explained part is the same 0.15 of the same factor for nearly
every pair — the cross-sectional std of the on-day beta is 0.10 around 0.15, and the factor's sum
over the span is one number — so it shifts every pair's mean by about the same amount and the order
does not move. The concentration does not move either: five pairs hold 40% of the positive gross
and 41% of the positive residual, 7.5 pairs hold half of one and 7.2 half of the other, which is
0.2 points under the second prediction's 40%.

And there is no edge to find on either side of the hedge. The per-pair Sharpes are a normal with
mean +0.07 and std 0.47 on a standard error of 0.52: a normal with that mean and std puts 2.1% of
pairs above +1.03 and 0.9% below −1.03, and the scan has 2.4% and 0.9% raw, 2.3% and 1.0% residual.
The 23% of the top decile still above two standard errors after the hedge are the right tail of
that normal, not a list. The ten pairs with the most residual left are BAC–GM (+1.76), HD–UNP
(+1.65), F–TSLA (+1.62, from +1.27 raw on an on-day beta of −0.50, the one pair the hedge helped),
COP–MET (+1.60) and four more pairs of COP against consumer names at +1.48 to +1.58, every one of
them within 0.35 of its raw; the ten with the least are AMT–CAT (−1.71), AMGN–DIS (−1.52) and
LIN–WFC (−1.43). The dispersion of per-pair Sharpes, 0.47, is under what 944 days of noise alone
would give, 0.52, since the pairs share the factor. A pair's rank on this span is its own noise, and
the reversal hedge, which takes two thirds of the book's return, changes it by nothing.

### The z-score times the factor and does not size the hedge

```
                                    gated, cond.  sized at entry |z|  tracking |z|
   random draws, 944 days          (last section)
   shape (mean on on-days)              1.00          1.21             0.83
   beta on the shaped regressor         0.148         0.124            0.158
   loading = beta x shape               0.148         0.149            0.131
   daily vol                           0.113%        0.114%           0.117%
   gross return (span)                 +0.60%        +0.45%           -0.39%
   net return (span)                   -3.51%        -3.64%           -4.95%
   gross Sharpe (mean)                 +0.10         +0.07            -0.05
   net Sharpe (mean)                   -0.53         -0.54            -0.72
   corr with reversal decile           +0.07         +0.09            +0.18
   corr, factor's loudest 5% of days   +0.22         +0.29            +0.39
   loud days' share of squared P&L      13%           14%              16%
   excess kurtosis                      1.7           1.8              2.5
   worst day = 3 Apr 2025               26%           36%              54%
   hedge tickets (span)                 2.52%         2.51%            3.04%

   pooled on-days by |z| the day before      0.5-1.5      1.5-2.5      over 2.5
   share of on-days                            44%          46%          10%
   ex post beta on the factor                 0.162        0.170        0.161
   factor's mean return, bps a day            -2.9         +4.0        +11.9
   pair's mean gross, bps a day               +0.15        +0.45        +1.20
   = explained + residual                 -0.47 + 0.62  +0.68 - 0.23  +1.92 - 0.72
```

The fourth prediction failed flat. The on-day beta on the factor is 0.162 on the pair-days with
|z| between 0.5 and 1.5, 0.170 between 1.5 and 2.5 and 0.161 above 2.5, a ratio of 0.99 where the
prediction wanted 1.5: a spread two and a half sigma from its mean is loaded on the reversal
portfolio exactly as much as a spread half a sigma from it. What rises with |z| is the other factor
in the product. The reversal portfolio's own return on the pair-days in each bin is −2.9, +4.0 and
+11.9 bps a day, against +4.2 on the span, and the pair's gross on those days is +0.15, +0.45 and
+1.20: the pair earns eight times as much a day when it is wide, and it earns it because the
cross-section's reversal pays most on the days the most spreads are wide, at the same loading. The
last section's "+7.48% weighted by the share of pairs on" is this seen through z. So the pair's
z-score is a timing signal for the factor and not a sizing signal for the hedge, and the two shaped
hedges show the two sides of that. Sized at entry, the shape averages 1.21, the refit beta comes
down to 0.124 and the loading is 0.149 against the gate's 0.148, with a pair-day correlation of
+0.99 between the two betas: the fifth prediction held on every clause (correlation +0.09, gross
Sharpe +0.07 against +0.10, tickets 2.51% against 2.52%), and the hedge is the gate at a different
spelling. Tracking |z| through the position, the hedge is largest on the wide days, where the factor
pays +11.9 bps and the pair's residual after the loading is −0.72, and smallest on the narrow days,
where the factor loses 2.9 bps and being short it would have paid +0.62; it takes the gross from
+0.60% to −0.39%, the correlation with the portfolio back to +0.18 and the loud-day correlation to
+0.39, pays 3.04% in tickets for a shape that changes every day (the sixth prediction's first two
clauses) and raises the loud days' share of squared P&L to 16% where the third clause had it under
13%, since the loud days land at random inside a position and a hedge at 0.83 of the loading on
most of them is under-hedged on most of them. Net −0.72, the worst of any arm this project has run.

### Five days arrive sooner, and the sign of the overshoot is a day's

```
                                        5-day scale   10-day scale   21-day scale (last section)
   random draws, 944 days, always on
   scale on 3 Apr / 9 Apr / 10 Apr 2025  1.32/2.72/4.44  1.35/1.93/3.08  1.52/1.77/2.26
   scale's range on the span             0.10 - 4.44     0.13 - 3.17     0.37 - 2.29
   peak corr with |factor|, at a lag of  +0.49, 3 days   +0.40, 6 days   +0.31, 7 days
   gross return (span)                     +2.80%          +0.21%          -0.03%
   gross Sharpe (mean)                     +0.34           +0.04           +0.01
     without 9-10 April 2025               +0.46           +0.07           +0.06
   net Sharpe (mean)                       -0.23           -0.53           -0.53
   daily vol                              0.143%          0.128%          0.126%
   excess kurtosis                         36.0             6.2             3.8
   worst day = 9 Apr 2025                  100%             82%             66%
   best day = 10 Apr 2025                   96%             70%             12%
   hedge tickets (span)                    3.17%           2.62%           2.38%
   the scale's own bet, -0.079 (s-1) f    +1.31%          -1.26%          -1.36%
     Sharpe                                +0.23           -0.31           -0.41
     by year, 2022 to 2025            +0.48 +0.21 -0.15 +0.76   all four negative   all four negative
   factor's mean when s > 1.5 / s < 0.7  +1.7 / +3.7 bps  +11.1 / -9.7    +18.1 / -5.9
```

The seventh prediction held on four clauses and failed on the one that was the point. A 5-day scale
does arrive sooner: its correlation with |factor| peaks at a lag of 3 days against 7 for the 21-day,
and it does overshoot more, 2.72 on 9 April 2025 against 1.77 and 4.44 on 10 April against 2.26, so
9 April is the worst day in every 5-day draw, the 10-day's 82% between, and the kurtosis is 36. But
the gross Sharpe is +0.34, not under +0.01, and it is +0.46 without the two April days, the best of
any arm in the project on the number alone. The scale adds a position of −0.079 (s − 1) in the
factor to the always-on hedge, which is a bet on the factor's return from its own trailing vol, and
the 21-day bet lost 1.36% over the span, 0.19% to 0.62% in every year, because it enlarges the hedge
on days the factor averages +18 bps and shrinks it on days it averages −6: a loud three weeks is
followed by more reversal, and the scale shorts more of it. The 10-day bet is the same, −1.26%. The
5-day bet made +1.31%, +1.71% without April, on a correlation of −0.02 between the scale and the
factor's return, and on its 86 days above 1.5 the factor averaged +1.7 bps against +3.7 on the 408
below 0.7 — not a pattern, a different set of days with a different mean. Its Sharpe without April,
+0.49, is one standard error on 944 days; the net is −0.23 on 3.17% of tickets, still 0.24 under the
raw book; and the day it is built around, 10 April, is the day after the day the 21-day scale was
built around, when the factor gave back 5.2% of its 13.4% and a hedge at 4.44 times its size was
short it. A scale that arrives a day late loses on the day it was for; a scale that arrives sooner
is a bet on the next day's sign at four times the size, and the sign it got is not knowledge.

### What this does not model

The per-pair ledger says the hedge moves no pair's rank and the tails are a normal's; what it does
not say is whether the same 4,950 ranks hold from one half of the span to the other, which is the
walk-forward section's question on this span and the next thing to read before any pair is called
better than another. (Read in the next section: the Spearman between the halves is +0.01 on the
residual and +0.03 on the gross, and the first half's top decile averages the second half's mean.)
The loading-by-z table is a timing signal the sleeve has not traded: the
reversal portfolio's own return is −2.9 bps a day when the book's spreads are narrow and +11.9 when
they are wide, so the cross-section's dispersion of z-scores, the share of pairs beyond 2.5 the day
before, is a forecast of the factor that the pairs book is a noisy and expensive version of, and a
position in the portfolio itself on that signal, with its 0.50 of turnover a day charged, would say
whether there is a trade in it. (Run in the next section: there is. The factor is a gross Sharpe of
+0.04 held and +1.40 held on the sign of that share, +0.87 net of 5 bps on 1.08 of turnover a day.)
The shapes were |z| over 2.0 and the beta refit on the shaped
regressor; a shape on the position's age, which is what the exit threshold makes |z| a proxy for,
is not run and would say the same thing by the flat loading. The scale windows are three, and no
window is a forecast; a scale that only ever shrinks the hedge, never enlarges it, would keep the
quiet days' saving without the loud days' bet, and that is a different question from the one asked
here. Nothing here moves the net: the raw book was +0.01 and every hedge this project has run has
made it worse, the best of them, the 5-day scale at −0.23, on one day's sign.

## Trade the reversal portfolio on the share of spreads that are wide, and find the factor the hedge was short is a Sharpe of 1.4 timed and 0.04 untimed

Reproduce with: `python -m sleeves.statarb.timing_signal_study` (reads the scan and the universe tape
from `results/` and `data/`; every pair's P&L and z-score is computed once, the arms are vector
products on 944 days, about 45 seconds). Output: `results/timing_signal_study.json`.

The last section pooled every on pair-day by the pair's own |z| the day before and found the loading
flat and the factor's own return not: 0.162, 0.170 and 0.161 on the factor at |z| of 0.5–1.5,
1.5–2.5 and over 2.5, and −2.9, +4.0 and +11.9 bps a day of the factor's return on those pair-days,
against +4.2 on the span. It closed on that as a timing signal the sleeve had not traded — the share
of the scan's pairs beyond 2.5 the day before as a forecast of the factor the pairs book is a noisy
and expensive version of — and on the walk-forward question the ledger had not asked, whether the
4,950 ranks hold from one half of the span to the other. Both run here. The loading-by-z table is
rebuilt first, on the disjoint study's 200 random and 200 cross-sector draws in their sequence and
over the whole scan, with no beta fit in the way: all 36 cells — the beta, the share of on-days, the
pair's mean gross and the factor's mean return in each bin — are `entry_hedge_study.json`'s to the
digit, with a largest gap of 0.0, and the scan ledger's mean gross Sharpe +0.0744, mean residual
Sharpe +0.0483 and Spearman +0.9775 come back the same from the refit conditional betas, which is
the check on the harness before anything new is read.

The signal on day t is the share of the 4,950 pairs whose |z[t−1]| is over a threshold, at 2.0, 2.5
and 3.0 (every pair has a z from the sixty-first day, so the count is the share times 4,950), the
cross-sectional mean of |z[t−1]| as the version with no threshold, and the share of pairs holding a
position, which is the book's own state and the thing the position-hedge section weighted the
factor's return by ex post. z[t−1] is what the position on t was decided on, so each signal is known
at the close before the day it is used. Each is read against its own trailing 250 days ending on the
day itself, as a standardised value u and as a rank in the window, and the day-level sort — the
factor's mean return by tercile of that rank, and the IC between u and the day's return — is the
day-level version of the pair-day table. The arms are positions in the reversal portfolio itself,
P&L p[t] f[t]: always long, which is the factor and the reference; the sign of u; u itself, clipped
at ±3; a gate that is long when the rank is in its top tercile and flat otherwise; and 2·rank − 1,
the sign with a slope. A unit position is the portfolio's full notional, long one and short one, and
what it trades each day is the change in that notional summed over the names — the portfolio's own
rebalancing while it is on and the whole notional at every change in p — charged 5 bps a unit, the
sleeve's rate, on the 944 days from 28 March 2022. The rank stability is the scan ledger's per-pair
gross and residual Sharpes on the first 472 days against the second.

Nine predictions, written first. The factor itself has a gross Sharpe of +0.30 to +0.50, turns over
0.45–0.55 a day and nets under +0.25 but over zero. The share beyond 2.5 averages 3–8% of pairs, has
a lag-1 autocorrelation over 0.90 and flips the sign of u on under 10% of days. The top tercile of
days by rank beats the bottom by 4–12 bps a day, the gap is positive at 2.0 and 3.0, and the IC is
+0.02 to +0.10. The gate at 2.5 is at least 0.15 of gross Sharpe over the factor, turns over under
0.25 a day, nets more than the factor and breaks even past 5 bps. The sign arm is within 0.10 of the
factor's gross Sharpe, turns over more than 0.50 a day and nets less than the factor. The linear
arm's best day is 9 April 2025, its kurtosis is over the factor's and its gross Sharpe over the sign
arm's. The gates at 2.0, 2.5 and 3.0 are within 0.15 of one another and the mean-|z| gate within
0.15 of the 2.5 one. The gate's gross is positive in three of four years and 2025 is its best. The
halves' Spearman is within ±0.10 of zero on the residual and the gross, and the first half's top
decile averages within 0.15 of the second half's mean. One held, the ninth. Eight failed: one on an
arithmetic slip, one on how fast the signal moves, two on the order of the arms, and four because
the edge was larger than the ranges allowed for. The thing the predictions had as a modest edge on
a positive factor is a large edge on a factor that has none.

### The factor is a trade when the book's spreads are wide and a loss when they are not

```
   share of pairs with |z| > 2.5 the day before, 944 days from 28 March 2022, 5 bps a unit traded
                               always long   sign of u   linear in u   top-tercile   2 rank - 1
                               (the factor)               (clip 3)       gate
   gross Sharpe                   +0.04        +1.40        +1.05         +0.97        +0.87
   net Sharpe                     -0.20        +0.87        +0.59         +0.61        +0.36
   gross return (span, sum)       +3.97%     +134.3%      +112.4%        +58.9%       +54.1%
   net return (span, sum)        -19.6%       +83.4%       +63.7%        +37.0%       +22.6%
   mean, bps a day                 +0.4        +14.2        +11.9          +6.2         +5.7
   daily vol                      1.62%        1.61%        1.81%         1.02%        1.05%
   hit rate, days with a position 47.4%        55.5%        55.5%         53.7%        53.0%
   days on / days short           100% / 0%   100% / 60%   100% / 60%     33% / 0%    100% / 51%
   turnover a day (notional)       0.498        1.077        1.032         0.463        0.668
   position changes on the span      0          158          938           158          926
   breakeven cost, bps a unit       0.8         13.2         11.5          13.5          8.6
   excess kurtosis                  6.9          6.8         90.9          39.9         25.8
   best day                      9 Apr 25     9 Apr 25     9 Apr 25      9 Apr 25     9 Apr 25
   worst day                     3 Apr 25     6 Nov 24    11 Nov 24      6 Nov 24    12 May 25
   gross / net Sharpe by year
     2022 (from 28 March)      +0.20/-0.02  +1.49/+1.02  +1.23/+0.70   +1.19/+0.84  +1.41/+0.88
     2023                      -0.14/-0.42  +2.09/+1.46  +0.91/+0.32   +1.32/+0.93  +1.15/+0.50
     2024                      -0.36/-0.63  +1.25/+0.61  +0.63/+0.08   +0.35/-0.03  +0.27/-0.34
     2025                      +0.37/+0.15  +1.01/+0.57  +1.37/+1.07   +1.07/+0.73  +0.81/+0.42

   factor's return by tercile of the signal's trailing rank    bottom     middle      top
   mean, bps a day                                              -4.1      -13.6      +18.7
   days                                                         324        305        315
   hit rate                                                     45%        44%        54%
   ex post terciles of the share's own level                   -11.4       -7.9      +20.4
   IC of u with the day's return  +0.076 (t 2.3); Spearman +0.067
```

The first prediction failed on an arithmetic slip that is worth owning: +3.97% over 944 days is 0.42
bps a day, not 4.2, so the reversal portfolio's gross Sharpe on this span is +0.04 and not +0.4, and
at 5 bps on the 0.498 of its notional it turns over a day — the one clause that held — it nets
−0.20 with a breakeven of 0.8 bps. Held on its own, the factor the last four sections hedged is not
a trade. Timed on the share of the book's spreads beyond 2.5, it is. The sign of u — long the
portfolio when more pairs are wide than the trailing year's average, short when fewer — is a gross
Sharpe of +1.40, +14.2 bps a day on the factor's own vol, with a hit rate of 55.5% on 944 days
(a binomial z of 3.4), and it is +0.87 net: 1.077 of notional a day at 5 bps is 5.4 bps a day
against the 14.2 it makes, and the breakeven is 13.2 bps a unit traded. The fifth prediction had the
sign arm as the factor plus a short leg that earns nothing; the short leg is 60% of its days and the
factor averages −4.1 bps on the bottom tercile and −13.6 on the middle, so being short it is most of
the arm. The gate at 2.5 is +0.97 gross and +0.61 net on a third of the days, the fourth prediction's
Sharpe and net and breakeven clauses holding by a wide margin and its turnover clause failing: 0.463
a day, not under 0.25, since a third of the days at the portfolio's 0.5 is 0.17 and the 158 changes
of position, each the full notional of 2, are the other 0.33. The day-level gap, +22.8 bps a day
between the top and bottom tercile, is not the pair-day table's 14.8 diluted; it is larger, since the
pair-day table mixes a wide pair on a quiet day with a wide pair on a day the whole cross-section has
run apart, and the days when many spreads are wide at once are the days the reversal pays. The
third prediction's IC clause held at +0.076, which is a t of 2.3 on 944 days and is, by the usual
arithmetic, the whole result: a daily IC of 0.08 times √252 is a Sharpe of 1.3.

### The threshold matters and the one with no threshold is the best of them

```
   signal, 944 days                    |z| > 2.0    |z| > 2.5    |z| > 3.0    mean |z|    share of pairs on
   mean level                            13.5%        4.5%         1.3%        1.18          47.3%
   lag-1 / lag-21 autocorrelation     0.84 / -0.05  0.80 / -0.05  0.71 / -0.04  0.86 / 0.02   0.98 / 0.23
   sign flips, share of days             15.3%       16.8%        16.3%        17.0%          6.3%
   top - bottom tercile, bps a day       +25.7       +22.8        +18.4        +38.9         +20.0
   IC (t)                            +0.094 (2.9)  +0.076 (2.3)  +0.063 (2.0)  +0.086 (2.7)  +0.027 (0.8)
   sign arm, gross / net Sharpe       +1.08/+0.57  +1.40/+0.87  +0.55/+0.03  +1.10/+0.56   +0.92/+0.57
   gate, gross / net Sharpe           +0.74/+0.41  +0.97/+0.61  +0.59/+0.23  +1.42/+1.07   +0.65/+0.44
   gate turnover a day                   0.430        0.463        0.459        0.443          0.265
   gate by year, gross Sharpe     +1.70 +0.58 -0.04 +0.89  +1.19 +1.32 +0.35 +1.07  +1.60 +0.58 -0.04 +0.55  +2.03 +1.67 +1.01 +1.16  +0.76 +1.39 -0.84 +1.22
```

The seventh prediction failed by a factor of two and a half: the gates at 2.0, 2.5 and 3.0 are +0.74,
+0.97 and +0.59, a spread of 0.38, and the gate on the mean |z| is +1.42 gross and +1.07 net, the
best arm in the study and 0.45 over the 2.5 one. The order is what a count does to a signal. At 3.0
the share averages 1.3% of pairs, 66 of them, and its 5th percentile is two pairs, so the rank of a
day is the rank of a handful of threshold crossings and the IC falls to +0.063; the mean |z| is the
share beyond every threshold at once, moves a twentieth of its level a day, 0.06 on 1.18 (lag-1
autocorrelation 0.86 against 0.71), and sorts the days at +38.9 bps between its top and bottom
tercile. The share of pairs on, the book's own state, is the slowest signal of the five — a pair that
entered stays in until the spread closes, so the share moves a hundredth a day, flips 6% of the time
and its gate changes position 60 times against 158, which is the turnover the fourth prediction had
in mind, 0.265 — and it is the weakest, IC +0.027, because what it counts is pairs between 0.5 and 2
on their way out as much as pairs past 2 on their way in. That the factor made +7.48% weighted by
the share on and −3.51% on the flat share, the position-hedge section's ex post ledger, is this
signal's ex post sort (−16.1, +2.8, +14.5 bps by tercile of its level), and traded on its trailing
rank it is a gate at +0.65. The eighth prediction's first clause held — the 2.5 gate is positive in
all four years, +1.19, +1.32, +0.35 and +1.07 — and its second did not, since 2023 and not 2025 is
its best year; 9 April 2025 is the best day of every arm in the table, and the sixth prediction held
on that clause and on the kurtosis (90.9 for the linear arm, which is u at +2.30 on 9 April and the
clip at 3 on 7 November 2024 doing what a linear position does) and failed on the third, +1.05
against the sign arm's +1.40: a position proportional to u is largest on the days u is largest, and
its worst day is 11 November 2024, the week after the election, when the share reached 28.7% of
pairs and u 6.2.

### What the same-day z would have said, and what the lagged one says anywhere else

```
   share beyond 2.5, sign arm, after the scoring
   z read k days before the trade   k = 0 (same day)   1 (the study)    2        3        5        10
     IC with the day's return           -0.164           +0.076       +0.056   +0.014   +0.045   +0.053
     gross / net Sharpe              -1.68 / -2.19     +1.40 / +0.87  +1.03/+0.50  +0.21/-0.32  +0.65/+0.12  +0.84/+0.30
   window the signal is read against   60 days      120 days     250 days (the study)    500 days
     sign arm, gross / net            +1.01/+0.48  +1.07/+0.54      +1.40/+0.87         +0.80/+0.36
     gate, gross / net                +0.77/+0.40  +0.94/+0.59      +0.97/+0.61         +0.81/+0.49
   corr of u with the factor's own last 1 / 2 / 5 / 21 days    -0.16 / -0.21 / -0.24 / -0.19
   factor's lag-1 autocorrelation -0.07; sign(-f[t-1]) alone, gross Sharpe +0.59
   f on u and f[t-1] together: +10.5 bps a unit of u, -0.06 on f[t-1]
   21-day block bootstrap, 2,000 resamples, 5th / 50th / 95th    sign +0.61 / +1.41 / +2.21 (0.4% below zero)
                                                                 gate +0.21 / +0.98 / +1.64
   sign arm without its 10 best days   gross +0.83 (those days are 47% of the sum)
   the 191 days before the span, 24 June 2021 to 25 March 2022, 60-day window
     sign arm gross +1.68, net +1.05, sum +36.7%, hit 54%; the factor held, -0.75
```

These were run after the predictions were scored and are read as such. The first row is the
look-ahead check, and it is also the loading seen from the other side: the share of spreads wide on
the day itself has an IC of −0.164 with the day's factor return, because the day the reversal pays
is the day the spreads close, and a position on the same day's z would have been −1.68. The study's
position is on z[t−1] and is +1.40; on z[t−2] it is +1.03, on z[t−3] +0.21, and at 5 and 10 days
+0.65 and +0.84, so the signal is not one day's and is not monotone in the lag either. Read against
60, 120 or 500 days instead of 250 the sign arm is +1.01, +1.07 and +0.80 and the gate +0.77, +0.94
and +0.81; 250 is the best window of the four and was the one chosen, which is the in-sample choice
to hold against it. Part of the signal is the factor's own mean reversion: the share of wide spreads
rises while the cross-section's winners keep winning, which is when the reversal loses, so u is
−0.24 correlated with the factor's last five days, the factor's lag-1 autocorrelation is −0.07, and
the sign of −f[t−1] alone is a Sharpe of +0.59; in a regression on both, u keeps +10.5 bps a unit
and f[t−1] gets −0.06. This is the position-hedge section's "a loud three weeks is followed by more
reversal" with the sign the right way round — that section's vol scale shorted more of the factor
on those days and lost 1.4% on it. The bootstrap puts the sign arm's 5th percentile at +0.61 and
the gate's at +0.21, 0.4% of resamples below zero; the ten best days are 47% of the sum and the
Sharpe without them is +0.83; and the 191 days before the span, which no section has used for
anything, read on a 60-day window the day before they were looked at, are +1.68 gross and +1.05 net
while the factor held through them was −0.75. The two standard errors of a Sharpe on 944 days is
1.03, and every one of the twenty timed arms in the study is positive gross and net.

### The ranks do not hold from one half of the span to the other

The ninth prediction held on every clause. Across the 4,950 pairs the Spearman between the first
472 days' residual Sharpe and the second's is +0.009, between the gross ones +0.026, and between
the first half's residual and the second half's gross +0.023. The first half's top decile by
residual Sharpe averages +1.28 in the first half and +0.07 in the second, which is the second half's
mean over all pairs, +0.07, to the hundredth; the bottom decile also averages +0.07 in the second;
10% of the top decile is in the second half's top decile, which is what a decile is; and 2.1% of
pairs are above two standard errors (1.46 on a half) in the first half, 2.0% in the second, and one
pair, 0.02%, in both, where independence gives two. The last section's reading was that the per-pair Sharpes are a normal with the dispersion of
noise; the halves say the same thing twice, with nothing carried between them.

### What this does not settle

The signal was chosen and the window with it before the run; the arm was chosen after, out of
twenty-five, and the best of them, the mean-|z| gate at +1.42, is the one that was not predicted on.
It is one span of 944 days and the pre-span 191 on a 100-name survivor universe, and a reversal
portfolio on survivors is biased upward exactly where this signal is long — the losers that would
have gone to zero are not in the tape — which the survivorship section bounded for the pairs and
not for the factor. The factor is ten long and ten short of 100 names and trades half its notional
a day, so 5 bps a unit is an assumption about a concentrated daily rebalance and not a measured
cost, and the breakeven of 13 bps is the number that assumption has to be under. What the result
says about the hedge sections is the sharpest thing in it: the gated hedge was short 0.148 of the
factor on the days the pairs were on, those are the days the share of wide spreads is high, and
those are the days the factor averages +18.7 bps — the hedge was short the factor on the days the
book's own state said to be long it, and the +7.48% it took was this signal's. A hedge that sizes on
the book's state, short when the share is low and flat or long when it is high, is the version of
the four hedges this suggests and the one not run here. The timing arm on the pairs book itself —
the book's gross is the factor's return times 0.15 on the on-days, so the book is a long position in
the factor that turns on by itself — is the thing the sleeve has been trading at 5 bps a ticket all
along, and the arm that holds the factor directly on the same signal is cheaper and larger.

## Stretch goals

- **Kalman-filter hedge ratio** - done, see above and
  `src/pairs.ipynb :: kalman_hedge_ratio`. Implemented from the update
  equations (not `pykalman`): a single-state filter tracking `beta_t`
  through-origin, matching this project's own `compute_spread = y - beta *
  x` convention (no separately-floating intercept - see the function's
  docstring for why that would actually be a worse model here, not just a
  simpler one). 6 new tests in `tests/test_kalman.py`.
- ~~**Use `half_life()` to set the z-score window per pair**~~ - done, see
  the walk-forward section above. The five-year return comes out at -0.02%,
  which is the answer but not the interesting part: the interesting part is
  that nothing else moved it either.
- ~~**Walk-forward analysis**~~ - done, `walkforward.py`, 20 quarterly
  re-estimates over 99,000 cointegration tests. Refitting the hedge ratio,
  re-running the screen, tightening the screen and resizing the z-score
  window all land between -1.27% and +0.08% over five years. The finding that
  came out of it: **0 of 4,950 pairs pass the cointegration test in all 20
  quarters**, and the median pair that ever passes, passes in 4 of 20.
- ~~**A control group**~~ - done, `control.py`. Backtests the 4,020 rejected
  pairs under identical rules: they come out marginally ahead of the 930
  survivors (mean Sharpe +0.009 vs -0.009), at p = 0.21 on a permutation
  test, and the p-value/Sharpe rank correlation over all 4,950 pairs is
  -0.001. 7 tests in `tests/test_control.py`.
- ~~**Portfolio of pairs**~~ - done, see "Trading all of them at once"
  above and `portfolio.py`. The equal-weight book of all 930 returns
  -2.14% at a Sharpe of -0.19, 48.8% of pairs make money, and the
  formation p-value's rank correlation with out-of-sample Sharpe is
  -0.05. 17 tests in `tests/test_portfolio.py`.

## Survivorship, measured and bounded instead of admitted

Every page of this project has carried the same warning: the universe is the S&P 100 **as it
stands today**, membership is awarded for having already grown large, and firms that were in the
index and then collapsed or were bought are simply absent. The warning always ended by saying the
fix needs a point-in-time constituent list, which free data does not provide.

That is true - Yahoo returns nothing for MON, TWX, CELG, RTN, ATVI or any of the thirty-odd other
large caps that left the index in this window; delisted tickers are gone, and the ones that still
resolve have been recycled onto different companies. It is also not a reason to leave the size of
the bias unstated, because an unmeasured caveat is indistinguishable from a large one.
`survivorship.py` does what can be done without the data that does not exist, in two directions.

### What the selection actually looks like

```
  median surviving name's formation return        96%
  mean                                            200%
  SPY over the same window                       100%
  share of the universe that beat it              48%
  worst / best                                   -52% / 3636%
```

Not what I expected to find, and worth stating plainly: **the median surviving name roughly
matched SPY, and fewer than half of them beat it.** That comparison is close to circular anyway -
SPY is cap-weighted and largely made of these same companies. The mean is 200% because of the
right tail; one name returned 3,636%.

The tell is the **minimum**. The worst ten-year outcome in this list is GE at -52%. A genuine 2013
large-cap universe followed to 2025 contains companies that went to zero, were acquired at a
premium, or shrank out of the index entirely, and none of those is here. Survivorship bias in this
universe is not mainly a story about the average being too high. It is a story about the left tail
being absent, which matters because the left tail is the only part of the distribution a
market-neutral strategy has no defence against.

### Does the screen pass co-winners more often? Yes, by a third

Two stocks that both tripled between 2013 and 2020 share a strong upward trend, and a common trend
is exactly what makes an ADF test on a fitted residual reject when it should not - which the
screen-validity section already showed it does, three times too often. So: bucket all 4,950 pairs
by formation-window return, each pair taking its *weaker* leg's quartile, so "top quartile" means
both legs were top-quartile winners.

```
both legs at least     pairs  pass rate  median p  mean formation ret
0%-25%                 2,175      17.9%     0.276                -1%
25%-50%                1,550      18.6%     0.197                73%
50%-75%                  925      19.5%     0.227               146%
75%-100%                 300      24.0%     0.199               583%
```

Monotone, and a 34% relative increase from bottom bucket to top. Some of the 930 survivors is
selection rather than structure, and this is how much.

Then the part that makes it matter:

```
bucket                 pairs  mean sharpe   median  profitable
quartile 1               389       -0.091   -0.081       34.4%
quartile 2               289        0.063    0.036       48.8%
quartile 3               180        0.082    0.075       52.8%
quartile 4                72       -0.084   -0.146       26.4%
```

**The bucket the screen likes most is the one that trades worst.** Top-quartile co-winners pass at
24% and are profitable out of sample 26% of the time, against 53% for the third quartile. Passing
because you both went up is not the same as passing because you are tethered, and the out-of-sample
window is where the difference shows up.

### What a leg being acquired would cost, since none ever is

The event a survivors-only universe can never contain is a takeover. A target gaps to near the
offer price in one print, stops moving, then delists - so a cointegrated spread jumps and never
mean-reverts, and a strategy that makes small money on reversion has nothing that caps a gap.

There is no way to observe those events in this universe. There is a way to inject them at a stated
rate and measure what they cost. Each trial draws a Poisson number of acquisitions across the 100
names, gaps the target, holds it flat for five months, then delists it.

Three things had to be got right or the measurement flatters itself, and they are worth listing
because the naive version of this table says takeovers are *profitable*:

- **The window is matched.** A takeover truncates its leg's history; this book loses money, so an
  affected pair trading fewer days looks better for a reason that has nothing to do with the
  merger. Every delta scores the real prices over exactly the dates the modified history had.
- **Pairs killed outright are excluded from the deltas.** A pair that cannot trade earns zero, and
  zero beats this book's average pair. Counted separately.
- **Untouched pairs must be unchanged.** Otherwise the comparison is measuring the random number
  generator. Tested in `tests/test_survivorship.py`.

```
 premium  deals/yr  deals  % of book   median     mean   5th pct     worst  lost >10%
    20%      0.5%    1.7         3%    0.80%    0.41%   -14.90%   -30.37%        15%
    20%      1.0%    4.9         9%    0.64%    1.23%   -15.10%   -39.34%        15%
    20%      2.0%    9.4        17%    0.67%    0.74%   -15.17%   -47.68%        12%
    20%      4.0%   17.7        31%    0.16%    0.44%   -16.48%   -44.36%        16%
    30%      0.5%    1.7         3%    0.17%    0.22%   -19.01%   -35.59%        23%
    30%      1.0%    4.9         9%    0.84%    1.27%   -20.21%   -48.06%        22%
    30%      2.0%    9.4        17%    0.69%    0.94%   -18.39%   -48.72%        18%
    30%      4.0%   17.7        31%    0.22%    0.62%   -20.58%   -49.63%        23%
```

Read the median against the 5th percentile, because they say different things. **A takeover is not
a drag.** The strategy is short one leg and long the other and flips between them, so a gap is
about as likely to land your way as against you, and the median affected pair moves less than a
percent. What it is is a **tail**: the bottom twentieth of affected pairs lose 15-21% of their
value, the worst single pair loses about half, and between 12% and 23% of affected pairs lose more
than 10%. At a plausible 1-2% annual deal rate, 9-17% of this book holds a name that gets acquired
somewhere in the five years.

The rate and the premium are external estimates - roughly 1-2 of a hundred large caps a year
leaving for a deal, at a 20-30% premium - and the grid exists so the conclusion does not rest on
one cell. It does not: every row says the same thing about the shape.

**For a book whose per-pair edge is already indistinguishable from zero, a risk shaped like that is
the whole story.** The strategy has no source of return large enough to pay for a left tail it
cannot see, and this universe cannot contain a single instance of one.

### What this still does not fix

Nothing here is a point-in-time universe. The 100 names are still the 2025 list, the screen is
still run on ten years of their history, and the injected deals land on names chosen at random
rather than on the ones that would really have been bought. What has changed is that the caveat now
has numbers next to it in both directions - how much of the pass rate is selection, and how big the
unobservable tail is - instead of a sentence saying it exists.

## Caveats (unchanged by any of the above)

- **Survivorship bias**: the universe is the S&P 100 as it stands today, so
  the scan asks how today's winners behaved on their way to winning. Still
  true, and now measured rather than only admitted - see the survivorship
  section above for how much of the pass rate is selection (a third, from
  bottom quartile to top) and how large the unobservable takeover tail is
  (the bottom twentieth of affected pairs lose 15-21%).
- Prices are Yahoo Finance `Close` (auto-adjusted) - fine for research,
  not for anything live.
- Transaction costs are modeled as a flat 5bps per side; nothing here is
  investment advice.
