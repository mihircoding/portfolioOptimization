---
title: Alpha to Allocation
emoji: 📈
colorFrom: blue
colorTo: gray
sdk: streamlit
app_file: streamlit_app.py
pinned: false
---

# Alpha to Allocation

**[Live site &rarr;](https://mihircoding.github.io/portfolioOptimization/)** —
the efficient frontier, the cointegration scan, the volatility surface and the
cross-sleeve allocation, charted from this repository's own output. The
interactive pricer runs in the browser.

![tests](https://github.com/mihircoding/portfolioOptimization/actions/workflows/ci.yml/badge.svg)

Three strategies that produce a return stream, and the machinery that decides
how much of each to hold.

```
sleeves/statarb/     930 cointegrated equity pairs, long one leg and short the other
sleeves/volcarry/    sell a one-month ATM SPY call every month, delta-hedge it daily
sleeves/xsmom/       12-1 momentum on the same 102 names, top fifth against bottom fifth
src/                 the allocator: mean-variance, shrinkage, risk parity, CVaR,
                     a factor risk model, Black-Litterman, hierarchical risk parity
multi_strategy.py    the allocator, pointed at the sleeves
```

They were three separate projects and the third one had a hole in it. Every
result in notes/allocator.md tests the optimizer on **assets** — five ETFs,
then fifty US large caps — and finds that equal weighting beats mean-variance
out of sample at every estimation window tried. Which is a real result, and it
has always had an obvious rejoinder: a risk allocator exists to combine
**strategies**, and when everything in the book is 85% correlated with the
market there is no risk left to diversify away.

`multi_strategy.py` removes the rejoinder. The two sleeves have a correlation of
**+0.03** and a diversification ratio of **1.39** against a theoretical ceiling
of 1.41 — about as clean a two-strategy book as exists. And for the first time
in this repository the optimizer wins, by more than a full unit of Sharpe.

It does not win for the reason the textbook predicts. It wins because one of
the two sleeves **does not make money**, mean-variance can see that and risk
parity, inverse volatility, HRP and min variance cannot — they never read an
expected return, by design, and the sleeve that earns nothing is also the
*quieter* one, so all four allocate 37–43% of the book toward it. A strategy
with no edge has no edge to be volatile about, which makes "calm" a terrible
proxy for "safe."

The third sleeve was added because two is not a portfolio, and the first thing
it showed was about the other two. Cross-sectional momentum on the pairs
universe has a correlation of **−0.46** with the pairs sleeve — long the
leaders and short the laggards is the pairs trade with the sign flipped, and
a fifth of the stat-arb book's variance is a short-momentum position it never
knew it had (beta −0.04, t −3.4; the regression is section 9 of RESULTS.md,
along with the finding that the dollar-neutral momentum book is half a dollar
short the market). The second thing: equal weighting, which had won every table
in this repository, loses by 0.8 of Sharpe the moment one sleeve is ten times
the scale of the others. 1/N only ever meant equal *risk*; the earlier tables
just never contained anything that could tell the difference.

Hedging that market beta out of the momentum sleeve — with a trailing
36-month ratio, since the −0.47 was not known until the window was over —
turns it from a losing sleeve into a 0.22-Sharpe one, and the optimizer still
does not want it (section 10). The hedge rescued equal weight, from 0.69 to
1.30, and moved max Sharpe by 0.06, because mean-variance was already not
holding the sleeve and a little return is not enough to change that.

Then lever all three to the same 10% vol, on a trailing estimate shifted a
month, and the table reorders: equal weight goes from fourth to first and max
Sharpe from third to fifth (section 11). Part of that is 1/N finally
collecting the −0.41 hedge between the pairs book and the momentum book at
equal risk. The bigger part is that a trailing vol estimate is the wrong
sizing rule for a short-volatility sleeve — it de-levers after the crash
that makes the premium rich and levers up after the quiet years before the
next one, and it had the vol sleeve at 8×, its maximum in the sample, going
into the worst month. Max Sharpe held 91% of that sleeve. Cap the leverage at
5× and every allocator improves, which is a cap doing the vol forecast's job
better than the forecast.

So size that sleeve on the vol it actually sells — the implied vol of the
call, known the morning it goes on — and the half point of Sharpe comes back
on the sleeve's own history: 2.66 against 2.14 on trailing (section 12).
Nearly all of it is March 2020, where the implied rule read a 33 and had the
sleeve at 2.5× while the trailing window, full of quiet years, had it at 6×.
The rule still cannot see a spike from a quiet market — February 2018 was
sold at 13 and both rules were at 6× — and the 19 months the allocators are
tested on contain no 2020, so there a 5× cap on the trailing estimate already
delivered everything implied sizing does.

Then pay for the leverage (section 13). The pairs book at 6× was supposed to
be the sleeve that hurt; it is 2.6× gross on a book that is half in cash,
and its borrow is small change. The vol sleeve is the one with a cash leg —
its hedge is a margin loan at Fed funds — and on the 19 traded months, at
a 5.2% rate, the loan costs 8.8% a year and takes the sleeve from 2.24 to
0.90. Equal weight goes from 2.67 to 1.42 and still wins, now by half a
point over the best single sleeve rather than a tenth, because a third of
the book is in the two sleeves that cost almost nothing to run. The rate
alone, with no broker terms at all, is most of the bill.

Max Sharpe held 92% of that sleeve on net returns, estimating on a window
that was half zero-rate months, so the fix the textbook suggests is to
re-charge the window at the rate known on day one before the optimizer
sees it (section 14). It is worth a hundredth: 0.92 to 0.91 on the sleeve,
0.93 to 0.94 on the book. The sleeve after the loan is still the only thing
in the window that made money — the pairs book and the momentum book lost
over those two years at −0.92 and −0.35 — and no price of funding changes
which sleeve earned. The window has to be charged 10%, twice the 2023 peak,
before max Sharpe holds less than half, and at 12% it finally beats equal
weight, by being told the loan costs more than twice what it did. That is
not a funding forecast; it is a haircut on the winning sleeve's mean, which
is what shrinkage is.

So shrink the mean on purpose (section 15): the window's mean pulled toward
Jorion's minimum-variance return, or toward the return under which 1/N is
the answer, before the optimizer sees it. Toward min variance there is
nothing — the strength the Bayes-Stein estimator picks from the data on its
own scores 0.86, below the unshrunk 0.93. Toward 1/N there is a strength,
0.96, at which max Sharpe reads 1.62 against equal weight's 1.42, holding
20/55/25 — the first mean-variance book here to beat 1/N on levered
sleeves without being told something false. But 0.96 sits at the far end
of a dial whose scale nothing sets in advance, and it was read off the
answer. And the 12% row was never shrinkage: its book was 0/37/63, a view
against one sleeve that happened to land in the sleeve about to earn.

So choose it without looking (section 16): each month, trade the strength
with the best record over the previous twelve. On section 15's own sample
the chooser finds 0.96 by its second month, holds it for eight, and loses
to equal weight by half a point — the hump was in the six months that
built the record, which nobody could have traded. On a 12-month window,
which trades 25 months instead of 13, it beats 1/N by five hundredths, by
switching between the two ends of the dial rather than by holding a
strength. And the dial itself was the finding: the prior's level was the
window's 1/N return, so "0.96" was 16% of the vote in one window and 94%
in another. Put the prior at the mean's own size and no strength between
the ends beats the better end. It was never a strength; it was the window
changing regime under a number quoted in the wrong units.

So build the regime switch the chooser seemed to be making (section 17):
section 3's t-statistic on the trailing window each month, the window's
mean when it clears a line and 1/N when it does not, nothing needed but
the window itself. At section 3's own line it loses to both ends on
every panel, and on the 12-month windows it is the worst book in the
repository, 0.22 against 1/N's 0.76. Invert it and it reads 1.34. The
statistic on a trailing window is not a regime test; it is a count of
how long the current run has lasted, high at the end of one, and every
sleeve's trailing mean here is negatively correlated with its next
month. It points the wrong way at both dates the chooser switched. A
perfect switch would roughly double 1/N, which is the size of the prize
for a regime test that works, and this repository does not have one.

Section 18 asks the market instead: the implied vol the vol sleeve sells,
known the morning of the trade. The rule written down first (trust the
window in calm months) loses to 1/N in six of eight cases. Every gate is
now scored with a paired block bootstrap, and none, in either direction,
can be told apart from 1/N on this many months.

Section 19 opens thirteen months none of that had seen. The vol sleeve's
cache stopped in November 2024 while the other two ran through 2025, so
`holdout.py` — its own file, so the main study cannot have touched the
months — re-runs the sleeve a year further and the walk-forward on the
longer panel. April 2025, the first VIX-above-50 month since 2020, finds
the optimizer 75–90% in the vol sleeve and costs it 7–10% in a month 1/N
lost 1.8%: the 2022 shape, a second time. The risk-based rules then cut
the sleeve after its worst month and missed its best eight, and on the
thirteen months all four are behind 1/N with intervals that exclude zero.
On everything together 1/N is ahead of every rule at both windows.

Section 20 asks whether that cut was a window-length question and finds
it was not: April's square is 26 times an ordinary month's, so it is four
fifths of a six-month variance and still half of a 42-month one, and no
window short of nineteen years makes it small. What the window sets is
how long the cut lasts — a six-month window forgets April by October and
the rules finish the recovery level with 1/N; a three-year window barely
cuts; and the 12-to-24-month windows every section since 11 has used
are the ones that remember April all year, finish 2–5% behind on the
recovery, and are the only windows at which the bootstrap can tell the
rules from 1/N at all.

Section 21 turns the other dial — the 36-month window the vol sleeve
sizes itself on before the allocator sees it — and finds it was pinned:
the sleeve makes 1.9% a year of volatility, a 10% target on that asks
for more than the 5× cap in most months and in every holdout month, so
the sleeve went into April at 5× whatever the window, lost 11.1%
whatever the window, and at the shipped window did not de-lever at all
afterwards. The cut after April was the allocator's alone; the sleeve
under 1/N was a fixed 5× throughout, and "1/N cuts nothing" was true of
the exposure and not only the weight.

Section 22 takes the cap off — a 10× cap, no cap, and a 5% target — and
finds the dial turns, and turns more than the ratio said: the sleeve
cuts itself by 57% at six months and 33% at the shipped 36, ten points
past section 20's prediction at every window, because the estimator it
sizes on subtracts the mean and a Sharpe-2 sleeve keeps a third of its
variance there. On the variance it actually uses, April was worth
forty-four ordinary months, not twenty-six. The hump moves rather than
going — a 6-month window forgets April and re-levers into the recovery,
a 60-month one never levered up, and 12 to 36 carry the month — and the
cap that was pinning the dial was also the best setting on the sweep,
because it held the sleeve at 5× through a month the target would have
entered at 7.9×.

Section 23 sizes the sleeve on estimators that keep the mean — a root
mean square over the same window, and an EWMA that gives the newest
month the same 1/w weight — and finds the ratio is exact on the mean
square once it counts the month the window drops as well as the month
it takes in, which for a window of whole years is an earlier April:
April 2023 was four ordinary months and April 2020 two, and that is
the whole gap. The sample std's trouble is plainer than an
approximation: in November 2025 its six-month window is six similar up
months with 0.71% of annual vol between them, it asks for 14×, and the
cap is what stops it. And the EWMA with April at 1/36 is not the window
with soft edges — it has twice the memory, still a fifth of March 2020,
goes into April at 4.8× instead of 7.9×, and its Sharpe rises with the
window where the window's own had a trough. The trough was the cliff.

Section 24 runs the row section 23 said would behave like the window —
an EWMA with λ set by the mean age of what it remembers, 1 − 2/(w + 1),
the window's (w − 1)/2 — and it is the worst sleeve on the sweep at
every window but one. Same mean age is not same estimate: an
equal-weight window puts a third of its weight on each third of itself
and nothing past its edge, and the mean-age exponential puts half on
the newest third and an eighth past the edge, so it went into April 28%
higher than the window at 6 months (it had forgotten October 2024) and
20% lower at 36 (it still had March 2020 at 0.2% of the weight, which is
5% of the estimate), and at every window it carries twice the weight on
the month coming in and so cut twice as hard after it — 64% at 6 months
against the window's 42%. The recovery was the same on every sleeve to
the decimal; the whole gap is April, and a deeper cut after a bigger
loss into the same eight months is a lower line whatever the half-life.
Sizing the momentum sleeve on the same estimators moves its leverage by
under 1% on the rms and 6% on the EWMAs and no book's Sharpe by more
than 0.02: a Sharpe-0.3 sleeve keeps s²/12 of its variance in its mean,
and 0.3² is nothing.

Section 25 names the month — March 2020, sixty months back from the
estimate that went into April 2025 — and sets the EWMA by the weight on
it. The weight is λ with a label, and the rows move one way along it;
what the label adds is a ceiling, 0.61% at sixty months back, a third
of what a 60-month window puts there, and a second root. Every weight
under the ceiling is reached by two decays, and the other one for the
mean-age EWMA's 0.19% has a 315-month half-life: a constant 3× with a
slow tilt, which cut nothing after April and is the best sleeve in the
file at +1.28, a hundredth under the sleeve unsized. The same four
estimators through 2020 keep the 2025 ranking, the mean-age cutting
deepest everywhere, and no sized sleeve at any window beats the raw
year's +0.98; through 2022, a year with no loss in it, what moved the
estimates was 2021 leaving — the window dropped December 2021 and
re-levered 43% after a June that was half an ordinary month.

Section 26 runs the stretch the cut is built for — September, October
and November 2008, three losses in a row, which only the 6- and
12-month frames reach — and finds the cut never saves the month that
causes it. September was 7 to 12 ordinary months of every estimate and
set the cut, 17 to 47%; October and November were one or two ordinary
months of an estimate that already held September, and the cut after
each was −5% to +11%. What the cuts saved on the two losses they could
see was less than what they gave back on December's +3.65%, the biggest
month on the tape, so the net is negative on every row at both frames,
as it was in 2020 and 2025. The one row above the raw year is the
sample std at 6 months, which read three losses around a mean of
−0.65% as a trend with no dispersion and re-levered into December. And
the flat root's 3× was not read off the whole tape: λ = 0.9978 to the
192nd power is 0.655, so at the end of 2025 its estimate is still two
thirds the 36 months it seeded on. The level set on those 36 months
alone is 2.67×; it has the raw sleeve's Sharpe to the digit, because a
constant has none of its own, and delivers 5.0% of vol against a 10%
target, because December 2008 is a third of the seed's mean square and
the level is set on the rms while the vol it delivers is the std.

Section 27 runs the rule section 26 named — a cut that waits for the
second loss, every other cut refused and a re-lever always passed —
and finds it is a ratchet: between one pair of losses and the next it
holds the highest leverage any estimate has asked for since, so a
quiet six months in 2007 set 8.33× on the sample std and the sleeve
carried it into September 2008, twice the sized row, and the
estimators' September 2024 highs went into April 2025 at 6 to 10×,
−12.7% to −21.5% in a month the sized rows lost −11.3% to −14.4%. It
saved November 2008 and cost December, as section 26 said, and the net
was −0.2% to −11.8% against the sized rows' −0.1% to −3.2%. The gate
opened eleven times in nineteen years, the month after was a loss 27%
of the time against 20% for any month, and it opened into March 2020
because January and February were −0.11% and −0.87%. The level set on
the std of the first 36 months is 2.89×, 8% above the rms level rather
than 2%, because the seed's Sharpe was 1.5, and it delivers 0.4 points
more of a target it still misses by half. And 1/N on three sleeves
each at a level from its own first 36 months is a book sized by how
quiet each sleeve's start was: the pairs book, at 6.3× on a seed with
a Sharpe of −0.49, gets the most vol, the book's holdout Sharpe is
+0.81 against the shipped book's +1.34, and what the levels buy is the
drawdown, −3.7% against −4.2%.

Section 28 asks whether a ratchet is what every confirmation rule
becomes, and finds it is what every refusal becomes. A gate on the
estimate — cut only when the estimate has risen two months running —
never opened through the three losses of 2008 on the 6-month sample
rows, because a window's estimate does not rise twice through a run of
same-sized losses, so the sleeve carried September's 4.08× through
December and into a March 2009 the estimator sized at 1.39×; on the
exponentials it refused the cut after April 2025 and every cut since.
It opens two to five times as often as the sign gate and holds half as
long, and that is the whole difference. A cut deferred one month
instead of refused never holds twice, runs within 5% of the estimator
on average, and buys the month after the first ask: May 2025 at
April's leverage on every row, April 2020 on two rows of ten, since on
the other eight the estimator was already cutting when March came, and
nothing in 2008, where the month it bought was October. And the
allocator on three constant levels: inverse vol and risk parity hand
back the unsized mix to machine precision, because scaling a sleeve by
L scales their weight on it by 1/L, so the levels set the gross and
nothing else; min variance and HRP budget in dollars, a dollar of the
pairs book at 6.3× carries forty times the variance, and the levels
moved a third of their book from the pairs book to the vol sleeve. A
seed of 60 or 120 months sets 2.98× and 3.64×, and because the years
added were the sleeve's best, the std level sits 13% and 18% above the
rms level rather than less.

Section 29 runs the gate on the size of the loss — a cut passes only
after two months that each cost more than one estimator-sigma month —
and the deferral of two, and finds the size gate is the sign gate with
three openings in nineteen years instead of eleven. In 2008 the two are
the same sleeve to the digit at every cell, because September and
October were each over a sigma-month on every row and no pair of losses
of any size had come since the frame began, so it took September at the
8.33× a quiet 2007 had set. It did not open into March 2022, as section
28 said, and it did not open into March 2020 either, because January
2020's −0.11% is under a sigma-month at any leverage the cap allows:
the 6-month sample std, at 10× for 111 of the 135 months since December
2008, took March 2020 at 10×, −27.0%, and every row's 2020 drawdown is
the deepest of the six arms, −33%. Fewer openings is a longer ratchet.
The two-month deferral ran November 2008 at September's leverage, saved
nothing and gave back December, which on the exponentials is below the
sign gate's ratchet; it bought April 2020 on the eight rows whose first
ask came into March and lost March on the two whose first ask came into
February, and it bought May and June 2025 on every row. And on sleeves
at unit trailing vol — the shipped sizing with the cap off, every sleeve
at the same forecast vol so the dollar budget is a risk budget — min
variance and HRP hand the unsized mix back to within 0.10 in raw-sleeve
terms, where three constant levels moved them 0.25 to 0.32 and the cap
0.05, and inverse vol and risk parity are within 0.04: the sizing
section 11 ran on moved those rules' dollars and not their book, and
the one rule whose book it moved is equal weight, 56% in the vol sleeve
at 6.4× uncapped and 51% at 5×, which is the +1.78.

Section 30 sweeps the size gate's threshold and cuts to the midpoint,
and finds half a sigma is the one-sigma gate on every row and two
sigmas is no gate at all. The sweep is one number a month — the smaller
of the two losses before it in estimator-sigma months is the largest
sigma at which the gate opens into it — and the ten pairs the frame can
see sit in three tiers: 2008's and April 2020 at 1.0 to 2.1, February
and March 2016 and March 2020 at 0.14 to 0.38, the basis-point pairs
under 0.08, with nothing between 0.38 and 1.00 on any row. So every
threshold from four tenths to one is section 29's gate, the one that
opens into March 2020 without opening into March 2022 is a fifth of a
sigma and takes February 2016 with it, and at two sigmas October 2008
is 1.0 to 1.8 sigma-months on eleven rows, so the gate never opens on
ten: it ran 2008 at September's 8.33× for the raw +0.35, 2020 at 10×
for the raw +0.98 with a −27% March, and the whole frame at a Sharpe
above the sized row's on eleven rows of twelve, at 16% to 21% of vol
and a −34% drawdown — what the sizing buys on this sleeve is vol and
drawdown, not Sharpe. The cut that stops at the midpoint is the first
rule in four sections above both the sign gate and the sized row in
2020, at twelve cells and eleven, and it is above them by holding more
into March, not less: April to December 2020 at twice the ask, +7.74%
raw with one basis-point loss, was worth more than March at 7.3× cost.
The halved cut is the sign gate at eight cells of twelve in 2008 and
within 0.03 of it on every frame Sharpe, since a cut by half floored at
the ask is the ask whenever the ask is over half. And on the span
section 11 was read on, the unit panel hands min variance and HRP's mix
back to within 0.08 of the unsized and moves equal weight's by 0.29, as
it did on the holdout; the 36-month std had the vol sleeve at 9.8% on a
10% target over those months, and the cap it never needed there was
worth 0.38 of Sharpe on the thirteen months after. Section 19's shipped
panel comes back to the digit on the four closed-form rules and to 2e-8
on the two SLSQP ones, which is the solver build and not the data.

[RESULTS.md](RESULTS.md) has the tables, the t-statistic that says in advance
which of those two regimes you are in, and the check that matters: the overlap
window contains no 2008 and no March 2020, which inflates the volatility sleeve's
Sharpe by 0.55 — all of it in the risk, almost none in the return the optimizer
actually acted on.

541 tests.

```bash
pip install -r requirements.txt
python -m pytest -q                 # 541 passed

# all of it together
python multi_strategy.py            # allocate across the sleeves, the headline result
python holdout.py                   # the thirteen months the main study never saw, and the window sweep
python holdout.py --estimator       # the sleeve sized on a root mean square and an EWMA, written beside the rest
python holdout.py --age             # the EWMA set by the mean age instead, and the momentum sleeve on the same estimators
python holdout.py --month           # the EWMA set by the weight on March 2020, and the four estimators through 2020 and 2022
python holdout.py --stress-2008     # the three losses of 2008 at the frames that reach them, and the level set on the first 36 months
python holdout.py --second-loss     # the cut that waits for the second loss, the level set on the std, and three sleeves at their own levels
python holdout.py --confirm         # the gate on the estimate and the deferred cut, the allocator on three constant levels, and the seed at 60 and 120
python holdout.py --size-gate       # the gate on the size of the loss and the two-month deferral, and the allocator on sleeves at unit trailing vol
python holdout.py --threshold-gate  # the size gate at half and two sigmas, the cut to the midpoint and by half, and the unit panel on the seen span

# the allocator
python run_optimization.py          # frontier, walk-forward, Black-Litterman, costs
python factor_study.py              # 50 large caps, where a covariance has 1,275 parameters
python hrp_study.py                 # hierarchical risk parity
python hrp_split_study.py           # and the flaw in its published algorithm

# the stat-arb sleeve
python sleeves/statarb/scan.py            # screen 4,950 pairs, trade the survivors
python sleeves/statarb/control.py         # trade the 4,020 the screen REJECTED, as a control
python -m sleeves.statarb.sector_study    # pick the universe by sector instead, and find it is worse
python -m sleeves.statarb.continuation_study # trade the sector as the sign of the trade instead
python -m sleeves.statarb.factor_study    # hedge every spread against the cross-section's first component
python -m sleeves.statarb.disjoint_study  # 50 pairs that share no names, 200 draws of each kind
python -m sleeves.statarb.book_hedge_study # hedge every pair against the rest of its book
python -m sleeves.statarb.reversal_hedge_study # hedge every pair against the cross-section's own reversal; sweep the sector cap
python -m sleeves.statarb.position_hedge_study # the same hedge on only while the pair is, at two betas, and scaled by the factor's vol
python -m sleeves.statarb.entry_hedge_study # the on-day ledger pair by pair, the hedge sized on the pair's own z-score, the vol scale on 5 and 10 days
python -m sleeves.statarb.timing_signal_study # the reversal portfolio traded on the share of spreads that are wide, and the ranks across the halves
python sleeves/statarb/screen_validity.py # the screen's 5% test rejects 15% of the time
python sleeves/statarb/survivorship.py    # the bias priced instead of admitted
python sleeves/statarb/walkforward.py     # refit the formation window, trade out of sample

# the volatility sleeve
python sleeves/volcarry/hedging_study.py  # sell and hedge an ATM call monthly since 2007
python -m sleeves.volcarry.remark_study   # the same hedge at today's vol, the true one, the strike's own, and capped
python -m sleeves.volcarry.sticky_study   # sticky strike proper, and a limit on how fast the delta may move
python -m sleeves.volcarry.boundary_study # the plain boundary where the data ends, a cap that may rise, a band on every gap
python -m sleeves.volcarry.spread_cost_study # a vol spread on every re-mark of the hedge vol, and the band at 6- and 12-month blocks
python -m sleeves.volcarry.remark_threshold_study # charge a re-mark only when it moves the hedge; the sale's spread on the same scale; the plain bootstrap
python -m sleeves.volcarry.stock_cost_study # the stock a re-mark trades at 1 and 5 bps beside the vol charge; the held arm on the plain vols; the band at a block of two
python -m sleeves.volcarry.vix_cost_study # the stock cost at k x VIX/20 beside the flat rows; the re-mark's ticket split from the re-hedge's; the held plain arm to 0.05; the bands on a second seed
python sleeves/volcarry/ssvi_study.py     # one arbitrage-free surface, not six smiles
python sleeves/volcarry/arbitrage_study.py # butterfly and calendar checks on real quotes

# the momentum sleeve
python -m sleeves.xsmom.momentum          # 12-1 momentum on the S&P 100, plain and sector-neutral

# the interactive pricer
python -m streamlit run streamlit_app.py
```

![Efficient frontier and out-of-sample growth](frontier.png)

## Results

| | |
|---|---|
| [RESULTS.md](RESULTS.md) | allocating across the sleeves, the blind spot in risk parity, and the one in 1/N |
| [notes/allocator.md](notes/allocator.md) | mean-variance, shrinkage, risk parity, CVaR, factor model, HRP — all out of sample |
| [notes/statarb.md](notes/statarb.md) | the cointegration screen, its control group, its size distortion, its survivorship bias |
| [notes/volcarry.md](notes/volcarry.md) | Black-Scholes from scratch, the SSVI surface, and what the hedge actually earns |
| [notes/interview-allocator.md](notes/interview-allocator.md) | how to talk about the allocator |

| [notes/interview-volcarry.md](notes/interview-volcarry.md) | how to talk about the options side |

The short version of all of it: the cointegration screen predicts almost
nothing out of sample and the sections after that measure why; the variance risk
premium is real and is the only thing here that reliably makes money; and the
optimizer loses to equal weighting on assets and beats it on strategies, for a
reason that reduces to a single t-statistic.

---

## How the three parts work

### The allocator

Given `n` assets with expected returns `μ` and covariance `Σ`, a portfolio with
weights `w` summing to 1 has expected return `wᵀμ` and variance `wᵀΣw`. Markowitz
picks the `w` that minimises variance for a given return; sweeping the return
target traces the **efficient frontier**.

The problem is that `μ` and `Σ` have to be estimated, and the optimizer treats
estimates as facts. With fifty assets a covariance matrix has 1,275 free
parameters and maybe a year of daily data to fit them with, so the optimizer
reliably finds the portfolio whose risk was *underestimated* by the sample — it
is an error-maximiser as much as a risk-minimiser. In notes/allocator.md the
sample covariance promises 9.2% risk and delivers 15.5%. Section 9 of that file
is what does and does not fix it, and the answer turns out to be a constraint
rather than a better estimator.

### The stat-arb sleeve

Two stocks are **cointegrated** if some linear combination of their prices is
stationary — the spread wanders but keeps coming back, so a wide spread is a
bet with a known direction. The Engle-Granger test regresses one on the other
and runs an ADF test on the residual.

Run it across every pair in the S&P 100 and 930 of 4,950 pairs pass at 5%. One
survives a Bonferroni correction. The mean out-of-sample Sharpe across the 930
is indistinguishable from zero, and the three sections after that one establish
why: a control group of the *rejected* pairs trades about as well, the screen's
nominal 5% test actually rejects 15% of the time, and the universe is today's
index members, so the left tail of the return distribution is missing entirely.
The usual fix — pick pairs by economic relationship instead of by a test — is
run on all 4,950 with GICS sector as the relationship, and comes out backwards:
the 585 same-sector pairs are the worse ones, with or without the screen,
because a two-sigma move between two competitors is the market re-ranking
them and does not come back, while a two-sigma move between two unrelated
names is mostly noise and does.
Traded as a sign rather than a filter — cross-sector pairs against the move,
same-sector pairs with it — the reading holds and is worth a quarter of a
percent a year gross, nothing net: a same-sector pair's gross edge is zero in
either direction, and the two books are 0.89 correlated, so the sector only
decides which side of the cross-section's reversal days a book of these 100
names is on.
Hedge the first principal component out of every spread and the tails go
(kurtosis 9.1 to 3.3) but the correlation stays at 0.87: the two books hold
the same names, because a book of pairs on a full cross-section with a shared
window is one 60-day reversal portfolio, and the sector sign only sizes a
fraction of its own short.
Take the partners away — 50 pairs with every name in exactly one, drawn 200
times — and the holdings are half as much a reversal portfolio (weight tilt
−0.73 to −0.40) while the P&L is still 0.74 correlated with it, the books
still correlate at 0.63 with a third of the shared names, and 4,900 extra
pairs turn out to remove 15% of the vol: the vol of a pairs book on one
cross-section is the cross-section's reversal days, in any names. The
sector sign holds on the pair-level book, in 68% of draws, on a spread of
gross Sharpe across draws (−0.31 to +0.48) wider than anything it moves.
Hedge every pair against the rest of its own book, then, and the hedge
turns out to be a scalar: 50 pairs on one cross-section load on each other
at a mean beta of 0.60 (the closed form from a pairwise correlation of
0.028 says 0.58), the per-pair hedge correlates at 0.9994 with "multiply
the book by 0.4", and the correlation with the reversal portfolio goes
from 0.75 to 0.72 while the April 2025 days get louder, not quieter. It
takes out the quiet part of each pair and pays 1.3% in tickets to do it.
Hedge every pair against the cross-section's own 60-day reversal portfolio
instead, at a trailing beta of 0.08, and this time it is the factor: the
correlation goes from 0.75 to 0.02, the vol falls by a third, kurtosis goes
from 7.2 to 1.9, 9 April 2025 is the best day in no draw at all, and the
gross Sharpe rises from +0.17 to +0.21 — while the net falls from +0.01 to
−0.35, because the deciles turn over half their notional a day and the
hedge's tickets (2.2%) exceed the book's own (1.65%). Sweeping the cap on
pairs per sector from 2 to 9 gives the sector gap its whole curve, +0.08 to
−0.16: the cross book's fall under a cap is the names it drops, not the
count, and the same-sector book's level is three pairs in sectors too small
to cap; without them it is −0.16 at every cap.
Turn that hedge on only while the pair holds a position, and the beta has
to change with it: the regression beta is the on-day loading times the
share of days on (0.079 against 0.148 at a share of 0.48, the identity
within 8% over every pair-fit), so a gate at the regression beta is half a
hedge that pays 59% of the tickets, and sized on the days it is on the gate
pays 113% of them and takes two thirds of the gross with it, +1.40% to
+0.60% over the span — because the reversal portfolio made +7.5% weighted
by the share of pairs on and −3.5% on the flat share, so what a pair earns
while it is on is the reversal, and the always-on hedge was being paid on
the flat days for shorting a losing trade. A beta scaled by the factor's
trailing 21-day vol arrives the day after the day it was for: 1.77 on 9
April 2025, which turns the raw book's best day into the worst in 66% of
draws.
Write that ledger pair by pair and the hedge takes a level, not a ranking:
it takes 64% of the book's gross summed over the on-days (66% on the whole
scan) and the rank correlation between a pair's gross Sharpe and its
residual Sharpe is +0.97, the scan's top decile goes from +0.92 to +0.90,
and the per-pair Sharpes are a normal with mean +0.07 and std 0.47 on a
standard error of 0.52, with 2.4% above two standard errors and 0.9%
below, which is what that normal gives — no pair has an edge the reversal
explains and none has one it does not. The z-score does not size the
hedge: the on-day loading is 0.16 at every |z|, and what rises with |z| is
the reversal portfolio's own return on those days, −2.9 bps a day when
spreads are narrow and +11.9 when they are wide, so a hedge sized at the
entry z-score is the gated hedge again and one that tracks |z| is worse on
both sides (gross +0.60% to −0.39%, net −0.72). A 5-day vol scale arrives
sooner, at a lag of 3 days against 7, and overshoots more, 4.44 on 10 April
2025 against 2.26, and its gross Sharpe is +0.34 because the bet it adds
to the hedge was paid on that one day's sign, at a kurtosis of 36.
Trade that timing signal as a position in the reversal portfolio itself and
the factor the hedge sections were short is a trade when the book's spreads
are wide and a loss when they are not: held, the portfolio is a gross
Sharpe of +0.04 on the 944 days and −0.20 net of 5 bps on the half of its
notional it turns over a day; long when the share of the 4,950 spreads
beyond |z| 2.5 the day before is above its trailing year and short when
below, it is +1.40 gross and +0.87 net, a hit rate of 55.5%, positive in
every year, +1.68 on the 191 days before the span, with a 21-day block
bootstrap's 5th percentile at +0.61 — the factor averages +18.7 bps a day
on the top tercile of days by that share and −4.1 and −13.6 on the other
two, an IC of +0.076 (t 2.3). The same-day share, which no position can
hold, has an IC of −0.16: the day the reversal pays is the day the spreads
close, which is the 0.16 loading seen from the other side. The gated hedge
was short 0.15 of the factor on exactly the days this signal is long it.
The ranks, meanwhile, do not hold: the Spearman between the first and
second half's per-pair residual Sharpes across the 4,950 pairs is +0.01,
and the first half's top decile averages the second half's mean.

### The volatility sleeve

Black-Scholes prices an option as the cost of replicating it by continuously
trading the underlying. Nobody hedges continuously, so the interesting question
is what the discrete hedge misses — and the answer is that it is not noise, it
is a bet on variance:

```
P&L  =  ∫ ½ Γ S² (σ²_implied − σ²_realized) dt
```

Sell a one-month ATM SPY call every month from 2007 and delta-hedge it daily and
implied volatility averages 20.0% against 16.2% realized. The seller earns 0.405
per $100 a month at a Sharpe of 2.20, and loses 2.675 in March 2020. The gamma
decomposition reproduces the realized P&L with r = 0.99, which is what makes
"a delta-hedged option is a bet on variance" a measurement rather than a slogan.

The Γ in that integral is the gamma at the vol in the delta, and which vol
that is turns out to matter more than the caveats said. Hedge at the vol the
path actually had and the P&L is the inception price gap to within a 0.22
hedging error, as the textbook promises — and that gap has a standard
deviation of 1.00 across months, so the "known" P&L is the most variable of
the three, −6.9 in March 2020 against −2.7 for the hedge that only knew the
33% it sold at. Re-marking the delta to each day's VIX, which a desk does and
which the write-up had assumed damps the tails, makes the worst month 60%
worse instead, because a higher vol pushes the delta of an out-of-the-money
short call back toward a half and the desk buys stock on the way down.
Marking to the strike's own vol off the fitted SPY skew instead of the
index's gets half of that back (−3.85), and only for the two weeks the
strike sits below the money; by expiry an at-the-money-three-weeks-ago
strike is on the call wing and its vol is above VIX, not below. Letting the
desk mark down and never up keeps the sold-at tail to the cent and adds a
cent a month of carry — the up-marks bought 0.005 of mean for 60% more tail.
Pinning the smile at the strike instead — sticky strike proper, the level
backed out of each day's VIX at the index's moneyness on the smile the call
was sold on — puts the strike's vol under VIX by the put wing in a sell-off,
lands March 2020 between the two (−3.25) and has the lowest std and best
Sharpe of any arm (0.631, 2.23); a limit on how fast the delta may move
gets half of March back and raises the std, because a slow hedge is a
reversal trade on a tape with −0.10 daily autocorrelation, and it slows the
right hedges by the same rule it slows the wrong ones (October 2008, −3.28).
The arm that ships is sticky strike with the last five days re-marked
plainly, so nothing reads the surface's extrapolated week, and never marked
above the vol the call was sold at: the sold-at arm's worst month (−2.70),
83% of months profitable against 80%, Sharpe 2.20 against 2.13, chosen by a
rule written before the run. Re-marking that week plainly on its own cost
half a point in the three months where the crash came in the last week
(September and November 2008, February 2020), because at VIX 35 a 6%-out call with five
days left still has a delta and the extrapolated smile said it did not; the
cap refuses those up-marks and takes the loss back.
The "eight days" that week was meant to stay clear of turned out to be
calendar days, so in time the five-day rule already was the boundary; but
the surface's shape is a power law in total variance, not in time, and on
that axis the smile is read below its data wherever the pinned level is
low, which is the last week of the spikes that stopped at 25 to 47 (a
level of 8 against a VIX of 20, six days out, in October 2018), not March
2020. The first count of days that reads nothing below the fitted range on
the whole tape is eight, and that arm now ships: std 0.630, Sharpe 2.22,
the same worst month, chosen by a rule with a paired block bootstrap in it
in place of the old 0.02 tie band. The bands are the finding. The shipped
arm's own Sharpe has a 90% band 1.3 wide, its 0.07 over the sold-at hedge
clears the band on the paired gap (ahead in 97% of draws) and its 0.03
over the plain week does not (63%), so the rule that picked between the
two sticky arms on a Sharpe was picking on a coin. A cap that may rise
with VIX binds on 13% of days and changes nothing, because the pinned
level sits under VIX on exactly the days VIX makes a new high.
No arm had paid anything for re-marking its hedge vol, so the next section
charges a half-spread in vol points on every day the vol in the delta
differs from the day before's, on the sale's own scale (VIX over 17.5)
through the option's vega at that day's mark, and the sold-at hedge, which
never re-marks, never pays. The whole edge is a hundredth of a vol point:
the shipped arm's 0.009 a month over the sold-at hedge, less than the 0.013
the sale's spread already costs, is gone at 0.011 of half-spread on the
mean and 0.018 on the Sharpe, the band on the gap holds zero at 0.02 and
sits entirely below it at 0.05, and at the 0.10 the sale pays every arm
that re-marks is 0.3 to 0.6 of Sharpe under the one that never does. The
charge lands where VIX is high, which is where the carry is, so the std
falls with it (December 2008, sold at 68, pays the most and earns the
most). The band on the gap to sold-at, re-run at six- and twelve-month
blocks, is 0.13 wide at all three with the shipped arm ahead in 97% of
draws at each, because the months the two arms differ in are small and do
not come in runs (lag-one autocorrelation -0.16), and the gap to the plain
week stays a coin at 63 to 67%; the sentence that said a twelve-month block
would widen every band is struck.
That charge was a tax on the number of days the vol changed, whatever the
change did, so the section after it charges a re-mark only when the delta
it implies moves the hedge by more than a threshold. The charge and the
move are on different days: vega is largest at the money, where a vol
change moves the delta least, and the two correlate at -0.16 across the
shipped arm's 3,062 re-marks, so at a hundredth of a hedge 79% of the
re-marks go and 85% of the charge, the breakeven to the sold-at hedge
moves from 0.011 to 0.072 of a vol point (still under the 0.10 the sale
pays, where the band on the gap holds zero either side), and all five of
March 2020's re-marks turn out to have moved the delta by under 0.0025,
so the whole 0.431 that month was for marks that did nothing. An arm that
keeps its mark until a new one would move the hedge by 0.01 re-marks on 3
days a month instead of 13 and is the shipped arm on every summary line
(Sharpe 2.205 against 2.201, the same std and worst month): the edge was
never in the re-marks. The sale, put on the same scale, survives 3.1 vol
points of spread where the hedge choice survives a hundredth, a ratio of
287, and since the sale's spread is the same dollars off every arm it
cannot pick between hedges at all. The plain one-month bootstrap the last
section said would give the same band gives a wider one, 0.152 against
0.132, with the shipped arm ahead in 95% of draws rather than 97% and zero
inside the 95% band, because the gap's months anti-correlate at lag one
and a block keeps the month that gives back with the month that took;
that sentence is struck too.
The cost that had been "next" for three sections is the stock a re-mark
trades, the delta move it implies times spot times the basis points the
first study charged every share, and the section after charges it through
`delta_hedge()` on all five arms. A hundredth of a vol point on the mark is
ten basis points on that stock: the shipped arm's re-marks trade 0.0008 a
month per bp, and the 0.011 vol points its edge survived is 10.9 bps on it,
so the 0.10 the sale pays was 99 bps charged on a desk that pays 1 to 5.
The sticky arms trade 2% more stock than the sold-at hedge (2.37 shares a
month against 2.32), less than their re-marks trade on their own because
the re-mark's trade and the spot's partly cancel, so the edge is gone at
18 bps on the mean and on the Sharpe, a point past the 17 at which the
sleeve's own mean is zero: the stock cost is the sleeve's and cannot pick
between hedges, where the vol charge picked between them at 0.011 and the
sale survived 3.12. At 1 and 2 bps the band on the gap still clears zero;
at 5 it holds it, with the shipped arm ahead in 92% of draws. The cost
lands on the months that stay at the strike, not the loud ones: March 2020
trades 1.7 shares against 2.4 and the spike months pay 0.79 of the rest,
because a crash takes the call away from the strike and the hedge stops
trading. The held arm run on the plain vols, where no cap holds the mark,
re-marks on 5 days a month instead of 20 and is the plain arm on every
line (Sharpe 2.169 against 2.166) including March 2020 at -3.28, so a
threshold under 0.05 does not replace the cap; and the band at a block of
two is 0.135 wide, within 0.003 of the block-3 band's 0.132, so the
narrowing from the plain 0.152 is a lag-one effect in place by a block of
two.
The section after charges the stock on the sale's scale, k times VIX over
20 basis points on each day's shares, and finds the scale is the flat one
on average: the shipped arm's shares trade at a turnover-weighted VIX of
19.4 against the tape's 19.7, the breakeven to sold-at is 18.7 against
18.1 and the sleeve's own is 17.4 against 16.9, a point past on either
scale. The cost does move to the loud months (correlation +0.83 with the
sold VIX, the spike months 1.15 times the rest instead of 0.79), but the
shares a crash month trades are traded before the crash: 98% of March
2020's turnover is in its first ten days at VIX 32 to 55, so the month
pays 2.1 flat bps per k and not the 2.9 its average VIX of 58 says, and
the std falls faster than it did flat because the loud months are the
carry months. The same section splits each day's trade into the spot
move's part and the re-mark's and charges them as two tickets instead of
one: the spot part is the sold-at hedge's turnover to a hundredth of a
basis point, the re-mark's part is all the extra, and on one ticket 42%
of it nets away, so on two tickets the exchange rate is 10 bps per
hundredth of a vol point (one ticket 17) and the shipped arm's breakeven
is 10.7 bps, six under the sleeve's own: on two tickets the stock cost
can pick between hedges, on one it cannot. The held plain arm between
0.02 and 0.05 keeps exactly one March 2020 mark from 0.025 to 0.045, the
40.7 of March 9, and is at -3.379 there, worse than the plain arm's
-3.244, with a Sharpe down to 2.073; the cap, not the threshold, is what
makes March -2.70. And a second seed on every block band is the first to
within 0.002, with nine seeds putting the block-2 and block-3 widths at
0.1345 and 0.1309 on a seed standard deviation of 0.003 and no seed of
nine at any block of two or more with zero inside the band, where the
plain band holds zero on four seeds of nine.

That P&L series is what `multi_strategy.py` allocates, and the March 2020 number
is the one section 4 of RESULTS.md is about.
