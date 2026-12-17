"""Allocating across the two sleeves, which is the job the optimizer was built for.

Usage:  python multi_strategy.py [--quick]
Verify with:  pytest tests/test_multi_strategy.py

Every result in notes/allocator.md tests the optimizer on ASSETS - five ETFs,
then fifty large caps. That is not what a risk allocator is for. Its purpose is
combining return streams that are not very correlated with each other, and
correlated assets are the one input that guarantees it nothing: when everything
in the book is 85% correlated with the market, no weighting can diversify away
a risk that is not there to diversify.

So the standing result of that file - that equal weighting beats mean-variance
out of sample, at every estimation window tested - has always had an obvious
rejoinder. Of course it does. You never gave it anything worth optimizing.

This repository now contains two things worth optimizing, and they came from
the other two projects that merged into it:

  statarb    930 cointegrated equity pairs, long one leg and short the other,
             market-neutral by construction. notes/statarb.md.
  volcarry   sell a one-month at-the-money SPY call every month and delta-hedge
             it daily, which is the variance risk premium. notes/volcarry.md.

One is long volatility-of-spreads and the other is short volatility outright.
There is no reason for them to be correlated and they are not. If the optimizer
cannot earn its keep here, the rejoinder is dead and the standing result is the
real one.

The answer turns out to be yes, for the first time in this repository, and the
reason is not the one the diversification argument predicts. It is that one of
the two sleeves does not make money, mean-variance can see that and the
risk-based methods cannot - because risk parity, inverse volatility and HRP
never look at returns at all, and the sleeve that loses money is also the one
with the lower volatility, so they allocate *toward* it. Section 3 has the
numbers and section 4 has the test that says in advance which regime you are in.

Frequency and sample. The volatility sleeve is genuinely monthly: one
non-overlapping trade per month, so its P&L series has 12 independent
observations a year and no autocorrelation to argue about. The stat-arb sleeve
is daily and gets compounded to monthly to match. The overlap is what it is -
four years, around 48 months - which is a thin sample for estimating a
covariance matrix, and that is stated rather than worked around. It is also
exactly the regime notes/allocator.md section 9 is about, so a thin sample is
the honest test rather than a caveat on one.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.hrp import hrp_weights
from src.optimizer import max_sharpe_weights, min_variance_weights
from src.risk_parity import (equal_risk_contribution_weights,
                             inverse_vol_weights, ledoit_wolf_alpha,
                             shrink_covariance)

MONTHS_PER_YEAR = 12
LOOKBACK_MONTHS = 24     # trailing window the walk-forward estimates on
# Half-spreads on the option, in vol points, for section 7. 0.10 is the
# sleeve's own default and roughly SPY's front-month market; the rest run out
# to 8.00, which is eighty times that and not a market anyone has seen, in
# order to find where the conclusion actually breaks rather than to propose it.
SPREAD_VOL_SWEEP = (0.0, 0.10, 0.25, 0.50, 1.00, 2.00, 4.00, 8.00)
SLEEVES = ("statarb", "volcarry")
OUT = "results/multi_strategy.json"


# ---------- the two sleeves' return streams ----------

def statarb_monthly(path: str = "sleeves/statarb/results/portfolio.json") -> pd.Series:
    """Monthly returns of the equal-weight 930-pair book.

    Read from the sleeve's own committed output rather than recomputed, so this
    file cannot quietly disagree with notes/statarb.md about what the sleeve
    did. The equity curve there is the equal-weight book, which is that
    project's headline portfolio and the only one it reports a full series for.
    """
    with open(path) as fh:
        equity = json.load(fh)["equity"]
    series = pd.Series({pd.Timestamp(d): float(v) for d, v in equity}).sort_index()
    monthly = series.resample("ME").last()
    return monthly.pct_change().dropna()


def volcarry_monthly(start: str = "2007-01-01", end: str = "2024-12-31",
                     cache: str | None = None,
                     spread_vol_pts: float | None = None,
                     vix_anchor: float | None = -1.0) -> pd.Series:
    """Monthly P&L of the delta-hedged short call, as a return.

    hedging_study reports P&L per $100 of underlying, which is already a return
    on a notional - dividing by 100 is the whole conversion. That notional is a
    choice, and it is the one the sleeve's own write-up uses, so the Sharpe here
    matches the Sharpe there and the two files cannot drift.

    spread_vol_pts : half the option's bid-ask in vol points, charged on the
        monthly sale. Defaults to the sleeve's own OPTION_SPREAD_VOL_PTS so
        this file and hedging_study cannot disagree about what the sleeve
        costs. Section 6 sweeps it, including 0, which is the mid-market
        series the first version of this study used.

        This matters because the two sleeves were NOT cost-matched. statarb
        charges bid-ask on every share it trades; volcarry charged hedging
        costs in basis points but sold the option itself at the mid. Comparing
        a sleeve that pays its spreads against one that does not overstates
        the gap between them by an amount nobody had measured.

    vix_anchor : the VIX level at which that half-spread is the quoted one.
        Set, the spread is proportional to the level of volatility, which is
        how an options market actually widens. None gives the constant spread
        section 7 sweeps. The sentinel -1.0 means "the sleeve's own shipped
        anchor", so that a caller who says nothing gets the realistic setting
        while a caller who means the constant can still ask for it - None is a
        real value here, not an absence, which is why the default cannot be it.

    Cached because it is the only part of this study that needs the network,
    and a cached file means the walk-forward is reproducible after Yahoo
    changes its mind about something. The cache name carries the spread, so
    changing it does not silently read back a series priced differently.
    """
    from sleeves.volcarry.hedging_study import (OPTION_SPREAD_VIX_ANCHOR,
                                                OPTION_SPREAD_VOL_PTS, load,
                                                months, trade)

    if spread_vol_pts is None:
        spread_vol_pts = OPTION_SPREAD_VOL_PTS
    if vix_anchor == -1.0:
        vix_anchor = OPTION_SPREAD_VIX_ANCHOR
    if cache is None:
        tag = f"{spread_vol_pts:g}".replace(".", "p")
        if vix_anchor is not None:
            tag += f"_vix{vix_anchor:g}".replace(".", "p")
        cache = f"results/volcarry_monthly_sp{tag}.csv"

    if os.path.exists(cache):
        frame = pd.read_csv(cache, index_col=0, parse_dates=True)
        return frame["ret"]

    data = load()
    data = data.loc[start:end]
    rows = [trade(window, option_spread_vol_pts=spread_vol_pts,
                  option_spread_vix_anchor=vix_anchor)
            for window in months(data)]
    frame = pd.DataFrame(rows).set_index("date")
    series = (frame["pnl"] / 100.0).rename("ret")
    series.index = series.index.to_period("M").to_timestamp("M")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    series.to_frame().to_csv(cache)
    return series


def sleeve_panel(**kwargs) -> pd.DataFrame:
    """Both sleeves on one monthly index, over the months both existed.

    The intersection is taken on the month, not forward-filled. A sleeve that
    was not running has no return, and carrying the last one forward would
    invent a flat month and flatter the volatility estimate.
    """
    statarb = statarb_monthly()
    volcarry = volcarry_monthly(**kwargs)
    statarb.index = statarb.index.to_period("M").to_timestamp("M")
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    panel = pd.DataFrame({"statarb": statarb, "volcarry": volcarry}).dropna()
    return panel


# ---------- the allocators ----------

def allocators(shrink: bool = True) -> dict:
    """Every weighting scheme in this repository, on a common signature.

    Each takes (mu, cov) and returns weights, whether or not it uses mu. That
    the risk-based four ignore it is the point of section 3, so they take it and
    throw it away rather than having a different signature that hides the fact.
    """
    return {
        "equal weight": lambda mu, cov: np.ones(len(mu)) / len(mu),
        "inverse vol": lambda mu, cov: inverse_vol_weights(cov),
        "risk parity": lambda mu, cov: equal_risk_contribution_weights(cov),
        "HRP": lambda mu, cov: hrp_weights(cov),
        "min variance": lambda mu, cov: min_variance_weights(cov),
        "max Sharpe": lambda mu, cov: max_sharpe_weights(mu, cov),
    }


def estimate(train: pd.DataFrame, shrink: bool = True) -> tuple:
    """Annualized mean and covariance from a trailing window.

    Ledoit-Wolf shrinkage is on by default because notes/allocator.md section 9
    is about what an unshrunk covariance does to a small sample, and 24 months
    of a 2x2 is a small sample. With two assets there are three parameters, so
    the shrinkage barely bites - reported anyway, so nobody has to guess.
    """
    values = train.to_numpy(dtype=float)
    mu = values.mean(axis=0) * MONTHS_PER_YEAR
    cov = np.cov(values, rowvar=False, ddof=1) * MONTHS_PER_YEAR
    if shrink:
        cov = shrink_covariance(cov, ledoit_wolf_alpha(values))
    return mu, cov


def walk_forward(panel: pd.DataFrame, lookback: int = LOOKBACK_MONTHS,
                 shrink: bool = True) -> dict:
    """Estimate on the trailing window, hold for one month, repeat.

    Nothing here sees a return before it has to allocate against it, which is
    the only configuration in which a comparison between allocators means
    anything. The first `lookback` months are spent estimating and are not
    traded by anybody, so every scheme is measured on an identical sample.
    """
    schemes = allocators()
    realized = {name: [] for name in schemes}
    weights = {name: [] for name in schemes}
    dates = []

    for i in range(lookback, len(panel)):
        train = panel.iloc[i - lookback:i]
        nxt = panel.iloc[i].to_numpy(dtype=float)
        mu, cov = estimate(train, shrink=shrink)
        dates.append(panel.index[i])
        for name, fn in schemes.items():
            w = np.asarray(fn(mu, cov), dtype=float)
            realized[name].append(float(w @ nxt))
            weights[name].append(w)

    out = {}
    for name in schemes:
        series = pd.Series(realized[name], index=dates)
        w = np.array(weights[name])
        out[name] = {
            **performance(series),
            "mean_weight": dict(zip(panel.columns, w.mean(axis=0).round(4))),
            "weight_on_statarb": float(w[:, list(panel.columns).index("statarb")].mean()),
        }
    return {"months_traded": len(dates), "first": str(dates[0].date()),
            "last": str(dates[-1].date()), "schemes": out}


def performance(monthly: pd.Series) -> dict:
    """Annualized return, volatility, Sharpe and worst month."""
    mean = float(monthly.mean()) * MONTHS_PER_YEAR
    vol = float(monthly.std(ddof=1)) * np.sqrt(MONTHS_PER_YEAR)
    return {
        "ann_return": mean,
        "ann_vol": vol,
        "sharpe": mean / vol if vol > 0 else 0.0,
        "worst_month": float(monthly.min()),
        "hit_rate": float((monthly > 0).mean()),
    }


# ---------- the test that says which regime you are in ----------

def return_gap_tstat(panel: pd.DataFrame) -> dict:
    """How confidently the two sleeves' mean returns can be told apart.

    This is the number that decides whether an optimizer has anything to work
    with. Mean-variance beats equal weighting exactly when the difference in
    expected return is large relative to the error on estimating it; when the
    t-statistic is under 1 the optimizer is allocating on noise, which is the
    situation in notes/allocator.md and the reason equal weighting wins there.

    Welch's t-test rather than a paired one, because the two sleeves are not
    two measurements of the same thing - they are independent strategies, which
    is the entire premise of combining them, and the correlation reported
    beside it is the check on that premise.
    """
    a, b = panel["statarb"], panel["volcarry"]
    diff = float(b.mean() - a.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    return {
        "monthly_gap": diff,
        "annualized_gap": diff * MONTHS_PER_YEAR,
        "std_error": se,
        "tstat": diff / se if se > 0 else 0.0,
        "correlation": float(a.corr(b)),
        "n_months": int(len(panel)),
    }


def diversification_ratio(panel: pd.DataFrame) -> float:
    """Weighted average sleeve volatility divided by the equal-weight book's.

    1.0 means combining them bought nothing. With non-negative correlations the
    square root of the number of sleeves - 1.41 for two - is the ceiling, and it
    is reached only at exactly zero correlation and equal volatility. Genuinely
    negative correlation can exceed it without limit, which is worth stating
    because two hedged strategies can be anti-correlated and a ratio of 4 would
    otherwise look like a bug.
    """
    w = np.ones(panel.shape[1]) / panel.shape[1]
    vols = panel.std(ddof=1).to_numpy(dtype=float)
    cov = np.cov(panel.to_numpy(dtype=float), rowvar=False, ddof=1)
    return float((w @ vols) / np.sqrt(w @ cov @ w))


def window_bias(cache: str | None = None,
                overlap: pd.DataFrame | None = None,
                spread_vol_pts: float | None = None) -> dict:
    """What the overlap window leaves out of the volatility sleeve's history.

    This is the check that decides whether section 2 is a result or an artifact.
    The stat-arb sleeve only exists from 2021, so the two sleeves overlap over
    2021-2024 - and 2021-2024 contains no 2008 and no March 2020. Selling
    volatility is a strategy whose entire risk is in months like those. Its own
    write-up records losing 2.675 per $100 in March 2020, against a mean month
    of +0.405.

    So the sleeve is being judged on a window chosen by the OTHER sleeve's
    start date, which is a selection effect even though nobody selected it. The
    comparison below is the size of it. If the full-history Sharpe is far below
    the overlap-window Sharpe, then section 2's answer is partly a statement
    about 2021-2024 rather than about allocation, and the write-up has to say so.

    Costs come from the same place the panel's do. This read the mid-market
    cache by default until the option spread existed, which made section 5
    quote a different sleeve from section 1 - a small inconsistency, and the
    kind that is invisible once it is in a table.
    """
    full = volcarry_monthly(cache=cache, spread_vol_pts=spread_vol_pts)
    full.index = full.index.to_period("M").to_timestamp("M")
    window = full if overlap is None else full.loc[overlap.index]
    excluded = full.drop(window.index, errors="ignore")
    worst = excluded.nsmallest(3) if len(excluded) else pd.Series(dtype=float)
    return {
        "full": {"n_months": int(len(full)), **performance(full)},
        "overlap": {"n_months": int(len(window)), **performance(window)},
        "worst_excluded": {str(d.date()): float(v) for d, v in worst.items()},
        "sharpe_inflation": (performance(window)["sharpe"]
                             - performance(full)["sharpe"]),
    }


def lookback_sensitivity(panel: pd.DataFrame,
                         lookbacks=(12, 18, 24, 30)) -> list[dict]:
    """Does max Sharpe keep winning as the estimation window changes?

    A single window is a single draw. notes/allocator.md makes the same move
    for the same reason: its headline result is quoted as holding at every
    window tested, which is a much stronger claim than holding at one.
    """
    rows = []
    for lb in lookbacks:
        if len(panel) - lb < 6:
            continue
        result = walk_forward(panel, lookback=lb)
        rows.append({
            "lookback": lb, "months_traded": result["months_traded"],
            **{name: r["sharpe"] for name, r in result["schemes"].items()},
        })
    return rows


def volcarry_detail(start: str = "2007-01-01", end: str = "2024-12-31",
                    spread_vol_pts: float | None = None,
                    vix_anchor: float | None = -1.0,
                    cache: str | None = None) -> pd.DataFrame:
    """Every month's trade, not just its return.

    volcarry_monthly() throws away everything but the P&L, which is all the
    allocator needs. Section 8 needs the premium sold and the spread paid side
    by side, because the question there is what the cost is as a FRACTION of
    the exposure and that ratio is not recoverable from the return alone.
    """
    from sleeves.volcarry.hedging_study import (OPTION_SPREAD_VIX_ANCHOR,
                                                OPTION_SPREAD_VOL_PTS, load,
                                                months, trade)

    if spread_vol_pts is None:
        spread_vol_pts = OPTION_SPREAD_VOL_PTS
    if vix_anchor == -1.0:
        vix_anchor = OPTION_SPREAD_VIX_ANCHOR
    if cache is None:
        tag = f"{spread_vol_pts:g}".replace(".", "p")
        if vix_anchor is not None:
            tag += f"_vix{vix_anchor:g}".replace(".", "p")
        cache = f"results/volcarry_detail_sp{tag}.csv"

    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    data = load().loc[start:end]
    frame = pd.DataFrame([
        trade(window, option_spread_vol_pts=spread_vol_pts,
              option_spread_vix_anchor=vix_anchor)
        for window in months(data)]).set_index("date")
    keep = ["implied", "half_spread", "spread_cost", "premium", "pnl"]
    frame = frame[keep]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    frame.to_csv(cache)
    return frame


# ---------- 8. the spread is not the same width every month ----------

def spread_comovement(lookback: int = LOOKBACK_MONTHS,
                      anchor: float | None = None,
                      terciles: int = 3) -> dict:
    """What it costs this sleeve that an options market widens when vol rises.

    Section 7 bounded the LEVEL of the option spread. It left the shape of the
    objection standing, in its own words: "the spread is a constant, and a real
    one widens in exactly the months this sleeve is most exposed." That is the
    uncomfortable version, because it says the cost and the risk arrive
    together, and a sweep over constants cannot see it.

    The fix is one line in the sleeve - charge `spread * VIX / anchor` instead
    of `spread` - and then the same decomposition the market-simulation repo
    uses on its order book, for the same reason: a cost that moves with the
    market has a LEVEL and a CO-MOVEMENT, and conflating them is how a small
    effect gets written up as a large one. So three series:

      - constant: the shipped 0.10 on every month.
      - proportional: 0.10 at the anchor, 0.39 in March 2020, 0.07 in 2017.
      - level-matched: a CONSTANT spread set to the proportional series' own
        realized average. Same average cost, none of the timing. Whatever this
        one fails to explain is what the co-movement is actually worth.

    The tercile table is the part worth reading. It reports the spread as a
    share of the premium sold, which is the only form in which the two models
    can be compared honestly - the sleeve's exposure is not constant either.
    """
    from sleeves.volcarry.hedging_study import (OPTION_SPREAD_VIX_ANCHOR,
                                                OPTION_SPREAD_VOL_PTS)

    anchor = OPTION_SPREAD_VIX_ANCHOR if anchor is None else anchor
    spread = OPTION_SPREAD_VOL_PTS

    proportional = volcarry_detail(vix_anchor=anchor)
    matched = float(proportional["half_spread"].mean())

    variants = {
        "mid": {"spread_vol_pts": 0.0, "vix_anchor": None},
        "constant": {"spread_vol_pts": spread, "vix_anchor": None},
        "proportional": {"spread_vol_pts": spread, "vix_anchor": anchor},
        "level_matched": {"spread_vol_pts": matched, "vix_anchor": None},
    }

    out = {"anchor": anchor, "spread_vol_pts": spread,
           "matched_constant": matched, "rows": {}}
    for name, kwargs in variants.items():
        panel = sleeve_panel(**kwargs)
        schemes = walk_forward(panel, lookback=lookback)["schemes"]
        gap = return_gap_tstat(panel)
        out["rows"][name] = {
            # Realized average width, not the parameter: for the proportional
            # row those are different numbers and the average is the one that
            # makes the four rows comparable.
            "half_spread": (matched if name in ("proportional", "level_matched")
                            else kwargs["spread_vol_pts"]),
            "volcarry": performance(panel["volcarry"]),
            "annualized_gap": gap["annualized_gap"],
            "gap_tstat": gap["tstat"],
            "correlation": gap["correlation"],
            "max_sharpe": schemes["max Sharpe"]["sharpe"],
            "w_statarb_max_sharpe": schemes["max Sharpe"]["weight_on_statarb"],
            "w_statarb_inverse_vol": schemes["inverse vol"]["weight_on_statarb"],
        }

    # The cost as a share of what was sold, by how volatile the month was.
    constant = volcarry_detail(vix_anchor=None)
    buckets = pd.qcut(proportional["implied"], terciles,
                      labels=[f"t{i + 1}" for i in range(terciles)])
    out["by_vol"] = []
    for label, index in proportional.groupby(buckets, observed=True).groups.items():
        prop, const = proportional.loc[index], constant.loc[index]
        out["by_vol"].append({
            "bucket": str(label),
            "months": len(index),
            "mean_vix": float(prop["implied"].mean() * 100),
            "mean_premium": float(prop["premium"].mean()),
            "proportional_half_spread": float(prop["half_spread"].mean()),
            "proportional_share_of_premium":
                float((prop["spread_cost"] / prop["premium"]).mean()),
            "constant_share_of_premium":
                float((const["spread_cost"] / const["premium"]).mean()),
        })
    return out


def print_spread_comovement(study: dict) -> None:
    rows = study["rows"]
    print("\n8. AND THE SPREAD IS NOT THE SAME WIDTH EVERY MONTH")
    print("   Section 7 bounded how WIDE the spread is. This is about when it "
          "is wide: the")
    print(f"   half-spread becomes {study['spread_vol_pts']:.2f} vol points at "
          f"VIX {study['anchor']:.1f} and scales with VIX from there.")
    print(f"\n{'spread charged':>23} {'avg half-spread':>16} "
          f"{'volcarry ret':>13} {'sharpe':>7} {'gap t':>7} "
          f"{'w(statarb) MV':>14}")
    labels = {"mid": "mid (none)", "constant": "constant",
              "proportional": "proportional to VIX",
              "level_matched": "constant, level-matched"}
    for key in ("mid", "constant", "proportional", "level_matched"):
        r = rows[key]
        print(f"{labels[key]:>23} {r['half_spread']:>16.4f} "
              f"{r['volcarry']['ann_return']:>12.2%} "
              f"{r['volcarry']['sharpe']:>7.2f} {r['gap_tstat']:>7.2f} "
              f"{r['w_statarb_max_sharpe']:>13.0%}")

    print("\n   Cost as a share of the premium sold, by how volatile the "
          "month was:")
    print(f"\n{'months':>8} {'avg VIX':>9} {'premium':>9} "
          f"{'half-spread':>12} {'proportional':>13} {'constant':>10}")
    for b in study["by_vol"]:
        print(f"{b['months']:>8} {b['mean_vix']:>9.1f} "
              f"{b['mean_premium']:>9.2f} "
              f"{b['proportional_half_spread']:>12.3f} "
              f"{b['proportional_share_of_premium']:>12.2%} "
              f"{b['constant_share_of_premium']:>9.2%}")

    shares = [b["proportional_share_of_premium"] for b in study["by_vol"]]
    print("\n   That second-to-last column is flat to four decimal places, "
          "and it is the")
    print("   whole answer. The premium scales with volatility and so does "
          "the spread, so")
    print(f"   the cost is {np.mean(shares):.2%} of what was sold in every "
          "regime. The constant spread")
    print("   is the one that is regime-dependent: "
          f"{study['by_vol'][0]['constant_share_of_premium']:.2%} of premium in "
          "the calm third and")
    print(f"   {study['by_vol'][-1]['constant_share_of_premium']:.2%} in the "
          "loud third, so it overcharges quiet months and")
    print("   undercharges exactly the ones the sleeve has most on.")

    prop, matched = rows["proportional"], rows["level_matched"]
    const = rows["constant"]
    print("\n   So the honest answer to the objection is that it is real and "
          "it is small.")
    print(f"   Return goes {const['volcarry']['ann_return']:.2%} to "
          f"{prop['volcarry']['ann_return']:.2%} and the gap t-stat "
          f"{const['gap_tstat']:.2f} to {prop['gap_tstat']:.2f}.")
    print("   A constant spread at the same average width gives "
          f"{matched['volcarry']['ann_return']:.2%} and "
          f"{matched['gap_tstat']:.2f},")
    print("   so essentially all of the difference is the average width and "
          "not the timing.")
    print("\n   Worth contrasting with the order-book repo, where the same "
          "question came out")
    print("   the other way: there the strategy's size was fixed and the "
          "depth moved, so 81%")
    print("   of the extra cost was the co-movement. Here the exposure moves "
          "with the same")
    print("   variable the cost does, and they cancel. Cost co-movement bites "
          "when your")
    print("   position size does not co-move with it.")


# ---------- 9. a third sleeve, so that "allocation" is more than one number ----------

def xsmom_monthly(path: str = "results/xsmom_monthly.json") -> pd.Series:
    """Monthly net returns of the momentum sleeve, from its committed output.

    Same arrangement as statarb_monthly: read the sleeve's own results file
    rather than recompute, so this study and sleeves/xsmom/momentum.py cannot
    disagree about what the sleeve did. `python -m sleeves.xsmom.momentum`
    rewrites the file.
    """
    from sleeves.xsmom.momentum import read_results

    series = read_results(path)["net"].rename("xsmom")
    series.index = series.index.to_period("M").to_timestamp("M")
    return series


def three_sleeve_panel(**kwargs) -> pd.DataFrame:
    """The two-sleeve panel with the momentum sleeve joined on the month."""
    panel = sleeve_panel(**kwargs)
    return pd.concat([panel, xsmom_monthly()], axis=1).dropna()


def weighted_diversification_ratio(panel: pd.DataFrame,
                                   w: np.ndarray) -> float:
    """diversification_ratio at an arbitrary weight vector, not only 1/N."""
    w = np.asarray(w, dtype=float)
    vols = panel.std(ddof=1).to_numpy(dtype=float)
    cov = np.cov(panel.to_numpy(dtype=float), rowvar=False, ddof=1)
    return float((w @ vols) / np.sqrt(w @ cov @ w))


def momentum_crashes(xsmom: pd.Series, n: int = 3) -> list[dict]:
    """The sleeve's worst months, with what the market did before and during.

    Momentum does not lose money in a crash. It loses money in the month the
    crash reverses, because by then the short leg is full of the names that
    fell hardest, which are the names that bounce hardest. Daniel and
    Moskowitz (2016) call it a momentum crash and it is the one risk the
    strategy is famous for. This table is the check that the sleeve built
    here has the same scar in the same place: each of its worst months should
    be a rally month that followed a drawdown.
    """
    from sleeves.xsmom.momentum import load_universe, monthly_prices

    market = monthly_prices(load_universe()).pct_change(fill_method=None).mean(axis=1)
    market.index = market.index.to_period("M").to_timestamp("M")
    rows = []
    for date, ret in xsmom.nsmallest(n).items():
        i = market.index.get_loc(date)
        before = float((1 + market.iloc[max(0, i - 3):i]).prod() - 1)
        rows.append({"month": f"{date:%Y-%m}", "xsmom": float(ret),
                     "market_that_month": float(market.iloc[i]),
                     "market_prior_3m": before})
    return rows


def third_sleeve_study(lookback: int = LOOKBACK_MONTHS) -> dict:
    """What a third return stream does to every conclusion above.

    Two sleeves is not a portfolio. With two, every allocator is choosing one
    number - the weight on the first sleeve - and the covariance matrix has
    one off-diagonal entry, so the difference between a risk-parity book and
    an inverse-volatility book, or between HRP and anything, is nearly
    definitional. The criticism of including HRP at all was fair: a
    clustering algorithm with two things to cluster is not clustering.

    sleeves/xsmom/ is the cheapest third stream this repository could build.
    It is cross-sectional momentum on the same 102 names the pairs scan
    screens, which is deliberate: the stat-arb sleeve is long the lagging
    leg of a pair and short the leading leg, and the momentum sleeve is long
    the leaders and short the laggards. They are opposite bets on relative
    performance inside one universe, and the correlation below says how far
    that goes.

    Three things are measured. The sleeve on its own, over its full history.
    Then the overlap panel - the same 46 months as section 1, because the
    stat-arb sleeve's start date still decides the window. Then the walk-
    forward from section 2 again with three columns, which is the first time
    in this repository that it has a covariance structure to react to.
    """
    full = xsmom_monthly()
    panel = three_sleeve_panel()
    two = panel[list(SLEEVES)]
    result = walk_forward(panel, lookback=lookback)
    reference = walk_forward(two, lookback=lookback)

    inv_vol = inverse_vol_weights(np.cov(panel.to_numpy(dtype=float),
                                         rowvar=False, ddof=1))
    return {
        "full_history": {"first": f"{full.index[0]:%Y-%m}",
                         "last": f"{full.index[-1]:%Y-%m}",
                         "months": int(len(full)),
                         **performance(full)},
        "by_year": {int(y): float(v) for y, v
                    in full.groupby(full.index.year).sum().items()},
        "crashes": momentum_crashes(full),
        "overlap": {"first": str(panel.index[0].date()),
                    "last": str(panel.index[-1].date()),
                    "n_months": int(len(panel)),
                    "sleeves": {c: performance(panel[c]) for c in panel.columns},
                    "correlation": {a: {b: float(panel[a].corr(panel[b]))
                                        for b in panel.columns}
                                    for a in panel.columns}},
        "diversification_ratio": {
            "two_sleeves_equal": diversification_ratio(two),
            "three_sleeves_equal": diversification_ratio(panel),
            "three_sleeves_inverse_vol":
                weighted_diversification_ratio(panel, inv_vol),
            "ceiling_three": float(np.sqrt(3)),
        },
        "walk_forward": result,
        "two_sleeve_reference": {
            name: {"sharpe": r["sharpe"], "ann_vol": r["ann_vol"]}
            for name, r in reference["schemes"].items()},
    }


def print_third_sleeve(study: dict) -> None:
    full = study["full_history"]
    print("\n9. A THIRD SLEEVE: CROSS-SECTIONAL MOMENTUM ON THE SAME 102 NAMES")
    print(f"   Full history {full['first']} to {full['last']}, "
          f"{full['months']} months, net of 10 bps a side:")
    print(f"   {full['ann_return']:+.2%} a year at {full['ann_vol']:.2%} "
          f"vol, Sharpe {full['sharpe']:.2f}, worst month "
          f"{full['worst_month']:.2%}")

    years = study["by_year"]
    print("\n   By calendar year:")
    line = "   " + "  ".join(f"{y}" for y in years)
    print(line)
    print("   " + "  ".join(f"{v:+.0%}".rjust(4) for v in years.values()))
    signs = [np.sign(v) for v in years.values()]
    flips = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    print(f"   The sign flips {flips} times in {len(signs) - 1} year-to-year "
          "steps. A twelve-month signal on a\n   hundred names is one bet a "
          "year, and in mega-caps that bet keeps reversing.")

    print("\n   Its three worst months, with what the market did around them:")
    print(f"\n{'month':>10} {'xsmom':>8} {'market, that month':>19} "
          f"{'market, prior 3m':>17}")
    for c in study["crashes"]:
        print(f"{c['month']:>10} {c['xsmom']:>8.1%} "
              f"{c['market_that_month']:>19.1%} {c['market_prior_3m']:>17.1%}")
    print("   Every one is a rally. That is the momentum crash: the short "
          "leg is full of what\n   fell hardest, so the rebound is where it "
          "loses, not the fall.")

    ov = study["overlap"]
    print(f"\n   On the overlap  {ov['first']} to {ov['last']}, "
          f"{ov['n_months']} months:")
    print(f"\n{'sleeve':<10} {'ann return':>11} {'ann vol':>9} {'sharpe':>8}"
          f"   {'corr w/ statarb':>15} {'corr w/ volcarry':>16}")
    for name, p in ov["sleeves"].items():
        corr = ov["correlation"][name]
        print(f"{name:<10} {p['ann_return']:>10.2%} {p['ann_vol']:>9.2%} "
              f"{p['sharpe']:>8.2f}   {corr['statarb']:>15.3f} "
              f"{corr['volcarry']:>16.3f}")
    rho = ov["correlation"]["xsmom"]["statarb"]
    print(f"\n   {rho:+.2f} against statarb is the number to notice. The "
          "pairs book is long the\n   lagging leg and short the leading "
          "one; momentum is the reverse. On one universe\n   they are "
          "opposite sides of the same trade, and the correlation says how "
          "much.")

    dr = study["diversification_ratio"]
    print("\n   diversification ratio, equal weight:   "
          f"{dr['two_sleeves_equal']:.2f} with two sleeves, "
          f"{dr['three_sleeves_equal']:.2f} with three")
    print("   diversification ratio, inverse vol:    "
          f"{dr['three_sleeves_inverse_vol']:.2f} with three")
    print("   Equal weight gets WORSE with the third sleeve because the "
          "sleeve is ten times\n   as volatile as the other two, so 1/N is "
          "not a third each - it is the momentum\n   sleeve with a small "
          "hedge on. Size it by risk and the ratio goes the other way, "
          f"past the\n   {dr['ceiling_three']:.2f} that three uncorrelated "
          "sleeves could reach. Only negative correlation\n   gets a book "
          f"above that line, and the {rho:+.2f} is what gets it there.")

    wf = study["walk_forward"]
    ref = study["two_sleeve_reference"]
    print(f"\n   Allocated out of sample, {wf['months_traded']} months, the "
          "same walk-forward as section 2:")
    print(f"\n{'scheme':<14} {'ann return':>11} {'ann vol':>9} {'sharpe':>8} "
          f"{'2-sleeve':>9}   {'w statarb':>9} {'w volcarry':>10} {'w xsmom':>8}")
    rows = sorted(wf["schemes"].items(), key=lambda kv: -kv[1]["sharpe"])
    for name, r in rows:
        w = r["mean_weight"]
        print(f"{name:<14} {r['ann_return']:>10.2%} {r['ann_vol']:>9.2%} "
              f"{r['sharpe']:>8.2f} {ref[name]['sharpe']:>9.2f}   "
              f"{w['statarb']:>9.0%} {w['volcarry']:>10.0%} {w['xsmom']:>8.1%}")
    ew, iv = wf["schemes"]["equal weight"], wf["schemes"]["inverse vol"]
    print(f"\n   Equal weight goes from {ref['equal weight']['sharpe']:.2f} to "
          f"{ew['sharpe']:.2f} and its volatility from "
          f"{ref['equal weight']['ann_vol']:.2%} to {ew['ann_vol']:.2%}.")
    print("   That is the first clean loss for 1/N in this repository, and "
          "it is not a\n   subtle one. 1/N only ever beat the optimizer "
          "among things of similar scale;\n   hand it one stream ten "
          "times the size of the others and it is not diversified,\n   it is "
          "concentrated. Inverse vol - which is 1/N after scaling - holds "
          f"{iv['mean_weight']['xsmom']:.1%} in it\n   and is back to "
          f"{iv['sharpe']:.2f}.")
    hrp, rp = wf["schemes"]["HRP"], wf["schemes"]["risk parity"]
    print("\n   HRP finally has something to cluster, and look at what it "
          f"does with it: {hrp['mean_weight']['xsmom']:.1%},\n   against "
          f"risk parity's {rp['mean_weight']['xsmom']:.1%}. The tree puts "
          "momentum in a cluster of its own, which\n   is right, and then "
          "splits capital between clusters by inverse variance alone -\n   "
          "the correlation that made the split is not used at the step "
          "that sizes it.\n   Risk parity reads the whole matrix and takes "
          "the hedge; HRP reads it and then\n   forgets it. That is the "
          "method's known blind spot, and this is the first panel\n   in "
          "the repository where it had anything to be blind to.")
    print(f"\n   Mean-variance puts {wf['schemes']['max Sharpe']['mean_weight']['xsmom']:.1%} "
          "in the sleeve, for the same reason it puts almost\n   nothing in "
          "statarb: it does not make money, and that is the one thing "
          "mean-variance\n   can see. A sleeve with no return cannot "
          "diversify a return. It can only\n   diversify risk, and the "
          "risk-based four all find the same answer about how\n   much of "
          "it to take for that: a few percent.")


# ---------- 10. what the -0.46 is worth in return units ----------

def market_monthly() -> pd.Series:
    """Equal-weight monthly return of the 102-name universe, as the market.

    The three sleeves all trade inside this list, so the average of the list
    is the market they can be long or short. SPY would be the conventional
    choice and is not used, on purpose: the pairs and momentum books cannot
    hold anything outside these names, and a beta to an index that includes
    400 other stocks would mix "is the book market-neutral" with "do these
    102 names track the index". The equal-weight average of what the books
    can actually hold is the cleaner question.
    """
    from sleeves.xsmom.momentum import load_universe, monthly_prices

    market = monthly_prices(load_universe()).pct_change(fill_method=None).mean(axis=1)
    market.index = market.index.to_period("M").to_timestamp("M")
    return market.rename("market")


def regress(y: pd.Series, factors: pd.DataFrame) -> dict:
    """OLS of one sleeve on one or more factors, with the usual table.

    Plain least squares with classical standard errors. The sleeves are
    monthly and non-overlapping, so there is no induced autocorrelation to
    correct for, and with 46 observations a Newey-West bandwidth would be a
    bigger judgement call than the thing it corrects. The t-statistics are
    read with that sample size in mind.

    Returns alpha both monthly and annualized, every beta with its t, the
    R-squared, and the Sharpe of the sleeve with its factor exposure hedged
    out: y minus beta times each factor, which is what the sleeve would have
    earned if a desk had neutralized it. That last number is the point of
    the exercise. A correlation says two things move together; the hedged
    Sharpe says whether removing the comovement would have helped.
    """
    frame = pd.concat([y, factors], axis=1).dropna()
    yv = frame.iloc[:, 0].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(frame)), frame.iloc[:, 1:].to_numpy(dtype=float)])
    n, k = X.shape
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ coef
    dof = n - k
    s2 = float(resid @ resid) / dof if dof > 0 else float("nan")
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tstats = coef / se
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0

    hedged = yv - X[:, 1:] @ coef[1:]
    hedged_series = pd.Series(hedged, index=frame.index)
    names = list(factors.columns)
    return {
        "n_months": int(n),
        "alpha_monthly": float(coef[0]),
        "alpha_ann": float(coef[0]) * MONTHS_PER_YEAR,
        "alpha_t": float(tstats[0]),
        "beta": {f: float(b) for f, b in zip(names, coef[1:])},
        "beta_t": {f: float(t) for f, t in zip(names, tstats[1:])},
        "r2": float(r2),
        "raw": performance(frame.iloc[:, 0]),
        "hedged": performance(hedged_series),
    }


def factor_exposure_study(panel: pd.DataFrame | None = None,
                          market: pd.Series | None = None) -> dict:
    """Each sleeve regressed on the market, and on the momentum sleeve.

    Section 9 found a -0.46 correlation between the stat-arb and momentum
    sleeves and called nearly half of the stat-arb variance a momentum bet.
    That was a correlation read as a variance share, and the two are not the
    same number: the share of variance one factor explains is the correlation
    SQUARED, so -0.46 is a fifth, not a half. This section puts the regression
    on the page so the claim is a number with a standard error instead of a
    sentence.

    Three things come out of it.

    The beta, in return units. A correlation of -0.46 between a 1.5%-vol
    sleeve and an 18%-vol sleeve is a beta of -0.04: a dollar of stat-arb is
    four cents short of momentum. Small in dollars, large as a share of a very
    quiet book.

    What hedging it would have done. The hedged Sharpe is the sleeve minus
    its beta times the factor. If the comovement is pure noise, hedging it
    removes variance and leaves return, and the Sharpe goes up. If the sleeve
    has been earning something FROM the tilt, hedging takes that away too.
    Over this window momentum lost money, so a short-momentum tilt was a
    small source of return, and taking it out makes the stat-arb sleeve look
    worse, not better.

    Market beta, for all three. Every sleeve here is market-neutral on paper:
    long and short legs of equal size, or an option delta-hedged daily. The
    regression on the equal-weight universe is the check that the paper is
    right, and the only one of the three where the answer is interesting is
    the one that is short volatility, because a short call is short the
    market on the way down whatever the hedge says at the open.
    """
    if panel is None:
        panel = three_sleeve_panel()
    if market is None:
        market = market_monthly()
    market = market.reindex(panel.index)

    out: dict = {"n_months": int(len(panel)),
                 "window": {"first": str(panel.index[0].date()),
                            "last": str(panel.index[-1].date())}}
    out["on_market"] = {c: regress(panel[c], market.to_frame())
                        for c in panel.columns}
    out["statarb_on_xsmom"] = regress(panel["statarb"],
                                      panel[["xsmom"]])
    out["volcarry_on_xsmom"] = regress(panel["volcarry"],
                                       panel[["xsmom"]])
    two = pd.concat([market, panel["xsmom"]], axis=1)
    out["on_market_and_xsmom"] = {c: regress(panel[c], two)
                                  for c in ("statarb", "volcarry")}
    rho = float(panel["statarb"].corr(panel["xsmom"]))
    out["correlation_vs_variance_share"] = {
        "correlation": rho,
        "variance_share": rho * rho,
        "section_9_said": "nearly half",
    }
    return out


def print_factor_exposures(study: dict) -> None:
    cv = study["correlation_vs_variance_share"]
    print("\n10. THE -0.46 IN RETURN UNITS")
    print(f"   Section 9 read a correlation of {cv['correlation']:+.2f} as "
          "\"nearly half\" of the stat-arb variance.")
    print("   The variance share is the correlation squared: "
          f"{cv['variance_share']:.0%}. A fifth, not a half.")

    r = study["statarb_on_xsmom"]
    print(f"\n   statarb on xsmom, {r['n_months']} months:")
    print(f"     beta {r['beta']['xsmom']:+.3f}  (t = {r['beta_t']['xsmom']:+.1f})"
          f"   alpha {r['alpha_ann']:+.2%} a year  (t = {r['alpha_t']:+.1f})"
          f"   R2 {r['r2']:.2f}")
    print(f"     Sharpe raw {r['raw']['sharpe']:+.2f} at {r['raw']['ann_vol']:.2%} vol"
          f"  ->  momentum-hedged {r['hedged']['sharpe']:+.2f} at "
          f"{r['hedged']['ann_vol']:.2%} vol")
    print("     Hedging the tilt cuts the vol and cuts the return by more. "
          "The short-momentum\n     position was earning money this window "
          "because momentum was losing it.")

    print("\n   Market beta of each sleeve, on the equal-weight universe:")
    print(f"\n{'sleeve':>10} {'beta':>8} {'t':>6} {'alpha/yr':>10} {'t':>6} "
          f"{'R2':>6} {'Sharpe':>8} {'hedged':>8}")
    for name, r in study["on_market"].items():
        print(f"{name:>10} {r['beta']['market']:>+8.3f} "
              f"{r['beta_t']['market']:>+6.1f} {r['alpha_ann']:>+10.2%} "
              f"{r['alpha_t']:>+6.1f} {r['r2']:>6.2f} "
              f"{r['raw']['sharpe']:>+8.2f} {r['hedged']['sharpe']:>+8.2f}")

    print("\n   Both factors at once:")
    print(f"\n{'sleeve':>10} {'b_mkt':>8} {'t':>6} {'b_mom':>8} {'t':>6} "
          f"{'alpha/yr':>10} {'t':>6} {'R2':>6}")
    for name, r in study["on_market_and_xsmom"].items():
        print(f"{name:>10} {r['beta']['market']:>+8.3f} "
              f"{r['beta_t']['market']:>+6.1f} {r['beta']['xsmom']:>+8.3f} "
              f"{r['beta_t']['xsmom']:>+6.1f} {r['alpha_ann']:>+10.2%} "
              f"{r['alpha_t']:>+6.1f} {r['r2']:>6.2f}")


# ---------- 11. beta-hedge the momentum sleeve before it goes in ----------

BETA_WINDOW_MONTHS = 36   # trailing window the hedge ratio is estimated on


def trailing_beta(y: pd.Series, factor: pd.Series,
                  window: int = BETA_WINDOW_MONTHS) -> pd.Series:
    """The OLS beta of y on the factor, using only months before each date.

    Section 10 measured the momentum sleeve's market beta at -0.47 on the
    full 46-month overlap. That is the number a desk would like to hedge with
    and cannot, because it was not known until the window was over. The
    hedge ratio a desk actually has at the start of a month is whatever the
    trailing window said the month before, so that is what this returns: the
    beta at date t is fitted on the `window` months ending at t-1 and is NaN
    until there are that many. Nothing in it has seen month t.
    """
    frame = pd.concat([y, factor], axis=1).dropna()
    yv = frame.iloc[:, 0]
    fv = frame.iloc[:, 1]
    cov = yv.rolling(window).cov(fv)
    var = fv.rolling(window).var()
    beta = (cov / var).shift(1)
    return beta.reindex(y.index).rename("beta")


def beta_hedged(y: pd.Series, factor: pd.Series,
                window: int = BETA_WINDOW_MONTHS) -> pd.DataFrame:
    """y with its trailing beta to the factor taken out, month by month.

    hedged_t = y_t - beta_{t-1} * factor_t. The months before the first
    full window are dropped rather than carried through unhedged, because a
    series that is hedged for most of its life and not for the start is
    neither thing. The beta is kept alongside so the write-up can show the
    path the hedge ratio actually took.
    """
    beta = trailing_beta(y, factor, window)
    frame = pd.concat([y.rename("raw"), factor.rename("factor"), beta], axis=1)
    frame = frame.dropna()
    frame["hedged"] = frame["raw"] - frame["beta"] * frame["factor"]
    return frame


def hedged_momentum_study(lookback: int = LOOKBACK_MONTHS,
                          window: int = BETA_WINDOW_MONTHS) -> dict:
    """The three-sleeve table again, with the momentum sleeve beta-hedged.

    Section 10 ended with a measurable question: the momentum book as built
    carries a market beta of -0.47, a desk would hedge it before allocating
    to it, and hedging changes the panel the allocators see. This runs that.

    The hedge has to be out of sample or the exercise is circular. The -0.47
    is a full-window number, so it is replaced with the trailing 36-month
    beta re-estimated every month on the sleeve's own prior history, which
    goes back to 2014 and so is available before the overlap starts. The
    full-window beta is reported next to the trailing path to show how far
    apart the hedge a desk could run and the hedge the regression suggests
    actually are.

    Three things are then compared raw against hedged: the sleeve on its own
    history, the overlap correlation matrix, and the walk-forward table.
    Hedging an exposure that lost money over the window should raise the
    sleeve's Sharpe, and whether that moves the allocators depends on whether
    they look at returns at all.
    """
    full = xsmom_monthly()
    market = market_monthly()
    hedge = beta_hedged(full, market, window)
    hedged_full = hedge["hedged"].rename("xsmom")

    raw_panel = three_sleeve_panel()
    hedged_panel = pd.concat([raw_panel[list(SLEEVES)], hedged_full],
                             axis=1).dropna()
    # same months on both sides, so the two walk-forwards are comparable
    raw_panel = raw_panel.loc[hedged_panel.index]
    in_window = hedge.loc[hedged_panel.index]

    full_window = regress(raw_panel["xsmom"], market.reindex(raw_panel.index)
                          .to_frame())
    raw_wf = walk_forward(raw_panel, lookback=lookback)
    hedged_wf = walk_forward(hedged_panel, lookback=lookback)

    crash_months = [row["month"] for row in momentum_crashes(full)]
    beta_at_crashes = {m: float(hedge.loc[f"{m}", "beta"].iloc[0])
                       for m in crash_months if m in
                       hedge.index.strftime("%Y-%m")}

    return {
        "beta_window_months": int(window),
        "full_window_beta": full_window["beta"]["market"],
        "full_window_beta_t": full_window["beta_t"]["market"],
        "trailing_beta": {
            "first": str(in_window.index[0].date()),
            "last": str(in_window.index[-1].date()),
            "mean": float(in_window["beta"].mean()),
            "min": float(in_window["beta"].min()),
            "max": float(in_window["beta"].max()),
            "share_of_months_negative": float((in_window["beta"] < 0).mean()),
            "at_overlap_start": float(in_window["beta"].iloc[0]),
            "at_overlap_end": float(in_window["beta"].iloc[-1]),
            "at_crash_months": beta_at_crashes,
        },
        "sleeve_full_history": {
            "months": int(len(hedge)),
            "first": f"{hedge.index[0]:%Y-%m}",
            "last": f"{hedge.index[-1]:%Y-%m}",
            "raw": performance(hedge["raw"]),
            "hedged": performance(hedge["hedged"]),
        },
        "overlap": {
            "n_months": int(len(hedged_panel)),
            "raw": performance(raw_panel["xsmom"]),
            "hedged": performance(hedged_panel["xsmom"]),
            "market_beta_after_hedge": regress(
                hedged_panel["xsmom"],
                market.reindex(hedged_panel.index).to_frame())["beta"]["market"],
            "correlation_raw": {a: {b: float(raw_panel[a].corr(raw_panel[b]))
                                    for b in raw_panel.columns}
                                for a in raw_panel.columns},
            "correlation_hedged": {a: {b: float(hedged_panel[a].corr(hedged_panel[b]))
                                       for b in hedged_panel.columns}
                                   for a in hedged_panel.columns},
            "statarb_hedged_corr": float(raw_panel["statarb"].corr(hedged_panel["xsmom"])),
        },
        "walk_forward_raw": raw_wf,
        "walk_forward_hedged": hedged_wf,
    }


def print_hedged_momentum(study: dict) -> None:
    tb = study["trailing_beta"]
    print("\n11. BETA-HEDGE THE MOMENTUM SLEEVE BEFORE IT GOES IN")
    print("   Full-window beta to the market, the one section 10 reported: "
          f"{study['full_window_beta']:+.2f} (t {study['full_window_beta_t']:+.1f}).")
    print(f"   Trailing {study['beta_window_months']}-month beta a desk "
          f"could actually have run, over the same {study['overlap']['n_months']} months:")
    print(f"     mean {tb['mean']:+.2f}, range {tb['min']:+.2f} to "
          f"{tb['max']:+.2f}, negative in {tb['share_of_months_negative']:.0%} "
          "of months,")
    print(f"     {tb['at_overlap_start']:+.2f} at the start of the window and "
          f"{tb['at_overlap_end']:+.2f} at the end.")
    if tb["at_crash_months"]:
        parts = ", ".join(f"{m}: {b:+.2f}" for m, b in tb["at_crash_months"].items())
        print(f"     Hedge ratio going into the sleeve's worst months: {parts}")

    fh = study["sleeve_full_history"]
    print(f"\n   The sleeve on its own history, {fh['first']} to {fh['last']} "
          f"({fh['months']} months):")
    print(f"{'':>14} {'ret/yr':>8} {'vol':>8} {'Sharpe':>8} {'worst mo':>10}")
    for name in ("raw", "hedged"):
        r = fh[name]
        print(f"{name:>14} {r['ann_return']:>+8.2%} {r['ann_vol']:>8.2%} "
              f"{r['sharpe']:>+8.2f} {r['worst_month']:>+10.2%}")

    ov = study["overlap"]
    print(f"\n   On the overlap ({ov['n_months']} months):")
    for name in ("raw", "hedged"):
        r = ov[name]
        print(f"{name:>14} {r['ann_return']:>+8.2%} {r['ann_vol']:>8.2%} "
              f"{r['sharpe']:>+8.2f} {r['worst_month']:>+10.2%}")
    print("   Market beta of the hedged sleeve, measured after the fact: "
          f"{ov['market_beta_after_hedge']:+.2f}.")
    print(f"   Correlation with statarb: {ov['correlation_raw']['statarb']['xsmom']:+.2f} "
          f"raw, {ov['correlation_hedged']['statarb']['xsmom']:+.2f} hedged; "
          f"with volcarry: {ov['correlation_raw']['volcarry']['xsmom']:+.2f} raw, "
          f"{ov['correlation_hedged']['volcarry']['xsmom']:+.2f} hedged.")

    print(f"\n   Walk-forward, {lookback_label(study)} months traded, "
          "raw momentum sleeve against hedged:")
    print(f"\n{'scheme':>14} {'Sharpe raw':>11} {'hedged':>8} {'vol raw':>9} "
          f"{'hedged':>8} {'w(xsmom) raw':>13} {'hedged':>8}")
    for name in study["walk_forward_raw"]["schemes"]:
        a = study["walk_forward_raw"]["schemes"][name]
        b = study["walk_forward_hedged"]["schemes"][name]
        print(f"{name:>14} {a['sharpe']:>+11.2f} {b['sharpe']:>+8.2f} "
              f"{a['ann_vol']:>9.2%} {b['ann_vol']:>8.2%} "
              f"{a['mean_weight']['xsmom']:>13.2f} {b['mean_weight']['xsmom']:>8.2f}")


def lookback_label(study: dict) -> int:
    return int(study["walk_forward_raw"]["months_traded"])


# ---------- reporting ----------

# ---------- 12. lever every sleeve to the same risk ----------

VOL_TARGET = 0.10        # annualized vol each sleeve is scaled to before allocation
VOL_WINDOW_MONTHS = 36   # trailing window for the two sleeves that only exist monthly
VOL_WINDOW_DAYS = 63     # trailing window for the pairs book, which has daily P&L
LEVERAGE_CAP = 5.0       # the most any sleeve is allowed in the capped variant


def trailing_vol(returns: pd.Series, window: int,
                 periods_per_year: int = MONTHS_PER_YEAR) -> pd.Series:
    """Annualized rolling standard deviation, known one observation late.

    The value at date t is the std of the `window` returns ending at t-1,
    shifted for the same reason trailing_beta is: the vol a desk sizes month
    t with is whatever the history said at the close of t-1. NaN until the
    window is full.
    """
    vol = returns.rolling(window).std(ddof=1) * np.sqrt(periods_per_year)
    return vol.shift(1).rename("vol")


def trailing_rms_vol(returns: pd.Series, window: int,
                     periods_per_year: int = MONTHS_PER_YEAR) -> pd.Series:
    """Root mean square of the last `window` returns, annualized, one late.

    trailing_vol subtracts the window's mean before squaring, which is the
    textbook estimator and the wrong one for sizing a sleeve whose mean is
    a good part of its variance: section 22 found the vol sleeve keeps a
    third of its mean square in its mean, and the sample std starts from
    the other two thirds. This one squares the returns as they are. Same
    window, same shift, same NaN until the window is full.
    """
    vol = np.sqrt((returns ** 2).rolling(window).mean()) * np.sqrt(periods_per_year)
    return vol.shift(1).rename("vol")


def ewma_month_weight(lam: float, lag: int) -> float:
    """The weight an EWMA with decay `lam` puts on the month `lag` months
    back: (1 - lam) lam^lag. lag = 0 is the month coming in."""
    return (1.0 - lam) * lam ** lag


def ewma_weight_ceiling(lag: int) -> tuple[float, float]:
    """The most any exponential can put on the month `lag` months back, and
    the decay that does it.

    (1 - lam) lam^lag rises from zero at lam = 0 to its peak at
    lam = lag / (lag + 1) and falls back to zero as lam goes to 1, so the
    peak is lag^lag / (lag + 1)^(lag + 1), about 1 / (e (lag + 1)). At 60
    months back that is 0.61%: a third of the 1/60 a 60-month window gives
    its oldest month, and no decay reaches more.
    """
    lam = lag / (lag + 1.0)
    return ewma_month_weight(lam, lag), lam


def ewma_lambda(window: int, match: str = "newest", lag: int | None = None,
                weight: float | None = None, branch: str = "steep") -> float:
    """The decay that stands in for a `window`-month window, three ways.

    "newest" matches the weight on the newest month: lam = 1 - 1/w, so the
    month coming in carries the 1/w it would in the window. Its mean age
    is then w - 1 months, twice the window's. "age" matches the mean age
    instead: lam = 1 - 2/(w + 1), so what the estimate remembers is on
    average (w - 1)/2 months old, as the window's is - and the newest
    month carries 2/(w + 1), twice the window's weight. You get one or the
    other; an exponential cannot match both.

    "month" sets the decay by the weight it puts on one chosen month,
    `lag` months back, and ignores `window`: section 24 found the mean-age
    EWMA went into April 2025 with March 2020 at 0.19% of its weight and 5%
    of its estimate, and this is the honest version of that - name the
    month and the weight and solve (1 - lam) lam^lag = weight. The weight
    has a ceiling (ewma_weight_ceiling) and every weight under it has two
    solutions, one each side of lag / (lag + 1): `branch` "steep" takes the
    smaller lam, where more weight on the old month means a longer memory,
    and "flat" the larger, where the newest month carries almost nothing
    and the old month's weight comes from the estimate being nearly a
    straight average of everything. Solved by bisection to machine
    precision on the half of (0, 1) the branch names.
    """
    if match == "newest":
        return 1.0 - 1.0 / window
    if match == "age":
        return 1.0 - 2.0 / (window + 1)
    if match == "month":
        if lag is None or weight is None:
            raise ValueError("match='month' needs the lag (months back) and the weight on it")
        if lag < 0 or not 0.0 < weight:
            raise ValueError("the lag is a count of months back and the weight is positive")
        ceiling, peak = ewma_weight_ceiling(lag)
        if weight > ceiling * (1 + 1e-12):
            raise ValueError(f"no exponential puts {weight:.4%} on the month {lag} back; "
                             f"the most is {ceiling:.4%} at lam = {peak:.4f}")
        if branch not in ("steep", "flat"):
            raise ValueError(f"branch is 'steep' or 'flat', not {branch!r}")
        lo, hi = (0.0, peak) if branch == "steep" else (peak, 1.0)
        rising = branch == "steep"   # the weight rises with lam on the steep side, falls on the flat
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if (ewma_month_weight(mid, lag) < weight) == rising:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    raise ValueError(f"match is 'newest', 'age' or 'month', not {match!r}")


def ewma_vol(returns: pd.Series, window: int,
             periods_per_year: int = MONTHS_PER_YEAR, match: str = "newest",
             **decay) -> pd.Series:
    """RiskMetrics variance, parameterized by the window it stands in for.

    sigma2_t = lam * sigma2_{t-1} + (1 - lam) * r_t^2, uncentered like the
    rms estimator, with lam from ewma_lambda. The default, match="newest",
    is lam = 1 - 1/window so that the newest month carries the same weight
    it would in an equal-weight window of that length - which is the
    weight section 20's ratio acts on. The weights then decay instead of
    dropping off a cliff, so the half-life is window * ln 2 months, about
    25 at the shipped 36, and the mean age of what the estimate remembers
    is window - 1 months against (window - 1) / 2 for the window itself.
    match="age" sets lam = 1 - 2/(window + 1) so the mean age is the
    window's, at the price of twice the weight on the newest month; the
    half-life is then (window + 1) ln 2 / 2, twelve and a half months at
    36. The recursion is seeded with the first full window's mean square,
    so the series starts where the window's would, with the rms's own
    first value, and the newest month's weight is exactly 1 - lam from the
    first step rather than renormalized over a short history. match="month"
    with lag= and weight= (and branch=) in `decay` sets lam by the weight
    on one chosen month, section 25's row; `window` then only seeds.
    """
    r2 = (returns ** 2).to_numpy(dtype=float)
    var = np.full(len(r2), np.nan)
    if len(r2) >= window:
        lam = ewma_lambda(window, match, **decay)
        var[window - 1] = r2[:window].mean()
        for t in range(window, len(r2)):
            var[t] = lam * var[t - 1] + (1.0 - lam) * r2[t]
    vol = pd.Series(np.sqrt(var) * np.sqrt(periods_per_year), index=returns.index)
    return vol.shift(1).rename("vol")


def ewma_age_vol(returns: pd.Series, window: int,
                 periods_per_year: int = MONTHS_PER_YEAR) -> pd.Series:
    """ewma_vol with the mean age matched to the window instead of the
    newest month's weight - section 24's row."""
    return ewma_vol(returns, window, periods_per_year, match="age")


def ewma_month_vol(returns: pd.Series, window: int,
                   periods_per_year: int = MONTHS_PER_YEAR, lag: int = 60,
                   weight: float | None = None, branch: str = "steep") -> pd.Series:
    """ewma_vol with the decay set by the weight on the month `lag` back -
    section 25's row. `window` only seeds the recursion."""
    return ewma_vol(returns, window, periods_per_year, match="month",
                    lag=lag, weight=weight, branch=branch)


def level_from_first_months(returns: pd.Series, months: int, target: float = VOL_TARGET,
                            cap: float | None = None) -> float:
    """The leverage a desk sets from the first `months` months and never
    revisits: target over their root mean square, annualized, capped.

    Section 25's flat root ran the holdout at a constant 3x and was the best
    sleeve in the file, but its 3x was the mean square of the whole tape, a
    number nobody had in 2010. This is the same rule on the only months a
    desk had then - and it is the number the flat root's recursion seeds
    on, so the flat root is this level with a 315-month tilt. The rms and
    not the sample std, for section 22's reason: the std throws away the
    mean, and the level is meant to stand in for the rms-based rows.
    """
    if len(returns) < months:
        raise ValueError(f"{months} months asked for, {len(returns)} on the tape")
    rms = float(np.sqrt((returns.iloc[:months] ** 2).mean())) * np.sqrt(MONTHS_PER_YEAR)
    level = target / rms
    return float(level if cap is None else min(level, cap))


def max_drawdown(monthly: pd.Series) -> float:
    """The deepest peak-to-trough fall of the compounded path, as a
    negative fraction. Sharpe does not see leverage - any constant
    multiple of a series has the same one - and this is the number that
    does, which is what section 26 needs to score a level by."""
    path = (1.0 + monthly).cumprod()
    return float((path / path.cummax() - 1.0).min())


def level_from_first_months_std(returns: pd.Series, months: int, target: float = VOL_TARGET,
                                cap: float | None = None) -> float:
    """level_from_first_months on the sample std of the first `months`
    instead of their rms - section 27's row.

    Section 26 set the level on the rms, found it delivered half the
    target, and put half the shortfall on the estimator: the level is set
    on the rms and the vol it delivers is the std, 0.82 of the rms on a
    Sharpe-2.4 sleeve. This is the other rule, the shipped estimator of
    sections 11 to 22 on the seed months alone, so what it delivers is the
    seed's std over the sleeve's std since. Same months, same target, same
    cap, ddof = 1 as trailing_vol.
    """
    if len(returns) < months:
        raise ValueError(f"{months} months asked for, {len(returns)} on the tape")
    std = float(returns.iloc[:months].std(ddof=1)) * np.sqrt(MONTHS_PER_YEAR)
    level = target / std
    return float(level if cap is None else min(level, cap))


def wait_for_second_loss(raw: pd.Series, leverage: pd.Series, losses: int = 2) -> pd.DataFrame:
    """A sizing rule that only cuts after `losses` losing months in a row.

    Section 26 found the cut never saves the month that causes it, and
    closed on the rule it had not run: a cut that waits for the second
    loss. This is that rule as a gate on any estimator's leverage. Month
    by month, the estimator's leverage passes through when it is a
    re-lever (at or above what the sleeve ran last month), or when the
    `losses` months before this one were all losses on the raw tape; any
    other cut is refused and the sleeve holds last month's leverage. So
    the sleeve only ever comes down after two losses in a row, and when
    it does it comes down to wherever the estimator already is, which by
    then holds both losses.

    The gate is on the sign of the raw month, which is on the tape before
    any estimator reads it, so it is the same gate for every estimator
    and the rows differ only in what the cut is when it is let through.
    The other gate section 26 named - the estimate rising two months in a
    row - would be a different gate for every estimator, and for a window
    a statement about the month leaving it as much as the month coming
    in (section 23's queue).

    `raw` is the sleeve's whole tape, so the first months of a frame see
    the months before it; `leverage` is the estimator's, already capped.
    Returns the gated leverage beside whether the gate was open going
    into each month and whether a cut was refused.
    """
    if losses < 1:
        raise ValueError("the gate waits for at least one loss")
    raw = raw.sort_index()
    pos = raw.index.get_indexer(leverage.index)
    if (pos < 0).any():
        raise ValueError("every sized month is on the raw tape")
    lev = leverage.to_numpy(dtype=float)
    out = np.empty(len(lev))
    opened = np.zeros(len(lev), dtype=bool)
    refused = np.zeros(len(lev), dtype=bool)
    for i, p in enumerate(pos):
        prior = raw.iloc[max(0, p - losses):p]
        opened[i] = len(prior) == losses and bool((prior < 0).all())
        if i == 0 or lev[i] >= out[i - 1] or opened[i]:
            out[i] = lev[i]
        else:
            out[i] = out[i - 1]
            refused[i] = True
    return pd.DataFrame({"leverage": out, "open": opened, "refused": refused}, index=leverage.index)


def wait_for_estimate_rise(estimate: pd.Series, leverage: pd.Series, rises: int = 2) -> pd.DataFrame:
    """A sizing rule that only cuts after its own estimate has risen `rises`
    months in a row - section 26's other wording of the confirmation rule,
    and section 27's open question: whether a ratchet is what every
    confirmation rule becomes, or only what a gate on the sign becomes.

    Same shape as wait_for_second_loss: month by month the estimator's
    leverage passes through when it is a re-lever, or when the estimate
    the leverage was set on is above the one before it, and that one above
    the one before it, `rises` times; any other cut is refused and last
    month's leverage held. The gate is on the estimate and not the tape,
    so it is a different gate for every estimator, and for a window it is
    as much about the month leaving as the month arriving (section 23).

    `estimate` is the vol each month's leverage was read from, on the same
    index as `leverage` (the frame's `vol` column); the first `rises`
    months of the frame cannot open, since there is nothing before them
    to have risen from. Returns the gated leverage beside whether the gate
    was open going into each month and whether a cut was refused.
    """
    if rises < 1:
        raise ValueError("the gate waits for at least one rise")
    if not estimate.index.equals(leverage.index):
        raise ValueError("the estimate and the leverage are on the same months")
    est = estimate.to_numpy(dtype=float)
    lev = leverage.to_numpy(dtype=float)
    rose = np.zeros(len(lev), dtype=bool)
    rose[1:] = est[1:] > est[:-1]
    out = np.empty(len(lev))
    opened = np.zeros(len(lev), dtype=bool)
    refused = np.zeros(len(lev), dtype=bool)
    for i in range(len(lev)):
        opened[i] = i >= rises and bool(rose[i - rises + 1:i + 1].all())
        if i == 0 or lev[i] >= out[i - 1] or opened[i]:
            out[i] = lev[i]
        else:
            out[i] = out[i - 1]
            refused[i] = True
    return pd.DataFrame({"leverage": out, "open": opened, "refused": refused}, index=leverage.index)


def defer_cut(leverage: pd.Series) -> pd.DataFrame:
    """A sizing rule whose cuts arrive one month late.

    Section 27 found a gate that refuses cuts is a ratchet, and closed on
    the version it had not run: a cut deferred rather than refused. The
    first month the estimator asks for a cut below what the sleeve is
    running, the sleeve holds; if it still asks the month after, the cut
    is taken at that month's ask, which by then holds the month the
    sleeve waited through. A re-lever always passes, and clears whatever
    was pending. So nothing is refused twice in a row, the sleeve never
    runs more than one month behind the estimator on the way down, and
    the month after any cut is asked for is run at the leverage the
    sleeve took into the month that asked for it.

    Returns the deferred leverage beside whether a deferred cut was taken
    going into each month (`open`, to sit beside the gates) and whether a
    cut was held back that month (`refused`).
    """
    lev = leverage.to_numpy(dtype=float)
    out = np.empty(len(lev))
    taken = np.zeros(len(lev), dtype=bool)
    refused = np.zeros(len(lev), dtype=bool)
    pending = False
    for i in range(len(lev)):
        if i == 0 or lev[i] >= out[i - 1]:
            out[i] = lev[i]
            pending = False
        elif pending:
            out[i] = lev[i]
            taken[i] = True
            pending = False
        else:
            out[i] = out[i - 1]
            refused[i] = True
            pending = True
    return pd.DataFrame({"leverage": out, "open": taken, "refused": refused}, index=leverage.index)


def wait_for_large_losses(raw: pd.Series, estimate: pd.Series, leverage: pd.Series,
                          losses: int = 2, sigmas: float = 1.0) -> pd.DataFrame:
    """A sizing rule that only cuts after `losses` months in a row that each
    cost more than an ordinary month of the estimate.

    Section 27 found the gate on the sign of the tape cannot tell a pair
    of crashes from a pair of basis points - it opened into March 2022 on
    -0.01% and -0.06% - and named the gate on the size of the loss as the
    one that would not have. This is that gate. "Ordinary" is set by the
    estimator's own window: a month is a large loss when its raw return is
    below minus `sigmas` times the vol the month was sized on, divided by
    the root of twelve - one estimator-sigma month at `sigmas` of 1. So it
    is a different gate for every estimator, as the gate on the estimate
    is, and a month that is a large loss on a quiet window is an ordinary
    one on a window that holds 2008.

    Month by month the estimator's leverage passes when it is a re-lever
    (at or above what the sleeve ran last month) or when the `losses`
    months before this one were all large losses; any other cut is refused
    and the sleeve holds. A pair of large losses is a pair of losses, so
    every month this gate opens the sign gate opens too, and the gated
    leverage is never below the sign gate's.

    `raw` and `estimate` are the frame's own months on the same index as
    `leverage` (the frame's `raw` and `vol` columns, the vol being what
    each month's leverage was read from); the first `losses` months cannot
    open, since the estimate did not exist before the frame. Returns the
    gated leverage beside whether the gate was open going into each month
    and whether a cut was refused.
    """
    if losses < 1:
        raise ValueError("the gate waits for at least one loss")
    if sigmas <= 0:
        raise ValueError("an ordinary month is a positive number of sigmas")
    if not (raw.index.equals(leverage.index) and estimate.index.equals(leverage.index)):
        raise ValueError("the raw months, the estimate and the leverage are on the same months")
    r = raw.to_numpy(dtype=float)
    threshold = -sigmas * estimate.to_numpy(dtype=float) / np.sqrt(MONTHS_PER_YEAR)
    large = r < threshold
    lev = leverage.to_numpy(dtype=float)
    out = np.empty(len(lev))
    opened = np.zeros(len(lev), dtype=bool)
    refused = np.zeros(len(lev), dtype=bool)
    for i in range(len(lev)):
        opened[i] = i >= losses and bool(large[i - losses:i].all())
        if i == 0 or lev[i] >= out[i - 1] or opened[i]:
            out[i] = lev[i]
        else:
            out[i] = out[i - 1]
            refused[i] = True
    return pd.DataFrame({"leverage": out, "open": opened, "refused": refused, "large_loss": large},
                        index=leverage.index)


def defer_cut_months(leverage: pd.Series, months: int = 2) -> pd.DataFrame:
    """defer_cut with the wait set: a cut is refused `months` times in a
    row and taken on the ask after, at that month's ask.

    Section 28 found the one-month deferral never holds twice and buys the
    month after the first ask, and closed on the deferral of two, "the
    rule that would have run November 2008 at September's leverage too."
    The first `months` consecutive asks for a cut below what the sleeve
    is running are refused and the sleeve holds; the next is taken at its
    own ask. A re-lever always passes and clears the count, so nothing is
    refused more than `months` times in a row and the sleeve never runs
    more than `months` behind the estimator on the way down. At `months`
    of 1 this is defer_cut, to the digit.

    Returns the deferred leverage beside whether a deferred cut was taken
    going into each month (`open`) and whether a cut was held back that
    month (`refused`).
    """
    if months < 1:
        raise ValueError("the deferral waits for at least one month")
    lev = leverage.to_numpy(dtype=float)
    out = np.empty(len(lev))
    taken = np.zeros(len(lev), dtype=bool)
    refused = np.zeros(len(lev), dtype=bool)
    pending = 0
    for i in range(len(lev)):
        if i == 0 or lev[i] >= out[i - 1]:
            out[i] = lev[i]
            pending = 0
        elif pending >= months:
            out[i] = lev[i]
            taken[i] = True
            pending = 0
        else:
            out[i] = out[i - 1]
            refused[i] = True
            pending += 1
    return pd.DataFrame({"leverage": out, "open": taken, "refused": refused}, index=leverage.index)


def opening_threshold(raw: pd.Series, estimate: pd.Series, losses: int = 2) -> pd.Series:
    """The largest sigma at which the gate on the size of the loss opens
    into each month: the smaller of the `losses` months before it, each
    in estimator-sigma months, or NaN when any of them was not a loss.

    wait_for_large_losses at `sigmas` of s opens into a month exactly when
    this is above s, so the whole sweep over the threshold is in one
    number a month: the months with a finite value are the sign gate's
    openings, and a threshold between two of them is a gate that opens
    into one and not the other. The first `losses` months of the frame
    are NaN, since the estimate did not exist before the frame.
    """
    if losses < 1:
        raise ValueError("the gate waits for at least one loss")
    if not raw.index.equals(estimate.index):
        raise ValueError("the raw months and the estimate are on the same months")
    with np.errstate(divide="ignore", invalid="ignore"):
        # a zero estimate makes any loss infinitely large, which is what the gate does with it too
        sig = -raw.to_numpy(dtype=float) / (estimate.to_numpy(dtype=float) / np.sqrt(MONTHS_PER_YEAR))
    out = np.full(len(sig), np.nan)
    for i in range(losses, len(sig)):
        prior = sig[i - losses:i]
        if (prior > 0).all():
            out[i] = prior.min()
    return pd.Series(out, index=raw.index)


def partial_cut(leverage: pd.Series, opened: pd.Series, fraction: float = 0.5,
                mode: str = "midpoint") -> pd.DataFrame:
    """A gate that, when it opens, cuts part of the way instead of to the
    estimator's own ask.

    Every confirmation rule in sections 27 to 29 refuses a cut and then
    passes the estimator's ask whole, so the month the gate opens is run
    at whatever the estimate says, which by then holds the losses that
    opened it. This takes a gate's openings (`opened`, the `open` column
    of any gate on the same months) and, when the gate is open and the
    ask is below what the sleeve is running, cuts to a point between:

    - "midpoint": held minus `fraction` of the way to the ask - at 0.5
      the midpoint between what the sleeve ran and what was asked;
    - "fixed": the larger of the ask and (1 - `fraction`) times what the
      sleeve ran - at 0.5 half of the leverage, floored at the ask, so a
      cut is never deeper than the estimator's own.

    A re-lever (the ask at or above what the sleeve ran) passes whole and
    a cut on a closed gate is refused, as in wait_for_second_loss; so
    with `fraction` of 1 either mode is the gate it was handed, and at
    any fraction the leverage is at or above the gate's in every month,
    since a shorter cut leaves more and a refusal holds it. Returns the
    leverage beside the gate's `open`, whether a cut was `refused`, and
    whether a cut taken stopped `short` of the ask.
    """
    if not 0 < fraction <= 1:
        raise ValueError("the cut is a fraction of the way to the ask, in (0, 1]")
    if mode not in ("midpoint", "fixed"):
        raise ValueError("the cut is to the midpoint or by a fixed fraction")
    if not opened.index.equals(leverage.index):
        raise ValueError("the gate and the leverage are on the same months")
    lev = leverage.to_numpy(dtype=float)
    is_open = opened.to_numpy(dtype=bool)
    out = np.empty(len(lev))
    refused = np.zeros(len(lev), dtype=bool)
    short = np.zeros(len(lev), dtype=bool)
    for i in range(len(lev)):
        if i == 0 or lev[i] >= out[i - 1]:
            out[i] = lev[i]
        elif is_open[i]:
            held = out[i - 1]
            out[i] = held - fraction * (held - lev[i]) if mode == "midpoint" else max(lev[i], (1 - fraction) * held)
            short[i] = out[i] > lev[i] + 1e-12
        else:
            out[i] = out[i - 1]
            refused[i] = True
    return pd.DataFrame({"leverage": out, "open": is_open, "refused": refused, "short": short}, index=leverage.index)


def statarb_trailing_vol(path: str = "sleeves/statarb/results/portfolio.json",
                         window_days: int = VOL_WINDOW_DAYS) -> pd.Series:
    """The pairs book's vol from its daily P&L, stamped on the month it sizes.

    The other two sleeves only exist monthly and have history back to 2007
    and 2014, so a 36-month window is available before the overlap starts.
    The pairs book starts in January 2021: a 36-month window on its monthly
    returns would close in 2024 and leave nothing to allocate. It does have
    1,250 daily returns, though, and 63 of those pin a vol down better than
    36 monthly ones do. The estimate at the last trading day of month t-1 is
    the one month t is sized with.
    """
    with open(path) as fh:
        equity = json.load(fh)["equity"]
    series = pd.Series({pd.Timestamp(d): float(v) for d, v in equity}).sort_index()
    daily = series.pct_change().dropna()
    vol = daily.rolling(window_days).std(ddof=1) * np.sqrt(252)
    monthly = vol.resample("ME").last()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    return monthly.shift(1).rename("vol")


def vol_targeted(y: pd.Series, vol: pd.Series, target: float = VOL_TARGET,
                 max_leverage: float | None = None) -> pd.DataFrame:
    """y scaled month by month to a constant forecast volatility.

    scaled_t = y_t * target / vol_{t-1}. The ratio is the leverage the desk
    runs that month, kept alongside so the write-up can show where it was
    going into the months that mattered. Months before the first full window
    are dropped, as in beta_hedged. A leverage cap is optional and off by
    default, so the first pass shows what the rule asks for before anyone
    decides what a prime broker would allow.
    """
    frame = pd.concat([y.rename("raw"), vol.rename("vol")], axis=1).dropna()
    leverage = target / frame["vol"]
    if max_leverage is not None:
        leverage = leverage.clip(upper=max_leverage)
    frame["leverage"] = leverage
    frame["scaled"] = frame["raw"] * leverage
    return frame


def sleeve_frames(target: float = VOL_TARGET, window: int = VOL_WINDOW_MONTHS,
                  beta_window: int = BETA_WINDOW_MONTHS,
                  volcarry_vol: pd.Series | None = None) -> dict:
    """The three sleeves, each sized to `target` on its own trailing estimate.

    One frame per sleeve from vol_targeted - raw, vol, leverage, scaled - on
    the sleeve's own history. The momentum sleeve goes in beta-hedged, the
    pairs book is sized on its daily P&L, and the vol sleeve on its trailing
    vol unless a forecast is handed in. Sections 11, 12 and 13 all start from
    exactly this, which is the point of it being one function: the leverage
    a month runs at is decided here, once, and the later sections only
    change what is done with it.
    """
    market = market_monthly()
    xsmom = beta_hedged(xsmom_monthly(), market, beta_window)["hedged"].rename("xsmom")
    statarb = statarb_monthly()
    statarb.index = statarb.index.to_period("M").to_timestamp("M")
    volcarry = volcarry_monthly()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    return {
        "statarb": vol_targeted(statarb, statarb_trailing_vol(), target),
        "volcarry": vol_targeted(volcarry, trailing_vol(volcarry, window)
                                 if volcarry_vol is None else volcarry_vol, target),
        "xsmom": vol_targeted(xsmom, trailing_vol(xsmom, window), target),
    }


def vol_target_study(lookback: int = LOOKBACK_MONTHS, target: float = VOL_TARGET,
                     window: int = VOL_WINDOW_MONTHS,
                     beta_window: int = BETA_WINDOW_MONTHS,
                     cap: float = LEVERAGE_CAP,
                     volcarry_vol: pd.Series | None = None) -> dict:
    """The three-sleeve table again, with every sleeve levered to one vol.

    The last unticked item in the limitations list. The sleeves run at 1.5%,
    1.7% and 17% vol, and section 8 showed what that does to the one scheme
    that does not read a covariance: equal weight was a momentum book with two
    small positions attached. Every real multi-strategy desk sizes sleeves to
    a risk budget before an allocator sees them, so this does that, with the
    same discipline as the hedge: a trailing estimate, shifted a month, and
    nothing in the scale factor has seen the return it multiplies.

    The momentum sleeve goes in already beta-hedged, because section 10 is
    where the panel was left. Both walk-forwards run on exactly the months
    all three scaled sleeves exist, so the raw column here is not quite the
    hedged column of section 10 - three months shorter at the start, which
    is the daily window on the pairs book filling.

    The uncapped rule asks for whatever leverage the vol says, which on a
    1.5%-vol pairs book is 6x on an average month and more after a quiet one.
    A prime broker has a view on that, so the walk-forward is also run with
    every sleeve's leverage capped at `cap`, and the two are reported side by
    side rather than picking the one that looks better.

    volcarry_vol : a vol forecast for the vol sleeve to size on instead of
        its trailing estimate, on the same month-end index and already
        shifted so that the value at t was known before t. Section 12 passes
        the implied one; the other two sleeves are sized as above either way,
        so the only thing that differs between the two runs is that forecast.
    """
    frames = sleeve_frames(target, window, beta_window, volcarry_vol)
    scaled_panel = pd.DataFrame({n: f["scaled"] for n, f in frames.items()}).dropna()
    raw_panel = pd.DataFrame({n: f["raw"] for n, f in frames.items()}).loc[scaled_panel.index]
    leverage = pd.DataFrame({n: f["leverage"] for n, f in frames.items()}).loc[scaled_panel.index]
    capped_panel = (raw_panel * leverage.clip(upper=cap)).loc[scaled_panel.index]

    sleeves = {}
    for name, frame in frames.items():
        lev = leverage[name]
        worst_raw = raw_panel[name].idxmin()
        worst_scaled = scaled_panel[name].idxmin()
        sleeves[name] = {
            "overlap_raw": performance(raw_panel[name]),
            "overlap_scaled": performance(scaled_panel[name]),
            "own_history_raw": performance(frame["raw"]),
            "own_history_scaled": performance(frame["scaled"]),
            "own_history_months": int(len(frame)),
            "own_history_first": f"{frame.index[0]:%Y-%m}",
            "leverage": {"mean": float(lev.mean()), "min": float(lev.min()),
                         "max": float(lev.max()), "last": float(lev.iloc[-1])},
            "worst_raw_month": f"{worst_raw:%Y-%m}",
            "leverage_into_worst_raw_month": float(lev.loc[worst_raw]),
            "worst_scaled_month": f"{worst_scaled:%Y-%m}",
            "leverage_into_worst_scaled_month": float(lev.loc[worst_scaled]),
            # how far the realized vol of the scaled sleeve lands from the target
            "realized_over_target": float(performance(scaled_panel[name])["ann_vol"] / target),
            "share_of_months_capped": float((lev > cap).mean()),
            "overlap_capped": performance(capped_panel[name]),
        }

    return {
        "target": float(target),
        "leverage_cap": float(cap),
        "window_months": int(window),
        "window_days_statarb": int(VOL_WINDOW_DAYS),
        "n_months": int(len(scaled_panel)),
        "first": str(scaled_panel.index[0].date()),
        "last": str(scaled_panel.index[-1].date()),
        "sleeves": sleeves,
        "correlation_raw": {a: {b: float(raw_panel[a].corr(raw_panel[b]))
                                for b in raw_panel.columns} for a in raw_panel.columns},
        "correlation_scaled": {a: {b: float(scaled_panel[a].corr(scaled_panel[b]))
                                   for b in scaled_panel.columns} for a in scaled_panel.columns},
        "walk_forward_raw": walk_forward(raw_panel, lookback=lookback),
        "walk_forward_scaled": walk_forward(scaled_panel, lookback=lookback),
        "walk_forward_capped": walk_forward(capped_panel, lookback=lookback),
    }


def print_vol_target(study: dict) -> None:
    print(f"\n12. LEVER EVERY SLEEVE TO {study['target']:.0%} VOL BEFORE ALLOCATING")
    print(f"   Trailing {study['window_months']}-month vol for volcarry and xsmom, "
          f"trailing {study['window_days_statarb']}-day vol from daily P&L for statarb, "
          "all shifted one month.")
    print(f"   {study['n_months']} months, {study['first']} to {study['last']}.\n")
    print(f"{'sleeve':>10} {'vol raw':>8} {'scaled':>8} {'Sharpe raw':>11} {'scaled':>8} "
          f"{'worst raw':>10} {'scaled':>8} {'lev mean':>9} {'range':>13}")
    for name, s in study["sleeves"].items():
        a, b, lev = s["overlap_raw"], s["overlap_scaled"], s["leverage"]
        print(f"{name:>10} {a['ann_vol']:>8.2%} {b['ann_vol']:>8.2%} "
              f"{a['sharpe']:>+11.2f} {b['sharpe']:>+8.2f} "
              f"{a['worst_month']:>+10.2%} {b['worst_month']:>+8.2%} "
              f"{lev['mean']:>9.1f}x {lev['min']:>5.1f}-{lev['max']:<5.1f}x")
    print()
    for name, s in study["sleeves"].items():
        print(f"   {name}: leverage going into its worst raw month ({s['worst_raw_month']}) "
              f"was {s['leverage_into_worst_raw_month']:.1f}x; into its worst scaled "
              f"month ({s['worst_scaled_month']}) {s['leverage_into_worst_scaled_month']:.1f}x.")
    print("\n   On each sleeve's own history, raw -> scaled Sharpe:")
    for name, s in study["sleeves"].items():
        print(f"     {name:>9} from {s['own_history_first']} ({s['own_history_months']} months): "
              f"{s['own_history_raw']['sharpe']:+.2f} -> {s['own_history_scaled']['sharpe']:+.2f}")
    cr, cs = study["correlation_raw"], study["correlation_scaled"]
    print(f"\n   Correlations raw -> scaled: statarb/xsmom {cr['statarb']['xsmom']:+.2f} -> "
          f"{cs['statarb']['xsmom']:+.2f}, statarb/volcarry {cr['statarb']['volcarry']:+.2f} -> "
          f"{cs['statarb']['volcarry']:+.2f}, volcarry/xsmom {cr['volcarry']['xsmom']:+.2f} -> "
          f"{cs['volcarry']['xsmom']:+.2f}.")

    raw, scaled = study["walk_forward_raw"], study["walk_forward_scaled"]
    capped = study["walk_forward_capped"]
    print(f"\n   Walk-forward, {raw['months_traded']} months traded, raw sleeves against "
          f"levered, and levered with a {study['leverage_cap']:.0f}x cap:")
    print(f"\n{'scheme':>14} {'Sharpe raw':>11} {'scaled':>8} {'capped':>8} {'vol raw':>9} "
          f"{'scaled':>8} {'w(statarb)':>11} {'w(volcarry)':>12} {'w(xsmom)':>9}")
    for name in raw["schemes"]:
        a, b, c = raw["schemes"][name], scaled["schemes"][name], capped["schemes"][name]
        w = b["mean_weight"]
        print(f"{name:>14} {a['sharpe']:>+11.2f} {b['sharpe']:>+8.2f} {c['sharpe']:>+8.2f} "
              f"{a['ann_vol']:>9.2%} {b['ann_vol']:>8.2%} "
              f"{w['statarb']:>11.2f} {w['volcarry']:>12.2f} {w['xsmom']:>9.2f}")
    capped_share = {n: s["share_of_months_capped"] for n, s in study["sleeves"].items()}
    print("   Months at the cap: " + ", ".join(f"{n} {v:.0%}" for n, v in capped_share.items()))


# ---------- 13. size the vol sleeve on the vol it sells ----------

IMPLIED_FIT_MIN_MONTHS = 36   # months of history before the implied rule forecasts anything


def volcarry_implied(**kwargs) -> pd.Series:
    """The implied vol the sleeve sold each month, stamped on the month it sizes.

    volcarry_detail keeps the implied vol of the call sold on the first
    session of each month. That number is known the morning the trade goes
    on, so stamping it on the month it belongs to is not a shift that needs
    arguing about: the vol sold in month t is the one thing about month t a
    desk does know on day one.
    """
    detail = volcarry_detail(**kwargs)
    implied = detail["implied"].copy()
    implied.index = implied.index.to_period("M").to_timestamp("M")
    return implied.rename("implied")


def implied_vol_forecast(returns: pd.Series, implied: pd.Series,
                         min_months: int = IMPLIED_FIT_MIN_MONTHS) -> pd.Series:
    """The sleeve's vol for month t, forecast from the implied vol it sells in t.

    The sleeve's monthly return is a short call's hedged P&L, and that P&L is
    vega times the gap between the vol sold and the vol that happened, so
    its scale moves with the level of vol. The forecast uses that:

        var_t = beta_{t-1} * implied_t^2

    with beta the ratio of the sleeve's summed squared returns to the summed
    squared implieds over every month before t - an expanding regression
    through the origin, so beta at t has not seen month t and the only thing
    about month t in the forecast is the implied, which was known on day
    one. Annualized the same way trailing_vol is, so the two forecasts are
    the same quantity and vol_targeted can take either. NaN until there are
    `min_months` of history to fit on, which on this sleeve means the
    forecast starts in 2010, where the 36-month trailing rule's does.

    The fit is expanding rather than rolling on purpose. A ratio of two sums
    of squares is dominated by the months with the most of them, and a
    36-month window that happens to contain 2008 or 2020 fits a different
    sleeve from one that does not. Everything since 2007 is a better estimate
    of how this P&L scales with vol than the last three years are, and the
    rule has no business forgetting the one crash it has seen.
    """
    frame = pd.concat([returns.rename("r"), implied.rename("iv")], axis=1).dropna()
    beta = ((frame["r"] ** 2).cumsum() / (frame["iv"] ** 2).cumsum()).shift(1)
    beta.iloc[:min_months] = np.nan
    forecast = np.sqrt(MONTHS_PER_YEAR * beta) * frame["iv"]
    return forecast.rename("vol")


def leverage_alignment(frame: pd.DataFrame) -> float:
    """Correlation between the leverage a rule chose and the size of the move
    it chose it for. A sizing rule exists to be small in the big months, so
    this should be negative, and the more negative the better the rule
    anticipated rather than remembered."""
    return float(frame["leverage"].corr(frame["raw"].abs()))


def implied_sizing_study(levered: dict, lookback: int = LOOKBACK_MONTHS,
                         target: float = VOL_TARGET, window: int = VOL_WINDOW_MONTHS,
                         cap: float = LEVERAGE_CAP,
                         min_months: int = IMPLIED_FIT_MIN_MONTHS) -> dict:
    """Section 11's finding was that a trailing estimate is the wrong sizing
    signal for a short-vol sleeve. This sizes it on implied instead, which is
    the premium being sold and is known before the month starts, and reruns
    the sleeve on its own and the allocators on top of it.

    `levered` is the section 11 study, so the trailing-rule column of every
    table here is that section's number and not a re-estimate of it.
    """
    volcarry = volcarry_monthly()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    implied = volcarry_implied()

    rules = {
        "trailing": vol_targeted(volcarry, trailing_vol(volcarry, window), target),
        "implied": vol_targeted(volcarry, implied_vol_forecast(volcarry, implied, min_months), target),
    }
    # Same months for both, so the own-history columns are comparable: the
    # trailing rule's first forecast and the implied rule's land on the same
    # month on this sleeve, but a different min_months would move one.
    common = rules["trailing"].index.intersection(rules["implied"].index)
    rules = {name: frame.loc[common] for name, frame in rules.items()}
    overlap_start = pd.Timestamp(levered["first"])

    worst = volcarry.loc[common].nsmallest(3).index
    sleeve = {}
    for name, frame in rules.items():
        on_overlap = frame.loc[overlap_start:]
        capped = frame["raw"] * frame["leverage"].clip(upper=cap)
        sleeve[name] = {
            "own_history": performance(frame["scaled"]),
            "own_history_capped": performance(capped),
            # the one year that separates the two rules, left out, so the
            # write-up can say how much of the gap is that year
            "own_history_ex_2020": performance(frame["scaled"][frame.index.year != 2020]),
            "overlap": performance(on_overlap["scaled"]),
            "overlap_capped": performance(capped.loc[overlap_start:]),
            "leverage": {"mean": float(frame["leverage"].mean()),
                         "min": float(frame["leverage"].min()),
                         "max": float(frame["leverage"].max())},
            "realized_over_target": float(performance(frame["scaled"])["ann_vol"] / target),
            "alignment": leverage_alignment(frame),
            "leverage_into_worst_months": {f"{d:%Y-%m}": float(frame["leverage"].loc[d])
                                           for d in worst},
            "share_of_months_capped": float((frame["leverage"] > cap).mean()),
        }
    raw = performance(volcarry.loc[common])
    forecasts = pd.DataFrame({n: f["vol"] for n, f in rules.items()})

    with_implied = vol_target_study(lookback=lookback, target=target, window=window,
                                    cap=cap, volcarry_vol=rules["implied"]["vol"])
    return {
        "target": float(target),
        "leverage_cap": float(cap),
        "min_months": int(min_months),
        "n_months": int(len(common)),
        "first": f"{common[0]:%Y-%m}",
        "last": f"{common[-1]:%Y-%m}",
        "worst_months": [f"{d:%Y-%m}" for d in worst],
        "raw_own_history": raw,
        "raw_own_history_ex_2020": performance(volcarry.loc[common][common.year != 2020]),
        "raw_overlap": performance(volcarry.loc[overlap_start:]),
        "forecast_correlation": float(forecasts["trailing"].corr(forecasts["implied"])),
        "sleeve": sleeve,
        "walk_forward_trailing": levered["walk_forward_scaled"],
        "walk_forward_trailing_capped": levered["walk_forward_capped"],
        "walk_forward_implied": with_implied["walk_forward_scaled"],
        "walk_forward_implied_capped": with_implied["walk_forward_capped"],
        "volcarry_on_overlap": with_implied["sleeves"]["volcarry"],
    }


def print_implied_sizing(study: dict) -> None:
    print("\n13. SIZE THE VOL SLEEVE ON THE VOL IT SELLS")
    print("   Implied vol at the sale, times an expanding ratio fitted on the months "
          f"before, against the trailing {VOL_WINDOW_MONTHS}-month rule of section 12.")
    print(f"   {study['n_months']} months, {study['first']} to {study['last']}; "
          f"the two forecasts correlate {study['forecast_correlation']:+.2f}.\n")
    raw = study["raw_own_history"]
    print(f"{'rule':>10} {'Sharpe':>7} {'capped':>7} {'ret':>8} {'vol':>7} "
          f"{'lev mean':>9} {'range':>12} {'corr(lev,|r|)':>14} "
          + " ".join(f"{m:>8}" for m in study["worst_months"]))
    print(f"{'none':>10} {raw['sharpe']:>+7.2f} {'':>7} {raw['ann_return']:>8.2%} "
          f"{raw['ann_vol']:>7.2%}")
    for name, s in study["sleeve"].items():
        own, lev = s["own_history"], s["leverage"]
        print(f"{name:>10} {own['sharpe']:>+7.2f} {s['own_history_capped']['sharpe']:>+7.2f} "
              f"{own['ann_return']:>8.2%} {own['ann_vol']:>7.2%} "
              f"{lev['mean']:>8.1f}x {lev['min']:>5.1f}-{lev['max']:<5.1f}x "
              f"{s['alignment']:>+14.2f} "
              + " ".join(f"{v:>7.1f}x" for v in s["leverage_into_worst_months"].values()))
    print(f"   Without 2020: raw {study['raw_own_history_ex_2020']['sharpe']:+.2f}, "
          + ", ".join(f"{n} {s['own_history_ex_2020']['sharpe']:+.2f}"
                      for n, s in study["sleeve"].items()) + ".")
    ov = study["raw_overlap"]
    print(f"   On the overlap: raw {ov['sharpe']:+.2f}, "
          + ", ".join(f"{n} {s['overlap']['sharpe']:+.2f} (capped {s['overlap_capped']['sharpe']:+.2f})"
                      for n, s in study["sleeve"].items()) + ".")

    tr, im = study["walk_forward_trailing"], study["walk_forward_implied"]
    trc, imc = study["walk_forward_trailing_capped"], study["walk_forward_implied_capped"]
    print(f"\n   Walk-forward, {im['months_traded']} months traded, the vol sleeve sized on "
          f"trailing against implied, uncapped and capped at {study['leverage_cap']:.0f}x:")
    print(f"\n{'scheme':>14} {'trailing':>9} {'implied':>8} {'tr capped':>10} {'im capped':>10} "
          f"{'w(volcarry) tr':>15} {'im':>6}")
    for name in im["schemes"]:
        print(f"{name:>14} {tr['schemes'][name]['sharpe']:>+9.2f} {im['schemes'][name]['sharpe']:>+8.2f} "
              f"{trc['schemes'][name]['sharpe']:>+10.2f} {imc['schemes'][name]['sharpe']:>+10.2f} "
              f"{tr['schemes'][name]['mean_weight']['volcarry']:>15.2f} "
              f"{im['schemes'][name]['mean_weight']['volcarry']:>6.2f}")


# ---------- 14. charge the leverage ----------

FUNDING_SPREAD_BPS = 50.0    # what a prime broker adds to Fed funds on a debit balance, and keeps back on a credit
BORROW_FEE_BPS = 50.0        # general-collateral stock borrow, a year, on the short notional
MARGIN_RATE = 0.15           # portfolio-margin requirement on gross: 1/0.15 = 6.7x gross is the most a hedged book carries
# (spread and borrow multiplier, Fed funds multiplier) for the sensitivity
# table: free leverage first, then the rate with no broker terms at all, then
# the broker terms at half, once, twice and four times the headline numbers
FINANCING_SETTINGS = ((0.0, 0.0), (0.0, 1.0), (0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (4.0, 1.0))
FED_FUNDS_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS"


def fed_funds_monthly(cache: str = "results/fed_funds.csv",
                      url: str = FED_FUNDS_URL) -> pd.Series:
    """Effective Fed funds, monthly average, as an annual decimal.

    FRED's FEDFUNDS, on the month-end index everything else here uses. Cached
    next to the sleeve series, so one download serves every rerun; the file
    is a one-line fetch and is not committed. The month's own average is the rate a month's
    financing is charged at, which is not a forecast of anything: a desk
    knows what its debit balance cost once the statement arrives, and that is
    the number here.
    """
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)["fed_funds"]
    raw = pd.read_csv(url, index_col=0, parse_dates=True)
    series = (raw.iloc[:, 0].astype(float) / 100.0).rename("fed_funds")
    series.index = series.index.to_period("M").to_timestamp("M")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    series.to_frame().to_csv(cache)
    return series


def statarb_occupancy(results_path: str | None = None,
                      trading_path: str | None = None) -> pd.Series:
    """How much of the pairs book was in a position, month by month.

    The sleeve's own output is an equity curve, which says what the book
    earned and nothing about what it held. Financing is charged on what it
    held. Each pair in a position is half a dollar long and half a dollar
    short per dollar of the pair's capital (scan.backtest divides the leg
    return difference by two), and the equal-weight book gives every pair
    1/930 of the capital, so the book's gross exposure at 1x is simply the
    share of pairs with a position on, and the short leg is half of that.
    This recomputes the positions from the committed scan and trading files
    with the same lag backtest() uses - decided today, held from tomorrow -
    and averages the share over each month's days.
    """
    from sleeves.statarb.scan import RESULTS, ZSCORE_WINDOW, generate_positions, rolling_zscore

    results = pd.read_parquet(results_path or RESULTS / "results.parquet")
    trading = pd.read_parquet(trading_path or RESULTS / "trading.parquet")
    held = {}
    for row in results.itertuples():
        z = rolling_zscore(trading[row.a] - row.beta * trading[row.b], ZSCORE_WINDOW)
        held[f"{row.a}/{row.b}"] = generate_positions(z).shift(1).fillna(0).abs()
    daily = pd.DataFrame(held).mean(axis=1)
    monthly = daily.resample("ME").mean()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    return monthly.rename("occupancy")


def atm_call_delta(implied: pd.Series, t_years: float | None = None) -> pd.Series:
    """Delta of the at-the-money call at the sale, from the vol it was sold at.

    At a zero rate, which is what the sleeve prices with, an ATM call's delta
    is N(sigma * sqrt(T) / 2): a little over a half, more when vol is high.
    That is how much stock the hedge buys per dollar of notional on day one.
    The hedge then drifts with spot, and the average over the month is within
    a few points of the opening number either way; the quantity financing
    depends on is delta x leverage minus one, and its second decimal is not
    where the result is.
    """
    from scipy.stats import norm

    if t_years is None:
        from sleeves.volcarry.hedging_study import T_YEARS
        t_years = T_YEARS
    delta = norm.cdf(0.5 * implied.to_numpy(dtype=float) * np.sqrt(t_years))
    return pd.Series(delta, index=implied.index, name="delta")


def long_short_financing(leverage: pd.Series, long: pd.Series, short: pd.Series,
                         spread_bps: float = FUNDING_SPREAD_BPS,
                         borrow_fee_bps: float = BORROW_FEE_BPS) -> pd.Series:
    """Monthly financing, as a fraction of capital, on a book whose shorts fund
    its longs.

    In a prime-brokerage account the short-sale proceeds sit against the long
    debit, so Fed funds cancels: the broker charges funds plus a spread on the
    longs and pays funds minus a spread on the shorts, and what the desk is
    left paying is the two spreads, on every dollar of each leg, plus the
    borrow fee on the shorts. None of that depends on the level of rates,
    which is why a pairs desk does not watch the Fed the way a vol desk
    does. Scales with the leverage, because a 6x book has six times the
    legs. `long` and `short` are the legs per dollar of capital at 1x.
    """
    spread = spread_bps / 10_000.0
    fee = borrow_fee_bps / 10_000.0
    annual = leverage * ((long + short) * spread + short * fee)
    return (annual / MONTHS_PER_YEAR).rename("charge")


def margin_loan_financing(leverage: pd.Series, long: pd.Series, fed_funds: pd.Series,
                          spread_bps: float = FUNDING_SPREAD_BPS) -> pd.Series:
    """Monthly financing on a book that buys more stock than it has capital.

    The vol sleeve's short call is hedged with long stock, delta per dollar
    of notional. At 1x the capital covers it. Levered, the hedge is delta x
    leverage dollars of stock per dollar of capital, and everything past the
    first dollar is a debit balance at Fed funds plus the spread. This is the
    one sleeve whose financing has a rate in it, and it is zero until the
    hedge outgrows the capital, which on a half-delta call is 2x. The
    premium received and the margin on the short option are both left out:
    the premium is a month of cash the broker holds, and option margin is a
    constraint, not a charge.
    """
    borrowed = (leverage * long - 1.0).clip(lower=0.0)
    annual = borrowed * (fed_funds + spread_bps / 10_000.0)
    return (annual / MONTHS_PER_YEAR).rename("charge")


def financed_frames(frames: dict, fed_funds: pd.Series, occupancy: pd.Series,
                    delta: pd.Series, spread_bps: float = FUNDING_SPREAD_BPS,
                    borrow_fee_bps: float = BORROW_FEE_BPS,
                    cap: float = LEVERAGE_CAP) -> dict:
    """Each sleeve's frame with its legs, its financing and its net return.

    Adds, per sleeve: `long` and `short` (the legs per dollar of capital at
    1x), `gross` (leverage times both legs - what a margin desk looks at),
    `charge` and `net` (the month's financing and the scaled return after
    it), and the same two at the leverage cap. The pairs book's legs are its
    occupancy, split evenly; the momentum book is a dollar against a dollar
    by construction; the vol sleeve is delta long and nothing short, and is
    the only one charged a rate.
    """
    out = {}
    for name, frame in frames.items():
        f = frame.copy()
        if name == "statarb":
            occ = occupancy.reindex(f.index)
            f["long"], f["short"] = occ / 2.0, occ / 2.0
        elif name == "xsmom":
            f["long"], f["short"] = 1.0, 1.0
        else:
            f["long"], f["short"] = delta.reindex(f.index), 0.0
        f = f.dropna(subset=["long"])
        for tag, lev in (("", f["leverage"]), ("_capped", f["leverage"].clip(upper=cap))):
            if name == "volcarry":
                charge = margin_loan_financing(lev, f["long"], fed_funds.reindex(f.index),
                                               spread_bps)
            else:
                charge = long_short_financing(lev, f["long"], f["short"], spread_bps,
                                              borrow_fee_bps)
            f["charge" + tag] = charge
            f["net" + tag] = f["raw"] * lev - charge
        f["gross"] = f["leverage"] * (f["long"] + f["short"])
        out[name] = f
    return out


def _financed_panels(fin: dict) -> dict:
    common = None
    for f in fin.values():
        common = f.index if common is None else common.intersection(f.index)
    return {col: pd.DataFrame({n: f[col] for n, f in fin.items()}).loc[common]
            for col in ("scaled", "net", "net_capped")} | {
        "scaled_capped": pd.DataFrame({n: f["raw"] * f["leverage"].clip(upper=LEVERAGE_CAP)
                                       for n, f in fin.items()}).loc[common]}


def financing_study(lookback: int = LOOKBACK_MONTHS, target: float = VOL_TARGET,
                    window: int = VOL_WINDOW_MONTHS, beta_window: int = BETA_WINDOW_MONTHS,
                    cap: float = LEVERAGE_CAP, spread_bps: float = FUNDING_SPREAD_BPS,
                    borrow_fee_bps: float = BORROW_FEE_BPS, margin_rate: float = MARGIN_RATE,
                    settings=FINANCING_SETTINGS,
                    min_months: int = IMPLIED_FIT_MIN_MONTHS) -> dict:
    """Sections 11 and 12 again, with the leverage paid for.

    Both of those ended on the same sentence: the leverage is free. This
    charges it, sleeve by sleeve, the way the account would - spreads and
    borrow on the two long/short books, a margin loan at Fed funds plus a
    spread on the vol sleeve's hedge - and reruns every table on the net
    returns. The sizing rules are untouched, so the leverage a month runs at
    is exactly what sections 11 and 12 chose; only what it costs is new.
    `settings` is the sensitivity table: pairs of (broker-terms multiplier,
    Fed funds multiplier), scaling the spread and borrow fee together and the
    rate separately, because the first is a negotiation and the second is
    not. (0, 0) is free leverage and must reproduce section 12's capped
    column to the last decimal; (0, 1) is the rate with no broker at all.
    """
    fed_funds = fed_funds_monthly()
    occupancy = statarb_occupancy()
    implied = volcarry_implied()
    delta = atm_call_delta(implied)
    volcarry = volcarry_monthly()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    forecast = implied_vol_forecast(volcarry, implied, min_months)
    rules = {
        "trailing": sleeve_frames(target, window, beta_window),
        "implied": sleeve_frames(target, window, beta_window, volcarry_vol=forecast),
    }
    gross_limit = 1.0 / margin_rate

    out = {"spread_bps": float(spread_bps), "borrow_fee_bps": float(borrow_fee_bps),
           "margin_rate": float(margin_rate), "gross_limit": float(gross_limit),
           "leverage_cap": float(cap), "target": float(target), "rules": {}}
    for rule, frames in rules.items():
        fin = financed_frames(frames, fed_funds, occupancy, delta, spread_bps,
                              borrow_fee_bps, cap)
        panels = _financed_panels(fin)
        first = panels["net"].index[0]
        walk_forwards = {
            "walk_forward_gross": walk_forward(panels["scaled"], lookback=lookback),
            "walk_forward_net": walk_forward(panels["net"], lookback=lookback),
            "walk_forward_gross_capped": walk_forward(panels["scaled_capped"], lookback=lookback),
            "walk_forward_net_capped": walk_forward(panels["net_capped"], lookback=lookback),
        }
        # the months the allocators are actually scored on, which are the
        # last `lookback` fewer than the overlap and, here, the ones with the
        # rate at its highest
        traded_from = pd.Timestamp(walk_forwards["walk_forward_net"]["first"])
        sleeves = {}
        for name, f in fin.items():
            on_overlap = f.loc[first:]
            traded = f.loc[traded_from:]
            sleeves[name] = {
                "own_history_first": f"{f.index[0]:%Y-%m}",
                "own_history_months": int(len(f)),
                "own_history_gross": performance(f["scaled"]),
                "own_history_net": performance(f["net"]),
                "own_history_gross_capped": performance(f["raw"] * f["leverage"].clip(upper=cap)),
                "own_history_net_capped": performance(f["net_capped"]),
                "overlap_gross": performance(on_overlap["scaled"]),
                "overlap_net": performance(on_overlap["net"]),
                "overlap_net_capped": performance(on_overlap["net_capped"]),
                "drag_own_history": float(f["charge"].mean() * MONTHS_PER_YEAR),
                "drag_own_history_capped": float(f["charge_capped"].mean() * MONTHS_PER_YEAR),
                "drag_overlap": float(on_overlap["charge"].mean() * MONTHS_PER_YEAR),
                "drag_overlap_capped": float(on_overlap["charge_capped"].mean() * MONTHS_PER_YEAR),
                "traded_gross_capped": performance(traded["raw"] * traded["leverage"].clip(upper=cap)),
                "traded_net_capped": performance(traded["net_capped"]),
                "drag_traded_capped": float(traded["charge_capped"].mean() * MONTHS_PER_YEAR),
                "fed_funds_mean_traded": float(fed_funds.reindex(traded.index).mean()),
                "legs_mean": {"long": float(f["long"].mean()), "short": float(f["short"].mean())},
                "gross_exposure": {"mean": float(f["gross"].mean()), "max": float(f["gross"].max()),
                                   "mean_overlap": float(on_overlap["gross"].mean())},
                "share_of_months_over_margin": float((f["gross"] > gross_limit).mean()),
                "fed_funds_mean": float(fed_funds.reindex(f.index).mean()),
                "fed_funds_mean_overlap": float(fed_funds.reindex(on_overlap.index).mean()),
            }
        out["rules"][rule] = {
            "n_months": int(len(panels["net"])),
            "first": f"{first:%Y-%m}", "last": f"{panels['net'].index[-1]:%Y-%m}",
            "sleeves": sleeves,
            **walk_forwards,
        }

    # the same charge, scaled, on the rule a desk would run (implied, capped)
    rows = []
    for m, rate_m in settings:
        fin = financed_frames(rules["implied"], fed_funds * rate_m, occupancy, delta,
                              spread_bps * m, borrow_fee_bps * m, cap)
        panels = _financed_panels(fin)
        wf = walk_forward(panels["net_capped"], lookback=lookback)
        rows.append({
            "multiplier": float(m), "rate_multiplier": float(rate_m),
            "spread_bps": float(spread_bps * m), "borrow_fee_bps": float(borrow_fee_bps * m),
            "sleeves": {n: {"sharpe": performance(f["net_capped"])["sharpe"],
                            "drag": float(f["charge_capped"].mean() * MONTHS_PER_YEAR)}
                        for n, f in fin.items()},
            "schemes": {n: s["sharpe"] for n, s in wf["schemes"].items()},
        })
    out["sensitivity"] = rows
    return out


def print_financing(study: dict) -> None:
    print("\n14. CHARGE THE LEVERAGE")
    print(f"   {study['spread_bps']:.0f}bp funding spread each side of Fed funds, "
          f"{study['borrow_fee_bps']:.0f}bp borrow on short stock; the vol sleeve's hedge "
          "is a margin loan at Fed funds + spread past 1x.")
    print(f"   Margin line: {study['gross_limit']:.1f}x gross ({study['margin_rate']:.0%} on gross).")
    for rule, r in study["rules"].items():
        print(f"\n   Vol sleeve sized on {rule}; {r['n_months']} months, {r['first']} to {r['last']}.")
        print(f"{'sleeve':>10} {'legs L/S':>11} {'gross':>6} {'max':>6} {'>margin':>8} "
              f"{'drag':>7} {'capped':>7} {'Sharpe gross':>13} {'net':>7} "
              f"{'capped gross':>13} {'net':>7} {'FF':>6}")
        for name, s in r["sleeves"].items():
            g = s["gross_exposure"]
            print(f"{name:>10} {s['legs_mean']['long']:>5.2f}/{s['legs_mean']['short']:<5.2f} "
                  f"{g['mean']:>5.1f}x {g['max']:>5.1f}x {s['share_of_months_over_margin']:>8.0%} "
                  f"{s['drag_own_history']:>7.2%} {s['drag_own_history_capped']:>7.2%} "
                  f"{s['own_history_gross']['sharpe']:>+13.2f} {s['own_history_net']['sharpe']:>+7.2f} "
                  f"{s['own_history_gross_capped']['sharpe']:>+13.2f} "
                  f"{s['own_history_net_capped']['sharpe']:>+7.2f} {s['fed_funds_mean']:>6.2%}")
        print("   On the overlap (Fed funds averaged "
              f"{r['sleeves']['volcarry']['fed_funds_mean_overlap']:.2%}): "
              + ", ".join(f"{n} {s['overlap_gross']['sharpe']:+.2f} -> {s['overlap_net']['sharpe']:+.2f} "
                          f"(drag {s['drag_overlap']:.1%}, capped {s['overlap_net_capped']['sharpe']:+.2f})"
                          for n, s in r["sleeves"].items()) + ".")
        g, n = r["walk_forward_gross"], r["walk_forward_net"]
        gc, nc = r["walk_forward_gross_capped"], r["walk_forward_net_capped"]
        print(f"   On the {n['months_traded']} traded months (Fed funds averaged "
              f"{r['sleeves']['volcarry']['fed_funds_mean_traded']:.2%}), capped: "
              + ", ".join(f"{nm} {sl['traded_gross_capped']['sharpe']:+.2f} -> "
                          f"{sl['traded_net_capped']['sharpe']:+.2f} (drag {sl['drag_traded_capped']:.1%})"
                          for nm, sl in r["sleeves"].items()) + ".")
        print(f"\n   Walk-forward, {n['months_traded']} months traded, before and after financing:")
        print(f"{'scheme':>14} {'gross':>7} {'net':>7} {'capped gross':>13} {'net':>7} "
              f"{'w(statarb/volcarry/xsmom), net capped':>38}")
        for name in n["schemes"]:
            w = nc["schemes"][name]["mean_weight"]
            print(f"{name:>14} {g['schemes'][name]['sharpe']:>+7.2f} {n['schemes'][name]['sharpe']:>+7.2f} "
                  f"{gc['schemes'][name]['sharpe']:>+13.2f} {nc['schemes'][name]['sharpe']:>+7.2f} "
                  f"{w['statarb']:>14.2f} / {w['volcarry']:.2f} / {w['xsmom']:.2f}")
    print("\n   Sensitivity (implied rule, capped): broker terms scaled together, "
          "the rate on or off.")
    print(f"{'FF':>4} {'spread':>7} {'borrow':>7} {'statarb':>8} {'volcarry':>9} {'xsmom':>7}   "
          f"{'equal weight':>12} {'max Sharpe':>11} {'risk parity':>12}")
    for row in study["sensitivity"]:
        s = row["sleeves"]
        print(f"{'on' if row['rate_multiplier'] else 'off':>4} "
              f"{row['spread_bps']:>5.0f}bp {row['borrow_fee_bps']:>5.0f}bp "
              f"{s['statarb']['sharpe']:>+8.2f} {s['volcarry']['sharpe']:>+9.2f} {s['xsmom']['sharpe']:>+7.2f}   "
              f"{row['schemes']['equal weight']:>+12.2f} {row['schemes']['max Sharpe']:>+11.2f} "
              f"{row['schemes']['risk parity']:>+12.2f}")


# ---------- section 14: price the sleeve at today's funding, not the window's ----------

FUNDING_LAG_MONTHS = 1   # the rate the allocator prices with: last month's average, the latest full month it has on day one
# Constant rates the window is re-charged at, to find where the optimizer
# lets go of the sleeve. The top of the range is three times the 2023 peak.
RATE_SWEEP = (0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15)


def repriced_window(fin: dict, index: pd.DatetimeIndex, rate: float,
                    spread_bps: float = FUNDING_SPREAD_BPS,
                    cap: float = LEVERAGE_CAP) -> pd.DataFrame:
    """The trailing window's net returns, with every month's loan charged at `rate`.

    Section 13 estimated on net returns at the rate each month actually paid,
    so a window straddling the 2022 hikes had its first half financed at zero
    and its second at five, and the optimizer saw a sleeve that did not exist
    at either rate. This re-charges the whole window at one rate - the one
    the desk knows on the morning it allocates - so the sleeve it looks at is
    the sleeve it is about to hold. Only the vol sleeve's charge has a rate
    in it (section 13), so the two long/short books come through exactly as
    they were financed. That is not a shortcut, it is the finding: a desk
    that watches the Fed is a desk with a margin loan.
    """
    cols = {}
    for name, f in fin.items():
        w = f.loc[index]
        if name == "volcarry":
            lev = w["leverage"].clip(upper=cap)
            charge = margin_loan_financing(lev, w["long"], pd.Series(rate, index=index), spread_bps)
            cols[name] = w["raw"] * lev - charge
        else:
            cols[name] = w["net_capped"]
    return pd.DataFrame(cols)


def funding_aware_walk_forward(fin: dict, fed_funds: pd.Series,
                               lookback: int = LOOKBACK_MONTHS,
                               lag: int | None = FUNDING_LAG_MONTHS,
                               spread_bps: float = FUNDING_SPREAD_BPS,
                               cap: float = LEVERAGE_CAP,
                               rate_override: float | None = None) -> dict:
    """walk_forward on the capped net panel, with the window re-charged at the
    rate known on day one.

    Same months, same allocators, same realized returns: the month that is
    held is net of what it actually cost. The one thing that differs is what
    the estimator is handed. `lag=None` hands it the window as it was
    financed, which is section 13's allocator and must reproduce it to the
    decimal. `lag=1` re-charges the window at last month's average rate,
    which is the latest full month a desk has on the first of this one.
    `lag=0` uses this month's own average, which the desk does not have yet,
    and is here only to bound what the one-month lag costs - the two differ
    only in the months the Fed moved.

    `rate_override` re-charges every window at one constant rate instead,
    whatever the Fed did. That is not a rule anyone could run; it is the
    sweep that finds the rate at which the optimizer would stop wanting the
    sleeve, which is a different question from whether it was ever charged
    that.

    Keeps the weight path, which walk_forward does not, because the question
    this section asks is not "what was the Sharpe" but "what did max Sharpe
    hold in the month the window finally priced the loan right".
    """
    panels = _financed_panels(fin)
    net = panels["net_capped"]
    known = fed_funds.reindex(net.index) if lag is None else fed_funds.shift(lag).reindex(net.index)
    schemes = allocators()
    realized = {name: [] for name in schemes}
    weights = {name: [] for name in schemes}
    dates, rates, window_rates = [], [], []

    for i in range(lookback, len(net)):
        window = net.index[i - lookback:i]
        t = net.index[i]
        if rate_override is not None:
            rate = float(rate_override)
            train = repriced_window(fin, window, rate, spread_bps, cap)
        elif lag is None:
            train = net.loc[window]
            rate = float(fed_funds.reindex(window).mean())
        else:
            rate = float(known.loc[t])
            train = repriced_window(fin, window, rate, spread_bps, cap)
        mu, cov = estimate(train)
        nxt = net.iloc[i].to_numpy(dtype=float)
        dates.append(t)
        rates.append(rate)
        window_rates.append(float(fed_funds.reindex(window).mean()))
        for name, fn in schemes.items():
            w = np.asarray(fn(mu, cov), dtype=float)
            realized[name].append(float(w @ nxt))
            weights[name].append(w)

    out = {}
    for name in schemes:
        series = pd.Series(realized[name], index=dates)
        w = np.array(weights[name])
        out[name] = {
            **performance(series),
            "mean_weight": dict(zip(net.columns, w.mean(axis=0).round(4))),
            "weight_on_statarb": float(w[:, list(net.columns).index("statarb")].mean()),
            "weight_path": {c: [round(float(x), 4) for x in w[:, j]]
                            for j, c in enumerate(net.columns)},
        }
    return {"months_traded": len(dates), "first": str(dates[0].date()),
            "last": str(dates[-1].date()), "lag_months": lag,
            "dates": [f"{d:%Y-%m}" for d in dates],
            "rate_priced": [round(r, 4) for r in rates],
            "rate_window_mean": [round(r, 4) for r in window_rates],
            "schemes": out}


def funding_forecast_study(lookback: int = LOOKBACK_MONTHS, target: float = VOL_TARGET,
                           window: int = VOL_WINDOW_MONTHS,
                           beta_window: int = BETA_WINDOW_MONTHS,
                           cap: float = LEVERAGE_CAP, spread_bps: float = FUNDING_SPREAD_BPS,
                           borrow_fee_bps: float = BORROW_FEE_BPS,
                           min_months: int = IMPLIED_FIT_MIN_MONTHS,
                           lags=(FUNDING_LAG_MONTHS, 0),
                           rate_sweep=RATE_SWEEP) -> dict:
    """Section 13's allocators again, with the cost of funding treated as a
    forecast rather than a history.

    Section 13 left max Sharpe holding 92% of the vol sleeve on net returns,
    because the trailing window it estimated on was half zero-rate months
    and the net sleeve in that window was still the best Sharpe in it. The
    rate is known on day one the way the implied vol is - the Fed publishes
    it - so the window can be re-charged at today's rate before the optimizer
    sees it. If max Sharpe drops the sleeve once it can see the bill, the
    optimizer is finally doing what the textbook says. If it does not, that
    is a result too, and this reports whichever it is.

    Runs both sizing rules. For each: the allocator as financed (section 13,
    reproduced), re-charged at last month's rate, and re-charged at this
    month's (the bound). Also what the vol sleeve looked like inside the
    first traded month's window under each, since that is the number the
    optimizer was reading when it chose 92%. And a sweep that re-charges
    every window at a constant rate from zero to well past anything the Fed
    has done since 2007, to find the rate at which max Sharpe would actually
    put the sleeve down.
    """
    fed_funds = fed_funds_monthly()
    occupancy = statarb_occupancy()
    implied = volcarry_implied()
    delta = atm_call_delta(implied)
    volcarry = volcarry_monthly()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    forecast = implied_vol_forecast(volcarry, implied, min_months)
    rules = {
        "trailing": sleeve_frames(target, window, beta_window),
        "implied": sleeve_frames(target, window, beta_window, volcarry_vol=forecast),
    }

    out = {"lookback": int(lookback), "leverage_cap": float(cap), "lags": list(lags), "rules": {}}
    for rule, frames in rules.items():
        fin = financed_frames(frames, fed_funds, occupancy, delta, spread_bps,
                              borrow_fee_bps, cap)
        runs = {"as_financed": funding_aware_walk_forward(fin, fed_funds, lookback, None,
                                                           spread_bps, cap)}
        for lag in lags:
            runs[f"repriced_lag{lag}"] = funding_aware_walk_forward(fin, fed_funds, lookback, lag,
                                                                    spread_bps, cap)
        # the vol sleeve as the optimizer saw it in the first traded month's
        # window, as financed and re-charged at the rate it was about to pay
        net = _financed_panels(fin)["net_capped"]
        first_window = net.index[:lookback]
        first_rate = float(fed_funds.shift(FUNDING_LAG_MONTHS).loc[net.index[lookback]])
        seen = {
            "window_first": f"{first_window[0]:%Y-%m}", "window_last": f"{first_window[-1]:%Y-%m}",
            "rate_window_mean": float(fed_funds.reindex(first_window).mean()),
            "rate_priced": first_rate,
            "months_at_or_under_1pct": int((fed_funds.reindex(first_window) <= 0.01).sum()),
            "sleeves_as_financed": {n: performance(net.loc[first_window, n])["sharpe"]
                                    for n in net.columns},
            "sleeves_repriced": {n: performance(s)["sharpe"] for n, s in
                                 repriced_window(fin, first_window, first_rate, spread_bps, cap).items()},
        }
        # and month by month, what max Sharpe held and what the two windows said
        path = {
            "dates": runs["as_financed"]["dates"],
            "rate_window_mean": runs["as_financed"]["rate_window_mean"],
            "rate_priced": runs[f"repriced_lag{lags[0]}"]["rate_priced"],
            "max_sharpe_weight_on_volcarry": {
                k: r["schemes"]["max Sharpe"]["weight_path"]["volcarry"] for k, r in runs.items()},
        }
        sweep = []
        for rate in rate_sweep:
            run = funding_aware_walk_forward(fin, fed_funds, lookback, None, spread_bps, cap,
                                             rate_override=rate)
            sweep.append({
                "rate": float(rate),
                "volcarry_in_first_window": performance(
                    repriced_window(fin, first_window, rate, spread_bps, cap)["volcarry"])["sharpe"],
                "max_sharpe_weight_on_volcarry": run["schemes"]["max Sharpe"]["mean_weight"]["volcarry"],
                "max_sharpe": run["schemes"]["max Sharpe"]["sharpe"],
                "equal_weight": run["schemes"]["equal weight"]["sharpe"],
            })
        out["rules"][rule] = {"runs": runs, "first_window": seen, "path": path,
                              "rate_sweep": sweep}
    return out


def print_funding_forecast(study: dict) -> None:
    print("\n15. PRICE THE SLEEVE AT TODAY'S FUNDING")
    print("   The window re-charged at the rate known on day one (last month's average), "
          f"before the optimizer sees it. Capped {study['leverage_cap']:.0f}x, {study['lookback']}-month window.")
    for rule, r in study["rules"].items():
        seen = r["first_window"]
        print(f"\n   Vol sleeve sized on {rule}. First traded month's window, "
              f"{seen['window_first']} to {seen['window_last']}: the rate averaged "
              f"{seen['rate_window_mean']:.2%} ({seen['months_at_or_under_1pct']} months at or under 1%), "
              f"and the desk was about to pay {seen['rate_priced']:.2%}.")
        print(f"{'sleeve in the window':>22} {'Sharpe, as financed':>20} {'at today''s rate':>16}")
        for n in seen["sleeves_as_financed"]:
            print(f"{n:>22} {seen['sleeves_as_financed'][n]:>+20.2f} {seen['sleeves_repriced'][n]:>+16.2f}")
        runs = r["runs"]
        keys = list(runs)
        print(f"\n   Walk-forward, {runs[keys[0]]['months_traded']} months traded, Sharpe net of what each month cost:")
        print(f"{'scheme':>14} " + " ".join(f"{k:>16}" for k in keys) + f"   {'w(volcarry) as financed -> lag 1':>34}")
        for name in runs[keys[0]]["schemes"]:
            print(f"{name:>14} " + " ".join(f"{runs[k]['schemes'][name]['sharpe']:>+16.2f}" for k in keys)
                  + f"   {runs[keys[0]]['schemes'][name]['mean_weight']['volcarry']:>16.2f} -> "
                  f"{runs[keys[1]]['schemes'][name]['mean_weight']['volcarry']:.2f}")
        print("\n   Every window re-charged at one rate, whatever the Fed did:")
        print(f"{'rate':>6} {'volcarry in 1st window':>23} {'w(volcarry), max Sharpe':>24} "
              f"{'max Sharpe':>11} {'equal weight':>13}")
        for row in r["rate_sweep"]:
            print(f"{row['rate']:>6.0%} {row['volcarry_in_first_window']:>+23.2f} "
                  f"{row['max_sharpe_weight_on_volcarry']:>24.2f} {row['max_sharpe']:>+11.2f} "
                  f"{row['equal_weight']:>+13.2f}")
        path = r["path"]
        print("\n   max Sharpe's weight on the vol sleeve, month by month:")
        print(f"{'month':>8} {'window rate':>12} {'rate priced':>12} " + " ".join(f"{k:>16}" for k in keys))
        for i, d in enumerate(path["dates"]):
            print(f"{d:>8} {path['rate_window_mean'][i]:>12.2%} {path['rate_priced'][i]:>12.2%} "
                  + " ".join(f"{path['max_sharpe_weight_on_volcarry'][k][i]:>16.2f}" for k in keys))


# ---------- 15. shrink the mean on purpose ----------

# Strengths from "the window's mean, untouched" to "the prior, untouched".
# Dense above 0.9 because that is where the 1/N prior's sweep turns out to
# live: the prior's level is the 1/N return, a one-or-two-percent number,
# and the window's means are ten times that, so the blend only stops being
# the window's mean once the window has lost nearly all of its vote.
SHRINK_SWEEP = (0.0, 0.25, 0.5, 0.75, 0.9, 0.94, 0.96, 0.98, 1.0)
VIEW_RATE = 0.12   # the rate_sweep row of section 14 where max Sharpe caught 1/N


def min_variance_return(mu: np.ndarray, cov: np.ndarray) -> float:
    """The expected return of the unconstrained minimum-variance portfolio.

    Jorion's (1986) shrinkage target. It is the one portfolio return that does
    not depend on which asset got lucky in the window: the weights are built
    from the covariance alone, and mu only enters once, averaged through them.
    """
    inv = np.linalg.inv(cov)
    one = np.ones(len(mu))
    return float((one @ inv @ mu) / (one @ inv @ one))


def equal_weight_prior(mu: np.ndarray, cov: np.ndarray,
                       level: str = "1/N return") -> np.ndarray:
    """The expected returns under which 1/N is the max-Sharpe portfolio.

    Reverse optimization (src/black_litterman.py), with equal weight standing
    in for the market: pi = delta * Sigma * w_eq. Max Sharpe on pi returns
    w_eq for any positive delta, so delta only sets the prior's level. By
    default the level is the window's own 1/N return, so the blend is in the
    same units as the mean it is blended with. In absolute value: four of the
    nineteen real windows have 1/N losing money over them, and the honest
    version of "the prior is that equal weight is right" is not "the prior is
    that the book should be shorted".

    `level="window norm"` scales the prior to the mean's own Euclidean norm
    instead. Section 16 needs that: the 1/N return is a one-percent number
    and the sleeves' means are ten times it, so on the default scale a
    strength of 0.96 is where the two vectors are the same size, and the
    same strength is a different amount of shrinkage in every window.
    """
    n = len(mu)
    w = np.ones(n) / n
    return _prior_level(mu, cov, level) * (cov @ w)


def bayes_stein_strength(mu: np.ndarray, cov: np.ndarray, months: int) -> float:
    """How far Jorion's estimator pulls the window's means toward the
    minimum-variance return, from the data alone.

        phi = (N + 2) / ((N + 2) + T * (mu - mu0)' Sigma^-1 (mu - mu0))

    T is the number of observations the means were estimated from and the
    quadratic form is in the same units, so mu and Sigma are taken back to
    monthly before it is evaluated. Means that already agree with the target
    get shrunk all the way (phi -> 1); means that disagree by many standard
    errors are left alone (phi -> 0); and more months is less shrinkage, which
    is the whole content of the estimator - the window's mean is trusted in
    proportion to how much of it there is.
    """
    n = len(mu)
    gap = mu - min_variance_return(mu, cov)
    distance = months * float(gap @ np.linalg.inv(cov) @ gap) / MONTHS_PER_YEAR
    return (n + 2) / ((n + 2) + distance)


def shrunk_mean(mu: np.ndarray, cov: np.ndarray, strength: float,
                target: str = "min variance", level: str = "1/N return") -> np.ndarray:
    """(1 - strength) * the window's mean + strength * the prior."""
    if target == "min variance":
        prior = np.full(len(mu), min_variance_return(mu, cov))
    elif target == "1/N":
        prior = equal_weight_prior(mu, cov, level)
    else:
        raise ValueError(f"no such target: {target!r}")
    return (1.0 - strength) * mu + strength * prior


def shrunk_walk_forward(panel: pd.DataFrame, lookback: int = LOOKBACK_MONTHS,
                        strength: float | str = 0.0,
                        target: str = "min variance", level: str = "1/N return") -> dict:
    """Max Sharpe on the trailing window, with the mean shrunk before it looks.

    Same months and the same realized returns as walk_forward; the one thing
    that differs is the mean the optimizer is handed. `strength` is a number
    in [0, 1], or "bayes-stein" to let each window pick its own. At 0 this is
    walk_forward's max Sharpe to the decimal; at 1 toward the min-variance
    return it is min variance (a constant mean leaves only risk to optimize),
    and at 1 toward the 1/N prior it is equal weight.
    """
    realized, weights, strengths, dates = [], [], [], []
    for i in range(lookback, len(panel)):
        train = panel.iloc[i - lookback:i]
        mu, cov = estimate(train)
        phi = bayes_stein_strength(mu, cov, lookback) if strength == "bayes-stein" else float(strength)
        m = shrunk_mean(mu, cov, phi, target, level)
        # A flat mean leaves only risk to optimize, so that endpoint is min
        # variance by construction rather than by whatever SLSQP makes of a
        # Sharpe whose numerator has no sign (a window where the min-variance
        # return is negative hands it one, and it maximizes the risk instead).
        w = min_variance_weights(cov) if np.ptp(m) < 1e-12 else max_sharpe_weights(m, cov)
        w = np.asarray(w, dtype=float)
        realized.append(float(w @ panel.iloc[i].to_numpy(dtype=float)))
        weights.append(w)
        strengths.append(phi)
        dates.append(panel.index[i])
    w = np.array(weights)
    return {
        "months_traded": len(dates), "target": target,
        "strength": strength if strength == "bayes-stein" else float(strength),
        "mean_strength": float(np.mean(strengths)),
        "strength_path": [round(float(x), 4) for x in strengths],
        "realized_path": [float(x) for x in realized],
        **performance(pd.Series(realized, index=dates)),
        "mean_weight": dict(zip(panel.columns, w.mean(axis=0).round(4))),
    }


def shrinkage_study(lookback: int = LOOKBACK_MONTHS, target: float = VOL_TARGET,
                    window: int = VOL_WINDOW_MONTHS,
                    beta_window: int = BETA_WINDOW_MONTHS,
                    cap: float = LEVERAGE_CAP, spread_bps: float = FUNDING_SPREAD_BPS,
                    borrow_fee_bps: float = BORROW_FEE_BPS,
                    min_months: int = IMPLIED_FIT_MIN_MONTHS,
                    strengths=SHRINK_SWEEP, view_rate: float = VIEW_RATE) -> dict:
    """Section 14's accidental result, done on purpose.

    Section 14 found that charging the window a 12% loan is what it takes
    for max Sharpe to catch equal weight, and read that as a haircut on the
    winning sleeve's mean - shrinkage through the back door. This is the
    front door: the same net capped panel, the same 19 months, and max
    Sharpe handed a mean that has been shrunk toward a prior before it
    allocates. Two priors, because the two textbook ones end in different
    places - Jorion's minimum-variance return, under which full shrinkage
    is min variance, and the 1/N-implied return, under which it is equal
    weight. A sweep of strengths for each, and for Jorion's the strength
    the estimator picks from the window on its own, which is the version
    nobody tuned. The 12% book is run alongside so the two can be compared
    on what they held rather than on what they scored.
    """
    fed_funds = fed_funds_monthly()
    occupancy = statarb_occupancy()
    implied = volcarry_implied()
    delta = atm_call_delta(implied)
    volcarry = volcarry_monthly()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    forecast = implied_vol_forecast(volcarry, implied, min_months)
    rules = {
        "trailing": sleeve_frames(target, window, beta_window),
        "implied": sleeve_frames(target, window, beta_window, volcarry_vol=forecast),
    }

    out = {"lookback": int(lookback), "leverage_cap": float(cap),
           "strengths": [float(s) for s in strengths], "view_rate": float(view_rate), "rules": {}}
    for rule, frames in rules.items():
        fin = financed_frames(frames, fed_funds, occupancy, delta, spread_bps,
                              borrow_fee_bps, cap)
        net = _financed_panels(fin)["net_capped"]
        plain = walk_forward(net, lookback=lookback)["schemes"]
        view = funding_aware_walk_forward(fin, fed_funds, lookback, None, spread_bps, cap,
                                          rate_override=view_rate)["schemes"]["max Sharpe"]
        out["rules"][rule] = {
            "months_traded": len(net) - lookback,
            "equal_weight": plain["equal weight"]["sharpe"],
            "min_variance": plain["min variance"]["sharpe"],
            "max_sharpe": plain["max Sharpe"]["sharpe"],
            "sweeps": {t: [shrunk_walk_forward(net, lookback, s, t) for s in strengths]
                       for t in ("min variance", "1/N")},
            "bayes_stein": shrunk_walk_forward(net, lookback, "bayes-stein", "min variance"),
            "view": {"rate": float(view_rate), "sharpe": view["sharpe"],
                     "mean_weight": view["mean_weight"]},
        }
        # The strength that did best toward 1/N, read off the answer. Reported
        # as what it is - the ceiling a tuned knob reaches - not as a rule.
        best = max(out["rules"][rule]["sweeps"]["1/N"], key=lambda r: r["sharpe"])
        out["rules"][rule]["best_toward_1n"] = {
            "strength": best["strength"], "sharpe": best["sharpe"],
            "over_equal_weight": best["sharpe"] - plain["equal weight"]["sharpe"],
            "mean_weight": best["mean_weight"]}
    return out


def print_shrinkage(study: dict) -> None:
    print("\n16. SHRINK THE MEAN ON PURPOSE")
    print("   Max Sharpe on the net capped panel, the window's mean pulled toward a prior "
          f"before it allocates. Capped {study['leverage_cap']:.0f}x, {study['lookback']}-month window.")
    for rule, r in study["rules"].items():
        print(f"\n   Vol sleeve sized on {rule}. Equal weight {r['equal_weight']:+.2f}, "
              f"max Sharpe {r['max_sharpe']:+.2f}, min variance {r['min_variance']:+.2f}.")
        print(f"{'strength':>9} {'toward min variance':>20} {'w(vol)':>7} {'toward 1/N':>12} {'w(vol)':>7}")
        for a, b in zip(r["sweeps"]["min variance"], r["sweeps"]["1/N"]):
            print(f"{a['strength']:>9.2f} {a['sharpe']:>+20.2f} {a['mean_weight']['volcarry']:>7.2f} "
                  f"{b['sharpe']:>+12.2f} {b['mean_weight']['volcarry']:>7.2f}")
        bs = r["bayes_stein"]
        print(f"\n   Bayes-Stein, strength from the window: {bs['mean_strength']:.2f} on average "
              f"({min(bs['strength_path']):.2f} to {max(bs['strength_path']):.2f}), "
              f"Sharpe {bs['sharpe']:+.2f}, holding "
              + ", ".join(f"{k} {v:.2f}" for k, v in bs["mean_weight"].items()))
        v = r["view"]
        print(f"   The {v['rate']:.0%} loan of section 14: Sharpe {v['sharpe']:+.2f}, holding "
              + ", ".join(f"{k} {v['mean_weight'][k]:.2f}" for k in v["mean_weight"]))
        b = r["best_toward_1n"]
        print(f"   Best strength toward 1/N, chosen after the fact: {b['strength']:.2f} "
              f"(the window keeps {1 - b['strength']:.0%} of the vote), Sharpe {b['sharpe']:+.2f}, "
              f"{b['over_equal_weight']:+.2f} over equal weight, holding "
              + ", ".join(f"{k} {v:.2f}" for k, v in b["mean_weight"].items()))

# ---------- 16. choose the strength out of sample ----------
#
# Section 15 read 0.96 off the answer. Here nothing is allowed to: each month
# the strength traded is the one with the best realized Sharpe over the months
# already traded, judged on the last CHOICE_MEMORY_MONTHS of them, and no
# strength is chosen at all until there are CHOICE_MIN_MONTHS to judge on. On a
# 24-month estimation window that leaves very little, so the section also runs
# on 12 (what --quick does), which trades 31 months instead of 19.
CHOICE_MEMORY_MONTHS = 12
CHOICE_MIN_MONTHS = 6
CHOICE_LOOKBACKS = (24, 12)


def _prior_level(mu: np.ndarray, cov: np.ndarray, level: str) -> float:
    """Multiplier that puts the 1/N prior on the scale `level` asks for."""
    n = len(mu)
    w = np.ones(n) / n
    base = cov @ w
    if level == "1/N return":
        return abs(float(w @ mu)) / float(w @ base)
    if level == "window norm":
        return float(np.linalg.norm(mu) / np.linalg.norm(base))
    raise ValueError(f"no such level: {level!r}")


def chosen_strength_walk_forward(panel: pd.DataFrame, lookback: int = LOOKBACK_MONTHS,
                                 strengths=SHRINK_SWEEP, target: str = "1/N",
                                 level: str = "1/N return",
                                 memory: int = CHOICE_MEMORY_MONTHS,
                                 min_months: int = CHOICE_MIN_MONTHS) -> dict:
    """The nested walk-forward: pick the strength from the past, then trade it.

    Every strength in the sweep is run as its own shrunk_walk_forward, which
    gives one realized return per strength per traded month. On the first of
    each month the strength with the best Sharpe over the previous `memory`
    traded months is chosen and that month's return is taken from its path.
    The first `min_months` traded months are spent building the record and are
    not traded by the chooser, so the comparisons at the end - against 1/N,
    against the unshrunk mean, against the single best strength over those
    same months - are all on the months the chooser actually held something.

    The in-sample sweep is kept too (`sweep`), over all traded months, so the
    hump the chooser is trying to find can be seen next to what it found.
    """
    strengths = [float(s) for s in strengths]
    runs = {s: shrunk_walk_forward(panel, lookback, s, target, level) for s in strengths}
    paths = np.array([runs[s]["realized_path"] for s in strengths])
    dates = list(panel.index[lookback:])
    chosen, held, held_dates = [], [], []
    for j in range(paths.shape[1]):
        if j < min_months:
            continue
        record = paths[:, max(0, j - memory):j]
        sd = record.std(axis=1, ddof=1)
        score = np.where(sd > 0, record.mean(axis=1) / np.where(sd > 0, sd, 1.0), -np.inf)
        k = int(np.argmax(score))
        chosen.append(strengths[k])
        held.append(float(paths[k, j]))
        held_dates.append(dates[j])
    held = pd.Series(held, index=held_dates)
    same_months = {s: performance(pd.Series(paths[i, min_months:], index=held_dates))["sharpe"]
                   for i, s in enumerate(strengths)}
    hindsight = max(same_months, key=same_months.get)
    switches = int(sum(a != b for a, b in zip(chosen, chosen[1:])))
    return {
        "lookback": int(lookback), "target": target, "level": level,
        "memory": int(memory), "min_months": int(min_months),
        "months_traded": len(dates), "months_chosen": len(held),
        "first_chosen": f"{held_dates[0]:%Y-%m}", "last_chosen": f"{held_dates[-1]:%Y-%m}",
        "strength_path": chosen, "switches": switches,
        "months_at": {f"{s:.2f}": int(sum(c == s for c in chosen)) for s in strengths},
        "chosen": performance(held),
        "same_months": {f"{s:.2f}": v for s, v in same_months.items()},
        "equal_weight": same_months[1.0] if 1.0 in same_months else None,
        "unshrunk": same_months[0.0] if 0.0 in same_months else None,
        "hindsight": {"strength": hindsight, "sharpe": same_months[hindsight]},
        "sweep": {f"{s:.2f}": {"sharpe": runs[s]["sharpe"], "mean_weight": runs[s]["mean_weight"]}
                  for s in strengths},
    }


def chosen_strength_study(target: float = VOL_TARGET, window: int = VOL_WINDOW_MONTHS,
                          beta_window: int = BETA_WINDOW_MONTHS,
                          cap: float = LEVERAGE_CAP, spread_bps: float = FUNDING_SPREAD_BPS,
                          borrow_fee_bps: float = BORROW_FEE_BPS,
                          min_months: int = IMPLIED_FIT_MIN_MONTHS,
                          strengths=SHRINK_SWEEP, lookbacks=CHOICE_LOOKBACKS,
                          levels=("1/N return", "window norm"),
                          memory: int = CHOICE_MEMORY_MONTHS,
                          choice_min: int = CHOICE_MIN_MONTHS) -> dict:
    """Section 15's hump, with the strength chosen before the month, not after.

    Same net capped panels as section 15 - both sizing rules - run at both
    estimation windows, and on both scales of the 1/N prior: the one section
    15 used, where the prior's level is the window's 1/N return and the hump
    sits above 0.9 because that level is a tenth of the mean's, and one where
    the prior is scaled to the mean's own norm, so a strength of a half means
    the two have an equal say. The second is not a different estimator - max
    Sharpe only reads the direction of the mean, so every book on the one dial
    is somewhere on the other - but the same number on it means the same
    amount of shrinkage in every window, which on the first dial it does not.
    """
    fed_funds = fed_funds_monthly()
    occupancy = statarb_occupancy()
    implied = volcarry_implied()
    delta = atm_call_delta(implied)
    volcarry = volcarry_monthly()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    forecast = implied_vol_forecast(volcarry, implied, min_months)
    rules = {
        "trailing": sleeve_frames(target, window, beta_window),
        "implied": sleeve_frames(target, window, beta_window, volcarry_vol=forecast),
    }
    out = {"leverage_cap": float(cap), "strengths": [float(s) for s in strengths],
           "memory": int(memory), "min_months": int(choice_min),
           "lookbacks": [int(l) for l in lookbacks], "levels": list(levels), "rules": {}}
    for rule, frames in rules.items():
        fin = financed_frames(frames, fed_funds, occupancy, delta, spread_bps,
                              borrow_fee_bps, cap)
        net = _financed_panels(fin)["net_capped"]
        out["rules"][rule] = {
            str(lb): {lvl: chosen_strength_walk_forward(net, lb, strengths, "1/N", lvl,
                                                        memory, choice_min)
                      for lvl in levels}
            for lb in lookbacks}
    return out


def print_chosen_strength(study: dict) -> None:
    print("\n17. CHOOSE THE STRENGTH OUT OF SAMPLE")
    print(f"   Toward 1/N, capped {study['leverage_cap']:.0f}x. Each month the strength with "
          f"the best Sharpe over the last {study['memory']} traded months, after "
          f"{study['min_months']} months of record.")
    for rule, by_lookback in study["rules"].items():
        for lb, by_level in by_lookback.items():
            for level, r in by_level.items():
                print(f"\n   {rule} rule, {lb}-month window, prior scaled to the {level}: "
                      f"{r['months_chosen']} months chosen, {r['first_chosen']} to {r['last_chosen']}")
                print(f"      sweep over all {r['months_traded']} months: " + " | ".join(
                    f"{s} {v['sharpe']:+.2f}" for s, v in r["sweep"].items()))
                print(f"      chosen {r['chosen']['sharpe']:+.2f}   1/N {r['equal_weight']:+.2f}   "
                      f"unshrunk {r['unshrunk']:+.2f}   best single strength on the same months "
                      f"{r['hindsight']['strength']:.2f} at {r['hindsight']['sharpe']:+.2f}")
                print("      held: " + ", ".join(f"{s} x{n}" for s, n in r["months_at"].items() if n)
                      + f"; {r['switches']} switches")


# ---------- 17. run the regime test on the window, not on the answer ----------
#
# Section 16 ended on a reading: the chooser's 12-month path was a regime
# switch, trust the window through 2023 and stop in 2024, and the honest
# allocator might be the section 3 test run on the trailing window, holding
# the window's mean when the sleeves can be told apart and 1/N when they
# cannot. Here that allocator is built and the reading is checked against
# it. GATE_SWEEP is in t-statistic units; 1.0 is the line section 3 drew.
GATE_SWEEP = (0.5, 1.0, 1.5, 2.0, 2.5)


def pairwise_gap_tstat(train: pd.DataFrame) -> float:
    """Section 3's statistic on more than two sleeves: the largest Welch t
    over every pair, signed by the pair that produced it.

    With three sleeves there are three gaps, and the one that decides whether
    the optimizer has anything to work with is the biggest of them: if no two
    means can be told apart, neither can any book built from them. A max of
    three t-statistics is biased upward against one, which only makes the
    gate below more willing to trust the window, which is the direction the
    section's finding is robust to.
    """
    cols = list(train.columns)
    best = 0.0
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pair = pd.DataFrame({"statarb": train[a].to_numpy(), "volcarry": train[b].to_numpy()})
            t = return_gap_tstat(pair)["tstat"]
            if abs(t) > abs(best):
                best = t
    return float(best)


def regime_gate_walk_forward(panel: pd.DataFrame, lookback: int = LOOKBACK_MONTHS,
                             thresholds=GATE_SWEEP) -> dict:
    """Hold the window's mean when the window says the sleeves differ, and
    1/N when it says they do not.

    Each month the section 3 statistic is run on the same trailing window the
    optimizer estimates on, so the decision is made from what was known on
    the first of the month and nothing else - no record of realized returns,
    which is the thing section 16's chooser needed six months to build. A
    threshold is a line on that statistic: at or above it the month's return
    is unshrunk max Sharpe's, below it equal weight's. The two endpoint books
    are the ones section 16 found the chooser switching between, so this is
    the chooser's path with the chooser taken out and a test put in.

    Also reported: the statistic's correlation with the next month's gap
    between the two books, and the inverted gate (trust the window when the
    statistic is BELOW the line), because if the test points the wrong way
    the inversion is where the evidence for that lives. It is not a rule;
    it is a diagnosis.
    """
    unshrunk = shrunk_walk_forward(panel, lookback, 0.0, "1/N")
    equal = shrunk_walk_forward(panel, lookback, 1.0, "1/N")
    pu = np.array(unshrunk["realized_path"])
    pe = np.array(equal["realized_path"])
    dates = list(panel.index[lookback:])
    stats = np.array([pairwise_gap_tstat(panel.iloc[i - lookback:i])
                      for i in range(lookback, len(panel))])
    size = np.abs(stats)
    edge = pu - pe

    def gated(mask: np.ndarray) -> dict:
        path = np.where(mask, pu, pe)
        return {**performance(pd.Series(path, index=dates)),
                "months_trusting_window": int(mask.sum()),
                "switches": int((mask[1:] != mask[:-1]).sum()),
                "realized_path": [float(x) for x in path],
                "trust_path": [bool(m) for m in mask]}

    gates = {f"{t:.1f}": gated(size >= t) for t in thresholds}
    inverted = {f"{t:.1f}": gated(size < t) for t in thresholds}
    # how the window's mean did in the months the statistic was high vs low,
    # which is the direct reading of whether separable means persist
    median = float(np.median(size))
    high, low = size >= median, size < median
    return {
        "lookback": int(lookback), "months_traded": len(dates),
        "first": f"{dates[0]:%Y-%m}", "last": f"{dates[-1]:%Y-%m}",
        "thresholds": [float(t) for t in thresholds],
        "tstat_path": [round(float(s), 3) for s in stats],
        "unshrunk": performance(pd.Series(pu, index=dates)),
        "equal_weight": performance(pd.Series(pe, index=dates)),
        "gates": gates, "inverted": inverted,
        "corr_tstat_next_edge": float(np.corrcoef(size, edge)[0, 1]) if size.std() > 0 else 0.0,
        "edge_when_separable": float(edge[high].mean()) if high.any() else 0.0,
        "edge_when_not": float(edge[low].mean()) if low.any() else 0.0,
        "median_tstat": median,
        "oracle": performance(pd.Series(np.maximum(pu, pe), index=dates)),
    }


def sleeve_persistence(panel: pd.DataFrame, lookback: int = LOOKBACK_MONTHS) -> dict:
    """Correlation of each sleeve's trailing mean with its next month.

    The gate trusts the window on the premise that a sleeve whose mean the
    window can resolve keeps that mean next month. This is that premise as
    one number per sleeve: positive and the window's mean is a forecast,
    negative and it is a description of a run that is ending.
    """
    out = {}
    for c in panel.columns:
        trail = panel[c].rolling(lookback).mean().shift(1)
        ok = trail.notna()
        out[c] = float(np.corrcoef(trail[ok], panel[c][ok])[0, 1]) if ok.sum() > 2 else 0.0
    return out


def chooser_agreement(gate: dict, chooser: dict) -> dict:
    """How often the gate and section 16's chooser held the same end of the dial.

    The chooser starts `min_months` later than the gate, so the comparison is
    on the chooser's months. A chosen strength under a half counts as the
    window's end, which on the 1/N-return dial is anything the chooser ever
    held below 0.9.
    """
    offset = gate["months_traded"] - chooser["months_chosen"]
    chooser_trusts = [s < 0.5 for s in chooser["strength_path"]]
    out = {}
    for t, g in gate["gates"].items():
        gate_trusts = g["trust_path"][offset:]
        agree = sum(a == b for a, b in zip(gate_trusts, chooser_trusts))
        out[t] = {"agree_months": int(agree), "of": len(chooser_trusts),
                  "agreement": agree / len(chooser_trusts)}
    return out


def regime_gate_study(target: float = VOL_TARGET, window: int = VOL_WINDOW_MONTHS,
                      beta_window: int = BETA_WINDOW_MONTHS,
                      cap: float = LEVERAGE_CAP, spread_bps: float = FUNDING_SPREAD_BPS,
                      borrow_fee_bps: float = BORROW_FEE_BPS,
                      min_months: int = IMPLIED_FIT_MIN_MONTHS,
                      thresholds=GATE_SWEEP, lookbacks=CHOICE_LOOKBACKS,
                      chosen: dict | None = None) -> dict:
    """Section 16's reading, built as an allocator and run on the same panels.

    Same net capped panels, both sizing rules, both estimation windows. For
    each, the gate at every threshold, the inverted gate, the statistic's
    path, and - when section 16's result is passed in - how often the gate
    and the chooser agreed on which end of the dial to hold.
    """
    fed_funds = fed_funds_monthly()
    occupancy = statarb_occupancy()
    implied = volcarry_implied()
    delta = atm_call_delta(implied)
    volcarry = volcarry_monthly()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    forecast = implied_vol_forecast(volcarry, implied, min_months)
    rules = {
        "trailing": sleeve_frames(target, window, beta_window),
        "implied": sleeve_frames(target, window, beta_window, volcarry_vol=forecast),
    }
    out = {"leverage_cap": float(cap), "thresholds": [float(t) for t in thresholds],
           "lookbacks": [int(l) for l in lookbacks], "rules": {}}
    for rule, frames in rules.items():
        fin = financed_frames(frames, fed_funds, occupancy, delta, spread_bps,
                              borrow_fee_bps, cap)
        net = _financed_panels(fin)["net_capped"]
        out["rules"][rule] = {}
        for lb in lookbacks:
            gate = regime_gate_walk_forward(net, lb, thresholds)
            gate["persistence"] = sleeve_persistence(net, lb)
            if chosen is not None:
                gate["chooser_agreement"] = chooser_agreement(
                    gate, chosen["rules"][rule][str(lb)]["1/N return"])
            out["rules"][rule][str(lb)] = gate
    return out


def print_regime_gate(study: dict) -> None:
    print("\n18. RUN THE REGIME TEST ON THE WINDOW")
    print("   Section 3's t-statistic on the trailing window each month. At or above the line, "
          f"the window's mean; below it, 1/N. Capped {study['leverage_cap']:.0f}x.")
    for rule, by_lookback in study["rules"].items():
        for lb, r in by_lookback.items():
            print(f"\n   {rule} rule, {lb}-month window, {r['months_traded']} months "
                  f"({r['first']} to {r['last']}): unshrunk {r['unshrunk']['sharpe']:+.2f}, "
                  f"1/N {r['equal_weight']['sharpe']:+.2f}, a perfect switch {r['oracle']['sharpe']:+.2f}")
            print(f"{'line':>9} {'gated':>7} {'trusts':>7} {'switches':>9} {'inverted':>9} {'agrees w/ chooser':>18}")
            for t, g in r["gates"].items():
                agree = r.get("chooser_agreement", {}).get(t)
                print(f"{t:>9} {g['sharpe']:>+7.2f} {g['months_trusting_window']:>4}/{r['months_traded']:<2} "
                      f"{g['switches']:>9} {r['inverted'][t]['sharpe']:>+9.2f} "
                      + (f"{agree['agree_months']:>9}/{agree['of']}" if agree else ""))
            print("      corr(|t|, next month's edge of the window's mean over 1/N) "
                  f"{r['corr_tstat_next_edge']:+.2f}; that edge averages "
                  f"{r['edge_when_separable'] * 100:+.2f}%/mo when |t| is above its median "
                  f"({r['median_tstat']:.2f}) and {r['edge_when_not'] * 100:+.2f}%/mo below it")
            print("      each sleeve's trailing mean vs its next month: " + ", ".join(
                f"{k} {v:+.2f}" for k, v in r["persistence"].items()))
            if lb == "12":
                print("      |t| path: " + " ".join(f"{abs(s):.1f}" for s in r["tstat_path"]))


# ---------- 18. ask the market instead of the window ----------
#
# Section 17 found the window's own statistic is a clock. The one day-one
# number here with a claim to being a regime indicator is the implied vol the
# vol sleeve sells on the first session of the month. The prediction, written
# before running: a calm market (implied at or under its own trailing-year
# median, or falling over the last quarter) is one where the run the window
# recorded is still going, so hold the window's mean; a stressed one means the
# window is stale, so hold 1/N. Both variants are fixed in advance, line at
# zero, and the inverted gate is reported only as a diagnostic.
IMPLIED_GATE_MEMORY = 12   # months of implied history the level is judged against
IMPLIED_GATE_CHANGE = 3    # months the change is measured over
GATE_BOOTSTRAP_DRAWS = 2000
GATE_BOOTSTRAP_BLOCK = 3


def implied_signals(implied: pd.Series, memory: int = IMPLIED_GATE_MEMORY,
                    change: int = IMPLIED_GATE_CHANGE) -> pd.DataFrame:
    """Two day-one readings of the implied vol, both positive when stressed.

    `level` is this month's implied over the median of the previous `memory`
    months, minus one; `change` is this month's implied minus the one
    `change` months earlier. Each uses only months up to and including the
    one being traded, and the implied stamped on a month is known the
    morning that month's trade goes on.
    """
    prior = implied.shift(1).rolling(memory).median()
    return pd.DataFrame({"level": implied / prior - 1.0,
                         "change": implied - implied.shift(change)})


def paired_sharpe_bootstrap(a: np.ndarray, b: np.ndarray,
                            draws: int = GATE_BOOTSTRAP_DRAWS,
                            block: int = GATE_BOOTSTRAP_BLOCK, seed: int = 0) -> dict:
    """Moving-block bootstrap of Sharpe(a) - Sharpe(b) on the same months.

    The two paths are resampled together, so the months that flatter one
    book flatter the other too, and the blocks keep a little of the serial
    dependence a monthly strategy return has. Reported: the observed gap,
    a 90% interval, and the share of draws where a is not ahead.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    rng = np.random.default_rng(seed)

    def sr(x):
        sd = x.std(ddof=1)
        return x.mean() / sd * np.sqrt(MONTHS_PER_YEAR) if sd > 0 else 0.0

    starts_max = max(n - block + 1, 1)
    k = int(np.ceil(n / block))
    gaps = np.empty(draws)
    for d in range(draws):
        idx = (rng.integers(0, starts_max, k)[:, None] + np.arange(block)).ravel()[:n]
        gaps[d] = sr(a[idx]) - sr(b[idx])
    return {"gap": float(sr(a) - sr(b)),
            "low": float(np.quantile(gaps, 0.05)), "high": float(np.quantile(gaps, 0.95)),
            "p_not_ahead": float((gaps <= 0).mean())}


def implied_gate_walk_forward(panel: pd.DataFrame, signals: pd.DataFrame,
                              lookback: int = LOOKBACK_MONTHS) -> dict:
    """Hold the window's mean in calm months and 1/N in stressed ones.

    Same two endpoint books as section 17, same months. A month with no
    signal (not enough implied history yet) holds 1/N, which is the default
    nothing-known book. Each variant is scored against 1/N with the paired
    bootstrap, and so is its inversion.
    """
    pu = np.array(shrunk_walk_forward(panel, lookback, 0.0, "1/N")["realized_path"])
    pe = np.array(shrunk_walk_forward(panel, lookback, 1.0, "1/N")["realized_path"])
    dates = panel.index[lookback:]
    sig = signals.reindex(dates)
    edge = pu - pe
    out = {"lookback": int(lookback), "months_traded": len(dates),
           "first": f"{dates[0]:%Y-%m}", "last": f"{dates[-1]:%Y-%m}",
           "unshrunk": performance(pd.Series(pu, index=dates)),
           "equal_weight": performance(pd.Series(pe, index=dates)),
           "oracle": performance(pd.Series(np.maximum(pu, pe), index=dates)),
           "variants": {}}
    for name in sig.columns:
        s = sig[name].to_numpy(dtype=float)
        known = ~np.isnan(s)
        calm = known & (s <= 0)
        stressed = known & (s > 0)
        row = {}
        for label, mask in (("gate", calm), ("inverted", stressed)):
            path = np.where(mask, pu, pe)
            row[label] = {**performance(pd.Series(path, index=dates)),
                          "months_trusting_window": int(mask.sum()),
                          "switches": int((mask[1:] != mask[:-1]).sum()),
                          "vs_equal_weight": paired_sharpe_bootstrap(path, pe)}
        row["months_with_signal"] = int(known.sum())
        row["edge_when_calm"] = float(edge[calm].mean()) if calm.any() else 0.0
        row["edge_when_stressed"] = float(edge[stressed].mean()) if stressed.any() else 0.0
        row["corr_signal_edge"] = (float(np.corrcoef(s[known], edge[known])[0, 1])
                                   if known.sum() > 2 and s[known].std() > 0 else 0.0)
        out["variants"][name] = row
    return out


def implied_gate_study(target: float = VOL_TARGET, window: int = VOL_WINDOW_MONTHS,
                       beta_window: int = BETA_WINDOW_MONTHS,
                       cap: float = LEVERAGE_CAP, spread_bps: float = FUNDING_SPREAD_BPS,
                       borrow_fee_bps: float = BORROW_FEE_BPS,
                       min_months: int = IMPLIED_FIT_MIN_MONTHS,
                       lookbacks=CHOICE_LOOKBACKS) -> dict:
    """Section 17's panels, gated on the market instead of the window."""
    fed_funds = fed_funds_monthly()
    occupancy = statarb_occupancy()
    implied = volcarry_implied()
    delta = atm_call_delta(implied)
    volcarry = volcarry_monthly()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    forecast = implied_vol_forecast(volcarry, implied, min_months)
    signals = implied_signals(implied)
    rules = {
        "trailing": sleeve_frames(target, window, beta_window),
        "implied": sleeve_frames(target, window, beta_window, volcarry_vol=forecast),
    }
    out = {"leverage_cap": float(cap), "lookbacks": [int(l) for l in lookbacks],
           "memory": IMPLIED_GATE_MEMORY, "change_months": IMPLIED_GATE_CHANGE, "rules": {}}
    for rule, frames in rules.items():
        fin = financed_frames(frames, fed_funds, occupancy, delta, spread_bps,
                              borrow_fee_bps, cap)
        net = _financed_panels(fin)["net_capped"]
        out["rules"][rule] = {str(lb): implied_gate_walk_forward(net, signals, lb)
                              for lb in lookbacks}
    return out


def print_implied_gate(study: dict) -> None:
    print("\n19. ASK THE MARKET INSTEAD OF THE WINDOW")
    print("   Window's mean when the implied vol is calm (at or under its trailing "
          f"{study['memory']}-month median, or down over {study['change_months']} months); "
          f"1/N otherwise. Capped {study['leverage_cap']:.0f}x.")
    for rule, by_lookback in study["rules"].items():
        for lb, r in by_lookback.items():
            print(f"\n   {rule} rule, {lb}-month window, {r['months_traded']} months "
                  f"({r['first']} to {r['last']}): unshrunk {r['unshrunk']['sharpe']:+.2f}, "
                  f"1/N {r['equal_weight']['sharpe']:+.2f}, a perfect switch {r['oracle']['sharpe']:+.2f}")
            print(f"{'signal':>9} {'gated':>7} {'trusts':>7} {'vs 1/N, 90%':>20} {'P(not ahead)':>13} "
                  f"{'inverted':>9} {'corr':>6}")
            for name, v in r["variants"].items():
                g, b = v["gate"], v["gate"]["vs_equal_weight"]
                print(f"{name:>9} {g['sharpe']:>+7.2f} {g['months_trusting_window']:>4}/{r['months_traded']:<2} "
                      f"  {b['gap']:+.2f} [{b['low']:+.2f},{b['high']:+.2f}] {b['p_not_ahead']:>13.2f} "
                      f"{v['inverted']['sharpe']:>+9.2f} {v['corr_signal_edge']:>+6.2f}")


def print_sleeves(panel: pd.DataFrame, gap: dict, dr: float) -> None:
    print(f"\n1. THE TWO SLEEVES   {panel.index[0]:%Y-%m} to "
          f"{panel.index[-1]:%Y-%m}, {len(panel)} months")
    print(f"\n{'sleeve':<12} {'ann return':>11} {'ann vol':>9} {'sharpe':>8} "
          f"{'worst month':>12} {'hit rate':>9}")
    for name in panel.columns:
        p = performance(panel[name])
        print(f"{name:<12} {p['ann_return']:>10.2%} {p['ann_vol']:>9.2%} "
              f"{p['sharpe']:>8.2f} {p['worst_month']:>12.2%} "
              f"{p['hit_rate']:>9.0%}")
    print(f"\n   correlation between them: {gap['correlation']:+.3f}")
    print(f"   diversification ratio:    {dr:.2f}   (1.00 is no benefit, "
          "1.41 is the ceiling for two sleeves)")


def print_walk_forward(result: dict) -> None:
    print(f"\n2. ALLOCATED OUT OF SAMPLE   {result['months_traded']} months, "
          f"{result['first']} to {result['last']}, "
          f"{LOOKBACK_MONTHS}-month trailing estimate")
    print(f"\n{'scheme':<14} {'ann return':>11} {'ann vol':>9} {'sharpe':>8} "
          f"{'worst month':>12} {'weight on statarb':>19}")
    rows = sorted(result["schemes"].items(), key=lambda kv: -kv[1]["sharpe"])
    for name, r in rows:
        print(f"{name:<14} {r['ann_return']:>10.2%} {r['ann_vol']:>9.2%} "
              f"{r['sharpe']:>8.2f} {r['worst_month']:>12.2%} "
              f"{r['weight_on_statarb']:>18.0%}")


def print_blind_spot(result: dict, panel: pd.DataFrame) -> None:
    schemes = result["schemes"]
    risk_based = ["inverse vol", "risk parity", "HRP", "min variance"]
    print("\n3. WHY THE RISK-BASED METHODS LOSE HERE")
    worst = max(risk_based, key=lambda n: schemes[n]["weight_on_statarb"])
    print(f"   None of {', '.join(risk_based)} reads an expected return. They "
          "weight by\n   volatility, and the sleeve that earns nothing is "
          "also the quieter one:")
    for name in panel.columns:
        print(f"      {name:<10} {panel[name].std(ddof=1) * np.sqrt(12):>7.2%} "
              f"annualized vol, {performance(panel[name])['ann_return']:>+7.2%} "
              "annualized return")
    print(f"\n   So they allocate toward it. {worst} puts "
          f"{schemes[worst]['weight_on_statarb']:.0%} of the book in the sleeve "
          "with\n   the lower return, and max Sharpe puts "
          f"{schemes['max Sharpe']['weight_on_statarb']:.0%}.")


def print_regime_test(gap: dict) -> None:
    print("\n4. THE TEST THAT SAYS WHICH REGIME YOU ARE IN")
    print(f"   return gap      {gap['annualized_gap']:>+8.2%} a year "
          f"({gap['monthly_gap']:+.4%} a month)")
    print(f"   standard error  {gap['std_error']:>8.4%} a month, on "
          f"{gap['n_months']} months")
    print(f"   t-statistic     {gap['tstat']:>8.2f}")
    verdict = ("large enough to allocate on" if abs(gap["tstat"]) > 2
               else "suggestive but not decisive" if abs(gap["tstat"]) > 1
               else "indistinguishable from noise")
    print(f"\n   The difference in mean return is {verdict}. That is the "
          "condition under\n   which mean-variance can beat equal weighting, "
          "and it is computable before\n   choosing an allocator rather than "
          "after.")


def print_window_bias(bias: dict) -> None:
    full, win = bias["full"], bias["overlap"]
    print("\n5. WHAT THE OVERLAP WINDOW LEAVES OUT")
    print(f"\n{'volcarry over':<22} {'months':>7} {'ann return':>11} "
          f"{'ann vol':>9} {'sharpe':>8} {'worst month':>12}")
    for label, r in (("its full history", full), ("the overlap only", win)):
        print(f"{label:<22} {r['n_months']:>7} {r['ann_return']:>10.2%} "
              f"{r['ann_vol']:>9.2%} {r['sharpe']:>8.2f} "
              f"{r['worst_month']:>12.2%}")
    if bias["worst_excluded"]:
        months = ", ".join(f"{d[:7]} {v:+.2%}"
                           for d, v in bias["worst_excluded"].items())
        print(f"\n   Worst months excluded by the overlap: {months}")
    print("   Sharpe inflation from the window: "
          f"{bias['sharpe_inflation']:+.2f}")


def print_lookback(rows: list[dict]) -> None:
    if not rows:
        return
    names = [k for k in rows[0] if k not in ("lookback", "months_traded")]
    print("\n6. AT EVERY ESTIMATION WINDOW   (out-of-sample Sharpe)")
    header = "".join(f"{n[:12]:>14}" for n in names)
    print(f"\n{'lookback':>9} {'months':>7}{header}")
    for r in rows:
        cells = "".join(f"{r[n]:>14.2f}" for n in names)
        print(f"{r['lookback']:>8}m {r['months_traded']:>7}{cells}")


def spread_sensitivity(spreads=SPREAD_VOL_SWEEP,
                       lookback: int = LOOKBACK_MONTHS) -> list[dict]:
    """How wrong the option spread has to be before the conclusion moves.

    The two sleeves were never cost-matched. statarb pays bid-ask on every
    share it trades; volcarry charged its delta-hedging in basis points but
    sold the option itself at the mid. So the return gap between them was
    measured with one sleeve paying its spreads and the other not, and that
    is the most obvious objection to section 3.

    Charging it is one parameter, and the useful form of the question is not
    "what is the right spread" - nobody has a long history of SPY option
    quotes to settle it - but "how large would it have to be to change the
    answer". That turns an unmeasured hole into a bounded one, which is the
    most an honest study can do with a number it cannot observe.

    Note what does NOT move: the correlation and the diversification ratio.
    A per-month half-spread is very nearly a constant drag, so it shifts the
    mean and leaves the covariance alone. That is exactly why it cannot
    reorder the risk-based allocators against each other - it only moves the
    input that mean-variance is the one to read.
    """
    rows = []
    for spread in spreads:
        # vix_anchor=None deliberately: this sweep asks how WIDE the spread
        # would have to be, and a proportional spread would move the level and
        # its co-movement together. Section 8 separates them.
        panel = sleeve_panel(spread_vol_pts=spread, vix_anchor=None)
        schemes = walk_forward(panel, lookback=lookback)["schemes"]
        gap = return_gap_tstat(panel)
        rows.append({
            "spread_vol_pts": spread,
            "volcarry": performance(panel["volcarry"]),
            "annualized_gap": gap["annualized_gap"],
            "gap_tstat": gap["tstat"],
            "correlation": gap["correlation"],
            "diversification_ratio": diversification_ratio(panel),
            "max_sharpe": schemes["max Sharpe"]["sharpe"],
            "equal_weight": schemes["equal weight"]["sharpe"],
            "w_statarb_max_sharpe": schemes["max Sharpe"]["weight_on_statarb"],
            "w_statarb_inverse_vol": schemes["inverse vol"]["weight_on_statarb"],
        })
    return rows


def print_spread_sensitivity(rows: list[dict]) -> None:
    print("\n7. THE COST THE SLEEVES WERE NOT MATCHED ON")
    print("   volcarry sold the option at the mid. Charging the half-spread, "
          "in vol points:")
    print(f"\n{'half-spread':>11} {'volcarry ret':>13} {'sharpe':>7} "
          f"{'gap t':>7} {'maxSharpe':>10} {'1/N':>7} "
          f"{'w(statarb) MV':>14} {'w(statarb) IV':>14}")
    for r in rows:
        print(f"{r['spread_vol_pts']:>11.2f} {r['volcarry']['ann_return']:>12.2%} "
              f"{r['volcarry']['sharpe']:>7.2f} {r['gap_tstat']:>7.2f} "
              f"{r['max_sharpe']:>10.2f} {r['equal_weight']:>7.2f} "
              f"{r['w_statarb_max_sharpe']:>13.0%} "
              f"{r['w_statarb_inverse_vol']:>13.0%}")

    live = [r for r in rows if r["gap_tstat"] >= 2.0]
    if live:
        edge = max(r["spread_vol_pts"] for r in live)
        print("\n   The return gap stays significant out to a half-spread of "
              f"{edge:.2f} vol points,")
        print(f"   which is about {edge / 0.10:.0f}x SPY's front-month market. "
              "At the realistic 0.10 the")
        print(f"   sleeve gives up {rows[0]['volcarry']['ann_return'] - rows[1]['volcarry']['ann_return']:.2%} "
              f"of return and {rows[0]['volcarry']['sharpe'] - rows[1]['volcarry']['sharpe']:.2f} of Sharpe.")
    print("\n   The last column is the finding from section 4 again, harder: "
          "inverse volatility")
    print("   holds the same weight on statarb at EVERY spread, including the "
          "ones where the")
    print("   other sleeve stops making money. It is not reacting slowly - it "
          "is not reacting.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                       help="12-month estimation window instead of 24")
    args = parser.parse_args()
    lookback = 12 if args.quick else LOOKBACK_MONTHS

    panel = sleeve_panel()
    gap = return_gap_tstat(panel)
    dr = diversification_ratio(panel)
    print_sleeves(panel, gap, dr)

    result = walk_forward(panel, lookback=lookback)
    print_walk_forward(result)
    print_blind_spot(result, panel)
    print_regime_test(gap)
    bias = window_bias(overlap=panel)
    print_window_bias(bias)
    sens = lookback_sensitivity(panel)
    print_lookback(sens)
    spreads = spread_sensitivity(lookback=lookback)
    print_spread_sensitivity(spreads)
    comovement = spread_comovement(lookback=lookback)
    print_spread_comovement(comovement)
    third = third_sleeve_study(lookback=lookback)
    print_third_sleeve(third)
    exposures = factor_exposure_study()
    print_factor_exposures(exposures)
    hedged = hedged_momentum_study(lookback=lookback)
    print_hedged_momentum(hedged)
    levered = vol_target_study(lookback=lookback)
    print_vol_target(levered)
    implied = implied_sizing_study(levered, lookback=lookback)
    print_implied_sizing(implied)
    financed = financing_study(lookback=lookback)
    print_financing(financed)
    funding = funding_forecast_study(lookback=lookback)
    print_funding_forecast(funding)
    shrunk = shrinkage_study(lookback=lookback)
    print_shrinkage(shrunk)
    chosen = chosen_strength_study()
    print_chosen_strength(chosen)
    gate = regime_gate_study(chosen=chosen)
    print_regime_gate(gate)
    market_gate = implied_gate_study()
    print_implied_gate(market_gate)

    os.makedirs("results", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump({"panel_start": str(panel.index[0].date()),
                   "panel_end": str(panel.index[-1].date()),
                   "n_months": len(panel),
                   "sleeves": {c: performance(panel[c]) for c in panel.columns},
                   "gap": gap, "diversification_ratio": dr,
                   "lookback_months": lookback,
                   "walk_forward": result,
                   "window_bias": bias,
                   "lookback_sensitivity": sens,
                   "spread_sensitivity": spreads,
                   "spread_comovement": comovement,
                   "third_sleeve": third,
                   "factor_exposures": exposures,
                   "hedged_momentum": hedged,
                   "vol_target": levered,
                   "implied_sizing": implied,
                   "financing": financed,
                   "funding_forecast": funding,
                   "shrinkage": shrunk,
                   "chosen_strength": chosen,
                   "regime_gate": gate,
                   "implied_gate": market_gate}, fh, indent=1,
                  default=float)

    # Also on its own, because section 7 is the one table someone is likely to
    # want without parsing the whole run.
    with open("results/spread_sensitivity.json", "w") as fh:
        json.dump(spreads, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
