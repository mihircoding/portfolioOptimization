"""Thirteen months nothing in multi_strategy.py has seen.

Usage:  python holdout.py              (everything, sections 19-30)
        python holdout.py --estimator  (section 23 only, written beside the rest)
        python holdout.py --age        (section 24 only, written beside the rest)
        python holdout.py --month      (section 25 only, written beside the rest)
        python holdout.py --stress-2008  (section 26 only, written beside the rest)
        python holdout.py --second-loss  (section 27 only, written beside the rest)
        python holdout.py --confirm      (section 28 only, written beside the rest)
        python holdout.py --size-gate    (section 29 only, written beside the rest)
        python holdout.py --threshold-gate  (section 30 only, written beside the rest)
Verify with:  pytest tests/test_holdout.py

Every section of multi_strategy.py ends in November 2024, because that is
where the volatility sleeve's cached P&L ends: the December 2024 option
needed 21 trading days the download did not have. The other two sleeves run
through December 2025. So the allocator has been judged on 47 months while 13
more sat in two of the three files, and section 18 closed on the observation
that more months are the only thing that would let a test tell signals apart.

This file is deliberately NOT a section of multi_strategy.py. The main study
reads its vol sleeve from a cache that stops in 2024 and this file does not
touch that cache, so nothing in the main study can have seen 2025 - the
months here are a holdout in the only sense that matters, which is that the
code that chose the methods never had them. The sleeve is re-run here with
the same trade, the same spread, the same anchor, on a download that goes a
month past the end of 2025, and the three-sleeve walk-forward of sections 11
to 18 (vol-targeted, capped at 5x, 24- and 12-month windows) is run on the
extended panel. Every number is then split: the months the main study saw,
the thirteen it did not, and the two together.

Written before it ran:

1. Thirteen months will not tell any allocator from 1/N. The bootstrap's
   90% interval on every Sharpe gap will straddle zero, on 13 months as it
   did on 19 to 31.
2. The full-sample ranking will not change: 1/N stays ahead of the window's
   max-Sharpe book at both lookbacks, because the new months are a fifth of
   the sample and the gap was half a point.
3. 2025 holds the first stress month for the vol sleeve since March 2020 -
   April, when the VIX printed above 50 - and the optimizer, overweight the
   vol sleeve after a calm 2024, takes it worse than 1/N does. That is the
   2022 shape from section 18, and if it repeats it is the one thing here a
   third sample would have shown that two did not.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from multi_strategy import (BETA_WINDOW_MONTHS, LEVERAGE_CAP, LOOKBACK_MONTHS, MONTHS_PER_YEAR,
                            VOL_TARGET, VOL_WINDOW_MONTHS, allocators, beta_hedged,
                            estimate, market_monthly, paired_sharpe_bootstrap,
                            ewma_age_vol, ewma_lambda, ewma_month_vol, ewma_month_weight,
                            ewma_vol, ewma_weight_ceiling, level_from_first_months,
                            level_from_first_months_std, max_drawdown,
                            performance, statarb_monthly, statarb_trailing_vol, trailing_rms_vol,
                            trailing_vol, vol_targeted, volcarry_monthly, wait_for_second_loss,
                            wait_for_estimate_rise, defer_cut, wait_for_large_losses, defer_cut_months,
                            opening_threshold, partial_cut, xsmom_monthly)

START = "2007-01-01"
HOLDOUT_END = "2026-01-31"        # one month past 2025 so December's option has its 21 days
HOLDOUT_FROM = "2024-12-01"       # the first month the main study never saw
CACHE = "results/volcarry_monthly_holdout.csv"
OUT = "results/holdout.json"
LOOKBACKS = (LOOKBACK_MONTHS, 12)


# ---------- the vol sleeve, re-run past where the main study stops ----------

def volcarry_extended(cache: str = CACHE, start: str = START, end: str = HOLDOUT_END) -> pd.Series:
    """The sleeve's monthly return, same trade, same costs, longer tape.

    Cached under its own name so that the main study's cache is never
    rewritten by this file: that file ending in 2024 is what makes the
    months here a holdout.
    """
    from sleeves.volcarry.hedging_study import (OPTION_SPREAD_VIX_ANCHOR,
                                                OPTION_SPREAD_VOL_PTS, TICKER,
                                                months, trade)
    import yfinance as yf

    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)["ret"]
    data = yf.download([TICKER, "^VIX"], start=start, end=end, progress=False,
                       auto_adjust=True)["Close"].dropna()
    data = data.rename(columns={TICKER: "spy", "^VIX": "vix"})
    rows = [trade(window, option_spread_vol_pts=OPTION_SPREAD_VOL_PTS,
                  option_spread_vix_anchor=OPTION_SPREAD_VIX_ANCHOR)
            for window in months(data)]
    frame = pd.DataFrame(rows).set_index("date")
    series = (frame["pnl"] / 100.0).rename("ret")
    series.index = series.index.to_period("M").to_timestamp("M")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    series.to_frame().to_csv(cache)
    return series


def agreement(extended: pd.Series, shipped: pd.Series) -> dict:
    """Does the longer download reproduce the months the main study used?

    Yahoo re-adjusts the whole history after each dividend, so the two will
    not match to the digit; the question is whether any month changes by
    enough to matter, and whether any changes sign.
    """
    both = pd.concat([extended.rename("new"), shipped.rename("old")], axis=1).dropna()
    diff = (both["new"] - both["old"]).abs()
    return {"months_compared": int(len(both)),
            "max_abs_diff": float(diff.max()),
            "max_abs_diff_month": f"{diff.idxmax():%Y-%m}",
            "mean_abs_diff": float(diff.mean()),
            "sign_flips": int((np.sign(both["new"]) != np.sign(both["old"])).sum()),
            "correlation": float(both["new"].corr(both["old"]))}


# ---------- the panel of sections 11-18, on the longer tape ----------

# how the vol sleeve measures its own vol: the sample std that shipped,
# the root mean square that keeps the mean, and the EWMA that keeps it
# and forgets gradually
ESTIMATORS = {"std": trailing_vol, "rms": trailing_rms_vol, "ewma": ewma_vol,
              "ewma_age": ewma_age_vol, "ewma_month": ewma_month_vol}


def frames(volcarry: pd.Series, target: float = VOL_TARGET, window: int = VOL_WINDOW_MONTHS,
           beta_window: int = BETA_WINDOW_MONTHS, volcarry_window: int | None = None,
           estimator: str = "std", xsmom_estimator: str = "std",
           estimator_kwargs: dict | None = None) -> dict:
    """multi_strategy.sleeve_frames with the vol sleeve handed in, so the
    only thing different from section 11 is how long that sleeve runs.

    `volcarry_window` sizes the vol sleeve on its own window and leaves the
    momentum sleeve on `window`; None is the shipped setting, both on 36.
    `estimator` is how the vol sleeve measures that window - see ESTIMATORS;
    `xsmom_estimator` is the momentum sleeve's, on the sample std unless
    section 24 asks otherwise. `estimator_kwargs` go to the vol sleeve's
    estimator - the lag and weight of section 25's month-matched EWMA.
    """
    market = market_monthly()
    xsmom = beta_hedged(xsmom_monthly(), market, beta_window)["hedged"].rename("xsmom")
    statarb = statarb_monthly()
    statarb.index = statarb.index.to_period("M").to_timestamp("M")
    volcarry = volcarry.copy()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    return {"statarb": vol_targeted(statarb, statarb_trailing_vol(), target),
            "volcarry": vol_targeted(volcarry, ESTIMATORS[estimator](volcarry, volcarry_window or window,
                                                                     **(estimator_kwargs or {})), target),
            "xsmom": vol_targeted(xsmom, ESTIMATORS[xsmom_estimator](xsmom, window), target)}


def capped_panel(frames: dict, cap: float = LEVERAGE_CAP) -> pd.DataFrame:
    """The capped panel of section 11: raw returns times leverage clipped at `cap`."""
    scaled = pd.DataFrame({n: f["scaled"] for n, f in frames.items()}).dropna()
    raw = pd.DataFrame({n: f["raw"] for n, f in frames.items()}).loc[scaled.index]
    leverage = pd.DataFrame({n: f["leverage"] for n, f in frames.items()}).loc[scaled.index]
    return raw * leverage.clip(upper=cap)


def walk_forward_paths(panel: pd.DataFrame, lookback: int) -> tuple:
    """multi_strategy.walk_forward, keeping the monthly path of every scheme
    and the weights it held, instead of only its summary, so the months can
    be split afterwards and a month's weights looked up."""
    schemes = allocators()
    rows, held, dates = [], [], []
    for i in range(lookback, len(panel)):
        mu, cov = estimate(panel.iloc[i - lookback:i])
        nxt = panel.iloc[i].to_numpy(dtype=float)
        weights = {name: np.asarray(fn(mu, cov), dtype=float) for name, fn in schemes.items()}
        rows.append({name: float(w @ nxt) for name, w in weights.items()})
        held.append({name: dict(zip(panel.columns, w.round(4))) for name, w in weights.items()})
        dates.append(panel.index[i])
    return pd.DataFrame(rows, index=dates), pd.Series(held, index=dates)


def split_scores(paths: pd.DataFrame, holdout_from: str = HOLDOUT_FROM) -> dict:
    """Every scheme against equal weight on three samples: seen, unseen, both."""
    samples = {"seen": paths.loc[:pd.Timestamp(holdout_from) - pd.Timedelta(days=1)],
               "holdout": paths.loc[holdout_from:],
               "all": paths}
    out = {}
    for label, part in samples.items():
        ew = part["equal weight"].to_numpy()
        out[label] = {"months": int(len(part)),
                      "first": f"{part.index[0]:%Y-%m}", "last": f"{part.index[-1]:%Y-%m}",
                      "schemes": {name: {**performance(part[name]),
                                         "vs_equal_weight": paired_sharpe_bootstrap(part[name].to_numpy(), ew)}
                                  for name in part.columns}}
    return out


def holdout_study(lookbacks=LOOKBACKS, holdout_from: str = HOLDOUT_FROM) -> dict:
    extended = volcarry_extended()
    shipped = volcarry_monthly()
    shipped.index = shipped.index.to_period("M").to_timestamp("M")
    panel = capped_panel(frames(extended))
    new_months = extended.loc[holdout_from:]
    seen_sleeve = extended.loc[:pd.Timestamp(holdout_from) - pd.Timedelta(days=1)]
    worst = new_months.idxmin()
    study = {
        "holdout_from": holdout_from,
        "sleeve_agreement": agreement(extended, shipped),
        "sleeve": {
            "shipped_last": f"{shipped.index[-1]:%Y-%m}",
            "extended_last": f"{extended.index[-1]:%Y-%m}",
            "new_months": int(len(new_months)),
            "holdout": performance(new_months),
            "seen": performance(seen_sleeve),
            "worst_new_month": f"{worst:%Y-%m}",
            "worst_new_month_return": float(new_months.min()),
            "months_worse_in_history": int((seen_sleeve < new_months.min()).sum()),
            "path": [[f"{d:%Y-%m}", float(v)] for d, v in new_months.items()],
        },
        "panel": {"first": f"{panel.index[0]:%Y-%m}", "last": f"{panel.index[-1]:%Y-%m}",
                  "months": int(len(panel)),
                  "holdout_sleeves": {c: performance(panel.loc[holdout_from:, c]) for c in panel.columns}},
        "lookbacks": {},
    }
    for lookback in lookbacks:
        paths, held = walk_forward_paths(panel, lookback)
        worst_row = paths.loc[holdout_from:].idxmin()
        study["lookbacks"][str(lookback)] = {
            **split_scores(paths, holdout_from),
            "worst_holdout_month": {name: f"{d:%Y-%m}" for name, d in worst_row.items()},
            "holdout_path": {name: [[f"{d:%Y-%m}", float(v)] for d, v in paths.loc[holdout_from:, name].items()]
                             for name in paths.columns},
            # what each book held going into the sleeve's worst new month, and
            # the month after it - the de-risking the risk-based rules do
            "weights_into_worst": held.loc[worst],
            "weights_after_worst": held.loc[worst:].iloc[1] if len(held.loc[worst:]) > 1 else None,
            "volcarry_weight_path": {name: [[f"{d:%Y-%m}", w[name]["volcarry"]]
                                            for d, w in held.loc[holdout_from:].items()]
                                     for name in paths.columns},
        }
    return study


# ---------- the window the cut was made on ----------

# The panel is 56 months, so 42 is the longest window that still leaves the
# 13 holdout months traded; the main study's 24 and 12 sit in the middle.
WINDOWS = (6, 12, 18, 24, 36, 42)
RISK_BASED = ("inverse vol", "risk parity", "HRP", "min variance")


def window_sweep(panel: pd.DataFrame, windows=WINDOWS, holdout_from: str = HOLDOUT_FROM,
                 sleeve: str = "volcarry") -> dict:
    """Section 19's cut-after-the-loss, as a function of the window it was
    estimated on.

    The four risk-based rules took the vol sleeve from 37% of the book to
    25% after April 2025 and lagged 1/N in every one of the eight up months
    that followed. That cut is one month entering a variance estimate, so
    its size is a window-length question: April is one month in six or one
    in forty-two. Here the walk-forward is re-run at every window from 6 to
    42 months, and for each scheme the holdout is read three ways - what it
    held going into the sleeve's worst month, how much it cut the month
    after, and how many of the months after that it finished behind equal
    weight.

    Written before it ran:

    1. The cut shrinks with the window, roughly as one over it, for all four
       risk-based rules: at 6 months April is a sixth of the variance and
       the weight should roughly halve; at 42 it is a forty-second and the
       weight after should be within a few points of the weight before.
    2. The holdout Sharpe gap to 1/N shrinks toward zero as the window
       lengthens, and stays negative at every window. Any window that
       includes April cuts something and 1/N cuts nothing, and the sleeve
       then won eight in a row, so no window holds on well enough to catch
       up - the gap closes, it does not cross.
    3. Max Sharpe's weight going into April is the one number here with no
       clean prediction, because it comes off the mean, not the variance:
       the 12-month window was 90% in the sleeve and the 24-month 75%, and
       the 6-month window - Oct 2024 to Mar 2025, the sleeve's best run -
       should be the heaviest of all. Its April loss goes with that weight.
    """
    worst = panel.loc[holdout_from:, sleeve].idxmin()
    after = panel.loc[holdout_from:].index[panel.loc[holdout_from:].index > worst]
    prior = panel.loc[:worst, sleeve].iloc[:-1]
    out = {"holdout_from": holdout_from, "sleeve": sleeve, "worst_month": f"{worst:%Y-%m}",
           "worst_month_return": float(panel.loc[worst, sleeve]),
           # the month's square against the mean square of every month before
           # it: how many ordinary months of variance the one month is worth,
           # which is what decides how much of it a window can dilute
           "worst_month_in_ordinary_months": float(panel.loc[worst, sleeve] ** 2 / (prior ** 2).mean()),
           "months_after_worst": int(len(after)),
           "sleeve_after_worst": {"up_months": int((panel.loc[after, sleeve] > 0).sum()),
                                  "return": float((1 + panel.loc[after, sleeve]).prod() - 1)},
           "windows": {}}
    for window in windows:
        paths, held = walk_forward_paths(panel, window)
        # the sleeve's vol estimate the month after against the month before,
        # on this window: the whole of the risk-based cut is in this ratio
        with_it = panel.loc[:worst, sleeve].iloc[-window:].std(ddof=1)
        without = prior.iloc[-window:].std(ddof=1)
        part = paths.loc[holdout_from:]
        ew = part["equal weight"]
        schemes = {}
        for name in part.columns:
            w_into = held.loc[worst][name][sleeve]
            w_after = held.loc[after[0]][name][sleeve] if len(after) else None
            tail = held.loc[after]
            behind = part.loc[after, name] < ew.loc[after]
            schemes[name] = {
                **performance(part[name]),
                "vs_equal_weight": paired_sharpe_bootstrap(part[name].to_numpy(), ew.to_numpy()),
                "sharpe_gap": float(performance(part[name])["sharpe"] - performance(ew)["sharpe"]),
                "worst_month_return": float(part.loc[worst, name]),
                "weight_into_worst": float(w_into),
                "weight_after_worst": None if w_after is None else float(w_after),
                "cut": None if w_after is None else float(w_into - w_after),
                "cut_share": None if w_after is None or w_into == 0 else float((w_into - w_after) / w_into),
                "lowest_weight_after": float(min(h[name][sleeve] for h in tail)) if len(tail) else None,
                "weight_at_end": float(held.iloc[-1][name][sleeve]),
                "months_behind_after_worst": int(behind.sum()),
                "return_after_worst": float((1 + part.loc[after, name]).prod() - 1),
                "shortfall_after_worst": float(((1 + part.loc[after, name]).prod()
                                                - (1 + ew.loc[after]).prod())),
            }
        out["windows"][str(window)] = {"months_traded": int(len(paths)),
                                       "first_traded": f"{paths.index[0]:%Y-%m}",
                                       "holdout_months": int(len(part)),
                                       "sleeve_vol_multiplier": float(with_it / without),
                                       "schemes": schemes}
    return out


def window_verdicts(sweep: dict, risk_based=RISK_BASED) -> dict:
    """The three predictions, scored on the sweep."""
    windows = sorted(int(w) for w in sweep["windows"])
    by = {int(w): v["schemes"] for w, v in sweep["windows"].items()}
    # a worst month that is the last month has no month after, and no cut
    cuts = {name: [np.nan if by[w][name]["cut"] is None else by[w][name]["cut"] for w in windows]
            for name in risk_based}
    gaps = {name: [by[w][name]["sharpe_gap"] for w in windows] for name in by[windows[0]]}
    # one over the window, scaled to the shortest window's cut, is the shape
    # prediction 1 names; the ratio of the longest cut to it says how close
    scale = {name: [c[0] * windows[0] / w for w in windows] for name, c in cuts.items()}
    return {
        "windows": windows,
        "cut_shrinks_with_window": {name: all(b < a for a, b in zip(c, c[1:])) for name, c in cuts.items()},
        "cut_longest_over_shortest": {name: c[-1] / c[0] if c[0] else None for name, c in cuts.items()},
        "one_over_window_would_give": {name: s[-1] / cuts[name][0] if cuts[name][0] else None
                                       for name, s in scale.items()},
        "gap_closes_with_window": {name: g[-1] > g[0] for name, g in gaps.items()},
        "gap_negative_at_every_window": {name: all(x < 0 for x in g) for name, g in gaps.items()},
        "best_window_for": {name: windows[int(np.argmax(g))] for name, g in gaps.items()},
        "max_sharpe_heaviest_at": windows[int(np.argmax([by[w]["max Sharpe"]["weight_into_worst"]
                                                          for w in windows]))],
        "months_behind": {name: [by[w][name]["months_behind_after_worst"] for w in windows]
                          for name in by[windows[0]]},
    }


def print_window_sweep(sweep: dict, verdicts: dict) -> None:
    windows = verdicts["windows"]
    by = {int(w): v for w, v in sweep["windows"].items()}
    n_after = sweep["months_after_worst"]
    print(f"\nTHE WINDOW THE CUT WAS MADE ON   worst holdout month for the {sweep['sleeve']} sleeve "
          f"{sweep['worst_month']} at {sweep['worst_month_return']:+.1%}, worth "
          f"{sweep['worst_month_in_ordinary_months']:.0f} ordinary months of variance; "
          f"the {n_after} months after it: "
          f"{sweep['sleeve_after_worst']['up_months']} up, {sweep['sleeve_after_worst']['return']:+.1%}")
    print("\n   the sleeve's vol estimate the month after, over the month before: " + ", ".join(
        f"{w}mo x{by[w]['sleeve_vol_multiplier']:.2f}" for w in windows))
    names = list(by[windows[0]]["schemes"])
    print(f"\n   weight on the sleeve going into {sweep['worst_month']} -> the month after (cut in points):")
    print(f"\n{'window':>7} " + " ".join(f"{n[:12]:>22}" for n in names))
    for w in windows:
        print(f"{w:>5}mo " + " ".join(
            f"{by[w]['schemes'][n]['weight_into_worst']:>6.0%} -> {by[w]['schemes'][n]['weight_after_worst']:>4.0%} "
            f"({by[w]['schemes'][n]['cut'] * 100:>+4.0f})" for n in names))
    print(f"\n   {sweep['worst_month']} return, then months behind equal weight of the {n_after} after it, "
          "and the holdout Sharpe gap to equal weight [bootstrap 90%]:")
    print(f"\n{'window':>7} " + " ".join(f"{n[:12]:>28}" for n in names))
    for w in windows:
        cells = []
        for n in names:
            s = by[w]["schemes"][n]
            b = s["vs_equal_weight"]
            cells.append(f"{s['worst_month_return']:>+6.1%} {s['months_behind_after_worst']:>2}/{n_after} "
                         f"{s['sharpe_gap']:>+5.2f} [{b['low']:>+5.2f},{b['high']:>+5.2f}]")
        print(f"{w:>5}mo " + " ".join(f"{c:>28}" for c in cells))
    print("\n   the predictions:")
    for name in RISK_BASED:
        print(f"   {name:>13}: cut shrinks with the window {str(verdicts['cut_shrinks_with_window'][name]):<5} "
              f"(42mo cut is {verdicts['cut_longest_over_shortest'][name]:.2f} of 6mo's; 1/window says "
              f"{verdicts['one_over_window_would_give'][name]:.2f}); gap closes {str(verdicts['gap_closes_with_window'][name]):<5} "
              f"and stays negative {str(verdicts['gap_negative_at_every_window'][name]):<5} best window {verdicts['best_window_for'][name]}mo")
    print(f"   {'max Sharpe':>13}: heaviest in the sleeve going in at {verdicts['max_sharpe_heaviest_at']}mo; "
          f"best window {verdicts['best_window_for']['max Sharpe']}mo; gap closes "
          f"{verdicts['gap_closes_with_window']['max Sharpe']}, negative throughout "
          f"{verdicts['gap_negative_at_every_window']['max Sharpe']}")


# ---------- the sleeve's own window ----------

# Before the allocator sees the vol sleeve, the sleeve sizes itself: section
# 12 scales every month by target / trailing vol, on a 36-month window,
# capped at 5x. So April 2025 enters two variance estimates, not one, and
# section 20 only swept the allocator's. The sleeve has history from 2007,
# so 60 months is available before the panel starts in 2021; 6 is the
# shortest section 20 ran.
SLEEVE_WINDOWS = (6, 12, 24, 36, 60)


def exact_multiplier(estimator: str, window: int, k_own: float, k_out: float,
                     estimator_kwargs: dict | None = None) -> float | None:
    """What each kept-mean estimator's own arithmetic says its estimate
    does after a month worth `k_own` ordinary months of it.

    The rms window takes the month in and drops the one `window` back:
    sqrt(1 + (k_own - k_out) / w). An EWMA drops nothing and its
    multiplier is its recursion, sqrt(lam + (1 - lam) k_own): with the
    newest month at 1/w that is sqrt((w - 1 + k) / w), with the mean age
    matched sqrt((w - 1 + 2k) / (w + 1)), and with lam set by the weight
    on a chosen month whatever that lam is. The sample std has no exact
    form, because its mean moves too.
    """
    if estimator == "std":
        return None
    if estimator == "rms":
        return float(np.sqrt(1 + (k_own - k_out) / window))
    match = {"ewma": "newest", "ewma_age": "age", "ewma_month": "month"}[estimator]
    lam = ewma_lambda(window, match, **(estimator_kwargs or {}))
    return float(np.sqrt(lam + (1 - lam) * k_own))


def sleeve_window_sweep(volcarry: pd.Series, windows=SLEEVE_WINDOWS,
                        lookback: int = LOOKBACK_MONTHS, holdout_from: str = HOLDOUT_FROM,
                        sleeve: str = "volcarry", cap: float = LEVERAGE_CAP,
                        target: float = VOL_TARGET, estimator: str = "std",
                        xsmom_estimator: str = "std", estimator_kwargs: dict | None = None) -> dict:
    """Section 20's question asked of the other dial: the window the vol
    sleeve sizes itself on, with the allocator's held at `lookback`.

    The sleeve's leverage in month t is target over the trailing vol at
    t-1, so the month after April the sleeve cuts itself by one minus the
    inverse of the vol multiplier section 20 measured - before any
    allocator moves a weight. The book's exposure to the raw strategy is
    the allocator's weight times the sleeve's leverage, and that product
    is what this sweep reads, going into April and the month after, for
    every scheme and every sleeve window.

    Written before it ran:

    1. The sleeve's own cut is set by the same ratio as section 20's: with
       April worth k ordinary months of variance, the vol estimate goes
       x sqrt((w - 1 + k) / w) and the leverage the inverse of that, so
       the sleeve cuts itself by about 56% at 6 months, 43% at 12, 30% at
       24, 23% at 36 and 16% at 60 - and nothing the allocator does can
       put that back.
    2. Equal weight is not immune. Sections 19 and 20 said 1/N "cuts
       nothing"; it cuts no WEIGHT, and the sleeve under it cut itself by
       a quarter at the shipped window. Every book's exposure to the raw
       strategy fell after April by at least the sleeve's own cut, and the
       risk-based books' fell by that compounded with theirs - roughly
       half at 36/24, the shipped pair.
    3. The window sets what the sleeve took into April: a short window is
       the calm of late 2024 and levers up into it, a long one still
       remembers 2022 and does not. So the sleeve's April loss on the
       scaled series is largest at 6 months and smallest at 60, and its
       own holdout Sharpe rises with the window - the long window took
       less into April and gave less back after it.
    4. The allocator's cut, as a share of its weight, is deepest at the
       shortest sleeve window, because the April the allocator's 24-month
       variance sees is the scaled one, and the scaled April is largest
       where the leverage into it was.

    `cap` and `target` are the book's, applied to every sleeve: section 22
    moves them to see what the window does when the cap is not standing
    on it. `estimator` is the vol sleeve's own, section 23's dial;
    `xsmom_estimator` is the momentum sleeve's, section 24's;
    `estimator_kwargs` set section 25's month-matched EWMA, whose decay
    does not depend on `window` at all.
    """
    out = {"holdout_from": holdout_from, "sleeve": sleeve, "lookback": lookback,
           "cap": cap, "target": target, "estimator": estimator,
           "xsmom_estimator": xsmom_estimator, "estimator_kwargs": dict(estimator_kwargs or {}),
           "windows": {}}
    for window in windows:
        fr = frames(volcarry, target=target, volcarry_window=window, estimator=estimator,
                    xsmom_estimator=xsmom_estimator, estimator_kwargs=estimator_kwargs)
        panel = capped_panel(fr, cap)
        own = fr[sleeve].loc[panel.index]
        leverage = own["leverage"].clip(upper=cap)
        raw = own["raw"]
        worst = raw.loc[holdout_from:].idxmin()
        hold = panel.loc[holdout_from:].index
        after = hold[hold > worst]
        prior = raw.loc[:worst].iloc[:-1]
        # the raw sleeve's worst holdout month against an ordinary one, on
        # the months the sleeve itself has - the k in prediction 1
        k = float(raw.loc[worst] ** 2 / (prior.iloc[-window:] ** 2).mean())
        # the same month against the sample variance, which is what the
        # shipped estimator measures it against - section 22's correction
        k_demeaned = float((raw.loc[worst] - prior.iloc[-window:].mean()) ** 2
                           / prior.iloc[-window:].var(ddof=1))
        # the ratio counts the month that comes in and not the one that goes
        # out: a window is a queue, and the month it drops when April enters
        # is the month `window` months before - for a whole number of years,
        # an earlier April. The exact rms multiplier is 1 + (k - k_out) / w;
        # the EWMA drops nothing and weights April against its own estimate
        # (on the sleeve's whole history, which reaches past the panel's
        # start: k above is on the panel's months, as sections 21 and 22 read it)
        history = fr[sleeve]["raw"].loc[:worst].iloc[:-1]
        out_month = history.iloc[-window]
        var_in = own.loc[worst, "vol"] ** 2 / MONTHS_PER_YEAR
        k_own = float(raw.loc[worst] ** 2 / var_in)
        k_out = float(out_month ** 2 / var_in)
        # an EWMA's multiplier is its own recursion: sqrt(lam + (1 - lam) k)
        # on its own k - see exact_multiplier
        exact = exact_multiplier(estimator, window, k_own, k_out, estimator_kwargs)
        paths, held = walk_forward_paths(panel, lookback)
        part = paths.loc[holdout_from:]
        ew = part["equal weight"]
        lev_into = float(leverage.loc[worst])
        lev_after = float(leverage.loc[after[0]]) if len(after) else None
        scaled = panel[sleeve]
        # the momentum sleeve, so section 24 can see what sizing it on the
        # same estimator did to it (nothing, if its mean is nothing)
        xs = fr["xsmom"].loc[panel.index]
        xs_lev = xs["leverage"].clip(upper=cap)
        row = {"worst_month": f"{worst:%Y-%m}", "months_traded": int(len(paths)),
               "xsmom": {"leverage_into_worst": float(xs_lev.loc[worst]),
                         "mean_leverage_holdout": float(xs_lev.loc[holdout_from:].mean()),
                         "mean_leverage": float(xs_lev.mean()),
                         "mean_share_of_mean_square": float(
                             xs["raw"].mean() ** 2 / (xs["raw"] ** 2).mean()),
                         **{f"holdout_{k}": v for k, v in performance(panel.loc[holdout_from:, "xsmom"]).items()}},
               "worst_in_ordinary_months": k,
               "worst_in_ordinary_months_demeaned": k_demeaned,
               "worst_in_ordinary_months_own_estimate": k_own,
               "month_dropped": f"{history.index[-window]:%Y-%m}",
               "month_dropped_return": float(out_month),
               "month_dropped_in_ordinary_months": k_out,
               "predicted_multiplier_demeaned": float(np.sqrt((window - 1 + k_demeaned) / window)),
               "predicted_multiplier_exact": exact,
               "vol_multiplier": float(own.loc[after[0], "vol"] / own.loc[worst, "vol"]) if len(after) else None,
               "predicted_multiplier": float(np.sqrt((window - 1 + k) / window)),
               "leverage_into_worst": lev_into, "leverage_after_worst": lev_after,
               "uncapped_leverage_into_worst": float(own.loc[worst, "leverage"]),
               "uncapped_leverage_after_worst": float(own.loc[after[0], "leverage"]) if len(after) else None,
               "vol_into_worst": float(own.loc[worst, "vol"]),
               "vol_after_worst": float(own.loc[after[0], "vol"]) if len(after) else None,
               "cap_binds_into_worst": bool(own.loc[worst, "leverage"] > cap),
               "cap_binds_after_worst": bool(own.loc[after[0], "leverage"] > cap) if len(after) else None,
               # how much of the time the target asks for more than the cap
               # allows: the share of months the "vol targeting" is the cap
               "cap_binds_share": float((own["leverage"] > cap).mean()),
               "cap_binds_share_holdout": float((own.loc[holdout_from:, "leverage"] > cap).mean()),
               "own_cut": None if lev_after is None else float(1 - lev_after / lev_into),
               "predicted_own_cut": float(1 - 1 / np.sqrt((window - 1 + k) / window)),
               "predicted_own_cut_demeaned": float(1 - 1 / np.sqrt((window - 1 + k_demeaned) / window)),
               # the scaled month against the scaled series' mean square on the
               # allocator's own window: what the allocator's variance sees
               "scaled_worst_in_ordinary_months": float(
                   scaled.loc[worst] ** 2 / (scaled.loc[:worst].iloc[:-1].iloc[-lookback:] ** 2).mean()),
               "sleeve": {**performance(scaled.loc[holdout_from:]),
                          "worst_month_return": float(scaled.loc[worst]),
                          "raw_worst_month_return": float(raw.loc[worst]),
                          "return_after_worst": float((1 + scaled.loc[after]).prod() - 1),
                          "raw_return_after_worst": float((1 + raw.loc[after]).prod() - 1),
                          "mean_leverage_holdout": float(leverage.loc[holdout_from:].mean())},
               "schemes": {}}
        for name in part.columns:
            w_into = float(held.loc[worst][name][sleeve])
            w_after = float(held.loc[after[0]][name][sleeve]) if len(after) else None
            x_into = w_into * lev_into
            x_after = None if w_after is None else w_after * lev_after
            row["schemes"][name] = {
                **performance(part[name]),
                "xsmom_weight_into_worst": float(held.loc[worst][name]["xsmom"]),
                "vs_equal_weight": paired_sharpe_bootstrap(part[name].to_numpy(), ew.to_numpy()),
                "sharpe_gap": float(performance(part[name])["sharpe"] - performance(ew)["sharpe"]),
                "worst_month_return": float(part.loc[worst, name]),
                "weight_into_worst": w_into, "weight_after_worst": w_after,
                "weight_cut_share": None if w_after is None or w_into == 0 else float(1 - w_after / w_into),
                "exposure_into_worst": x_into, "exposure_after_worst": x_after,
                "exposure_cut_share": None if x_after is None or x_into == 0 else float(1 - x_after / x_into),
                "months_behind_after_worst": int((part.loc[after, name] < ew.loc[after]).sum()),
                "return_after_worst": float((1 + part.loc[after, name]).prod() - 1),
            }
        out["windows"][str(window)] = row
    return out


def sleeve_window_verdicts(sweep: dict, risk_based=RISK_BASED) -> dict:
    """The four predictions, scored on the sweep."""
    windows = sorted(int(w) for w in sweep["windows"])
    by = {int(w): v for w, v in sweep["windows"].items()}
    # a worst month that is the last month has no month after, and no cut
    own = [np.nan if by[w]["own_cut"] is None else by[w]["own_cut"] for w in windows]
    predicted = [by[w]["predicted_own_cut"] for w in windows]
    sleeve_april = [by[w]["sleeve"]["worst_month_return"] for w in windows]
    sleeve_sharpe = [by[w]["sleeve"]["sharpe"] for w in windows]
    names = list(by[windows[0]]["schemes"])
    exposure = {n: [np.nan if by[w]["schemes"][n]["exposure_cut_share"] is None
                    else by[w]["schemes"][n]["exposure_cut_share"] for w in windows] for n in names}
    weight = {n: [np.nan if by[w]["schemes"][n]["weight_cut_share"] is None
                  else by[w]["schemes"][n]["weight_cut_share"] for w in windows] for n in names}
    return {
        "windows": windows,
        # the thing none of the predictions allowed for
        "cap_binds_into_worst": [by[w]["cap_binds_into_worst"] for w in windows],
        "cap_binds_after_worst": [by[w]["cap_binds_after_worst"] for w in windows],
        "cap_binds_share": [by[w]["cap_binds_share"] for w in windows],
        "cap_binds_share_holdout": [by[w]["cap_binds_share_holdout"] for w in windows],
        # 1. the sleeve's own cut, against the ratio's prediction
        "own_cut": own, "predicted_own_cut": predicted,
        "own_cut_within_five_points": [abs(a - b) < 0.05 for a, b in zip(own, predicted)],
        "own_cut_shrinks_with_window": all(b < a for a, b in zip(own, own[1:])),
        # 2. every book's exposure fell by at least the sleeve's own cut, and
        #    the risk-based books' by more
        "equal_weight_exposure_cut_is_own_cut": [abs(exposure["equal weight"][i] - own[i]) < 1e-6
                                                 for i in range(len(windows))],
        "risk_based_exposure_cut_above_own": {n: all(e > o for e, o in zip(exposure[n], own))
                                              for n in risk_based},
        "exposure_cut": exposure,
        "exposure_cut_at_shipped": {n: by[36]["schemes"][n]["exposure_cut_share"] for n in names} if 36 in by else None,
        # 3. April largest at the shortest window, the sleeve's Sharpe rising with it
        "sleeve_april": sleeve_april,
        "sleeve_april_worst_at": windows[int(np.argmin(sleeve_april))],
        "sleeve_sharpe": sleeve_sharpe,
        "sleeve_sharpe_rises_with_window": all(b > a for a, b in zip(sleeve_sharpe, sleeve_sharpe[1:])),
        "sleeve_best_window": windows[int(np.argmax(sleeve_sharpe))],
        "leverage_into": [by[w]["leverage_into_worst"] for w in windows],
        # 4. the allocator's own cut deepest at the shortest sleeve window
        "weight_cut": weight,
        "weight_cut_deepest_at": {n: windows[int(np.argmax(weight[n]))] for n in risk_based},
        "sharpe_gap": {n: [by[w]["schemes"][n]["sharpe_gap"] for w in windows] for n in names},
        "months_behind": {n: [by[w]["schemes"][n]["months_behind_after_worst"] for w in windows] for n in names},
    }


def print_sleeve_window_sweep(sweep: dict, verdicts: dict) -> None:
    windows = verdicts["windows"]
    by = {int(w): v for w, v in sweep["windows"].items()}
    first = by[windows[0]]
    print(f"\nTHE SLEEVE'S OWN WINDOW   the {sweep['sleeve']} sleeve sized on 6 to 60 months, the "
          f"allocator on {sweep['lookback']}; worst holdout month {first['worst_month']} at "
          f"{first['sleeve']['raw_worst_month_return']:+.1%} raw")
    print(f"\n   the sleeve by itself: leverage into {first['worst_month']} -> the month after, the cut "
          f"it made on its own (and what the ratio predicts), its scaled {first['worst_month']}, "
          "and its holdout Sharpe:")
    print(f"\n{'window':>7} {'vol in':>7} {'asks':>6} {'lev in':>7} {'vol out':>8} {'asks':>6} {'lev out':>8} "
          f"{'own cut':>8} {'predicted':>10} {'cap binds':>10} {'April':>7} {'after':>7} {'Sharpe':>7}")
    for w in windows:
        r = by[w]
        print(f"{w:>5}mo {r['vol_into_worst']:>7.2%} {r['uncapped_leverage_into_worst']:>5.2f}x "
              f"{r['leverage_into_worst']:>6.2f}x {r['vol_after_worst']:>8.2%} "
              f"{r['uncapped_leverage_after_worst']:>5.2f}x {r['leverage_after_worst']:>7.2f}x "
              f"{r['own_cut']:>8.0%} {r['predicted_own_cut']:>10.0%} "
              f"{r['cap_binds_share']:>4.0%}/{r['cap_binds_share_holdout']:>4.0%} "
              f"{r['sleeve']['worst_month_return']:>+7.1%} {r['sleeve']['return_after_worst']:>+7.1%} "
              f"{r['sleeve']['sharpe']:>+7.2f}")
    print(f"\n   (asks = target / vol, before the {LEVERAGE_CAP:.0f}x cap; cap binds = share of panel "
          "months / holdout months the sleeve asks for more than the cap)")
    names = list(first["schemes"])
    print("\n   each book's exposure to the raw strategy (weight x leverage) going in -> after, "
          "and the cut as a share:")
    print(f"\n{'window':>7} " + " ".join(f"{n[:12]:>22}" for n in names))
    for w in windows:
        print(f"{w:>5}mo " + " ".join(
            f"{by[w]['schemes'][n]['exposure_into_worst']:>5.2f} -> {by[w]['schemes'][n]['exposure_after_worst']:>4.2f} "
            f"({by[w]['schemes'][n]['exposure_cut_share']:>4.0%})" for n in names))
    print("\n   the allocator's own cut as a share of its weight, months behind 1/N of the "
          f"{len(by[windows[0]]['schemes'][names[0]]) and 8} after, and the holdout Sharpe gap [bootstrap 90%]:")
    print(f"\n{'window':>7} " + " ".join(f"{n[:12]:>26}" for n in names))
    for w in windows:
        cells = []
        for n in names:
            s = by[w]["schemes"][n]
            b = s["vs_equal_weight"]
            cut = "   -" if s["weight_cut_share"] is None else f"{s['weight_cut_share']:>4.0%}"
            cells.append(f"{cut} {s['months_behind_after_worst']:>1}/8 {s['sharpe_gap']:>+5.2f} "
                         f"[{b['low']:>+5.2f},{b['high']:>+5.2f}]")
        print(f"{w:>5}mo " + " ".join(f"{c:>26}" for c in cells))
    v = verdicts
    print("\n   the predictions:")
    print(f"   0. the cap binds going into {first['worst_month']} at "
          f"{sum(v['cap_binds_into_worst'])} of {len(windows)} windows, and the month after at "
          f"{sum(v['cap_binds_after_worst'])}")
    print("   1. own cut within five points of the ratio's: "
          f"{sum(v['own_cut_within_five_points'])} of {len(windows)} windows; shrinks with the window "
          f"{v['own_cut_shrinks_with_window']}")
    print("   2. equal weight's exposure cut is the sleeve's own cut at every window: "
          f"{all(v['equal_weight_exposure_cut_is_own_cut'])}; risk-based books cut more than that at every "
          "window: " + ", ".join(f"{n} {ok}" for n, ok in v["risk_based_exposure_cut_above_own"].items()))
    print(f"   3. the sleeve's April is worst at {v['sleeve_april_worst_at']}mo; its Sharpe rises with the "
          f"window {v['sleeve_sharpe_rises_with_window']}, best at {v['sleeve_best_window']}mo")
    print("   4. the allocator's cut is deepest at: " + ", ".join(
        f"{n} {w}mo" for n, w in v["weight_cut_deepest_at"].items()))


# ---------- section 22: unpin the dial ----------

UNPINNED = (("10% / 5x", 0.10, 5.0), ("10% / 10x", 0.10, 10.0), ("10% / uncapped", 0.10, np.inf),
            ("5% / 5x", 0.05, 5.0), ("5% / 10x", 0.05, 10.0))


def unpinned_sweep(volcarry: pd.Series, settings=UNPINNED, windows=SLEEVE_WINDOWS,
                   lookback: int = LOOKBACK_MONTHS, holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 21 again, at settings where the cap is not the leverage.

    Section 21 swept the vol sleeve's own window and found it set nothing,
    because a 10% target on a sleeve that makes under 2% of vol asks for
    five to eight times and the 5x cap gave five whatever the window. This
    runs the same sweep with the dial unpinned two ways: a higher cap at
    the same target, and the shipped cap at half the target. Both are the
    book's settings and move every sleeve, so the comparison stays a book
    against a book.

    Written before it ran:

    1. Unpinned, the window does what section 20's ratio says. With the
       cap off the leverage going into April, the sleeve's own cut after it
       is one minus the inverse of the vol multiplier, within five points,
       at every window - the 56/43/30/23/16% section 21 predicted and could
       not see. At 10x the cap should still bind at the two shortest
       windows going in (the calm of late 2024 asks for more than ten), so
       the clean reading is the 5% target.
    2. The hump goes. Section 21 found the sleeve's holdout Sharpe best at
       36 months because 36 was where the cap never let go, so a fixed 5x
       took the whole recovery. With the cap off, the sleeve's Sharpe
       should rise with the window, as section 21's prediction 3 said:
       the long window took less into April and gives less back after.
    3. The April is worse at 10x. The sleeve goes in at 7.9x instead of 5x
       at the shipped window, so the scaled April is about -17% against
       -11%, and the allocator's cut is deeper than section 21's at every
       window - the April the 24-month variance sees is the scaled one.
    4. Nothing here rescues the risk-based books. The Sharpe gap to 1/N
       stays negative for all four at the shipped lookback in every
       setting; unpinning the dial changes how the sleeve sizes itself,
       not whether the allocator should have cut it.
    """
    out = {"holdout_from": holdout_from, "lookback": lookback, "settings": {}}
    for label, target, cap in settings:
        out["settings"][label] = sleeve_window_sweep(volcarry, windows, lookback, holdout_from,
                                                     cap=cap, target=target)
    return out


def unpinned_verdicts(sweep: dict, risk_based=RISK_BASED) -> dict:
    """The four predictions, scored across the settings."""
    labels = list(sweep["settings"])
    per = {label: sleeve_window_verdicts(sweep["settings"][label], risk_based) for label in labels}
    shipped = per[labels[0]]
    windows = shipped["windows"]

    def cap_free(label):
        v = per[label]
        return [not (a or b) for a, b in zip(v["cap_binds_into_worst"], v["cap_binds_after_worst"])]

    def within(label):
        v = per[label]
        return [ok for ok, free in zip(v["own_cut_within_five_points"], cap_free(label)) if free]

    # 3. the allocator's cut against the shipped setting's, by scheme and window
    deeper = {}
    for label in labels[1:]:
        deeper[label] = {n: [a > b for a, b in zip(per[label]["weight_cut"][n], shipped["weight_cut"][n])]
                         for n in risk_based}
    return {
        "settings": labels, "windows": windows,
        "cap_binds_into_worst": {label: per[label]["cap_binds_into_worst"] for label in labels},
        "cap_binds_share": {label: per[label]["cap_binds_share"] for label in labels},
        "cap_free_windows": {label: cap_free(label) for label in labels},
        # 1. where the cap is off both going in and coming out, the ratio predicts the cut
        "own_cut": {label: per[label]["own_cut"] for label in labels},
        "predicted_own_cut": shipped["predicted_own_cut"],
        "ratio_within_five_points_where_cap_free": {label: within(label) for label in labels},
        "ratio_holds_where_cap_free": {label: bool(within(label)) and all(within(label)) for label in labels},
        # 2. the hump
        "sleeve_sharpe": {label: per[label]["sleeve_sharpe"] for label in labels},
        "sleeve_best_window": {label: per[label]["sleeve_best_window"] for label in labels},
        "sleeve_sharpe_rises_with_window": {label: per[label]["sleeve_sharpe_rises_with_window"]
                                            for label in labels},
        # 3. the April and the allocator's cut
        "sleeve_april": {label: per[label]["sleeve_april"] for label in labels},
        "leverage_into": {label: per[label]["leverage_into"] for label in labels},
        "weight_cut": {label: per[label]["weight_cut"] for label in labels},
        "allocator_cuts_deeper_than_shipped": {label: {n: all(d) for n, d in deeper[label].items()}
                                               for label in labels[1:]},
        # 4. the gap to 1/N
        "sharpe_gap": {label: per[label]["sharpe_gap"] for label in labels},
        "risk_based_behind_equal_weight_everywhere": {
            label: all(g < 0 for n in risk_based for g in per[label]["sharpe_gap"][n]) for label in labels},
    }


def print_unpinned(sweep: dict, verdicts: dict) -> None:
    v = verdicts
    windows = v["windows"]
    print("\nUNPIN THE DIAL   section 21's sweep at settings where the cap is not the leverage")
    print("\n   the sleeve by itself at each setting: leverage into the worst month -> after, the cut it "
          "made on its own\n   (the ratio predicts " + ", ".join(f"{p:.0%}" for p in v["predicted_own_cut"])
          + f" at {', '.join(f'{w}mo' for w in windows)}), its scaled April, and its holdout Sharpe:")
    for label, s in sweep["settings"].items():
        by = {int(w): r for w, r in s["windows"].items()}
        binds = ", ".join(f"{by[w]['cap_binds_share']:.0%}" for w in windows)
        print(f"\n   {label}   (cap binds in {binds} of panel months)")
        print(f"{'window':>7} {'lev in':>7} {'lev out':>8} {'own cut':>8} {'April':>7} {'after':>7} {'Sharpe':>7}")
        for w in windows:
            r = by[w]
            cut = "   -" if r["own_cut"] is None else f"{r['own_cut']:>4.0%}"
            print(f"{w:>5}mo {r['leverage_into_worst']:>6.2f}x {r['leverage_after_worst']:>7.2f}x "
                  f"{cut:>8} {r['sleeve']['worst_month_return']:>+7.1%} "
                  f"{r['sleeve']['return_after_worst']:>+7.1%} {r['sleeve']['sharpe']:>+7.2f}")
    print("\n   the allocator's own cut as a share of its weight, HRP and min variance, and the Sharpe gap to 1/N:")
    print(f"\n{'setting':>15} " + " ".join(f"{w:>5}mo" for w in windows) + "   " + " ".join(f"{w:>5}mo" for w in windows))
    for label in v["settings"]:
        for n in ("HRP", "min variance"):
            cuts = " ".join("    -" if c != c else f"{c:>6.0%}" for c in v["weight_cut"][label][n])
            gaps = " ".join(f"{g:>+6.2f}" for g in v["sharpe_gap"][label][n])
            print(f"{label:>15} {cuts}   {gaps}   {n}")
    print("\n   the predictions:")
    print("   1. where the cap is off going in and coming out, the own cut is within five points of the ratio: "
          + ", ".join(f"{label} {sum(ok)}/{len(ok)}" for label, ok in v["ratio_within_five_points_where_cap_free"].items()))
    print("   2. the sleeve's Sharpe rises with the window: " + ", ".join(
        f"{label} {'yes' if ok else 'no'} (best {v['sleeve_best_window'][label]}mo)"
        for label, ok in v["sleeve_sharpe_rises_with_window"].items()))
    print("   3. the allocator cuts deeper than at the shipped setting, every window: " + ", ".join(
        f"{label} " + "/".join("yes" if ok else "no" for ok in d.values())
        for label, d in v["allocator_cuts_deeper_than_shipped"].items()))
    print("   4. every risk-based book behind 1/N at every window: " + ", ".join(
        f"{label} {'yes' if ok else 'no'}" for label, ok in v["risk_based_behind_equal_weight_everywhere"].items()))



# ---------- section 23: keep the mean ----------

# The two settings from section 22 where the cap is off the leverage going
# into April: the shipped target at twice the cap, and half the target at
# twice the cap (which is 10% / uncapped everywhere but 6 months).
KEPT_MEAN = (("10% / 10x", 0.10, 10.0), ("5% / 10x", 0.05, 10.0))
ESTIMATOR_ORDER = ("std", "rms", "ewma")


def estimator_sweep(volcarry: pd.Series, settings=KEPT_MEAN, estimators=ESTIMATOR_ORDER,
                    windows=SLEEVE_WINDOWS, lookback: int = LOOKBACK_MONTHS,
                    holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 22 again, with the sleeve sizing on an estimator that keeps
    the mean.

    Section 22 found the ratio that predicts the sleeve's own cut after
    April was written on the mean square while the sleeve sizes on a sample
    standard deviation, which subtracts the mean first, and that a Sharpe-2
    sleeve keeps a third of its variance there. Put the demeaned k in the
    formula and it lands on the measured multiplier at every window but
    six months. This runs the same sweep three ways: the sample std that
    shipped, a root mean square over the same window, and a RiskMetrics
    EWMA with the newest month weighted 1/window so April enters each
    estimate with the same weight it has in the window.

    Written before it ran:

    1. On the rms estimator the original ratio is right. Its k is the
       mean-square k the ratio was written on, so the sleeve's own cut is
       within three points of section 20's 46/36/28/24/12% at every window,
       six months included - the six-month overshoot in section 22 was the
       window's mean moving when April entered it, and this estimator has
       no mean to move.
    2. The rms sleeve is a smaller sleeve. Keeping the mean adds a third to
       the variance, so the vol is 15% higher and the leverage 13% lower at
       every window going into April: 6.9x at the shipped 36 months against
       7.9x, a scaled April near -15% against -17%, the cap binding less
       often, and the holdout Sharpe within 0.10 of the std row because the
       two estimates differ by a factor that moves slowly.
    3. The EWMA cuts what the window cuts. With the newest month at 1/w in
       both, April moves the two estimates by the same amount, so the EWMA's
       own cut is within two points of the rms window's at every w.
    4. And then it holds on. The window drops April after w months; the
       EWMA never does, it only decays it, and at the 6- and 12-month
       equivalents the window has forgotten April before the holdout ends
       while the EWMA still carries a quarter of it. So the EWMA re-levers
       less into the recovery and its holdout Sharpe is below the rms
       window's at 6 and 12, and within 0.05 of it at 24, 36 and 60, where
       neither has dropped the month yet.
    5. The allocator barely notices. Its HRP cut as a share of its weight is
       within five points of the std row at every window on both
       estimators: the series it is handed is the same raw sleeve at a
       slightly different leverage, and section 22's shallow cut at 6 and
       12 months was about the leverage swinging with each half-year's
       calm, which keeping the mean does not change.
    """
    out = {"holdout_from": holdout_from, "lookback": lookback, "settings": {}}
    for label, target, cap in settings:
        out["settings"][label] = {
            estimator: sleeve_window_sweep(volcarry, windows, lookback, holdout_from,
                                           cap=cap, target=target, estimator=estimator)
            for estimator in estimators}
    return out


def estimator_verdicts(sweep: dict, risk_based=RISK_BASED) -> dict:
    """The five predictions, scored at each setting."""
    out = {"settings": list(sweep["settings"]), "by_setting": {}}
    for label, by_est in sweep["settings"].items():
        per = {est: sleeve_window_verdicts(s, risk_based) for est, s in by_est.items()}
        windows = per["std"]["windows"]
        rows = {est: {int(w): r for w, r in by_est[est]["windows"].items()} for est in by_est}
        own = {est: per[est]["own_cut"] for est in per}
        # the ratio on the mean square, which is what the rms estimator uses,
        # and section 22's demeaned correction, which is what the std does
        mean_square = [rows["std"][w]["predicted_own_cut"] for w in windows]
        demeaned = [rows["std"][w]["predicted_own_cut_demeaned"] for w in windows]
        lev_in = {est: [rows[est][w]["leverage_into_worst"] for w in windows] for est in per}
        sharpe = {est: per[est]["sleeve_sharpe"] for est in per}
        hrp = {est: per[est]["weight_cut"]["HRP"] for est in per}
        v = {
            "windows": windows,
            "own_cut": own, "ratio_mean_square": mean_square, "ratio_demeaned": demeaned,
            # 1. the original ratio on the rms estimator
            "rms_within_three_points_of_ratio": [abs(a - b) < 0.03 for a, b in zip(own["rms"], mean_square)],
            "std_within_three_points_of_demeaned": [abs(a - b) < 0.03 for a, b in zip(own["std"], demeaned)],
            "vol_multiplier": {est: [rows[est][w]["vol_multiplier"] for w in windows] for est in per},
            "predicted_multiplier": [rows["std"][w]["predicted_multiplier"] for w in windows],
            "predicted_multiplier_demeaned": [rows["std"][w]["predicted_multiplier_demeaned"] for w in windows],
            "predicted_multiplier_exact": {est: [rows[est][w]["predicted_multiplier_exact"] for w in windows]
                                           for est in per if est != "std"},
            # the month going out, against the window's mean square (the rms row)
            "month_dropped": [rows["rms"][w]["month_dropped"] for w in windows],
            "month_dropped_return": [rows["rms"][w]["month_dropped_return"] for w in windows],
            "month_dropped_in_ordinary_months": [rows["rms"][w]["month_dropped_in_ordinary_months"] for w in windows],
            "k_on_own_estimate": {est: [rows[est][w]["worst_in_ordinary_months_own_estimate"] for w in windows]
                                  for est in per},
            # 2. the rms sleeve is smaller
            "leverage_into": lev_in,
            "rms_leverage_over_std": [a / b for a, b in zip(lev_in["rms"], lev_in["std"])],
            "rms_leverage_lower_everywhere": all(a < b for a, b in zip(lev_in["rms"], lev_in["std"])),
            "cap_binds_share": {est: per[est]["cap_binds_share"] for est in per},
            "sleeve_april": {est: per[est]["sleeve_april"] for est in per},
            "sleeve_sharpe": sharpe,
            "rms_sharpe_within_tenth_of_std": [abs(a - b) < 0.10 for a, b in zip(sharpe["rms"], sharpe["std"])],
            # 3. the ewma cuts what the rms window cuts
            "ewma_within_two_points_of_rms": [abs(a - b) < 0.02 for a, b in zip(own["ewma"], own["rms"])],
            # 4. and holds on: below the window at 6 and 12, level at 24+
            "ewma_sharpe_minus_rms": [a - b for a, b in zip(sharpe["ewma"], sharpe["rms"])],
            "ewma_below_rms_at_short_windows": all(sharpe["ewma"][i] < sharpe["rms"][i]
                                                   for i, w in enumerate(windows) if w <= 12),
            "ewma_level_with_rms_at_long_windows": all(abs(sharpe["ewma"][i] - sharpe["rms"][i]) < 0.05
                                                       for i, w in enumerate(windows) if w >= 24),
            "leverage_at_end": {est: [rows[est][w]["sleeve"]["mean_leverage_holdout"] for w in windows]
                                for est in per},
            # 5. the allocator's HRP cut within five points of the std row
            "hrp_cut": hrp,
            "scaled_april_in_allocator_months": {est: [rows[est][w]["scaled_worst_in_ordinary_months"] for w in windows]
                                                 for est in per},
            "hrp_weight_into": {est: [rows[est][w]["schemes"]["HRP"]["weight_into_worst"] for w in windows]
                                for est in per},
            "hrp_within_five_points_of_std": {est: [abs(a - b) < 0.05 for a, b in zip(hrp[est], hrp["std"])]
                                              for est in per if est != "std"},
            "sharpe_gap": {est: per[est]["sharpe_gap"] for est in per},
            "risk_based_behind_equal_weight_everywhere": {
                est: all(g < 0 for n in risk_based for g in per[est]["sharpe_gap"][n]) for est in per},
        }
        out["by_setting"][label] = v
    return out


def print_estimator(sweep: dict, verdicts: dict) -> None:
    print("\nKEEP THE MEAN   section 22's sweep with the sleeve sizing on the sample std, "
          "a root mean square, and an EWMA weighted 1/window on the newest month")
    for label, v in verdicts["by_setting"].items():
        windows = v["windows"]
        print(f"\n   {label}")
        print(f"{'window':>7} {'ratio':>6} {'demeaned':>9} " + " ".join(
            f"{est + ' cut':>9} {est + ' x':>7}" for est in ESTIMATOR_ORDER)
              + "   " + " ".join(f"{est + ' lev in':>12}" for est in ESTIMATOR_ORDER))
        for i, w in enumerate(windows):
            cuts = " ".join(f"{v['own_cut'][est][i]:>8.0%} {v['vol_multiplier'][est][i]:>7.2f}"
                            for est in ESTIMATOR_ORDER)
            levs = " ".join(f"{v['leverage_into'][est][i]:>11.2f}x" for est in ESTIMATOR_ORDER)
            print(f"{w:>5}mo {v['ratio_mean_square'][i]:>6.0%} {v['ratio_demeaned'][i]:>9.0%} {cuts}   {levs}")
        print(f"\n{'window':>7} " + " ".join(f"{est + ' April':>11} {est + ' Sharpe':>12}" for est in ESTIMATOR_ORDER)
              + "   " + " ".join(f"{est + ' HRP cut':>12}" for est in ESTIMATOR_ORDER))
        for i, w in enumerate(windows):
            cells = " ".join(f"{v['sleeve_april'][est][i]:>+11.1%} {v['sleeve_sharpe'][est][i]:>+12.2f}"
                             for est in ESTIMATOR_ORDER)
            hrp = " ".join(f"{v['hrp_cut'][est][i]:>12.0%}" for est in ESTIMATOR_ORDER)
            print(f"{w:>5}mo {cells}   {hrp}")
        print("   the month each window drops when April enters, in ordinary months of its mean square: " + ", ".join(
            f"{w}mo {m} ({k:.1f})" for w, m, k in zip(windows, v["month_dropped"], v["month_dropped_in_ordinary_months"])))
        print("   exact multiplier, rms 1 + (k - k_out)/w and ewma on its own k: rms "
              + "/".join(f"{m:.2f}" for m in v["predicted_multiplier_exact"]["rms"]) + ", ewma "
              + "/".join(f"{m:.2f}" for m in v["predicted_multiplier_exact"]["ewma"])
              + "; April on the ewma's own estimate " + "/".join(f"{k:.0f}" for k in v["k_on_own_estimate"]["ewma"]) + " months")
        print("   scaled April in ordinary months of the allocator's 24-month mean square: " + "; ".join(
            f"{est} " + "/".join(f"{k:.0f}" for k in v["scaled_april_in_allocator_months"][est]) for est in ESTIMATOR_ORDER))
        print("   cap binds in " + "; ".join(
            f"{est} " + "/".join(f"{s:.0%}" for s in v["cap_binds_share"][est]) for est in ESTIMATOR_ORDER)
              + " of panel months")
        print("\n   the predictions:")
        print(f"   1. rms cut within three points of the mean-square ratio: "
              f"{sum(v['rms_within_three_points_of_ratio'])} of {len(windows)} windows "
              f"(std within three of the demeaned one: {sum(v['std_within_three_points_of_demeaned'])})")
        print(f"   2. rms leverage lower at every window: {v['rms_leverage_lower_everywhere']}, "
              "ratio " + "/".join(f"{r:.2f}" for r in v["rms_leverage_over_std"])
              + f"; Sharpe within 0.10 of std at {sum(v['rms_sharpe_within_tenth_of_std'])} of {len(windows)}")
        print(f"   3. ewma cut within two points of rms: {sum(v['ewma_within_two_points_of_rms'])} of {len(windows)}")
        print(f"   4. ewma Sharpe below rms at 6 and 12: {v['ewma_below_rms_at_short_windows']}; "
              f"within 0.05 at 24+: {v['ewma_level_with_rms_at_long_windows']} "
              "(ewma - rms: " + "/".join(f"{d:+.2f}" for d in v["ewma_sharpe_minus_rms"]) + ")")
        print("   5. HRP cut within five points of std: " + ", ".join(
            f"{est} {sum(ok)}/{len(ok)}" for est, ok in v["hrp_within_five_points_of_std"].items())
              + "; risk-based behind 1/N everywhere: " + ", ".join(
            f"{est} {'yes' if ok else 'no'}" for est, ok in v["risk_based_behind_equal_weight_everywhere"].items()))



# ---------- section 24: match the age, and size the momentum sleeve the same way ----------

AGE_ORDER = ("rms", "ewma", "ewma_age")


def age_sweep(volcarry: pd.Series, settings=KEPT_MEAN, windows=SLEEVE_WINDOWS,
              lookback: int = LOOKBACK_MONTHS, holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 23 closed by saying an EWMA whose lambda is set by the mean
    age instead of the newest month's weight - lambda = 1 - 2/(w + 1), a
    half-life of twelve and a half months at the shipped 36 - "would
    behave like the rms window, not like this". This runs that row beside
    the two kept-mean rows of section 23 (which are re-run here and
    checked against the saved ones), and in a second pass sizes the
    momentum sleeve on the same estimator as the vol sleeve instead of
    leaving it on the sample std, which every section since 11 has done.

    Written before it ran:

    1. The mean-age EWMA is not the window with soft edges either. An
       exponential can match the window's mean age or its weight on the
       newest month, not both, and matching the age puts 2/(w + 1) on the
       month coming in - twice the window's 1/w. So its cut is
       sqrt((w - 1 + 2k) / (w + 1)) on its own k, exact by construction,
       and deeper than the rms window's at every w: with the window's k
       in it, 55 / 48 / 40 / 36 / 13% against 42 / 37 / 26 / 25 / 7 -
       within five points of the sample std's 57 / 43 / 37 / 33 / 16,
       which it reaches by a different road.
    2. Its estimate going into April is the window's. Same mean age, same
       level: leverage into April within 10% of the rms window's at every
       w, and April in ordinary months of its own estimate within three
       of the rms window's k.
    3. Its holdout Sharpe sits between the rms window and the newest-
       weight EWMA at 24 and 36 months - it cuts deeper than that EWMA
       and then re-levers on a 12.5-month half-life instead of carrying
       April for three years - and within 0.10 of the rms window at 6,
       where its half-life is two months and both have forgotten April by
       the summer.
    4. Sizing the momentum sleeve on the rms moves nothing. Its mean is
       under 1% of its mean square (a Sharpe-0.3 sleeve keeps s^2 / 12 of
       its variance there), so its leverage changes by under half a
       percent at every window, the allocator's HRP weight on it by under
       a point, and every book's holdout Sharpe by under 0.02. On the two
       EWMAs it moves more, because what they remember of the sleeve's
       own 2020 differs from the window's, but the sleeve runs de-levered
       at about 0.55x of a 10% target and its leverage into April stays
       within 10% of the std's; the book's Sharpe moves under 0.05.
    5. The allocator's HRP cut on the mean-age row is within five points
       of the rms row's 24 / 31 / 46 / 57 / 45%, because the series it is
       handed into April is the window's series.
    """
    out = {"holdout_from": holdout_from, "lookback": lookback, "settings": {}}
    for label, target, cap in settings:
        out["settings"][label] = {
            "vol_sleeve_only": {est: sleeve_window_sweep(volcarry, windows, lookback, holdout_from,
                                                         cap=cap, target=target, estimator=est)
                                for est in AGE_ORDER},
            "both_sleeves": {est: sleeve_window_sweep(volcarry, windows, lookback, holdout_from,
                                                      cap=cap, target=target, estimator=est,
                                                      xsmom_estimator=est)
                             for est in AGE_ORDER}}
    return out


def age_verdicts(sweep: dict, saved: dict | None = None, risk_based=RISK_BASED) -> dict:
    """The five predictions, scored at each setting. `saved` is section
    23's estimator_sweep, if the file has it, so the re-run rms and ewma
    rows can be checked against the ones already written down."""
    out = {"settings": list(sweep["settings"]), "by_setting": {}}
    for label, arms in sweep["settings"].items():
        solo, both = arms["vol_sleeve_only"], arms["both_sleeves"]
        per = {est: sleeve_window_verdicts(s, risk_based) for est, s in solo.items()}
        per_both = {est: sleeve_window_verdicts(s, risk_based) for est, s in both.items()}
        windows = per["rms"]["windows"]
        rows = {est: {int(w): r for w, r in solo[est]["windows"].items()} for est in solo}
        rows_both = {est: {int(w): r for w, r in both[est]["windows"].items()} for est in both}
        own = {est: per[est]["own_cut"] for est in per}
        sharpe = {est: per[est]["sleeve_sharpe"] for est in per}
        lev_in = {est: [rows[est][w]["leverage_into_worst"] for w in windows] for est in per}
        k_own = {est: [rows[est][w]["worst_in_ordinary_months_own_estimate"] for w in windows] for est in per}
        hrp = {est: per[est]["weight_cut"]["HRP"] for est in per}
        # the window's own cut with the mean-age EWMA's weight on April: what
        # prediction 1 said the row would be, before the estimate moved
        age_cut_on_window_k = [1 - 1 / np.sqrt((w - 1 + 2 * rows["rms"][w]["worst_in_ordinary_months_own_estimate"])
                                               / (w + 1)) for w in windows]
        saved_std = None
        if saved is not None and label in saved.get("settings", {}):
            std_rows = {int(w): r for w, r in saved["settings"][label]["std"]["windows"].items()}
            saved_std = {"own_cut": [std_rows[w]["own_cut"] for w in windows],
                         "sharpe": [std_rows[w]["sleeve"]["sharpe"] for w in windows],
                         "hrp_cut": [std_rows[w]["schemes"]["HRP"]["weight_cut_share"] for w in windows],
                         "xsmom_leverage_into": [std_rows[w]["xsmom"]["leverage_into_worst"]
                                                 if "xsmom" in std_rows[w] else None for w in windows]}
            match = {est: all(abs(rows[est][w]["own_cut"]
                                  - saved["settings"][label][est]["windows"][str(w)]["own_cut"]) < 1e-9
                              and abs(rows[est][w]["sleeve"]["sharpe"]
                                      - saved["settings"][label][est]["windows"][str(w)]["sleeve"]["sharpe"]) < 1e-9
                              for w in windows) for est in ("rms", "ewma")}
        else:
            match = None
        # 4. the momentum sleeve on the same estimator
        xs_lev = {est: {"std": [rows[est][w]["xsmom"]["leverage_into_worst"] for w in windows],
                        "same": [rows_both[est][w]["xsmom"]["leverage_into_worst"] for w in windows]}
                  for est in per}
        xs_ratio = {est: [a / b for a, b in zip(xs_lev[est]["same"], xs_lev[est]["std"])] for est in per}
        xs_hrp = {est: {"std": [rows[est][w]["schemes"]["HRP"]["xsmom_weight_into_worst"] for w in windows],
                        "same": [rows_both[est][w]["schemes"]["HRP"]["xsmom_weight_into_worst"] for w in windows]}
                  for est in per}
        names = list(rows["rms"][windows[0]]["schemes"])
        book_gap = {est: {n: [rows_both[est][w]["schemes"][n]["sharpe"] - rows[est][w]["schemes"][n]["sharpe"]
                              for w in windows] for n in names} for est in per}
        v = {
            "windows": windows,
            "section_23_rows_reproduced": match,
            "own_cut": own, "k_on_own_estimate": k_own,
            "vol_multiplier": {est: [rows[est][w]["vol_multiplier"] for w in windows] for est in per},
            "predicted_multiplier_exact": {est: [rows[est][w]["predicted_multiplier_exact"] for w in windows]
                                           for est in per},
            "newest_month_weight": {"window": [1 / w for w in windows],
                                    "ewma": [1 - ewma_lambda(w, "newest") for w in windows],
                                    "ewma_age": [1 - ewma_lambda(w, "age") for w in windows]},
            "half_life_months": {"ewma": [-np.log(2) / np.log(ewma_lambda(w, "newest")) for w in windows],
                                 "ewma_age": [-np.log(2) / np.log(ewma_lambda(w, "age")) for w in windows]},
            # 1. deeper than the rms window everywhere, near the std's cuts
            "age_cut_on_window_k": age_cut_on_window_k,
            "age_deeper_than_rms_everywhere": all(a > b for a, b in zip(own["ewma_age"], own["rms"])),
            "age_within_five_points_of_std": None if saved_std is None else
                [abs(a - b) < 0.05 for a, b in zip(own["ewma_age"], saved_std["own_cut"])],
            "std_own_cut": None if saved_std is None else saved_std["own_cut"],
            # 2. the window's estimate going in
            "leverage_into": lev_in,
            "age_leverage_over_rms": [a / b for a, b in zip(lev_in["ewma_age"], lev_in["rms"])],
            "age_leverage_within_tenth_of_rms": [abs(a / b - 1) < 0.10 for a, b in zip(lev_in["ewma_age"], lev_in["rms"])],
            "age_k_within_three_of_rms": [abs(a - b) < 3 for a, b in zip(k_own["ewma_age"], k_own["rms"])],
            # 3. the Sharpe between the two at 24 and 36, near the window at 6
            "sleeve_sharpe": sharpe,
            "std_sleeve_sharpe": None if saved_std is None else saved_std["sharpe"],
            "sleeve_april": {est: per[est]["sleeve_april"] for est in per},
            "leverage_holdout_mean": {est: [rows[est][w]["sleeve"]["mean_leverage_holdout"] for w in windows]
                                      for est in per},
            "age_between_rms_and_ewma_at_long_windows": all(
                min(sharpe["rms"][i], sharpe["ewma"][i]) <= sharpe["ewma_age"][i] <= max(sharpe["rms"][i], sharpe["ewma"][i])
                for i, w in enumerate(windows) if w in (24, 36)),
            "age_within_tenth_of_rms_at_six": all(abs(sharpe["ewma_age"][i] - sharpe["rms"][i]) < 0.10
                                                  for i, w in enumerate(windows) if w == 6),
            "age_sharpe_minus_rms": [a - b for a, b in zip(sharpe["ewma_age"], sharpe["rms"])],
            "age_sharpe_minus_ewma": [a - b for a, b in zip(sharpe["ewma_age"], sharpe["ewma"])],
            # 4. the momentum sleeve on the same estimator
            "xsmom_mean_share_of_mean_square": float(rows["rms"][windows[0]]["xsmom"]["mean_share_of_mean_square"]),
            "xsmom_leverage_into": xs_lev,
            "xsmom_leverage_ratio_same_over_std": xs_ratio,
            "xsmom_rms_moves_under_half_a_percent": all(abs(r - 1) < 0.005 for r in xs_ratio["rms"]),
            "xsmom_ewma_within_ten_percent": {est: all(abs(r - 1) < 0.10 for r in xs_ratio[est])
                                              for est in ("ewma", "ewma_age")},
            "xsmom_hrp_weight_into": xs_hrp,
            "xsmom_hrp_weight_moves_under_a_point_on_rms": all(
                abs(a - b) < 0.01 for a, b in zip(xs_hrp["rms"]["same"], xs_hrp["rms"]["std"])),
            "book_sharpe_change": book_gap,
            "book_sharpe_within_two_hundredths_on_rms": all(abs(g) < 0.02 for n in names for g in book_gap["rms"][n]),
            "book_sharpe_within_five_hundredths_on_ewmas": {est: all(abs(g) < 0.05 for n in names for g in book_gap[est][n])
                                                            for est in ("ewma", "ewma_age")},
            "xsmom_holdout_sharpe": {est: {"std": [rows[est][w]["xsmom"]["holdout_sharpe"] for w in windows],
                                           "same": [rows_both[est][w]["xsmom"]["holdout_sharpe"] for w in windows]}
                                     for est in per},
            # 5. the allocator's HRP cut on the mean-age row
            "hrp_cut": hrp,
            "hrp_cut_both": {est: per_both[est]["weight_cut"]["HRP"] for est in per_both},
            "age_hrp_within_five_points_of_rms": [abs(a - b) < 0.05 for a, b in zip(hrp["ewma_age"], hrp["rms"])],
            "scaled_april_in_allocator_months": {est: [rows[est][w]["scaled_worst_in_ordinary_months"] for w in windows]
                                                 for est in per},
            "hrp_weight_into": {est: [rows[est][w]["schemes"]["HRP"]["weight_into_worst"] for w in windows]
                                for est in per},
            "sharpe_gap": {est: per[est]["sharpe_gap"] for est in per},
            "risk_based_behind_equal_weight_everywhere": {
                est: all(g < 0 for n in risk_based for g in per_both[est]["sharpe_gap"][n]) for est in per_both},
        }
        out["by_setting"][label] = v
    return out


def print_age(sweep: dict, verdicts: dict) -> None:
    print("\nMATCH THE AGE   section 23's kept-mean rows beside an EWMA whose lambda is set by the "
          "mean age, 1 - 2/(w + 1), and then the momentum sleeve sized on the same estimator")
    for label, v in verdicts["by_setting"].items():
        windows = v["windows"]
        print(f"\n   {label}")
        if v["section_23_rows_reproduced"] is not None:
            print("   section 23's rms and ewma rows reproduced: " + ", ".join(
                f"{est} {'yes' if ok else 'NO'}" for est, ok in v["section_23_rows_reproduced"].items()))
        print(f"{'window':>7} {'w(new) win':>10} {'ewma':>6} {'age':>6} {'t1/2 ewma':>10} {'age':>6}   "
              + " ".join(f"{est + ' cut':>9} {'x':>5} {'k':>5}" for est in AGE_ORDER) + f" {'std cut':>8}")
        for i, w in enumerate(windows):
            cells = " ".join(f"{v['own_cut'][est][i]:>8.0%} {v['vol_multiplier'][est][i]:>5.2f} "
                             f"{v['k_on_own_estimate'][est][i]:>5.0f}" for est in AGE_ORDER)
            std = "" if v["std_own_cut"] is None else f"{v['std_own_cut'][i]:>8.0%}"
            print(f"{w:>5}mo {v['newest_month_weight']['window'][i]:>10.3f} {v['newest_month_weight']['ewma'][i]:>6.3f} "
                  f"{v['newest_month_weight']['ewma_age'][i]:>6.3f} {v['half_life_months']['ewma'][i]:>10.1f} "
                  f"{v['half_life_months']['ewma_age'][i]:>6.1f}   {cells} {std}")
        print(f"\n{'window':>7} " + " ".join(f"{est + ' in':>9} {est + ' Apr':>10} {est + ' Sh':>9}" for est in AGE_ORDER)
              + f" {'std Sh':>7}   " + " ".join(f"{est + ' HRP':>9}" for est in AGE_ORDER))
        for i, w in enumerate(windows):
            cells = " ".join(f"{v['leverage_into'][est][i]:>8.2f}x {v['sleeve_april'][est][i]:>+10.1%} "
                             f"{v['sleeve_sharpe'][est][i]:>+9.2f}" for est in AGE_ORDER)
            std = "" if v["std_sleeve_sharpe"] is None else f"{v['std_sleeve_sharpe'][i]:>+7.2f}"
            hrp = " ".join(f"{v['hrp_cut'][est][i]:>9.0%}" for est in AGE_ORDER)
            print(f"{w:>5}mo {cells} {std}   {hrp}")
        print("   the mean-age cut the window's own k would give: "
              + "/".join(f"{c:.0%}" for c in v["age_cut_on_window_k"]))
        print("   mean holdout leverage: " + "; ".join(
            f"{est} " + "/".join(f"{x:.1f}" for x in v["leverage_holdout_mean"][est]) for est in AGE_ORDER))
        print(f"\n   the momentum sleeve on the same estimator (its mean is "
              f"{v['xsmom_mean_share_of_mean_square']:.2%} of its mean square):")
        print(f"{'window':>7} " + " ".join(f"{est + ' lev':>10} {'same':>6} {'HRP w':>6} {'same':>6}" for est in AGE_ORDER))
        for i, w in enumerate(windows):
            cells = " ".join(f"{v['xsmom_leverage_into'][est]['std'][i]:>9.3f}x {v['xsmom_leverage_into'][est]['same'][i]:>5.3f}x "
                             f"{v['xsmom_hrp_weight_into'][est]['std'][i]:>6.2f} {v['xsmom_hrp_weight_into'][est]['same'][i]:>6.2f}"
                             for est in AGE_ORDER)
            print(f"{w:>5}mo {cells}")
        print("   largest book Sharpe change from re-sizing momentum: " + "; ".join(
            f"{est} {max(abs(g) for n in v['book_sharpe_change'][est] for g in v['book_sharpe_change'][est][n]):.3f}"
            for est in AGE_ORDER))
        print("\n   the predictions:")
        print(f"   1. age cut deeper than rms everywhere: {v['age_deeper_than_rms_everywhere']}; "
              + ("" if v["age_within_five_points_of_std"] is None else
                 f"within five points of std at {sum(v['age_within_five_points_of_std'])} of {len(windows)}"))
        print(f"   2. age leverage within 10% of rms at {sum(v['age_leverage_within_tenth_of_rms'])} of {len(windows)} "
              "(ratio " + "/".join(f"{r:.2f}" for r in v["age_leverage_over_rms"]) + "); "
              f"k within three at {sum(v['age_k_within_three_of_rms'])}")
        print(f"   3. age Sharpe between rms and ewma at 24 and 36: {v['age_between_rms_and_ewma_at_long_windows']}; "
              f"within 0.10 of rms at 6: {v['age_within_tenth_of_rms_at_six']} "
              "(age - rms " + "/".join(f"{d:+.2f}" for d in v["age_sharpe_minus_rms"])
              + ", age - ewma " + "/".join(f"{d:+.2f}" for d in v["age_sharpe_minus_ewma"]) + ")")
        print(f"   4. momentum on rms moves leverage under 0.5%: {v['xsmom_rms_moves_under_half_a_percent']}, "
              f"HRP weight under a point: {v['xsmom_hrp_weight_moves_under_a_point_on_rms']}, "
              f"book Sharpe under 0.02: {v['book_sharpe_within_two_hundredths_on_rms']}; on the EWMAs leverage within 10%: "
              + ", ".join(f"{e} {ok}" for e, ok in v["xsmom_ewma_within_ten_percent"].items())
              + ", book Sharpe under 0.05: " + ", ".join(f"{e} {ok}" for e, ok in v["book_sharpe_within_five_hundredths_on_ewmas"].items()))
        print(f"   5. age HRP cut within five points of rms at {sum(v['age_hrp_within_five_points_of_rms'])} of {len(windows)}; "
              "risk-based behind 1/N everywhere with both sleeves re-sized: " + ", ".join(
            f"{est} {'yes' if ok else 'no'}" for est, ok in v["risk_based_behind_equal_weight_everywhere"].items()))


# ---------- section 25: set the decay by the weight on a chosen month, and run the other years ----------

MONTH_LAG = 60                    # March 2020, counted back from the close of March 2025 - the April 2025 estimate
MONTH_WEIGHTS = (0.0005, 0.001, 0.003, 0.004)   # the weight on that month, beside the three the file already names
MONTH_WINDOW = VOL_WINDOW_MONTHS  # seeds the recursion only; the decay ignores it
STRESS_ORDER = ("std", "rms", "ewma", "ewma_age")
# the years the sleeve has that are not 2025: 2020 holds its worst month,
# 2022 is the year it made nothing, and the holdout is the check
STRESS_SPANS = (("2020", "2020-01-01", "2020-12-31"), ("2022", "2022-01-01", "2022-12-31"),
                ("2025 holdout", None, None))   # None: from HOLDOUT_FROM, to the end


def month_weights(lag: int = MONTH_LAG, window: int = MONTH_WINDOW, weights=MONTH_WEIGHTS) -> list[dict]:
    """The rows of the month sweep: the weights asked for, the two weights
    sections 23 and 24 put on the month without naming it, the ceiling,
    and the second decay that reaches section 24's weight from the flat
    side - each with the decay it solves to."""
    ceiling, _ = ewma_weight_ceiling(lag)
    named = [(ewma_month_weight(ewma_lambda(window, "newest"), lag), "newest at %d" % window, "steep"),
             (ewma_month_weight(ewma_lambda(window, "age"), lag), "mean-age at %d" % window, "steep"),
             (ceiling, "ceiling", "steep")]
    rows = [(w, f"{w:.2%}", "steep") for w in weights] + named
    rows.append((named[1][0], "mean-age at %d, flat" % window, "flat"))
    out = []
    for weight, label, branch in sorted(rows, key=lambda r: (r[2] == "flat", r[0])):
        lam = ewma_lambda(window, "month", lag=lag, weight=weight, branch=branch)
        out.append({"label": label, "weight": float(weight), "branch": branch, "lam": float(lam),
                    "newest_weight": float(1 - lam), "half_life_months": float(-np.log(2) / np.log(lam))})
    return out


def month_sweep(volcarry: pd.Series, lag: int = MONTH_LAG, window: int = MONTH_WINDOW,
                weights=MONTH_WEIGHTS, setting=KEPT_MEAN[0], lookback: int = LOOKBACK_MONTHS,
                holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 24 closed on the third thing an exponential could be set by:
    the weight it puts on a chosen month. This names the month - March
    2020, sixty months back from the estimate that went into April 2025 -
    and runs the sleeve at a sweep of weights on it, at the 10% / 10x
    setting of sections 23 and 24, with the allocator behind it. The
    decay is solved from the weight, so the sweep is a sweep of lambda
    with an honest label, and what the label adds is a ceiling and a
    second root.

    Written before it ran:

    1. No exponential puts more than lag^lag / (lag + 1)^(lag + 1) on the
       month `lag` back - 0.61% at 60, at lambda = 60/61 - a third of the
       1/60 a 60-month window gives its oldest month. That lambda is
       section 23's 60-month EWMA's 59/60 to the third decimal, so the
       ceiling row is that row: leverage into April within 0.1x, cut
       within two points, holdout Sharpe within 0.05. And every weight
       under the ceiling has a second decay on the flat side: for the
       mean-age EWMA's 0.19% it is above 0.997, a half-life over twenty
       years, so the weight on a chosen month does not pin an estimator.
    2. On the steep side the weight is lambda with a different name, so
       the rows move one way along it: leverage into April falls with the
       weight, the sleeve's own cut falls, and its holdout Sharpe rises,
       at every step of the sweep. The two weights sections 23 and 24 set
       by accident, 0.51% and 0.19%, give back their 36-month rows to the
       digit, and 0.05% lands within 0.3x, five points and 0.10 of
       section 24's mean-age row at 24 months, whose lambda it is to the
       third decimal.
    """
    rows = month_weights(lag, window, weights)
    label, target, cap = setting
    out = {"holdout_from": holdout_from, "lookback": lookback, "lag": lag, "window": window,
           "setting": label, "target": target, "cap": cap,
           "ceiling": dict(zip(("weight", "lam"), ewma_weight_ceiling(lag))), "rows": []}
    for r in rows:
        sweep = sleeve_window_sweep(volcarry, (window,), lookback, holdout_from, cap=cap, target=target,
                                    estimator="ewma_month",
                                    estimator_kwargs={"lag": lag, "weight": r["weight"], "branch": r["branch"]})
        out["rows"].append({**r, "row": sweep["windows"][str(window)]})
    return out


def stress_sweep(volcarry: pd.Series, spans=STRESS_SPANS, windows=SLEEVE_WINDOWS,
                 estimators=STRESS_ORDER, cap: float = KEPT_MEAN[0][2],
                 target: float = KEPT_MEAN[0][1]) -> dict:
    """The four estimators of sections 23 and 24 through the sleeve's other
    years, read the way those sections read April 2025: the worst month of
    the span, the leverage into it, the cut after it, and the Sharpe over
    the span. The sleeve alone - the pairs book starts in 2021 and the
    allocator's 24-month window closes in 2023, so no book existed in 2020
    or 2022 to cut anything. The holdout span is the check: its numbers
    are sections 23 and 24's sleeve rows, and are tested against them.

    Written before it ran:

    3. 2020 is the sleeve's other V - one month and nine up months after
       it - so it keeps the 2025 ranking at 24 and 36: the newest-weight
       EWMA has the highest 2020 Sharpe of the three kept-mean rows and
       the mean-age the lowest. The mean-age cuts deepest after March at
       every window and the newest-weight least, and at 36 the
       newest-weight goes into March lowest, because it still has 2015
       and 2011.
    4. 2022 is not a stress year for this sleeve. Its worst month, June at
       -0.48%, is under one ordinary month of every estimator's estimate
       going in (k < 1 at all five windows on all four), so the cut after
       it is under three points everywhere. What separates the rows in
       2022 is what they remember of March 2020: the 36-month window
       carries it at a full 1/36 all year and runs the lowest mean
       leverage of the three kept-mean rows at that window, both EWMAs
       above it by more than 10%, and within 10% of each other.
    5. A flat year is a flat year at any leverage. The raw 2022 is +1.5%
       over twelve months at a 0.4% monthly std, a Sharpe near 1.1, half
       the sleeve's history; at 24, 36 and 60 every estimator's 2022
       Sharpe is within 0.3 of it. At 12 months the sample std's leverage
       is within 30% of flat across the year (max over min under 1.3)
       while the rms sleeve's more than doubles, because 2021's twelve
       similar wins had a mean the std never saw and a dispersion like
       2022's - so the std's 2022 Sharpe at 12 is within 0.1 of the raw.
    """
    out = {"cap": cap, "target": target, "spans": {}}
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    for label, start, end in spans:
        start = HOLDOUT_FROM if start is None else start
        span = {"from": start, "to": end, "raw": None, "windows": {}}
        for window in windows:
            span["windows"][str(window)] = {}
            for est in estimators:
                own = frames(volcarry, target=target, volcarry_window=window, estimator=est)["volcarry"]
                leverage = own["leverage"].clip(upper=cap)
                scaled = (own["raw"] * leverage).loc[start:end]
                raw = own["raw"].loc[start:end]
                if span["raw"] is None:
                    span["raw"] = {**performance(raw), "months": int(len(raw)),
                                   "first": f"{raw.index[0]:%Y-%m}", "last": f"{raw.index[-1]:%Y-%m}"}
                worst = raw.idxmin()
                after = raw.index[raw.index > worst]
                # the month the window drops is `window` back on the sleeve's
                # whole tape, which reaches further back than the sized frame
                history = full.loc[:worst].iloc[:-1]
                var_in = own.loc[worst, "vol"] ** 2 / MONTHS_PER_YEAR
                k_own = float(raw.loc[worst] ** 2 / var_in)
                k_out = float(history.iloc[-window] ** 2 / var_in)
                lev_in = float(leverage.loc[worst])
                lev_after = float(leverage.loc[after[0]]) if len(after) else None
                lev_span = leverage.loc[start:end]
                span["windows"][str(window)][est] = {
                    "worst_month_name": f"{worst:%Y-%m}", "raw_worst_month_return": float(raw.loc[worst]),
                    "worst_in_ordinary_months_own_estimate": k_own,
                    "month_dropped": f"{history.index[-window]:%Y-%m}",
                    "month_dropped_in_ordinary_months": k_out,
                    "predicted_multiplier_exact": exact_multiplier(est, window, k_own, k_out),
                    "vol_multiplier": float(own.loc[after[0], "vol"] / own.loc[worst, "vol"]) if len(after) else None,
                    "vol_into_worst": float(own.loc[worst, "vol"]),
                    "leverage_into_worst": lev_in, "leverage_after_worst": lev_after,
                    "uncapped_leverage_into_worst": float(own.loc[worst, "leverage"]),
                    "cap_binds_share": float((own.loc[start:end, "leverage"] > cap).mean()),
                    "own_cut": None if lev_after is None else float(1 - lev_after / lev_in),
                    "worst_month_return": float(scaled.loc[worst]),
                    "return_after_worst": float((1 + scaled.loc[after]).prod() - 1),
                    "raw_return_after_worst": float((1 + raw.loc[after]).prod() - 1),
                    "mean_leverage": float(lev_span.mean()),
                    "leverage_first": float(lev_span.iloc[0]), "leverage_last": float(lev_span.iloc[-1]),
                    "leverage_range": float(lev_span.max() / lev_span.min()),
                    **performance(scaled)}
        out["spans"][label] = span
    return out


def month_verdicts(month: dict, stress: dict, saved: dict | None = None) -> dict:
    """The five predictions. `saved` is the results file, if it has
    sections 23 and 24, so the rows that should be theirs can be checked
    against the ones written down."""
    window, label = month["window"], month["setting"]
    rows = [r for r in month["rows"] if r["branch"] == "steep"]
    flat = [r for r in month["rows"] if r["branch"] == "flat"]
    by_label = {r["label"]: r for r in month["rows"]}
    lev = [r["row"]["leverage_into_worst"] for r in rows]
    cut = [r["row"]["own_cut"] for r in rows]
    sharpe = [r["row"]["sleeve"]["sharpe"] for r in rows]
    hrp = [r["row"]["schemes"]["HRP"]["weight_cut_share"] for r in rows]

    def saved_row(section: str, est: str, w: int) -> dict | None:
        if saved is None or section not in saved or label not in saved[section].get("settings", {}):
            return None
        arms = saved[section]["settings"][label]
        arms = arms["vol_sleeve_only"] if "vol_sleeve_only" in arms else arms
        return arms.get(est, {}).get("windows", {}).get(str(w))

    def close(a, b, tol: float = 1e-9) -> bool:
        # a worst month with no month after it has no cut and no multiplier
        return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < tol)

    def same(a: dict | None, b: dict | None) -> bool | None:
        if a is None or b is None:
            return None
        return bool(all(close(a[k], b[k]) for k in ("own_cut", "leverage_into_worst", "vol_multiplier"))
                    and close(a["sleeve"]["sharpe"], b["sleeve"]["sharpe"]))

    def near(a: dict | None, b: dict | None) -> dict | None:
        if a is None or b is None:
            return None
        return {"leverage_into_within_tenth": bool(abs(a["leverage_into_worst"] - b["leverage_into_worst"]) < 0.1),
                "own_cut_within_two_points": close(a["own_cut"], b["own_cut"], 0.02),
                "sharpe_within_five_hundredths": bool(abs(a["sleeve"]["sharpe"] - b["sleeve"]["sharpe"]) < 0.05)}

    ceiling_vs_60 = near(by_label["ceiling"]["row"], saved_row("estimator_sweep", "ewma", 60))
    lowest = near(rows[0]["row"], saved_row("age_sweep", "ewma_age", 24))
    if lowest is not None:
        age_24 = saved_row("age_sweep", "ewma_age", 24)
        lowest = {"leverage_into_within_0.3": bool(abs(rows[0]["row"]["leverage_into_worst"]
                                                       - age_24["leverage_into_worst"]) < 0.3),
                  "own_cut_within_five_points": close(rows[0]["row"]["own_cut"], age_24["own_cut"], 0.05),
                  "sharpe_within_tenth": bool(abs(rows[0]["row"]["sleeve"]["sharpe"]
                                                  - age_24["sleeve"]["sharpe"]) < 0.10)}
    # the stress spans
    spans = stress["spans"]
    windows = sorted(int(w) for w in next(iter(spans.values()))["windows"])
    ests = list(spans[next(iter(spans))]["windows"][str(windows[0])])
    kept = [e for e in ests if e != "std"]

    def cell(span, w, est, key):
        return spans[span]["windows"][str(w)][est][key]

    reproduced = None
    if "2025 holdout" in spans and saved is not None:
        reproduced = {}
        for est in ests:
            section = "age_sweep" if est == "ewma_age" else "estimator_sweep"
            checks = []
            for w in windows:
                s = saved_row(section, est, w)
                mine = spans["2025 holdout"]["windows"][str(w)][est]
                checks.append(None if s is None else all(
                    close(mine[k], s[k]) for k in ("own_cut", "leverage_into_worst", "vol_multiplier"))
                    and close(mine["sharpe"], s["sleeve"]["sharpe"]))
            reproduced[est] = None if any(c is None for c in checks) else all(checks)
    v = {"window": window, "setting": label, "windows": windows, "estimators": ests,
         "labels": [r["label"] for r in rows], "weights": [r["weight"] for r in rows],
         "lam": [r["lam"] for r in rows], "half_life_months": [r["half_life_months"] for r in rows],
         "leverage_into": lev, "own_cut": cut, "sleeve_sharpe": sharpe, "hrp_cut": hrp,
         "sleeve_april": [r["row"]["sleeve"]["worst_month_return"] for r in rows],
         "predicted_multiplier_exact": [r["row"]["predicted_multiplier_exact"] for r in rows],
         "vol_multiplier": [r["row"]["vol_multiplier"] for r in rows],
         "k_on_own_estimate": [r["row"]["worst_in_ordinary_months_own_estimate"] for r in rows],
         "sections_23_24_rows_reproduced": reproduced,
         # 1. the ceiling and the second root
         "ceiling": month["ceiling"],
         "ceiling_is_section_23s_60_month_ewma": ceiling_vs_60,
         "flat_rows": [{"label": r["label"], "lam": r["lam"], "half_life_months": r["half_life_months"],
                        "newest_weight": r["newest_weight"],
                        "leverage_into": r["row"]["leverage_into_worst"], "own_cut": r["row"]["own_cut"],
                        "sleeve_sharpe": r["row"]["sleeve"]["sharpe"],
                        "mean_leverage_holdout": r["row"]["sleeve"]["mean_leverage_holdout"],
                        "cap_binds_share": r["row"]["cap_binds_share"]} for r in flat],
         "flat_root_half_life_over_twenty_years": all(r["half_life_months"] > 240 for r in flat),
         # 2. one way along the weight, and the accidental rows given back
         "leverage_falls_with_weight": all(b < a for a, b in zip(lev, lev[1:])),
         "cut_falls_with_weight": all(b < a for a, b in zip(cut, cut[1:])),
         "sharpe_rises_with_weight": all(b > a for a, b in zip(sharpe, sharpe[1:])),
         "newest_row_is_section_23s": same(by_label[f"newest at {window}"]["row"],
                                           saved_row("estimator_sweep", "ewma", window)),
         "age_row_is_section_24s": same(by_label[f"mean-age at {window}"]["row"],
                                        saved_row("age_sweep", "ewma_age", window)),
         "lowest_weight_near_mean_age_at_24": lowest,
         # 3. 2020 keeps the ranking
         "stress": {span: {key: {est: [cell(span, w, est, key) for w in windows] for est in ests}
                          for key in ("leverage_into_worst", "own_cut", "sharpe", "worst_month_return",
                                      "return_after_worst", "mean_leverage", "leverage_range",
                                      "worst_in_ordinary_months_own_estimate", "vol_multiplier",
                                      "predicted_multiplier_exact", "cap_binds_share")}
                    for span in spans},
         "raw": {span: spans[span]["raw"] for span in spans},
         "worst_month": {span: cell(span, windows[0], ests[0], "worst_month_name") for span in spans}}
    if "2020" in spans:
        v.update({
            "ewma_best_and_age_worst_in_2020_at_long_windows": all(
                cell("2020", w, "ewma", "sharpe") > max(cell("2020", w, e, "sharpe") for e in kept if e != "ewma")
                and cell("2020", w, "ewma_age", "sharpe") < min(cell("2020", w, e, "sharpe") for e in kept if e != "ewma_age")
                for w in windows if w in (24, 36)),
            "age_cuts_deepest_in_2020_everywhere": all(
                cell("2020", w, "ewma_age", "own_cut") > max(cell("2020", w, e, "own_cut") for e in kept if e != "ewma_age")
                for w in windows),
            "ewma_cuts_least_in_2020_everywhere": all(
                cell("2020", w, "ewma", "own_cut") < min(cell("2020", w, e, "own_cut") for e in kept if e != "ewma")
                for w in windows),
            "ewma_lowest_into_march_2020_at_36": (cell("2020", 36, "ewma", "leverage_into_worst")
                                                  < min(cell("2020", 36, e, "leverage_into_worst") for e in kept if e != "ewma"))
            if 36 in windows else None})
    if "2022" in spans:
        raw22 = spans["2022"]["raw"]["sharpe"]
        v.update({
            "no_stress_month_in_2022": all(cell("2022", w, e, "worst_in_ordinary_months_own_estimate") < 1
                                           for w in windows for e in ests),
            "cut_under_three_points_in_2022": all(abs(cell("2022", w, e, "own_cut")) < 0.03
                                                  for w in windows for e in ests),
            "window_lowest_in_2022_at_36": (cell("2022", 36, "rms", "mean_leverage")
                                            < min(cell("2022", 36, e, "mean_leverage") for e in ("ewma", "ewma_age")))
            if 36 in windows else None,
            "ewmas_over_window_in_2022_at_36": {e: cell("2022", 36, e, "mean_leverage") / cell("2022", 36, "rms", "mean_leverage")
                                                for e in ("ewma", "ewma_age")} if 36 in windows else None,
            "ewmas_within_tenth_in_2022_at_36": abs(cell("2022", 36, "ewma", "mean_leverage")
                                                    / cell("2022", 36, "ewma_age", "mean_leverage") - 1) < 0.10
            if 36 in windows else None,
            "raw_2022_sharpe": raw22,
            "sharpe_within_0.3_of_raw_in_2022_at_long_windows": all(
                abs(cell("2022", w, e, "sharpe") - raw22) < 0.3 for w in windows if w >= 24 for e in ests),
            "std_leverage_flat_in_2022_at_12": cell("2022", 12, "std", "leverage_range") < 1.3 if 12 in windows else None,
            "rms_leverage_doubles_in_2022_at_12": cell("2022", 12, "rms", "leverage_range") > 2 if 12 in windows else None,
            "std_sharpe_within_tenth_of_raw_in_2022_at_12": abs(cell("2022", 12, "std", "sharpe") - raw22) < 0.1
            if 12 in windows else None})
    return v


def print_month(month: dict, stress: dict, v: dict) -> None:
    print(f"\nSET THE DECAY BY ONE MONTH   lambda solved from the weight on the month {month['lag']} back "
          f"(March 2020 in the April 2025 estimate), {month['setting']}, allocator at {month['lookback']} months")
    print(f"   ceiling: {v['ceiling']['weight']:.3%} at lambda {v['ceiling']['lam']:.4f}; "
          f"the 60-month window gives its oldest month {1 / 60:.3%}")
    if v["sections_23_24_rows_reproduced"] is not None:
        print("   sections 23-24's sleeve rows reproduced on the holdout span: " + ", ".join(
            f"{e} {'yes' if ok else 'NO'}" for e, ok in v["sections_23_24_rows_reproduced"].items()))
    print(f"\n{'row':>18} {'weight':>7} {'lambda':>7} {'t1/2':>6} {'in':>6} {'April':>7} {'cut':>5} {'x':>5} {'k':>4} "
          f"{'Sharpe':>7} {'HRP cut':>8}")
    for i, lab in enumerate(v["labels"]):
        print(f"{lab:>18} {v['weights'][i]:>7.3%} {v['lam'][i]:>7.4f} {v['half_life_months'][i]:>6.1f} "
              f"{v['leverage_into'][i]:>5.1f}x {v['sleeve_april'][i]:>+7.1%} {v['own_cut'][i]:>5.0%} "
              f"{v['vol_multiplier'][i]:>5.2f} {v['k_on_own_estimate'][i]:>4.0f} {v['sleeve_sharpe'][i]:>+7.2f} "
              f"{v['hrp_cut'][i]:>8.0%}")
    for r in v["flat_rows"]:
        print(f"{r['label']:>18} {'':>7} {r['lam']:>7.4f} {r['half_life_months']:>6.0f} {r['leverage_into']:>5.1f}x "
              f"{'':>7} {r['own_cut']:>5.0%} {'':>5} {'':>4} {r['sleeve_sharpe']:>+7.2f}   "
              f"newest month at {r['newest_weight']:.2%}, cap binds {r['cap_binds_share']:.0%} of months")
    for span, st in v["stress"].items():
        raw = v["raw"][span]
        print(f"\n   {span}: {raw['first']} to {raw['last']}, raw Sharpe {raw['sharpe']:+.2f}, "
              f"worst {v['worst_month'][span]} at {raw['worst_month']:+.2%}")
        print(f"{'window':>7} " + " ".join(f"{e + ' in':>8} {'cut':>5} {'k':>4} {'Sh':>6} {'mean':>5} {'rng':>4}"
                                           for e in v["estimators"]))
        for i, w in enumerate(v["windows"]):
            print(f"{w:>5}mo " + " ".join(
                f"{st['leverage_into_worst'][e][i]:>7.1f}x {st['own_cut'][e][i]:>5.0%} "
                f"{st['worst_in_ordinary_months_own_estimate'][e][i]:>4.0f} {st['sharpe'][e][i]:>+6.2f} "
                f"{st['mean_leverage'][e][i]:>5.1f} {st['leverage_range'][e][i]:>4.2f}" for e in v["estimators"]))
    print("\n   the predictions:")
    print(f"   1. ceiling row is section 23's 60-month EWMA: {v['ceiling_is_section_23s_60_month_ewma']}; "
          f"flat root's half-life over twenty years: {v['flat_root_half_life_over_twenty_years']}")
    print(f"   2. leverage falls with the weight: {v['leverage_falls_with_weight']}, cut falls: {v['cut_falls_with_weight']}, "
          f"Sharpe rises: {v['sharpe_rises_with_weight']}; section 23's row given back: {v['newest_row_is_section_23s']}, "
          f"section 24's: {v['age_row_is_section_24s']}; lowest weight near mean-age at 24: {v['lowest_weight_near_mean_age_at_24']}")
    if "2020" in v["stress"]:
        print(f"   3. 2020 keeps the ranking at 24 and 36: {v['ewma_best_and_age_worst_in_2020_at_long_windows']}; "
              f"mean-age cuts deepest everywhere: {v['age_cuts_deepest_in_2020_everywhere']}, newest least: "
              f"{v['ewma_cuts_least_in_2020_everywhere']}, newest lowest into March at 36: {v['ewma_lowest_into_march_2020_at_36']}")
    if "2022" in v["stress"]:
        print(f"   4. no stress month in 2022: {v['no_stress_month_in_2022']}, cut under three points: "
              f"{v['cut_under_three_points_in_2022']}; window lowest at 36: {v['window_lowest_in_2022_at_36']}, EWMAs over it "
              + ", ".join(f"{e} {r:.2f}" for e, r in (v["ewmas_over_window_in_2022_at_36"] or {}).items())
              + f", within a tenth of each other: {v['ewmas_within_tenth_in_2022_at_36']}")
        print(f"   5. raw 2022 Sharpe {v['raw_2022_sharpe']:+.2f}; every row within 0.3 at 24+: "
              f"{v['sharpe_within_0.3_of_raw_in_2022_at_long_windows']}; at 12 the std flat: {v['std_leverage_flat_in_2022_at_12']}, "
              f"the rms doubles: {v['rms_leverage_doubles_in_2022_at_12']}, std within 0.1 of raw: "
              f"{v['std_sharpe_within_tenth_of_raw_in_2022_at_12']}")


# ---------- section 26: three losses in a row, and a level set on the first 36 months ----------

# September, October and November 2008: -1.98%, -1.18%, -1.51%, the only
# stretch on the tape where the month after a loss was another loss. The
# tape starts in January 2007, so a 24-month window's first estimate is for
# January 2009 and only the 6- and 12-month frames were there to see it.
LOSS_RUN_SPAN = ("2008", "2008-01-01", "2008-12-31")
LOSS_RUN = ("2008-09", "2008-10", "2008-11")
LOSS_RUN_WINDOWS = (6, 12)
LOSS_RUN_ORDER = STRESS_ORDER + ("month_steep", "month_flat")
# the months the level may see: the flat root's own seed, and the shipped
# window, so the level is what the flat root's recursion started from
LEVEL_SEED_MONTHS = VOL_WINDOW_MONTHS


def loss_run_estimators(order=LOSS_RUN_ORDER, lag: int = MONTH_LAG, window: int = MONTH_WINDOW) -> dict:
    """The rows of section 26's run: section 25's four estimators, and the
    two decays that put the mean-age EWMA's weight on the month `lag`
    back - the steep root, which is the mean-age EWMA at `window`, and the
    flat root, which is the 315-month half-life. The month-matched decay
    does not depend on the frame's window, which only seeds it, so in 2008
    the steep root is a 12.5-month half-life seeded on six or twelve
    months and not section 24's 6- or 12-month mean-age row."""
    weight = ewma_month_weight(ewma_lambda(window, "age"), lag)
    rows = {"std": ("std", {}), "rms": ("rms", {}), "ewma": ("ewma", {}), "ewma_age": ("ewma_age", {}),
            "month_steep": ("ewma_month", {"lag": lag, "weight": float(weight), "branch": "steep"}),
            "month_flat": ("ewma_month", {"lag": lag, "weight": float(weight), "branch": "flat"})}
    return {name: rows[name] for name in order}


def loss_run_sweep(volcarry: pd.Series, span=LOSS_RUN_SPAN, run=LOSS_RUN, windows=LOSS_RUN_WINDOWS,
                   estimators: dict | None = None, cap: float = KEPT_MEAN[0][2],
                   target: float = KEPT_MEAN[0][1]) -> dict:
    """Section 25 ran the four estimators through 2020 and 2022 and found
    that in both V years no sized sleeve at any window beat the unsized
    one, because the month after the loss was the recovery and the cut is
    a reaction to a month that is over. It closed by naming the stretch
    the cut is built for and had not run: September to November 2008,
    three losses in a row, which only the 6- and 12-month frames reach.
    This runs them, with the four estimators and the two roots of section
    25's month-matched decay, and reads the run month by month: the
    leverage into each loss, the cut after it, what the cuts saved over
    the run against holding September's leverage, and what they gave back
    in December 2008 - +3.65%, the biggest month on the tape - which is
    the month after the run. The sleeve alone, as in section 25: nothing
    else existed in 2008.

    Written before it ran:

    1. The cuts compound. Every estimator but the flat root cuts after
       each of the three losses at both windows, and the leverage it takes
       into December is under 60% of what it took into September.
    2. The mean-age EWMA cuts deepest after September at both windows,
       saves the most over the three losses against holding September's
       leverage, and gives back the most in December - and the net of the
       two is negative for every estimator at both windows, because
       December alone is bigger than the three losses together (+3.65%
       against -4.6%) and the sleeve that cut deepest had the least on
       when it came.
    3. So no estimator beats the unsized sleeve's 2008 Sharpe at either
       window: three years, three V's, no exception. The case the cut is
       built for ends in the same month the other two do, one month
       later.
    4. The flat root is a constant through 2008 at either seed: its
       leverage moves by under 3% across the year (max over min under
       1.03) and its 2008 Sharpe is within 0.02 of the raw.
    """
    estimators = loss_run_estimators() if estimators is None else estimators
    label, start, end = span
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    run_idx = [pd.Period(m, "M").to_timestamp("M") for m in run]
    for a, b in zip(run_idx, run_idx[1:]):
        if (b.to_period("M") - a.to_period("M")).n != 1:
            raise ValueError(f"the run is consecutive months, and {a:%Y-%m} to {b:%Y-%m} is not")
    if not all(full.loc[m] < 0 for m in run_idx):
        raise ValueError("every month of the run is a loss on the raw tape")
    after = full.index[full.index > run_idx[-1]][0]
    months = run_idx + [after]
    raw_span = full.loc[start:end]
    out = {"span": label, "from": start, "to": end, "run": list(run), "after": f"{after:%Y-%m}",
           "cap": cap, "target": target, "windows": {},
           "raw": {**performance(raw_span), "max_drawdown": max_drawdown(raw_span),
                   "months": int(len(raw_span)),
                   "run_sum": float(full.loc[run_idx].sum()),
                   "run_compounded": float((1 + full.loc[run_idx]).prod() - 1),
                   "after_return": float(full.loc[after]),
                   "after_bigger_than_run": bool(full.loc[after] > -full.loc[run_idx].sum()),
                   "after_is_biggest_month_on_tape": bool(full.loc[after] >= full.max()),
                   "run_and_after": performance(full.loc[months])}}
    for window in windows:
        out["windows"][str(window)] = {}
        for name, (est, kwargs) in estimators.items():
            own = frames(volcarry, target=target, volcarry_window=window, estimator=est,
                         estimator_kwargs=kwargs or None)["volcarry"]
            if own.index[0] > run_idx[0]:
                raise ValueError(f"the {window}-month frame starts {own.index[0]:%Y-%m}, after the run")
            leverage = own["leverage"].clip(upper=cap)
            scaled = own["raw"] * leverage
            lev = leverage.loc[months]
            path = []
            for m in months:
                nxt = own.index[own.index > m][0]
                var_in = own.loc[m, "vol"] ** 2 / MONTHS_PER_YEAR
                path.append({"month": f"{m:%Y-%m}", "raw": float(own.loc[m, "raw"]),
                             "leverage_into": float(leverage.loc[m]), "scaled": float(scaled.loc[m]),
                             "in_ordinary_months": float(own.loc[m, "raw"] ** 2 / var_in),
                             "vol_into": float(own.loc[m, "vol"]),
                             "cut_after": float(1 - leverage.loc[nxt] / leverage.loc[m])})
            lev_first, lev_after = float(lev.iloc[0]), float(lev.iloc[-1])
            raw_run, scaled_run = full.loc[run_idx], scaled.loc[run_idx]
            # what the cuts did, in return points, against holding the
            # leverage the sleeve took into the first loss: over the run
            # (a cut saves, since every month is a loss) and in the month
            # after (a cut costs, since that month is a gain). Simple sums,
            # so the two add up to the four-month difference exactly.
            saved = float(scaled_run.sum() - lev_first * raw_run.sum())
            given_back = float((lev_first - lev_after) * full.loc[after])
            span_scaled = scaled.loc[start:end]
            lev_span = leverage.loc[start:end]
            out["windows"][str(window)][name] = {
                "estimator": est, "estimator_kwargs": dict(kwargs),
                "path": path,
                "leverage_into_first": lev_first, "leverage_into_after": lev_after,
                "left_on_into_after": lev_after / lev_first,
                "cuts_after_each_loss": [p["cut_after"] for p in path[:-1]],
                "run_scaled_sum": float(scaled_run.sum()), "run_raw_sum": float(raw_run.sum()),
                "run_scaled_compounded": float((1 + scaled_run).prod() - 1),
                "saved_over_run": saved, "given_back_after": given_back,
                "net_of_cutting": saved - given_back,
                "scaled_after": float(scaled.loc[after]),
                "mean_leverage": float(lev_span.mean()),
                "leverage_range": float(lev_span.max() / lev_span.min()),
                "cap_binds_share": float((own.loc[start:end, "leverage"] > cap).mean()),
                "run_and_after": performance(scaled.loc[months]),
                "max_drawdown": max_drawdown(span_scaled),
                **performance(span_scaled)}
    return out


def honest_level_study(volcarry: pd.Series, seed: int = LEVEL_SEED_MONTHS, lag: int = MONTH_LAG,
                       window: int = MONTH_WINDOW, cap: float = KEPT_MEAN[0][2],
                       target: float = KEPT_MEAN[0][1], holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 25's flat root ran the holdout at 3.0x and was the best
    sleeve in the file, a hundredth under the sleeve unsized, and the
    section said so: 3x is a level read off the whole tape, a choice and
    not an estimate. This scores a level the way sections 21 to 25 set
    one - the 10% target over the sleeve's root mean square, capped at
    10x - on the only months a desk had at the start: the first 36, which
    are the months the flat root's own recursion seeds on. So the honest
    level is the flat root's first estimate held forever, and the flat
    root is that level with a 315-month tilt toward every month since.
    Three levels run forward from January 2010 through the holdout beside
    the sleeve unsized: the first-36 level, the flat root's path, and the
    whole tape's rms, which is what 3x was.

    Written before it ran:

    5. The first 36 months are the noisier ones - they hold September to
       December 2008, and December alone is 3.65% squared - so the level
       they set is at least 10% under the whole tape's.
    6. Sharpe does not see a constant: at the first-36 level the holdout
       Sharpe is the raw +1.29 to the digit, above the flat root's +1.28
       by exactly the tilt, and the comparison between levels is not a
       Sharpe comparison. The flat root's leverage stays within 20% of
       the first-36 level in every month from 2010 to 2025, because a
       315-month half-life has forgotten nothing it seeded on.
    7. What a level decides is the vol it delivers: at the first-36 level
       the realized vol over 2010 to 2025 is under 9% against the 10%
       target, and over the holdout under the flat root's by the same
       ratio as the levels.
    """
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    weight = ewma_month_weight(ewma_lambda(window, "age"), lag)
    flat = vol_targeted(full, ewma_month_vol(full, seed, lag=lag, weight=weight, branch="flat"), target)
    flat_lev = flat["leverage"].clip(upper=cap)
    level_first = level_from_first_months(full, seed, target, cap)
    level_full = level_from_first_months(full, len(full), target, cap)
    since = flat.index[0]
    raw = full.loc[since:]
    levels = {"unsized": pd.Series(1.0, index=raw.index),
              f"first {seed} months": pd.Series(level_first, index=raw.index),
              "flat root": flat_lev.loc[since:],
              "whole tape": pd.Series(level_full, index=raw.index)}
    spans = {"seen": (None, (pd.Timestamp(holdout_from) - pd.offsets.Day(1))),
             "holdout": (holdout_from, None), "all": (None, None)}
    out = {"seed_months": seed, "target": target, "cap": cap, "since": f"{since:%Y-%m}",
           "holdout_from": holdout_from, "lam_flat": float(ewma_lambda(window, "month", lag=lag, weight=weight, branch="flat")),
           "level_first": level_first, "level_full": level_full,
           "level_first_over_full": level_first / level_full,
           "seed_rms": target / level_first, "tape_rms": target / level_full,
           "flat_root_first_leverage": float(flat_lev.iloc[0]), "flat_root_last_leverage": float(flat_lev.iloc[-1]),
           "flat_root_over_first_level": {"min": float((flat_lev / level_first).min()),
                                          "max": float((flat_lev / level_first).max()),
                                          "share_within_twenty_percent": float(
                                              ((flat_lev / level_first - 1).abs() < 0.2).mean())},
           "seed_in_ordinary_months": {},
           "rows": {}}
    # the seed's biggest months against the rest of the tape's mean square:
    # how much of the seed is 2008
    rest = full.iloc[seed:]
    for m in full.iloc[:seed].abs().nlargest(4).index:
        out["seed_in_ordinary_months"][f"{m:%Y-%m}"] = float(full.loc[m] ** 2 / (rest ** 2).mean())
    for name, lev in levels.items():
        scaled = raw * lev
        row = {"spans": {}}
        for span, (a, b) in spans.items():
            part = scaled.loc[a:b]
            lev_part = lev.loc[a:b]
            row["spans"][span] = {**performance(part), "max_drawdown": max_drawdown(part),
                                  "months": int(len(part)), "first": f"{part.index[0]:%Y-%m}",
                                  "last": f"{part.index[-1]:%Y-%m}",
                                  "mean_leverage": float(lev_part.mean()),
                                  "min_leverage": float(lev_part.min()), "max_leverage": float(lev_part.max()),
                                  "vol_over_target": performance(part)["ann_vol"] / target,
                                  "worst_month_name": f"{part.idxmin():%Y-%m}"}
        out["rows"][name] = row
    return out


def loss_run_verdicts(run: dict, level: dict, saved: dict | None = None) -> dict:
    """The seven predictions. `saved` is the results file, if it has
    section 25, so the flat root's holdout row can be checked against
    the one written down."""
    windows = sorted(int(w) for w in run["windows"])
    ests = list(run["windows"][str(windows[0])])
    sizing = [e for e in ests if e != "month_flat"]

    def cell(w, est, key):
        return run["windows"][str(w)][est][key]

    raw_sharpe = run["raw"]["sharpe"]
    seed_label = f"first {level['seed_months']} months"
    rows = level["rows"]
    flat_saved = None
    if saved is not None and "month_verdicts" in saved:
        flat_rows = [r for r in saved["month_verdicts"].get("flat_rows", []) if r["label"].endswith("flat")]
        if flat_rows:
            mine = rows["flat root"]["spans"]["holdout"]
            flat_saved = bool(abs(mine["sharpe"] - flat_rows[0]["sleeve_sharpe"]) < 1e-9
                              and abs(mine["mean_leverage"] - flat_rows[0]["mean_leverage_holdout"]) < 1e-9)
    v = {"windows": windows, "estimators": ests, "run": run["run"], "after": run["after"],
         "raw_2008_sharpe": raw_sharpe,
         "after_bigger_than_run": run["raw"]["after_bigger_than_run"],
         "after_is_biggest_month_on_tape": run["raw"]["after_is_biggest_month_on_tape"],
         "section_25_flat_row_reproduced": flat_saved,
         "table": {w: {e: {k: cell(w, e, k) for k in ("leverage_into_first", "leverage_into_after", "left_on_into_after",
                                                        "cuts_after_each_loss", "saved_over_run", "given_back_after",
                                                        "net_of_cutting", "sharpe", "max_drawdown", "mean_leverage",
                                                        "leverage_range", "run_scaled_sum", "scaled_after")}
                       for e in ests} for w in windows},
         "k_into_each": {w: {e: [p["in_ordinary_months"] for p in cell(w, e, "path")] for e in ests} for w in windows},
         # 1. the cuts compound
         "every_sizing_row_cuts_after_each_loss": all(c > 0 for w in windows for e in sizing
                                                     for c in cell(w, e, "cuts_after_each_loss")),
         "left_on_under_sixty_percent": {e: [cell(w, e, "left_on_into_after") < 0.6 for w in windows] for e in sizing},
         "left_on_under_sixty_percent_everywhere": all(cell(w, e, "left_on_into_after") < 0.6
                                                       for w in windows for e in sizing),
         # 2. the mean-age saves most and gives back most, and nobody nets positive
         "age_cuts_deepest_after_first": [cell(w, "ewma_age", "cuts_after_each_loss")[0]
                                          > max(cell(w, e, "cuts_after_each_loss")[0] for e in sizing if e != "ewma_age")
                                          for w in windows],
         "age_saves_most": [cell(w, "ewma_age", "saved_over_run") > max(cell(w, e, "saved_over_run")
                                                                        for e in sizing if e != "ewma_age") for w in windows],
         "age_gives_back_most": [cell(w, "ewma_age", "given_back_after") > max(cell(w, e, "given_back_after")
                                                                               for e in sizing if e != "ewma_age") for w in windows],
         "saved_positive_everywhere": all(cell(w, e, "saved_over_run") > 0 for w in windows for e in sizing),
         "net_negative_everywhere": all(cell(w, e, "net_of_cutting") < 0 for w in windows for e in sizing),
         # 3. the raw year is still the best year
         "no_sized_row_above_raw_sharpe": all(cell(w, e, "sharpe") < raw_sharpe for w in windows for e in sizing),
         "best_sized_row": max(((w, e, cell(w, e, "sharpe")) for w in windows for e in ests), key=lambda t: t[2]),
         # 4. the flat root is a constant
         "flat_root_range_under_1.03": [cell(w, "month_flat", "leverage_range") < 1.03 for w in windows],
         "flat_root_sharpe_within_0.02_of_raw": [bool(abs(cell(w, "month_flat", "sharpe") - raw_sharpe) < 0.02) for w in windows],
         # 5. the first 36 months set a lower level
         "level_first": level["level_first"], "level_full": level["level_full"],
         "level_first_over_full": level["level_first_over_full"],
         "first_level_at_least_ten_percent_under": bool(level["level_first_over_full"] < 0.9),
         "seed_in_ordinary_months": level["seed_in_ordinary_months"],
         # 6. a constant has the raw Sharpe, and the flat root never leaves the seed
         "holdout_sharpe": {name: r["spans"]["holdout"]["sharpe"] for name, r in rows.items()},
         "all_sharpe": {name: r["spans"]["all"]["sharpe"] for name, r in rows.items()},
         "first_level_holdout_sharpe_is_raw": bool(abs(rows[seed_label]["spans"]["holdout"]["sharpe"]
                                                       - rows["unsized"]["spans"]["holdout"]["sharpe"]) < 1e-9),
         "first_level_above_flat_root_on_holdout": bool(rows[seed_label]["spans"]["holdout"]["sharpe"]
                                                    > rows["flat root"]["spans"]["holdout"]["sharpe"]),
         "flat_root_over_first_level": level["flat_root_over_first_level"],
         "flat_root_within_twenty_percent_of_first_level_always": bool(level["flat_root_over_first_level"]["share_within_twenty_percent"] == 1.0),
         # 7. the vol a level delivers
         "vol_over_target": {name: {span: r["spans"][span]["vol_over_target"] for span in r["spans"]} for name, r in rows.items()},
         "first_level_all_vol_under_nine_percent": bool(rows[seed_label]["spans"]["all"]["ann_vol"] < 0.09),
         "holdout_vol_ratio_first_over_flat": rows[seed_label]["spans"]["holdout"]["ann_vol"] / rows["flat root"]["spans"]["holdout"]["ann_vol"],
         "holdout_vol_ratio_matches_levels": bool(abs(rows[seed_label]["spans"]["holdout"]["ann_vol"] / rows["flat root"]["spans"]["holdout"]["ann_vol"]
                                                      - level["level_first"] / rows["flat root"]["spans"]["holdout"]["mean_leverage"]) < 0.02),
         "max_drawdown": {name: {span: r["spans"][span]["max_drawdown"] for span in r["spans"]} for name, r in rows.items()},
         "ann_return": {name: {span: r["spans"][span]["ann_return"] for span in r["spans"]} for name, r in rows.items()}}
    return v


def print_loss_run(run: dict, level: dict, v: dict) -> None:
    raw = run["raw"]
    print(f"\nTHREE LOSSES IN A ROW   {run['span']}: the sleeve alone at {run['target']:.0%} / {run['cap']:.0f}x through "
          f"{', '.join(run['run'])} and the month after, {run['after']} at {raw['after_return']:+.2%}; "
          f"raw {run['span']} Sharpe {raw['sharpe']:+.2f}, the run {raw['run_sum']:+.2%} summed")
    if v["section_25_flat_row_reproduced"] is not None:
        print(f"   section 25's flat root row reproduced on the holdout: {'yes' if v['section_25_flat_row_reproduced'] else 'NO'}")
    for w in v["windows"]:
        print(f"\n   {w}-month frame: leverage into each month and the cut after it; what the cuts saved over the "
              "run and gave back in December; the year's Sharpe")
        print(f"{'row':>12} " + " ".join(f"{m:>7} {'cut':>4}" for m in run["run"] + [run["after"]])
              + f" {'saved':>7} {'back':>7} {'net':>7} {'Sharpe':>7} {'maxDD':>7} {'rng':>5}")
        for e in v["estimators"]:
            r = run["windows"][str(w)][e]
            print(f"{e:>12} " + " ".join(f"{p['leverage_into']:>6.1f}x {p['cut_after']:>4.0%}" for p in r["path"])
                  + f" {r['saved_over_run']:>+7.1%} {r['given_back_after']:>+7.1%} {r['net_of_cutting']:>+7.1%} "
                  f"{r['sharpe']:>+7.2f} {r['max_drawdown']:>7.1%} {r['leverage_range']:>5.2f}")
    print(f"\nTHE LEVEL SET ON THE FIRST {level['seed_months']} MONTHS   {level['target']:.0%} over the rms of "
          f"{level['since']}'s seed: {level['level_first']:.2f}x; the whole tape's: {level['level_full']:.2f}x; "
          f"the flat root ran {level['flat_root_first_leverage']:.2f}x to {level['flat_root_last_leverage']:.2f}x")
    print("   the seed's biggest months in ordinary months of the rest of the tape: "
          + ", ".join(f"{m} {k:.0f}" for m, k in level["seed_in_ordinary_months"].items()))
    for span in ("seen", "holdout", "all"):
        first = next(iter(level["rows"].values()))["spans"][span]
        print(f"\n   {span}: {first['first']} to {first['last']}, {first['months']} months")
        print(f"{'row':>16} {'ann ret':>8} {'vol':>7} {'vol/tgt':>8} {'Sharpe':>7} {'worst':>7} {'maxDD':>7} {'lev':>12}")
        for name, r in level["rows"].items():
            s = r["spans"][span]
            print(f"{name:>16} {s['ann_return']:>+8.1%} {s['ann_vol']:>7.1%} {s['vol_over_target']:>8.2f} "
                  f"{s['sharpe']:>+7.2f} {s['worst_month']:>+7.1%} {s['max_drawdown']:>7.1%} "
                  f"{s['min_leverage']:>4.2f}-{s['max_leverage']:<4.2f}x")
    print("\n   the predictions:")
    print(f"   1. every sizing row cuts after each loss: {v['every_sizing_row_cuts_after_each_loss']}; into December "
          f"under 60% of September at every row and window: {v['left_on_under_sixty_percent_everywhere']}")
    print(f"   2. mean-age cuts deepest after September: {v['age_cuts_deepest_after_first']}, saves most: {v['age_saves_most']}, "
          f"gives back most: {v['age_gives_back_most']}; saved > 0 everywhere: {v['saved_positive_everywhere']}, "
          f"net < 0 everywhere: {v['net_negative_everywhere']}")
    best = v["best_sized_row"]
    print(f"   3. no sized row above the raw {v['raw_2008_sharpe']:+.2f}: {v['no_sized_row_above_raw_sharpe']} "
          f"(best {best[1]} at {best[0]}mo, {best[2]:+.2f})")
    print(f"   4. flat root range under 1.03: {v['flat_root_range_under_1.03']}, Sharpe within 0.02 of raw: "
          f"{v['flat_root_sharpe_within_0.02_of_raw']}")
    print(f"   5. first-{level['seed_months']} level {v['level_first']:.2f}x over the whole tape's {v['level_full']:.2f}x is "
          f"{v['level_first_over_full']:.2f}; at least 10% under: {v['first_level_at_least_ten_percent_under']}")
    print(f"   6. first-level holdout Sharpe is the raw to the digit: {v['first_level_holdout_sharpe_is_raw']}, above the flat "
          f"root's: {v['first_level_above_flat_root_on_holdout']}; flat root within 20% of the level in every month: "
          f"{v['flat_root_within_twenty_percent_of_first_level_always']} "
          f"({v['flat_root_over_first_level']['min']:.2f} to {v['flat_root_over_first_level']['max']:.2f})")
    print(f"   7. first-level vol since {level['since']} under 9%: {v['first_level_all_vol_under_nine_percent']} "
          f"({v['vol_over_target']['first %d months' % level['seed_months']]['all']:.2f} of target); holdout vol over the "
          f"flat root's {v['holdout_vol_ratio_first_over_flat']:.2f}, the levels' ratio: {v['holdout_vol_ratio_matches_levels']}")


# ---------- section 27: a cut that waits for the second loss, and three sleeves at their own levels ----------

# the gate lets a cut through only after this many losses in a row
SECOND_LOSS = 2
# 2008 read month by month as section 26 did, then 2020, 2022 and the
# holdout read the way section 25 did, all at the two frames that reach 2008
SECOND_LOSS_SPANS = (LOSS_RUN_SPAN,) + STRESS_SPANS
SECOND_LOSS_WINDOWS = LOSS_RUN_WINDOWS


def gate_on_tape(volcarry: pd.Series, losses: int = SECOND_LOSS) -> dict:
    """How often the tape has `losses` losses in a row, and what the month
    after them was: the gate is the same for every estimator, so this is
    read once, on the whole tape from its third month."""
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    loss = (full < 0).to_numpy()
    opened = np.array([loss[i - losses:i].all() for i in range(losses, len(full))])
    seen = full.iloc[losses:]
    into = seen[opened]
    return {"losses": losses, "months_seen": int(len(seen)), "opens": int(opened.sum()),
            "share_open": float(opened.mean()),
            "open_months": [f"{t:%Y-%m}" for t in into.index],
            "into_returns": [float(v) for v in into],
            "loss_share_after": float((into < 0).mean()) if len(into) else None,
            "base_loss_share": float((seen < 0).mean()),
            "mean_after": float(into.mean()) if len(into) else None, "mean_month": float(seen.mean()),
            "losses_after": [f"{t:%Y-%m}" for t, v in into.items() if v < 0]}


def _read_span(own: pd.DataFrame, leverage: pd.Series, start, end) -> dict:
    """A span read the way stress_sweep reads one, on a leverage handed in."""
    scaled = (own["raw"] * leverage).loc[start:end]
    raw = own["raw"].loc[start:end]
    worst = raw.idxmin()
    after = raw.index[raw.index > worst]
    lev_in = float(leverage.loc[worst])
    lev_after = float(leverage.loc[after[0]]) if len(after) else None
    lev_span = leverage.loc[start:end]
    return {"worst_month_name": f"{worst:%Y-%m}", "raw_worst_month_return": float(raw.loc[worst]),
            "leverage_into_worst": lev_in, "leverage_after_worst": lev_after,
            "own_cut": None if lev_after is None else float(1 - lev_after / lev_in),
            "worst_month_return": float(scaled.loc[worst]),
            "return_after_worst": float((1 + scaled.loc[after]).prod() - 1),
            "mean_leverage": float(lev_span.mean()),
            "leverage_range": float(lev_span.max() / lev_span.min()),
            "max_drawdown": max_drawdown(scaled), **performance(scaled)}


def _read_run(own: pd.DataFrame, leverage: pd.Series, run_idx: list, after) -> dict:
    """A run of losses and the month after, read the way loss_run_sweep
    reads it: leverage into each month, the cut after it, what the cuts
    saved over the run against holding the first month's leverage, and
    what they gave back in the month after."""
    months = run_idx + [after]
    scaled = own["raw"] * leverage
    path = []
    for m in months:
        nxt = own.index[own.index > m][0]
        path.append({"month": f"{m:%Y-%m}", "raw": float(own.loc[m, "raw"]),
                     "leverage_into": float(leverage.loc[m]), "scaled": float(scaled.loc[m]),
                     "cut_after": float(1 - leverage.loc[nxt] / leverage.loc[m])})
    lev_first, lev_after = float(leverage.loc[months[0]]), float(leverage.loc[after])
    raw_run, scaled_run = own.loc[run_idx, "raw"], scaled.loc[run_idx]
    saved = float(scaled_run.sum() - lev_first * raw_run.sum())
    given_back = float((lev_first - lev_after) * own.loc[after, "raw"])
    return {"path": path, "leverage_into_first": lev_first, "leverage_into_after": lev_after,
            "leverage_into_each": [p["leverage_into"] for p in path],
            "cuts_after_each_loss": [p["cut_after"] for p in path[:-1]],
            "run_scaled_sum": float(scaled_run.sum()), "saved_over_run": saved,
            "given_back_after": given_back, "net_of_cutting": saved - given_back,
            "scaled_after": float(scaled.loc[after])}


def second_loss_sweep(volcarry: pd.Series, spans=SECOND_LOSS_SPANS, run=LOSS_RUN,
                      windows=SECOND_LOSS_WINDOWS, estimators: dict | None = None,
                      losses: int = SECOND_LOSS, cap: float = KEPT_MEAN[0][2],
                      target: float = KEPT_MEAN[0][1]) -> dict:
    """Section 26 found the cut never saves the month that causes it - the
    first loss sets the estimate and the cut is made before the second
    loss arrives - and closed on the rule none of these sections had run:
    a cut that waits for the second loss, "which in 2008 would have saved
    November and cost December, and in 2025 and 2020 would have cut
    nothing." This runs it. The rule is wait_for_second_loss: every
    estimator's leverage as before, but a cut only passes when the two
    months before it were both losses on the raw tape, and is otherwise
    refused and last month's leverage held; a re-lever always passes. The
    gate is on the sign of the month, so it is one gate for all six rows
    of section 26, and the gated arm of each row sits beside the sized
    one. The 6- and 12-month frames, as in section 26, through 2008 read
    month by month, and 2020, 2022 and the holdout read the way section
    25 read them. The sleeve alone throughout.

    Written before it ran:

    1. In 2008 the gate refuses the cut after September on every row at
       both frames - October is taken at September's leverage, the cut
       after September is zero to the digit - and lets the cut into
       November through, so the leverage into November and December is
       the ungated row's to the digit. What it saves is the November leg
       alone, positive and under the ungated row's at every cell, and the
       net of cutting is more negative than the ungated row's at every
       cell: section 26's "saves November and costs December" holds, and
       waiting is worse than not waiting by what October would have
       saved.
    2. So no gated row beats the raw 2008 Sharpe of +0.35 at either
       frame, and every gated row is below its own ungated row, the
       sample std at 6 months included, because the gate's October is the
       ungated row's October with the cut put back.
    3. Section 26's sentence, taken at its word: the gate does not open
       after March 2020 or April 2025, each a loss after a gain, so the
       cut after each is refused on every row at both frames, the sleeve
       runs the recovery at the leverage it took into the loss, and its
       Sharpe over the span is within 0.10 of the raw - +0.98 in 2020,
       +1.29 on the holdout - and above the ungated row's at every cell.
    4. Two losses in a row are rare on a tape with an 80% hit rate: the
       gate opens into fewer than 10% of the months it can see, and the
       month it opens into is a loss in no more than a third of them, so
       the gate is a sign and not a forecast. 2022 has no two losses in a
       row, so the gated row's 2022 is the ungated's with every cut
       refused - mean leverage at or above the ungated's at every cell
       and a Sharpe within 0.10 of the raw +1.09.
    """
    estimators = loss_run_estimators() if estimators is None else estimators
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    run_idx = [pd.Period(m, "M").to_timestamp("M") for m in run]
    after = full.index[full.index > run_idx[-1]][0]
    run_label = spans[0][0]
    if not all(m in full.loc[spans[0][1]:spans[0][2]].index for m in run_idx):
        raise ValueError(f"the run {run} is read inside the first span, {run_label}")
    out = {"losses": losses, "cap": cap, "target": target, "run": list(run), "after": f"{after:%Y-%m}",
           "run_span": run_label, "gate": gate_on_tape(full, losses), "spans": {}}
    for label, start, end in spans:
        start = HOLDOUT_FROM if start is None else start
        raw_span = full.loc[start:end]
        out["spans"][label] = {"from": start, "to": end,
                               "raw": {**performance(raw_span), "max_drawdown": max_drawdown(raw_span),
                                       "months": int(len(raw_span)), "first": f"{raw_span.index[0]:%Y-%m}",
                                       "last": f"{raw_span.index[-1]:%Y-%m}",
                                       "worst_month_name": f"{raw_span.idxmin():%Y-%m}"},
                               "windows": {str(w): {} for w in windows}}
    for window in windows:
        for name, (est, kwargs) in estimators.items():
            own = frames(volcarry, target=target, volcarry_window=window, estimator=est,
                         estimator_kwargs=kwargs or None)["volcarry"]
            if own.index[0] > run_idx[0]:
                raise ValueError(f"the {window}-month frame starts {own.index[0]:%Y-%m}, after the run")
            sized = own["leverage"].clip(upper=cap)
            gate = wait_for_second_loss(full, sized, losses)
            arms = {"sized": sized, "gated": gate["leverage"]}
            for label, start, end in spans:
                start = HOLDOUT_FROM if start is None else start
                cell = {"estimator": est, "estimator_kwargs": dict(kwargs)}
                for arm, lev in arms.items():
                    cell[arm] = _read_span(own, lev, start, end)
                    if label == run_label:
                        cell[arm].update(_read_run(own, lev, run_idx, after))
                if label == run_label:
                    # how much higher the gate went into the first loss than
                    # the estimator did (the refused cuts before the run), and
                    # what taking the second loss at the first loss's leverage
                    # cost against the estimator's own cut
                    s_path, g_path = cell["sized"]["leverage_into_each"], cell["gated"]["leverage_into_each"]
                    cell["gated_over_sized_into_first"] = g_path[0] / s_path[0]
                    cell["second_loss_at_held_leverage_cost"] = float((g_path[1] - s_path[1]) * own.loc[run_idx[1], "raw"])
                g = gate.loc[start:end]
                cell["gate_opens"] = int(g["open"].sum())
                cell["cuts_refused"] = int(g["refused"].sum())
                cell["months_held_above_estimator"] = int((g["leverage"] > sized.loc[start:end] * (1 + 1e-12)).sum())
                cell["gated_over_sized_mean_leverage"] = cell["gated"]["mean_leverage"] / cell["sized"]["mean_leverage"]
                cell["cut_after_worst_refused"] = bool(cell["gated"]["leverage_after_worst"] is not None
                                                       and abs(cell["gated"]["leverage_after_worst"]
                                                               - cell["gated"]["leverage_into_worst"]) < 1e-12)
                out["spans"][label]["windows"][str(window)][name] = cell
                # the gate is the same for every row, so the months it opened
                # into are written once per span
                out["spans"][label]["gate_open_months"] = [f"{t:%Y-%m}" for t in g.index[g["open"]]]
    return out


def levels_book_study(volcarry: pd.Series, seed: int = LEVEL_SEED_MONTHS, target: float = KEPT_MEAN[0][1],
                      cap: float = KEPT_MEAN[0][2], holdout_from: str = HOLDOUT_FROM,
                      shipped_cap: float = LEVERAGE_CAP, window: int = VOL_WINDOW_MONTHS,
                      beta_window: int = BETA_WINDOW_MONTHS) -> dict:
    """Section 26 set the vol sleeve's level on the rms of its first 36
    months, 2.67x, and found it delivered half the target; it put half the
    shortfall on December 2008 and half on the estimator - the level is
    set on the rms and the vol it delivers is the std - and closed on two
    things: the same level set on the std, and what 1/N does on three
    sleeves each at a level set on its own first 36 months. This runs
    both. The vol sleeve's std level runs beside the rms level from
    January 2010 as section 26's table did; then every sleeve the
    allocator holds - the pairs book from February 2021, the hedged
    momentum sleeve from February 2017, the vol sleeve from January 2007
    - gets a level from its own first `seed` months, rms and std, and the
    1/N book at those levels is scored from the first month all three
    levels exist and on the holdout, by the numbers that see a level: vol
    and drawdown. Beside it: the sleeves unsized, and section 19's book,
    the shipped sizing (trailing std, the sleeve's daily vol for the pairs
    book) at its 5x cap and at this section's 10x.

    Written before it ran:

    5. The seed's sample std is within 5% of its rms - the seed holds 2008
       and its Sharpe is under 1, so its mean is under a tenth of its mean
       square - so the std-set level is 2.67x to 2.80x, delivers under
       0.55 of the target on the seen span, and its drawdown is within
       half a point of the rms level's -9.6%. Section 26's "would deliver
       more of it" is true by under half a point of vol: the shortfall is
       the seed, not the estimator.
    6. The momentum sleeve's level is under 1x - section 24 runs it at
       0.55x on a 36-month std - and the pairs book's asks for more than
       the 10x cap, so its row is the cap. Both sleeves' std levels are
       within 5% of their rms levels, a Sharpe-0.3 sleeve keeping s^2/12
       of its mean square in its mean. The 1/N book at the rms levels
       delivers under 7% on the holdout, under the vol sleeve alone at its
       level (7.8%), and the std-level book is within half a point of it.
    7. Against section 19's book on the holdout: the levels book's Sharpe
       is below the shipped 1/N's +1.34, because the shipped book held the
       vol sleeve at its 5x cap in every holdout month and the levels book
       holds it at 2.67x, and the vol sleeve was the only one of the three
       above a Sharpe of 0.4; its drawdown is within a point of the
       shipped book's and its vol within a point and a half of the shipped
       6.0%.
    """
    market = market_monthly()
    xsmom = beta_hedged(xsmom_monthly(), market, beta_window)["hedged"].rename("xsmom")
    statarb = statarb_monthly()
    statarb.index = statarb.index.to_period("M").to_timestamp("M")
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    raws = {"statarb": statarb, "volcarry": full, "xsmom": xsmom}
    sleeves = {}
    for name, r in raws.items():
        head = r.iloc[:seed]
        sleeves[name] = {"first": f"{r.index[0]:%Y-%m}", "seed_first": f"{head.index[0]:%Y-%m}",
                         "seed_last": f"{head.index[-1]:%Y-%m}", "level_from": f"{r.index[seed]:%Y-%m}",
                         "seed_rms": float(np.sqrt((head ** 2).mean()) * np.sqrt(MONTHS_PER_YEAR)),
                         "seed_std": float(head.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR)),
                         "seed_mean_share_of_mean_square": float(head.mean() ** 2 / (head ** 2).mean()),
                         "seed_sharpe": performance(head)["sharpe"],
                         "rms_level_asked": level_from_first_months(r, seed, target),
                         "rms_level": level_from_first_months(r, seed, target, cap),
                         "std_level_asked": level_from_first_months_std(r, seed, target),
                         "std_level": level_from_first_months_std(r, seed, target, cap)}
        sleeves[name]["cap_binds"] = bool(sleeves[name]["rms_level_asked"] > cap)
        sleeves[name]["std_over_rms_level"] = sleeves[name]["std_level"] / sleeves[name]["rms_level"]
    since = max(r.index[seed] for r in raws.values())
    shipped = frames(volcarry, target=target, window=window, beta_window=beta_window)
    raw_panel = pd.DataFrame(raws).dropna()
    books = {"unsized": raw_panel,
             f"shipped sizing at {shipped_cap:g}x": capped_panel(shipped, shipped_cap),
             f"shipped sizing at {cap:g}x": capped_panel(shipped, cap),
             f"first {seed} rms levels": raw_panel * pd.Series({n: s["rms_level"] for n, s in sleeves.items()}),
             f"first {seed} std levels": raw_panel * pd.Series({n: s["std_level"] for n, s in sleeves.items()})}
    spans = {"since levels": (since, None), "holdout": (holdout_from, None)}
    out = {"seed_months": seed, "target": target, "cap": cap, "shipped_cap": shipped_cap,
           "since": f"{since:%Y-%m}", "holdout_from": holdout_from, "sleeves": sleeves,
           "books": {}, "vol_sleeve_levels": {}}
    for name, panel in books.items():
        ew = panel.mean(axis=1)
        row = {"spans": {}}
        for span, (a, b) in spans.items():
            part = ew.loc[a:b]
            row["spans"][span] = {**performance(part), "max_drawdown": max_drawdown(part),
                                  "months": int(len(part)), "first": f"{part.index[0]:%Y-%m}",
                                  "last": f"{part.index[-1]:%Y-%m}",
                                  "vol_over_target": performance(part)["ann_vol"] / target,
                                  "worst_month_name": f"{part.idxmin():%Y-%m}",
                                  "sleeves": {c: {**performance(panel.loc[a:b, c]),
                                                  "max_drawdown": max_drawdown(panel.loc[a:b, c])}
                                              for c in panel.columns}}
        out["books"][name] = row
    # the vol sleeve alone at both levels, on section 26's three spans
    v_since = full.index[seed]
    raw = full.loc[v_since:]
    v_spans = {"seen": (None, pd.Timestamp(holdout_from) - pd.offsets.Day(1)),
               "holdout": (holdout_from, None), "all": (None, None)}
    for name, lev in (("unsized", 1.0), (f"first {seed} rms", sleeves["volcarry"]["rms_level"]),
                      (f"first {seed} std", sleeves["volcarry"]["std_level"])):
        scaled = raw * lev
        out["vol_sleeve_levels"][name] = {"level": lev, "spans": {}}
        for span, (a, b) in v_spans.items():
            part = scaled.loc[a:b]
            out["vol_sleeve_levels"][name]["spans"][span] = {
                **performance(part), "max_drawdown": max_drawdown(part), "months": int(len(part)),
                "first": f"{part.index[0]:%Y-%m}", "last": f"{part.index[-1]:%Y-%m}",
                "vol_over_target": performance(part)["ann_vol"] / target}
    return out


def second_loss_verdicts(sweep: dict, book: dict, saved: dict | None = None) -> dict:
    """The seven predictions. `saved` is the results file, if it has
    sections 19 and 26, so the ungated 2008 rows, the shipped book's
    holdout and the rms level can be checked against the ones written
    down."""
    spans = sweep["spans"]
    run_label = sweep["run_span"]
    windows = sorted(int(w) for w in spans[run_label]["windows"])
    ests = list(spans[run_label]["windows"][str(windows[0])])
    sizing = [e for e in ests if e != "month_flat"]

    def cell(span, w, est):
        return spans[span]["windows"][str(w)][est]

    def close(a, b, tol=1e-9):
        return a is not None and b is not None and abs(a - b) < tol

    raw08 = spans[run_label]["raw"]["sharpe"]
    seed = book["seed_months"]
    sleeves = book["sleeves"]
    books = book["books"]
    shipped_name = f"shipped sizing at {book['shipped_cap']:g}x"
    rms_name, std_name = f"first {seed} rms levels", f"first {seed} std levels"
    vol_rows = book["vol_sleeve_levels"]
    # what the file already has, given back
    reproduced = None
    if saved is not None:
        checks = {}
        if "loss_run_sweep" in saved:
            checks["section_26_2008_rows"] = all(
                close(cell(run_label, w, e)["sized"][k], saved["loss_run_sweep"]["windows"][str(w)][e][k])
                for w in windows for e in ests
                for k in ("leverage_into_first", "saved_over_run", "given_back_after", "net_of_cutting", "sharpe"))
        if "lookbacks" in saved:
            lb = saved["lookbacks"][next(iter(saved["lookbacks"]))]["holdout"]["schemes"]["equal weight"]
            checks["section_19_equal_weight_holdout"] = close(books[shipped_name]["spans"]["holdout"]["sharpe"], lb["sharpe"]) \
                and close(books[shipped_name]["spans"]["holdout"]["ann_vol"], lb["ann_vol"])
        if "honest_level" in saved:
            checks["section_26_level"] = close(sleeves["volcarry"]["rms_level"], saved["honest_level"]["level_first"])
        reproduced = checks or None
    gate = sweep["gate"]
    v = {"windows": windows, "estimators": ests, "losses": sweep["losses"], "run": sweep["run"], "after": sweep["after"],
         "reproduced": reproduced,
         "raw": {span: spans[span]["raw"] for span in spans},
         "sharpe": {span: {w: {e: {arm: cell(span, w, e)[arm]["sharpe"] for arm in ("sized", "gated")}
                               for e in ests} for w in windows} for span in spans},
         "run_table": {w: {e: {arm: {k: cell(run_label, w, e)[arm][k] for k in
                                     ("leverage_into_each", "cuts_after_each_loss", "saved_over_run",
                                      "given_back_after", "net_of_cutting", "sharpe", "max_drawdown")}
                               for arm in ("sized", "gated")} for e in ests} for w in windows},
         "gate_opens": {span: {w: {e: cell(span, w, e)["gate_opens"] for e in ests} for w in windows} for span in spans},
         "gate_open_months": {span: spans[span]["gate_open_months"] for span in spans},
         "cuts_refused": {span: {w: {e: cell(span, w, e)["cuts_refused"] for e in ests} for w in windows} for span in spans},
         "months_held_above_estimator": {span: {w: {e: cell(span, w, e)["months_held_above_estimator"] for e in ests}
                                               for w in windows} for span in spans},
         "gated_over_sized_into_first": {w: {e: cell(run_label, w, e)["gated_over_sized_into_first"] for e in ests} for w in windows},
         "second_loss_at_held_leverage_cost": {w: {e: cell(run_label, w, e)["second_loss_at_held_leverage_cost"] for e in ests}
                                               for w in windows},
         # 1. 2008: October at September's leverage, then the ungated row's November and December
         "cut_after_first_loss_is_zero": all(abs(cell(run_label, w, e)["gated"]["cuts_after_each_loss"][0]) < 1e-12
                                             for w in windows for e in ests),
         "november_and_december_are_the_ungated_rows": all(
             close(cell(run_label, w, e)["gated"]["leverage_into_each"][i], cell(run_label, w, e)["sized"]["leverage_into_each"][i])
             for w in windows for e in ests for i in (2, 3)),
         "gated_saves_less_everywhere": all(cell(run_label, w, e)["gated"]["saved_over_run"]
                                            < cell(run_label, w, e)["sized"]["saved_over_run"] for w in windows for e in sizing),
         "gated_saved_positive_everywhere": all(cell(run_label, w, e)["gated"]["saved_over_run"] > 0 for w in windows for e in sizing),
         "gated_net_below_ungated_everywhere": all(cell(run_label, w, e)["gated"]["net_of_cutting"]
                                                   < cell(run_label, w, e)["sized"]["net_of_cutting"] for w in windows for e in sizing),
         "gated_net_negative_everywhere": all(cell(run_label, w, e)["gated"]["net_of_cutting"] < 0 for w in windows for e in sizing),
         # 2. the raw year is still the best year
         "raw_2008_sharpe": raw08,
         "no_gated_row_above_raw_2008": all(cell(run_label, w, e)["gated"]["sharpe"] < raw08 for w in windows for e in sizing),
         "gated_below_sized_2008_everywhere": all(cell(run_label, w, e)["gated"]["sharpe"] < cell(run_label, w, e)["sized"]["sharpe"]
                                                  for w in windows for e in sizing),
         "best_gated_2008": max(((w, e, cell(run_label, w, e)["gated"]["sharpe"]) for w in windows for e in sizing), key=lambda t: t[2]),
         # 4. how often the gate opens
         "gate_opens_share": gate["share_open"], "gate_opens_count": gate["opens"], "gate_months_seen": gate["months_seen"],
         "gate_opens_under_ten_percent": bool(gate["share_open"] < 0.10),
         "loss_share_after_open": gate["loss_share_after"], "base_loss_share": gate["base_loss_share"],
         "loss_share_after_open_at_most_a_third": bool(gate["loss_share_after"] is not None and gate["loss_share_after"] <= 1 / 3),
         "losses_after_open": gate["losses_after"], "mean_after_open": gate["mean_after"], "mean_month": gate["mean_month"],
         # 5. the std level on the vol sleeve
         "vol_sleeve_std_over_rms_level": sleeves["volcarry"]["std_over_rms_level"],
         "vol_sleeve_std_level_within_five_percent_above": bool(1.0 <= sleeves["volcarry"]["std_over_rms_level"] <= 1.05),
         "vol_sleeve_seed_mean_share": sleeves["volcarry"]["seed_mean_share_of_mean_square"],
         "vol_sleeve_seed_sharpe": sleeves["volcarry"]["seed_sharpe"],
         "vol_sleeve_levels": {name: {"level": r["level"],
                                      **{span: {k: r["spans"][span][k] for k in ("ann_vol", "vol_over_target", "max_drawdown", "sharpe", "ann_return")}
                                         for span in r["spans"]}} for name, r in vol_rows.items()},
         "std_level_seen_vol_under_0.55": bool(vol_rows[f"first {seed} std"]["spans"]["seen"]["vol_over_target"] < 0.55),
         "std_level_drawdown_within_half_point": bool(abs(vol_rows[f"first {seed} std"]["spans"]["seen"]["max_drawdown"]
                                                          - vol_rows[f"first {seed} rms"]["spans"]["seen"]["max_drawdown"]) < 0.005),
         "std_level_vol_gain_seen": vol_rows[f"first {seed} std"]["spans"]["seen"]["ann_vol"] - vol_rows[f"first {seed} rms"]["spans"]["seen"]["ann_vol"],
         # 6. the three levels and the 1/N book
         "levels": {n: {k: s[k] for k in ("first", "seed_first", "seed_last", "level_from", "seed_rms", "seed_std", "seed_sharpe",
                                          "seed_mean_share_of_mean_square", "rms_level_asked", "rms_level", "std_level_asked",
                                          "std_level", "cap_binds", "std_over_rms_level")} for n, s in sleeves.items()},
         "momentum_level_under_one": bool(sleeves["xsmom"]["rms_level"] < 1.0),
         "pairs_level_is_the_cap": sleeves["statarb"]["cap_binds"],
         "std_levels_within_five_percent": {n: bool(abs(s["std_over_rms_level"] - 1) < 0.05) for n, s in sleeves.items()},
         "books": {name: {span: {k: r["spans"][span][k] for k in ("ann_return", "ann_vol", "vol_over_target", "sharpe",
                                                                  "max_drawdown", "worst_month", "worst_month_name", "months")}
                          for span in r["spans"]} for name, r in books.items()},
         "book_sleeve_vol": {name: {span: {c: r["spans"][span]["sleeves"][c]["ann_vol"] for c in r["spans"][span]["sleeves"]}
                                    for span in r["spans"]} for name, r in books.items()},
         "rms_book_holdout_vol_under_seven": bool(books[rms_name]["spans"]["holdout"]["ann_vol"] < 0.07),
         "rms_book_holdout_vol_under_vol_sleeve_at_level": bool(books[rms_name]["spans"]["holdout"]["ann_vol"]
                                                               < vol_rows[f"first {seed} rms"]["spans"]["holdout"]["ann_vol"]),
         "std_book_within_half_point_of_rms_book": bool(abs(books[std_name]["spans"]["holdout"]["ann_vol"]
                                                            - books[rms_name]["spans"]["holdout"]["ann_vol"]) < 0.005),
         # 7. against the shipped book
         "rms_book_sharpe_below_shipped": bool(books[rms_name]["spans"]["holdout"]["sharpe"] < books[shipped_name]["spans"]["holdout"]["sharpe"]),
         "rms_book_drawdown_within_a_point_of_shipped": bool(abs(books[rms_name]["spans"]["holdout"]["max_drawdown"]
                                                                 - books[shipped_name]["spans"]["holdout"]["max_drawdown"]) < 0.01),
         "rms_book_vol_within_point_and_half_of_shipped": bool(abs(books[rms_name]["spans"]["holdout"]["ann_vol"]
                                                                   - books[shipped_name]["spans"]["holdout"]["ann_vol"]) < 0.015)}
    # 3. section 26's sentence for 2020 and the holdout, and 4's second half for 2022
    for span in spans:
        if span == run_label:
            continue
        raw_s = spans[span]["raw"]["sharpe"]
        key = span.replace(" ", "_")
        v[f"{key}_cut_after_worst_refused_everywhere"] = all(cell(span, w, e)["cut_after_worst_refused"] for w in windows for e in ests)
        v[f"{key}_gate_never_opens"] = all(cell(span, w, e)["gate_opens"] == 0 for w in windows for e in ests)
        v[f"{key}_gated_within_tenth_of_raw_everywhere"] = all(abs(cell(span, w, e)["gated"]["sharpe"] - raw_s) < 0.10
                                                               for w in windows for e in sizing)
        v[f"{key}_gated_above_sized_everywhere"] = all(cell(span, w, e)["gated"]["sharpe"] > cell(span, w, e)["sized"]["sharpe"]
                                                       for w in windows for e in sizing)
        v[f"{key}_gated_mean_leverage_at_or_above_sized_everywhere"] = all(
            cell(span, w, e)["gated_over_sized_mean_leverage"] >= 1 - 1e-12 for w in windows for e in ests)
    return v


def print_second_loss(sweep: dict, book: dict, v: dict) -> None:
    run_label = sweep["run_span"]
    print(f"\nA CUT THAT WAITS FOR THE SECOND LOSS   the sleeve alone at {sweep['target']:.0%} / {sweep['cap']:.0f}x; a cut passes "
          f"only after {sweep['losses']} losses in a row on the raw tape, a re-lever always passes")
    g = sweep["gate"]
    print(f"   the gate on the tape: open into {g['opens']} of {g['months_seen']} months ({g['share_open']:.1%}); the month it "
          f"opened into was a loss {g['loss_share_after']:.0%} of the time against {g['base_loss_share']:.0%} for any month; "
          f"mean {g['mean_after']:+.2%} against {g['mean_month']:+.2%}")
    print("   open into: " + ", ".join(f"{m} {r:+.2%}" for m, r in zip(g["open_months"], g["into_returns"])))
    if v["reproduced"] is not None:
        print("   given back from the file: " + ", ".join(f"{k} {'yes' if ok else 'NO'}" for k, ok in v["reproduced"].items()))
    for w in v["windows"]:
        raw = v["raw"][run_label]
        print(f"\n   {run_label} at the {w}-month frame, raw Sharpe {raw['sharpe']:+.2f}: leverage into each month, the cut after it, "
              "what the cuts saved and gave back; sized then gated")
        print(f"{'row':>12} {'arm':>6} " + " ".join(f"{m:>7} {'cut':>4}" for m in sweep["run"] + [sweep["after"]])
              + f" {'saved':>7} {'back':>7} {'net':>7} {'Sharpe':>7} {'maxDD':>7}")
        for e in v["estimators"]:
            c = sweep["spans"][run_label]["windows"][str(w)][e]
            for arm in ("sized", "gated"):
                r = c[arm]
                print(f"{e if arm == 'sized' else '':>12} {arm:>6} " + " ".join(
                    f"{p['leverage_into']:>6.2f}x {p['cut_after']:>4.0%}" for p in r["path"])
                      + f" {r['saved_over_run']:>+7.1%} {r['given_back_after']:>+7.1%} {r['net_of_cutting']:>+7.1%} "
                      f"{r['sharpe']:>+7.2f} {r['max_drawdown']:>7.1%}"
                      + ("" if arm == "sized" else f"   into Sep {c['gated_over_sized_into_first']:.2f}x the sized, "
                                                   f"Oct at held {c['second_loss_at_held_leverage_cost']:+.1%}"))
    for span in sweep["spans"]:
        if span == run_label:
            continue
        raw = v["raw"][span]
        print(f"\n   {span}: {raw['first']} to {raw['last']}, raw Sharpe {raw['sharpe']:+.2f}, worst {raw['worst_month_name']} "
              f"at {raw['worst_month']:+.2%}; gate open into: {', '.join(v['gate_open_months'][span]) or 'no month'}")
        print(f"{'window':>7} {'row':>12} " + " ".join(f"{arm + ' in':>9} {'cut':>5} {'Sh':>6} {'mean':>5} {'DD':>6}" for arm in ("sized", "gated"))
              + f" {'refused':>7}")
        for w in v["windows"]:
            for e in v["estimators"]:
                c = sweep["spans"][span]["windows"][str(w)][e]
                print(f"{w:>5}mo {e:>12} " + " ".join(
                    f"{c[arm]['leverage_into_worst']:>8.2f}x "
                    + (f"{c[arm]['own_cut']:>5.0%}" if c[arm]["own_cut"] is not None else f"{'-':>5}")
                    + f" {c[arm]['sharpe']:>+6.2f} {c[arm]['mean_leverage']:>5.2f} {c[arm]['max_drawdown']:>6.1%}"
                    for arm in ("sized", "gated")) + f" {c['cuts_refused']:>7}")
    s = book["sleeves"]
    print(f"\nTHREE SLEEVES AT THEIR OWN FIRST-{book['seed_months']} LEVELS   {book['target']:.0%} over the seed's rms or std, "
          f"capped at {book['cap']:.0f}x")
    print(f"{'sleeve':>9} {'seed':>17} {'rms':>6} {'std':>6} {'mean^2/ms':>9} {'Sharpe':>7} {'rms lvl':>8} {'std lvl':>8} {'run':>12}")
    for n, r in s.items():
        print(f"{n:>9} {r['seed_first']}..{r['seed_last']} {r['seed_rms']:>6.1%} {r['seed_std']:>6.1%} "
              f"{r['seed_mean_share_of_mean_square']:>9.1%} {r['seed_sharpe']:>+7.2f} {r['rms_level_asked']:>7.2f}x "
              f"{r['std_level_asked']:>7.2f}x {r['rms_level']:>5.2f}/{r['std_level']:<5.2f}x")
    for span in ("seen", "holdout", "all"):
        first = next(iter(book["vol_sleeve_levels"].values()))["spans"][span]
        print(f"\n   the vol sleeve alone, {span}: {first['first']} to {first['last']}, {first['months']} months")
        print(f"{'row':>14} {'level':>6} {'ann ret':>8} {'vol':>7} {'vol/tgt':>8} {'Sharpe':>7} {'worst':>7} {'maxDD':>7}")
        for name, r in book["vol_sleeve_levels"].items():
            p = r["spans"][span]
            print(f"{name:>14} {r['level']:>5.2f}x {p['ann_return']:>+8.1%} {p['ann_vol']:>7.1%} {p['vol_over_target']:>8.2f} "
                  f"{p['sharpe']:>+7.2f} {p['worst_month']:>+7.1%} {p['max_drawdown']:>7.1%}")
    for span in ("since levels", "holdout"):
        first = next(iter(book["books"].values()))["spans"][span]
        print(f"\n   1/N on the three sleeves, {span}: {first['first']} to {first['last']}, {first['months']} months")
        print(f"{'book':>24} {'ann ret':>8} {'vol':>7} {'vol/tgt':>8} {'Sharpe':>7} {'worst':>7} {'maxDD':>7}   sleeve vols")
        for name, r in book["books"].items():
            p = r["spans"][span]
            print(f"{name:>24} {p['ann_return']:>+8.1%} {p['ann_vol']:>7.1%} {p['vol_over_target']:>8.2f} {p['sharpe']:>+7.2f} "
                  f"{p['worst_month']:>+7.1%} {p['max_drawdown']:>7.1%}   "
                  + " ".join(f"{c} {q['ann_vol']:.1%}" for c, q in p["sleeves"].items()))
    print("\n   the predictions:")
    print(f"   1. cut after September zero: {v['cut_after_first_loss_is_zero']}; November and December the ungated row's: "
          f"{v['november_and_december_are_the_ungated_rows']}; gated saves less: {v['gated_saves_less_everywhere']}, saves > 0: "
          f"{v['gated_saved_positive_everywhere']}; net below the ungated: {v['gated_net_below_ungated_everywhere']}, net < 0: "
          f"{v['gated_net_negative_everywhere']}")
    b = v["best_gated_2008"]
    print(f"   2. no gated row above the raw {v['raw_2008_sharpe']:+.2f}: {v['no_gated_row_above_raw_2008']} (best {b[1]} at {b[0]}mo, "
          f"{b[2]:+.2f}); every gated row below its sized row: {v['gated_below_sized_2008_everywhere']}")
    for key, label in (("2020", "2020"), ("2025_holdout", "holdout")):
        print(f"   3. {label}: gate never opens: {v[f'{key}_gate_never_opens']}, cut after the worst month refused everywhere: "
              f"{v[f'{key}_cut_after_worst_refused_everywhere']}, gated within 0.10 of raw: "
              f"{v[f'{key}_gated_within_tenth_of_raw_everywhere']}, above the sized row: {v[f'{key}_gated_above_sized_everywhere']}")
    print(f"   4. gate opens into {v['gate_opens_share']:.1%} of months, under 10%: {v['gate_opens_under_ten_percent']}; a loss follows "
          f"{v['loss_share_after_open']:.0%} of the time, at most a third: {v['loss_share_after_open_at_most_a_third']}; 2022: gate never "
          f"opens: {v['2022_gate_never_opens']}, mean leverage at or above the sized: "
          f"{v['2022_gated_mean_leverage_at_or_above_sized_everywhere']}, within 0.10 of raw: {v['2022_gated_within_tenth_of_raw_everywhere']}")
    print(f"   5. std level over rms level {v['vol_sleeve_std_over_rms_level']:.3f}, within 5% above: "
          f"{v['vol_sleeve_std_level_within_five_percent_above']} (seed mean^2/ms {v['vol_sleeve_seed_mean_share']:.1%}, seed Sharpe "
          f"{v['vol_sleeve_seed_sharpe']:+.2f}); seen vol under 0.55 of target: {v['std_level_seen_vol_under_0.55']}; drawdown within "
          f"half a point: {v['std_level_drawdown_within_half_point']} (vol gained {v['std_level_vol_gain_seen']:+.2%})")
    print(f"   6. momentum level under 1x: {v['momentum_level_under_one']}, pairs level is the cap: {v['pairs_level_is_the_cap']}; std "
          f"levels within 5%: {v['std_levels_within_five_percent']}; rms book holdout vol under 7%: {v['rms_book_holdout_vol_under_seven']}, "
          f"under the vol sleeve at its level: {v['rms_book_holdout_vol_under_vol_sleeve_at_level']}; std book within half a point: "
          f"{v['std_book_within_half_point_of_rms_book']}")
    print(f"   7. rms book Sharpe below the shipped book's: {v['rms_book_sharpe_below_shipped']}; drawdown within a point: "
          f"{v['rms_book_drawdown_within_a_point_of_shipped']}; vol within a point and a half: {v['rms_book_vol_within_point_and_half_of_shipped']}")


# ---------- section 28: a gate on the estimate, a cut deferred a month, the allocator on three constants, and the seed at 60 and 120 ----------

# the gate on the estimate opens after this many rises in a row
CONFIRM_RISES = 2
# the arms beside the sized row: section 27's sign gate, the gate on the
# estimate, and the cut deferred a month
CONFIRM_ARMS = ("sized", "sign", "estimate", "deferred")
# the seeds a level can be set on: section 26's 36, and five and ten years
LEVEL_SEEDS = (LEVEL_SEED_MONTHS, 60, 120)
# the windows the allocator can estimate on and still trade the panel the
# three levels leave it, which is 23 months long
LEVELS_LOOKBACKS = (6, 12)
# the rules that ignore the mean: a constant level cannot move their mix
RISK_BASED_AND_TANGENCY = RISK_BASED + ("max Sharpe",)


def _arms(full: pd.Series, own: pd.DataFrame, cap: float, losses: int, rises: int) -> dict:
    """The four arms on one frame: the sized row, and the three
    confirmation rules on top of it."""
    sized = own["leverage"].clip(upper=cap)
    return {"sized": pd.DataFrame({"leverage": sized, "open": False, "refused": False}),
            "sign": wait_for_second_loss(full, sized, losses),
            "estimate": wait_for_estimate_rise(own["vol"], sized, rises),
            "deferred": defer_cut(sized)}


def confirmation_sweep(volcarry: pd.Series, spans=SECOND_LOSS_SPANS, run=LOSS_RUN,
                       windows=SECOND_LOSS_WINDOWS, estimators: dict | None = None,
                       losses: int = SECOND_LOSS, rises: int = CONFIRM_RISES,
                       cap: float = KEPT_MEAN[0][2], target: float = KEPT_MEAN[0][1]) -> dict:
    """Section 27 gated the cut on the sign of the tape, found the gate is
    a ratchet - between one pair of losses and the next it holds the
    highest leverage any estimate asked for - and closed by asking whether
    that is what every confirmation rule becomes. It named two it had not
    run: the gate on the estimate, section 26's other wording, which opens
    when the estimate has risen two months in a row and so is a different
    gate for every row; and a cut deferred by a month rather than refused,
    which it said "is the rule that would not have carried 8.33x for
    thirteen months." This runs both beside section 27's two arms, on its
    six rows at its two frames, through 2008 month by month and 2020, 2022
    and the holdout, and reads on the whole tape how often each rule
    refuses, how long it holds the sleeve above the estimator and how far.
    The sleeve alone throughout; the sign arm is section 27's to the digit.

    Written before it ran:

    1. On the estimate gate the cut into November 2008 passes on every row
       at both frames - October came in bigger than the month it replaced,
       and September had - so the leverage into November is the sized row's
       to the digit at all twelve cells and into December at ten or more.
       The leverage it takes into September is under 1.5 times the sized
       row's at every cell, where the sign gate took 1.0 to 2.0, and its net
       of cutting is below the sized row's and above the sign gate's at
       every cell.
    2. The deferred row takes October at September's leverage to the digit
       and November at the sized row's to the digit at every cell; its net
       of cutting sits between the sized row's and the sign gate's at every
       cell; no confirmation row beats the raw 2008 Sharpe of +0.35 at
       either frame, and the order sized, deferred, sign on the Sharpe
       holds at nine cells of twelve or more.
    3. The estimate gate opens into 15% to 35% of the tape's months on the
       sample std and the rms at 6 months and into 8% to 25% on the other
       rows; it holds the sleeve above the estimator in 30% to 55% of
       months and the deferral in under 35%, both under the sign gate's 58%
       to 75% at every row. The most either runs above the estimator in any
       month is under 2.0 times for the estimate gate and under 1.5 for the
       deferral, where the sign gate reached 3.9.
    4. Into April 2025 the estimate-gated leverage is within 15% of the
       sized row's at ten cells of twelve and the deferred within 20% above
       it at every cell, so each row's April is within 2.5 points of the
       sized row's; the sign gate's 5.8x to 9.7x is reproduced by neither.
    5. The deferral runs the month after a loss at the leverage it took
       into the loss, so its Sharpe is above the sized row's in 2020 and on
       the holdout at every cell and below it in 2008 at every cell; the
       estimate gate goes the same way as the deferral in 2020 and on the
       holdout at ten cells of twelve or more.
    """
    header = {"losses": losses, "rises": rises, "cap": cap, "target": target, "arms": list(CONFIRM_ARMS)}
    return _rules_sweep(volcarry, spans, run, windows, estimators, cap, target, header,
                        lambda full, own: _arms(full, own, cap, losses, rises))


def _rules_sweep(volcarry: pd.Series, spans, run, windows, estimators: dict | None, cap: float,
                 target: float, header: dict, arms_fn) -> dict:
    """confirmation_sweep's loop with the arms handed in: `arms_fn(full, own)`
    returns the arms on one frame, the first of them the sized row, each a
    frame of leverage, open and refused on the frame's months. Section 29
    runs six arms through it; section 28's four come back to the digit."""
    estimators = loss_run_estimators() if estimators is None else estimators
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    run_idx = [pd.Period(m, "M").to_timestamp("M") for m in run]
    after = full.index[full.index > run_idx[-1]][0]
    run_label = spans[0][0]
    if not all(m in full.loc[spans[0][1]:spans[0][2]].index for m in run_idx):
        raise ValueError(f"the run {run} is read inside the first span, {run_label}")
    out = {**header, "run": list(run), "after": f"{after:%Y-%m}", "run_span": run_label, "spans": {}, "tape": {}}
    for label, start, end in spans:
        start = HOLDOUT_FROM if start is None else start
        raw_span = full.loc[start:end]
        out["spans"][label] = {"from": start, "to": end,
                               "raw": {**performance(raw_span), "max_drawdown": max_drawdown(raw_span),
                                       "months": int(len(raw_span)), "first": f"{raw_span.index[0]:%Y-%m}",
                                       "last": f"{raw_span.index[-1]:%Y-%m}",
                                       "worst_month_name": f"{raw_span.idxmin():%Y-%m}"},
                               "windows": {str(w): {} for w in windows}}
    for window in windows:
        out["tape"][str(window)] = {}
        for name, (est, kwargs) in estimators.items():
            own = frames(volcarry, target=target, volcarry_window=window, estimator=est,
                         estimator_kwargs=kwargs or None)["volcarry"]
            if own.index[0] > run_idx[0]:
                raise ValueError(f"the {window}-month frame starts {own.index[0]:%Y-%m}, after the run")
            arms = arms_fn(full, own)
            sized = arms["sized"]["leverage"]
            # the whole frame: how often each rule refuses, how often and how
            # far it holds the sleeve above the estimator
            tape = {"first": f"{own.index[0]:%Y-%m}", "last": f"{own.index[-1]:%Y-%m}", "months": int(len(own))}
            for arm, g in arms.items():
                ratio = g["leverage"] / sized
                tape[arm] = {"opens": int(g["open"].sum()), "share_open": float(g["open"].mean()),
                             "cuts_refused": int(g["refused"].sum()), "share_refused": float(g["refused"].mean()),
                             "months_above_estimator": int((ratio > 1 + 1e-12).sum()),
                             "share_above_estimator": float((ratio > 1 + 1e-12).mean()),
                             "mean_over_sized": float(g["leverage"].mean() / sized.mean()),
                             "max_over_sized": float(ratio.max()), "max_over_sized_month": f"{ratio.idxmax():%Y-%m}",
                             "longest_hold": int(_longest_run(ratio.to_numpy() > 1 + 1e-12)),
                             **performance(own["raw"] * g["leverage"]),
                             "max_drawdown": max_drawdown(own["raw"] * g["leverage"])}
                if "large_loss" in g.columns:
                    # section 29's gate on the size of the loss: which months
                    # were large on this row's estimate, and which it opened into
                    tape[arm]["large_losses"] = int(g["large_loss"].sum())
                    tape[arm]["share_large_loss"] = float(g["large_loss"].mean())
                    tape[arm]["share_loss"] = float((own["raw"] < 0).mean())
                    tape[arm]["open_months"] = [f"{t:%Y-%m}" for t in g.index[g["open"]]]
                if "short" in g.columns:
                    # section 30's partial cuts: the months a cut was taken
                    # short of the ask, and the months the gate opened into
                    tape[arm]["cuts_short"] = int(g["short"].sum())
                    tape[arm]["short_months"] = [f"{t:%Y-%m}" for t in g.index[g["short"]]]
                    tape[arm]["open_months"] = [f"{t:%Y-%m}" for t in g.index[g["open"]]]
            out["tape"][str(window)][name] = tape
            for label, start, end in spans:
                start = HOLDOUT_FROM if start is None else start
                cell = {"estimator": est, "estimator_kwargs": dict(kwargs)}
                for arm, g in arms.items():
                    lev = g["leverage"]
                    cell[arm] = _read_span(own, lev, start, end)
                    if label == run_label:
                        cell[arm].update(_read_run(own, lev, run_idx, after))
                        cell[arm]["over_sized_into_first"] = cell[arm]["leverage_into_each"][0] / cell["sized"]["leverage_into_each"][0]
                    gg = g.loc[start:end]
                    cell[arm]["opens"] = int(gg["open"].sum())
                    cell[arm]["cuts_refused"] = int(gg["refused"].sum())
                    cell[arm]["months_above_estimator"] = int((gg["leverage"] > sized.loc[start:end] * (1 + 1e-12)).sum())
                    cell[arm]["over_sized_mean_leverage"] = cell[arm]["mean_leverage"] / cell["sized"]["mean_leverage"]
                    cell[arm]["over_sized_into_worst"] = cell[arm]["leverage_into_worst"] / cell["sized"]["leverage_into_worst"]
                    cell[arm]["cut_after_worst_refused"] = bool(cell[arm]["leverage_after_worst"] is not None
                                                                and abs(cell[arm]["leverage_after_worst"]
                                                                        - cell[arm]["leverage_into_worst"]) < 1e-12)
                    if "short" in g.columns:
                        cell[arm]["cuts_short"] = int(gg["short"].sum())
                out["spans"][label]["windows"][str(window)][name] = cell
    return out


def _scores_on(paths: pd.DataFrame, holdout_from: str) -> dict:
    """split_scores without the bootstrap and without a sample that is
    empty: a 12-month lookback on a panel that starts in February 2024
    trades nothing the main study saw."""
    samples = {"all": paths, "holdout": paths.loc[holdout_from:],
               "seen": paths.loc[:pd.Timestamp(holdout_from) - pd.Timedelta(days=1)]}
    out = {}
    for label, part in samples.items():
        if len(part) == 0:
            continue
        out[label] = {"months": int(len(part)), "first": f"{part.index[0]:%Y-%m}", "last": f"{part.index[-1]:%Y-%m}",
                      "schemes": {name: {**performance(part[name]), "max_drawdown": max_drawdown(part[name])}
                                  for name in part.columns}}
    return out


def _longest_run(flags) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def levels_allocator_study(volcarry: pd.Series, seed: int = LEVEL_SEED_MONTHS, lookbacks=LEVELS_LOOKBACKS,
                           target: float = KEPT_MEAN[0][1], cap: float = KEPT_MEAN[0][2],
                           holdout_from: str = HOLDOUT_FROM, shipped_cap: float = LEVERAGE_CAP,
                           window: int = VOL_WINDOW_MONTHS, beta_window: int = BETA_WINDOW_MONTHS) -> dict:
    """Section 27 scored 1/N on three sleeves at their first-36 levels and
    closed by saying the allocator's question - what a risk-based rule does
    with three constants - had not been asked of them. This asks it. The
    three panels the allocator can be run on from the first month all three
    levels exist, February 2024: the sleeves unsized, the sleeves at their
    rms levels, and the shipped sizing at its 5x cap; section 20's 6- and
    12-month windows, since 24 would leave nothing of a 23-month panel to
    trade; every scheme in allocators(), scored on the months all three
    panels trade. Beside the scores, what each rule actually held: the
    weight on each sleeve times the sleeve's level is the exposure to the
    raw sleeve, and the exposures are compared month by month with the
    weights the same rule put on the sleeves unsized.

    Written before it ran:

    6. A rule that sets weights from the covariance alone cannot see a
       constant: scaling a sleeve by L scales its weight by 1/L before the
       weights are renormalized, so for inverse vol, risk parity, HRP, min
       variance and max Sharpe the exposures on the levels panel are the
       unsized panel's weights to within 1e-3 in every month at both
       lookbacks, and each rule's Sharpe on the levels panel is within 0.10
       of its Sharpe on the sleeves unsized over the same months. What the
       levels set is one number a month, the gross, which moves by under
       1.5 times (max over min) on every rule. Equal weight is the one rule
       that sees the levels, and section 27's +0.81 on the holdout is its
       row at the 6-month lookback to the digit. The shipped sizing is not
       a constant, so its risk-based books differ from the unsized panel's
       by more than 0.10 of Sharpe at most of the ten rule-lookback cells.
    """
    market = market_monthly()
    xsmom = beta_hedged(xsmom_monthly(), market, beta_window)["hedged"].rename("xsmom")
    statarb = statarb_monthly()
    statarb.index = statarb.index.to_period("M").to_timestamp("M")
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    raws = {"statarb": statarb, "volcarry": full, "xsmom": xsmom}
    levels = {n: level_from_first_months(r, seed, target, cap) for n, r in raws.items()}
    since = max(r.index[seed] for r in raws.values())
    raw_panel = pd.DataFrame(raws).dropna().loc[since:]
    shipped = capped_panel(frames(volcarry, target=target, window=window, beta_window=beta_window), shipped_cap).loc[since:]
    panels = {"unsized": raw_panel, f"first {seed} rms levels": raw_panel * pd.Series(levels),
              f"shipped sizing at {shipped_cap:g}x": shipped}
    level_vec = pd.Series(levels)[raw_panel.columns]
    out = {"seed_months": seed, "target": target, "cap": cap, "shipped_cap": shipped_cap, "since": f"{since:%Y-%m}",
           "panel_months": int(len(raw_panel)), "holdout_from": holdout_from, "levels": levels,
           "lookbacks": {}}
    for lookback in lookbacks:
        paths, held = {}, {}
        for name, panel in panels.items():
            paths[name], held[name] = walk_forward_paths(panel, lookback)
        traded = paths["unsized"].index
        lb = {"traded_from": f"{traded[0]:%Y-%m}", "traded_months": int(len(traded)), "panels": {}, "exposures": {}}
        for name in panels:
            lb["panels"][name] = _scores_on(paths[name].loc[traded], holdout_from)
        # the exposures to the raw sleeves on the levels panel, against the
        # weights on the sleeves unsized, and the gross the levels set
        lev_name = f"first {seed} rms levels"
        for scheme in paths["unsized"].columns:
            w_raw = pd.DataFrame([h[scheme] for h in held["unsized"]], index=traded)[raw_panel.columns]
            w_lev = pd.DataFrame([h[scheme] for h in held[lev_name]], index=traded)[raw_panel.columns]
            w_ship = pd.DataFrame([h[scheme] for h in held[f"shipped sizing at {shipped_cap:g}x"]], index=traded)[raw_panel.columns]
            exposure = w_lev * level_vec
            gross = exposure.sum(axis=1)
            mix = exposure.div(gross, axis=0)
            gap = (mix - w_raw).abs()
            lb["exposures"][scheme] = {"max_mix_gap": float(gap.to_numpy().max()),
                                      "mean_mix_gap": float(gap.to_numpy().mean()),
                                      "gross_min": float(gross.min()), "gross_max": float(gross.max()),
                                      "gross_range": float(gross.max() / gross.min()),
                                      "gross_mean": float(gross.mean()),
                                      "mean_weights_unsized": {c: float(w_raw[c].mean()) for c in w_raw},
                                      "mean_weights_levels": {c: float(w_lev[c].mean()) for c in w_lev},
                                      "mean_weights_shipped": {c: float(w_ship[c].mean()) for c in w_ship},
                                      "mean_exposure_levels": {c: float(exposure[c].mean()) for c in exposure}}
        # the same comparison with the shrinkage off, so the part of the gap
        # that is the Ledoit-Wolf intensity - which pools the off-diagonal
        # entries and so is not scale-free - is told from the part that is
        # the rule's own budget constraint
        lb["exposures_unshrunk"] = _unshrunk_mix_gaps(raw_panel, level_vec, lookback)
        out["lookbacks"][str(lookback)] = lb
    return out


def _gap_cell(x: dict) -> str:
    """One cell of the shrinkage-off row: the gap, or how many windows the solver refused."""
    if x["max_mix_gap"] is None:
        return f"{'no solve':>12}         "
    cell = f"{'gap ' + format(x['max_mix_gap'], '.0e'):>12}"
    if x["solver_failures"]:
        cell += f" -{x['solver_failures']:<3}    "
    else:
        cell += "         "
    return cell


def _unshrunk_mix_gaps(raw_panel: pd.DataFrame, levels: pd.Series, lookback: int) -> dict:
    """walk_forward_paths' loop on the unsized panel and the levels panel
    with estimate(shrink=False), keeping only the gap between the levels
    panel's exposures and the unsized panel's weights."""
    schemes = allocators()
    scaled = raw_panel * levels
    gaps = {name: [] for name in schemes}
    failed = {name: 0 for name in schemes}
    windows = 0
    for i in range(lookback, len(raw_panel)):
        windows += 1
        mu_r, cov_r = estimate(raw_panel.iloc[i - lookback:i], shrink=False)
        mu_l, cov_l = estimate(scaled.iloc[i - lookback:i], shrink=False)
        for name, fn in schemes.items():
            try:
                w_r = np.asarray(fn(mu_r, cov_r), dtype=float)
                e = np.asarray(fn(mu_l, cov_l), dtype=float) * levels.to_numpy()
            except RuntimeError:
                # the tangency solve on an unshrunk six-month covariance can
                # stop SLSQP with "inequality constraints incompatible" - it
                # did on the CI runner's scipy build and not on the machine
                # that wrote the section. The question here is whether a
                # rule can see the levels, not whether the solver can take
                # a six-month sample Sharpe, so the window is counted and
                # left out rather than raised through the whole study
                failed[name] += 1
                continue
            gaps[name].append(float(np.abs(e / e.sum() - w_r).max()))
    return {name: {"max_mix_gap": float(max(g)) if g else None,
                   "mean_mix_gap": float(np.mean(g)) if g else None,
                   "windows": windows, "solver_failures": failed[name]}
            for name, g in gaps.items()}


def level_seed_study(volcarry: pd.Series, seeds=LEVEL_SEEDS, target: float = KEPT_MEAN[0][1],
                     cap: float = KEPT_MEAN[0][2], holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 27 closed by saying the levels are one seed length, 36
    months, and a seed of 60 or 120 would be a different book. On the vol
    sleeve, the one with the tape for it, this sets the level on the first
    36, 60 and 120 months, rms and std, and runs each forward from the
    month it exists: the vol it delivers, the Sharpe (the raw sleeve's, a
    constant having none of its own) and the drawdown, on the seen span,
    the holdout and all of it; then every level on the span the longest
    seed leaves, so the drawdowns are on the same months.

    Written before it ran:

    7. Each longer seed sets a higher level, rms and std, because the months
       it adds are quieter than 2008: 2.9x to 3.5x at 60 months and 3.3x to
       4.2x at 120 on the rms, under the whole tape's 3.82x at 60 and within
       15% of it at 120. The std level sits above the rms level by less at
       each longer seed - 8% at 36, under 8% at 60, under 5% at 120 - as the
       seed's mean becomes a smaller share of its mean square. On the
       holdout the vol each level delivers is the level times the raw
       sleeve's 2.9% to within 1%, and on the span from January 2017 the
       120-month level's drawdown is 20% to 40% deeper than the 36-month
       level's, because it carries March 2020 at a higher leverage.
    """
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    out = {"seeds": list(seeds), "target": target, "cap": cap, "holdout_from": holdout_from,
           "level_full": level_from_first_months(full, len(full), target, cap),
           "raw_holdout": performance(full.loc[holdout_from:]), "rows": {}}
    if len(full) <= max(seeds):
        raise ValueError(f"a seed of {max(seeds)} months asked for, {len(full)} on the tape")
    common_from = full.index[max(seeds)]
    out["common_from"] = f"{common_from:%Y-%m}"
    for seed in seeds:
        head = full.iloc[:seed]
        since = full.index[seed]
        row = {"seed_first": f"{head.index[0]:%Y-%m}", "seed_last": f"{head.index[-1]:%Y-%m}",
               "level_from": f"{since:%Y-%m}",
               "seed_rms": float(np.sqrt((head ** 2).mean()) * np.sqrt(MONTHS_PER_YEAR)),
               "seed_std": float(head.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR)),
               "seed_mean_share_of_mean_square": float(head.mean() ** 2 / (head ** 2).mean()),
               "seed_sharpe": performance(head)["sharpe"],
               "rms_level": level_from_first_months(full, seed, target, cap),
               "std_level": level_from_first_months_std(full, seed, target, cap),
               "levels": {}}
        row["std_over_rms_level"] = row["std_level"] / row["rms_level"]
        row["rms_level_over_full"] = row["rms_level"] / out["level_full"]
        spans = {"seen": (since, pd.Timestamp(holdout_from) - pd.offsets.Day(1)), "holdout": (holdout_from, None),
                 "all": (since, None), "common": (common_from, None)}
        for kind in ("rms", "std"):
            lev = row[f"{kind}_level"]
            row["levels"][kind] = {}
            for span, (a, b) in spans.items():
                part = full.loc[a:b] * lev
                if len(part) == 0:
                    continue
                row["levels"][kind][span] = {**performance(part), "max_drawdown": max_drawdown(part),
                                             "months": int(len(part)), "first": f"{part.index[0]:%Y-%m}",
                                             "last": f"{part.index[-1]:%Y-%m}",
                                             "vol_over_target": performance(part)["ann_vol"] / target,
                                             "worst_month_name": f"{part.idxmin():%Y-%m}"}
        out["rows"][str(seed)] = row
    return out


def confirmation_verdicts(sweep: dict, alloc: dict, seeds: dict, saved: dict | None = None) -> dict:
    """The seven predictions. `saved` is the results file, if it has section
    27, so the sign arm and the levels book can be checked against what
    was written down."""
    spans = sweep["spans"]
    run_label = sweep["run_span"]
    windows = sorted(int(w) for w in spans[run_label]["windows"])
    ests = list(spans[run_label]["windows"][str(windows[0])])
    sizing = [e for e in ests if e != "month_flat"]
    arms = [a for a in sweep["arms"] if a != "sized"]
    cells = [(w, e) for w in windows for e in ests]
    sized_cells = [(w, e) for w in windows for e in sizing]

    def cell(span, w, e):
        return spans[span]["windows"][str(w)][e]

    def close(a, b, tol=1e-9):
        return a is not None and b is not None and abs(a - b) < tol

    reproduced = None
    if saved is not None:
        checks = {}
        if "second_loss_sweep" in saved:
            checks["section_27_sign_arm"] = all(
                close(cell(span, w, e)[arm][k], saved["second_loss_sweep"]["spans"][span]["windows"][str(w)][e][old][k])
                for span in spans for w, e in cells for arm, old in (("sized", "sized"), ("sign", "gated"))
                for k in ("sharpe", "mean_leverage", "max_drawdown", "leverage_into_worst"))
        if "levels_book" in saved:
            lb = saved["levels_book"]
            mine = alloc["lookbacks"][str(min(int(k) for k in alloc["lookbacks"]))]["panels"][f"first {alloc['seed_months']} rms levels"]
            theirs = lb["books"][f"first {lb['seed_months']} rms levels"]["spans"]["holdout"]
            checks["section_27_levels_book_holdout"] = close(mine["holdout"]["schemes"]["equal weight"]["sharpe"], theirs["sharpe"]) \
                and close(mine["holdout"]["schemes"]["equal weight"]["ann_vol"], theirs["ann_vol"])
            checks["section_27_levels"] = all(close(alloc["levels"][n], lb["sleeves"][n]["rms_level"]) for n in alloc["levels"])
            checks["section_26_level"] = close(seeds["rows"][str(lb["seed_months"])]["rms_level"], lb["sleeves"]["volcarry"]["rms_level"])
        reproduced = checks or None

    raw08 = spans[run_label]["raw"]["sharpe"]
    tape = sweep["tape"]
    v = {"windows": windows, "estimators": ests, "arms": sweep["arms"], "rises": sweep["rises"], "run": sweep["run"],
         "after": sweep["after"], "reproduced": reproduced,
         "raw": {span: spans[span]["raw"] for span in spans},
         "sharpe": {span: {w: {e: {arm: cell(span, w, e)[arm]["sharpe"] for arm in sweep["arms"]} for e in ests}
                           for w in windows} for span in spans},
         "run_table": {w: {e: {arm: {k: cell(run_label, w, e)[arm][k] for k in
                                     ("leverage_into_each", "cuts_after_each_loss", "saved_over_run", "given_back_after",
                                      "net_of_cutting", "sharpe", "max_drawdown", "over_sized_into_first")}
                               for arm in sweep["arms"]} for e in ests} for w in windows},
         "tape": {w: {e: {arm: {k: tape[str(w)][e][arm][k] for k in
                                ("share_open", "share_refused", "share_above_estimator", "mean_over_sized",
                                 "max_over_sized", "max_over_sized_month", "longest_hold", "sharpe", "ann_vol", "max_drawdown")}
                          for arm in sweep["arms"]} for e in ests} for w in windows},
         # 1. the estimate gate in 2008
         "estimate_november_is_sized_count": sum(close(cell(run_label, w, e)["estimate"]["leverage_into_each"][2],
                                                       cell(run_label, w, e)["sized"]["leverage_into_each"][2]) for w, e in cells),
         "estimate_december_is_sized_count": sum(close(cell(run_label, w, e)["estimate"]["leverage_into_each"][3],
                                                       cell(run_label, w, e)["sized"]["leverage_into_each"][3]) for w, e in cells),
         "estimate_into_september_over_sized": {w: {e: cell(run_label, w, e)["estimate"]["over_sized_into_first"] for e in ests} for w in windows},
         "estimate_into_september_under_1.5_everywhere": all(cell(run_label, w, e)["estimate"]["over_sized_into_first"] < 1.5 for w, e in cells),
         "estimate_net_between_sized_and_sign_everywhere": all(
             cell(run_label, w, e)["sign"]["net_of_cutting"] < cell(run_label, w, e)["estimate"]["net_of_cutting"]
             < cell(run_label, w, e)["sized"]["net_of_cutting"] for w, e in sized_cells),
         # 2. the deferral in 2008
         "deferred_october_is_september_everywhere": all(close(cell(run_label, w, e)["deferred"]["leverage_into_each"][1],
                                                               cell(run_label, w, e)["deferred"]["leverage_into_each"][0]) for w, e in cells),
         "deferred_november_is_sized_everywhere": all(close(cell(run_label, w, e)["deferred"]["leverage_into_each"][2],
                                                            cell(run_label, w, e)["sized"]["leverage_into_each"][2]) for w, e in cells),
         "deferred_net_between_sized_and_sign_everywhere": all(
             cell(run_label, w, e)["sign"]["net_of_cutting"] < cell(run_label, w, e)["deferred"]["net_of_cutting"]
             < cell(run_label, w, e)["sized"]["net_of_cutting"] for w, e in sized_cells),
         "raw_2008_sharpe": raw08,
         "no_confirmation_row_above_raw_2008": all(cell(run_label, w, e)[arm]["sharpe"] < raw08 for w, e in sized_cells for arm in arms),
         "sized_deferred_sign_order_count": sum(cell(run_label, w, e)["sized"]["sharpe"] > cell(run_label, w, e)["deferred"]["sharpe"]
                                               > cell(run_label, w, e)["sign"]["sharpe"] for w, e in sized_cells),
         "best_confirmation_2008": max(((w, e, arm, cell(run_label, w, e)[arm]["sharpe"]) for w, e in sized_cells for arm in arms),
                                      key=lambda t: t[3]),
         # 3. the whole tape
         "estimate_opens_in_band": {w: {e: bool((0.15 <= tape[str(w)][e]["estimate"]["share_open"] <= 0.35) if (w == 6 and e in ("std", "rms"))
                                                else (0.08 <= tape[str(w)][e]["estimate"]["share_open"] <= 0.25)) for e in ests} for w in windows},
         "estimate_opens_in_band_everywhere": all((0.15 <= tape[str(w)][e]["estimate"]["share_open"] <= 0.35) if (w == 6 and e in ("std", "rms"))
                                                  else (0.08 <= tape[str(w)][e]["estimate"]["share_open"] <= 0.25) for w, e in cells),
         "estimate_above_share_in_band_everywhere": all(0.30 <= tape[str(w)][e]["estimate"]["share_above_estimator"] <= 0.55 for w, e in cells),
         "deferred_above_share_under_0.35_everywhere": all(tape[str(w)][e]["deferred"]["share_above_estimator"] < 0.35 for w, e in cells),
         "both_under_sign_above_share_everywhere": all(tape[str(w)][e][arm]["share_above_estimator"] < tape[str(w)][e]["sign"]["share_above_estimator"]
                                                       for w, e in cells for arm in ("estimate", "deferred")),
         "sign_above_share_band": [min(tape[str(w)][e]["sign"]["share_above_estimator"] for w, e in cells),
                                   max(tape[str(w)][e]["sign"]["share_above_estimator"] for w, e in cells)],
         "estimate_max_over_sized_under_2_everywhere": all(tape[str(w)][e]["estimate"]["max_over_sized"] < 2.0 for w, e in cells),
         "deferred_max_over_sized_under_1.5_everywhere": all(tape[str(w)][e]["deferred"]["max_over_sized"] < 1.5 for w, e in cells),
         "max_over_sized": {arm: max(tape[str(w)][e][arm]["max_over_sized"] for w, e in cells) for arm in arms},
         # 4. April 2025
         "estimate_april_within_15pct_count": sum(abs(cell("2025 holdout", w, e)["estimate"]["over_sized_into_worst"] - 1) <= 0.15 for w, e in cells),
         "deferred_april_within_20pct_above_everywhere": all(1 - 1e-12 <= cell("2025 holdout", w, e)["deferred"]["over_sized_into_worst"] <= 1.20
                                                             for w, e in cells),
         "april_within_2.5_points_everywhere": {arm: all(abs(cell("2025 holdout", w, e)[arm]["worst_month_return"]
                                                             - cell("2025 holdout", w, e)["sized"]["worst_month_return"]) <= 0.025 for w, e in cells)
                                                for arm in ("estimate", "deferred")},
         "april_leverage": {arm: {w: {e: cell("2025 holdout", w, e)[arm]["leverage_into_worst"] for e in ests} for w in windows}
                            for arm in sweep["arms"]},
         # 5. the month after a loss
         "deferred_above_sized_2020_everywhere": all(cell("2020", w, e)["deferred"]["sharpe"] > cell("2020", w, e)["sized"]["sharpe"] for w, e in sized_cells),
         "deferred_above_sized_holdout_everywhere": all(cell("2025 holdout", w, e)["deferred"]["sharpe"] > cell("2025 holdout", w, e)["sized"]["sharpe"]
                                                        for w, e in sized_cells),
         "deferred_below_sized_2008_everywhere": all(cell(run_label, w, e)["deferred"]["sharpe"] < cell(run_label, w, e)["sized"]["sharpe"]
                                                     for w, e in sized_cells),
         "estimate_same_way_as_deferred_2020_count": sum((cell("2020", w, e)["estimate"]["sharpe"] > cell("2020", w, e)["sized"]["sharpe"])
                                                         == (cell("2020", w, e)["deferred"]["sharpe"] > cell("2020", w, e)["sized"]["sharpe"])
                                                         for w, e in sized_cells),
         "estimate_same_way_as_deferred_holdout_count": sum(
             (cell("2025 holdout", w, e)["estimate"]["sharpe"] > cell("2025 holdout", w, e)["sized"]["sharpe"])
             == (cell("2025 holdout", w, e)["deferred"]["sharpe"] > cell("2025 holdout", w, e)["sized"]["sharpe"]) for w, e in sized_cells),
         "cut_after_worst_refused": {span: {arm: sum(cell(span, w, e)[arm]["cut_after_worst_refused"] for w, e in cells) for arm in arms}
                                     for span in spans if span != run_label},
         "sized_cells": len(sized_cells), "cells": len(cells)}
    # 6. the allocator on three constants
    lev_name = f"first {alloc['seed_months']} rms levels"
    ship_name = f"shipped sizing at {alloc['shipped_cap']:g}x"
    lbs = alloc["lookbacks"]
    v["allocator"] = {lb: {"traded_from": d["traded_from"], "traded_months": d["traded_months"],
                           "all_sharpe": {p: {s: r["sharpe"] for s, r in d["panels"][p]["all"]["schemes"].items()} for p in d["panels"]},
                           "holdout_sharpe": {p: {s: r["sharpe"] for s, r in d["panels"][p]["holdout"]["schemes"].items()} for p in d["panels"]},
                           "all_vol": {p: {s: r["ann_vol"] for s, r in d["panels"][p]["all"]["schemes"].items()} for p in d["panels"]},
                           "exposures": d["exposures"]} for lb, d in lbs.items()}
    v["mix_gap_unshrunk"] = {lb: {s: d["exposures_unshrunk"][s]["max_mix_gap"] for s in d["exposures_unshrunk"]} for lb, d in lbs.items()}
    v["mix_gap_shrunk"] = {lb: {s: d["exposures"][s]["max_mix_gap"] for s in d["exposures"]} for lb, d in lbs.items()}
    v["levels_mix_gap_under_1e-3_everywhere"] = all(d["exposures"][s]["max_mix_gap"] < 1e-3 for d in lbs.values() for s in RISK_BASED_AND_TANGENCY)
    v["levels_sharpe_within_0.10_of_unsized_everywhere"] = all(
        abs(d["panels"][lev_name]["all"]["schemes"][s]["sharpe"] - d["panels"]["unsized"]["all"]["schemes"][s]["sharpe"]) < 0.10
        for d in lbs.values() for s in RISK_BASED_AND_TANGENCY)
    v["levels_gross_range_under_1.5_everywhere"] = all(d["exposures"][s]["gross_range"] < 1.5 for d in lbs.values() for s in RISK_BASED_AND_TANGENCY)
    v["equal_weight_sees_the_levels"] = all(d["exposures"]["equal weight"]["max_mix_gap"] > 0.05 for d in lbs.values())
    v["shipped_differs_from_unsized_cells"] = sum(
        abs(d["panels"][ship_name]["all"]["schemes"][s]["sharpe"] - d["panels"]["unsized"]["all"]["schemes"][s]["sharpe"]) > 0.10
        for d in lbs.values() for s in RISK_BASED_AND_TANGENCY)
    v["shipped_differs_from_unsized_at_most_cells"] = bool(v["shipped_differs_from_unsized_cells"] > len(lbs) * len(RISK_BASED_AND_TANGENCY) / 2)
    # 7. the seed
    rows = seeds["rows"]
    s36, s60, s120 = (rows[str(s)] for s in seeds["seeds"])
    v["seed_levels"] = {s: {k: r[k] for k in ("seed_first", "seed_last", "level_from", "seed_rms", "seed_std", "seed_sharpe",
                                                "seed_mean_share_of_mean_square", "rms_level", "std_level", "std_over_rms_level",
                                                "rms_level_over_full")} for s, r in rows.items()}
    v["seed_spans"] = {s: {kind: {span: {k: r["levels"][kind][span][k] for k in ("ann_vol", "vol_over_target", "sharpe", "max_drawdown",
                                                                                 "ann_return", "worst_month", "months", "first", "last")}
                                  for span in r["levels"][kind]} for kind in r["levels"]} for s, r in rows.items()}
    v["level_full"] = seeds["level_full"]
    v["longer_seed_higher_level"] = bool(s36["rms_level"] < s60["rms_level"] < s120["rms_level"]
                                         and s36["std_level"] < s60["std_level"] < s120["std_level"])
    v["seed_60_rms_in_band"] = bool(2.9 <= s60["rms_level"] <= 3.5)
    v["seed_120_rms_in_band"] = bool(3.3 <= s120["rms_level"] <= 4.2)
    v["seed_60_under_full"] = bool(s60["rms_level"] < seeds["level_full"])
    v["seed_120_within_15pct_of_full"] = bool(abs(s120["rms_level_over_full"] - 1) <= 0.15)
    v["std_margin_falls_with_seed"] = bool(s36["std_over_rms_level"] > s60["std_over_rms_level"] > s120["std_over_rms_level"])
    v["std_margin_60_under_8pct"] = bool(s60["std_over_rms_level"] < 1.08)
    v["std_margin_120_under_5pct"] = bool(s120["std_over_rms_level"] < 1.05)
    raw_hold_vol = seeds["raw_holdout"]["ann_vol"]
    v["holdout_vol_is_level_times_raw_everywhere"] = all(
        abs(r["levels"][kind]["holdout"]["ann_vol"] / (r[f"{kind}_level"] * raw_hold_vol) - 1) < 0.01 for r in rows.values() for kind in ("rms", "std"))
    v["common_drawdown_120_over_36"] = s120["levels"]["rms"]["common"]["max_drawdown"] / s36["levels"]["rms"]["common"]["max_drawdown"]
    v["common_drawdown_120_deeper_by_20_to_40pct"] = bool(1.20 <= v["common_drawdown_120_over_36"] <= 1.40)
    return v


def print_confirmation(sweep: dict, alloc: dict, seeds: dict, v: dict) -> None:
    run_label = sweep["run_span"]
    print(f"\nTHREE CONFIRMATION RULES   the sleeve alone at {sweep['target']:.0%} / {sweep['cap']:.0f}x; the sign gate waits for "
          f"{sweep['losses']} losses on the tape, the estimate gate for {sweep['rises']} rises of its own estimate, the deferral one month")
    if v["reproduced"] is not None:
        print("   given back from the file: " + ", ".join(f"{k} {'yes' if ok else 'NO'}" for k, ok in v["reproduced"].items()))
    for w in v["windows"]:
        raw = v["raw"][run_label]
        print(f"\n   {run_label} at the {w}-month frame, raw Sharpe {raw['sharpe']:+.2f}: leverage into each month and the cut after it; "
              "what the cuts saved and gave back")
        print(f"{'row':>12} {'arm':>9} " + " ".join(f"{m:>7} {'cut':>4}" for m in sweep["run"] + [sweep["after"]])
              + f" {'saved':>7} {'back':>7} {'net':>7} {'Sharpe':>7} {'maxDD':>7}")
        for e in v["estimators"]:
            c = sweep["spans"][run_label]["windows"][str(w)][e]
            for arm in sweep["arms"]:
                r = c[arm]
                print(f"{e if arm == 'sized' else '':>12} {arm:>9} " + " ".join(
                    f"{p['leverage_into']:>6.2f}x {p['cut_after']:>4.0%}" for p in r["path"])
                      + f" {r['saved_over_run']:>+7.1%} {r['given_back_after']:>+7.1%} {r['net_of_cutting']:>+7.1%} "
                      f"{r['sharpe']:>+7.2f} {r['max_drawdown']:>7.1%}")
    for span in sweep["spans"]:
        if span == run_label:
            continue
        raw = v["raw"][span]
        print(f"\n   {span}: {raw['first']} to {raw['last']}, raw Sharpe {raw['sharpe']:+.2f}, worst {raw['worst_month_name']} "
              f"at {raw['worst_month']:+.2%}")
        print(f"{'window':>7} {'row':>12} " + " ".join(f"{arm + ' in':>12} {'cut':>5} {'Sh':>6} {'DD':>6}" for arm in sweep["arms"]))
        for w in v["windows"]:
            for e in v["estimators"]:
                c = sweep["spans"][span]["windows"][str(w)][e]
                print(f"{w:>5}mo {e:>12} " + " ".join(
                    f"{c[arm]['leverage_into_worst']:>11.2f}x "
                    + (f"{c[arm]['own_cut']:>5.0%}" if c[arm]["own_cut"] is not None else f"{'-':>5}")
                    + f" {c[arm]['sharpe']:>+6.2f} {c[arm]['max_drawdown']:>6.1%}" for arm in sweep["arms"]))
    print("\n   the whole frame: how often each rule opens and refuses, how often and how far it holds the sleeve above the estimator")
    print(f"{'window':>7} {'row':>12} {'arm':>9} {'opens':>6} {'refuse':>7} {'above':>6} {'mean':>5} {'max':>5} {'when':>8} {'run':>4} {'Sharpe':>7} {'vol':>6} {'maxDD':>7}")
    for w in v["windows"]:
        for e in v["estimators"]:
            for arm in sweep["arms"]:
                t = sweep["tape"][str(w)][e][arm]
                print(f"{w:>5}mo {e:>12} {arm:>9} {t['share_open']:>6.1%} {t['share_refused']:>7.1%} {t['share_above_estimator']:>6.1%} "
                      f"{t['mean_over_sized']:>5.2f} {t['max_over_sized']:>5.2f} {t['max_over_sized_month']:>8} {t['longest_hold']:>4} "
                      f"{t['sharpe']:>+7.2f} {t['ann_vol']:>6.1%} {t['max_drawdown']:>7.1%}")
    print(f"\nTHE ALLOCATOR ON THREE CONSTANTS   from {alloc['since']}, {alloc['panel_months']} months; levels "
          + ", ".join(f"{n} {l:.2f}x" for n, l in alloc["levels"].items()))
    for lb, d in alloc["lookbacks"].items():
        print(f"\n   {lb}-month lookback, traded from {d['traded_from']}, {d['traded_months']} months: Sharpe on all traded months / on the holdout, "
              "and the vol")
        schemes = list(next(iter(d["panels"].values()))["all"]["schemes"])
        print(f"{'panel':>26} " + " ".join(f"{s[:12]:>22}" for s in schemes))
        for p, sc in d["panels"].items():
            print(f"{p:>26} " + " ".join(f"{sc['all']['schemes'][s]['sharpe']:>+6.2f} {sc['holdout']['schemes'][s]['sharpe']:>+6.2f} "
                                         f"{sc['all']['schemes'][s]['ann_vol']:>7.1%}" for s in schemes))
        print(f"{'exposures vs unsized':>26} " + " ".join(f"{'gap ' + format(x['max_mix_gap'], '.0e'):>12} {x['gross_range']:>5.2f}x   "
                                                        for x in (d["exposures"][s] for s in schemes)))
        print(f"{'same, shrinkage off':>26} " + " ".join(_gap_cell(d["exposures_unshrunk"][s]) for s in schemes))
    print(f"\nTHE SEED   the vol sleeve's level on its first 36, 60 and 120 months; the whole tape's is {seeds['level_full']:.2f}x; "
          f"common span from {seeds['common_from']}")
    print(f"{'seed':>5} {'months':>17} {'rms':>6} {'std':>6} {'mean^2/ms':>9} {'Sharpe':>7} {'rms lvl':>8} {'std lvl':>8} "
          f"{'vol seen':>9} {'holdout':>8} {'DD all':>7} {'DD common':>9}")
    for s, r in seeds["rows"].items():
        print(f"{s:>5} {r['seed_first']}..{r['seed_last']} {r['seed_rms']:>6.1%} {r['seed_std']:>6.1%} "
              f"{r['seed_mean_share_of_mean_square']:>9.1%} {r['seed_sharpe']:>+7.2f} {r['rms_level']:>7.2f}x {r['std_level']:>7.2f}x "
              f"{r['levels']['rms']['seen']['ann_vol'] if 'seen' in r['levels']['rms'] else float('nan'):>9.1%} "
              f"{r['levels']['rms']['holdout']['ann_vol']:>8.1%} "
              f"{r['levels']['rms']['all']['max_drawdown']:>7.1%} {r['levels']['rms']['common']['max_drawdown']:>9.1%}")
    print("\n   the predictions:")
    print(f"   1. estimate gate: November the sized row's at {v['estimate_november_is_sized_count']} of {v['cells']}, December at "
          f"{v['estimate_december_is_sized_count']}; into September under 1.5x the sized everywhere: "
          f"{v['estimate_into_september_under_1.5_everywhere']}; net between sized and sign everywhere: "
          f"{v['estimate_net_between_sized_and_sign_everywhere']}")
    b = v["best_confirmation_2008"]
    print(f"   2. deferral: October is September everywhere: {v['deferred_october_is_september_everywhere']}, November the sized row's: "
          f"{v['deferred_november_is_sized_everywhere']}, net between sized and sign: {v['deferred_net_between_sized_and_sign_everywhere']}; "
          f"no confirmation row above the raw {v['raw_2008_sharpe']:+.2f}: {v['no_confirmation_row_above_raw_2008']} "
          f"(best {b[2]} {b[1]} at {b[0]}mo, {b[3]:+.2f}); sized > deferred > sign at {v['sized_deferred_sign_order_count']} of {v['sized_cells']}")
    print(f"   3. estimate gate opens in band everywhere: {v['estimate_opens_in_band_everywhere']}; above the estimator 30-55%: "
          f"{v['estimate_above_share_in_band_everywhere']}; deferral under 35%: {v['deferred_above_share_under_0.35_everywhere']}; both under the "
          f"sign gate's ({v['sign_above_share_band'][0]:.0%} to {v['sign_above_share_band'][1]:.0%}): {v['both_under_sign_above_share_everywhere']}; "
          f"max over sized " + ", ".join(f"{a} {m:.2f}" for a, m in v["max_over_sized"].items())
          + f"; estimate under 2: {v['estimate_max_over_sized_under_2_everywhere']}, deferral under 1.5: {v['deferred_max_over_sized_under_1.5_everywhere']}")
    print(f"   4. April 2025: estimate within 15% of sized at {v['estimate_april_within_15pct_count']} of {v['cells']}; deferral within 20% above "
          f"everywhere: {v['deferred_april_within_20pct_above_everywhere']}; April within 2.5 points: {v['april_within_2.5_points_everywhere']}")
    print(f"   5. deferral above sized in 2020: {v['deferred_above_sized_2020_everywhere']}, on the holdout: {v['deferred_above_sized_holdout_everywhere']}, "
          f"below in 2008: {v['deferred_below_sized_2008_everywhere']}; estimate the same way as the deferral in 2020 at "
          f"{v['estimate_same_way_as_deferred_2020_count']} of {v['sized_cells']}, on the holdout at {v['estimate_same_way_as_deferred_holdout_count']}")
    print(f"   6. mix gap under 1e-3 everywhere: {v['levels_mix_gap_under_1e-3_everywhere']}; Sharpe within 0.10 of unsized: "
          f"{v['levels_sharpe_within_0.10_of_unsized_everywhere']}; gross range under 1.5: {v['levels_gross_range_under_1.5_everywhere']}; equal weight "
          f"sees the levels: {v['equal_weight_sees_the_levels']}; shipped differs from unsized at {v['shipped_differs_from_unsized_cells']} cells, "
          f"most: {v['shipped_differs_from_unsized_at_most_cells']}")
    print(f"   7. longer seed, higher level: {v['longer_seed_higher_level']}; 60 in 2.9-3.5: {v['seed_60_rms_in_band']}, under the whole tape's: "
          f"{v['seed_60_under_full']}; 120 in 3.3-4.2: {v['seed_120_rms_in_band']}, within 15% of the whole tape's: {v['seed_120_within_15pct_of_full']}; "
          f"std margin falls: {v['std_margin_falls_with_seed']}, under 8% at 60: {v['std_margin_60_under_8pct']}, under 5% at 120: "
          f"{v['std_margin_120_under_5pct']}; holdout vol is level x raw: {v['holdout_vol_is_level_times_raw_everywhere']}; 120's common drawdown "
          f"over 36's {v['common_drawdown_120_over_36']:.2f}, in 1.2-1.4: {v['common_drawdown_120_deeper_by_20_to_40pct']}")


# ---------- section 29: a gate on the size of the loss, a cut deferred two months, and the allocator on sleeves at unit trailing vol ----------

# an ordinary month of the estimate: one estimator-sigma month
SIZE_GATE_SIGMAS = 1.0
# the second deferral waits this many months before a cut is taken
DEFER_MONTHS = 2
# section 28's four arms, then the gate on the size and the two-month deferral
SIZE_ARMS = CONFIRM_ARMS + ("size", "deferred2")
# the sleeves at unit trailing vol: the shipped sizing with no cap, every
# sleeve scaled to the same forecast vol so a dollar of each carries the
# same ex-ante risk; shown at the target, which is the same book
UNIT_VOL_NAME = "unit trailing vol"


def _six_arms(full: pd.Series, own: pd.DataFrame, cap: float, losses: int, rises: int,
              sigmas: float, defer_months: int) -> dict:
    """Section 28's four arms on one frame, then the gate on the size of
    the loss and the cut deferred `defer_months`."""
    arms = _arms(full, own, cap, losses, rises)
    sized = arms["sized"]["leverage"]
    arms["size"] = wait_for_large_losses(own["raw"], own["vol"], sized, losses, sigmas)
    arms["deferred2"] = defer_cut_months(sized, defer_months)
    return arms


def size_gate_sweep(volcarry: pd.Series, spans=SECOND_LOSS_SPANS, run=LOSS_RUN,
                    windows=SECOND_LOSS_WINDOWS, estimators: dict | None = None,
                    losses: int = SECOND_LOSS, rises: int = CONFIRM_RISES, sigmas: float = SIZE_GATE_SIGMAS,
                    defer_months: int = DEFER_MONTHS, cap: float = KEPT_MEAN[0][2],
                    target: float = KEPT_MEAN[0][1]) -> dict:
    """Section 28 found a ratchet is what every refusal becomes and closed
    on two rules it had not run. The gate on the size of the loss - a cut
    passes only after two months that each cost more than an ordinary
    month of the estimate, one estimator-sigma month - which it said "is
    the one gate on the tape that would not have opened into March 2022
    on a basis point and six." And the deferral of two months, "the rule
    that would have run November 2008 at September's leverage too." Both
    run beside section 28's four arms on the same six rows, two frames and
    four spans, 2008 month by month and 2020, 2022 and the holdout, and the
    whole frame read as section 28 read it: how often each rule opens, how
    long it holds the sleeve above the estimator and how far. Section 28's
    four arms come back to the digit before anything new is read.

    Written before it ran:

    1. The size gate is the sign gate in 2008. Two large losses are two
       losses, and from the frame's start to September 2008 the tape has no
       two losses in a row of any size, so both gates are closed from the
       same month and pass the same re-levers: the leverage into September
       and into October is the sign gate's to the digit at all twelve
       cells. September and October each cost more than an estimator-sigma
       month on every row, so the gate opens into November and December
       and the leverage into both is the sized row's to the digit at eleven
       cells of twelve or more, and the net of cutting, the year's Sharpe
       and the drawdown are the sign gate's to the digit at eleven or more.
    2. The gate does not open into March 2020 at any cell - January 2020's
       -0.11% is under an estimator-sigma month at any leverage the cap
       allows, 10% / 10x / root 12 is 0.29% - so it holds what the sleeve has
       carried since its last pair of large losses: above the sized row at
       every sizing cell, at the cap on the 6-month sample std, the October
       2018 ask the sign gate carried to February 2020, so March 2020 costs
       that row -25% or worse; its 2020 Sharpe is below the sign gate's at
       eight sizing cells of ten or more and its 2020 drawdown is the
       deepest of the six arms at every cell. On the holdout it never opens,
       so into April 2025 it is at or above the sign gate at every cell and
       at the cap at two or more, the April loss is at or below the sign
       gate's at every cell, and the holdout Sharpe is the raw +1.29 to the
       digit at ten cells or more. It does not open into March 2022 at any
       cell, and every 2022 row is within 0.10 of the raw +1.09.
    3. On the whole frame the gate opens into under 3% of months at every
       cell - its pairs are a subset of the sign gate's eleven, with
       November and December 2008 and April 2020 in it at eleven cells or
       more and August 2007, March 2020, March 2022 and September 2024 in
       it nowhere - and holds the sleeve above the estimator in 70% of
       months or more at nine cells of twelve, above the sign gate's share
       at every cell; its longest hold is 30 months or more at every cell,
       the most it runs over the estimator is above 4.0 at some cell where
       the sign gate's most was 3.9, and the frame's Sharpe is within 0.15
       of the sized row's at every cell with the vol 10% to 60% higher.
    4. The two-month deferral takes October and November 2008 at
       September's leverage to the digit at every cell and December at the
       sized row's to the digit at every cell, so it saves nothing over the
       run and its net of cutting is minus the sized row's give-back
       exactly: below the one-month deferral's and above the sign gate's at
       every sizing cell, and its 2008 Sharpe is below the one-month
       deferral's at nine sizing cells of ten or more.
    5. In 2020 the second refusal buys April, the recovery, at every row:
       on the eight rows where the ask into March was the first, the ask
       into April is the second and is refused, and on the two sample-std
       rows the ask into April is the first; so the cut after March is
       refused at all twelve cells, the two-month deferral's 2020 Sharpe is
       above the one-month deferral's at every sizing cell and above the
       sized row's at eight of ten or more. On the holdout the cut after
       April 2025 is refused into May and June, April is the sized row's to
       the digit at every cell, and the holdout Sharpe is at or above the
       one-month deferral's at every sizing cell.
    6. On the whole frame the two-month deferral holds the sleeve above
       the estimator in 30% to 50% of months at every cell, above the
       one-month deferral's share and under the sign gate's at every cell;
       its longest hold is two at every cell, its mean over the estimator
       under 1.10, and the most it runs over the estimator is at or above
       the one-month deferral's at every cell and under 3.0.
    """
    header = {"losses": losses, "rises": rises, "sigmas": sigmas, "defer_months": defer_months,
              "cap": cap, "target": target, "arms": list(SIZE_ARMS)}
    return _rules_sweep(volcarry, spans, run, windows, estimators, cap, target, header,
                        lambda full, own: _six_arms(full, own, cap, losses, rises, sigmas, defer_months))


def _paths_counting_refusals(panel: pd.DataFrame, lookback: int) -> tuple:
    """walk_forward_paths, with a tangency solve the solver refuses counted
    and left out of that scheme's month instead of raised: the month's
    return and weights are NaN for that scheme. Where nothing is refused
    the paths and the weights are walk_forward_paths' to the digit."""
    schemes = allocators()
    rows, held, dates = [], [], []
    refused = {name: 0 for name in schemes}
    for i in range(lookback, len(panel)):
        mu, cov = estimate(panel.iloc[i - lookback:i])
        nxt = panel.iloc[i].to_numpy(dtype=float)
        row, weights = {}, {}
        for name, fn in schemes.items():
            try:
                w = np.asarray(fn(mu, cov), dtype=float)
            except RuntimeError:
                # SLSQP on the runner's scipy can stop a max-Sharpe solve
                # with "inequality constraints incompatible"; the window is
                # counted against the scheme and left out
                refused[name] += 1
                row[name] = float("nan")
                weights[name] = dict(zip(panel.columns, [float("nan")] * len(panel.columns)))
                continue
            row[name] = float(w @ nxt)
            weights[name] = dict(zip(panel.columns, w.round(4)))
        rows.append(row)
        held.append(weights)
        dates.append(panel.index[i])
    return pd.DataFrame(rows, index=dates), pd.Series(held, index=dates), refused


def _weights_of(held: pd.Series, scheme: str, columns) -> pd.DataFrame:
    return pd.DataFrame([h[scheme] for h in held], index=held.index)[columns]


def normalised_allocator_study(volcarry: pd.Series, seed: int = LEVEL_SEED_MONTHS, lookbacks=LEVELS_LOOKBACKS,
                               target: float = KEPT_MEAN[0][1], cap: float = KEPT_MEAN[0][2],
                               holdout_from: str = HOLDOUT_FROM, shipped_cap: float = LEVERAGE_CAP,
                               window: int = VOL_WINDOW_MONTHS, beta_window: int = BETA_WINDOW_MONTHS) -> dict:
    """Section 28 found min variance and HRP budget in dollars, so a sleeve
    at a constant level moves their mix while inverse vol and risk parity
    hand the unsized mix back, and closed by saying the claim was the
    algebra and the mix. Section 11's result - 1/N first once every sleeve
    is levered to the same risk - was read on sleeves sized by trailing
    estimates, which is a sizing the budget sees too. This runs every rule
    on a fourth panel beside section 28's three: the sleeves at unit
    trailing vol, the shipped sizing with the cap off, every sleeve scaled
    to the same forecast vol so that a dollar of each carries the same
    ex-ante variance and the dollar budget is a risk budget; shown at the
    target, which is the same book, since every rule here is invariant to
    a common scalar (checked: the weights at a target of 1.0 are the weights
    at 10%). Same months, same lookbacks; each rule's weights on the panel,
    its exposure to the raw sleeves - weight times that month's leverage -
    and the exposure mix against the weights it put on the sleeves unsized,
    against its mix on the levels panel, and against its mix under the cap.
    Section 28's three panels come back to the digit.

    Written before it ran:

    7. On the sleeves at unit trailing vol min variance and HRP put under
       25% of the book on the vol sleeve and over 40% on the pairs book at
       both lookbacks, because the vol sleeve's 36-month std under-forecast
       its vol most - the cap bound in every holdout month and the sleeve
       delivered 14.7% at 5x - and their exposure mix in raw-sleeve terms
       sits between the unsized mix and the levels mix: the mean mix is
       within 0.15 of the unsized mean weights on every sleeve and more than
       0.15 from the levels panel's mean mix on at least one, at both
       lookbacks. Inverse vol and risk parity are within 0.10 of the unsized
       weights on the mean mix and their month-by-month gap is under 0.20,
       since the sizing moves inside the window and the levels' exactness
       is gone.
    8. Equal weight on the unit-vol panel is the shipped book with the cap
       off, so its Sharpe over the traded months is below the 5x-capped
       book's at both lookbacks and its vol at least 1.5 points higher; the
       vol sleeve's realised vol on the panel is over 15% against the 10%
       every sleeve was scaled to, the pairs book's under 10%.
    """
    market = market_monthly()
    xsmom = beta_hedged(xsmom_monthly(), market, beta_window)["hedged"].rename("xsmom")
    statarb = statarb_monthly()
    statarb.index = statarb.index.to_period("M").to_timestamp("M")
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    raws = {"statarb": statarb, "volcarry": full, "xsmom": xsmom}
    levels = {n: level_from_first_months(r, seed, target, cap) for n, r in raws.items()}
    since = max(r.index[seed] for r in raws.values())
    raw_panel = pd.DataFrame(raws).dropna().loc[since:]
    fr = frames(volcarry, target=target, window=window, beta_window=beta_window)
    shipped = capped_panel(fr, shipped_cap).loc[since:]
    unit = capped_panel(fr, np.inf).loc[since:]
    leverage = pd.DataFrame({n: f["leverage"] for n, f in fr.items()}).loc[unit.index][raw_panel.columns]
    lev_name, ship_name = f"first {seed} rms levels", f"shipped sizing at {shipped_cap:g}x"
    panels = {"unsized": raw_panel, lev_name: raw_panel * pd.Series(levels), ship_name: shipped, UNIT_VOL_NAME: unit}
    level_vec = pd.Series(levels)[raw_panel.columns]
    # the same sleeves at a target of 1.0, literally unit vol: the weights
    # must be the same, since nothing here sees a common scalar
    unit_one = capped_panel(frames(volcarry, target=1.0, window=window, beta_window=beta_window), np.inf).loc[since:]
    out = {"seed_months": seed, "target": target, "cap": cap, "shipped_cap": shipped_cap, "since": f"{since:%Y-%m}",
           "panel_months": int(len(raw_panel)), "holdout_from": holdout_from, "levels": levels, "window": window,
           "unit_panel": UNIT_VOL_NAME, "lookbacks": {}}
    for lookback in lookbacks:
        paths, held, refused = {}, {}, {}
        for name, panel in panels.items():
            paths[name], held[name], refused[name] = _paths_counting_refusals(panel, lookback)
        _, held_one, refused_one = _paths_counting_refusals(unit_one, lookback)
        traded = paths["unsized"].index
        lev_t = leverage.loc[traded]
        lb = {"traded_from": f"{traded[0]:%Y-%m}", "traded_months": int(len(traded)), "panels": {},
              "solver_refusals": refused, "solver_refusals_at_unit_target": refused_one,
              "sleeve_vols": {name: {c: performance(panels[name].loc[traded, c])["ann_vol"] for c in raw_panel.columns}
                              for name in panels},
              "mean_leverage": {c: float(lev_t[c].mean()) for c in lev_t},
              "max_leverage": {c: float(lev_t[c].max()) for c in lev_t},
              "share_cap_binds": {c: float((lev_t[c] > shipped_cap).mean()) for c in lev_t},
              "exposures": {}}
        for name in panels:
            lb["panels"][name] = _scores_on(paths[name].loc[traded], holdout_from)
        scale_gap = 0.0
        for scheme in paths["unsized"].columns:
            w_raw = _weights_of(held["unsized"], scheme, raw_panel.columns)
            w_lev = _weights_of(held[lev_name], scheme, raw_panel.columns)
            w_ship = _weights_of(held[ship_name], scheme, raw_panel.columns)
            w_unit = _weights_of(held[UNIT_VOL_NAME], scheme, raw_panel.columns)
            w_one = _weights_of(held_one, scheme, raw_panel.columns)
            both = w_unit.notna().all(axis=1) & w_one.notna().all(axis=1)
            if both.any():
                scale_gap = max(scale_gap, float((w_unit[both] - w_one[both]).abs().to_numpy().max()))
            mix_lev = (w_lev * level_vec).div((w_lev * level_vec).sum(axis=1), axis=0)
            e_ship = w_ship * lev_t.clip(upper=shipped_cap)
            mix_ship = e_ship.div(e_ship.sum(axis=1), axis=0)
            e_unit = w_unit * lev_t
            gross = e_unit.sum(axis=1)
            mix_unit = e_unit.div(gross, axis=0)
            mean_mix_unit = {c: float(mix_unit[c].mean()) for c in mix_unit}
            mean_mix_lev = {c: float(mix_lev[c].mean()) for c in mix_lev}
            mean_w_raw = {c: float(w_raw[c].mean()) for c in w_raw}

            def gap(a, b):
                g = (a - b).abs().to_numpy()
                g = g[~np.isnan(g)]
                return (float(g.max()), float(g.mean())) if len(g) else (None, None)

            lb["exposures"][scheme] = {
                "mean_weights_unit": {c: float(w_unit[c].mean()) for c in w_unit},
                "mean_weights_unsized": mean_w_raw,
                "mean_weights_levels": {c: float(w_lev[c].mean()) for c in w_lev},
                "mean_weights_shipped": {c: float(w_ship[c].mean()) for c in w_ship},
                "mean_mix_unit": mean_mix_unit, "mean_mix_levels": mean_mix_lev,
                "mean_mix_shipped": {c: float(mix_ship[c].mean()) for c in mix_ship},
                "mean_exposure_unit": {c: float(e_unit[c].mean()) for c in e_unit},
                "gross_min": float(gross.min()), "gross_max": float(gross.max()), "gross_mean": float(gross.mean()),
                "gross_range": float(gross.max() / gross.min()),
                "mean_mix_gap_unit_vs_unsized": max(abs(mean_mix_unit[c] - mean_w_raw[c]) for c in mean_mix_unit),
                "mean_mix_gap_unit_vs_levels": max(abs(mean_mix_unit[c] - mean_mix_lev[c]) for c in mean_mix_unit),
                "mean_mix_gap_levels_vs_unsized": max(abs(mean_mix_lev[c] - mean_w_raw[c]) for c in mean_mix_unit)}
            for other, m in (("unsized", w_raw), ("levels", mix_lev), ("shipped", mix_ship)):
                mx, mn = gap(mix_unit, m)
                lb["exposures"][scheme][f"max_gap_unit_vs_{other}"] = mx
                lb["exposures"][scheme][f"mean_gap_unit_vs_{other}"] = mn
        lb["unit_target_weight_gap"] = scale_gap
        out["lookbacks"][str(lookback)] = lb
    return out


def size_gate_verdicts(sweep: dict, alloc: dict, saved: dict | None = None) -> dict:
    """The eight predictions. `saved` is the results file, if it has
    section 28, so its four arms, its tape, its three panels and its
    levels can be checked against what was written down."""
    spans = sweep["spans"]
    run_label = sweep["run_span"]
    windows = sorted(int(w) for w in spans[run_label]["windows"])
    ests = list(spans[run_label]["windows"][str(windows[0])])
    sizing = [e for e in ests if e != "month_flat"]
    cells = [(w, e) for w in windows for e in ests]
    sized_cells = [(w, e) for w in windows for e in sizing]
    tape = sweep["tape"]
    lbs = alloc["lookbacks"]
    lev_name = f"first {alloc['seed_months']} rms levels"
    ship_name = f"shipped sizing at {alloc['shipped_cap']:g}x"
    unit = alloc["unit_panel"]

    def cell(span, w, e):
        return spans[span]["windows"][str(w)][e]

    def close(a, b, tol=1e-9):
        return a is not None and b is not None and abs(a - b) < tol

    def opens(w, e):
        return tape[str(w)][e]["size"]["open_months"]

    reproduced = None
    if saved is not None:
        checks = {}
        if "confirmation_sweep" in saved:
            old = saved["confirmation_sweep"]
            checks["section_28_four_arms"] = all(
                close(cell(span, w, e)[arm][k], old["spans"][span]["windows"][str(w)][e][arm][k])
                for span in spans for w, e in cells for arm in old["arms"]
                for k in ("sharpe", "mean_leverage", "max_drawdown", "leverage_into_worst"))
            checks["section_28_run"] = all(
                close(a, b) for w, e in cells for arm in old["arms"]
                for a, b in zip(cell(run_label, w, e)[arm]["leverage_into_each"] + [cell(run_label, w, e)[arm]["net_of_cutting"]],
                                old["spans"][run_label]["windows"][str(w)][e][arm]["leverage_into_each"]
                                + [old["spans"][run_label]["windows"][str(w)][e][arm]["net_of_cutting"]]))
            checks["section_28_tape"] = all(
                close(tape[str(w)][e][arm][k], old["tape"][str(w)][e][arm][k])
                for w, e in cells for arm in old["arms"]
                for k in ("share_open", "share_above_estimator", "max_over_sized", "mean_over_sized", "longest_hold", "sharpe"))
        if "levels_allocator" in saved:
            old = saved["levels_allocator"]
            checks["section_28_three_panels"] = all(
                close(lbs[lb]["panels"][p][part]["schemes"][s][k], old["lookbacks"][lb]["panels"][p][part]["schemes"][s][k])
                for lb in old["lookbacks"] for p in old["lookbacks"][lb]["panels"]
                for part in old["lookbacks"][lb]["panels"][p] for s in old["lookbacks"][lb]["panels"][p][part]["schemes"]
                for k in ("sharpe", "ann_vol", "max_drawdown"))
            checks["section_28_weights"] = all(
                close(lbs[lb]["exposures"][s]["mean_weights_" + which][c], old["lookbacks"][lb]["exposures"][s]["mean_weights_" + which][c])
                for lb in old["lookbacks"] for s in old["lookbacks"][lb]["exposures"] for which in ("unsized", "levels", "shipped")
                for c in old["lookbacks"][lb]["exposures"][s]["mean_weights_" + which])
            checks["section_28_levels"] = all(close(alloc["levels"][n], old["levels"][n]) for n in old["levels"])
        if "honest_level" in saved:
            checks["section_26_level"] = close(alloc["levels"]["volcarry"], saved["honest_level"]["level_first"])
        reproduced = checks or None

    raw = {span: spans[span]["raw"] for span in spans}
    hold = "2025 holdout"
    v = {"windows": windows, "estimators": ests, "arms": sweep["arms"], "sigmas": sweep["sigmas"],
         "defer_months": sweep["defer_months"], "run": sweep["run"], "after": sweep["after"], "reproduced": reproduced,
         "raw": raw,
         "sharpe": {span: {w: {e: {arm: cell(span, w, e)[arm]["sharpe"] for arm in sweep["arms"]} for e in ests}
                           for w in windows} for span in spans},
         "run_table": {w: {e: {arm: {k: cell(run_label, w, e)[arm][k] for k in
                                     ("leverage_into_each", "cuts_after_each_loss", "saved_over_run", "given_back_after",
                                      "net_of_cutting", "sharpe", "max_drawdown", "over_sized_into_first")}
                               for arm in sweep["arms"]} for e in ests} for w in windows},
         "tape": {w: {e: {arm: {k: tape[str(w)][e][arm][k] for k in
                                ("share_open", "share_refused", "share_above_estimator", "mean_over_sized",
                                 "max_over_sized", "max_over_sized_month", "longest_hold", "sharpe", "ann_vol", "max_drawdown")}
                          for arm in sweep["arms"]} for e in ests} for w in windows},
         "size_open_months": {w: {e: opens(w, e) for e in ests} for w in windows},
         "size_large_losses": {w: {e: {k: tape[str(w)][e]["size"][k] for k in ("large_losses", "share_large_loss", "share_loss")}
                                   for e in ests} for w in windows},
         "worst": {span: {w: {e: {arm: {k: cell(span, w, e)[arm][k] for k in
                                        ("leverage_into_worst", "worst_month_return", "own_cut", "max_drawdown", "cut_after_worst_refused")}
                                  for arm in sweep["arms"]} for e in ests} for w in windows} for span in spans if span != run_label}}

    def into(span, w, e, arm):
        return cell(span, w, e)[arm]["leverage_into_worst"]

    # 1. the size gate in 2008 is the sign gate
    v["size_into_sep_oct_is_sign_count"] = sum(
        all(close(cell(run_label, w, e)["size"]["leverage_into_each"][i], cell(run_label, w, e)["sign"]["leverage_into_each"][i])
            for i in (0, 1)) for w, e in cells)
    v["size_into_nov_dec_is_sized_count"] = sum(
        all(close(cell(run_label, w, e)["size"]["leverage_into_each"][i], cell(run_label, w, e)["sized"]["leverage_into_each"][i])
            for i in (2, 3)) for w, e in cells)
    v["size_2008_is_sign_count"] = sum(
        all(close(cell(run_label, w, e)["size"][k], cell(run_label, w, e)["sign"][k]) for k in ("net_of_cutting", "sharpe", "max_drawdown"))
        for w, e in cells)
    v["size_2008_differs_from_sign_at"] = [f"{e} {w}" for w, e in cells if not all(
        close(cell(run_label, w, e)["size"][k], cell(run_label, w, e)["sign"][k]) for k in ("net_of_cutting", "sharpe", "max_drawdown"))]
    # 2. March 2020, the holdout, 2022
    v["size_opens_into_march_2020_count"] = sum("2020-03" in opens(w, e) for w, e in cells)
    v["size_opens_into_april_2020_count"] = sum("2020-04" in opens(w, e) for w, e in cells)
    v["size_opens_into_march_2022_count"] = sum("2022-03" in opens(w, e) for w, e in cells)
    v["size_into_march_above_sized_count"] = sum(into("2020", w, e, "size") > into("2020", w, e, "sized") * (1 + 1e-9) for w, e in sized_cells)
    v["size_6mo_std_into_march_2020"] = into("2020", 6, "std", "size")
    v["size_6mo_std_into_march_at_cap"] = bool(into("2020", 6, "std", "size") >= sweep["cap"] - 1e-9)
    v["size_6mo_std_march_2020_return"] = cell("2020", 6, "std")["size"]["worst_month_return"]
    v["size_6mo_std_march_2020_under_minus_25pct"] = bool(cell("2020", 6, "std")["size"]["worst_month_return"] <= -0.25)
    v["size_2020_sharpe_below_sign_count"] = sum(cell("2020", w, e)["size"]["sharpe"] < cell("2020", w, e)["sign"]["sharpe"] for w, e in sized_cells)
    v["size_2020_drawdown_deepest_count"] = sum(
        all(cell("2020", w, e)["size"]["max_drawdown"] <= cell("2020", w, e)[arm]["max_drawdown"] + 1e-12 for arm in sweep["arms"])
        for w, e in cells)
    v["size_april_at_or_above_sign_everywhere"] = all(into(hold, w, e, "size") >= into(hold, w, e, "sign") - 1e-9 for w, e in cells)
    v["size_april_above_sign_count"] = sum(into(hold, w, e, "size") > into(hold, w, e, "sign") * (1 + 1e-9) for w, e in cells)
    v["size_april_at_cap_count"] = sum(into(hold, w, e, "size") >= sweep["cap"] - 1e-9 for w, e in cells)
    v["size_april_loss_at_or_below_sign_everywhere"] = all(
        cell(hold, w, e)["size"]["worst_month_return"] <= cell(hold, w, e)["sign"]["worst_month_return"] + 1e-12 for w, e in cells)
    v["size_holdout_sharpe_is_raw_count"] = sum(abs(cell(hold, w, e)["size"]["sharpe"] - raw[hold]["sharpe"]) < 0.005 for w, e in cells)
    v["size_2022_within_0.10_of_raw_everywhere"] = all(abs(cell("2022", w, e)["size"]["sharpe"] - raw["2022"]["sharpe"]) < 0.10 for w, e in cells)
    v["april_leverage"] = {arm: {w: {e: into(hold, w, e, arm) for e in ests} for w in windows} for arm in sweep["arms"]}
    v["march_2020_leverage"] = {arm: {w: {e: into("2020", w, e, arm) for e in ests} for w in windows} for arm in sweep["arms"]}
    # 3. the whole frame, the size gate
    v["size_share_open_under_3pct_everywhere"] = all(tape[str(w)][e]["size"]["share_open"] < 0.03 for w, e in cells)
    v["size_share_open_band"] = [min(tape[str(w)][e]["size"]["share_open"] for w, e in cells),
                                 max(tape[str(w)][e]["size"]["share_open"] for w, e in cells)]
    v["size_opens_nov_dec_2008_apr_2020_count"] = sum(all(m in opens(w, e) for m in ("2008-11", "2008-12", "2020-04")) for w, e in cells)
    v["size_opens_into_excluded_months_count"] = sum(any(m in opens(w, e) for m in ("2007-08", "2020-03", "2022-03", "2024-09")) for w, e in cells)
    v["size_above_share_over_70pct_count"] = sum(tape[str(w)][e]["size"]["share_above_estimator"] >= 0.70 for w, e in cells)
    v["size_above_share_at_or_over_sign_everywhere"] = all(
        tape[str(w)][e]["size"]["share_above_estimator"] >= tape[str(w)][e]["sign"]["share_above_estimator"] for w, e in cells)
    v["size_never_below_sign_everywhere"] = all(tape[str(w)][e]["size"]["mean_over_sized"] >= tape[str(w)][e]["sign"]["mean_over_sized"] - 1e-12
                                                for w, e in cells)
    v["size_longest_hold_30_or_more_everywhere"] = all(tape[str(w)][e]["size"]["longest_hold"] >= 30 for w, e in cells)
    v["size_longest_hold_band"] = [min(tape[str(w)][e]["size"]["longest_hold"] for w, e in cells),
                                   max(tape[str(w)][e]["size"]["longest_hold"] for w, e in cells)]
    v["max_over_sized"] = {arm: max(tape[str(w)][e][arm]["max_over_sized"] for w, e in cells) for arm in sweep["arms"] if arm != "sized"}
    v["size_max_over_sized_over_4_somewhere"] = bool(v["max_over_sized"]["size"] > 4.0)
    v["size_tape_sharpe_within_0.15_of_sized_everywhere"] = all(
        abs(tape[str(w)][e]["size"]["sharpe"] - tape[str(w)][e]["sized"]["sharpe"]) < 0.15 for w, e in cells)
    v["size_tape_vol_over_sized"] = {w: {e: tape[str(w)][e]["size"]["ann_vol"] / tape[str(w)][e]["sized"]["ann_vol"] for e in ests} for w in windows}
    v["size_tape_vol_10_to_60pct_higher_everywhere"] = all(1.10 <= v["size_tape_vol_over_sized"][w][e] <= 1.60 for w, e in cells)
    # 4. the two-month deferral in 2008
    d2 = "deferred2"
    v["deferred2_oct_nov_at_sep_everywhere"] = all(
        all(close(cell(run_label, w, e)[d2]["leverage_into_each"][i], cell(run_label, w, e)[d2]["leverage_into_each"][0]) for i in (1, 2))
        for w, e in cells)
    v["deferred2_sep_is_sized_everywhere"] = all(
        close(cell(run_label, w, e)[d2]["leverage_into_each"][0], cell(run_label, w, e)["sized"]["leverage_into_each"][0]) for w, e in cells)
    v["deferred2_dec_is_sized_everywhere"] = all(
        close(cell(run_label, w, e)[d2]["leverage_into_each"][3], cell(run_label, w, e)["sized"]["leverage_into_each"][3]) for w, e in cells)
    v["deferred2_saved_zero_everywhere"] = all(abs(cell(run_label, w, e)[d2]["saved_over_run"]) < 1e-12 for w, e in cells)
    v["deferred2_net_is_minus_sized_giveback_everywhere"] = all(
        close(cell(run_label, w, e)[d2]["net_of_cutting"], -cell(run_label, w, e)["sized"]["given_back_after"]) for w, e in cells)
    v["deferred2_net_below_deferred_everywhere"] = all(
        cell(run_label, w, e)[d2]["net_of_cutting"] < cell(run_label, w, e)["deferred"]["net_of_cutting"] for w, e in sized_cells)
    v["deferred2_net_above_sign_everywhere"] = all(
        cell(run_label, w, e)[d2]["net_of_cutting"] > cell(run_label, w, e)["sign"]["net_of_cutting"] for w, e in sized_cells)
    v["deferred2_2008_sharpe_below_deferred_count"] = sum(
        cell(run_label, w, e)[d2]["sharpe"] < cell(run_label, w, e)["deferred"]["sharpe"] for w, e in sized_cells)
    # 5. 2020 and the holdout, the two-month deferral
    v["deferred2_cut_after_march_refused_count"] = sum(cell("2020", w, e)[d2]["cut_after_worst_refused"] for w, e in cells)
    v["deferred2_2020_sharpe_above_deferred_everywhere"] = all(
        cell("2020", w, e)[d2]["sharpe"] > cell("2020", w, e)["deferred"]["sharpe"] for w, e in sized_cells)
    v["deferred2_2020_sharpe_above_deferred_count"] = sum(
        cell("2020", w, e)[d2]["sharpe"] > cell("2020", w, e)["deferred"]["sharpe"] for w, e in sized_cells)
    v["deferred2_2020_above_sized_count"] = sum(cell("2020", w, e)[d2]["sharpe"] > cell("2020", w, e)["sized"]["sharpe"] for w, e in sized_cells)
    v["deferred2_april_2025_is_sized_everywhere"] = all(close(into(hold, w, e, d2), into(hold, w, e, "sized")) for w, e in cells)
    v["deferred2_cut_after_april_refused_count"] = sum(cell(hold, w, e)[d2]["cut_after_worst_refused"] for w, e in cells)
    v["deferred2_holdout_sharpe_at_or_above_deferred_everywhere"] = all(
        cell(hold, w, e)[d2]["sharpe"] >= cell(hold, w, e)["deferred"]["sharpe"] - 1e-12 for w, e in sized_cells)
    v["deferred2_holdout_sharpe_at_or_above_deferred_count"] = sum(
        cell(hold, w, e)[d2]["sharpe"] >= cell(hold, w, e)["deferred"]["sharpe"] - 1e-12 for w, e in sized_cells)
    # 6. the whole frame, the two-month deferral
    v["deferred2_above_share_30_to_50_everywhere"] = all(0.30 <= tape[str(w)][e][d2]["share_above_estimator"] <= 0.50 for w, e in cells)
    v["deferred2_above_share_band"] = [min(tape[str(w)][e][d2]["share_above_estimator"] for w, e in cells),
                                       max(tape[str(w)][e][d2]["share_above_estimator"] for w, e in cells)]
    v["deferred2_above_share_over_deferred_everywhere"] = all(
        tape[str(w)][e][d2]["share_above_estimator"] > tape[str(w)][e]["deferred"]["share_above_estimator"] for w, e in cells)
    v["deferred2_above_share_under_sign_everywhere"] = all(
        tape[str(w)][e][d2]["share_above_estimator"] < tape[str(w)][e]["sign"]["share_above_estimator"] for w, e in cells)
    v["deferred2_longest_hold_2_everywhere"] = all(tape[str(w)][e][d2]["longest_hold"] == 2 for w, e in cells)
    v["deferred2_mean_over_sized_under_1.10_everywhere"] = all(tape[str(w)][e][d2]["mean_over_sized"] < 1.10 for w, e in cells)
    v["deferred2_max_over_at_or_above_deferred_everywhere"] = all(
        tape[str(w)][e][d2]["max_over_sized"] >= tape[str(w)][e]["deferred"]["max_over_sized"] - 1e-12 for w, e in cells)
    v["deferred2_max_over_under_3_everywhere"] = all(tape[str(w)][e][d2]["max_over_sized"] < 3.0 for w, e in cells)
    # 7. the allocator on sleeves at unit trailing vol: the weights
    dollar = ("min variance", "HRP")
    risk = ("inverse vol", "risk parity")
    v["unit_weights"] = {lb: {s: d["exposures"][s]["mean_weights_unit"] for s in d["exposures"]} for lb, d in lbs.items()}
    v["unit_mix"] = {lb: {s: d["exposures"][s]["mean_mix_unit"] for s in d["exposures"]} for lb, d in lbs.items()}
    v["unit_mix_gaps"] = {lb: {s: {k: d["exposures"][s][k] for k in
                                   ("mean_mix_gap_unit_vs_unsized", "mean_mix_gap_unit_vs_levels", "mean_mix_gap_levels_vs_unsized",
                                    "max_gap_unit_vs_unsized", "mean_gap_unit_vs_unsized", "max_gap_unit_vs_levels", "max_gap_unit_vs_shipped")}
                               for s in d["exposures"]} for lb, d in lbs.items()}
    v["unit_minvar_hrp_vol_under_25pct_everywhere"] = all(d["exposures"][s]["mean_weights_unit"]["volcarry"] < 0.25 for d in lbs.values() for s in dollar)
    v["unit_minvar_hrp_pairs_over_40pct_everywhere"] = all(d["exposures"][s]["mean_weights_unit"]["statarb"] > 0.40 for d in lbs.values() for s in dollar)
    v["unit_minvar_hrp_mix_within_0.15_of_unsized_everywhere"] = all(
        d["exposures"][s]["mean_mix_gap_unit_vs_unsized"] < 0.15 for d in lbs.values() for s in dollar)
    v["unit_minvar_hrp_mix_over_0.15_from_levels_everywhere"] = all(
        d["exposures"][s]["mean_mix_gap_unit_vs_levels"] > 0.15 for d in lbs.values() for s in dollar)
    v["unit_minvar_hrp_between_unsized_and_levels_everywhere"] = all(
        d["exposures"][s]["mean_mix_gap_unit_vs_unsized"] < d["exposures"][s]["mean_mix_gap_levels_vs_unsized"]
        for d in lbs.values() for s in dollar)
    v["unit_invvol_rp_mean_mix_within_0.10_of_unsized_everywhere"] = all(
        d["exposures"][s]["mean_mix_gap_unit_vs_unsized"] < 0.10 for d in lbs.values() for s in risk)
    v["unit_invvol_rp_max_gap_under_0.20_everywhere"] = all(
        d["exposures"][s]["max_gap_unit_vs_unsized"] is not None and d["exposures"][s]["max_gap_unit_vs_unsized"] < 0.20
        for d in lbs.values() for s in risk)
    v["unit_target_weight_gap"] = {lb: d["unit_target_weight_gap"] for lb, d in lbs.items()}
    v["unit_weights_invariant_to_target"] = all(d["unit_target_weight_gap"] < 1e-3 for d in lbs.values())
    v["solver_refusals"] = {lb: d["solver_refusals"] for lb, d in lbs.items()}
    # 8. the scores on the unit-vol panel
    v["unit_scores"] = {lb: {p: {s: {k: r[k] for k in ("sharpe", "ann_vol", "max_drawdown")} for s, r in d["panels"][p]["all"]["schemes"].items()}
                             for p in d["panels"]} for lb, d in lbs.items()}
    v["unit_sleeve_vols"] = {lb: d["sleeve_vols"] for lb, d in lbs.items()}
    v["unit_mean_leverage"] = {lb: d["mean_leverage"] for lb, d in lbs.items()}
    v["unit_share_cap_binds"] = {lb: d["share_cap_binds"] for lb, d in lbs.items()}
    v["unit_equal_weight_sharpe_below_capped_everywhere"] = all(
        d["panels"][unit]["all"]["schemes"]["equal weight"]["sharpe"] < d["panels"][ship_name]["all"]["schemes"]["equal weight"]["sharpe"]
        for d in lbs.values())
    v["unit_equal_weight_vol_1.5pts_higher_everywhere"] = all(
        d["panels"][unit]["all"]["schemes"]["equal weight"]["ann_vol"] - d["panels"][ship_name]["all"]["schemes"]["equal weight"]["ann_vol"] >= 0.015
        for d in lbs.values())
    v["unit_vol_sleeve_vol_over_15pct_everywhere"] = all(d["sleeve_vols"][unit]["volcarry"] > 0.15 for d in lbs.values())
    v["unit_pairs_vol_under_10pct_everywhere"] = all(d["sleeve_vols"][unit]["statarb"] < 0.10 for d in lbs.values())
    v["sized_cells"], v["cells"] = len(sized_cells), len(cells)
    return v


def print_size_gate(sweep: dict, alloc: dict, v: dict) -> None:
    run_label = sweep["run_span"]
    print(f"\nTHE GATE ON THE SIZE OF THE LOSS, AND THE TWO-MONTH DEFERRAL   the sleeve alone at {sweep['target']:.0%} / {sweep['cap']:.0f}x; "
          f"the size gate waits for {sweep['losses']} losses each over {sweep['sigmas']:g} estimator-sigma month, the second deferral "
          f"{sweep['defer_months']} months")
    if v["reproduced"] is not None:
        print("   given back from the file: " + ", ".join(f"{k} {'yes' if ok else 'NO'}" for k, ok in v["reproduced"].items()))
    for w in v["windows"]:
        raw = v["raw"][run_label]
        print(f"\n   {run_label} at the {w}-month frame, raw Sharpe {raw['sharpe']:+.2f}: leverage into each month and the cut after it; "
              "what the cuts saved and gave back")
        print(f"{'row':>12} {'arm':>9} " + " ".join(f"{m:>7} {'cut':>4}" for m in sweep["run"] + [sweep["after"]])
              + f" {'saved':>7} {'back':>7} {'net':>7} {'Sharpe':>7} {'maxDD':>7}")
        for e in v["estimators"]:
            c = sweep["spans"][run_label]["windows"][str(w)][e]
            for arm in sweep["arms"]:
                r = c[arm]
                print(f"{e if arm == 'sized' else '':>12} {arm:>9} " + " ".join(
                    f"{p['leverage_into']:>6.2f}x {p['cut_after']:>4.0%}" for p in r["path"])
                      + f" {r['saved_over_run']:>+7.1%} {r['given_back_after']:>+7.1%} {r['net_of_cutting']:>+7.1%} "
                      f"{r['sharpe']:>+7.2f} {r['max_drawdown']:>7.1%}")
    for span in sweep["spans"]:
        if span == run_label:
            continue
        raw = v["raw"][span]
        print(f"\n   {span}: {raw['first']} to {raw['last']}, raw Sharpe {raw['sharpe']:+.2f}, worst {raw['worst_month_name']} "
              f"at {raw['worst_month']:+.2%}")
        print(f"{'window':>7} {'row':>12} " + " ".join(f"{arm + ' in':>12} {'cut':>5} {'Sh':>6} {'DD':>6}" for arm in sweep["arms"]))
        for w in v["windows"]:
            for e in v["estimators"]:
                c = sweep["spans"][span]["windows"][str(w)][e]
                print(f"{w:>5}mo {e:>12} " + " ".join(
                    f"{c[arm]['leverage_into_worst']:>11.2f}x "
                    + (f"{c[arm]['own_cut']:>5.0%}" if c[arm]["own_cut"] is not None else f"{'-':>5}")
                    + f" {c[arm]['sharpe']:>+6.2f} {c[arm]['max_drawdown']:>6.1%}" for arm in sweep["arms"]))
    print("\n   the whole frame: how often each rule opens and refuses, how often and how far it holds the sleeve above the estimator")
    print(f"{'window':>7} {'row':>12} {'arm':>9} {'opens':>6} {'refuse':>7} {'above':>6} {'mean':>5} {'max':>5} {'when':>8} {'run':>4} {'Sharpe':>7} {'vol':>6} {'maxDD':>7}")
    for w in v["windows"]:
        for e in v["estimators"]:
            for arm in sweep["arms"]:
                t = sweep["tape"][str(w)][e][arm]
                print(f"{w:>5}mo {e:>12} {arm:>9} {t['share_open']:>6.1%} {t['share_refused']:>7.1%} {t['share_above_estimator']:>6.1%} "
                      f"{t['mean_over_sized']:>5.2f} {t['max_over_sized']:>5.2f} {t['max_over_sized_month']:>8} {t['longest_hold']:>4} "
                      f"{t['sharpe']:>+7.2f} {t['ann_vol']:>6.1%} {t['max_drawdown']:>7.1%}")
            t = sweep["tape"][str(w)][e]["size"]
            print(f"{'':>7} {'':>12} {'':>9} large losses {t['large_losses']} of {sweep['tape'][str(w)][e]['months']} "
                  f"({t['share_large_loss']:.1%}; losses {t['share_loss']:.1%}); the size gate opened into " + ", ".join(t["open_months"]))
    print(f"\nTHE ALLOCATOR ON SLEEVES AT UNIT TRAILING VOL   from {alloc['since']}, {alloc['panel_months']} months; the shipped "
          f"{alloc['window']}-month sizing with no cap, beside section 28's three panels")
    for lb, d in alloc["lookbacks"].items():
        print(f"\n   {lb}-month lookback, traded from {d['traded_from']}, {d['traded_months']} months: Sharpe on all traded months / on the holdout, "
              "and the vol")
        schemes = list(next(iter(d["panels"].values()))["all"]["schemes"])
        print(f"{'panel':>26} " + " ".join(f"{s[:12]:>22}" for s in schemes))
        for p, sc in d["panels"].items():
            print(f"{p:>26} " + " ".join(f"{sc['all']['schemes'][s]['sharpe']:>+6.2f} {sc['holdout']['schemes'][s]['sharpe']:>+6.2f} "
                                         f"{sc['all']['schemes'][s]['ann_vol']:>7.1%}" for s in schemes))
        refusals = {s: n for s, n in d["solver_refusals"][alloc["unit_panel"]].items() if n}
        print(f"{'sleeve vols on the unit panel':>26} " + ", ".join(f"{c} {x:.1%}" for c, x in d["sleeve_vols"][alloc["unit_panel"]].items())
              + "; mean leverage " + ", ".join(f"{c} {x:.2f}x" for c, x in d["mean_leverage"].items())
              + "; the cap binds " + ", ".join(f"{c} {x:.0%}" for c, x in d["share_cap_binds"].items())
              + (f"; solver refusals {refusals}" if refusals else ""))
        print(f"{'weights, pairs / vol / mom':>26}  {'unsized':>20} {'levels':>20} {'shipped 5x':>20} {'unit vol':>20}   "
              f"{'unit mix':>20} {'gap to unsized':>14} {'to levels':>10} {'max monthly':>11}")
        for s, x in d["exposures"].items():
            def trio(m):
                return " / ".join(f"{m[c]:.0%}" for c in ("statarb", "volcarry", "xsmom"))
            mx = x["max_gap_unit_vs_unsized"]
            print(f"{s:>26}  {trio(x['mean_weights_unsized']):>20} {trio(x['mean_weights_levels']):>20} {trio(x['mean_weights_shipped']):>20} "
                  f"{trio(x['mean_weights_unit']):>20}   {trio(x['mean_mix_unit']):>20} {x['mean_mix_gap_unit_vs_unsized']:>14.2f} "
                  f"{x['mean_mix_gap_unit_vs_levels']:>10.2f} {(f'{mx:.2f}' if mx is not None else '-'):>11}")
        print(f"{'unit target weight gap':>26}  {d['unit_target_weight_gap']:.1e}")
    print("\n   the predictions:")
    print(f"   1. size gate in 2008: into Sep and Oct the sign gate's at {v['size_into_sep_oct_is_sign_count']} of {v['cells']}; into Nov and Dec "
          f"the sized row's at {v['size_into_nov_dec_is_sized_count']}; net, Sharpe and drawdown the sign gate's at {v['size_2008_is_sign_count']}"
          + (f" (differs at {', '.join(v['size_2008_differs_from_sign_at'])})" if v["size_2008_differs_from_sign_at"] else ""))
    print(f"   2. opens into March 2020 at {v['size_opens_into_march_2020_count']} cells, into April 2020 at {v['size_opens_into_april_2020_count']}, "
          f"into March 2022 at {v['size_opens_into_march_2022_count']}; into March 2020 above sized at {v['size_into_march_above_sized_count']} of "
          f"{v['sized_cells']}; 6mo std into March {v['size_6mo_std_into_march_2020']:.2f}x, at the cap: {v['size_6mo_std_into_march_at_cap']}, "
          f"March {v['size_6mo_std_march_2020_return']:+.1%}, under -25%: {v['size_6mo_std_march_2020_under_minus_25pct']}; 2020 Sharpe below "
          f"the sign gate's at {v['size_2020_sharpe_below_sign_count']} of {v['sized_cells']}; deepest 2020 drawdown at "
          f"{v['size_2020_drawdown_deepest_count']} of {v['cells']}; April 2025 at or above the sign gate's everywhere: "
          f"{v['size_april_at_or_above_sign_everywhere']} (above at {v['size_april_above_sign_count']}), at the cap at {v['size_april_at_cap_count']}; "
          f"April loss at or below the sign gate's: {v['size_april_loss_at_or_below_sign_everywhere']}; holdout Sharpe the raw at "
          f"{v['size_holdout_sharpe_is_raw_count']}; 2022 within 0.10 of the raw: {v['size_2022_within_0.10_of_raw_everywhere']}")
    print(f"   3. size gate opens under 3% everywhere: {v['size_share_open_under_3pct_everywhere']} ({v['size_share_open_band'][0]:.1%} to "
          f"{v['size_share_open_band'][1]:.1%}); Nov and Dec 2008 and Apr 2020 at {v['size_opens_nov_dec_2008_apr_2020_count']}, an excluded month at "
          f"{v['size_opens_into_excluded_months_count']}; above the estimator 70%+ at {v['size_above_share_over_70pct_count']}, at or over the sign "
          f"gate's everywhere: {v['size_above_share_at_or_over_sign_everywhere']}; longest hold 30+ everywhere: "
          f"{v['size_longest_hold_30_or_more_everywhere']} ({v['size_longest_hold_band'][0]} to {v['size_longest_hold_band'][1]}); max over sized "
          + ", ".join(f"{a} {m:.2f}" for a, m in v["max_over_sized"].items()) + f"; size over 4: {v['size_max_over_sized_over_4_somewhere']}; "
          f"frame Sharpe within 0.15: {v['size_tape_sharpe_within_0.15_of_sized_everywhere']}; vol 10-60% higher: "
          f"{v['size_tape_vol_10_to_60pct_higher_everywhere']}")
    print(f"   4. two-month deferral: Oct and Nov at Sep's everywhere: {v['deferred2_oct_nov_at_sep_everywhere']}, Dec the sized row's: "
          f"{v['deferred2_dec_is_sized_everywhere']}, saved zero: {v['deferred2_saved_zero_everywhere']}, net is minus the sized give-back: "
          f"{v['deferred2_net_is_minus_sized_giveback_everywhere']}; net below the one-month's: {v['deferred2_net_below_deferred_everywhere']}, "
          f"above the sign gate's: {v['deferred2_net_above_sign_everywhere']}; 2008 Sharpe below the one-month's at "
          f"{v['deferred2_2008_sharpe_below_deferred_count']} of {v['sized_cells']}")
    print(f"   5. cut after March 2020 refused at {v['deferred2_cut_after_march_refused_count']} of {v['cells']}; 2020 Sharpe above the one-month's "
          f"everywhere: {v['deferred2_2020_sharpe_above_deferred_everywhere']} ({v['deferred2_2020_sharpe_above_deferred_count']} of "
          f"{v['sized_cells']}), above sized at {v['deferred2_2020_above_sized_count']}; April 2025 the sized row's: "
          f"{v['deferred2_april_2025_is_sized_everywhere']}, cut after it refused at {v['deferred2_cut_after_april_refused_count']}; holdout Sharpe "
          f"at or above the one-month's everywhere: {v['deferred2_holdout_sharpe_at_or_above_deferred_everywhere']} "
          f"({v['deferred2_holdout_sharpe_at_or_above_deferred_count']} of {v['sized_cells']})")
    print(f"   6. two-month deferral above the estimator 30-50% everywhere: {v['deferred2_above_share_30_to_50_everywhere']} "
          f"({v['deferred2_above_share_band'][0]:.0%} to {v['deferred2_above_share_band'][1]:.0%}), over the one-month's: "
          f"{v['deferred2_above_share_over_deferred_everywhere']}, under the sign gate's: {v['deferred2_above_share_under_sign_everywhere']}; "
          f"longest hold 2 everywhere: {v['deferred2_longest_hold_2_everywhere']}; mean over sized under 1.10: "
          f"{v['deferred2_mean_over_sized_under_1.10_everywhere']}; max over at or above the one-month's: "
          f"{v['deferred2_max_over_at_or_above_deferred_everywhere']}, under 3: {v['deferred2_max_over_under_3_everywhere']}")
    print(f"   7. min variance and HRP on the unit panel: vol sleeve under 25%: {v['unit_minvar_hrp_vol_under_25pct_everywhere']}, pairs over 40%: "
          f"{v['unit_minvar_hrp_pairs_over_40pct_everywhere']}; mix within 0.15 of unsized: {v['unit_minvar_hrp_mix_within_0.15_of_unsized_everywhere']}, "
          f"over 0.15 from the levels: {v['unit_minvar_hrp_mix_over_0.15_from_levels_everywhere']}, between the two: "
          f"{v['unit_minvar_hrp_between_unsized_and_levels_everywhere']}; inverse vol and risk parity within 0.10 of unsized: "
          f"{v['unit_invvol_rp_mean_mix_within_0.10_of_unsized_everywhere']}, monthly gap under 0.20: {v['unit_invvol_rp_max_gap_under_0.20_everywhere']}; "
          f"weights invariant to the target: {v['unit_weights_invariant_to_target']}")
    print(f"   8. equal weight on the unit panel below the capped book's Sharpe: {v['unit_equal_weight_sharpe_below_capped_everywhere']}, vol 1.5 points "
          f"higher: {v['unit_equal_weight_vol_1.5pts_higher_everywhere']}; vol sleeve over 15%: {v['unit_vol_sleeve_vol_over_15pct_everywhere']}, "
          f"pairs under 10%: {v['unit_pairs_vol_under_10pct_everywhere']}")


# ---------- section 30: the size gate at half and two sigmas, a cut that stops short of the ask, and the unit panel on the seen span ----------

# the size gate's threshold beside section 29's one sigma
THRESHOLD_SIGMAS = {"size_half": 0.5, "size_two": 2.0}
# the partial cut: to the midpoint, or by half and no further than the ask
PARTIAL_FRACTION = 0.5
# the sized row, the sign gate, section 29's size gate, the gate at half and two sigmas, and the two partial cuts on the sign gate
THRESHOLD_ARMS = ("sized", "sign", "size", "size_half", "size_two", "midpoint", "halved")
# the months the sign gate's openings are read at: the three pairs section 29's gate opened into, the two it was built not
# to (a crash after a basis point, a basis point after a basis point) and the one before the holdout's loss
THRESHOLD_MONTHS = ("2008-11", "2008-12", "2020-03", "2020-04", "2022-03", "2024-09")
# the sigmas the openings are counted at
THRESHOLD_GRID = tuple(round(0.1 * k, 1) for k in range(1, 31))
# the lookbacks section 11 and section 19 were read at
SEEN_LOOKBACKS = LOOKBACKS


def _threshold_arms(full: pd.Series, own: pd.DataFrame, cap: float, losses: int, sigmas: float,
                    thresholds: dict, fraction: float) -> dict:
    """The seven arms on one frame: the sized row, the sign gate, section
    29's size gate, the size gate at each threshold in `thresholds`, and
    the sign gate cut to the midpoint and by a fixed fraction."""
    sized = own["leverage"].clip(upper=cap)
    sign = wait_for_second_loss(full, sized, losses)
    arms = {"sized": pd.DataFrame({"leverage": sized, "open": False, "refused": False}), "sign": sign,
            "size": wait_for_large_losses(own["raw"], own["vol"], sized, losses, sigmas)}
    for name, s in thresholds.items():
        arms[name] = wait_for_large_losses(own["raw"], own["vol"], sized, losses, s)
    arms["midpoint"] = partial_cut(sized, sign["open"], fraction, "midpoint")
    arms["halved"] = partial_cut(sized, sign["open"], fraction, "fixed")
    return arms


def threshold_gate_sweep(volcarry: pd.Series, spans=SECOND_LOSS_SPANS, run=LOSS_RUN,
                         windows=SECOND_LOSS_WINDOWS, estimators: dict | None = None,
                         losses: int = SECOND_LOSS, sigmas: float = SIZE_GATE_SIGMAS,
                         thresholds: dict | None = None, fraction: float = PARTIAL_FRACTION,
                         cap: float = KEPT_MEAN[0][2], target: float = KEPT_MEAN[0][1]) -> dict:
    """Section 29 ran the gate on the size of the loss at one sigma and
    closed on two things it had not run. The threshold: whether at two
    sigmas any pair but 2008's is left, whether at a half the gate is the
    sign gate's eleven less its basis-point pairs, and whether any
    threshold opens into March 2020 on a January of -0.11% without
    opening into March 2022 on a January of -0.01%. And the cut itself:
    every confirmation rule in sections 27 to 29 refuses and then passes
    the estimator's own ask, and a rule that cuts to the midpoint, or by
    a fixed fraction, when the gate opens had not been run. This runs the
    size gate at half and two sigmas beside section 29's one, and the
    sign gate - the gate with an opening in every span - cut to the
    midpoint between what the sleeve ran and the ask, and cut by half and
    no further than the ask; on the same six rows, two frames and four
    spans, with the whole frame read as sections 28 and 29 read it. The
    sized row, the sign gate and the one-sigma gate come back to the
    digit before anything new is read.

    Written before it ran:

    1. Half a sigma is the sign gate in 2008 to the digit at all twelve
       cells, since every pair of 2008 was over a sigma-month. At two
       sigmas October 2008's -1.18% is under two estimator-sigma months at
       eleven cells or more - between 1.0 and 1.9 sigma-months everywhere
       but the 6-month flat root, where it is 2.0 - so the two-sigma gate
       does not open into November or December at those cells, carries
       September's leverage through December, saves nothing and gives
       nothing back (net of cutting zero), its 2008 Sharpe is above the
       sign gate's at every sizing cell and its 2008 drawdown the deepest
       of the seven arms at every cell, -33% or worse on the 6-month std.
    2. The largest sigma that opens into March 2020 is January's -0.11%
       in sigma-months, between 0.3 and 0.8 on every sizing row; the
       largest that opens into March 2022 is under 0.1 on every row. So
       on every row there is a band of thresholds that opens into March
       2020 and not March 2022, and half a sigma is inside it at four
       cells or more: the half-sigma gate opens into March 2020 at four
       cells or more and into March 2022 at none; wherever it opens into
       March its leverage into March is the sized row's to the digit, and
       its 2020 drawdown is between the sized row's and the one-sigma
       gate's at every sizing cell.
    3. On the whole frame the half-sigma gate opens into 4 to 10 of the
       frame's months at every cell - the sign gate's eleven less March
       2022 and at least one more - and the two-sigma gate into April 2020
       at six cells or fewer and nothing else, so at six cells or more it
       never opens in nineteen years and is the highest leverage any
       estimate has asked for since the frame began: above the estimator
       in 90% of months or more at those cells, its mean over the
       estimator above the one-sigma gate's at every cell, its frame
       drawdown the deepest of the seven arms at every cell, and its frame
       Sharpe within 0.25 of the sized row's at every cell, because a
       near-constant has near the raw Sharpe.
    4. In 2008 the midpoint rule goes into November at the midpoint of
       September's leverage and the ask to the digit at every cell, 5.50x
       on the 6-month std, and into December at the midpoint of that and
       December's ask, 4.13x. The halved rule's November is half of
       September's at the four cells where September's leverage was over
       twice the ask - the 6-month sample rows, the 12-month std and the
       6-month mean-age - and the ask at the other eight, and its December
       is the ask at every cell; so at those eight cells it is the sign
       gate to the digit on every 2008 number and at the four its net of
       cutting is below the sign gate's. The midpoint's net is above the
       sign gate's at every cell, since it gives back a quarter less of
       September's leverage in December than it saved in November, and
       the 2008 Sharpe of the three sign-gate rules is within 0.10 of each
       other at every cell.
    5. In 2020 the midpoint rule goes into March at the midpoint of what
       the sign gate held into February and the ask, 7.3x on the 6-month
       std, so its March and its 2020 drawdown sit between the sign gate's
       and the one-sigma gate's at every sizing cell; the halved rule's
       March is within 2 points of the sign gate's at every cell; both run
       April 2020 above the sign gate's leverage at every sizing cell, and
       the 2020 Sharpe order is sign, halved, midpoint at eight sizing
       cells or more. On the holdout both run April 2025 at or above the
       sign gate's leverage at every cell and within 1.0x of it at ten or
       more. In 2022 every row of the three is within 0.10 of the raw.
    6. On the whole frame the midpoint and halved rules open where the
       sign gate opens, the same months at every cell; the midpoint holds
       the sleeve above the estimator more often than the sign gate at
       every cell, by 2 to 15 points, and the halved within 5 points of
       the sign gate's share; the midpoint's most over the estimator is
       above the sign gate's at some cell, its vol above the sign gate's at
       every cell and under the one-sigma gate's at ten cells or more, and
       the frame Sharpe of both is within 0.15 of the sign gate's at every
       cell.
    """
    thresholds = dict(THRESHOLD_SIGMAS) if thresholds is None else thresholds
    header = {"losses": losses, "sigmas": sigmas, "thresholds": thresholds, "fraction": fraction,
              "cap": cap, "target": target, "arms": ["sized", "sign", "size"] + list(thresholds) + ["midpoint", "halved"]}
    return _rules_sweep(volcarry, spans, run, windows, estimators, cap, target, header,
                        lambda full, own: _threshold_arms(full, own, cap, losses, sigmas, thresholds, fraction))


def gate_thresholds(volcarry: pd.Series, windows=SECOND_LOSS_WINDOWS, estimators: dict | None = None,
                    losses: int = SECOND_LOSS, months=THRESHOLD_MONTHS, grid=THRESHOLD_GRID,
                    cap: float = KEPT_MEAN[0][2], target: float = KEPT_MEAN[0][1]) -> dict:
    """The whole sweep over the threshold, one number a month: on every
    row the largest sigma at which the size gate opens into each month
    the sign gate opens into (`opening_threshold`), read at the named
    months, counted on a grid of sigmas, and the band of thresholds that
    opens into March 2020 and not March 2022."""
    estimators = loss_run_estimators() if estimators is None else estimators
    out = {"losses": losses, "months": list(months), "grid": list(grid), "cap": cap, "target": target, "rows": {}}
    for window in windows:
        out["rows"][str(window)] = {}
        for name, (est, kwargs) in estimators.items():
            own = frames(volcarry, target=target, volcarry_window=window, estimator=est,
                         estimator_kwargs=kwargs or None)["volcarry"]
            thr = opening_threshold(own["raw"], own["vol"], losses)
            pairs = thr.dropna()
            sigma_month = own["vol"] / np.sqrt(MONTHS_PER_YEAR)
            named = {}
            for m in months:
                t = pd.Period(m, "M").to_timestamp("M")
                if t not in own.index:
                    named[m] = None
                    continue
                prior = own.index[own.index < t][-losses:]
                named[m] = {"threshold": None if np.isnan(thr.loc[t]) else float(thr.loc[t]),
                            "prior_raw": [float(own.loc[p, "raw"]) for p in prior],
                            "prior_sigma_month": [float(sigma_month.loc[p]) for p in prior],
                            "prior_in_sigmas": [float(-own.loc[p, "raw"] / sigma_month.loc[p]) if sigma_month.loc[p] > 0 else None
                                                for p in prior]}
            lo = named.get("2022-03") and named["2022-03"]["threshold"]
            hi = named.get("2020-03") and named["2020-03"]["threshold"]
            band = [lo, hi] if lo is not None and hi is not None else None
            out["rows"][str(window)][name] = {
                "first": f"{own.index[0]:%Y-%m}", "months": int(len(own)),
                "pairs": {f"{t:%Y-%m}": float(x) for t, x in pairs.items()},
                "named": named,
                "opens_on_grid": {f"{s:g}": int((pairs > s).sum()) for s in grid},
                "march_band": band,
                "band_exists": None if band is None else bool(hi > lo),
                "half_in_band": None if band is None else bool(lo <= 0.5 < hi),
                # the gate that just opens into March 2020 opens into these too
                "opens_with_march_2020": None if hi is None else [f"{t:%Y-%m}" for t, x in pairs.items() if x >= hi],
                "max_threshold": float(pairs.max()) if len(pairs) else None,
                "max_threshold_month": f"{pairs.idxmax():%Y-%m}" if len(pairs) else None}
    return out


def seen_unit_panel_study(volcarry: pd.Series, lookbacks=SEEN_LOOKBACKS, target: float = VOL_TARGET,
                          shipped_cap: float = LEVERAGE_CAP, holdout_from: str = HOLDOUT_FROM,
                          window: int = VOL_WINDOW_MONTHS, beta_window: int = BETA_WINDOW_MONTHS) -> dict:
    """Section 29's unit panel on the span section 11 was read on: the
    three sleeves from the first month all three exist, at section 11's
    lookbacks, unsized, under the shipped sizing at the cap and at unit
    trailing vol, split as section 19 split them - the months the main
    study saw, the thirteen it did not, and both. The shipped panel's
    paths are section 19's, so its Sharpes on every split come back to
    the digit. Then what each rule held on the unit panel over the seen
    months and over all of them, in dollars and in raw-sleeve terms,
    against the weights it put on the sleeves unsized and its mix under
    the cap; a tangency solve the solver refuses is counted and left out.

    Written before it ran:

    7. The shipped panel gives section 19's seen, holdout and all Sharpes
       to the digit at both lookbacks. The cap binds on the vol sleeve in
       over 90% of the seen months at the 24-month lookback, where the
       36-month window had dropped March 2020 before the first traded
       month, and in 55% to 75% at 12 months, where it had not. On the
       unit panel over the seen months min variance and HRP's mean
       exposure mix is within 0.15 of their unsized mean weights on every
       sleeve at both lookbacks and inverse vol and risk parity within
       0.10, so the sizing moved the dollars and not the book on the seen
       span as on the holdout; equal weight's mix is over 50% in the vol
       sleeve at 24 months; and equal weight on the unit panel is above
       the capped book's seen Sharpe at 24 months, since the cap cost
       nothing before April 2025, and below it on the holdout at both.
    """
    fr = frames(volcarry, target=target, window=window, beta_window=beta_window)
    shipped = capped_panel(fr, shipped_cap)
    unit = capped_panel(fr, np.inf)
    raw_panel = pd.DataFrame({n: f["raw"] for n, f in fr.items()}).loc[shipped.index][shipped.columns]
    leverage = pd.DataFrame({n: f["leverage"] for n, f in fr.items()}).loc[shipped.index][shipped.columns]
    ship_name = f"shipped sizing at {shipped_cap:g}x"
    panels = {"unsized": raw_panel, ship_name: shipped, UNIT_VOL_NAME: unit}
    out = {"target": target, "shipped_cap": shipped_cap, "holdout_from": holdout_from, "window": window,
           "first": f"{shipped.index[0]:%Y-%m}", "last": f"{shipped.index[-1]:%Y-%m}", "panel_months": int(len(shipped)),
           "unit_panel": UNIT_VOL_NAME, "shipped_panel": ship_name, "lookbacks": {}}
    for lookback in lookbacks:
        paths, held, refused = {}, {}, {}
        for name, panel in panels.items():
            paths[name], held[name], refused[name] = _paths_counting_refusals(panel, lookback)
        traded = paths["unsized"].index
        seen_idx = traded[traded < pd.Timestamp(holdout_from)]
        lev_t = leverage.loc[traded]
        lb = {"traded_from": f"{traded[0]:%Y-%m}", "traded_months": int(len(traded)), "seen_months": int(len(seen_idx)),
              "panels": {name: _scores_on(paths[name], holdout_from) for name in panels},
              "solver_refusals": refused,
              "sleeve_vols": {part: {name: {c: performance(panels[name].loc[idx, c])["ann_vol"] for c in shipped.columns}
                                     for name in panels}
                              for part, idx in (("seen", seen_idx), ("all", traded)) if len(idx)},
              "share_cap_binds": {part: {c: float((lev_t.loc[idx, c] > shipped_cap).mean()) for c in lev_t}
                                  for part, idx in (("seen", seen_idx), ("all", traded)) if len(idx)},
              "mean_leverage": {part: {c: float(lev_t.loc[idx, c].mean()) for c in lev_t}
                                for part, idx in (("seen", seen_idx), ("all", traded)) if len(idx)},
              "exposures": {}}
        for scheme in paths["unsized"].columns:
            w_raw = _weights_of(held["unsized"], scheme, shipped.columns)
            w_ship = _weights_of(held[ship_name], scheme, shipped.columns)
            w_unit = _weights_of(held[UNIT_VOL_NAME], scheme, shipped.columns)
            e_ship = w_ship * lev_t.clip(upper=shipped_cap)
            mix_ship = e_ship.div(e_ship.sum(axis=1), axis=0)
            e_unit = w_unit * lev_t
            mix_unit = e_unit.div(e_unit.sum(axis=1), axis=0)
            x = {}
            for part, idx in (("seen", seen_idx), ("all", traded)):
                if not len(idx):
                    continue
                mean_w_raw = {c: float(w_raw.loc[idx, c].mean()) for c in w_raw}
                mean_mix_unit = {c: float(mix_unit.loc[idx, c].mean()) for c in mix_unit}
                mean_mix_ship = {c: float(mix_ship.loc[idx, c].mean()) for c in mix_ship}
                g = (mix_unit.loc[idx] - w_raw.loc[idx]).abs().to_numpy()
                g = g[~np.isnan(g)]
                x[part] = {"mean_weights_unsized": mean_w_raw,
                           "mean_weights_shipped": {c: float(w_ship.loc[idx, c].mean()) for c in w_ship},
                           "mean_weights_unit": {c: float(w_unit.loc[idx, c].mean()) for c in w_unit},
                           "mean_mix_unit": mean_mix_unit, "mean_mix_shipped": mean_mix_ship,
                           "mean_mix_gap_unit_vs_unsized": max(abs(mean_mix_unit[c] - mean_w_raw[c]) for c in mean_mix_unit),
                           "mean_mix_gap_shipped_vs_unsized": max(abs(mean_mix_ship[c] - mean_w_raw[c]) for c in mean_mix_unit),
                           "max_gap_unit_vs_unsized": float(g.max()) if len(g) else None}
            lb["exposures"][scheme] = x
        out["lookbacks"][str(lookback)] = lb
    return out


def threshold_gate_verdicts(sweep: dict, thresholds: dict, seen: dict, saved: dict | None = None) -> dict:
    """The seven predictions. `saved` is the results file, if it has
    sections 29 and 19, so section 29's sized row, sign gate and one-sigma
    gate at every cell of every span, its whole-frame statistics and the
    months its gate opened into, and section 19's shipped panel on every
    split, can be checked against what was written down."""
    spans = sweep["spans"]
    run_label = sweep["run_span"]
    windows = sorted(int(w) for w in spans[run_label]["windows"])
    ests = list(spans[run_label]["windows"][str(windows[0])])
    sizing = [e for e in ests if e != "month_flat"]
    cells = [(w, e) for w in windows for e in ests]
    sized_cells = [(w, e) for w in windows for e in sizing]
    tape = sweep["tape"]
    arms = sweep["arms"]
    half, two = "size_half", "size_two"
    hold = "2025 holdout"
    lbs = seen["lookbacks"]
    ship_name, unit = seen["shipped_panel"], seen["unit_panel"]

    def cell(span, w, e):
        return spans[span]["windows"][str(w)][e]

    def close(a, b, tol=1e-9):
        return a is not None and b is not None and abs(a - b) < tol

    def opens(w, e, arm):
        return tape[str(w)][e][arm]["open_months"]

    def into(span, w, e, arm):
        return cell(span, w, e)[arm]["leverage_into_worst"]

    def row(w, e):
        return thresholds["rows"][str(w)][e]

    reproduced = None
    if saved is not None:
        checks = {}
        if "size_gate_sweep" in saved:
            old = saved["size_gate_sweep"]
            shared = [a for a in old["arms"] if a in arms]
            checks["section_29_three_arms"] = all(
                close(cell(span, w, e)[arm][k], old["spans"][span]["windows"][str(w)][e][arm][k])
                for span in spans for w, e in cells for arm in shared
                for k in ("sharpe", "mean_leverage", "max_drawdown", "leverage_into_worst", "worst_month_return"))
            checks["section_29_run"] = all(
                close(a, b) for w, e in cells for arm in shared
                for a, b in zip(cell(run_label, w, e)[arm]["leverage_into_each"] + [cell(run_label, w, e)[arm]["net_of_cutting"]],
                                old["spans"][run_label]["windows"][str(w)][e][arm]["leverage_into_each"]
                                + [old["spans"][run_label]["windows"][str(w)][e][arm]["net_of_cutting"]]))
            checks["section_29_tape"] = all(
                close(tape[str(w)][e][arm][k], old["tape"][str(w)][e][arm][k])
                for w, e in cells for arm in shared
                for k in ("share_open", "share_above_estimator", "max_over_sized", "mean_over_sized", "longest_hold", "sharpe", "ann_vol"))
            checks["section_29_open_months"] = all(
                opens(w, e, "size") == old["tape"][str(w)][e]["size"]["open_months"]
                and tape[str(w)][e]["size"]["large_losses"] == old["tape"][str(w)][e]["size"]["large_losses"] for w, e in cells)
        if "lookbacks" in saved:
            # section 19's shipped panel: the four closed-form rules to the
            # digit; the two SLSQP rules to the solver's own tolerance, since
            # that file was written on another scipy build and SLSQP's stopping
            # point moves at 1e-8 between builds (the Dec 15 CI failure's cause)
            old = saved["lookbacks"]
            solved = ("min variance", "max Sharpe")
            checks["section_19_shipped_panel"] = all(
                close(lbs[lb]["panels"][ship_name][part]["schemes"][s][k], old[lb][part]["schemes"][s][k])
                for lb in old if lb in lbs for part in ("seen", "holdout", "all") for s in old[lb][part]["schemes"]
                if s not in solved for k in ("sharpe", "ann_vol", "ann_return"))
            checks["section_19_shipped_panel_solved_to_1e-6"] = all(
                close(lbs[lb]["panels"][ship_name][part]["schemes"][s][k], old[lb][part]["schemes"][s][k], 1e-6)
                for lb in old if lb in lbs for part in ("seen", "holdout", "all") for s in old[lb][part]["schemes"]
                if s in solved for k in ("sharpe", "ann_vol", "ann_return"))
            checks["section_19_shipped_panel_solved_gap"] = max(
                abs(lbs[lb]["panels"][ship_name][part]["schemes"][s][k] - old[lb][part]["schemes"][s][k])
                for lb in old if lb in lbs for part in ("seen", "holdout", "all") for s in old[lb][part]["schemes"]
                if s in solved for k in ("sharpe", "ann_vol", "ann_return"))
        reproduced = checks or None

    raw = {span: spans[span]["raw"] for span in spans}
    v = {"windows": windows, "estimators": ests, "arms": arms, "sigmas": sweep["sigmas"], "thresholds": sweep["thresholds"],
         "fraction": sweep["fraction"], "run": sweep["run"], "after": sweep["after"], "reproduced": reproduced, "raw": raw,
         "sharpe": {span: {w: {e: {arm: cell(span, w, e)[arm]["sharpe"] for arm in arms} for e in ests} for w in windows} for span in spans},
         "run_table": {w: {e: {arm: {k: cell(run_label, w, e)[arm][k] for k in
                                     ("leverage_into_each", "saved_over_run", "given_back_after", "net_of_cutting", "sharpe", "max_drawdown")}
                               for arm in arms} for e in ests} for w in windows},
         "tape": {w: {e: {arm: {k: tape[str(w)][e][arm][k] for k in
                                ("share_open", "share_above_estimator", "mean_over_sized", "max_over_sized", "max_over_sized_month",
                                 "longest_hold", "sharpe", "ann_vol", "max_drawdown")}
                          for arm in arms} for e in ests} for w in windows},
         "open_months": {arm: {w: {e: opens(w, e, arm) for e in ests} for w in windows} for arm in arms if arm not in ("sized", "sign")},
         "worst": {span: {w: {e: {arm: {k: cell(span, w, e)[arm][k] for k in
                                        ("leverage_into_worst", "leverage_after_worst", "worst_month_return", "max_drawdown")}
                                  for arm in arms} for e in ests} for w in windows} for span in spans if span != run_label},
         "named_thresholds": {w: {e: {m: (row(w, e)["named"][m] or {}).get("threshold") for m in thresholds["months"]} for e in ests}
                              for w in windows},
         # October 2008 in estimator-sigma months: the second of the pair the gate opens into November on; NaN off the tape
         "october_2008_in_sigmas": {w: {e: ((row(w, e)["named"].get("2008-11") or {}).get("prior_in_sigmas") or [float("nan")])[-1]
                                        for e in ests} for w in windows},
         "march_band": {w: {e: row(w, e)["march_band"] for e in ests} for w in windows},
         "opens_with_march_2020": {w: {e: row(w, e)["opens_with_march_2020"] for e in ests} for w in windows},
         "opens_on_grid": {w: {e: row(w, e)["opens_on_grid"] for e in ests} for w in windows}}
    # 1. half a sigma and two sigmas in 2008
    v["half_2008_is_sign_count"] = sum(
        all(close(a, b) for a, b in zip(cell(run_label, w, e)[half]["leverage_into_each"], cell(run_label, w, e)["sign"]["leverage_into_each"]))
        and all(close(cell(run_label, w, e)[half][k], cell(run_label, w, e)["sign"][k]) for k in ("net_of_cutting", "sharpe", "max_drawdown"))
        for w, e in cells)
    v["october_2008_under_two_sigmas_count"] = sum(v["october_2008_in_sigmas"][w][e] < 2.0 for w, e in cells)
    v["october_2008_sigma_band"] = [min(v["october_2008_in_sigmas"][w][e] for w, e in cells), max(v["october_2008_in_sigmas"][w][e] for w, e in cells)]
    v["october_2008_over_two_sigmas_at"] = [f"{e} {w}" for w, e in cells if v["october_2008_in_sigmas"][w][e] >= 2.0]
    v["two_closed_through_2008_count"] = sum(
        all(close(x, cell(run_label, w, e)[two]["leverage_into_each"][0]) for x in cell(run_label, w, e)[two]["leverage_into_each"]) for w, e in cells)
    v["two_2008_net_zero_count"] = sum(abs(cell(run_label, w, e)[two]["net_of_cutting"]) < 1e-12 for w, e in cells)
    v["two_2008_sharpe_above_sign_count"] = sum(cell(run_label, w, e)[two]["sharpe"] > cell(run_label, w, e)["sign"]["sharpe"] for w, e in sized_cells)
    v["two_2008_drawdown_deepest_count"] = sum(
        all(cell(run_label, w, e)[two]["max_drawdown"] <= cell(run_label, w, e)[arm]["max_drawdown"] + 1e-12 for arm in arms) for w, e in cells)
    v["two_6mo_std_2008_drawdown"] = cell(run_label, 6, "std")[two]["max_drawdown"]
    v["two_6mo_std_2008_drawdown_under_minus_33pct"] = bool(cell(run_label, 6, "std")[two]["max_drawdown"] <= -0.33)
    # 2. the March band and the half-sigma gate in 2020
    nan = float("nan")
    thr_2020 = {(w, e): nan if v["named_thresholds"][w][e].get("2020-03") is None else v["named_thresholds"][w][e]["2020-03"] for w, e in cells}
    thr_2022 = {(w, e): nan if v["named_thresholds"][w][e].get("2022-03") is None else v["named_thresholds"][w][e]["2022-03"] for w, e in cells}
    v["march_2020_threshold_band"] = [min(thr_2020.values()), max(thr_2020.values())]
    v["march_2020_threshold_0.3_to_0.8_on_sizing_rows"] = all(0.3 <= thr_2020[c] <= 0.8 for c in sized_cells)
    v["march_2022_threshold_band"] = [min(thr_2022.values()), max(thr_2022.values())]
    v["march_2022_threshold_under_0.1_everywhere"] = all(thr_2022[c] < 0.1 for c in cells)
    v["march_band_exists_everywhere"] = all(bool(row(w, e)["band_exists"]) for w, e in cells)
    v["half_in_march_band_count"] = sum(bool(row(w, e)["half_in_band"]) for w, e in cells)
    v["half_opens_into_march_2020_count"] = sum("2020-03" in opens(w, e, half) for w, e in cells)
    v["half_opens_into_march_2020_at"] = [f"{e} {w}" for w, e in cells if "2020-03" in opens(w, e, half)]
    v["half_opens_into_march_2022_count"] = sum("2022-03" in opens(w, e, half) for w, e in cells)
    v["half_march_is_sized_where_open"] = all(
        close(into("2020", w, e, half), into("2020", w, e, "sized")) for w, e in cells if "2020-03" in opens(w, e, half))
    v["half_2020_drawdown_between_sized_and_size_count"] = sum(
        cell("2020", w, e)["sized"]["max_drawdown"] + 1e-12 >= cell("2020", w, e)[half]["max_drawdown"] >= cell("2020", w, e)["size"]["max_drawdown"] - 1e-12
        for w, e in sized_cells)
    # 3. the whole frame, the half-sigma and two-sigma gates
    v["half_opens_band"] = [min(tape[str(w)][e][half]["opens"] for w, e in cells), max(tape[str(w)][e][half]["opens"] for w, e in cells)]
    v["half_opens_4_to_10_everywhere"] = all(4 <= tape[str(w)][e][half]["opens"] <= 10 for w, e in cells)
    v["half_opens_subset_of_sign_everywhere"] = all(tape[str(w)][e][half]["opens"] <= tape[str(w)][e]["sign"]["opens"] for w, e in cells)
    v["half_never_below_sign_everywhere"] = all(tape[str(w)][e][half]["mean_over_sized"] >= tape[str(w)][e]["sign"]["mean_over_sized"] - 1e-12 for w, e in cells)
    v["two_opens_into_april_2020_count"] = sum("2020-04" in opens(w, e, two) for w, e in cells)
    v["two_opens_elsewhere_count"] = sum(any(m != "2020-04" for m in opens(w, e, two)) for w, e in cells)
    v["two_never_opens_count"] = sum(tape[str(w)][e][two]["opens"] == 0 for w, e in cells)
    v["two_never_opens_at"] = [f"{e} {w}" for w, e in cells if tape[str(w)][e][two]["opens"] == 0]
    v["two_above_share_90pct_where_never_opens"] = all(
        tape[str(w)][e][two]["share_above_estimator"] >= 0.90 for w, e in cells if tape[str(w)][e][two]["opens"] == 0)
    v["two_above_share_band"] = [min(tape[str(w)][e][two]["share_above_estimator"] for w, e in cells),
                                 max(tape[str(w)][e][two]["share_above_estimator"] for w, e in cells)]
    v["two_mean_over_above_size_everywhere"] = all(
        tape[str(w)][e][two]["mean_over_sized"] >= tape[str(w)][e]["size"]["mean_over_sized"] - 1e-12 for w, e in cells)
    v["two_tape_drawdown_deepest_count"] = sum(
        all(tape[str(w)][e][two]["max_drawdown"] <= tape[str(w)][e][arm]["max_drawdown"] + 1e-12 for arm in arms) for w, e in cells)
    v["two_tape_sharpe_within_0.25_of_sized_everywhere"] = all(
        abs(tape[str(w)][e][two]["sharpe"] - tape[str(w)][e]["sized"]["sharpe"]) < 0.25 for w, e in cells)
    v["two_tape_sharpe_gap_to_sized_band"] = [min(tape[str(w)][e][two]["sharpe"] - tape[str(w)][e]["sized"]["sharpe"] for w, e in cells),
                                              max(tape[str(w)][e][two]["sharpe"] - tape[str(w)][e]["sized"]["sharpe"] for w, e in cells)]
    v["two_tape_vol_over_sized"] = {w: {e: tape[str(w)][e][two]["ann_vol"] / tape[str(w)][e]["sized"]["ann_vol"] for e in ests} for w in windows}
    # 4. the partial cuts in 2008
    mid, hv = "midpoint", "halved"

    def each(w, e, arm):
        return cell(run_label, w, e)[arm]["leverage_into_each"]

    v["midpoint_nov_is_midpoint_count"] = sum(close(each(w, e, mid)[2], (each(w, e, mid)[0] + each(w, e, "sized")[2]) / 2) for w, e in cells)
    v["midpoint_dec_is_midpoint_count"] = sum(close(each(w, e, mid)[3], (each(w, e, mid)[2] + each(w, e, "sized")[3]) / 2) for w, e in cells)
    v["midpoint_6mo_std_into_nov_dec"] = [each(6, "std", mid)[2], each(6, "std", mid)[3]]
    v["halved_nov_is_half_sep_at"] = [f"{e} {w}" for w, e in cells if close(each(w, e, hv)[2], each(w, e, hv)[0] / 2)]
    v["halved_nov_is_ask_at"] = [f"{e} {w}" for w, e in cells if close(each(w, e, hv)[2], each(w, e, "sized")[2])]
    v["halved_nov_is_half_sep_count"] = len(v["halved_nov_is_half_sep_at"])
    v["halved_dec_is_ask_count"] = sum(close(each(w, e, hv)[3], each(w, e, "sized")[3]) for w, e in cells)
    v["halved_is_sign_2008_count"] = sum(
        all(close(a, b) for a, b in zip(each(w, e, hv), each(w, e, "sign")))
        and all(close(cell(run_label, w, e)[hv][k], cell(run_label, w, e)["sign"][k]) for k in ("net_of_cutting", "sharpe", "max_drawdown"))
        for w, e in cells)
    v["halved_is_sign_2008_at"] = [f"{e} {w}" for w, e in cells if all(close(a, b) for a, b in zip(each(w, e, hv), each(w, e, "sign")))]
    v["halved_net_below_sign_where_half"] = all(
        cell(run_label, w, e)[hv]["net_of_cutting"] < cell(run_label, w, e)["sign"]["net_of_cutting"]
        for w, e in cells if f"{e} {w}" in v["halved_nov_is_half_sep_at"])
    v["midpoint_net_above_sign_count"] = sum(cell(run_label, w, e)[mid]["net_of_cutting"] > cell(run_label, w, e)["sign"]["net_of_cutting"] for w, e in cells)
    v["sign_rules_2008_sharpe_within_0.10_everywhere"] = all(
        max(cell(run_label, w, e)[a]["sharpe"] for a in ("sign", mid, hv)) - min(cell(run_label, w, e)[a]["sharpe"] for a in ("sign", mid, hv)) < 0.10
        for w, e in cells)
    v["sign_rules_2008_sharpe_spread_max"] = max(
        max(cell(run_label, w, e)[a]["sharpe"] for a in ("sign", mid, hv)) - min(cell(run_label, w, e)[a]["sharpe"] for a in ("sign", mid, hv))
        for w, e in cells)
    # 5. the partial cuts in 2020, on the holdout and in 2022
    v["midpoint_march_2020_between_sign_and_size_count"] = sum(
        cell("2020", w, e)["sign"]["worst_month_return"] + 1e-12 >= cell("2020", w, e)[mid]["worst_month_return"] >= cell("2020", w, e)["size"]["worst_month_return"] - 1e-12
        for w, e in sized_cells)
    v["midpoint_2020_drawdown_between_sign_and_size_count"] = sum(
        cell("2020", w, e)["sign"]["max_drawdown"] + 1e-12 >= cell("2020", w, e)[mid]["max_drawdown"] >= cell("2020", w, e)["size"]["max_drawdown"] - 1e-12
        for w, e in sized_cells)
    v["midpoint_6mo_std_into_march_2020"] = into("2020", 6, "std", mid)
    v["halved_march_2020_within_2pts_of_sign_everywhere"] = all(
        abs(cell("2020", w, e)[hv]["worst_month_return"] - cell("2020", w, e)["sign"]["worst_month_return"]) < 0.02 for w, e in cells)
    v["partial_april_2020_above_sign_count"] = sum(
        cell("2020", w, e)[a]["leverage_after_worst"] > cell("2020", w, e)["sign"]["leverage_after_worst"] * (1 + 1e-9)
        for w, e in sized_cells for a in (mid, hv))
    v["sign_halved_midpoint_2020_sharpe_order_count"] = sum(
        cell("2020", w, e)["sign"]["sharpe"] >= cell("2020", w, e)[hv]["sharpe"] - 1e-12 >= cell("2020", w, e)[mid]["sharpe"] - 2e-12 for w, e in sized_cells)
    v["partial_april_2025_at_or_above_sign_everywhere"] = all(
        into(hold, w, e, a) >= into(hold, w, e, "sign") - 1e-9 for w, e in cells for a in (mid, hv))
    v["partial_april_2025_within_1x_of_sign_count"] = sum(
        all(into(hold, w, e, a) - into(hold, w, e, "sign") <= 1.0 + 1e-9 for a in (mid, hv)) for w, e in cells)
    v["partial_2022_within_0.10_of_raw_everywhere"] = all(
        abs(cell("2022", w, e)[a]["sharpe"] - raw["2022"]["sharpe"]) < 0.10 for w, e in cells for a in ("sign", mid, hv))
    # 6. the whole frame, the partial cuts
    v["partial_open_where_sign_opens_everywhere"] = all(
        tape[str(w)][e][a]["opens"] == tape[str(w)][e]["sign"]["opens"] for w, e in cells for a in (mid, hv))
    v["midpoint_above_share_over_sign_by"] = {w: {e: tape[str(w)][e][mid]["share_above_estimator"] - tape[str(w)][e]["sign"]["share_above_estimator"]
                                                 for e in ests} for w in windows}
    v["midpoint_above_share_over_sign_2_to_15pts_everywhere"] = all(
        0.02 <= v["midpoint_above_share_over_sign_by"][w][e] <= 0.15 for w, e in cells)
    v["midpoint_above_share_over_sign_band"] = [min(v["midpoint_above_share_over_sign_by"][w][e] for w, e in cells),
                                                max(v["midpoint_above_share_over_sign_by"][w][e] for w, e in cells)]
    v["halved_above_share_within_5pts_of_sign_everywhere"] = all(
        abs(tape[str(w)][e][hv]["share_above_estimator"] - tape[str(w)][e]["sign"]["share_above_estimator"]) <= 0.05 for w, e in cells)
    v["max_over_sized"] = {arm: max(tape[str(w)][e][arm]["max_over_sized"] for w, e in cells) for arm in arms if arm != "sized"}
    v["midpoint_max_over_above_sign_somewhere"] = bool(v["max_over_sized"][mid] > v["max_over_sized"]["sign"])
    v["midpoint_vol_above_sign_everywhere"] = all(tape[str(w)][e][mid]["ann_vol"] > tape[str(w)][e]["sign"]["ann_vol"] for w, e in cells)
    v["midpoint_vol_under_size_count"] = sum(tape[str(w)][e][mid]["ann_vol"] < tape[str(w)][e]["size"]["ann_vol"] for w, e in cells)
    v["partial_tape_sharpe_within_0.15_of_sign_everywhere"] = all(
        abs(tape[str(w)][e][a]["sharpe"] - tape[str(w)][e]["sign"]["sharpe"]) < 0.15 for w, e in cells for a in (mid, hv))
    v["partial_tape_sharpe_gap_to_sign_max"] = max(abs(tape[str(w)][e][a]["sharpe"] - tape[str(w)][e]["sign"]["sharpe"]) for w, e in cells for a in (mid, hv))
    v["partial_cuts_short"] = {a: {w: {e: tape[str(w)][e][a]["cuts_short"] for e in ests} for w in windows} for a in (mid, hv)}
    # 7. the unit panel on the seen span
    dollar, risk = ("min variance", "HRP"), ("inverse vol", "risk parity")
    v["seen_scores"] = {lb: {p: {part: {s: {k: r[k] for k in ("sharpe", "ann_vol", "max_drawdown")} for s, r in d["panels"][p][part]["schemes"].items()}
                                 for part in d["panels"][p]} for p in d["panels"]} for lb, d in lbs.items()}
    v["seen_share_cap_binds"] = {lb: d["share_cap_binds"] for lb, d in lbs.items()}
    v["seen_sleeve_vols"] = {lb: d["sleeve_vols"] for lb, d in lbs.items()}
    v["seen_mix"] = {lb: {s: {part: {k: x[part][k] for k in ("mean_weights_unsized", "mean_weights_unit", "mean_mix_unit", "mean_mix_shipped",
                                                              "mean_mix_gap_unit_vs_unsized", "mean_mix_gap_shipped_vs_unsized", "max_gap_unit_vs_unsized")}
                              for part in x} for s, x in d["exposures"].items()} for lb, d in lbs.items()}
    v["seen_solver_refusals"] = {lb: d["solver_refusals"] for lb, d in lbs.items()}
    lb24 = lbs.get("24") or lbs[next(iter(lbs))]
    lb12 = lbs.get("12") or lbs[list(lbs)[-1]]
    v["seen_cap_binds_over_90pct_at_24"] = bool(lb24["share_cap_binds"].get("seen", lb24["share_cap_binds"]["all"])["volcarry"] > 0.90)
    v["seen_cap_binds_55_to_75pct_at_12"] = bool(0.55 <= lb12["share_cap_binds"].get("seen", lb12["share_cap_binds"]["all"])["volcarry"] <= 0.75)
    def part_of(x, part):
        # a synthetic panel may have no seen months; the real one has 19 and 31
        return x[part] if part in x else x["all"]

    v["seen_minvar_hrp_mix_within_0.15_of_unsized_everywhere"] = all(
        part_of(d["exposures"][s], "seen")["mean_mix_gap_unit_vs_unsized"] < 0.15 for d in lbs.values() for s in dollar)
    v["seen_invvol_rp_mix_within_0.10_of_unsized_everywhere"] = all(
        part_of(d["exposures"][s], "seen")["mean_mix_gap_unit_vs_unsized"] < 0.10 for d in lbs.values() for s in risk)
    v["seen_equal_weight_vol_mix_over_50pct_at_24"] = bool(part_of(lb24["exposures"]["equal weight"], "seen")["mean_mix_unit"]["volcarry"] > 0.50)
    v["seen_equal_weight_unit_above_capped_at_24"] = bool(
        part_of(lb24["panels"][unit], "seen")["schemes"]["equal weight"]["sharpe"]
        > part_of(lb24["panels"][ship_name], "seen")["schemes"]["equal weight"]["sharpe"])
    v["holdout_equal_weight_unit_below_capped_everywhere"] = all(
        part_of(d["panels"][unit], "holdout")["schemes"]["equal weight"]["sharpe"]
        < part_of(d["panels"][ship_name], "holdout")["schemes"]["equal weight"]["sharpe"] for d in lbs.values())
    v["sized_cells"], v["cells"] = len(sized_cells), len(cells)
    return v


def print_threshold_gate(sweep: dict, thresholds: dict, seen: dict, v: dict) -> None:
    run_label = sweep["run_span"]
    print(f"\nTHE SIZE GATE AT HALF AND TWO SIGMAS, AND THE CUT THAT STOPS SHORT   the sleeve alone at {sweep['target']:.0%} / {sweep['cap']:.0f}x; "
          f"the gates wait for {sweep['losses']} losses; the partial cuts on the sign gate, to the midpoint and by {sweep['fraction']:g} of the leverage")
    if v["reproduced"] is not None:
        print("   given back from the file: " + ", ".join(
            f"{k} {ok:.1e}" if isinstance(ok, float) else f"{k} {'yes' if ok else 'NO'}" for k, ok in v["reproduced"].items()))
    for w in v["windows"]:
        raw = v["raw"][run_label]
        print(f"\n   {run_label} at the {w}-month frame, raw Sharpe {raw['sharpe']:+.2f}: leverage into each month; what the cuts saved and gave back")
        print(f"{'row':>12} {'arm':>9} " + " ".join(f"{m:>7}" for m in sweep["run"] + [sweep["after"]])
              + f" {'saved':>7} {'back':>7} {'net':>7} {'Sharpe':>7} {'maxDD':>7}")
        for e in v["estimators"]:
            c = sweep["spans"][run_label]["windows"][str(w)][e]
            for arm in sweep["arms"]:
                r = c[arm]
                print(f"{e if arm == 'sized' else '':>12} {arm:>9} " + " ".join(f"{x:>6.2f}x" for x in r["leverage_into_each"])
                      + f" {r['saved_over_run']:>+7.1%} {r['given_back_after']:>+7.1%} {r['net_of_cutting']:>+7.1%} "
                      f"{r['sharpe']:>+7.2f} {r['max_drawdown']:>7.1%}")
    for span in sweep["spans"]:
        if span == run_label:
            continue
        raw = v["raw"][span]
        print(f"\n   {span}: {raw['first']} to {raw['last']}, raw Sharpe {raw['sharpe']:+.2f}, worst {raw['worst_month_name']} at {raw['worst_month']:+.2%}")
        print(f"{'window':>7} {'row':>12} " + " ".join(f"{arm + ' in':>12} {'Sh':>6} {'DD':>6}" for arm in sweep["arms"]))
        for w in v["windows"]:
            for e in v["estimators"]:
                c = sweep["spans"][span]["windows"][str(w)][e]
                print(f"{w:>5}mo {e:>12} " + " ".join(
                    f"{c[arm]['leverage_into_worst']:>11.2f}x {c[arm]['sharpe']:>+6.2f} {c[arm]['max_drawdown']:>6.1%}" for arm in sweep["arms"]))
    print("\n   the whole frame: how often each rule opens, how often and how far it holds the sleeve above the estimator")
    print(f"{'window':>7} {'row':>12} {'arm':>9} {'opens':>6} {'above':>6} {'mean':>5} {'max':>5} {'when':>8} {'run':>4} {'Sharpe':>7} {'vol':>6} {'maxDD':>7}")
    for w in v["windows"]:
        for e in v["estimators"]:
            for arm in sweep["arms"]:
                t = sweep["tape"][str(w)][e][arm]
                print(f"{w:>5}mo {e:>12} {arm:>9} {t['opens']:>6} {t['share_above_estimator']:>6.1%} {t['mean_over_sized']:>5.2f} "
                      f"{t['max_over_sized']:>5.2f} {t['max_over_sized_month']:>8} {t['longest_hold']:>4} {t['sharpe']:>+7.2f} {t['ann_vol']:>6.1%} "
                      f"{t['max_drawdown']:>7.1%}")
            print(f"{'':>7} {'':>12} {'':>9} opened into: " + "; ".join(
                f"{arm} " + (", ".join(sweep["tape"][str(w)][e][arm]["open_months"]) or "nothing")
                for arm in sweep["arms"] if "open_months" in sweep["tape"][str(w)][e][arm] and arm != "halved"))
    print("\n   the threshold: the largest sigma at which the size gate opens into each month (the sign gate's pairs), and the band for March")
    print(f"{'window':>7} {'row':>12} " + " ".join(f"{m:>8}" for m in thresholds["months"]) + f" {'band 2022..2020':>16} {'half in':>7} {'with Mar 2020':>26} {'largest':>16}")
    for w in v["windows"]:
        for e in v["estimators"]:
            r = thresholds["rows"][str(w)][e]
            band = r["march_band"]
            print(f"{w:>5}mo {e:>12} " + " ".join(f"{(n or {}).get('threshold'):>8.2f}" if (n or {}).get("threshold") is not None else f"{'-':>8}"
                                                 for n in (r["named"][m] for m in thresholds["months"]))
                  + (f" {band[0]:>7.3f}..{band[1]:<7.2f}" if band else f" {'-':>16}") + f" {str(r['half_in_band']):>7} "
                  f"{', '.join(r['opens_with_march_2020'] or []):>26} "
                  + (f"{r['max_threshold']:>7.2f} {r['max_threshold_month']:>8}" if r["max_threshold"] is not None else f"{'-':>16}"))
    print("\n   openings on the grid of sigmas (6-month std, 12-month std): " + ", ".join(
        f"{s} -> {v['opens_on_grid'][v['windows'][0]]['std'][s]}/{v['opens_on_grid'][v['windows'][-1]]['std'][s]}" for s in list(thresholds["rows"][str(v["windows"][0])]["std"]["opens_on_grid"])[::3]))
    print(f"\nTHE UNIT PANEL ON THE SEEN SPAN   from {seen['first']}, {seen['panel_months']} months, the shipped {seen['window']}-month sizing with no cap "
          f"beside the unsized sleeves and the {seen['shipped_cap']:g}x book; seen is before {seen['holdout_from']}")
    for lb, d in seen["lookbacks"].items():
        print(f"\n   {lb}-month lookback, traded from {d['traded_from']}, {d['traded_months']} months, {d['seen_months']} seen: Sharpe seen / holdout / all")
        schemes = list(next(iter(d["panels"].values()))["all"]["schemes"])
        print(f"{'panel':>26} " + " ".join(f"{s[:12]:>22}" for s in schemes))

        def sh(sc, part, s):
            return f"{sc[part]['schemes'][s]['sharpe']:>+6.2f}" if part in sc else f"{'-':>6}"

        for p, sc in d["panels"].items():
            print(f"{p:>26} " + " ".join(f"{sh(sc, 'seen', s)} {sh(sc, 'holdout', s)} {sh(sc, 'all', s)} " for s in schemes))
        refusals = {p: {s: n for s, n in r.items() if n} for p, r in d["solver_refusals"].items()}
        refusals = {p: r for p, r in refusals.items() if r}
        binds = d["share_cap_binds"].get("seen", d["share_cap_binds"]["all"])
        vols = d["sleeve_vols"].get("seen", d["sleeve_vols"]["all"])
        print(f"{'the cap binds, seen / all':>26} " + ", ".join(f"{c} {x:.0%} / {d['share_cap_binds']['all'][c]:.0%}" for c, x in binds.items())
              + "; sleeve vols on the unit panel, seen " + ", ".join(f"{c} {x:.1%}" for c, x in vols[seen["unit_panel"]].items())
              + (f"; solver refusals {refusals}" if refusals else ""))
        print(f"{'weights, pairs / vol / mom':>26}  {'unsized seen':>20} {'unit seen':>20} {'unit mix seen':>20} {'5x mix seen':>20} {'gap':>5} {'max':>5}   "
              f"{'unit mix all':>20} {'gap':>5}")
        for s, x in d["exposures"].items():
            def trio(m):
                return " / ".join(f"{m[c]:.0%}" for c in ("statarb", "volcarry", "xsmom"))
            sn, al = x.get("seen", x["all"]), x["all"]
            mx = sn["max_gap_unit_vs_unsized"]
            print(f"{s:>26}  {trio(sn['mean_weights_unsized']):>20} {trio(sn['mean_weights_unit']):>20} {trio(sn['mean_mix_unit']):>20} "
                  f"{trio(sn['mean_mix_shipped']):>20} {sn['mean_mix_gap_unit_vs_unsized']:>5.2f} "
                  f"{(f'{mx:.2f}' if mx is not None else '-'):>5}   "
                  f"{trio(al['mean_mix_unit']):>20} {al['mean_mix_gap_unit_vs_unsized']:>5.2f}")
    print("\n   the predictions:")
    print(f"   1. half a sigma is the sign gate in 2008 at {v['half_2008_is_sign_count']} of {v['cells']}; October 2008 under two sigma-months at "
          f"{v['october_2008_under_two_sigmas_count']} ({v['october_2008_sigma_band'][0]:.2f} to {v['october_2008_sigma_band'][1]:.2f}"
          + (f", over at {', '.join(v['october_2008_over_two_sigmas_at'])}" if v["october_2008_over_two_sigmas_at"] else "") + "); two sigmas closed "
          f"through 2008 at {v['two_closed_through_2008_count']}, net zero at {v['two_2008_net_zero_count']}, 2008 Sharpe above the sign gate's at "
          f"{v['two_2008_sharpe_above_sign_count']} of {v['sized_cells']}, deepest drawdown at {v['two_2008_drawdown_deepest_count']}; 6mo std "
          f"{v['two_6mo_std_2008_drawdown']:.1%}, under -33%: {v['two_6mo_std_2008_drawdown_under_minus_33pct']}")
    print(f"   2. March 2020 threshold {v['march_2020_threshold_band'][0]:.2f} to {v['march_2020_threshold_band'][1]:.2f}, in 0.3-0.8 on the sizing rows: "
          f"{v['march_2020_threshold_0.3_to_0.8_on_sizing_rows']}; March 2022 threshold {v['march_2022_threshold_band'][0]:.3f} to "
          f"{v['march_2022_threshold_band'][1]:.3f}, under 0.1: {v['march_2022_threshold_under_0.1_everywhere']}; band everywhere: "
          f"{v['march_band_exists_everywhere']}, half in it at {v['half_in_march_band_count']}; half opens into March 2020 at "
          f"{v['half_opens_into_march_2020_count']} ({', '.join(v['half_opens_into_march_2020_at']) or 'none'}), into March 2022 at "
          f"{v['half_opens_into_march_2022_count']}; March the sized row's where open: {v['half_march_is_sized_where_open']}; 2020 drawdown between "
          f"sized and one sigma at {v['half_2020_drawdown_between_sized_and_size_count']} of {v['sized_cells']}")
    print(f"   3. half opens {v['half_opens_band'][0]} to {v['half_opens_band'][1]} times, 4-10 everywhere: {v['half_opens_4_to_10_everywhere']}, a subset of "
          f"the sign gate's: {v['half_opens_subset_of_sign_everywhere']}; two sigmas opens into April 2020 at {v['two_opens_into_april_2020_count']}, elsewhere "
          f"at {v['two_opens_elsewhere_count']}, never at {v['two_never_opens_count']}; above 90% where never: {v['two_above_share_90pct_where_never_opens']} "
          f"({v['two_above_share_band'][0]:.0%} to {v['two_above_share_band'][1]:.0%}); mean over above one sigma's: {v['two_mean_over_above_size_everywhere']}; "
          f"deepest frame drawdown at {v['two_tape_drawdown_deepest_count']}; frame Sharpe within 0.25 of sized: "
          f"{v['two_tape_sharpe_within_0.25_of_sized_everywhere']} ({v['two_tape_sharpe_gap_to_sized_band'][0]:+.2f} to {v['two_tape_sharpe_gap_to_sized_band'][1]:+.2f})")
    print(f"   4. midpoint into Nov the midpoint at {v['midpoint_nov_is_midpoint_count']}, into Dec at {v['midpoint_dec_is_midpoint_count']}; 6mo std "
          f"{v['midpoint_6mo_std_into_nov_dec'][0]:.2f}x / {v['midpoint_6mo_std_into_nov_dec'][1]:.2f}x; halved Nov half of Sep at "
          f"{v['halved_nov_is_half_sep_count']} ({', '.join(v['halved_nov_is_half_sep_at'])}), the ask at {len(v['halved_nov_is_ask_at'])}, Dec the ask at "
          f"{v['halved_dec_is_ask_count']}; halved is the sign gate in 2008 at {v['halved_is_sign_2008_count']}; halved net below sign where half: "
          f"{v['halved_net_below_sign_where_half']}; midpoint net above sign at {v['midpoint_net_above_sign_count']}; sign rules within 0.10 on Sharpe: "
          f"{v['sign_rules_2008_sharpe_within_0.10_everywhere']} (spread {v['sign_rules_2008_sharpe_spread_max']:.2f})")
    print(f"   5. midpoint March 2020 between sign and one sigma at {v['midpoint_march_2020_between_sign_and_size_count']} of {v['sized_cells']}, drawdown at "
          f"{v['midpoint_2020_drawdown_between_sign_and_size_count']}; 6mo std into March {v['midpoint_6mo_std_into_march_2020']:.2f}x; halved March "
          f"within 2 points of sign: {v['halved_march_2020_within_2pts_of_sign_everywhere']}; April above sign at {v['partial_april_2020_above_sign_count']} of "
          f"{2 * v['sized_cells']}; order sign, halved, midpoint at {v['sign_halved_midpoint_2020_sharpe_order_count']}; April 2025 at or above sign: "
          f"{v['partial_april_2025_at_or_above_sign_everywhere']}, within 1x at {v['partial_april_2025_within_1x_of_sign_count']}; 2022 within 0.10 of raw: "
          f"{v['partial_2022_within_0.10_of_raw_everywhere']}")
    print(f"   6. partial cuts open where the sign gate opens: {v['partial_open_where_sign_opens_everywhere']}; midpoint above-share over sign by "
          f"{v['midpoint_above_share_over_sign_band'][0]:+.1%} to {v['midpoint_above_share_over_sign_band'][1]:+.1%}, in 2-15 points: "
          f"{v['midpoint_above_share_over_sign_2_to_15pts_everywhere']}; halved within 5 points: {v['halved_above_share_within_5pts_of_sign_everywhere']}; "
          f"max over sized " + ", ".join(f"{a} {m:.2f}" for a, m in v["max_over_sized"].items()) + f"; midpoint above sign: "
          f"{v['midpoint_max_over_above_sign_somewhere']}; midpoint vol above sign everywhere: {v['midpoint_vol_above_sign_everywhere']}, under one sigma at "
          f"{v['midpoint_vol_under_size_count']}; frame Sharpe within 0.15 of sign: {v['partial_tape_sharpe_within_0.15_of_sign_everywhere']} "
          f"(max {v['partial_tape_sharpe_gap_to_sign_max']:.2f})")
    print(f"   7. cap binds over 90% seen at 24: {v['seen_cap_binds_over_90pct_at_24']}, 55-75% at 12: {v['seen_cap_binds_55_to_75pct_at_12']}; min variance and "
          f"HRP within 0.15 of unsized on the seen mix: {v['seen_minvar_hrp_mix_within_0.15_of_unsized_everywhere']}, inverse vol and risk parity within "
          f"0.10: {v['seen_invvol_rp_mix_within_0.10_of_unsized_everywhere']}; equal weight over 50% vol sleeve at 24: "
          f"{v['seen_equal_weight_vol_mix_over_50pct_at_24']}; unit equal weight above capped on seen at 24: {v['seen_equal_weight_unit_above_capped_at_24']}, "
          f"below on the holdout everywhere: {v['holdout_equal_weight_unit_below_capped_everywhere']}")


# ---------- reporting ----------

def print_holdout(study: dict) -> None:
    s = study["sleeve"]
    a = study["sleeve_agreement"]
    print(f"\nTHE 2025 HOLDOUT   vol sleeve re-run to {s['extended_last']} (main study stops {s['shipped_last']})")
    print(f"\n   the re-run against the shipped series on the {a['months_compared']} months both have: "
          f"max |diff| {a['max_abs_diff'] * 1e4:.1f} bps ({a['max_abs_diff_month']}), "
          f"{a['sign_flips']} sign flips, corr {a['correlation']:.4f}")
    print(f"\n   the sleeve's {s['new_months']} new months: Sharpe {s['holdout']['sharpe']:+.2f} "
          f"against {s['seen']['sharpe']:+.2f} on the {len(study['sleeve_agreement']) and 'seen'} history; "
          f"worst {s['worst_new_month']} at {s['worst_new_month_return']:+.2%}, "
          f"which {s['months_worse_in_history']} months of the history beat on the downside")
    print(f"\n{'month':>8} {'ret':>8}")
    for d, v in s["path"]:
        print(f"{d:>8} {v:>+8.2%}")
    for lookback, lb in study["lookbacks"].items():
        print(f"\n   {lookback}-month window, capped 5x - Sharpe, and the bootstrap gap to equal weight:")
        print(f"\n{'scheme':>14} " + " ".join(f"{k:>30}" for k in ("seen", "holdout", "all")))
        print(f"{'':>14} " + " ".join(f"{lb[k]['months']:>5} mo {lb[k]['first']}..{lb[k]['last']:<10}" for k in ("seen", "holdout", "all")))
        for name in lb["all"]["schemes"]:
            cells = []
            for k in ("seen", "holdout", "all"):
                sc = lb[k]["schemes"][name]
                b = sc["vs_equal_weight"]
                cells.append(f"{sc['sharpe']:>+6.2f}  [{b['low']:>+5.2f},{b['high']:>+5.2f}] p{b['p_not_ahead']:.2f}")
            print(f"{name:>14} " + " ".join(f"{c:>30}" for c in cells))
        print("\n   worst holdout month: " + ", ".join(f"{n} {d}" for n, d in lb["worst_holdout_month"].items()))
        print("\n   the holdout month by month, and the weight on the vol sleeve going into it:")
        names = list(lb["holdout_path"])
        print(f"\n{'month':>8} " + " ".join(f"{n[:12]:>19}" for n in names))
        for k, (d, _) in enumerate(lb["holdout_path"][names[0]]):
            print(f"{d:>8} " + " ".join(
                f"{lb['holdout_path'][n][k][1]:>+8.2%} @{lb['volcarry_weight_path'][n][k][1]:>5.0%}" for n in names))


def main() -> None:
    study = holdout_study(LOOKBACKS, HOLDOUT_FROM)
    print_holdout(study)
    panel = capped_panel(frames(volcarry_extended()))
    study["window_sweep"] = window_sweep(panel, WINDOWS, HOLDOUT_FROM)
    study["window_verdicts"] = window_verdicts(study["window_sweep"])
    print_window_sweep(study["window_sweep"], study["window_verdicts"])
    study["sleeve_window_sweep"] = sleeve_window_sweep(volcarry_extended(), SLEEVE_WINDOWS,
                                                       LOOKBACK_MONTHS, HOLDOUT_FROM)
    study["sleeve_window_verdicts"] = sleeve_window_verdicts(study["sleeve_window_sweep"])
    print_sleeve_window_sweep(study["sleeve_window_sweep"], study["sleeve_window_verdicts"])
    study["unpinned_sweep"] = unpinned_sweep(volcarry_extended(), UNPINNED, SLEEVE_WINDOWS,
                                             LOOKBACK_MONTHS, HOLDOUT_FROM)
    study["unpinned_verdicts"] = unpinned_verdicts(study["unpinned_sweep"])
    print_unpinned(study["unpinned_sweep"], study["unpinned_verdicts"])
    study.update(estimator_section())
    study.update(age_section(study))
    study.update(month_section(study))
    study.update(loss_run_section(study))
    study.update(second_loss_section(study))
    study.update(confirmation_section(study))
    study.update(size_gate_section(study))
    study.update(threshold_gate_section(study))
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def estimator_section() -> dict:
    sweep = estimator_sweep(volcarry_extended(), KEPT_MEAN, ESTIMATOR_ORDER, SLEEVE_WINDOWS,
                            LOOKBACK_MONTHS, HOLDOUT_FROM)
    verdicts = estimator_verdicts(sweep)
    print_estimator(sweep, verdicts)
    return {"estimator_sweep": sweep, "estimator_verdicts": verdicts}


def age_section(study: dict | None = None) -> dict:
    sweep = age_sweep(volcarry_extended(), KEPT_MEAN, SLEEVE_WINDOWS, LOOKBACK_MONTHS, HOLDOUT_FROM)
    verdicts = age_verdicts(sweep, None if study is None else study.get("estimator_sweep"))
    print_age(sweep, verdicts)
    return {"age_sweep": sweep, "age_verdicts": verdicts}


def month_section(study: dict | None = None) -> dict:
    volcarry = volcarry_extended()
    month = month_sweep(volcarry, MONTH_LAG, MONTH_WINDOW, MONTH_WEIGHTS, KEPT_MEAN[0], LOOKBACK_MONTHS, HOLDOUT_FROM)
    stress = stress_sweep(volcarry, STRESS_SPANS, SLEEVE_WINDOWS, STRESS_ORDER, KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    verdicts = month_verdicts(month, stress, study)
    print_month(month, stress, verdicts)
    return {"month_sweep": month, "stress_sweep": stress, "month_verdicts": verdicts}


def loss_run_section(study: dict | None = None) -> dict:
    volcarry = volcarry_extended()
    run = loss_run_sweep(volcarry, LOSS_RUN_SPAN, LOSS_RUN, LOSS_RUN_WINDOWS, loss_run_estimators(),
                         KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    level = honest_level_study(volcarry, LEVEL_SEED_MONTHS, MONTH_LAG, MONTH_WINDOW,
                               KEPT_MEAN[0][2], KEPT_MEAN[0][1], HOLDOUT_FROM)
    verdicts = loss_run_verdicts(run, level, study)
    print_loss_run(run, level, verdicts)
    return {"loss_run_sweep": run, "honest_level": level, "loss_run_verdicts": verdicts}


def second_loss_section(study: dict | None = None) -> dict:
    volcarry = volcarry_extended()
    # the spans are read here rather than from SECOND_LOSS_SPANS so that a
    # test which moves section 26's run moves this section's with it
    sweep = second_loss_sweep(volcarry, (LOSS_RUN_SPAN,) + STRESS_SPANS, LOSS_RUN, SECOND_LOSS_WINDOWS,
                              loss_run_estimators(), SECOND_LOSS, KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    book = levels_book_study(volcarry, LEVEL_SEED_MONTHS, KEPT_MEAN[0][1], KEPT_MEAN[0][2], HOLDOUT_FROM)
    verdicts = second_loss_verdicts(sweep, book, study)
    print_second_loss(sweep, book, verdicts)
    return {"second_loss_sweep": sweep, "levels_book": book, "second_loss_verdicts": verdicts}


def confirmation_section(study: dict | None = None) -> dict:
    volcarry = volcarry_extended()
    sweep = confirmation_sweep(volcarry, (LOSS_RUN_SPAN,) + STRESS_SPANS, LOSS_RUN, SECOND_LOSS_WINDOWS,
                               loss_run_estimators(), SECOND_LOSS, CONFIRM_RISES, KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    alloc = levels_allocator_study(volcarry, LEVEL_SEED_MONTHS, LEVELS_LOOKBACKS, KEPT_MEAN[0][1], KEPT_MEAN[0][2], HOLDOUT_FROM)
    seeds = level_seed_study(volcarry, LEVEL_SEEDS, KEPT_MEAN[0][1], KEPT_MEAN[0][2], HOLDOUT_FROM)
    verdicts = confirmation_verdicts(sweep, alloc, seeds, study)
    print_confirmation(sweep, alloc, seeds, verdicts)
    return {"confirmation_sweep": sweep, "levels_allocator": alloc, "level_seeds": seeds, "confirmation_verdicts": verdicts}


def size_gate_section(study: dict | None = None) -> dict:
    volcarry = volcarry_extended()
    sweep = size_gate_sweep(volcarry, (LOSS_RUN_SPAN,) + STRESS_SPANS, LOSS_RUN, SECOND_LOSS_WINDOWS,
                            loss_run_estimators(), SECOND_LOSS, CONFIRM_RISES, SIZE_GATE_SIGMAS, DEFER_MONTHS,
                            KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    alloc = normalised_allocator_study(volcarry, LEVEL_SEED_MONTHS, LEVELS_LOOKBACKS, KEPT_MEAN[0][1], KEPT_MEAN[0][2], HOLDOUT_FROM)
    verdicts = size_gate_verdicts(sweep, alloc, study)
    print_size_gate(sweep, alloc, verdicts)
    return {"size_gate_sweep": sweep, "normalised_allocator": alloc, "size_gate_verdicts": verdicts}


def threshold_gate_section(study: dict | None = None) -> dict:
    volcarry = volcarry_extended()
    sweep = threshold_gate_sweep(volcarry, (LOSS_RUN_SPAN,) + STRESS_SPANS, LOSS_RUN, SECOND_LOSS_WINDOWS,
                                 loss_run_estimators(), SECOND_LOSS, SIZE_GATE_SIGMAS, dict(THRESHOLD_SIGMAS), PARTIAL_FRACTION,
                                 KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    thresholds = gate_thresholds(volcarry, SECOND_LOSS_WINDOWS, loss_run_estimators(), SECOND_LOSS, THRESHOLD_MONTHS, THRESHOLD_GRID,
                                 KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    seen = seen_unit_panel_study(volcarry, SEEN_LOOKBACKS, VOL_TARGET, LEVERAGE_CAP, HOLDOUT_FROM)
    verdicts = threshold_gate_verdicts(sweep, thresholds, seen, study)
    print_threshold_gate(sweep, thresholds, seen, verdicts)
    return {"threshold_gate_sweep": sweep, "gate_thresholds": thresholds, "seen_unit_panel": seen, "threshold_gate_verdicts": verdicts}


def main_threshold_gate_only() -> None:
    """Section 30 on its own, beside sections 19-29."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(threshold_gate_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_size_gate_only() -> None:
    """Section 29 on its own, beside sections 19-28."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(size_gate_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_confirmation_only() -> None:
    """Section 28 on its own, beside sections 19-27."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(confirmation_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_second_loss_only() -> None:
    """Section 27 on its own, beside sections 19-26."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(second_loss_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_loss_run_only() -> None:
    """Section 26 on its own, beside sections 19-25."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(loss_run_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_month_only() -> None:
    """Section 25 on its own, beside sections 19-24."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(month_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_age_only() -> None:
    """Section 24 on its own, beside sections 19-23."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(age_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_estimator_only() -> None:
    """Section 23 on its own, written beside the sections already in the
    file instead of over them, so a new row does not re-run (and re-round)
    four sections that have not changed."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(estimator_section())
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    import sys
    if "--threshold-gate" in sys.argv[1:]:
        main_threshold_gate_only()
    elif "--size-gate" in sys.argv[1:]:
        main_size_gate_only()
    elif "--confirm" in sys.argv[1:]:
        main_confirmation_only()
    elif "--second-loss" in sys.argv[1:]:
        main_second_loss_only()
    elif "--stress-2008" in sys.argv[1:]:
        main_loss_run_only()
    elif "--month" in sys.argv[1:]:
        main_month_only()
    elif "--age" in sys.argv[1:]:
        main_age_only()
    elif "--estimator" in sys.argv[1:]:
        main_estimator_only()
    else:
        main()
