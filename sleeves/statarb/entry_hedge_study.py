"""Write the on-day ledger pair by pair, size the hedge on the pair's own divergence, and read the vol scale on 5 and 10 days.

Usage:  python -m sleeves.statarb.entry_hedge_study     (reads results/, no network)

position_hedge_study.py turned the reversal hedge on only while the pair
held a position and found that a hedge sized on the days it is on takes
the pair's return with it: the gated conditional hedge left a correlation
of +0.07 with the reversal portfolio and a gross of +0.60% over the span
against the raw +1.64%, because the reversal portfolio made +7.48%
weighted by the share of pairs on and -3.51% on the flat share. It closed
on three things it had not run. The ledger behind that number was at the
book level and ex post; pair by pair, on the days each pair is on, it
would say which pairs have any return left once the reversal is taken out
and how much of the gross sits in how few of them. The gated hedge was
sized once a month on a 250-day window and was not a different hedge on
the day the pair entered; a hedge that enters at the pair's own entry
z-score, bigger for a wider divergence, would be the version that follows
the loading inside the position rather than across it. And the vol scale
was one window, 21 days, and arrived the day after the day it was for; a
scale on 5 days would arrive sooner and overshoot more.

All three run on the same P&L cache (every pair once under the shipped
rules), in the disjoint study's random sequence, so the raw, always-on,
gated-conditional and 21-day-scaled arms are the last section's to the
digit on every column, which is the check on the harness before anything
new is read.

(a) The ledger. For every pair in a draw, on the 944 days the hedge is on,
its gross P&L is split into the part the gated conditional hedge takes
(the trailing on-day beta times the factor, on the days the pair is on)
and the residual, which is what that arm trades. Per pair: the gross
summed, the explained part summed, the residual summed, and the Sharpe of
the daily gross and of the daily residual over the same days. Then across
the fifty: how much of the positive gross the top five pairs hold, how
many pairs have a residual Sharpe outside two standard errors (the
standard error of a Sharpe on 944 days is sqrt(252/944) = 0.52), and
whether the pairs that rank high raw still rank high residual. The same
ledger is written once over all 4,950 pairs, ex post, so the pairs can be
named.

(b) The entry-sized hedge. A pair's z-score is known the day before its
position is, so the hedge on day t can be shaped by |z[t-1]|: `entry_shape`
is |z| on the day the position was taken over the entry threshold 2.0,
carried through the position, and `tracked_shape` is |z[t-1]| over 2.0 on
every day the pair is on, which shrinks as the spread closes toward the
exit at 0.5. Each shape multiplies the factor into a shaped regressor, the
beta is fit on that regressor on the on-days inside the same 250-day
window, refit monthly (`shaped_betas`, which is `conditional_betas` with a
regressor that differs by pair and day), and the hedge is minus that beta
times the shape times the factor, gated as before and charged 5 bps on its
own changes, which for the tracked shape are daily. The pooled on-day
loading by |z| bin is the ex post check on whether a wider divergence
carries a bigger loading at all.

(c) The scale windows. The last section's always-on vol-scaled hedge, with
the factor's trailing 5-day and 10-day vol over its 250-day vol in place
of the 21-day, on the same draws.

Seven predictions, written before the run:

  1. The ledger adds up to the book and the residual is noise: the
     trailing conditional hedge explains between 50% and 75% of a random
     draw's gross summed over the on-days (the book's +1.64% to +0.60%
     says 63%); the per-pair residual Sharpe averages within 0.10 of zero;
     and the share of pairs with a residual Sharpe above +1.03 (two
     standard errors on 944 days) is under 10% and within 5 points of the
     share below -1.03.
  2. The gross is concentrated and the residual no less so: the top 5 of
     50 pairs hold over 40% of the positive pair-level gross, the top 5
     hold a share of the positive residual within 10 points of that, and
     the rank correlation across the fifty between gross Sharpe and
     residual Sharpe is above +0.6, since the reversal is a shared level
     and what tells the pairs apart survives it.
  3. On the whole scan the same: fewer than 10% of the 4,950 pairs have a
     residual Sharpe above +1.03, the mean is within 0.10 of zero, and the
     pairs in the top decile of raw gross Sharpe keep under half of it
     in the residual.
  4. A wider divergence carries a bigger loading: pooled over on-days, the
     ex post beta on the factor at |z[t-1]| above 2.5 is at least 1.5
     times the beta at |z[t-1]| in (0.5, 1.5], because a spread two sigma
     from its mean is a spread whose legs sit in the deciles.
  5. The entry-sized hedge is the conditional gate again: its fitted beta
     times the mean shape is within 10% of the conditional beta (the same
     loading on average), its correlation with the reversal portfolio is
     within 0.10 of zero, its gross Sharpe within 0.05 of the gate's
     +0.10, and its tickets within 10% of the gate's 2.52%: how far a
     pair was at entry says little about where its legs sit a week later.
  6. The tracked hedge follows the loading in and pays for it: its tickets
     are at least 15% over the gate's, its gross Sharpe is under the
     gate's (it concentrates the hedge on the days after entry, when the
     reversal pays), and the loud days' share of its squared P&L is under
     13%.
  7. A shorter window arrives sooner and overshoots more: the 5-day scale
     is above the 21-day's 1.77 on 9 April 2025, 9 April is the worst day
     in at least as many 5-day draws as 21-day ones (66%), the 10-day
     sits between, and the 5-day arm's gross Sharpe is under the 21-day's
     +0.01 with an excess kurtosis over its 3.8.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sleeves.statarb import book_hedge_study as bh
from sleeves.statarb import disjoint_study as ds
from sleeves.statarb import position_hedge_study as ph
from sleeves.statarb import reversal_hedge_study as rh
from sleeves.statarb.factor_study import reversal_factor
from sleeves.statarb.scan import COST_BPS, ENTRY, EXIT, TRADING_DAYS, ZSCORE_WINDOW, sharpe

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "entry_hedge_study.json"
POSITION_HEDGE = RESULTS / "position_hedge_study.json"

N_DRAWS = ph.N_DRAWS                 # 200
HEDGE_WINDOW = ph.HEDGE_WINDOW       # 250
REFIT_EVERY = ph.REFIT_EVERY         # 21
MIN_DAYS_ON = ph.MIN_DAYS_ON         # 20
LOOKBACK, DECILE = ph.LOOKBACK, ph.DECILE
SCALE_WINDOWS = (5, 10, 21)          # the last section's 21 reproduces it
Z_BINS = ((0.5, 1.5), (1.5, 2.5), (2.5, np.inf))
TWO_SE = 2.0 * float(np.sqrt(TRADING_DAYS / 944))     # two standard errors of a Sharpe on the 944 days
TOP_PAIRS = 5
EX_DAYS = pd.to_datetime(["2025-04-09", "2025-04-10"])   # the two days the scale windows are read without
ARMS = ("raw", "always", "gated_cond", "entry_z", "tracked_z", "scaled_5", "scaled_10", "scaled_21")


def zscore_panel(scan: pd.DataFrame, trading: pd.DataFrame, window: int = ZSCORE_WINDOW) -> pd.DataFrame:
    """Every pair's rolling z-score, (days x pairs) in scan order: the
    spread y - beta x against its trailing `window`-day mean and std, which
    is scan.rolling_zscore column by column."""
    y = trading[scan["a"].to_numpy()].to_numpy(dtype=float)
    x = trading[scan["b"].to_numpy()].to_numpy(dtype=float)
    spread = pd.DataFrame(y - scan["beta"].to_numpy() * x, index=trading.index)
    r = spread.rolling(window)
    return (spread - r.mean()) / r.std()


def entry_shape(lagged: np.ndarray, z_lagged: np.ndarray, entry: float = ENTRY) -> np.ndarray:
    """|z| on the day the position was taken, over the entry threshold,
    carried through the position; 0 where the pair is flat. `z_lagged[t]`
    is z[t-1], the z the position `lagged[t]` was decided on."""
    t_len, n = lagged.shape
    on = lagged != 0
    out = np.zeros((t_len, n))
    held = np.zeros(n)
    prev = np.zeros(n, dtype=bool)
    for t in range(t_len):
        fresh = on[t] & ~prev
        held = np.where(fresh, np.abs(z_lagged[t]) / entry, held)
        out[t] = np.where(on[t], held, 0.0)
        prev = on[t]
    return np.nan_to_num(out)


def tracked_shape(lagged: np.ndarray, z_lagged: np.ndarray, entry: float = ENTRY) -> np.ndarray:
    """|z[t-1]| over the entry threshold on every day the pair is on; 0
    where it is flat. Shrinks as the spread closes toward the exit."""
    return np.nan_to_num(np.where(lagged != 0, np.abs(z_lagged) / entry, 0.0))


def shaped_betas(gross: np.ndarray, shaped: np.ndarray, on: np.ndarray, window: int = HEDGE_WINDOW,
                 refit_every: int = REFIT_EVERY, min_days: int = MIN_DAYS_ON,
                 first: int | None = None) -> np.ndarray:
    """Each pair's beta on its own shaped regressor (days x pairs), fit on
    the days inside the trailing `window` on which the pair held a
    position, held `refit_every` days; nan before the first fit, 0 where
    fewer than `min_days` on-days are in the window. With a shape of 1 in
    every cell this is position_hedge_study.conditional_betas. `first` is
    the first day a beta is wanted; by default the first day with `window`
    days of non-empty P&L behind it, as every fit in this sleeve."""
    t_len, n = gross.shape
    if first is None:
        live = np.flatnonzero(np.abs(gross).sum(axis=1) > 0)
        first = int(live[0]) + window if len(live) else t_len
    betas = np.full((t_len, n), np.nan)
    b = None
    for t in range(first, t_len):
        if b is None or (t - first) % refit_every == 0:
            g = gross[t - window:t]
            f = shaped[t - window:t]
            m = on[t - window:t].astype(float)
            n_on = m.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                gm = (g * m).sum(axis=0) / n_on
                fm = (f * m).sum(axis=0) / n_on
                num = (m * (g - gm) * (f - fm)).sum(axis=0)
                den = (m * (f - fm) ** 2).sum(axis=0)
                b = np.where((n_on >= min_days) & (den > 0), num / den, 0.0)
        betas[t] = b
    return betas


def column_sharpes(a: np.ndarray) -> np.ndarray:
    """scan.sharpe down every column: annualised mean over std, 0 where
    there is no variance."""
    sd = a.std(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = a.mean(axis=0) / sd * np.sqrt(TRADING_DAYS)
    return np.where((sd > 0) & np.isfinite(s), s, 0.0)


def top_share(contrib: np.ndarray, top: int = TOP_PAIRS) -> float:
    """The share of the positive contributions held by the `top` largest."""
    pos = np.sort(contrib[contrib > 0])[::-1]
    return float(pos[:top].sum() / pos.sum()) if pos.sum() > 0 else 0.0


def ledger(g: np.ndarray, f: np.ndarray, betas: np.ndarray, on: np.ndarray, two_se: float = TWO_SE,
           top: int = TOP_PAIRS) -> dict:
    """The on-day ledger of one book on the days the hedge is on: per pair,
    the gross, the part the gated hedge at `betas` explains, and the
    residual, as sums and as Sharpes of the daily series; then across the
    pairs, how concentrated each is and whether the residual is anything.
    The sums are averaged over the pairs, so they add up to the book."""
    explained = np.nan_to_num(betas) * on * f[:, None]
    resid = g - explained
    sg, sr = column_sharpes(g), column_sharpes(resid)
    g_sum, e_sum, r_sum = g.sum(axis=0), explained.sum(axis=0), resid.sum(axis=0)
    n = g.shape[1]
    return {"gross_sum": float(g_sum.sum() / n), "explained_sum": float(e_sum.sum() / n),
            "residual_sum": float(r_sum.sum() / n),
            "explained_share": float(e_sum.sum() / g_sum.sum()) if g_sum.sum() != 0 else float("nan"),
            "share_gross_positive": float((g_sum > 0).mean()), "share_residual_positive": float((r_sum > 0).mean()),
            "top5_share_gross": top_share(g_sum, top), "top5_share_residual": top_share(r_sum, top),
            "mean_gross_sharpe": float(sg.mean()), "std_gross_sharpe": float(sg.std(ddof=1)),
            "mean_residual_sharpe": float(sr.mean()), "std_residual_sharpe": float(sr.std(ddof=1)),
            "share_gross_above_2se": float((sg > two_se).mean()), "share_gross_below_2se": float((sg < -two_se).mean()),
            "share_residual_above_2se": float((sr > two_se).mean()),
            "share_residual_below_2se": float((sr < -two_se).mean()),
            "spearman_gross_residual": rh.spearman(sg, sr),
            "pairs_for_half_positive_gross": pairs_for_half(g_sum),
            "pairs_for_half_positive_residual": pairs_for_half(r_sum)}


def pairs_for_half(contrib: np.ndarray) -> int:
    pos = np.sort(contrib[contrib > 0])[::-1]
    if pos.sum() <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(pos), 0.5 * pos.sum()) + 1)


def loading_by_z(g: np.ndarray, f: np.ndarray, zabs: np.ndarray, on: np.ndarray, bins: tuple = Z_BINS) -> dict:
    """Pooled over every on pair-day, the ex post beta of the pair's P&L on
    the factor inside each |z[t-1]| bin, the bin's share of on-days, and
    the mean P&L and mean factor return on those pair-days."""
    out = {}
    total = on.sum()
    for lo, hi in bins:
        m = on & (zabs > lo) & (zabs <= hi)
        gg, ff = g[m], np.broadcast_to(f[:, None], g.shape)[m]
        beta = float(np.cov(gg, ff)[0, 1] / ff.var(ddof=1)) if m.sum() > 2 and ff.var() > 0 else float("nan")
        key = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"{lo:g}+"
        out[key] = {"beta": beta, "share_of_on_days": float(m.sum() / total) if total else 0.0,
                    "mean_gross": float(gg.mean()) if m.any() else float("nan"),
                    "mean_factor": float(ff.mean()) if m.any() else float("nan")}
    return out


def scale_stats(factor: np.ndarray, idx: pd.DatetimeIndex, live: np.ndarray, windows: tuple = SCALE_WINDOWS,
                long: int = HEDGE_WINDOW, beta: float = 0.079) -> dict:  # beta: the always-on hedge's mean
    """Each window's scale on the days that decide the span, its range on
    the hedged days, its mean on the factor's loudest 5% of days, the lag
    at which it correlates most with |factor| (the days after the move it
    was for), and what the scale adds to the always-on hedge: a position
    of -beta (s - 1) in the factor, which is a bet on the factor's return
    from its own trailing vol, summed, as a Sharpe, by year, and without
    the two April 2025 days."""
    f_on = factor[live]
    days = idx[live]
    loud = np.abs(f_on) >= np.percentile(np.abs(f_on), 95)
    keep = ~days.isin(EX_DAYS)
    out = {}
    for w in windows:
        s = ph.vol_scale(factor, w, long)
        s_on = s[live]
        lags = range(0, 31)
        corr = [float(np.corrcoef(s_on[k:], np.abs(f_on[:len(f_on) - k]))[0, 1]) for k in lags]
        day = {d: float(s[idx.get_loc(pd.Timestamp(d))]) for d in ("2025-04-03", "2025-04-09", "2025-04-10")}
        timing = pd.Series(-beta * (s_on - 1.0) * f_on, index=days)
        out[str(w)] = {"on_days": day, "min": float(s_on.min()), "max": float(s_on.max()), "mean": float(s_on.mean()),
                       "mean_on_loud_days": float(s_on[loud].mean()), "share_above_1_5": float((s_on > 1.5).mean()),
                       "peak_lag_days": int(np.argmax(corr)), "peak_corr": float(max(corr)),
                       "corr_with_factor": float(np.corrcoef(s_on, f_on)[0, 1]),
                       "factor_mean_when_above_1_5": float(f_on[s_on > 1.5].mean()),
                       "factor_mean_when_below_0_7": float(f_on[s_on < 0.7].mean()),
                       "timing_sum": float(timing.sum()), "timing_sharpe": sharpe(timing),
                       "timing_sum_ex_days": float(timing[keep].sum()), "timing_sharpe_ex_days": sharpe(timing[keep]),
                       "timing_by_year": {str(y): float(v) for y, v in timing.groupby(days.year).sum().items()}}
    return out


def hedge_a_draw(rows: np.ndarray, panels: dict, factor: pd.Series, weights: np.ndarray, z_lagged: np.ndarray,
                 window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY, cost_bps: float = COST_BPS) -> dict:
    """One draw under the eight arms, all read on the days the hedge is on,
    with the on-day ledger of the gated conditional arm."""
    idx = panels["gross"].index
    g = panels["gross"].iloc[:, rows].to_numpy()
    n = panels["net"].iloc[:, rows].to_numpy()
    lagged = panels["lagged"].iloc[:, rows].to_numpy()
    on = lagged != 0
    f = np.nan_to_num(factor.to_numpy(dtype=float), nan=0.0)
    zl = z_lagged[:, rows]
    betas = rh.factor_betas(g, f, window, refit_every)
    cond, _ = ph.conditional_betas(g, f, on, window, refit_every)
    live = ~np.isnan(betas[:, 0])
    first = int(np.argmax(live))
    shapes = {"entry_z": entry_shape(lagged, zl), "tracked_z": tracked_shape(lagged, zl)}
    shaped = {k: shaped_betas(g, s * f[:, None], on, window, refit_every) for k, s in shapes.items()}
    scales = {w: ph.vol_scale(f, w, window) for w in SCALE_WINDOWS}
    rate = cost_bps / 10_000.0
    costs = g - n
    gate = on.astype(float)

    def arm(hedge_betas: np.ndarray, gated: bool, shape: np.ndarray | None = None) -> tuple:
        size = hedge_betas if shape is None else hedge_betas * shape
        b = np.nan_to_num(size) * (gate if gated else 1.0)
        hedged = g - b * f[:, None]
        tickets = (ph.gated_turnover(size, on, weights) if gated else rh.factor_turnover(size, weights)) * rate
        return hedged.mean(axis=1), (hedged - costs - tickets).mean(axis=1), tickets.mean(axis=1)

    books = {"raw": (g.mean(axis=1), n.mean(axis=1), np.zeros(len(idx))),
             "always": arm(betas, False), "gated_cond": arm(cond, True),
             "entry_z": arm(shaped["entry_z"], True, shapes["entry_z"]),
             "tracked_z": arm(shaped["tracked_z"], True, shapes["tracked_z"])}
    for w in SCALE_WINDOWS:
        books[f"scaled_{w}"] = arm(betas * scales[w][:, None], False)
    out = {}
    f_on = f[live]
    keep = ~idx[live].isin(EX_DAYS)
    for name, (gb, nb, tk) in books.items():
        s = bh.book_stats(pd.Series(gb[live], index=idx[live]), pd.Series(nb[live], index=idx[live]),
                          factor.iloc[first:])
        s.update(ph.loud_stats(gb[live], f_on))
        s["hedge_cost_total"] = float(tk[live].sum())
        s["gross_sharpe_ex_days"] = sharpe(pd.Series(gb[live][keep]))
        out[name] = s
    on_live = on[live]
    meta = {"first_day": str(idx[first].date()), "days_on": int(live.sum()),
            "mean_beta": float(betas[live].mean()), "mean_cond_beta": float(cond[live].mean()),
            "entry_z_mean": float(np.abs(zl[live][(np.diff(on[first - 1:].astype(int), axis=0) == 1)]).mean()),
            "own_cost_total": float(costs[live].mean(axis=1).sum())}
    for k in shapes:
        s_on = shapes[k][live][on_live]
        meta[f"{k}_shape_mean"] = float(s_on.mean())
        meta[f"{k}_beta_mean"] = float(shaped[k][live].mean())
        meta[f"{k}_loading_mean"] = float((shaped[k][live] * shapes[k][live])[on_live].mean())
        meta[f"{k}_corr_with_cond"] = float(np.corrcoef(shaped[k][live].ravel(), cond[live].ravel())[0, 1])
    out["hedge"] = meta
    out["ledger"] = ledger(g[live], f_on, cond[live], on_live)
    out["loading_by_z"] = loading_by_z(g[live], f_on, np.abs(zl[live]), on_live)
    return out


def hedge_draws(scan: pd.DataFrame, trading: pd.DataFrame, panels: dict, factor: pd.Series, weights: np.ndarray,
                z_lagged: np.ndarray, n_draws: int = N_DRAWS, seed: int = 0, window: int = HEDGE_WINDOW,
                refit_every: int = REFIT_EVERY) -> dict:
    """The random and cross matchings of the disjoint study, in its
    sequence, so the arms the last two sections ran are theirs to the digit."""
    rng = np.random.default_rng(seed)
    names = list(trading.columns)
    index = ds.pair_index(scan)
    sector = {**dict(zip(scan["a"], scan["sector_a"])), **dict(zip(scan["b"], scan["sector_b"]))}
    draws = {"random": [], "cross": []}
    for _ in range(n_draws):
        random = ds.draw_random(rng, names, index)
        cross = ds.draw_cross(rng, names, index, sector)
        ds.draw_same(rng, names, index, sector)
        ds.draw_overlap(rng, len(scan))
        draws["random"].append(hedge_a_draw(random, panels, factor, weights, z_lagged, window, refit_every))
        draws["cross"].append(hedge_a_draw(cross, panels, factor, weights, z_lagged, window, refit_every))
    out = {}
    for kind, rows in draws.items():
        out[kind] = {arm: ds.summarise(pd.DataFrame([d[arm] for d in rows])) for arm in ARMS + ("hedge", "ledger")}
        out[kind]["hedge"]["first_day"] = rows[0]["hedge"]["first_day"]
        for arm in ARMS:
            for col in ("best_day", "worst_day"):
                days = pd.Series([d[arm][col] for d in rows]).value_counts(normalize=True)
                out[kind][arm][f"{col}_top3"] = {str(k): float(v) for k, v in days.iloc[:3].items()}
        bins = rows[0]["loading_by_z"]
        out[kind]["loading_by_z"] = {
            b: {k: float(np.nanmean([d["loading_by_z"][b][k] for d in rows])) for k in bins[b]} for b in bins}
    return out


def scan_ledger(scan: pd.DataFrame, panels: dict, factor: pd.Series, z_lagged: np.ndarray, first_day: str,
                window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY, top: int = 10) -> dict:
    """The same ledger over every pair in the scan on the draws' days, with
    the pairs named: the ten with the most residual left and the ten with
    the least, and what the raw top decile keeps."""
    idx = panels["gross"].index
    g = panels["gross"].to_numpy()
    on = panels["lagged"].to_numpy() != 0
    f = np.nan_to_num(factor.to_numpy(dtype=float), nan=0.0)
    first = int(idx.get_loc(pd.Timestamp(first_day)))
    cond = shaped_betas(g, np.broadcast_to(f[:, None], g.shape), on, window, refit_every, first=first)
    live = np.arange(len(idx)) >= first
    led = ledger(g[live], f[live], cond[live], on[live])
    explained = np.nan_to_num(cond[live]) * on[live] * f[live][:, None]
    sg, sr = column_sharpes(g[live]), column_sharpes(g[live] - explained)
    decile = sg >= np.percentile(sg, 90)
    bottom = sg <= np.percentile(sg, 10)
    names = (scan["a"] + "-" + scan["b"]).to_numpy()
    order = np.argsort(sr)
    row = lambda i: {"pair": str(names[i]), "gross_sharpe": float(sg[i]), "residual_sharpe": float(sr[i]),
                     "on_day_beta": float(np.nanmean(cond[live][:, i])), "same_sector": bool(scan["same_sector"].iloc[i])}
    led.update({"pairs": int(g.shape[1]), "days": int(live.sum()),
                "top_decile_raw_mean_gross_sharpe": float(sg[decile].mean()),
                "top_decile_raw_mean_residual_sharpe": float(sr[decile].mean()),
                "share_of_top_decile_still_above_2se": float((sr[decile] > TWO_SE).mean()),
                "bottom_decile_raw_mean_gross_sharpe": float(sg[bottom].mean()),
                "bottom_decile_raw_mean_residual_sharpe": float(sr[bottom].mean()),
                "top_residual": [row(i) for i in order[::-1][:top]], "bottom_residual": [row(i) for i in order[:top]],
                "loading_by_z": loading_by_z(g[live], f[live], np.abs(z_lagged[live]), on[live])})
    return led


def verdicts(hedge: dict, full: dict, scales: dict) -> list[dict]:
    """Seven predictions scored on the random draws, the scan ledger and
    the scale windows."""
    h = hedge["random"]
    gat, ent, trk = h["gated_cond"], h["entry_z"], h["tracked_z"]
    s5, s10, s21 = h["scaled_5"], h["scaled_10"], h["scaled_21"]
    led, meta, bins = h["ledger"], h["hedge"], h["loading_by_z"]
    m = lambda d, k: d[k]["mean"]
    expl = m(led, "explained_sum") / m(led, "gross_sum")      # the ratio of the means: a draw's own gross can be near zero
    above, below = m(led, "share_residual_above_2se"), m(led, "share_residual_below_2se")
    top_g, top_r = m(led, "top5_share_gross"), m(led, "top5_share_residual")
    rho = m(led, "spearman_gross_residual")
    beta_lo, beta_hi = bins["0.5-1.5"]["beta"], bins["2.5+"]["beta"]
    ratio = beta_hi / beta_lo if beta_lo else float("inf")
    load_ratio = m(meta, "entry_z_loading_mean") / m(meta, "mean_cond_beta")
    t_gat, t_ent, t_trk = m(gat, "hedge_cost_total"), m(ent, "hedge_cost_total"), m(trk, "hedge_cost_total")
    worst = lambda a: a["worst_day_top3"].get("2025-04-09", 0.0)
    keep = full["top_decile_raw_mean_residual_sharpe"] / full["top_decile_raw_mean_gross_sharpe"]
    return [
        {"claim": "ledger: hedge explains 50-75% of on-day gross; per-pair residual Sharpe mean within 0.10 of zero; "
                  "share above +2 SE under 10% and within 5 points of the share below",
         "measured": f"explained {m(led, 'explained_sum'):+.2%} of {m(led, 'gross_sum'):+.2%} ({expl:.0%}; the per-draw "
                     f"share's median {led['explained_share']['p50']:.0%}); mean residual Sharpe {m(led, 'mean_residual_sharpe'):+.3f} (gross "
                     f"{m(led, 'mean_gross_sharpe'):+.3f}); above {above:.1%}, below {below:.1%} (2 SE = {TWO_SE:.2f})",
         "held": bool(0.50 <= expl <= 0.75 and abs(m(led, "mean_residual_sharpe")) <= 0.10 and above < 0.10
                      and abs(above - below) <= 0.05)},
        {"claim": "top 5 of 50 pairs hold over 40% of the positive gross; residual top-5 share within 10 points; "
                  "Spearman gross vs residual Sharpe above +0.6",
         "measured": f"top-5 share gross {top_g:.0%}, residual {top_r:.0%}; {m(led, 'pairs_for_half_positive_gross'):.1f} "
                     f"pairs for half the positive gross; Spearman {rho:+.2f}",
         "held": bool(top_g > 0.40 and abs(top_g - top_r) <= 0.10 and rho > 0.6)},
        {"claim": "scan: under 10% of 4,950 pairs with residual Sharpe above +2 SE, mean within 0.10 of zero, raw top "
                  "decile keeps under half its Sharpe",
         "measured": f"above {full['share_residual_above_2se']:.1%} (gross {full['share_gross_above_2se']:.1%}), "
                     f"mean {full['mean_residual_sharpe']:+.3f}; top decile raw {full['top_decile_raw_mean_gross_sharpe']:+.2f} "
                     f"-> residual {full['top_decile_raw_mean_residual_sharpe']:+.2f} ({keep:.0%})",
         "held": bool(full["share_residual_above_2se"] < 0.10 and abs(full["mean_residual_sharpe"]) <= 0.10
                      and keep < 0.5)},
        {"claim": "pooled on-day beta at |z| > 2.5 at least 1.5x the beta at |z| in (0.5, 1.5]",
         "measured": "; ".join(f"|z| {b}: beta {v['beta']:.3f} on {v['share_of_on_days']:.0%} of on-days"
                               for b, v in bins.items()) + f"; ratio {ratio:.2f}",
         "held": bool(ratio >= 1.5)},
        {"claim": "entry-sized hedge: loading within 10% of the conditional beta, corr within 0.10 of zero, gross "
                  "Sharpe within 0.05 of the gate's, tickets within 10%",
         "measured": f"loading {m(meta, 'entry_z_loading_mean'):.3f} vs {m(meta, 'mean_cond_beta'):.3f} "
                     f"({load_ratio:.2f}; shape {m(meta, 'entry_z_shape_mean'):.2f}, entry |z| {m(meta, 'entry_z_mean'):.2f}); "
                     f"corr {m(ent, 'corr_with_reversal_decile'):+.3f}; gross {m(gat, 'gross_sharpe'):+.3f} -> "
                     f"{m(ent, 'gross_sharpe'):+.3f}; tickets {t_gat:.2%} -> {t_ent:.2%} ({t_ent / t_gat - 1:+.0%})",
         "held": bool(0.9 <= load_ratio <= 1.1 and abs(m(ent, "corr_with_reversal_decile")) <= 0.10
                      and abs(m(ent, "gross_sharpe") - m(gat, "gross_sharpe")) <= 0.05
                      and 0.9 <= t_ent / t_gat <= 1.1)},
        {"claim": "tracked hedge: tickets 15%+ over the gate's, gross Sharpe under the gate's, loud share under 13%",
         "measured": f"tickets {t_gat:.2%} -> {t_trk:.2%} ({t_trk / t_gat - 1:+.0%}); gross {m(gat, 'gross_sharpe'):+.3f} -> "
                     f"{m(trk, 'gross_sharpe'):+.3f}; loud share {m(gat, 'var_share_loud'):.1%} -> "
                     f"{m(trk, 'var_share_loud'):.1%}; corr {m(trk, 'corr_with_reversal_decile'):+.3f}",
         "held": bool(t_trk / t_gat >= 1.15 and m(trk, "gross_sharpe") < m(gat, "gross_sharpe")
                      and m(trk, "var_share_loud") < 0.13)},
        {"claim": "5-day scale above the 21-day's on 2025-04-09; 9 April the worst day in at least as many 5-day draws "
                  "as 21-day, 10-day between; 5-day gross Sharpe under the 21-day's, kurtosis over it",
         "measured": f"scale on 9 Apr 2025: 5d {scales['5']['on_days']['2025-04-09']:.2f}, 10d "
                     f"{scales['10']['on_days']['2025-04-09']:.2f}, 21d {scales['21']['on_days']['2025-04-09']:.2f}; "
                     f"worst day 9 Apr in {worst(s5):.0%} / {worst(s10):.0%} / {worst(s21):.0%}; gross "
                     f"{m(s5, 'gross_sharpe'):+.3f} / {m(s10, 'gross_sharpe'):+.3f} / {m(s21, 'gross_sharpe'):+.3f}; "
                     f"kurtosis {m(s5, 'excess_kurtosis'):.1f} / {m(s10, 'excess_kurtosis'):.1f} / {m(s21, 'excess_kurtosis'):.1f}",
         "held": bool(scales["5"]["on_days"]["2025-04-09"] > scales["21"]["on_days"]["2025-04-09"]
                      and worst(s5) >= worst(s21) and worst(s21) <= worst(s10) <= worst(s5)
                      and m(s5, "gross_sharpe") < m(s21, "gross_sharpe")
                      and m(s5, "excess_kurtosis") > m(s21, "excess_kurtosis"))},
    ]


def saved_position_hedge(path: Path = POSITION_HEDGE) -> dict | None:
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)


LABELS = {"raw": "raw", "always": "always on", "gated_cond": "gated, conditional beta",
          "entry_z": "gated, sized at entry |z|", "tracked_z": "gated, tracking |z|",
          "scaled_5": "always on, 5-day vol scale", "scaled_10": "always on, 10-day vol scale",
          "scaled_21": "always on, 21-day vol scale"}
REPRODUCED = (("raw", "raw", "gross_sharpe"), ("always", "always", "gross_sharpe"), ("always", "always", "sharpe"),
              ("gated_cond", "gated_cond", "gross_sharpe"), ("gated_cond", "gated_cond", "sharpe"),
              ("gated_cond", "gated_cond", "hedge_cost_total"), ("scaled_21", "scaled", "gross_sharpe"))


def main(n_draws: int = N_DRAWS, window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY,
         seed: int = 0, out: Path = OUT) -> None:
    scan = pd.read_parquet(RESULTS / "scan.parquet")
    trading = pd.read_parquet(RESULTS / "trading.parquet")
    print(f"{len(scan):,} pairs on {trading.shape[1]} names, every pair once under the shipped rules...")
    panels = ds.pair_panels(scan, trading)
    factor = reversal_factor(trading, LOOKBACK, DECILE)
    weights = rh.reversal_weights(trading, LOOKBACK, DECILE).to_numpy()
    z_lagged = zscore_panel(scan, trading).shift(1).to_numpy()

    print(f"{n_draws} draws under eight arms ({window}-day beta, refit every {refit_every}; shapes at entry |z| and "
          f"tracking |z| over {ENTRY:g}; scales on {SCALE_WINDOWS} days)...")
    hedge = hedge_draws(scan, trading, panels, factor, weights, z_lagged, n_draws, seed, window, refit_every)
    saved = saved_position_hedge()
    reproduced = {f"{arm}_random_{col}": hedge["random"][arm][col]["mean"] for arm, _, col in REPRODUCED}
    if saved is not None:
        s = saved["hedge"]["random"]
        for arm, old, col in REPRODUCED:
            reproduced[f"saved_{arm}_random_{col}"] = s[old][col]["mean"]
        reproduced["matches_saved"] = bool(all(
            abs(reproduced[f"{arm}_random_{col}"] - reproduced[f"saved_{arm}_random_{col}"]) < 1e-9
            for arm, _, col in REPRODUCED))
        print("reproduced against position_hedge_study.json: " + "; ".join(
            f"{arm} {col} {reproduced[f'{arm}_random_{col}']:+.6f} / {reproduced[f'saved_{arm}_random_{col}']:+.6f}"
            for arm, _, col in REPRODUCED) + f" ({'match' if reproduced['matches_saved'] else 'DIFFER'})")

    first_day = hedge["random"]["hedge"]["first_day"]
    f = np.nan_to_num(factor.to_numpy(dtype=float), nan=0.0)
    live = np.arange(len(trading)) >= int(trading.index.get_loc(pd.Timestamp(first_day)))
    scales = scale_stats(f, trading.index, live, beta=hedge["random"]["hedge"]["mean_beta"]["mean"])
    print("\nscan ledger over every pair on the same days...")
    full = scan_ledger(scan, panels, factor, z_lagged, first_day, window, refit_every)

    cols = ("gross_sharpe", "sharpe", "gross_return", "daily_vol", "excess_kurtosis", "corr_with_reversal_decile",
            "corr_loud", "var_share_loud", "hedge_cost_total")
    for kind, label in (("random", "random"), ("cross", "cross sector")):
        print(f"\n{label} draws, {hedge[kind]['hedge']['days_on']['mean']:.0f} days from {hedge[kind]['hedge']['first_day']}")
        print(f"{'arm':<30} {'gross Sh':>9} {'net Sh':>8} {'gross ret':>10} {'vol':>7} {'kurt':>6} {'rev corr':>9} "
              f"{'loud corr':>9} {'loud var':>8} {'tickets':>8} {'best day':>15} {'worst day':>15}")
        for arm in ARMS:
            s = hedge[kind][arm]
            mm = {c: s[c]["mean"] for c in cols}
            print(f"{LABELS[arm]:<30} {mm['gross_sharpe']:>+9.2f} {mm['sharpe']:>+8.2f} {mm['gross_return']:>+10.2%} "
                  f"{mm['daily_vol']:>7.3%} {mm['excess_kurtosis']:>6.1f} {mm['corr_with_reversal_decile']:>+9.2f} "
                  f"{mm['corr_loud']:>+9.2f} {mm['var_share_loud']:>8.0%} {mm['hedge_cost_total']:>8.2%} "
                  f"{s['best_day']['most_common']} {s['best_day']['share']:>3.0%} "
                  f"{s['worst_day']['most_common']} {s['worst_day']['share']:>3.0%}")
        print("   gross Sharpe without 9-10 April 2025: " + ", ".join(
            f"{LABELS[arm]} {hedge[kind][arm]['gross_sharpe_ex_days']['mean']:+.2f}" for arm in ARMS))
        meta = hedge[kind]["hedge"]
        print(f"   mean beta {meta['mean_beta']['mean']:.3f}, conditional {meta['mean_cond_beta']['mean']:.3f}; entry |z| "
              f"{meta['entry_z_mean']['mean']:.2f}; " + "; ".join(
                  f"{k}: shape {meta[f'{k}_shape_mean']['mean']:.2f}, beta {meta[f'{k}_beta_mean']['mean']:.3f}, loading "
                  f"{meta[f'{k}_loading_mean']['mean']:.3f}, corr with cond. beta {meta[f'{k}_corr_with_cond']['mean']:+.2f}"
                  for k in ("entry_z", "tracked_z")))
        led = hedge[kind]["ledger"]
        print(f"   ledger: gross {led['gross_sum']['mean']:+.2%} = explained {led['explained_sum']['mean']:+.2%} + residual "
              f"{led['residual_sum']['mean']:+.2%} ({led['explained_share']['mean']:.0%} explained); pairs positive "
              f"{led['share_gross_positive']['mean']:.0%} gross / {led['share_residual_positive']['mean']:.0%} residual; "
              f"top-5 share {led['top5_share_gross']['mean']:.0%} / {led['top5_share_residual']['mean']:.0%}; "
              f"{led['pairs_for_half_positive_gross']['mean']:.1f} / {led['pairs_for_half_positive_residual']['mean']:.1f} "
              f"pairs for half; per-pair Sharpe {led['mean_gross_sharpe']['mean']:+.3f} +/- {led['std_gross_sharpe']['mean']:.2f} "
              f"gross, {led['mean_residual_sharpe']['mean']:+.3f} +/- {led['std_residual_sharpe']['mean']:.2f} residual; "
              f"above 2 SE {led['share_gross_above_2se']['mean']:.1%} / {led['share_residual_above_2se']['mean']:.1%}, below "
              f"{led['share_gross_below_2se']['mean']:.1%} / {led['share_residual_below_2se']['mean']:.1%}; Spearman "
              f"{led['spearman_gross_residual']['mean']:+.2f}")
        print("   loading by |z| the day before: " + "; ".join(
            f"{b}: beta {v['beta']:.3f}, {v['share_of_on_days']:.0%} of on-days, mean gross {v['mean_gross'] * 1e4:+.2f} bps, "
            f"mean factor {v['mean_factor'] * 1e4:+.1f} bps"
            for b, v in hedge[kind]["loading_by_z"].items()))
        for arm in ("entry_z", "tracked_z", "scaled_5", "scaled_10"):
            s = hedge[kind][arm]
            print(f"   {LABELS[arm]} best: " + ", ".join(f"{d} {v:.0%}" for d, v in s["best_day_top3"].items())
                  + "; worst: " + ", ".join(f"{d} {v:.0%}" for d, v in s["worst_day_top3"].items()))

    print(f"\nscan ledger, {full['pairs']:,} pairs on {full['days']} days: explained {full['explained_share']:.0%}; per-pair "
          f"Sharpe {full['mean_gross_sharpe']:+.3f} +/- {full['std_gross_sharpe']:.2f} gross, "
          f"{full['mean_residual_sharpe']:+.3f} +/- {full['std_residual_sharpe']:.2f} residual; above 2 SE "
          f"{full['share_gross_above_2se']:.1%} / {full['share_residual_above_2se']:.1%}, below "
          f"{full['share_gross_below_2se']:.1%} / {full['share_residual_below_2se']:.1%}; Spearman "
          f"{full['spearman_gross_residual']:+.2f}; raw top decile {full['top_decile_raw_mean_gross_sharpe']:+.2f} -> "
          f"{full['top_decile_raw_mean_residual_sharpe']:+.2f}, {full['share_of_top_decile_still_above_2se']:.0%} still above 2 SE; "
          f"bottom decile {full['bottom_decile_raw_mean_gross_sharpe']:+.2f} -> {full['bottom_decile_raw_mean_residual_sharpe']:+.2f}")
    print("   loading by |z|: " + "; ".join(f"{b}: {v['beta']:.3f} ({v['share_of_on_days']:.0%})"
                                              for b, v in full["loading_by_z"].items()))
    for key in ("top_residual", "bottom_residual"):
        print(f"   {key}: " + ", ".join(f"{r['pair']} {r['residual_sharpe']:+.2f} (raw {r['gross_sharpe']:+.2f}, beta "
                                         f"{r['on_day_beta']:.2f})" for r in full[key][:5]))
    print("\nscale windows: " + "; ".join(
        f"{w}d: 3 Apr {s['on_days']['2025-04-03']:.2f}, 9 Apr {s['on_days']['2025-04-09']:.2f}, 10 Apr "
        f"{s['on_days']['2025-04-10']:.2f}, range {s['min']:.2f}-{s['max']:.2f}, on loud days {s['mean_on_loud_days']:.2f}, "
        f"peak corr with |f| at lag {s['peak_lag_days']} ({s['peak_corr']:+.2f}); corr with f {s['corr_with_factor']:+.3f}; "
        f"f averages {s['factor_mean_when_above_1_5'] * 1e4:+.1f} bps when s > 1.5 and {s['factor_mean_when_below_0_7'] * 1e4:+.1f} "
        f"when s < 0.7; the scale's own bet {s['timing_sum']:+.2%} (Sharpe {s['timing_sharpe']:+.2f}; without 9-10 April "
        f"{s['timing_sum_ex_days']:+.2%}, {s['timing_sharpe_ex_days']:+.2f}; by year "
        + ", ".join(f"{y} {v:+.2%}" for y, v in s['timing_by_year'].items()) + ")" for w, s in scales.items()))

    scored = verdicts(hedge, full, scales)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    payload = {"settings": {"draws": n_draws, "pairs_per_draw": ds.PAIRS_PER_DRAW, "cost_bps": COST_BPS,
                            "zscore_window": ZSCORE_WINDOW, "entry": ENTRY, "exit": EXIT, "hedge_window": window,
                            "refit_every": refit_every, "lookback": LOOKBACK, "decile": DECILE,
                            "scale_windows": list(SCALE_WINDOWS), "min_days_on": MIN_DAYS_ON,
                            "z_bins": [[lo, (hi if np.isfinite(hi) else None)] for lo, hi in Z_BINS],
                            "two_se": TWO_SE, "top_pairs": TOP_PAIRS, "arms": list(ARMS), "seed": seed},
               "reproduced": reproduced, "hedge": hedge, "scan_ledger": full, "scales": scales, "verdicts": scored}
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--draws", type=int, default=N_DRAWS)
    parser.add_argument("--window", type=int, default=HEDGE_WINDOW, help="days behind a beta")
    parser.add_argument("--refit", type=int, default=REFIT_EVERY, help="days a beta is held")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.draws, args.window, args.refit, args.seed, args.out)
