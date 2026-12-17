"""Trade the timing signal the ledger found: a position in the reversal portfolio itself, sized on how many spreads are wide.

Usage:  python -m sleeves.statarb.timing_signal_study     (reads results/, no network)

entry_hedge_study.py pooled every on pair-day by the pair's own |z| the
day before and found the loading flat, 0.162, 0.170 and 0.161 at |z| of
0.5-1.5, 1.5-2.5 and over 2.5, while the reversal portfolio's own return
on those pair-days rose with |z|: -2.9, +4.0 and +11.9 bps a day against
+4.2 on the span. It closed on that as a timing signal the sleeve had not
traded: the share of the scan's pairs beyond |z| 2.5 the day before is a
forecast of the factor that the pairs book is a noisy and expensive
version of, and a position in the portfolio itself on that signal, with
its half a notional of turnover a day charged, would say whether there is
a trade in it. It also left the walk-forward question on this span: the
ledger's 4,950 ranks were read once over the 944 days, and whether they
hold from one half to the other is the thing to read before any pair is
called better than another.

(a) The reproduction. The pooled loading-by-|z| table is rebuilt first,
on the disjoint study's 200 random and 200 cross-sector draws in their
sequence and over the whole scan, with no beta fit in the way: the beta,
the share of on-days, the pair's mean gross and the factor's mean return
in each bin are entry_hedge_study.json's to the digit, and so are the
scan ledger's mean gross Sharpe, mean residual Sharpe and Spearman, since
the conditional betas over all 4,950 pairs are refit for the rank
stability. That is the check on the harness before anything new is read.

(b) The signal. On day t, the share of the scan's 4,950 pairs whose
|z[t-1]| is over a threshold, at 2.0, 2.5 and 3.0 (the count is the share
times 4,950, since every pair has a z from the sixty-first day), and the
cross-sectional mean of |z[t-1]| as the version with no threshold. The
z-score on t-1 is what the position on t was decided on, so the signal is
known at the close before the day it is used, like everything in this
sleeve. Each signal is read against its own trailing 250 days ending on
the day itself: a standardised value u (the signal less the window's mean,
over its std) and a rank in the window, between 0 and 1. The day-level
sort is the day-level version of the pair-day table: the factor's mean
return by tercile of the rank, and the IC between u and the day's factor
return.

(c) The arms. A position p[t] in the reversal portfolio, P&L p[t] f[t]:
always long (p = 1, the factor itself, which is the reference); sign (+1
when u > 0, -1 when u < 0); linear (u, clipped at +/-3); the top-tercile
gate (1 when the rank is 2/3 or over, else 0); and rank (2 rank - 1, the
sign with a slope). The position holds p[t] times the portfolio's name
weights, so what it trades each day is the change in that notional summed
over the names - the portfolio's own rebalancing while it is on, the whole
position at every change in p - charged 5 bps a unit, the sleeve's rate.
Per arm: gross and net Sharpe, sum, vol, kurtosis, hit rate (the share of
days with a position on which p f > 0), turnover a day, the breakeven
cost in bps, the best and worst day, and gross and net Sharpe by year,
on the 944 days from 28 March 2022 the ledger used.

(d) Rank stability. The scan ledger's per-pair gross and residual Sharpes
on the first 472 days and the second 472, the Spearman between the halves,
and what the first half's top and bottom decile averaged in the second.

Nine predictions, written before the run:

  1. The factor itself: always long over the 944 days has a gross Sharpe
     between +0.30 and +0.50 (+4.2 bps a day on a vol near 1.6%), turns
     over 0.45-0.55 of its notional a day, and its net Sharpe at 5 bps is
     positive and under +0.25.
  2. The signal is slow and thin: the share beyond 2.5 averages 3-8% of
     the pairs (10% of on-days at a share on of 0.48, and a flat pair past
     2.5 is a pair about to enter), its lag-1 autocorrelation is over 0.90
     (a 60-day rolling statistic moves a sixtieth a day), and the sign of
     u changes on under 10% of days.
  3. The day-level sort has the pair-day table's direction, diluted: the
     factor's mean return on the top tercile of days by the trailing rank
     of the share beyond 2.5 is 4-12 bps a day over its mean on the bottom
     tercile, the gap is positive at 2.0 and 3.0 too, and the Pearson IC
     between u and the factor's return is between +0.02 and +0.10.
  4. The top-tercile gate at 2.5 has a gross Sharpe at least 0.15 over the
     always-long's, turns over under 0.25 a day (a third of the days at the
     portfolio's half, plus its own ins and outs), and its net Sharpe is
     over the always-long's net, with a breakeven over 5 bps.
  5. The sign arm is the always-long arm with a short leg that earns
     nothing: its gross Sharpe is within 0.10 of the always-long's, its
     turnover is over 0.50 a day (a unit position on every day, plus the
     flips), and its net Sharpe is under the always-long's.
  6. The linear arm bets biggest after the biggest move: 9 April 2025 is
     its best day, its excess kurtosis is over the always-long's, and its
     gross Sharpe is over the sign arm's.
  7. The threshold does not matter: the tercile gates at 2.0, 2.5 and 3.0
     have gross Sharpes within 0.15 of one another, and the gate on the
     mean |z| is within 0.15 of the gate at 2.5.
  8. The gate's gross is positive in at least three of the four years and
     2025 is its best year by gross Sharpe, since the share of wide spreads
     after 3 April 2025 has it long the factor on 9 April.
  9. The ranks do not hold: the Spearman between the first-half and
     second-half per-pair residual Sharpes across the 4,950 pairs is within
     +/-0.10 of zero, so is the gross one, and the first half's top decile
     averages a second-half residual Sharpe within 0.15 of the second
     half's mean over all pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sleeves.statarb import disjoint_study as ds
from sleeves.statarb import entry_hedge_study as eh
from sleeves.statarb import reversal_hedge_study as rh
from sleeves.statarb.continuation_study import lumpiness
from sleeves.statarb.factor_study import reversal_factor
from sleeves.statarb.scan import COST_BPS, ENTRY, EXIT, TRADING_DAYS, ZSCORE_WINDOW, sharpe

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "timing_signal_study.json"
ENTRY_HEDGE = RESULTS / "entry_hedge_study.json"

N_DRAWS = eh.N_DRAWS                 # 200
HEDGE_WINDOW = eh.HEDGE_WINDOW       # 250: the beta window, and the day the ledger's span starts
REFIT_EVERY = eh.REFIT_EVERY         # 21
LOOKBACK, DECILE = eh.LOOKBACK, eh.DECILE
SIGNAL_WINDOW = 250                  # days a signal is read against
THRESHOLDS = (2.0, 2.5, 3.0)
MAIN = "2.5"
SIGNALS = ("2", "2.5", "3", "mean_abs_z", "share_on")
RULES = ("always", "sign", "linear", "tercile", "rank")
LINEAR_CLIP = 3.0
TERCILE = 2.0 / 3.0
APRIL_DAYS = ("2025-04-03", "2025-04-04", "2025-04-08", "2025-04-09", "2025-04-10")
LAGS = (0, 1, 2, 3, 5, 10)           # days between the z-score and the day it is traded on; 1 is the study, 0 cannot be traded
WINDOWS = (60, 120, 250, 500)        # other windows to read the signal against
BOOT_BLOCK, BOOT_N = 21, 2000        # block bootstrap of an arm's Sharpe
TOP_DAYS = 10


def wide_share(z_lagged: np.ndarray, threshold: float) -> np.ndarray:
    """The share of pairs whose |z[t-1]| is over `threshold`, among the
    pairs with a z-score that day; nan on a day no pair has one."""
    finite = np.isfinite(z_lagged)
    n = finite.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (np.abs(np.nan_to_num(z_lagged, nan=0.0)) > threshold).sum(axis=1) / n, np.nan)


def mean_abs_z(z_lagged: np.ndarray) -> np.ndarray:
    """The cross-sectional mean of |z[t-1]|: the share beyond every
    threshold at once; nan on a day no pair has a z-score."""
    finite = np.isfinite(z_lagged)
    n = finite.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.abs(np.nan_to_num(z_lagged, nan=0.0)).sum(axis=1) / n, np.nan)


def standardise(signal: np.ndarray, window: int = SIGNAL_WINDOW) -> np.ndarray:
    """The signal less its trailing `window`-day mean, over that window's
    std, the window ending on the day itself (every value in it is known
    at the close before); nan until the window is full."""
    s = pd.Series(signal)
    r = s.rolling(window)
    return ((s - r.mean()) / r.std(ddof=1)).to_numpy()


def rolling_rank(signal: np.ndarray, window: int = SIGNAL_WINDOW) -> np.ndarray:
    """The share of the trailing `window` days (the day itself included)
    whose signal is at or under the day's: 1/window to 1; nan until the
    window is full or where the day's signal is nan."""
    out = np.full(len(signal), np.nan)
    for t in range(window - 1, len(signal)):
        w = signal[t - window + 1:t + 1]
        if np.isfinite(w).all():
            out[t] = (w <= signal[t]).sum() / window
    return out


def positions(signal: np.ndarray, rule: str, window: int = SIGNAL_WINDOW, clip: float = LINEAR_CLIP,
              tercile: float = TERCILE) -> np.ndarray:
    """The position in the reversal portfolio under one rule, 0 where the
    signal's window is not full."""
    if rule == "always":
        return np.ones(len(signal))
    u = np.nan_to_num(standardise(signal, window), nan=0.0)
    rank = rolling_rank(signal, window)
    if rule == "sign":
        return np.sign(u)
    if rule == "linear":
        return np.clip(u, -clip, clip)
    if rule == "tercile":
        return np.where(np.nan_to_num(rank, nan=0.0) >= tercile, 1.0, 0.0)
    if rule == "rank":
        return np.where(np.isfinite(rank), 2.0 * np.nan_to_num(rank) - 1.0, 0.0)
    raise ValueError(rule)


def position_turnover(p: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """What a position p[t] in the portfolio trades each day: the change
    in its notional in every name, summed, from a flat start; the
    portfolio's own rebalancing while the position is on and the whole
    position at every change in p. reversal_hedge_study.factor_turnover
    with one position in place of a pair's beta."""
    return rh.factor_turnover(np.asarray(p, dtype=float)[:, None], weights)[:, 0]


def by_year(gross: pd.Series, net: pd.Series) -> dict:
    out = {}
    for y, g in gross.groupby(gross.index.year):
        n = net[g.index]
        out[str(y)] = {"days": int(len(g)), "gross_sum": float(g.sum()), "net_sum": float(n.sum()),
                       "gross_sharpe": sharpe(g), "sharpe": sharpe(n)}
    return out


def arm_stats(p: np.ndarray, f: np.ndarray, turnover: np.ndarray, idx: pd.DatetimeIndex,
              cost_bps: float = COST_BPS) -> dict:
    """One arm on the days given: the P&L p f, charged cost_bps on what the
    position trades, with the numbers the section reports."""
    gross = pd.Series(p * f, index=idx)
    cost = turnover * cost_bps / 10_000.0
    net = gross - cost
    on = p != 0
    hits = (gross[on] > 0).mean() if on.any() else float("nan")
    lumps = lumpiness(gross)
    return {"gross_sharpe": sharpe(gross), "sharpe": sharpe(net), "gross_sum": float(gross.sum()),
            "net_sum": float(net.sum()), "cost_total": float(cost.sum()), "daily_vol": float(gross.std(ddof=1)),
            "mean_bps": float(gross.mean() * 1e4), "hit_rate": float(hits), "share_days_on": float(on.mean()),
            "share_days_short": float((p < 0).mean()), "mean_abs_position": float(np.abs(p).mean()),
            "turnover_per_day": float(turnover.mean()),
            "breakeven_bps": float(gross.sum() / turnover.sum() * 1e4) if turnover.sum() > 0 else float("nan"),
            "excess_kurtosis": lumps["excess_kurtosis"], "top5pct_share_of_gains": lumps["top5pct_share_of_gains"],
            "corr_with_factor": float(gross.corr(pd.Series(f, index=idx))) if gross.std() > 0 else float("nan"),
            "best_day": str(gross.idxmax().date()), "worst_day": str(gross.idxmin().date()),
            "position_changes": int((np.diff(p) != 0).sum()),
            "by_year": by_year(gross, net)}


def signal_stats(signal: np.ndarray, idx: pd.DatetimeIndex, live: np.ndarray, window: int = SIGNAL_WINDOW) -> dict:
    """The signal on the live days: its level, how fast it moves, and how
    often the standardised value changes sign; and its value on the April
    2025 days that decided the last three sections."""
    s = signal[live]
    u = np.nan_to_num(standardise(signal, window), nan=0.0)[live]
    sign = np.sign(u)
    flips = (np.diff(sign) != 0).sum() / (len(sign) - 1)
    lag = lambda k: float(np.corrcoef(s[k:], s[:-k])[0, 1])
    days = {d: float(signal[idx.get_loc(pd.Timestamp(d))]) for d in APRIL_DAYS}
    u_days = {d: float(np.nan_to_num(standardise(signal, window))[idx.get_loc(pd.Timestamp(d))]) for d in APRIL_DAYS}
    return {"mean": float(s.mean()), "std": float(s.std(ddof=1)), "min": float(s.min()), "max": float(s.max()),
            "p05": float(np.percentile(s, 5)), "p50": float(np.percentile(s, 50)), "p95": float(np.percentile(s, 95)),
            "autocorr_1": lag(1), "autocorr_5": lag(5), "autocorr_21": lag(21), "share_u_positive": float((u > 0).mean()),
            "sign_flip_share": float(flips), "u_max": float(u.max()), "u_min": float(u.min()),
            "on_days": days, "u_on_days": u_days, "day_of_max": str(idx[live][int(np.argmax(s))].date())}


def factor_by_signal(signal: np.ndarray, f: np.ndarray, live: np.ndarray, window: int = SIGNAL_WINDOW,
                     tercile: float = TERCILE) -> dict:
    """The day-level sort: the factor's mean return by tercile of the
    signal's trailing rank (what the gate trades on) and by tercile of the
    signal's own level over the live days (ex post, the pair-day table's
    footing), and the IC between the standardised signal and the day's
    factor return."""
    rank = np.nan_to_num(rolling_rank(signal, window), nan=0.0)[live]
    u = np.nan_to_num(standardise(signal, window), nan=0.0)[live]
    s, ff = signal[live], f[live]
    out = {}
    for name, key in (("trailing_rank", rank), ("ex_post_level", s)):
        if name == "ex_post_level":
            lo, hi = np.percentile(key, 100.0 * (1 - tercile)), np.percentile(key, 100.0 * tercile)
            bins = {"bottom": key < lo, "middle": (key >= lo) & (key < hi), "top": key >= hi}
        else:
            bins = {"bottom": key < 1 - tercile, "middle": (key >= 1 - tercile) & (key < tercile), "top": key >= tercile}
        out[name] = {b: {"days": int(m.sum()), "mean_bps": float(ff[m].mean() * 1e4) if m.any() else float("nan"),
                         "sharpe": sharpe(pd.Series(ff[m])), "hit_rate": float((ff[m] > 0).mean()) if m.any() else float("nan")}
                     for b, m in bins.items()}
        out[name]["top_minus_bottom_bps"] = out[name]["top"]["mean_bps"] - out[name]["bottom"]["mean_bps"]
    n = len(ff)
    ic = float(np.corrcoef(u, ff)[0, 1]) if u.std() > 0 else float("nan")
    out["ic"] = ic
    out["ic_t"] = float(ic * np.sqrt(n - 2) / np.sqrt(1 - ic ** 2)) if np.isfinite(ic) and abs(ic) < 1 else float("nan")
    out["ic_spearman"] = rh.spearman(u, ff) if u.std() > 0 else float("nan")
    out["days"] = int(n)
    return out


def reproduce_loading(scan: pd.DataFrame, trading: pd.DataFrame, panels: dict, factor: pd.Series,
                      z_lagged: np.ndarray, first: int, n_draws: int = N_DRAWS, seed: int = 0) -> dict:
    """entry_hedge_study's pooled loading-by-|z| table, rebuilt on its
    random and cross draws in the disjoint study's sequence and over the
    whole scan, with no beta fit in the way."""
    rng = np.random.default_rng(seed)
    names = list(trading.columns)
    index = ds.pair_index(scan)
    sector = {**dict(zip(scan["a"], scan["sector_a"])), **dict(zip(scan["b"], scan["sector_b"]))}
    g = panels["gross"].to_numpy()
    on = panels["lagged"].to_numpy() != 0
    f = np.nan_to_num(factor.to_numpy(dtype=float), nan=0.0)
    live = np.arange(len(trading)) >= first
    zabs = np.abs(z_lagged)
    acc = {"random": [], "cross": []}
    for _ in range(n_draws):
        random = ds.draw_random(rng, names, index)
        cross = ds.draw_cross(rng, names, index, sector)
        ds.draw_same(rng, names, index, sector)
        ds.draw_overlap(rng, len(scan))
        for kind, rows in (("random", random), ("cross", cross)):
            acc[kind].append(eh.loading_by_z(g[live][:, rows], f[live], zabs[live][:, rows], on[live][:, rows]))
    out = {}
    for kind, rows in acc.items():
        bins = rows[0]
        out[kind] = {b: {k: float(np.nanmean([d[b][k] for d in rows])) for k in bins[b]} for b in bins}
    out["scan"] = eh.loading_by_z(g[live], f[live], zabs[live], on[live])
    return out


def rank_stability(g: np.ndarray, f: np.ndarray, cond: np.ndarray, on: np.ndarray, decile: int = 10) -> dict:
    """The per-pair gross and residual Sharpes on the first half of the
    days and the second, the Spearman between the halves, and what the
    first half's top and bottom decile averaged in the second."""
    t = g.shape[0]
    half = t // 2
    explained = np.nan_to_num(cond) * on * f[:, None]
    resid = g - explained
    halves = {"first": slice(0, half), "second": slice(half, t)}
    sh = {h: {"gross": eh.column_sharpes(g[s]), "residual": eh.column_sharpes(resid[s])} for h, s in halves.items()}
    two_se = float(2.0 * np.sqrt(TRADING_DAYS / half))             # two standard errors of a Sharpe on a half
    out = {"days_first_half": half, "days_second_half": t - half, "pairs": int(g.shape[1]), "two_se_half": two_se}
    for kind in ("gross", "residual"):
        a, b = sh["first"][kind], sh["second"][kind]
        top = a >= np.percentile(a, 100 - decile)
        bottom = a <= np.percentile(a, decile)
        b_top = b >= np.percentile(b, 100 - decile)
        out[kind] = {"spearman_halves": rh.spearman(a, b), "pearson_halves": float(np.corrcoef(a, b)[0, 1]),
                     "mean_first": float(a.mean()), "mean_second": float(b.mean()),
                     "std_first": float(a.std(ddof=1)), "std_second": float(b.std(ddof=1)),
                     "first_top_decile_in_second": float(b[top].mean()),
                     "first_bottom_decile_in_second": float(b[bottom].mean()),
                     "first_top_decile_mean_first": float(a[top].mean()),
                     "share_of_first_top_decile_in_second_top_decile": float(b_top[top].mean()),
                     "share_above_2se_first": float((a > two_se).mean()), "share_above_2se_second": float((b > two_se).mean()),
                     "share_above_2se_both_halves": float(((a > two_se) & (b > two_se)).mean())}
    out["spearman_first_residual_second_gross"] = rh.spearman(sh["first"]["residual"], sh["second"]["gross"])
    return out


def run_signals(signals: dict, f: np.ndarray, weights: np.ndarray, idx: pd.DatetimeIndex, live: np.ndarray,
                window: int = SIGNAL_WINDOW, cost_bps: float = COST_BPS) -> dict:
    """Every signal under every rule on the live days, with the signal's
    own statistics and its day-level sort."""
    out = {}
    for name, s in signals.items():
        arms = {}
        for rule in RULES:
            p = positions(s, rule, window)
            turn = position_turnover(p, weights)
            arms[rule] = arm_stats(p[live], f[live], turn[live], idx[live], cost_bps)
        out[name] = {"signal": signal_stats(s, idx, live, window), "sort": factor_by_signal(s, f, live, window),
                     "arms": arms}
    return out


def share_on(lagged: np.ndarray) -> np.ndarray:
    """The share of the scan's pairs holding a position on day t, which
    the position-hedge section weighted the factor's return by ex post:
    the book's own state, known at the close before."""
    return (lagged != 0).mean(axis=1).astype(float)


def block_bootstrap_sharpe(x: np.ndarray, block: int = BOOT_BLOCK, n_boot: int = BOOT_N, seed: int = 0) -> dict:
    """The 5th, 50th and 95th percentile of the Sharpe over resamples of
    `block`-day blocks of the daily series, drawn with replacement."""
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n // block + 1)
        xs = np.concatenate([x[s:s + block] for s in starts])[:n]
        sd = xs.std(ddof=1)
        out[i] = xs.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    return {"p05": float(np.percentile(out, 5)), "p50": float(np.percentile(out, 50)),
            "p95": float(np.percentile(out, 95)), "share_below_zero": float((out < 0).mean())}


def robustness(z: pd.DataFrame, f: np.ndarray, weights: np.ndarray, idx: pd.DatetimeIndex, live: np.ndarray,
               threshold: float = 2.5, window: int = SIGNAL_WINDOW, cost_bps: float = COST_BPS,
               seed: int = 0) -> dict:
    """Run after the predictions were scored, on the main signal: the same
    arms with the z-score read k days before the day it is traded on (k =
    0 is the same day's z, which no position can hold and which says what
    a look-ahead would show); the signal read against other windows; how
    much of the signal is the factor's own last return; a block bootstrap
    of the sign arm's and the gate's Sharpe; the sign arm without its best
    days; and the sign arm on the days before the span, read against a
    60-day window, which no section has used."""
    fs = pd.Series(f, index=idx)
    out = {"lags": {}, "windows": {}}
    for k in LAGS:
        s = wide_share(z.shift(k).to_numpy(), threshold)
        u = np.nan_to_num(standardise(s, window), nan=0.0)
        p = np.sign(u)
        turn = position_turnover(p, weights)
        a = arm_stats(p[live], f[live], turn[live], idx[live], cost_bps)
        out["lags"][str(k)] = {"ic": float(np.corrcoef(u[live], f[live])[0, 1]), "gross_sharpe": a["gross_sharpe"],
                               "sharpe": a["sharpe"], "hit_rate": a["hit_rate"]}
    s1 = wide_share(z.shift(1).to_numpy(), threshold)
    for w in WINDOWS:
        row = {}
        for rule in ("sign", "tercile"):
            p = positions(s1, rule, w)
            turn = position_turnover(p, weights)
            a = arm_stats(p[live], f[live], turn[live], idx[live], cost_bps)
            row[rule] = {"gross_sharpe": a["gross_sharpe"], "sharpe": a["sharpe"]}
        u = np.nan_to_num(standardise(s1, w), nan=0.0)
        row["ic"] = float(np.corrcoef(u[live], f[live])[0, 1])
        out["windows"][str(w)] = row
    u = np.nan_to_num(standardise(s1, window), nan=0.0)
    f1 = fs.shift(1).to_numpy()
    own = {}
    for k in (1, 2, 5, 21):
        past = fs.rolling(k).sum().shift(1).to_numpy()
        m = live & np.isfinite(past)
        own[f"corr_u_with_factor_last_{k}"] = float(np.corrcoef(u[m], past[m])[0, 1])
    m = live & np.isfinite(f1)
    coef = np.linalg.lstsq(np.column_stack([np.ones(m.sum()), u[m], f1[m]]), f[m], rcond=None)[0]
    own.update({"factor_autocorr_1": float(np.corrcoef(f[m], f1[m])[0, 1]),
                "coef_u_bps": float(coef[1] * 1e4), "coef_last_factor": float(coef[2]),
                "sign_of_minus_last_factor_gross_sharpe": sharpe(pd.Series(-np.sign(f1[m]) * f[m]))})
    out["own_reversal"] = own
    sign_pl = np.sign(u)[live] * f[live]
    gate_pl = positions(s1, "tercile", window)[live] * f[live]
    out["bootstrap"] = {"block": BOOT_BLOCK, "resamples": BOOT_N, "sign": block_bootstrap_sharpe(sign_pl, seed=seed),
                        "tercile": block_bootstrap_sharpe(gate_pl, seed=seed)}
    srt = np.sort(sign_pl)[::-1]
    out["sign_without_best_days"] = {"days": TOP_DAYS, "gross_sharpe": sharpe(pd.Series(srt[TOP_DAYS:])),
                                     "best_days_share_of_sum": float(srt[:TOP_DAYS].sum() / sign_pl.sum()) if sign_pl.sum() else float("nan")}
    short = WINDOWS[0]
    first_signal = int(np.flatnonzero(np.isfinite(s1))[0])
    pre = (np.arange(len(idx)) >= first_signal + short - 1) & ~live
    p = positions(s1, "sign", short)
    turn = position_turnover(p, weights)
    a = arm_stats(p[pre], f[pre], turn[pre], idx[pre], cost_bps)
    out["pre_span"] = {"window": short, "first_day": str(idx[pre][0].date()), "last_day": str(idx[pre][-1].date()),
                       "days": int(pre.sum()), "gross_sharpe": a["gross_sharpe"], "sharpe": a["sharpe"],
                       "gross_sum": a["gross_sum"], "hit_rate": a["hit_rate"],
                       "always_gross_sharpe": sharpe(pd.Series(f[pre]))}
    return out


def verdicts(signals: dict, stability: dict, main: str = MAIN) -> list[dict]:
    """Nine predictions scored on the signals' arms and the rank stability."""
    m = signals[main]
    arms, sig, sort = m["arms"], m["signal"], m["sort"]
    alw, sgn, lin, gate = arms["always"], arms["sign"], arms["linear"], arms["tercile"]
    gap = {k: signals[k]["sort"]["trailing_rank"]["top_minus_bottom_bps"] for k in ("2", "2.5", "3")}
    gates = {k: signals[k]["arms"]["tercile"]["gross_sharpe"] for k in SIGNALS}
    spread = max(gates[k] for k in ("2", "2.5", "3")) - min(gates[k] for k in ("2", "2.5", "3"))
    years = gate["by_year"]
    best_year = max(years, key=lambda y: years[y]["gross_sharpe"])
    positive_years = sum(v["gross_sum"] > 0 for v in years.values())
    res, grs = stability["residual"], stability["gross"]
    top_gap = res["first_top_decile_in_second"] - res["mean_second"]
    return [
        {"claim": "always long: gross Sharpe in [+0.30, +0.50], turnover 0.45-0.55 a day, net Sharpe at 5 bps in (0, +0.25)",
         "measured": f"gross {alw['gross_sharpe']:+.3f} ({alw['mean_bps']:+.1f} bps a day on a vol of {alw['daily_vol']:.2%}), "
                     f"turnover {alw['turnover_per_day']:.3f} a day, net {alw['sharpe']:+.3f}, breakeven {alw['breakeven_bps']:.1f} bps",
         "held": bool(0.30 <= alw["gross_sharpe"] <= 0.50 and 0.45 <= alw["turnover_per_day"] <= 0.55
                      and 0.0 < alw["sharpe"] < 0.25)},
        {"claim": "share beyond 2.5 averages 3-8% of pairs, lag-1 autocorrelation over 0.90, sign of u changes on under 10% of days",
         "measured": f"mean {sig['mean']:.1%} (5th-95th {sig['p05']:.1%}-{sig['p95']:.1%}, max {sig['max']:.1%} on "
                     f"{sig['day_of_max']}), autocorrelation {sig['autocorr_1']:.3f} at lag 1 and {sig['autocorr_21']:.2f} at 21, "
                     f"sign flips on {sig['sign_flip_share']:.1%} of days",
         "held": bool(0.03 <= sig["mean"] <= 0.08 and sig["autocorr_1"] > 0.90 and sig["sign_flip_share"] < 0.10)},
        {"claim": "top tercile of days by trailing rank 4-12 bps a day over the bottom, positive at 2.0 and 3.0, IC in [+0.02, +0.10]",
         "measured": "; ".join(f"{k}: {gap[k]:+.1f} bps" for k in gap) + f" (top {sort['trailing_rank']['top']['mean_bps']:+.1f}, "
                     f"bottom {sort['trailing_rank']['bottom']['mean_bps']:+.1f}; ex post terciles "
                     f"{sort['ex_post_level']['top_minus_bottom_bps']:+.1f}); IC {sort['ic']:+.3f} (t {sort['ic_t']:+.1f}, "
                     f"Spearman {sort['ic_spearman']:+.3f})",
         "held": bool(4.0 <= gap["2.5"] <= 12.0 and gap["2"] > 0 and gap["3"] > 0 and 0.02 <= sort["ic"] <= 0.10)},
        {"claim": "tercile gate at 2.5: gross Sharpe at least 0.15 over the always-long's, turnover under 0.25 a day, net over "
                  "the always-long's net, breakeven over 5 bps",
         "measured": f"gross {alw['gross_sharpe']:+.3f} -> {gate['gross_sharpe']:+.3f}; turnover {gate['turnover_per_day']:.3f} "
                     f"a day on {gate['share_days_on']:.0%} of days ({gate['position_changes']} changes); net {alw['sharpe']:+.3f} "
                     f"-> {gate['sharpe']:+.3f}; breakeven {gate['breakeven_bps']:.1f} bps; hit rate {gate['hit_rate']:.1%}",
         "held": bool(gate["gross_sharpe"] - alw["gross_sharpe"] >= 0.15 and gate["turnover_per_day"] < 0.25
                      and gate["sharpe"] > alw["sharpe"] and gate["breakeven_bps"] > 5.0)},
        {"claim": "sign arm: gross Sharpe within 0.10 of the always-long's, turnover over 0.50 a day, net under the always-long's",
         "measured": f"gross {sgn['gross_sharpe']:+.3f} vs {alw['gross_sharpe']:+.3f}; turnover {sgn['turnover_per_day']:.3f} "
                     f"({sgn['position_changes']} flips, short {sgn['share_days_short']:.0%} of days); net {sgn['sharpe']:+.3f} vs "
                     f"{alw['sharpe']:+.3f}",
         "held": bool(abs(sgn["gross_sharpe"] - alw["gross_sharpe"]) <= 0.10 and sgn["turnover_per_day"] > 0.50
                      and sgn["sharpe"] < alw["sharpe"])},
        {"claim": "linear arm: best day 2025-04-09, excess kurtosis over the always-long's, gross Sharpe over the sign arm's",
         "measured": f"best day {lin['best_day']} (worst {lin['worst_day']}); kurtosis {lin['excess_kurtosis']:.1f} vs "
                     f"{alw['excess_kurtosis']:.1f}; gross {lin['gross_sharpe']:+.3f} vs sign {sgn['gross_sharpe']:+.3f}; u on "
                     f"9 April {sig['u_on_days']['2025-04-09']:+.2f}",
         "held": bool(lin["best_day"] == "2025-04-09" and lin["excess_kurtosis"] > alw["excess_kurtosis"]
                      and lin["gross_sharpe"] > sgn["gross_sharpe"])},
        {"claim": "tercile gates at 2.0, 2.5, 3.0 within 0.15 of one another on gross Sharpe; the mean-|z| gate within 0.15 of the 2.5 gate",
         "measured": "; ".join(f"{k}: {gates[k]:+.3f}" for k in SIGNALS) + f" (spread {spread:.3f})",
         "held": bool(spread <= 0.15 and abs(gates["mean_abs_z"] - gates["2.5"]) <= 0.15)},
        {"claim": "gate at 2.5: gross positive in at least 3 of 4 years, 2025 the best year by gross Sharpe",
         "measured": "; ".join(f"{y}: {v['gross_sum']:+.2%} ({v['gross_sharpe']:+.2f} gross, {v['sharpe']:+.2f} net)"
                               for y, v in years.items()) + f"; best day {gate['best_day']}",
         "held": bool(positive_years >= 3 and best_year == "2025")},
        {"claim": "Spearman between first- and second-half residual Sharpes within +/-0.10 of zero, gross too; first-half top "
                  "decile's second-half residual Sharpe within 0.15 of the second-half mean",
         "measured": f"residual {res['spearman_halves']:+.3f}, gross {grs['spearman_halves']:+.3f}; first-half top decile "
                     f"{res['first_top_decile_mean_first']:+.2f} -> {res['first_top_decile_in_second']:+.2f} in the second against "
                     f"a mean of {res['mean_second']:+.2f} ({top_gap:+.2f}); bottom decile -> {res['first_bottom_decile_in_second']:+.2f}; "
                     f"{res['share_of_first_top_decile_in_second_top_decile']:.0%} of the top decile stay in it",
         "held": bool(abs(res["spearman_halves"]) <= 0.10 and abs(grs["spearman_halves"]) <= 0.10 and abs(top_gap) <= 0.15)},
    ]


def saved_entry_hedge(path: Path = ENTRY_HEDGE) -> dict | None:
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)


def compare_loading(got: dict, saved: dict) -> dict:
    """Every number of the three loading-by-|z| tables against the saved
    file, to 1e-9, plus the largest gap."""
    tables = (("random", saved["hedge"]["random"]["loading_by_z"]), ("cross", saved["hedge"]["cross"]["loading_by_z"]),
              ("scan", saved["scan_ledger"]["loading_by_z"]))
    gaps = {}
    for kind, old in tables:
        for b in old:
            for k in old[b]:
                gaps[f"{kind}_{b}_{k}"] = abs(got[kind][b][k] - old[b][k])
    return {"max_abs_gap": float(max(gaps.values())), "cells": len(gaps),
            "matches_saved": bool(max(gaps.values()) < 1e-9)}


LABELS = {"always": "always long (the factor)", "sign": "sign of u", "linear": "linear in u, clipped at 3",
          "tercile": "top-tercile gate", "rank": "2 rank - 1"}
SIGNAL_LABELS = {"2": "share of pairs with |z| > 2.0", "2.5": "share of pairs with |z| > 2.5",
                 "3": "share of pairs with |z| > 3.0", "mean_abs_z": "mean |z| across pairs",
                 "share_on": "share of pairs holding a position"}


def main(n_draws: int = N_DRAWS, window: int = SIGNAL_WINDOW, seed: int = 0, cost_bps: float = COST_BPS,
         out: Path = OUT) -> None:
    scan = pd.read_parquet(RESULTS / "scan.parquet")
    trading = pd.read_parquet(RESULTS / "trading.parquet")
    print(f"{len(scan):,} pairs on {trading.shape[1]} names, every pair once under the shipped rules...")
    panels = ds.pair_panels(scan, trading)
    factor = reversal_factor(trading, LOOKBACK, DECILE)
    weights = rh.reversal_weights(trading, LOOKBACK, DECILE).to_numpy()
    z_lagged = eh.zscore_panel(scan, trading).shift(1).to_numpy()
    idx = trading.index
    g = panels["gross"].to_numpy()
    on = panels["lagged"].to_numpy() != 0
    f = np.nan_to_num(factor.to_numpy(dtype=float), nan=0.0)
    first = int(np.flatnonzero(np.abs(g).sum(axis=1) > 0)[0]) + HEDGE_WINDOW     # the hedge sections' first day
    live = np.arange(len(idx)) >= first
    first_day = str(idx[first].date())

    print(f"reproducing the loading-by-|z| tables on {n_draws} draws and the scan from {first_day}...")
    loading = reproduce_loading(scan, trading, panels, factor, z_lagged, first, n_draws, seed)
    cond = eh.shaped_betas(g, np.broadcast_to(f[:, None], g.shape), on, HEDGE_WINDOW, REFIT_EVERY, first=first)
    led = eh.ledger(g[live], f[live], cond[live], on[live])
    reproduced = {"first_day": first_day, "days": int(live.sum()),
                  "scan_mean_gross_sharpe": led["mean_gross_sharpe"], "scan_mean_residual_sharpe": led["mean_residual_sharpe"],
                  "scan_spearman_gross_residual": led["spearman_gross_residual"]}
    saved = saved_entry_hedge()
    if saved is not None:
        reproduced.update(compare_loading(loading, saved))
        sl = saved["scan_ledger"]
        for k, old in (("mean_gross_sharpe", "scan_mean_gross_sharpe"), ("mean_residual_sharpe", "scan_mean_residual_sharpe"),
                       ("spearman_gross_residual", "scan_spearman_gross_residual")):
            reproduced[f"saved_{old}"] = sl[k]
        reproduced["matches_saved"] = bool(reproduced["matches_saved"] and saved["hedge"]["random"]["hedge"]["first_day"] == first_day
                                           and all(abs(reproduced[f"saved_{k}"] - reproduced[k]) < 1e-9
                                                   for k in ("scan_mean_gross_sharpe", "scan_mean_residual_sharpe",
                                                             "scan_spearman_gross_residual")))
        print("reproduced against entry_hedge_study.json: " + "; ".join(
            f"{kind} |z| {b}: beta {loading[kind][b]['beta']:.4f} / {t[b]['beta']:.4f}, factor "
            f"{loading[kind][b]['mean_factor'] * 1e4:+.2f} / {t[b]['mean_factor'] * 1e4:+.2f} bps"
            for kind, t in (("random", saved["hedge"]["random"]["loading_by_z"]), ("scan", sl["loading_by_z"]))
            for b in loading[kind]) + f"; scan Spearman {led['spearman_gross_residual']:+.4f} / {sl['spearman_gross_residual']:+.4f} "
            f"({reproduced['cells']} cells, max gap {reproduced['max_abs_gap']:.1e}; "
            f"{'match' if reproduced['matches_saved'] else 'DIFFER'})")

    print("\nrank stability across the two halves of the span...")
    stability = rank_stability(g[live], f[live], cond[live], on[live])
    print(f"   {stability['pairs']:,} pairs, {stability['days_first_half']} + {stability['days_second_half']} days, 2 SE on a half "
          f"{stability['two_se_half']:.2f}: " + "; ".join(
              f"{k} Spearman {v['spearman_halves']:+.3f}, first-half top decile {v['first_top_decile_mean_first']:+.2f} -> "
              f"{v['first_top_decile_in_second']:+.2f} (mean {v['mean_second']:+.2f}), bottom -> {v['first_bottom_decile_in_second']:+.2f}, "
              f"{v['share_of_first_top_decile_in_second_top_decile']:.0%} stay, {v["share_above_2se_first"]:.1%} / {v["share_above_2se_second"]:.1%} above 2 SE in the first / second half, {v["share_above_2se_both_halves"]:.2%} in both"
              for k, v in (("gross", stability["gross"]), ("residual", stability["residual"]))))

    print(f"\nsignals under {len(RULES)} rules on the {int(live.sum())} days from {first_day}, {window}-day window, {cost_bps:g} bps...")
    signals = {k: wide_share(z_lagged, t) for k, t in zip(("2", "2.5", "3"), THRESHOLDS)}
    signals["mean_abs_z"] = mean_abs_z(z_lagged)
    signals["share_on"] = share_on(panels["lagged"].to_numpy())
    n_finite = np.isfinite(z_lagged[live]).sum(axis=1)
    results = run_signals(signals, f, weights, idx, live, window, cost_bps)
    for name in SIGNALS:
        r = results[name]
        s, so = r["signal"], r["sort"]
        print(f"\n{SIGNAL_LABELS[name]}: mean {s['mean']:.4f}, 5th-95th {s['p05']:.4f}-{s['p95']:.4f}, max {s['max']:.4f} on "
              f"{s['day_of_max']}; autocorr {s['autocorr_1']:.3f} / {s['autocorr_5']:.3f} / {s['autocorr_21']:.3f} at 1 / 5 / 21; "
              f"u > 0 on {s['share_u_positive']:.0%}, flips {s['sign_flip_share']:.1%}; April 2025: "
              + ", ".join(f"{d[5:]} {v:.4f} (u {s['u_on_days'][d]:+.2f})" for d, v in s["on_days"].items()))
        print("   factor by trailing-rank tercile: " + ", ".join(
            f"{b} {v['mean_bps']:+.1f} bps on {v['days']} days (hit {v['hit_rate']:.0%})"
            for b, v in so["trailing_rank"].items() if b != "top_minus_bottom_bps")
            + f"; ex post terciles " + ", ".join(f"{b} {v['mean_bps']:+.1f}" for b, v in so["ex_post_level"].items()
                                                   if b != "top_minus_bottom_bps")
            + f"; IC {so['ic']:+.3f} (t {so['ic_t']:+.2f}), Spearman {so['ic_spearman']:+.3f}")
        print(f"   {'arm':<28} {'gross Sh':>9} {'net Sh':>8} {'gross':>8} {'net':>8} {'bps/d':>6} {'vol':>7} {'hit':>6} "
              f"{'on':>5} {'turn/d':>7} {'b/e bps':>8} {'kurt':>6} {'best day':>11} {'worst day':>11}")
        for rule in RULES:
            a = r["arms"][rule]
            print(f"   {LABELS[rule]:<28} {a['gross_sharpe']:>+9.3f} {a['sharpe']:>+8.3f} {a['gross_sum']:>+8.2%} {a['net_sum']:>+8.2%} "
                  f"{a['mean_bps']:>+6.1f} {a['daily_vol']:>7.3%} {a['hit_rate']:>6.1%} {a['share_days_on']:>5.0%} "
                  f"{a['turnover_per_day']:>7.3f} {a['breakeven_bps']:>8.1f} {a['excess_kurtosis']:>6.1f} {a['best_day']:>11} {a['worst_day']:>11}")
        for rule in ("always", "tercile"):
            a = r["arms"][rule]
            print(f"   {LABELS[rule]} by year: " + "; ".join(
                f"{y} {v['gross_sum']:+.2%} / {v['net_sum']:+.2%} ({v['gross_sharpe']:+.2f} / {v['sharpe']:+.2f})"
                for y, v in a["by_year"].items()))

    scored = verdicts(results, stability)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    print(f"\nafter the scoring, on the share beyond {MAIN} (sign arm unless said)...")
    robust = robustness(eh.zscore_panel(scan, trading), f, weights, idx, live, float(MAIN), window, cost_bps, seed)
    print("   z read k days before the trade: " + "; ".join(
        f"k={k}: IC {v['ic']:+.3f}, gross {v['gross_sharpe']:+.2f}, net {v['sharpe']:+.2f}" for k, v in robust["lags"].items()))
    print("   window: " + "; ".join(f"{w}d: IC {v['ic']:+.3f}, sign {v['sign']['gross_sharpe']:+.2f} / {v['sign']['sharpe']:+.2f}, gate "
                                    f"{v['tercile']['gross_sharpe']:+.2f} / {v['tercile']['sharpe']:+.2f}"
                                    for w, v in robust["windows"].items()))
    own = robust["own_reversal"]
    print(f"   the factor's own last return: corr(u, last 1 / 2 / 5 / 21 days) {own['corr_u_with_factor_last_1']:+.3f} / "
          f"{own['corr_u_with_factor_last_2']:+.3f} / {own['corr_u_with_factor_last_5']:+.3f} / {own['corr_u_with_factor_last_21']:+.3f}; "
          f"factor autocorr {own['factor_autocorr_1']:+.3f}; f on u and f[t-1]: {own['coef_u_bps']:+.1f} bps a unit of u, "
          f"{own['coef_last_factor']:+.3f}; sign(-f[t-1]) alone {own['sign_of_minus_last_factor_gross_sharpe']:+.2f}")
    b = robust["bootstrap"]
    print(f"   {b['block']}-day block bootstrap, {b['resamples']} resamples: sign {b['sign']['p05']:+.2f} / {b['sign']['p50']:+.2f} / "
          f"{b['sign']['p95']:+.2f} ({b['sign']['share_below_zero']:.1%} below zero), gate {b['tercile']['p05']:+.2f} / "
          f"{b['tercile']['p50']:+.2f} / {b['tercile']['p95']:+.2f}")
    x = robust["sign_without_best_days"]
    print(f"   sign arm without its {x['days']} best days: gross {x['gross_sharpe']:+.2f} (those days are {x['best_days_share_of_sum']:.0%} of the sum)")
    pre = robust["pre_span"]
    print(f"   pre-span, {pre['first_day']} to {pre['last_day']} ({pre['days']} days, {pre['window']}-day window): sign gross "
          f"{pre['gross_sharpe']:+.2f}, net {pre['sharpe']:+.2f}, sum {pre['gross_sum']:+.2%}, hit {pre['hit_rate']:.0%}; the factor "
          f"{pre['always_gross_sharpe']:+.2f}")

    payload = {"settings": {"draws": n_draws, "pairs_per_draw": ds.PAIRS_PER_DRAW, "cost_bps": cost_bps,
                            "zscore_window": ZSCORE_WINDOW, "entry": ENTRY, "exit": EXIT, "hedge_window": HEDGE_WINDOW,
                            "refit_every": REFIT_EVERY, "lookback": LOOKBACK, "decile": DECILE, "signal_window": window,
                            "thresholds": list(THRESHOLDS), "signals": list(SIGNALS), "rules": list(RULES), "main": MAIN,
                            "linear_clip": LINEAR_CLIP, "tercile": TERCILE, "first_day": first_day, "days": int(live.sum()),
                            "pairs": int(len(scan)), "pairs_with_z_per_day": [int(n_finite.min()), int(n_finite.max())],
                            "lags": list(LAGS), "windows": list(WINDOWS), "boot_block": BOOT_BLOCK, "boot_n": BOOT_N,
                            "top_days": TOP_DAYS, "seed": seed},
               "reproduced": reproduced, "loading_by_z": loading, "signals": results, "rank_stability": stability,
               "verdicts": scored, "robustness": robust}
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--draws", type=int, default=N_DRAWS)
    parser.add_argument("--window", type=int, default=SIGNAL_WINDOW, help="days a signal is read against")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cost-bps", type=float, default=COST_BPS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.draws, args.window, args.seed, args.cost_bps, args.out)
