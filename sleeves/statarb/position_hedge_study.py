"""Turn the reversal hedge on only while the pair holds a position, and scale it by the factor's own vol.

Usage:  python -m sleeves.statarb.position_hedge_study     (reads results/, no network)

reversal_hedge_study.py hedged every pair against the cross-section's own
60-day reversal portfolio and got what it asked for: the correlation with
the portfolio went from +0.75 to +0.02, the vol fell by a third and 9 April
2025 stopped being the best day in any draw. It still lost on the net,
+0.01 to -0.35, because the deciles turn over half their notional a day and
the hedge's tickets, 2.23% over the span, exceed the book's own 1.65%. It
closed on two things it had not run. The hedge is on whether or not the
pair is, since a regression beta does not know the pair is flat, and a
pair here is flat on about half its days; a hedge that is on only while
the pair holds a position would pay fewer tickets. And the beta is one
number per pair while the book's loading on the factor's loudest 5% of
days is 0.090 against 0.074 on the rest, so a beta that scales with the
factor's trailing vol might take the loud days that a flat beta left.

Both run on the same P&L cache (every pair once under the shipped rules)
and in the disjoint study's random sequence, so the raw arm and the
always-on arm are the last section's to the digit, which is the check on
the harness before anything new is read.

(a) The gate. A pair's gross P&L on day t comes from the position it held
overnight, `lagged[t]`, and the gate is `lagged[t] != 0`: the hedge is a
position of -beta in the reversal portfolio on the days the pair is in, and
nothing on the days it is flat. It pays 5 bps on its own changes like any
other leg, which now includes going on at every entry and off at every
exit. There are two betas to gate. The regression beta of the last section
is read on 250 days of which about half are zeros, and an identity says
what that does: cov(g, f) is a sum over the days the pair is on, so the
unconditional beta is the conditional one (fit on the on-days alone) times
the share of days on, to the extent the factor's variance on the on-days
is its variance on all days. A gate at the regression beta is therefore a
hedge at half the loading; `conditional_betas` fits the beta on the
on-days inside the same 250-day window, refit monthly, and the second
gated arm is sized on that.

(b) The scale. The factor's trailing 21-day vol over its trailing 250-day
vol, known the day before, multiplies every pair's beta: the hedge is
bigger when the cross-section has been loud and smaller when it has been
quiet. Run always-on, so it is the last section's arm with one dial added,
and gated at the conditional beta, so the two ideas are seen together.

Seven predictions, written before the run:

  1. The identity holds: summed over every pair-fit, the regression beta
     is between 0.9 and 1.1 times the share of days on times the
     conditional beta; and the mean conditional beta is between 0.14 and
     0.20 (0.08 over a share on near 0.47).
  2. The gate at the regression beta under-hedges by about half: the
     hedged book's correlation with the reversal portfolio is between
     +0.30 and +0.55 (raw +0.75, always-on +0.02). The gate at the
     conditional beta puts it back within 0.10 of zero.
  3. The gate at the conditional beta has a lower daily vol than the
     always-on hedge, by less than 10%: on a flat day the always-on hedge
     is -beta times the factor against a P&L of zero, which is noise, and
     the gate removes it, but the book's share of pairs on varies little
     from day to day, so there is little of it.
  4. Tickets. The gate at the regression beta pays between 40% and 65% of
     the always-on hedge's 2.23% over the span; the gate at the
     conditional beta pays between 80% and 120% of it, because a loading
     twice the size held half the days rebalances the same notional, and
     the entries and exits come on top.
  5. Net. The regression-beta gate's net Sharpe is between the raw +0.01
     and the always-on -0.35; the conditional-beta gate's net Sharpe is
     within 0.10 of the always-on's -0.35. No gate pays for the hedge.
  6. The vol-scaled always-on hedge takes the loud days the flat beta
     left: on the factor's loudest 5% of days the hedged book's
     correlation with it goes from +0.22 to under +0.10 and their share of
     the hedged book's squared P&L from 15% to under 12%; the gross Sharpe
     stays within 0.05 of the always-on's +0.21; the tickets rise by at
     least 10%, since the scale changes every day.
  7. 9 April 2025 is the best day in under 10% of the conditional-gated
     draws (0% always-on), and the regression-beta gate brings it back as
     the best day in over 30%, since that arm is half a hedge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sleeves.statarb import book_hedge_study as bh
from sleeves.statarb import disjoint_study as ds
from sleeves.statarb import reversal_hedge_study as rh
from sleeves.statarb.factor_study import reversal_factor
from sleeves.statarb.scan import COST_BPS, ZSCORE_WINDOW, sharpe

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "position_hedge_study.json"
REVERSAL_HEDGE = RESULTS / "reversal_hedge_study.json"

N_DRAWS = rh.N_DRAWS                 # 200
HEDGE_WINDOW = rh.HEDGE_WINDOW       # 250
REFIT_EVERY = rh.REFIT_EVERY         # 21
LOOKBACK, DECILE = rh.LOOKBACK, rh.DECILE
SCALE_WINDOW = 21                    # days of factor vol the scale is read on
MIN_DAYS_ON = 20                     # a conditional beta needs this many on-days in its window
ARMS = ("raw", "always", "gated", "gated_cond", "scaled", "gated_cond_scaled")


def conditional_betas(gross: np.ndarray, factor: np.ndarray, on: np.ndarray,
                      window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY,
                      min_days: int = MIN_DAYS_ON) -> tuple[np.ndarray, np.ndarray]:
    """Each pair's beta on the factor fit on the days inside the trailing
    `window` on which the pair held a position, held `refit_every` days;
    nan before the first fit, 0 where fewer than `min_days` on-days are in
    the window. Same `first` day as the unconditional fit, so the two are
    on the same days. Also returns the share of the window's days the pair
    was on, per day, which is the identity's other factor."""
    t_len, n = gross.shape
    live = np.flatnonzero(np.abs(gross).sum(axis=1) > 0)
    first = int(live[0]) + window if len(live) else t_len
    betas = np.full((t_len, n), np.nan)
    share = np.full((t_len, n), np.nan)
    b = s = None
    for t in range(first, t_len):
        if b is None or (t - first) % refit_every == 0:
            g = gross[t - window:t]
            f = factor[t - window:t][:, None]
            m = on[t - window:t].astype(float)
            n_on = m.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                gm = (g * m).sum(axis=0) / n_on
                fm = (f * m).sum(axis=0) / n_on
                num = (m * (g - gm) * (f - fm)).sum(axis=0)
                den = (m * (f - fm) ** 2).sum(axis=0)
                b = np.where((n_on >= min_days) & (den > 0), num / den, 0.0)
            s = n_on / window
        betas[t] = b
        share[t] = s
    return betas, share


def vol_scale(factor: np.ndarray, short: int = SCALE_WINDOW, long: int = HEDGE_WINDOW) -> np.ndarray:
    """The factor's trailing `short`-day vol over its trailing `long`-day
    vol, both ending the day before; 1 where the long window is not full."""
    f = pd.Series(factor)
    ratio = (f.rolling(short).std(ddof=1) / f.rolling(long).std(ddof=1)).shift(1)
    return ratio.fillna(1.0).to_numpy()


def gated_turnover(betas: np.ndarray, on: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """What each pair's gated hedge trades each day: the change in its
    notional in every name, which is the portfolio's rebalancing while the
    pair is on and the whole position at every entry and exit."""
    gate = np.where(np.isnan(betas), np.nan, on.astype(float))
    return rh.factor_turnover(betas * gate, weights)


def loud_stats(book: np.ndarray, f: np.ndarray) -> dict:
    loud = np.abs(f) >= np.percentile(np.abs(f), 95)
    return {"corr_loud": float(np.corrcoef(book[loud], f[loud])[0, 1]),
            "var_share_loud": float((book[loud] ** 2).sum() / (book ** 2).sum())}


def hedge_a_draw(rows: np.ndarray, panels: dict, factor: pd.Series, weights: np.ndarray,
                 window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY,
                 cost_bps: float = COST_BPS) -> dict:
    """One draw under the six arms, all read on the days the hedge is on."""
    idx = panels["gross"].index
    g = panels["gross"].iloc[:, rows].to_numpy()
    n = panels["net"].iloc[:, rows].to_numpy()
    on = panels["lagged"].iloc[:, rows].to_numpy() != 0
    f = np.nan_to_num(factor.to_numpy(dtype=float), nan=0.0)
    betas = rh.factor_betas(g, f, window, refit_every)
    cond, share = conditional_betas(g, f, on, window, refit_every)
    live = ~np.isnan(betas[:, 0])
    first = int(np.argmax(live))
    assert first == int(np.argmax(~np.isnan(cond[:, 0])))
    scale = vol_scale(f, SCALE_WINDOW, window)
    rate = cost_bps / 10_000.0
    costs = g - n
    gate = on.astype(float)

    def arm(hedge_betas: np.ndarray, gated: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = np.nan_to_num(hedge_betas) * (gate if gated else 1.0)
        hedged = g - b * f[:, None]
        tickets = (gated_turnover(hedge_betas, on, weights) if gated
                   else rh.factor_turnover(hedge_betas, weights)) * rate
        return hedged.mean(axis=1), (hedged - costs - tickets).mean(axis=1), tickets.mean(axis=1)

    books = {"raw": (g.mean(axis=1), n.mean(axis=1), np.zeros(len(idx))),
             "always": arm(betas, False), "gated": arm(betas, True), "gated_cond": arm(cond, True),
             "scaled": arm(betas * scale[:, None], False),
             "gated_cond_scaled": arm(cond * scale[:, None], True)}
    out = {}
    f_on = f[live]
    for name, (gb, nb, tk) in books.items():
        s = bh.book_stats(pd.Series(gb[live], index=idx[live]), pd.Series(nb[live], index=idx[live]),
                          factor.iloc[first:])
        s.update(loud_stats(gb[live], f_on))
        s["hedge_cost_total"] = float(tk[live].sum())
        out[name] = s
    b_on, c_on, s_on = betas[live], cond[live], share[live]
    out["hedge"] = {
        "first_day": str(idx[first].date()), "days_on": int(live.sum()),
        "mean_beta": float(b_on.mean()), "mean_cond_beta": float(c_on.mean()),
        "mean_share_on": float(s_on.mean()),
        "share_pairs_on_mean": float(on[live].mean()),
        "share_pairs_on_std": float(on[live].mean(axis=1).std(ddof=1)),
        "identity_ratio": float(b_on.sum() / (s_on * c_on).sum()),
        "cond_beta_zero_share": float((c_on == 0).mean()),
        "scale_mean": float(scale[live].mean()), "scale_min": float(scale[live].min()),
        "scale_max": float(scale[live].max()),
        "entries_per_pair": float((np.diff(on[first - 1:].astype(int), axis=0) == 1).sum(axis=0).mean()),
        "own_cost_total": float(costs[live].mean(axis=1).sum()),
    }
    return out


def hedge_draws(scan: pd.DataFrame, trading: pd.DataFrame, panels: dict, factor: pd.Series,
                weights: np.ndarray, n_draws: int = N_DRAWS, seed: int = 0,
                window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY) -> dict:
    """The random and cross matchings of the disjoint study, in its sequence,
    so the raw and always-on arms are the reversal-hedge section's to the digit."""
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
        draws["random"].append(hedge_a_draw(random, panels, factor, weights, window, refit_every))
        draws["cross"].append(hedge_a_draw(cross, panels, factor, weights, window, refit_every))
    out = {}
    for kind, rows in draws.items():
        out[kind] = {arm: ds.summarise(pd.DataFrame([d[arm] for d in rows])) for arm in ARMS + ("hedge",)}
        out[kind]["hedge"]["first_day"] = rows[0]["hedge"]["first_day"]
        for arm in ARMS:
            for col in ("best_day", "worst_day"):
                days = pd.Series([d[arm][col] for d in rows]).value_counts(normalize=True)
                out[kind][arm][f"{col}_top3"] = {str(k): float(v) for k, v in days.iloc[:3].items()}
    return out


def verdicts(hedge: dict) -> list[dict]:
    """Seven predictions scored on the random draws."""
    h = hedge["random"]
    raw, alw, gat, con, sca = (h[a] for a in ("raw", "always", "gated", "gated_cond", "scaled"))
    meta = h["hedge"]
    ratio, c_beta = meta["identity_ratio"]["mean"], meta["mean_cond_beta"]["mean"]
    corr_g, corr_c = gat["corr_with_reversal_decile"]["mean"], con["corr_with_reversal_decile"]["mean"]
    vol_ratio = con["daily_vol"]["mean"] / alw["daily_vol"]["mean"]
    t_alw, t_gat, t_con, t_sca = (a["hedge_cost_total"]["mean"] for a in (alw, gat, con, sca))
    net_raw, net_alw, net_gat, net_con = (a["sharpe"]["mean"] for a in (raw, alw, gat, con))
    best_con = con["best_day_top3"].get("2025-04-09", 0.0)
    best_gat = gat["best_day_top3"].get("2025-04-09", 0.0)
    return [
        {"claim": "regression beta = 0.9-1.1 x share on x conditional beta over all pair-fits; mean conditional "
                  "beta in [0.14, 0.20]",
         "measured": f"ratio {ratio:.3f}; mean beta {meta['mean_beta']['mean']:.3f}, conditional "
                     f"{c_beta:.3f}, share of days on {meta['mean_share_on']['mean']:.2f}",
         "held": bool(0.9 <= ratio <= 1.1 and 0.14 <= c_beta <= 0.20)},
        {"claim": "gate at the regression beta: corr with the reversal portfolio in [+0.30, +0.55]; gate at the "
                  "conditional beta: within 0.10 of zero",
         "measured": f"raw {raw['corr_with_reversal_decile']['mean']:+.3f}, always {alw['corr_with_reversal_decile']['mean']:+.3f}, "
                     f"gated {corr_g:+.3f}, gated at the conditional beta {corr_c:+.3f}",
         "held": bool(0.30 <= corr_g <= 0.55 and abs(corr_c) <= 0.10)},
        {"claim": "conditional-gated daily vol under the always-on, by less than 10%",
         "measured": f"always {alw['daily_vol']['mean']:.4%}, gated at the conditional beta "
                     f"{con['daily_vol']['mean']:.4%}, ratio {vol_ratio:.3f}; the book's share of pairs on "
                     f"{meta['share_pairs_on_mean']['mean']:.2f} with a daily std of {meta['share_pairs_on_std']['mean']:.3f}",
         "held": bool(0.90 <= vol_ratio < 1.0)},
        {"claim": "tickets: regression-beta gate 40-65% of the always-on hedge's; conditional-beta gate 80-120%",
         "measured": f"always {t_alw:.2%}, gated {t_gat:.2%} ({t_gat / t_alw:.0%}), conditional "
                     f"{t_con:.2%} ({t_con / t_alw:.0%}); the book's own {meta['own_cost_total']['mean']:.2%}; "
                     f"{meta['entries_per_pair']['mean']:.0f} entries a pair",
         "held": bool(0.40 <= t_gat / t_alw <= 0.65 and 0.80 <= t_con / t_alw <= 1.20)},
        {"claim": "net Sharpe: regression-beta gate between raw and always-on; conditional-beta gate within 0.10 "
                  "of the always-on",
         "measured": f"raw {net_raw:+.3f}, always {net_alw:+.3f}, gated {net_gat:+.3f}, conditional {net_con:+.3f}",
         "held": bool(net_alw <= net_gat <= net_raw and abs(net_con - net_alw) <= 0.10)},
        {"claim": "vol-scaled always-on: loud-day corr under +0.10 (from +0.22), loud share of squared P&L under "
                  "12% (from 15%), gross Sharpe within 0.05 of always-on, tickets up 10%+",
         "measured": f"loud corr {alw['corr_loud']['mean']:+.3f} -> {sca['corr_loud']['mean']:+.3f}; loud share "
                     f"{alw['var_share_loud']['mean']:.1%} -> {sca['var_share_loud']['mean']:.1%}; gross "
                     f"{alw['gross_sharpe']['mean']:+.3f} -> {sca['gross_sharpe']['mean']:+.3f}; tickets "
                     f"{t_alw:.2%} -> {t_sca:.2%} ({t_sca / t_alw - 1:+.0%}); scale {meta['scale_min']['mean']:.2f}-"
                     f"{meta['scale_max']['mean']:.2f}",
         "held": bool(sca["corr_loud"]["mean"] < 0.10 and sca["var_share_loud"]["mean"] < 0.12
                      and abs(sca["gross_sharpe"]["mean"] - alw["gross_sharpe"]["mean"]) <= 0.05
                      and t_sca / t_alw >= 1.10)},
        {"claim": "2025-04-09 best day in under 10% of conditional-gated draws and over 30% of regression-beta-gated",
         "measured": f"conditional {best_con:.0%}, gated {best_gat:.0%} (raw {raw['best_day_top3'].get('2025-04-09', 0.0):.0%}, "
                     f"always {alw['best_day_top3'].get('2025-04-09', 0.0):.0%})",
         "held": bool(best_con < 0.10 and best_gat > 0.30)},
    ]


def saved_reversal_hedge(path: Path = REVERSAL_HEDGE) -> dict | None:
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)


LABELS = {"raw": "raw", "always": "always on (last section)", "gated": "gated, regression beta",
          "gated_cond": "gated, conditional beta", "scaled": "always on, vol-scaled",
          "gated_cond_scaled": "gated, conditional, vol-scaled"}


def main(n_draws: int = N_DRAWS, window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY,
         seed: int = 0, out: Path = OUT) -> None:
    scan = pd.read_parquet(RESULTS / "scan.parquet")
    trading = pd.read_parquet(RESULTS / "trading.parquet")
    print(f"{len(scan):,} pairs on {trading.shape[1]} names, every pair once under the shipped rules...")
    panels = ds.pair_panels(scan, trading)
    factor = reversal_factor(trading, LOOKBACK, DECILE)
    weights = rh.reversal_weights(trading, LOOKBACK, DECILE).to_numpy()

    print(f"{n_draws} draws under six arms ({window}-day beta, refit every {refit_every}, "
          f"scale on {SCALE_WINDOW} days)...")
    hedge = hedge_draws(scan, trading, panels, factor, weights, n_draws, seed, window, refit_every)
    saved = saved_reversal_hedge()
    reproduced = {"raw_random_gross_sharpe": hedge["random"]["raw"]["gross_sharpe"]["mean"],
                  "always_random_gross_sharpe": hedge["random"]["always"]["gross_sharpe"]["mean"],
                  "always_random_net_sharpe": hedge["random"]["always"]["sharpe"]["mean"]}
    if saved is not None:
        s = saved["hedge"]["random"]
        reproduced.update({"saved_raw_random_gross_sharpe": s["raw"]["gross_sharpe"]["mean"],
                           "saved_hedged_random_gross_sharpe": s["hedged"]["gross_sharpe"]["mean"],
                           "saved_hedged_random_net_sharpe": s["hedged"]["sharpe"]["mean"]})
        reproduced["matches_saved"] = bool(
            abs(reproduced["raw_random_gross_sharpe"] - reproduced["saved_raw_random_gross_sharpe"]) < 1e-9
            and abs(reproduced["always_random_gross_sharpe"] - reproduced["saved_hedged_random_gross_sharpe"]) < 1e-9
            and abs(reproduced["always_random_net_sharpe"] - reproduced["saved_hedged_random_net_sharpe"]) < 1e-9)
        print(f"raw random gross Sharpe {reproduced['raw_random_gross_sharpe']:+.6f} here, "
              f"{reproduced['saved_raw_random_gross_sharpe']:+.6f} saved; always-on gross "
              f"{reproduced['always_random_gross_sharpe']:+.6f} / {reproduced['saved_hedged_random_gross_sharpe']:+.6f}, "
              f"net {reproduced['always_random_net_sharpe']:+.6f} / {reproduced['saved_hedged_random_net_sharpe']:+.6f} "
              f"({'match' if reproduced['matches_saved'] else 'DIFFER'})")

    cols = ("gross_sharpe", "sharpe", "gross_return", "daily_vol", "excess_kurtosis", "corr_with_reversal_decile",
            "corr_loud", "var_share_loud", "hedge_cost_total")
    for kind, label in (("random", "random"), ("cross", "cross sector")):
        print(f"\n{label} draws, {hedge[kind]['hedge']['days_on']['mean']:.0f} days from {hedge[kind]['hedge']['first_day']}")
        print(f"{'arm':<32} {'gross Sh':>9} {'net Sh':>8} {'gross ret':>10} {'vol':>7} {'kurt':>6} {'rev corr':>9} "
              f"{'loud corr':>9} {'loud var':>8} {'tickets':>8} {'best day':>15} {'worst day':>15}")
        for arm in ARMS:
            s = hedge[kind][arm]
            m = {c: s[c]["mean"] for c in cols}
            print(f"{LABELS[arm]:<32} {m['gross_sharpe']:>+9.2f} {m['sharpe']:>+8.2f} {m['gross_return']:>+10.2%} "
                  f"{m['daily_vol']:>7.3%} {m['excess_kurtosis']:>6.1f} {m['corr_with_reversal_decile']:>+9.2f} "
                  f"{m['corr_loud']:>+9.2f} {m['var_share_loud']:>8.0%} {m['hedge_cost_total']:>8.2%} "
                  f"{s['best_day']['most_common']} {s['best_day']['share']:>3.0%} "
                  f"{s['worst_day']['most_common']} {s['worst_day']['share']:>3.0%}")
        meta = hedge[kind]["hedge"]
        print(f"   mean beta {meta['mean_beta']['mean']:.3f}, conditional {meta['mean_cond_beta']['mean']:.3f} "
              f"(zero in {meta['cond_beta_zero_share']['mean']:.1%} of pair-days), share of days on "
              f"{meta['mean_share_on']['mean']:.3f}, identity ratio {meta['identity_ratio']['mean']:.3f} "
              f"(p05 {meta['identity_ratio']['p05']:.3f}, p95 {meta['identity_ratio']['p95']:.3f}); "
              f"pairs on each day {meta['share_pairs_on_mean']['mean']:.2f} +/- {meta['share_pairs_on_std']['mean']:.3f}; "
              f"{meta['entries_per_pair']['mean']:.1f} entries a pair; scale {meta['scale_min']['mean']:.2f} to "
              f"{meta['scale_max']['mean']:.2f}, mean {meta['scale_mean']['mean']:.2f}; the book's own tickets "
              f"{meta['own_cost_total']['mean']:.2%}")
        for arm in ("gated", "gated_cond", "scaled"):
            s = hedge[kind][arm]
            print(f"   {LABELS[arm]} best: " + ", ".join(f"{d} {v:.0%}" for d, v in s["best_day_top3"].items())
                  + "; worst: " + ", ".join(f"{d} {v:.0%}" for d, v in s["worst_day_top3"].items()))

    scored = verdicts(hedge)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    payload = {"settings": {"draws": n_draws, "pairs_per_draw": ds.PAIRS_PER_DRAW, "cost_bps": COST_BPS,
                            "zscore_window": ZSCORE_WINDOW, "hedge_window": window, "refit_every": refit_every,
                            "lookback": LOOKBACK, "decile": DECILE, "scale_window": SCALE_WINDOW,
                            "min_days_on": MIN_DAYS_ON, "arms": list(ARMS), "seed": seed},
               "reproduced": reproduced, "hedge": hedge, "verdicts": scored}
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
