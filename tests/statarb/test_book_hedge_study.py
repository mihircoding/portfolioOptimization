"""Checks on book_hedge_study.py, which hedges every pair against the rest of
its book and re-draws the same-sector matching with a cap per sector.

The result is a distribution again, so what is checked is the algebra the
docstring rests on: that the rest-of-book is the leave-one-out mean, that a
beta fit on the trailing window sees nothing from the day it is used on,
that equal betas make the hedged book a scalar on the raw one, that a book
of uncorrelated pairs has a beta of zero and a book at a common correlation
the closed-form one, that a hedge on a constant position trades nothing
after the first day, and that the sector cap holds.
"""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from sleeves.statarb import book_hedge_study as bh
from sleeves.statarb import disjoint_study as ds


def test_rest_of_book_is_the_leave_one_out_mean():
    gross = np.arange(12, dtype=float).reshape(4, 3)
    rest = bh.rest_of_book(gross)
    for i in range(3):
        others = np.delete(gross, i, axis=1).mean(axis=1)
        assert rest[:, i] == pytest.approx(others)


def test_a_beta_sees_nothing_from_the_day_it_hedges():
    rng = np.random.default_rng(3)
    gross = rng.normal(0, 1e-3, (400, 5))
    rest = bh.rest_of_book(gross)
    betas = bh.rolling_betas(gross, rest, window=100, refit_every=1)
    # scramble everything from day 250 on; betas on day 250 must not move
    scrambled = gross.copy()
    scrambled[250:] = rng.normal(0, 1e-3, (150, 5))
    betas2 = bh.rolling_betas(scrambled, bh.rest_of_book(scrambled), window=100, refit_every=1)
    assert np.allclose(betas[:251], betas2[:251], equal_nan=True)
    assert not np.allclose(betas[260:], betas2[260:], equal_nan=True)


def test_equal_betas_make_the_hedged_book_a_scalar_on_the_raw_one():
    rng = np.random.default_rng(5)
    n, t = 50, 300
    gross = rng.normal(0, 1e-3, (t, n))
    betas = np.full((t, n), 0.6)
    hedged = gross - betas * bh.rest_of_book(gross)
    # sum_i (g_i - b * mean_{j != i} g_j) = (1 - b) * sum_i g_i exactly
    assert hedged.sum(axis=1) == pytest.approx((1 - 0.6) * gross.sum(axis=1))


def test_independent_pairs_have_no_beta_on_the_book_and_correlated_ones_the_closed_form():
    rng = np.random.default_rng(7)
    n, t = 50, 20_000
    common = rng.normal(0, 1, (t, 1))
    own = rng.normal(0, 1, (t, n))
    rho = 0.3
    correlated = np.sqrt(rho) * common + np.sqrt(1 - rho) * own
    for gross, want in ((own, 0.0), (correlated, bh.implied_beta(rho, n))):
        rest = bh.rest_of_book(gross)
        g = gross - gross.mean(axis=0)
        r = rest - rest.mean(axis=0)
        beta = (g * r).sum(axis=0) / (r * r).sum(axis=0)
        assert beta.mean() == pytest.approx(want, abs=0.03)


def test_a_hedge_on_a_constant_position_trades_only_when_the_beta_steps():
    t, n = 10, 4
    betas = np.full((t, n), 0.5)
    betas[6:] = 0.7
    lagged = np.ones((t, n))
    turnover = bh.hedge_turnover(betas, lagged)
    assert turnover[0] == pytest.approx(0.5)         # first day: putting the hedge on
    assert turnover[1:6].sum() == pytest.approx(0.0)  # nothing moves, nothing trades
    assert turnover[6] == pytest.approx(0.2)         # the step from 0.5 to 0.7
    assert turnover[7:].sum() == pytest.approx(0.0)


def test_shared_betas_are_the_cross_sectional_mean_and_keep_the_nans():
    betas = np.array([[np.nan] * 3, [0.2, 0.4, 0.6], [1.0, 0.0, 0.5]])
    shared = bh.shared_betas(betas)
    assert np.isnan(shared[0]).all()
    assert shared[1] == pytest.approx([0.4] * 3)
    assert shared[2] == pytest.approx([0.5] * 3)


def test_the_sector_cap_holds_and_every_name_is_used_once():
    names = [f"n{i}" for i in range(30)]
    sector = {n: ("Big" if i < 20 else "Small" if i < 27 else "Tiny") for i, n in enumerate(names)}
    pairs_all = [frozenset(p) for p in combinations(names, 2)]
    index = {pair: k for k, pair in enumerate(pairs_all)}
    rows, used = bh.draw_same_capped(np.random.default_rng(1), names, index, sector, cap=4)
    pairs = [tuple(pairs_all[r]) for r in rows]
    assert len(pairs) == 4 + 3 + 1                  # Big capped at 4, Small (7 names) 3, Tiny (3) 1
    assert all(sector[a] == sector[b] for a, b in pairs)
    assert len(used) == len(set(used)) == 16
