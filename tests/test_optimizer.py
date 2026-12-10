import numpy as np
import pytest

from src.optimizer import (max_sharpe_turnover_penalized, max_sharpe_weights,
                           min_variance_weights, portfolio_performance)


class TestPerformance:
    def test_formulas(self, three_asset):
        mu, cov = three_asset
        w = np.array([0.5, 0.3, 0.2])
        ret, vol, sharpe = portfolio_performance(w, mu, cov)
        assert ret == pytest.approx(w @ mu)
        assert vol == pytest.approx(np.sqrt(w @ cov @ w))
        assert sharpe == pytest.approx(ret / vol)


class TestMinVariance:
    def test_matches_two_asset_closed_form(self, two_asset_cov):
        # w1 = (s2^2 - s12) / (s1^2 + s2^2 - 2 s12)
        c = two_asset_cov
        expected_w1 = (c[1, 1] - c[0, 1]) / (c[0, 0] + c[1, 1] - 2 * c[0, 1])
        w = min_variance_weights(c)
        assert w[0] == pytest.approx(expected_w1, abs=1e-4)
        assert w.sum() == pytest.approx(1.0)

    def test_long_only_respected(self, three_asset):
        _, cov = three_asset
        w = min_variance_weights(cov, long_only=True)
        assert (w >= -1e-8).all()

    def test_beats_equal_weight(self, two_asset_cov):
        w = min_variance_weights(two_asset_cov)
        ew = np.array([0.5, 0.5])
        assert w @ two_asset_cov @ w <= ew @ two_asset_cov @ ew + 1e-12


class TestMaxSharpe:
    def test_finds_dominant_asset(self):
        # same vol, uncorrelated, asset 1 has double the return:
        # any weight on asset 0 only hurts risk-adjusted return... but
        # diversification still helps; asset 1 must get the LARGER weight.
        mu = np.array([0.05, 0.10])
        cov = np.diag([0.15**2, 0.15**2])
        w = max_sharpe_weights(mu, cov)
        assert w[1] > w[0]
        assert w.sum() == pytest.approx(1.0)

    def test_sharpe_at_least_equal_weight(self, three_asset):
        mu, cov = three_asset
        w = max_sharpe_weights(mu, cov)
        _, _, s_opt = portfolio_performance(w, mu, cov)
        _, _, s_ew = portfolio_performance(np.full(3, 1 / 3), mu, cov)
        assert s_opt >= s_ew - 1e-9


class TestMaxSharpeTurnoverPenalized:
    def test_zero_penalty_matches_plain_max_sharpe(self, three_asset):
        mu, cov = three_asset
        w_prev = np.full(3, 1 / 3)
        w_plain = max_sharpe_weights(mu, cov)
        w_penalized = max_sharpe_turnover_penalized(mu, cov, w_prev, penalty=0.0)
        assert w_penalized == pytest.approx(w_plain, abs=1e-4)

    def test_large_penalty_stays_near_previous_weights(self, three_asset):
        mu, cov = three_asset
        w_prev = np.array([0.5, 0.3, 0.2])
        w = max_sharpe_turnover_penalized(mu, cov, w_prev, penalty=1e6)
        assert w == pytest.approx(w_prev, abs=1e-3)

    def test_still_fully_invested(self, three_asset):
        mu, cov = three_asset
        w_prev = np.full(3, 1 / 3)
        w = max_sharpe_turnover_penalized(mu, cov, w_prev, penalty=25.0)
        assert w.sum() == pytest.approx(1.0)

    def test_moderate_penalty_trades_less_than_unpenalized(self, three_asset):
        mu, cov = three_asset
        w_prev = np.array([0.6, 0.1, 0.3])
        w_plain = max_sharpe_weights(mu, cov)
        w_penalized = max_sharpe_turnover_penalized(mu, cov, w_prev, penalty=10.0)
        turnover_plain = np.abs(w_plain - w_prev).sum()
        turnover_penalized = np.abs(w_penalized - w_prev).sum()
        assert turnover_penalized < turnover_plain


class TestSolverFalseStop:
    """scipy 1.16's SLSQP stops with status 8 on this case. The point it stops
    at is the long-only tangency portfolio (checked against a 400-point grid
    over the simplex: the grid's best is 0.1275 / 0.8725 / 0, Sharpe 4.0092,
    and SLSQP's point beats it by 6e-7). The old code raised on it and took CI
    down with it. These are the inputs from the test that first broke."""

    MU = np.array([0.0087709268, 0.0671359724, -0.121129071])
    COV = np.diag([0.0002564771, 0.0002857446, 0.0062517778])

    def test_the_corner_case_solves(self):
        w = max_sharpe_weights(self.MU, self.COV)
        assert w.sum() == pytest.approx(1.0)
        assert (w >= -1e-10).all()
        assert w[2] == pytest.approx(0.0, abs=1e-8)
        assert w[1] == pytest.approx(0.873, abs=2e-3)

    def test_and_it_is_the_optimum(self):
        w = max_sharpe_weights(self.MU, self.COV)
        best = portfolio_performance(w, self.MU, self.COV)[2]
        rng = np.random.default_rng(0)
        for _ in range(2000):
            trial = rng.dirichlet(np.ones(3))
            assert portfolio_performance(trial, self.MU, self.COV)[2] <= best + 1e-9
