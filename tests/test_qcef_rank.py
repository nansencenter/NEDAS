"""QCEF rank regression (regression_kind RANK) against a transliteration of DART's rank_reg_state_incs
(NCAR/DART branch exploration, assim_tools_mod.f90) and the exact properties of the method"""
import numpy as np
import unittest
from NEDAS.assim_tools.assimilators.QCEF.core import (
    obs_increment_eakf, obs_rank_increments, rank_regression_increment, update_ensemble_rank)


def dart_rank_reg_state_incs(obs, obs_inc, state):
    """DART's loops, 1-based ranks as in the Fortran"""
    n = obs.size
    def slope(xs):
        r = np.arange(1, n + 1.0)
        return np.sum((xs - xs.mean()) * (r - (n + 1) / 2)) / (n - 1) / (n * (n + 1) / 12)
    io, iss = np.argsort(obs, kind='stable'), np.argsort(state, kind='stable')
    so, ss = obs[io], state[iss]
    obs_rank, state_rank = np.empty(n), np.empty(n)
    obs_rank[io] = np.arange(1, n + 1); state_rank[iss] = np.arange(1, n + 1)
    post = obs + obs_inc
    post_rank = np.empty(n)
    for i in range(n):
        v = post[i]
        if v <= so[0]:
            post_rank[i] = 1 + (v - so[0]) / slope(so)
        elif v >= so[-1]:
            post_rank[i] = n + (v - so[-1]) / slope(so)
        else:
            j = np.searchsorted(so, v, side='right')   # so[j-1] <= v < so[j], 0-based
            post_rank[i] = j + (v - so[j-1]) / (so[j] - so[j-1])
    m, var = (n + 1) / 2, n * (n + 1) / 12
    corr = np.sum((state_rank - m) * (obs_rank - m)) / (n - 1) / var
    spr = state_rank + (post_rank - obs_rank) * corr
    out = np.empty(n)
    for i in range(n):
        if spr[i] <= 1:
            out[i] = ss[0] + slope(ss) * (spr[i] - 1)
        elif spr[i] >= n:
            out[i] = ss[-1] + slope(ss) * (spr[i] - n)
        else:
            k = int(np.floor(spr[i]))
            out[i] = ss[k-1] + (spr[i] - k) * (ss[k] - ss[k-1])
    return out - state


def incr(y, x, inc):
    r, dr = obs_rank_increments(y, inc)
    return rank_regression_increment(x, r, dr)


class TestRankRegression(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.y = rng.normal(size=40)
        # an obs far in the tail: posterior members outside the prior range (extrapolation)
        self.inc = obs_increment_eakf(self.y, self.y.mean(), self.y.var(ddof=1), 3.0, 0.3)
        self.x = 0.5 * self.y + rng.normal(scale=0.7, size=40)

    def test_matches_dart(self):
        np.testing.assert_allclose(incr(self.y, self.x, self.inc),
                                   dart_rank_reg_state_incs(self.y, self.inc, self.x), atol=1e-12)

    def test_linear_relation_is_linear_regression(self):
        for a in (2.0, -0.5):   # exact linear relation: rank regression = linear regression
            np.testing.assert_allclose(incr(self.y, a * self.y + 1, self.inc), a * self.inc, atol=1e-12)

    def test_obs_onto_itself(self):
        np.testing.assert_allclose(incr(self.y, self.y, self.inc), self.inc, atol=1e-12)

    def test_monotone_relation_moves_ranks_alike(self):
        # x = g(y), g increasing: the state members move by the obs rank increments
        x = np.exp(self.y)
        r, dr = obs_rank_increments(self.y, self.inc)
        rx, drx = obs_rank_increments(x, incr(self.y, x, self.inc))
        np.testing.assert_allclose(drx, dr, atol=1e-10)

    def test_localized_update(self):
        ens = np.stack([self.x, self.y])[:, None, :].copy()   # (2 points, 1 field, nens)
        update_ensemble_rank(ens, np.array([0]), np.array([[0.5]]), self.y, self.inc)
        np.testing.assert_allclose(ens[0, 0], self.x + 0.5 * incr(self.y, self.x, self.inc), atol=1e-12)
        np.testing.assert_array_equal(ens[1, 0], self.y)


if __name__ == '__main__':
    unittest.main()
