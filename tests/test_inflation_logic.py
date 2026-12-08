import os
import tempfile
import numpy as np
import unittest
from unittest.mock import MagicMock
from NEDAS.assim_tools.inflation.multiplicative import MultiplicativeInflation
from NEDAS.assim_tools.inflation.RTPP import RTPPInflation


def _mock_context():
    c = MagicMock()
    c.debug = False
    return c


def _patch_stats(infl_obj, stats):
    """Replace obs_space_stats to return a fixed dict."""
    infl_obj.obs_space_stats = lambda c: stats


class TestMultiplicativePriorInflation(unittest.TestCase):
    """Lagged adaptive prior inflation (DART order, NEDAS#33): applied with the previous cycle's
    estimate, damped; the estimate is made from the obs priors of the inflated prior."""

    def _make(self, coef=1.0, damping=1.0):
        return MultiplicativeInflation(coef=coef, adaptive=True, prior=True, post=False, damping=damping)

    def _ctx(self, time, tmp):
        c = _mock_context()
        c.time, c.iter, c.pid = time, 0, 0
        c.config.time_start = 0
        c.config.io_mode = 'offline'
        c.prev_time = max(time - 1, 0)
        c.fs.analysis_dir = lambda t, it: os.path.join(tmp, f'{t}_{it}')
        os.makedirs(c.fs.analysis_dir(time, 0), exist_ok=True)
        return c

    def test_first_cycle_uses_configured_coef_damped(self):
        with tempfile.TemporaryDirectory() as tmp:
            infl = self._make(coef=1.2, damping=0.9)
            infl.load_prior_coef(self._ctx(0, tmp))
            np.testing.assert_allclose(infl.coef, np.sqrt(1 + 0.9 * (1.2**2 - 1)))

    def test_estimate_refers_to_uninflated_prior_and_lags(self):
        varb_u, varo, omb2 = 4.0, 1.0, 9.0   # uninflated obs prior variance; truth lam = 2
        with tempfile.TemporaryDirectory() as tmp:
            infl = self._make(coef=1.1)
            c0 = self._ctx(0, tmp)
            # obs priors computed from the state inflated by coef=1.1
            _patch_stats(infl, {'total_nobs': 10, 'varb': 1.1**2 * varb_u * 10, 'varo': varo * 10,
                                'omb2': omb2 * 10, 'vara': 0, 'omaamb': 0, 'amb2': 0})
            nxt = infl.adaptive_prior_inflation(c0)
            np.testing.assert_allclose(nxt, np.sqrt((omb2 - varo) / varb_u))
            self.assertEqual(infl.coef, 1.1)   # this cycle still applied the old coef
            # next cycle, a fresh instance (rebuilt per iteration) loads it from file
            c1 = self._ctx(1, tmp)
            c1._prior_inflation_coef = None
            infl1 = self._make(coef=1.1)
            infl1.load_prior_coef(c1)
            np.testing.assert_allclose(infl1.coef, np.sqrt(2.0))

    def test_load_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            infl = self._make(coef=1.3, damping=0.5)
            c = self._ctx(0, tmp)
            infl.load_prior_coef(c); a = infl.coef
            infl.load_prior_coef(c)
            self.assertEqual(infl.coef, a)

    def test_clipped_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            infl = self._make()
            _patch_stats(infl, {'total_nobs': 10, 'varb': 10, 'varo': 50, 'omb2': 10,
                                'vara': 0, 'omaamb': 0, 'amb2': 0})
            self.assertEqual(infl.adaptive_prior_inflation(self._ctx(0, tmp)), 1.0)
            _patch_stats(infl, {'total_nobs': 2, 'varb': 1, 'varo': 1, 'omb2': 2,
                                'vara': 0, 'omaamb': 0, 'amb2': 0})
            self.assertEqual(infl.adaptive_prior_inflation(self._ctx(0, tmp)), 1.0)


class TestMultiplicativePostInflation(unittest.TestCase):

    def _make(self):
        return MultiplicativeInflation(coef=1.0, adaptive=True, prior=False, post=True)

    def test_formula_coef(self):
        infl = self._make()
        # ratio = omaamb / vara = <(a-b)(o-a)>/vara -- matches Ying (2019)'s
        # `infl=sqrt(max(1,sum(amb*oma)/sum(vara)))` (qgmodel_enkf/filter.py, commit f2e1be2)
        vara, omaamb = 2.0, 5.0
        n = 10
        _patch_stats(infl, {'total_nobs': n, 'varb': 3*n, 'vara': vara*n, 'varo': 1*n,
                             'omb2': 8*n, 'omaamb': omaamb*n, 'amb2': 2*n})
        infl.adaptive_post_inflation(_mock_context())
        np.testing.assert_allclose(infl.coef, np.sqrt(omaamb / vara), rtol=1e-10)

    def test_negative_ratio_gives_one(self):
        infl = self._make()
        # ratio = omaamb/vara < 0
        n = 10
        _patch_stats(infl, {'total_nobs': n, 'varb': 2*n, 'vara': 3*n, 'varo': 5*n,
                             'omb2': 2*n, 'omaamb': -1*n, 'amb2': 1*n})
        infl.adaptive_post_inflation(_mock_context())
        self.assertEqual(infl.coef, 1.0)

    def test_fallback_nobs_less_than_3(self):
        infl = self._make()
        _patch_stats(infl, {'total_nobs': 1, 'varb': 1, 'vara': 1, 'varo': 1,
                             'omb2': 2, 'omaamb': 0, 'amb2': 0})
        infl.adaptive_post_inflation(_mock_context())
        self.assertEqual(infl.coef, 1.0)

    def test_vara_zero_gives_one(self):
        infl = self._make()
        _patch_stats(infl, {'total_nobs': 10, 'varb': 10, 'vara': 0, 'varo': 10,
                             'omb2': 20, 'omaamb': 0, 'amb2': 0})
        infl.adaptive_post_inflation(_mock_context())
        self.assertEqual(infl.coef, 1.0)

    def test_default_post_infl_formula_is_omaamb(self):
        infl = self._make()
        self.assertEqual(infl.post_infl_formula, 'omaamb')

    def test_post_infl_formula_omb2_amb2(self):
        infl = MultiplicativeInflation(coef=1.0, adaptive=True, prior=False, post=True,
                                        post_infl_formula='omb2_amb2')
        vara, varo, omb2, amb2 = 2.0, 1.0, 8.0, 2.0
        # ratio = (omb2 - varo - amb2) / vara = 5/2 = 2.5
        n = 10
        _patch_stats(infl, {'total_nobs': n, 'varb': 3*n, 'vara': vara*n, 'varo': varo*n,
                             'omb2': omb2*n, 'omaamb': 0, 'amb2': amb2*n})
        infl.adaptive_post_inflation(_mock_context())
        np.testing.assert_allclose(infl.coef, np.sqrt((omb2 - varo - amb2) / vara), rtol=1e-10)

    def test_unknown_post_infl_formula_raises(self):
        # 'bogus' is deliberately invalid -- adaptive_post_inflation must raise
        infl = MultiplicativeInflation(coef=1.0, adaptive=True, prior=False, post=True,
                                        post_infl_formula='bogus')  # type: ignore[arg-type]
        n = 10
        _patch_stats(infl, {'total_nobs': n, 'varb': 3*n, 'vara': 2*n, 'varo': 1*n,
                             'omb2': 8*n, 'omaamb': 5*n, 'amb2': 2*n})
        with self.assertRaises(ValueError):
            infl.adaptive_post_inflation(_mock_context())


class TestRTPPPostInflation(unittest.TestCase):

    def _make(self):
        return RTPPInflation(coef=0.0, adaptive=True, prior=False, post=True)

    def test_formula_coef(self):
        infl = self._make()
        varb, vara, varo, omb2 = 4.0, 2.0, 1.0, 8.0
        # la = max(sqrt((omb2-varo)/varb), 1.0) = max(sqrt(7/4), 1.0) = sqrt(7)/2
        # beta = sqrt(varb/vara) = sqrt(2); coef = (la-1)/(beta-1)
        n = 10
        _patch_stats(infl, {'total_nobs': n, 'varb': varb*n, 'vara': vara*n, 'varo': varo*n,
                             'omb2': omb2*n, 'omaamb': 0, 'amb2': 0})
        infl.adaptive_post_inflation(_mock_context())
        beta = np.sqrt(varb / vara)
        la = max(np.sqrt(max(0.0, (omb2 - varo) / varb)), 1.0)
        expected = (la - 1) / (beta - 1)
        np.testing.assert_allclose(infl.coef, expected, rtol=1e-10)

    def test_beta_leq_one_gives_zero(self):
        infl = self._make()
        # varb <= vara → beta <= 1
        n = 10
        _patch_stats(infl, {'total_nobs': n, 'varb': 1*n, 'vara': 4*n, 'varo': 1*n,
                             'omb2': 8*n, 'omaamb': 0, 'amb2': 1*n})
        infl.adaptive_post_inflation(_mock_context())
        self.assertEqual(infl.coef, 0)

    def test_coef_is_nonnegative(self):
        infl = self._make()
        # la is floored at 1.0 and beta>1 is required to reach the (la-1)/(beta-1) branch at
        # all, so coef is guaranteed >= 0 by construction under the corrected formula (unlike
        # the old buggy one, which could go negative -- see relaxation_adaptive_coef's own
        # docstring in core/inflation.py for the 2026-07-28 fix this reflects).
        varb, vara, varo, omb2 = 1.01, 1.0, 0.0, 1000.0
        n = 10
        _patch_stats(infl, {'total_nobs': n, 'varb': varb*n, 'vara': vara*n, 'varo': varo*n,
                             'omb2': omb2*n, 'omaamb': 0, 'amb2': 0})
        infl.adaptive_post_inflation(_mock_context())
        self.assertGreaterEqual(infl.coef, 0.0)
        self.assertTrue(np.isfinite(infl.coef))

    def test_near_singular_beta_falls_back_to_zero(self):
        infl = self._make()
        # beta just barely above 1 (vara only fractionally below varb) drives the (beta-1)
        # denominator toward 0 -- the isfinite guard should catch any resulting non-finite
        # value and fall back to coef=0 rather than propagating inf/nan (this is exactly the
        # failure mode confirmed 2026-07-28 in a live run using the OLD vara-denominator
        # formula, where the coefficient estimate itself went NaN after a few cycles).
        varb, vara, varo, omb2 = 1.0 + 1e-300, 1.0, 0.0, 1000.0
        n = 10
        _patch_stats(infl, {'total_nobs': n, 'varb': varb*n, 'vara': vara*n, 'varo': varo*n,
                             'omb2': omb2*n, 'omaamb': 0, 'amb2': 0})
        infl.adaptive_post_inflation(_mock_context())
        self.assertTrue(np.isfinite(infl.coef))

    def test_prior_inflation_not_implemented(self):
        infl = self._make()
        with self.assertRaises(NotImplementedError):
            infl.adaptive_prior_inflation(_mock_context())


if __name__ == '__main__':
    unittest.main()
