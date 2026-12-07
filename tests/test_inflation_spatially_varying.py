"""Spatially varying adaptive inflation (DART inf_flavor 2) against line-by-line transliterations of
DART's adaptive_inflate_mod (linear_bayes, solve_quadratic, update_varying_state_space_inflation)"""
import math
import unittest
import numpy as np
from NEDAS.assim_tools.inflation.spatially_varying import SpatiallyVaryingInflation, linear_bayes
from NEDAS.assim_tools.localization.distance_based import gaspari_cohn_func


def dart_linear_bayes(dist_2, sigma_p_2, sigma_o_2, lambda_mean, lambda_sd_2, gamma):
    theta_bar_2 = (1 + gamma * (math.sqrt(lambda_mean) - 1))**2 * sigma_p_2 + sigma_o_2
    theta_bar = math.sqrt(theta_bar_2)
    u_bar = 1 / (math.sqrt(2 * math.pi) * theta_bar)
    v_bar = math.exp(dist_2 / (-2 * theta_bar_2))
    like_bar = u_bar * v_bar
    if like_bar <= 0:
        return lambda_mean
    dtheta_dlambda = 0.5 * sigma_p_2 * gamma * (1 - gamma + gamma * math.sqrt(lambda_mean)) / (theta_bar * math.sqrt(lambda_mean))
    like_prime = (u_bar * v_bar * dtheta_dlambda / theta_bar) * (dist_2 / theta_bar_2 - 1)
    if like_prime == 0:
        return lambda_mean
    a, b, c = 1.0, like_bar / like_prime - 2 * lambda_mean, lambda_mean**2 - lambda_sd_2 - like_bar * lambda_mean / like_prime
    scaling = max(abs(a), abs(b), abs(c))
    a, b, c = a / scaling, b / scaling, c / scaling
    disc = math.sqrt(b**2 - 4 * a * c)
    r1 = (-b - disc) / (2 * a) if b > 0 else (-b + disc) / (2 * a)
    r2 = (c / a) / r1
    return r2 if abs(r2 - lambda_mean) < abs(r1 - lambda_mean) else r1


def dart_update_varying(lam, ss_inflate_base, orig_mean, orig_var, obs, obs_err_var, reg_factor, correl, sd, lo, hi):
    gamma = reg_factor * abs(correl)
    if gamma <= 0:          # bayes_cov_inflate returns the prior values
        return lam
    deflate = orig_var / (1 + gamma * (math.sqrt(ss_inflate_base) - 1))**2 if abs(gamma) > 1e-10 else orig_var
    new = dart_linear_bayes((obs - orig_mean)**2, deflate, obs_err_var, lam, sd**2, gamma)
    return min(max(new, lo), hi)


class TestLinearBayes(unittest.TestCase):
    def test_matches_dart(self):
        g = np.random.default_rng(0)
        n = 5000
        a = (g.uniform(0, 20, n)**2 * g.uniform(0, 1, n), g.uniform(.01, 5, n), g.uniform(.1, 5, n),
             g.uniform(1, 2, n), np.full(n, 0.36), g.uniform(0, 1, n))
        ref = np.array([dart_linear_bayes(*x) for x in zip(*a)])
        np.testing.assert_allclose(linear_bayes(*a), ref, rtol=0, atol=1e-12)


class TestUpdateLocal(unittest.TestCase):
    def test_matches_dart_loop(self):
        """lambda at every candidate point and field after one obs, as DART's loop over close states"""
        g = np.random.default_rng(1)
        nloc, nfld, nens = 12, 2, 20
        X = g.normal(size=(nloc, nfld, nens))
        obs_prior = X[3, 0] + 0.3 * g.normal(size=nens)
        lam = g.uniform(1, 1.5, (nloc, nfld))
        applied = g.uniform(1, 1.5, (nloc, nfld))
        h_dist = np.abs(np.arange(nloc) - 3.2)
        v_dist = np.zeros((nfld, nloc))
        t_dist = np.zeros(nfld)
        impact = np.array([1.0, 0.5])
        obs_p = {'obs': 0.7, 'err_std': 0.8, 'hroi': 6.0, 'vroi': np.inf, 'troi': np.inf}
        orig_mean, orig_var = obs_prior.mean() + 0.1, obs_prior.var(ddof=1) * 1.1
        one = lambda d, r: np.ones_like(np.asarray(d, dtype=float))
        inf = SpatiallyVaryingInflation(sd=0.6, upper_bound=2.0)
        lam0 = lam.copy()
        expect = lam.copy()
        for j in range(nloc):
            for f in range(nfld):
                lf = gaspari_cohn_func(np.array([h_dist[j]]), 6.0)[0] * impact[f]
                if lf <= 0:
                    continue
                correl = np.corrcoef(X[j, f], obs_prior)[0, 1]
                expect[j, f] = dart_update_varying(lam[j, f], applied[j, f], orig_mean, orig_var, obs_p['obs'], 0.64,
                                                   lf, correl, 0.6, 1.0, 2.0)
        inf.update_local(lam, applied, X, obs_prior, np.arange(nloc), h_dist, v_dist, t_dist, obs_p,
                         orig_mean, orig_var, gaspari_cohn_func, one, one, None, impact)
        np.testing.assert_allclose(lam, expect, rtol=0, atol=1e-12)
        self.assertFalse(np.allclose(lam, lam0))    # the obs did move lambda

    def test_prior_only(self):
        with self.assertRaises(NotImplementedError):
            SpatiallyVaryingInflation(post=True)


if __name__ == '__main__':
    unittest.main()
