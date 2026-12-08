"""inflation_def type DART against line-by-line scalar transliterations of DART's adaptive_inflate_mod
(update_{varying,single}_state_space_inflation, update_inflation, bayes_cov_inflate with linear_bayes or
enh_linear_bayes, the densities, change_GA_IG, solve_quadratic)"""
import math
import unittest
import numpy as np
from scipy.special import gamma as scipy_gamma
from NEDAS.assim_tools.inflation.DART import (DARTInflation, inflation_options, linear_bayes,
                                              update_state_space_inflation)
from NEDAS.assim_tools.localization.distance_based import gaspari_cohn_func

TINY = np.finfo(np.float64).tiny
SMALL = np.finfo(np.float64).eps


def nan_sqrt(x):
    return math.sqrt(x) if x >= 0 else math.nan


def nan_log(x):
    return math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan)


def solve_quadratic(a, b, c):
    scaling = max(abs(a), abs(b), abs(c))
    a, b, c = a / scaling, b / scaling, c / scaling
    disc = nan_sqrt(b**2 - 4 * a * c)
    r1 = (-b - disc) / (2 * a) if b > 0 else (-b + disc) / (2 * a)
    return r1, (c / a) / r1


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
    plus, minus = solve_quadratic(1.0, like_bar / like_prime - 2 * lambda_mean,
                                  lambda_mean**2 - lambda_sd_2 - like_bar * lambda_mean / like_prime)
    return minus if abs(minus - lambda_mean) < abs(plus - lambda_mean) else plus


def dart_density(dist_2, sigma_p_2, sigma_o_2, lambda_mean, lambda_sd, gamma, lam):
    exponent_prior = (lam - lambda_mean)**2 / (-2 * lambda_sd**2)
    theta_2 = (1 + gamma * (math.sqrt(lam) - 1))**2 * sigma_p_2 + sigma_o_2
    theta = math.sqrt(theta_2)
    return math.exp(dist_2 / (-2 * theta_2) + exponent_prior) / (2 * math.pi * lambda_sd * theta)


def dart_change_GA_IG(mode, var):
    vp = [None, var, var**2, var**3]
    mp = [None] + [mode**i for i in range(1, 10)]
    AA = mp[4] * math.sqrt((vp[2] + 47 * var * mp[2] + 3 * mp[4]) / vp[3])
    BB = 75 * vp[2] * mp[5]
    CC = 21 * var * mp[7]
    DD = vp[3] * mp[3]
    EE = (CC + BB + DD + mp[9] + 6 * math.sqrt(3) * AA * vp[3]) / vp[3]
    return ((7 * var * mode + mp[3]) / (3 * var) + EE**(1 / 3) / 3
            + mp[2] * (vp[2] + 14 * var * mp[2] + mp[4]) / (3 * vp[2] * EE**(1 / 3)))


def dart_enh_linear_bayes(dist_2, sigma_p_2, sigma_o_2, lambda_mean, gamma, ens_size, beta):
    fac1 = (1 + gamma * (math.sqrt(lambda_mean) - 1))**2
    fac2 = -1 / ens_size
    if fac1 < abs(fac2):
        fac2 = 0
    theta_bar_2 = (fac1 + fac2) * sigma_p_2 + sigma_o_2
    theta_bar = math.sqrt(theta_bar_2)
    like_bar = math.exp(-0.5 * dist_2 / theta_bar_2) / (math.sqrt(2 * math.pi) * theta_bar)
    if like_bar <= 0:
        return lambda_mean
    deriv_theta = 0.5 * sigma_p_2 * gamma * (1 - gamma + gamma * math.sqrt(lambda_mean)) / (theta_bar * math.sqrt(lambda_mean))
    like_prime = like_bar * deriv_theta * (dist_2 / theta_bar_2 - 1) / theta_bar
    if like_prime == 0 or abs(like_bar) <= TINY or abs(like_prime) <= TINY:
        return lambda_mean
    like_ratio = like_bar / like_prime
    plus, minus = solve_quadratic(1 - lambda_mean / beta, like_ratio - 2 * lambda_mean, lambda_mean**2 - like_ratio * lambda_mean)
    new = minus if abs(minus - lambda_mean) < abs(plus - lambda_mean) else plus
    if new <= 0 or new != new:
        new = lambda_mean
    return new


def dart_enh_density(dist_2, ens_size, sigma_p_2, sigma_o_2, alpha, beta, gamma, lam):
    fac1 = (1 + gamma * (math.sqrt(lam) - 1))**2
    fac2 = -1 / ens_size
    if fac1 < abs(fac2):
        fac2 = 0
    theta = math.sqrt((fac1 + fac2) * sigma_p_2 + sigma_o_2)
    beta, alpha, lam = np.float64(beta), np.float64(alpha), np.float64(lam)    # IEEE: overflow to inf, as Fortran
    with np.errstate(all='ignore'):
        return (beta**alpha / scipy_gamma(alpha) * lam**(-alpha - 1) / (math.sqrt(2 * math.pi) * theta)
                * np.exp(-0.5 * dist_2 / theta**2 - beta / lam))


def dart_bayes_cov_inflate(ens_size, enhanced, x_p, sigma_p_2, y_o, sigma_o_2, lambda_mean, lambda_sd, gamma, sd_lb, sd_max_change):
    if gamma <= 0:
        return lambda_mean, lambda_sd
    lambda_sd_2 = lambda_sd**2
    dist_2 = (y_o - x_p)**2
    if not enhanced:
        new = dart_linear_bayes(dist_2, sigma_p_2, sigma_o_2, lambda_mean, lambda_sd_2, gamma)
        if abs(lambda_sd - sd_lb) <= TINY:
            return new, lambda_sd
        new_max = dart_density(dist_2, sigma_p_2, sigma_o_2, lambda_mean, lambda_sd, gamma, new)
        new_1_sd = dart_density(dist_2, sigma_p_2, sigma_o_2, lambda_mean, lambda_sd, gamma, new + lambda_sd)
        if abs(new_max) <= TINY or abs(new_1_sd) <= TINY:
            return new, lambda_sd
        ratio = new_1_sd / new_max
        if ratio > 0.99:
            return new, lambda_sd
        sd = nan_sqrt(-1 * lambda_sd_2 / (2 * nan_log(ratio)))
        if sd > lambda_sd:
            return new, lambda_sd
        return new, sd
    rate = dart_change_GA_IG(lambda_mean, lambda_sd_2)
    new = dart_enh_linear_bayes(dist_2, sigma_p_2, sigma_o_2, lambda_mean, gamma, ens_size, rate)
    if abs(lambda_sd - sd_lb) <= TINY:
        return new, lambda_sd
    shape_old = rate / lambda_mean - 1
    if shape_old <= 2:
        return new, lambda_sd
    d1 = dart_enh_density(dist_2, ens_size, sigma_p_2, sigma_o_2, shape_old, rate, gamma, new + lambda_sd)
    d2 = dart_enh_density(dist_2, ens_size, sigma_p_2, sigma_o_2, shape_old, rate, gamma, new)
    if abs(d1) <= TINY or abs(d2) <= TINY or d1 != d1 or d2 != d2:
        return new, lambda_sd
    ratio = d1 / d2
    omega = math.log(new) / new + 1 / new - math.log(new + lambda_sd) / new - 1 / (new + lambda_sd)
    rate_new = nan_log(ratio) / omega
    shape_new = rate_new / new - 1
    if shape_new <= 2:
        return new, lambda_sd
    sd = nan_sqrt(rate_new**2 / ((shape_new - 1)**2 * (shape_new - 2)))
    if sd > sd_max_change * lambda_sd or sd != sd:
        return new, lambda_sd
    return new, sd


def dart_update(o, lam, sd, base, orig_mean, orig_var, obs, obs_var, nens, gamma, inflate_only):
    """update_{varying,single}_state_space_inflation and update_inflation (single: gamma = 1)"""
    if lam <= 0 or sd <= 0:
        return lam, sd
    deflate = orig_var / (1 + gamma * (math.sqrt(base) - 1))**2 if abs(gamma) > SMALL else orig_var
    if inflate_only and deflate > SMALL and obs_var > SMALL and obs_var - deflate > SMALL:
        r_var = 1 / (1 / deflate - 1 / obs_var)
        r_mean = r_var * (orig_mean / deflate - obs / obs_var)
    else:
        r_var, r_mean = deflate, orig_mean
    new, new_sd = dart_bayes_cov_inflate(nens, o['flavor'] == 5, r_mean, r_var, obs, obs_var, lam, sd, gamma,
                                         o['sd_lower_bound'], o['sd_max_change'])
    new = min(max(new, o['lower_bound']), o['upper_bound'])
    if new_sd < o['sd_lower_bound']:
        new_sd = o['sd_lower_bound']
    return new, new_sd


def same(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True)


class TestLinearBayes(unittest.TestCase):
    def test_matches_dart(self):
        g = np.random.default_rng(0)
        n = 5000
        a = (g.uniform(0, 20, n)**2 * g.uniform(0, 1, n), g.uniform(.01, 5, n), g.uniform(.1, 5, n),
             g.uniform(1, 2, n), np.full(n, 0.36), g.uniform(0, 1, n))
        ref = np.array([dart_linear_bayes(*x) for x in zip(*a)])
        np.testing.assert_allclose(linear_bayes(*a), ref, rtol=0, atol=1e-12)


class TestUpdate(unittest.TestCase):
    """mean and sd after one obs, flavors 2 and 5, the sd at its bound or updated, prior and posterior pass"""

    def check(self, flavor, inflate_only, seed):
        g = np.random.default_rng(seed)
        n, nens = 3000, 20
        o = inflation_options({'prior': {'flavor': flavor, 'sd_lower_bound': 0.1, 'upper_bound': 3.0}})['prior']
        lam, base = g.uniform(1, 2, n), g.uniform(1, 2, n)
        sd = np.where(g.uniform(size=n) < .2, 0.1, g.uniform(.1, 1.0, n))
        gamma = np.where(g.uniform(size=n) < .1, 0.0, g.uniform(0, 1, n))
        orig_mean, orig_var, obs, obs_var = 0.3, 1.7, 1.9, 2.5
        new, new_sd = update_state_space_inflation(lam, sd, base, gamma, orig_mean, orig_var, obs, obs_var,
                                                   nens, o, inflate_only)
        ref = np.array([dart_update(o, *x[:3], orig_mean, orig_var, obs, obs_var, nens, x[3], inflate_only)
                        for x in zip(lam, sd, base, gamma)])
        self.assertTrue(same(new, ref[:, 0]), f"mean, flavor {flavor}")
        self.assertTrue(same(new_sd, ref[:, 1]), f"sd, flavor {flavor}")
        self.assertGreater(np.mean(new_sd != sd), 0.2)    # the sd update does act
        self.assertGreater(np.mean(new != lam), 0.5)

    def test_and2009(self):
        for io in (False, True):
            self.check(2, io, 1)

    def test_gha2017(self):
        for io in (False, True):
            self.check(5, io, 2)


class TestUpdateLocal(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(1)
        self.nloc, self.nfld, nens = 12, 2, 20
        self.X = g.normal(size=(self.nloc, self.nfld, nens))
        self.obs_prior = self.X[3, 0] + 0.3 * g.normal(size=nens)
        self.lam = g.uniform(1, 1.5, (self.nloc, self.nfld))
        self.sd = g.uniform(0.3, 0.8, (self.nloc, self.nfld))
        self.applied = g.uniform(1, 1.5, (self.nloc, self.nfld))
        self.h_dist = np.abs(np.arange(self.nloc) - 3.2)
        self.impact = np.array([1.0, 0.5])
        self.obs_p = {'obs': 0.7, 'err_std': 0.8, 'hroi': 6.0, 'vroi': np.inf, 'troi': np.inf,
                      'orig_mean': self.obs_prior.mean() + 0.1, 'orig_var': self.obs_prior.var(ddof=1) * 1.1}

    def run_local(self, inf):
        lam, sd = self.lam.copy(), self.sd.copy()
        one = lambda d, r: np.ones_like(np.asarray(d, dtype=float))
        inf.update_local(lam, sd, self.applied, self.X, self.obs_prior, np.arange(self.nloc), self.h_dist,
                         np.zeros((self.nfld, self.nloc)), np.zeros(self.nfld), self.obs_p,
                         gaspari_cohn_func, one, one, None, self.impact)
        return lam, sd

    def test_varying_matches_dart_loop(self):
        """mean and sd at every candidate point and field after one obs, as DART's loop over close states"""
        for which in ('prior', 'posterior'):
            inf = DARTInflation(options={which: {'flavor': 2, 'sd_lower_bound': 0.1, 'upper_bound': 2.0}})
            inf.which = which
            o = inf.options[which]
            lam, sd = self.run_local(inf)
            for j in range(self.nloc):
                for f in range(self.nfld):
                    lf = gaspari_cohn_func(np.array([self.h_dist[j]]), 6.0)[0] * self.impact[f]
                    if lf <= 0:
                        self.assertEqual(lam[j, f], self.lam[j, f])
                        continue
                    correl = np.corrcoef(self.X[j, f], self.obs_prior)[0, 1]
                    ref = dart_update(o, self.lam[j, f], self.sd[j, f], self.applied[j, f], self.obs_p['orig_mean'],
                                      self.obs_p['orig_var'], 0.7, 0.64, 20, lf * abs(correl), which == 'posterior')
                    self.assertTrue(same([lam[j, f], sd[j, f]], ref), (which, j, f))
            self.assertFalse(np.allclose(lam, self.lam))

    def test_single(self):
        inf = DARTInflation(options={'prior': {'flavor': 3, 'sd_lower_bound': 0.1}})
        self.lam[:], self.sd[:], self.applied[:] = 1.3, 0.5, 1.2
        lam, sd = self.run_local(inf)
        ref = dart_update(inf.options['prior'], 1.3, 0.5, 1.2, self.obs_p['orig_mean'], self.obs_p['orig_var'],
                          0.7, 0.64, 20, 1.0, False)
        self.assertTrue(same(lam, ref[0]) and same(sd, ref[1]))
        self.assertNotEqual(ref[0], 1.3)


class TestOptions(unittest.TestCase):
    def test_defaults_and_flags(self):
        inf = DARTInflation(options={'prior': {'flavor': 2}})
        self.assertTrue(inf.prior and not inf.post and inf.updates('prior') and not inf.updates('posterior'))
        self.assertEqual(inf.options['prior']['damping'], 0.9)
        self.assertEqual(inf.timing, 'once_after_outer_loop')

    def test_bad_flavor(self):
        with self.assertRaises(ValueError):
            inflation_options({'prior': {'flavor': 4}})
        with self.assertRaises(ValueError):
            inflation_options({'posterior': {'flavor': 1}})


if __name__ == '__main__':
    unittest.main()
