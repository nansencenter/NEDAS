"""
DART's state-space inflation (adaptive_inflate_mod; Anderson 2009, El Gharamti 2018) as an
inflation_def option. The entries are those of DART's inflation namelist, as for the DART assimilator:

  inflation_def:
    type: DART
    prior:     {flavor: 2, initial: 1.0, sd_initial: 0.6, damping: 0.9, lower_bound: 1.0,
                upper_bound: 1000000.0, sd_lower_bound: 0.6, sd_max_change: 1.05}
    posterior: {flavor: 0}

flavor 0: none; 2: spatially varying (Anderson 2009); 3: spatially uniform; 5: enhanced spatially
varying (inverse gamma, El Gharamti 2018); 4 (RTPS, posterior): with assimilator DART only, otherwise
use type 'post,RTPS'. Missing entries take DART's defaults (DEFAULT_INFLATION).

The order is DART's filter_main: the inflation carried from the previous cycle is damped and applied
to the prior before the forward operators, then updated with each obs in the serial loop, before the
obs updates the state (update_{varying,single}_state_space_inflation); the posterior inflation is
applied after the update, then updated by a pass of the serial loop over the inflated posterior and
its obs that changes nothing else (filter_assim with inflate_only). Each cycle saves mean and sd for
the next. For QCEF the ensemble is inflated in probit space, with each variable's distribution fitted
to the ensemble being inflated, as DART's filter_ensemble_inflate does for QCEFF.

Batch filters (ETKF, ...) get the prior inflation update from a pass of the serial loop over the
prior and its obs before their analysis (serial.InflationPass): each obs then uses the correlation
of the prior ensemble, where DART's serial filter uses the ensemble as updated by the obs before.
With assimilator DART the entries go to DART's namelist, and DART does all of this inside filter.
One outer-loop iteration, deterministic inflation. Mean and sd are kept in
analysis_dir/inflation/{prior,posterior}_{rec_id}.npy.
"""
import copy
import os
import numpy as np
from scipy.special import gamma as gamma_func
from NEDAS.core.inflation import Inflation
from NEDAS.assim_tools.assimilators.QCEF import probit

DEFAULT_INFLATION = {
    'prior': {'flavor': 0, 'initial': 1.0, 'sd_initial': 0.6, 'damping': 0.9, 'lower_bound': 1.0,
              'upper_bound': 1e6, 'sd_lower_bound': 0.6, 'sd_max_change': 1.05, 'deterministic': True},
    'posterior': {'flavor': 0, 'initial': 1.0, 'sd_initial': 0.0, 'damping': 1.0, 'lower_bound': 1.0,
                  'upper_bound': 1e6, 'sd_lower_bound': 0.0, 'sd_max_change': 1.05, 'deterministic': True},
}
ADAPTIVE = (2, 3, 5)
TINY = np.finfo(np.float64).tiny     # Fortran TINY(0.0_r8)
SMALL = np.finfo(np.float64).eps     # adaptive_inflate_mod's small


def inflation_options(entries: dict | None) -> dict:
    """DART's defaults updated with the given prior/posterior entries"""
    opts = copy.deepcopy(DEFAULT_INFLATION)
    for f in opts:
        opts[f].update((entries or {}).get(f) or {})
    for f, o in opts.items():
        if o['flavor'] not in (0, 2, 3, 4, 5):
            raise ValueError(f"DART inflation: {f} flavor {o['flavor']} (one of 0, 2, 3, 4, 5)")
    if opts['prior']['flavor'] == 4:
        raise ValueError("DART inflation: RTPS (flavor 4) is posterior only")
    return opts


class DARTInflation(Inflation):
    serial_update = True     # SerialAssimilator updates the inflation in its loop

    def __init__(self, coef=1.0, adaptive=True, prior=False, post=False, timing='once_after_outer_loop',
                 options: dict | None = None):
        self.options = inflation_options(options)
        # once, outside the outer loop: the forward operators then see the inflated prior, as in DART
        super().__init__(coef, True, self.options['prior']['flavor'] != 0,
                         self.options['posterior']['flavor'] != 0, 'once_after_outer_loop')
        self.which = 'prior'     # what the serial loop updates: 'posterior' during the posterior pass

    def updates(self, which: str) -> bool:
        return self.options[which]['flavor'] in ADAPTIVE

    @staticmethod
    def in_dart(c) -> bool:
        """With assimilator DART, DART inflates inside filter"""
        return getattr(c.assimilator, 'runs_dart_inflation', False)

    def check(self, c):
        for o in self.options.values():
            if o['flavor'] == 4:
                raise NotImplementedError("DART inflation: RTPS (flavor 4) with assimilator DART only, else type 'post,RTPS'")
            if o['flavor'] and not o['deterministic']:
                raise NotImplementedError("DART inflation: stochastic inflation (deterministic: False)")
        if c.config.niter > 1:
            raise NotImplementedError("DART inflation: one outer-loop iteration only")

    def path(self, c, time, which, rec_id) -> str:
        return os.path.join(c.fs.analysis_dir(time), 'inflation', f'{which}_{rec_id}.npy')

    def load(self, c, which, rec_id, shape) -> np.ndarray:
        """(mean, sd) from the previous cycle, else the initial values"""
        prev = self.path(c, c.prev_time, which, rec_id)
        if c.time > c.config.time_start and os.path.exists(prev):
            return np.load(prev)
        o = self.options[which]
        return np.array([np.full(shape, float(o['initial'])), np.full(shape, float(o['sd_initial']))])

    def adaptive_prior_inflation(self, c):
        """A serial assimilator updates the prior inflation in its loop (update_local); for a batch
        filter, a pass of the serial loop over the prior and its obs updates it before the analysis"""
        if self.updates('prior') and not self.in_dart(c) and c.assimilator.assim_mode != 'serial':
            self.which = 'prior'
            c.logger('Prior inflation update')(self._serial_pass)(c)

    @staticmethod
    def _serial_pass(c):
        """The assimilator's own serial loop (probit space for QCEF), else the inflation-only one"""
        from NEDAS.assim_tools.assimilators.serial import SerialAssimilator, InflationPass
        a = c.assimilator if isinstance(c.assimilator, SerialAssimilator) else InflationPass()
        a.inflation_pass(c)

    def adaptive_post_inflation(self, c):
        """updated by the posterior pass of the serial loop (apply_inflation_once)"""

    def apply_inflation(self, c, flag):
        raise NotImplementedError("DART inflation is applied once, outside the outer loop")

    # ---------------------------------------------------------------- apply

    def apply_inflation_once(self, c, flag):
        """Damp the previous cycle's inflation and inflate 'current' (probit space for QCEF), keeping the
        applied value as the base of the update; for the posterior, then update it in a serial pass"""
        which = 'prior' if flag == 'prior' else 'posterior'
        if self.in_dart(c):
            return
        self.check(c)
        o = self.options[which]
        c.log_event(f"{which} inflation (DART flavor {o['flavor']}, once outside the outer loop)")
        probit_opts = self._probit_options(c)
        self._init_current_file_locks(c)
        for rec_id in c.state.rec_list[c.pid_rec]:
            flds, mean = self._read_current_field(c, rec_id)
            ms = self.load(c, which, rec_id, mean.shape)
            if o['damping'] != 1.0:
                ms[0] = 1.0 + o['damping'] * (ms[0] - 1.0)
            s = np.sqrt(ms[0])
            new = {m: f * s + mean * (1.0 - s) for m, f in flds.items()}   # as DART's inflate_ens
            if rec_id in probit_opts:
                self._inflate_probit(c, flds, new, s, probit_opts[rec_id])
            self._write_current_field(c, rec_id, new)
            # the applied inflation: base of the update, and next cycle's value if nothing updates it
            if c.pid_mem == 0:
                os.makedirs(os.path.dirname(self.path(c, c.time, which, rec_id)), exist_ok=True)
                np.save(self.path(c, c.time, which, rec_id), ms)
        c.comm.Barrier()
        self._cleanup_current_file_locks(c)
        if which == 'posterior' and self.updates('posterior'):
            self._posterior_pass(c)

    @staticmethod
    def _probit_options(c) -> dict:
        """{rec_id: [(component, options)]} for the variables QCEF maps to a non-normal probit space"""
        option = getattr(c.assimilator, 'option', None)
        out = {}
        if option is None:
            return out
        for rec_id, rec in c.state.info.fields.items():
            for v in ((0, 1) if rec.is_vector else (None,)):
                opt = option(rec.name, -1 if v is None else v)
                if opt['dist'] != 'NORMAL_DISTRIBUTION':
                    out.setdefault(rec_id, []).append((v, opt))
        return out

    @staticmethod
    def _inflate_probit(c, flds: dict, new: dict, s: np.ndarray, comps: list) -> None:
        """DART filter_ensemble_inflate for QCEFF: each point's ensemble to probit space (fitted to
        itself), inflated there around its mean and mapped back; points whose transform fails are
        left uninflated. The fit needs every member, so each rank gathers this record's members."""
        x_all = {}
        for d in c.comm_mem.allgather(flds):
            x_all.update(d)
        for v, opt in comps:
            def part(fld):
                return fld if v is None else fld[v]
            shape = part(next(iter(flds.values()))).shape
            x = np.array([part(x_all[m]).ravel() for m in range(c.nens)]).T   # (npoint, nens)
            sp = part(s).ravel()
            ok = np.isfinite(x).all(axis=1)
            out = x.copy()
            z, p = probit.to_probit(x[ok], opt['dist'], opt['bounded_below'], opt['bounded_above'],
                                    float(opt['lower_bound']), float(opt['upper_bound']))
            zm = z.mean(axis=1, keepdims=True)
            xi = probit.from_probit(z * sp[ok][:, None] + zm * (1.0 - sp[ok][:, None]), p)
            keep = ~p['ok'] | ~np.isfinite(xi).all(axis=1)
            xi[keep] = x[ok][keep]
            out[ok] = xi
            for m in new:
                part(new[m])[...] = out[:, m].reshape(shape)

    def _posterior_pass(self, c):
        """DART's filter_assim with inflate_only: forward operators on the inflated posterior, then the
        serial loop over it, updating only the posterior inflation"""
        if c.state.info.scalars:
            raise NotImplementedError("DART posterior inflation with scalar state variables")
        c.state.fields_prior = {(m, r): c.state.read_field_on_grid(c, r, m, 'current')
                                for r in c.state.rec_list[c.pid_rec] for m in c.mem_list[c.pid_mem]}
        c.state.fields_post = c.state.fields_prior
        c.state.output_state(c, 'post')
        c.obs.prepare_obs_from_state(c, 'post')
        c.obs.output_obs(c, 'post')     # the posterior obs after inflation, as in DART's obs_seq.final
        obs_prior = c.obs.obs_prior
        c.obs.obs_prior = c.obs.obs_post
        self.which = 'posterior'
        try:
            c.logger('Posterior inflation update')(self._serial_pass)(c)
        finally:
            self.which = 'prior'
            c.obs.obs_prior = obs_prior

    # ---------------------------------------------------------------- serial loop

    def _mem_list(self, c):
        """mean and sd travel through the state transposes as a two-member ensemble on pid_mem 0"""
        return {p: [0, 1] if p == 0 else [] for p in range(c.config.nproc_mem)}

    def pack(self, c, par_id, state_data) -> tuple:
        """The applied (mean, sd) at the local points, each (nloc, nfld); scalar rows 1, 0"""
        nloc, nfld = state_data['x'].size, len(state_data['field_ids'])
        lam, sd = np.ones((nloc, nfld)), np.zeros((nloc, nfld))
        if self.options[self.which]['flavor'] == 3:
            # uniform: every rank takes the value from the first record and updates the same scalar
            ms = np.load(self.path(c, c.time, self.which, 0)).reshape(2, -1)[:, 0]
            lam[:], sd[:] = ms[0], ms[1]
            return lam, sd
        flds = {}
        if c.pid_mem == 0:
            for r in c.state.rec_list[c.pid_rec]:
                ms = np.load(self.path(c, c.time, self.which, r))
                flds[0, r], flds[1, r] = ms[0], ms[1]
        self.state = c.state.transpose_to_ensemble_complete(c, flds, self._mem_list(c))
        for n, (r, v) in enumerate(state_data['field_ids']):
            if r != 'scalar':
                lam[:, n] = np.squeeze(self.state[0, r][par_id][v, :])
                sd[:, n] = np.squeeze(self.state[1, r][par_id][v, :])
        return lam, sd

    def unpack(self, c, par_id, state_data, lam, sd) -> None:
        """Updated (mean, sd) back to fields, saved for the next cycle"""
        if self.options[self.which]['flavor'] == 3:
            if c.pid_mem == 0 and lam.size:
                for r in c.state.rec_list[c.pid_rec]:
                    shape = np.load(self.path(c, c.time, self.which, r)).shape[1:]
                    np.save(self.path(c, c.time, self.which, r),
                            np.stack([np.full(shape, lam.flat[0]), np.full(shape, sd.flat[0])]))
            c.comm.Barrier()
            return
        for n, (r, v) in enumerate(state_data['field_ids']):
            if r != 'scalar':
                self.state[0, r][par_id][v, :] = lam[:, n]
                self.state[1, r][par_id][v, :] = sd[:, n]
        flds = c.state.transpose_to_field_complete(c, self.state, self._mem_list(c))
        del self.state
        if c.pid_mem == 0:
            for r in c.state.rec_list[c.pid_rec]:
                np.save(self.path(c, c.time, self.which, r), np.stack([flds[0, r], flds[1, r]]))

    def update_local(self, lam, sd, lam_applied, X, obs_prior, ind, h_dist, v_dist, t_dist, obs_p,
                     h_local_func, v_local_func, t_local_func, correlation_local_func, impact_on_variable) -> None:
        """
        DART update_{varying,single}_state_space_inflation for one obs, before it updates the state.
        Varying: at the candidate points ind, gamma = localization factor x |correlation of X with
        obs_prior| (regression space, probit for QCEF). Uniform (flavor 3): gamma = 1, one value.
        obs_p['orig_mean'], obs_p['orig_var']: the obs prior before any obs of this pass, as DART keeps
        """
        o = self.options[self.which]
        args = (obs_p['orig_mean'], obs_p['orig_var'], obs_p['obs'], obs_p['err_std']**2, obs_prior.size,
                o, self.which == 'posterior')
        if o['flavor'] == 3:
            if lam.size:
                m, s = update_state_space_inflation(lam.flat[:1], sd.flat[:1], lam_applied.flat[:1], np.ones(1), *args)
                lam[:], sd[:] = m[0], s[0]
            return
        if correlation_local_func is not None:
            raise NotImplementedError("DART inflation with correlation-based localization")
        h_lf = h_local_func(h_dist, obs_p['hroi'])
        near = np.where(h_lf > 0)[0]
        if near.size == 0:
            return
        lf = (h_lf[near][None, :] * v_local_func(v_dist[:, near], obs_p['vroi'])
              * (t_local_func(t_dist, obs_p['troi']) * impact_on_variable)[:, None]).T     # (nnear, nfld)
        idx = ind[near]
        xs = X[idx]
        ya = obs_prior - obs_prior.mean()
        cov = ((xs - xs.mean(-1, keepdims=True)) * ya).sum(-1) / (obs_prior.size - 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            correl = np.nan_to_num(cov / np.sqrt(xs.var(-1, ddof=1) * obs_prior.var(ddof=1)))
        lam[idx], sd[idx] = update_state_space_inflation(lam[idx], sd[idx], lam_applied[idx], lf * np.abs(correl), *args)


# -------------------------------------------------------------------- DART's routines, elementwise

def update_state_space_inflation(lam, sd, base, gamma, orig_mean, orig_var, obs, obs_var, nens, o, inflate_only):
    """
    DART update_{varying,single}_state_space_inflation and update_inflation: the obs prior variance
    deflated by the applied inflation (base), the obs's own impact removed in the posterior pass
    (inflate_only), bayes_cov_inflate, then the bounds. Returns the new (mean, sd).
    """
    lam, sd, base, gamma = (np.asarray(a, dtype=np.float64) for a in (lam, sd, base, gamma))
    act = (lam > 0) & (sd > 0)
    with np.errstate(all='ignore'):
        deflate = np.where(np.abs(gamma) > SMALL, orig_var / (1 + gamma * (np.sqrt(base) - 1))**2, orig_var)
        rm = inflate_only & (deflate > SMALL) & (obs_var > SMALL) & (obs_var - deflate > SMALL)
        r_var = np.where(rm, 1 / (1 / deflate - 1 / obs_var), deflate)
        r_mean = np.where(rm, r_var * (orig_mean / deflate - obs / obs_var), orig_mean)
    new, new_sd = bayes_cov_inflate(nens, o['flavor'] == 5, r_mean, r_var, obs, obs_var, lam, sd, gamma,
                                    o['sd_lower_bound'], o['sd_max_change'])
    new = np.clip(new, o['lower_bound'], o['upper_bound'])
    new_sd = np.maximum(new_sd, o['sd_lower_bound'])
    return np.where(act, new, lam), np.where(act, new_sd, sd)


def bayes_cov_inflate(nens, enhanced, x_p, sigma_p_2, y_o, sigma_o_2, lam, lam_sd, gamma, sd_lower_bound, sd_max_change):
    """DART bayes_cov_inflate, elementwise: AND2009 (linear_bayes) or GHA2017 (enhanced), with the sd update"""
    shape = np.broadcast(x_p, sigma_p_2, lam, lam_sd, gamma).shape
    x_p, sigma_p_2, lam, lam_sd, gamma = (np.broadcast_to(np.asarray(a, dtype=np.float64), shape)
                                          for a in (x_p, sigma_p_2, lam, lam_sd, gamma))
    g = gamma > 0
    dist_2 = (y_o - x_p)**2
    at_bound = np.abs(lam_sd - sd_lower_bound) <= TINY
    with np.errstate(all='ignore'):
        if not enhanced:
            new = linear_bayes(dist_2, sigma_p_2, sigma_o_2, lam, lam_sd**2, gamma)
            d_max = compute_new_density(dist_2, sigma_p_2, sigma_o_2, lam, lam_sd, gamma, new)
            d_1 = compute_new_density(dist_2, sigma_p_2, sigma_o_2, lam, lam_sd, gamma, new + lam_sd)
            ratio = d_1 / d_max
            sd = np.sqrt(-1.0 * lam_sd**2 / (2.0 * np.log(ratio)))
            keep = at_bound | (np.abs(d_max) <= TINY) | (np.abs(d_1) <= TINY) | (ratio > 0.99) | (sd > lam_sd)
        else:
            rate = change_GA_IG(lam, lam_sd**2)
            new = enh_linear_bayes(dist_2, sigma_p_2, sigma_o_2, lam, gamma, nens, rate)
            shape_old = rate / lam - 1.0
            d_1 = enh_compute_new_density(dist_2, nens, sigma_p_2, sigma_o_2, shape_old, rate, gamma, new + lam_sd)
            d_2 = enh_compute_new_density(dist_2, nens, sigma_p_2, sigma_o_2, shape_old, rate, gamma, new)
            omega = np.log(new) / new + 1.0 / new - np.log(new + lam_sd) / new - 1.0 / (new + lam_sd)
            rate_new = np.log(d_1 / d_2) / omega
            shape_new = rate_new / new - 1.0
            sd = np.sqrt(rate_new**2 / ((shape_new - 1.0)**2 * (shape_new - 2.0)))
            keep = (at_bound | (shape_old <= 2.0) | (np.abs(d_1) <= TINY) | (np.abs(d_2) <= TINY)
                    | np.isnan(d_1) | np.isnan(d_2) | (shape_new <= 2.0) | (sd > sd_max_change * lam_sd) | np.isnan(sd))
    return np.where(g, new, lam), np.where(g & ~keep, sd, lam_sd)


def compute_new_density(dist_2, sigma_p_2, sigma_o_2, lam_mean, lam_sd, gamma, lam):
    exponent_prior = (lam - lam_mean)**2 / (-2.0 * lam_sd**2)
    theta_2 = (1.0 + gamma * (np.sqrt(lam) - 1.0))**2 * sigma_p_2 + sigma_o_2
    theta = np.sqrt(theta_2)
    return np.exp(dist_2 / (-2.0 * theta_2) + exponent_prior) / (2.0 * np.pi * lam_sd * theta)


def enh_compute_new_density(dist_2, nens, sigma_p_2, sigma_o_2, alpha, beta, gamma, lam):
    fac1 = (1.0 + gamma * (np.sqrt(lam) - 1.0))**2
    fac2 = np.where(fac1 < 1.0 / nens, 0.0, -1.0 / nens)
    theta = np.sqrt((fac1 + fac2) * sigma_p_2 + sigma_o_2)
    return (beta**alpha / gamma_func(alpha) * lam**(-alpha - 1.0) / (np.sqrt(2.0 * np.pi) * theta)
            * np.exp(-0.5 * dist_2 / theta**2 - beta / lam))


def solve_quadratic(a, b, c):
    """DART solve_quadratic, scaled: (r1, r2), r1 the root of larger magnitude"""
    scaling = np.maximum(np.maximum(np.abs(a), np.abs(b)), np.abs(c))
    a, b, c = a / scaling, b / scaling, c / scaling
    disc = np.sqrt(b**2 - 4.0 * a * c)
    r1 = np.where(b > 0.0, (-b - disc) / (2 * a), (-b + disc) / (2 * a))
    return r1, (c / a) / r1


def linear_bayes(dist_2, sigma_p_2, sigma_o_2, lam, lam_sd_2, gamma):
    """DART linear_bayes (Anderson 2009), elementwise"""
    with np.errstate(all='ignore'):
        theta_2 = (1.0 + gamma * (np.sqrt(lam) - 1.0))**2 * sigma_p_2 + sigma_o_2
        theta = np.sqrt(theta_2)
        like = (1.0 / (np.sqrt(2.0 * np.pi) * theta)) * np.exp(dist_2 / (-2.0 * theta_2))
        dtheta = 0.5 * sigma_p_2 * gamma * (1.0 - gamma + gamma * np.sqrt(lam)) / (theta * np.sqrt(lam))
        like_prime = (like * dtheta / theta) * (dist_2 / theta_2 - 1.0)
        ok = (like > 0.0) & (like_prime != 0.0)
        lp = np.where(ok, like_prime, 1.0)
        plus, minus = solve_quadratic(np.ones_like(lam), like / lp - 2.0 * lam, lam**2 - lam_sd_2 - like * lam / lp)
        new = np.where(np.abs(minus - lam) < np.abs(plus - lam), minus, plus)
    return np.where(ok, new, lam)


def enh_linear_bayes(dist_2, sigma_p_2, sigma_o_2, lam, gamma, nens, beta):
    """DART enh_linear_bayes (El Gharamti 2018), elementwise"""
    with np.errstate(all='ignore'):
        fac1 = (1.0 + gamma * (np.sqrt(lam) - 1.0))**2
        fac2 = np.where(fac1 < 1.0 / nens, 0.0, -1.0 / nens)
        theta_2 = (fac1 + fac2) * sigma_p_2 + sigma_o_2
        theta = np.sqrt(theta_2)
        like = np.exp(-0.5 * dist_2 / theta_2) / (np.sqrt(2.0 * np.pi) * theta)
        deriv = 0.5 * sigma_p_2 * gamma * (1.0 - gamma + gamma * np.sqrt(lam)) / (theta * np.sqrt(lam))
        like_prime = like * deriv * (dist_2 / theta_2 - 1.0) / theta
        ok = (like > 0.0) & (like_prime != 0.0) & (np.abs(like) > TINY) & (np.abs(like_prime) > TINY)
        ratio = like / np.where(ok, like_prime, 1.0)
        plus, minus = solve_quadratic(1.0 - lam / beta, ratio - 2.0 * lam, lam**2 - ratio * lam)
        new = np.where(np.abs(minus - lam) < np.abs(plus - lam), minus, plus)
        new = np.where((new <= 0.0) | np.isnan(new), lam, new)
    return np.where(ok, new, lam)


def change_GA_IG(mode, var):
    """DART change_GA_IG: rate of the inverse gamma with this mode and variance"""
    with np.errstate(all='ignore'):
        v2, v3 = var**2, var**3
        m = [None] + [mode**i for i in range(1, 10)]
        AA = m[4] * np.sqrt((v2 + 47.0 * var * m[2] + 3.0 * m[4]) / v3)
        BB = 75.0 * v2 * m[5]
        CC = 21.0 * var * m[7]
        DD = v3 * m[3]
        EE = (CC + BB + DD + m[9] + 6.0 * np.sqrt(3.0) * AA * v3) / v3
        return ((7.0 * var * mode + m[3]) / (3.0 * var) + EE**(1.0 / 3.0) / 3.0
                + m[2] * (v2 + 14.0 * var * m[2] + m[4]) / (3.0 * v2 * EE**(1.0 / 3.0)))
