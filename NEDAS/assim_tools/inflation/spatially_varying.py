"""
Spatially varying adaptive prior inflation (Anderson 2009; DART inf_flavor 2).

Each state variable carries an inflation value lambda (of the variance) from cycle to cycle. Before
the forward operators of a cycle, lambda is damped toward 1 and the prior is inflated around its
mean by sqrt(lambda); the serial loop then updates lambda with every obs (DART
update_varying_state_space_inflation / linear_bayes), from the obs-state correlation of the
regressed ensembles (probit space for QCEF) and the localization factor, and saves it for the next
cycle. The inflation sd is held fixed (DART's AND2009 with sd_lower_bound = sd_initial).

config: inflation_def: {type: 'prior,spatially_varying', initial: 1.0, sd: 0.6, damping: 0.9,
                        lower_bound: 1.0, upper_bound: 1000000.0}   (DART's defaults)
Serial assimilators only, one outer-loop iteration. Fields go to analysis_dir/inflation/.
"""
import os
import numpy as np
from NEDAS.core.inflation import Inflation


class SpatiallyVaryingInflation(Inflation):
    spatially_varying = True     # SerialAssimilator updates lambda in its loop

    def __init__(self, coef=1.0, adaptive=True, prior=True, post=False, timing='once_after_outer_loop',
                 initial=1.0, sd=0.6, damping=0.9, lower_bound=1.0, upper_bound=1000000.0):
        if post or not prior:
            raise NotImplementedError("spatially_varying inflation is prior only: type 'prior,spatially_varying'")
        # once, before the outer loop: the forward operators then see the inflated prior, as in DART
        super().__init__(coef, True, True, False, 'once_after_outer_loop')
        self.initial, self.sd, self.damping = initial, sd, damping
        self.lower_bound, self.upper_bound = lower_bound, upper_bound

    def path(self, c, time, name) -> str:
        return os.path.join(c.fs.analysis_dir(time), 'inflation', f'{name}.npy')

    def adaptive_prior_inflation(self, c):
        """lambda is updated in the serial loop (update_local)"""

    def adaptive_post_inflation(self, c):
        raise NotImplementedError("spatially_varying inflation is prior only")

    def apply_inflation(self, c, flag):
        raise NotImplementedError("spatially_varying inflation is applied once, before the outer loop")

    def apply_inflation_once(self, c, flag):
        """Damp the previous cycle's lambda (or the initial value), inflate 'current', keep lambda"""
        if flag != 'prior':
            raise NotImplementedError("spatially_varying inflation is prior only")
        if c.config.niter > 1:
            raise NotImplementedError("spatially_varying inflation: one outer-loop iteration only")
        c.log_event("prior inflation (spatially varying adaptive, once before the outer loop)")
        self._init_current_file_locks(c)
        for rec_id in c.state.rec_list[c.pid_rec]:
            flds, mean = self._read_current_field(c, rec_id)
            prev = self.path(c, c.prev_time, rec_id)
            if c.time > c.config.time_start and os.path.exists(prev):
                lam = np.load(prev)
            else:
                lam = np.full(mean.shape, float(self.initial))
            lam = 1 + self.damping * (lam - 1)
            s = np.sqrt(lam)
            self._write_current_field(c, rec_id, {m: mean + s * (f - mean) for m, f in flds.items()})
            if c.pid_mem == 0:
                os.makedirs(os.path.dirname(self.path(c, c.time, rec_id)), exist_ok=True)
                np.save(self.path(c, c.time, f'prior_{rec_id}'), lam)
        c.comm.Barrier()
        self._cleanup_current_file_locks(c)

    # ---------------------------------------------------------------- serial loop

    def _mem_list(self, c):
        """lambda travels through the state transposes as a one-member ensemble held by pid_mem 0"""
        return {p: [0] if p == 0 else [] for p in range(c.config.nproc_mem)}

    def pack(self, c, par_id, state_data) -> np.ndarray:
        """This cycle's applied lambda at the local points, shape (nloc, nfld); scalar rows 1"""
        flds = {}
        if c.pid_mem == 0:
            flds = {(0, r): np.load(self.path(c, c.time, f'prior_{r}')) for r in c.state.rec_list[c.pid_rec]}
        self.state = c.state.transpose_to_ensemble_complete(c, flds, self._mem_list(c))
        lam = np.ones((state_data['x'].size, len(state_data['field_ids'])))
        for n, (r, v) in enumerate(state_data['field_ids']):
            if r != 'scalar':
                lam[:, n] = np.squeeze(self.state[0, r][par_id][v, :])
        return lam

    def unpack(self, c, par_id, state_data, lam) -> None:
        """Updated lambda back to fields, saved for the next cycle"""
        for n, (r, v) in enumerate(state_data['field_ids']):
            if r != 'scalar':
                self.state[0, r][par_id][v, :] = lam[:, n]
        flds = c.state.transpose_to_field_complete(c, self.state, self._mem_list(c))
        del self.state
        if c.pid_mem == 0:
            for (_, r), fld in flds.items():
                np.save(self.path(c, c.time, r), fld)

    def update_local(self, lam, lam_applied, X, obs_prior, ind, h_dist, v_dist, t_dist, obs_p, orig_mean, orig_var,
                     h_local_func, v_local_func, t_local_func, correlation_local_func, impact_on_variable) -> None:
        """
        DART update_varying_state_space_inflation for one obs at the candidate points ind, before the
        state update: gamma = localization factor x |correlation of X with obs_prior|
        """
        if correlation_local_func is not None:
            raise NotImplementedError("spatially_varying inflation with correlation-based localization")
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
        lam[idx] = update_inflation(lam[idx], lam_applied[idx], lf * np.abs(correl), orig_mean, orig_var,
                                    obs_p['obs'], obs_p['err_std']**2, self.sd, self.lower_bound, self.upper_bound)


def update_inflation(lam, lam_applied, gamma, orig_mean, orig_var, obs, obs_var, sd, lower_bound, upper_bound):
    """
    DART update_varying_state_space_inflation (inflate_only false) and update_inflation, fixed sd:
    orig_mean, orig_var are the obs prior before any obs of this cycle (after inflation),
    lam_applied the inflation that produced it
    """
    g = gamma > 0
    if not g.any():
        return lam
    deflated = np.where(np.abs(gamma) > 1e-10, orig_var / (1 + gamma * (np.sqrt(lam_applied) - 1))**2, orig_var)
    new = linear_bayes((obs - orig_mean)**2, deflated, obs_var, lam, sd**2, gamma)
    return np.where(g, np.clip(new, lower_bound, upper_bound), lam)


def linear_bayes(dist_2, sigma_p_2, sigma_o_2, lam, lam_sd_2, gamma):
    """DART adaptive_inflate_mod linear_bayes and solve_quadratic (Anderson 2009), elementwise"""
    theta_2 = (1 + gamma * (np.sqrt(lam) - 1))**2 * sigma_p_2 + sigma_o_2
    theta = np.sqrt(theta_2)
    like = np.exp(dist_2 / (-2 * theta_2)) / (np.sqrt(2 * np.pi) * theta)
    dtheta = 0.5 * sigma_p_2 * gamma * (1 - gamma + gamma * np.sqrt(lam)) / (theta * np.sqrt(lam))
    like_prime = like * dtheta / theta * (dist_2 / theta_2 - 1)
    ok = (like > 0) & (like_prime != 0)
    lp = np.where(ok, like_prime, 1.0)
    b = like / lp - 2 * lam
    c = lam**2 - lam_sd_2 - like * lam / lp
    # ponytail: no rescaling by max(|a|,|b|,|c|) as DART does; same roots unless b or c overflow
    disc = np.sqrt(np.maximum(b**2 - 4 * c, 0))
    r1 = np.where(b > 0, (-b - disc) / 2, (-b + disc) / 2)
    r2 = np.where(r1 != 0, c / np.where(r1 != 0, r1, 1), 0.0)
    new = np.where(np.abs(r2 - lam) < np.abs(r1 - lam), r2, r1)
    return np.where(ok, new, lam)
