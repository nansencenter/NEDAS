import os
from typing import Literal
import numpy as np
from NEDAS.core.inflation import Inflation

class MultiplicativeInflation(Inflation):
    def __init__(self, *args, post_infl_formula: Literal['omaamb', 'omb2_amb2']='omaamb', max_coef: float=2.0,
                 damping: float=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        # adaptive prior inflation: the previous cycle's variance factor is damped toward 1 before
        # it is applied, lam = 1 + damping*(lam - 1), as DART's inf_damping (1.0: no damping)
        self.damping = damping
        self.coef_initial = self.coef  # first-cycle value; load_prior_coef() stays idempotent
        # which Desroziers-derived estimator to use for the posterior-inflation ratio:
        # 'omaamb' (default): ratio = <(a-b)(o-a)>/vara -- matches Ying (2019)'s exact formula
        #   (qgmodel_enkf/filter.py, commit f2e1be2): infl=sqrt(max(1,sum(amb*oma)/sum(vara)))
        # 'omb2_amb2': ratio = (omb2-varo-amb2)/vara -- an alternative Desroziers estimator,
        #   obtained by assuming o-a is uncorrelated with a-b; not the formula that produced
        #   the paper's published numbers, but kept available for comparison/testing.
        self.post_infl_formula = post_infl_formula
        # per-cycle ceiling on the adaptive posterior coefficient (default 2.0, unchanged from
        # before this option existed) -- exposed as a config knob (2026-07-26) since the 2x
        # per-cycle cap does not bound CUMULATIVE growth across many cycles: a noisier obs-space
        # diagnostic (e.g. a weaker/less-conditioned single-scale analysis under a sparse obs
        # network) can repeatedly hit close to 2x and compound over dozens of cycles until the
        # ensemble's own physical fields go unstable, even though no single cycle exceeds the cap.
        self.max_coef = max_coef

    def adaptive_prior_inflation(self, c):
        """Estimate the NEXT cycle's prior coef, lagged as DART's adaptive prior inflation (Anderson 2009):
        called after the obs priors are computed from the already-inflated prior, so the Desroziers
        (2005) variance factor of the uninflated prior is coef_applied**2 * (omb2 - varo) / varb.
        Clipped to [1, max_coef] and stored for load_prior_coef() at the next cycle (NEDAS#33)."""
        c.debug_message = "adaptive prior inflation"
        self.load_prior_coef(c)  # the coef applied this cycle (this instance may be rebuilt since)
        stats = self.obs_space_stats(c)
        if stats['total_nobs'] < 3 or stats['varb'] <= 0:
            if c.debug:
                c.log_event("insufficient obs statistics, keeping the applied prior coef", flag='warning')
            coef = self.coef
        else:
            varb = stats['varb'] / stats['total_nobs']
            varo = stats['varo'] / stats['total_nobs']
            omb2 = stats['omb2'] / stats['total_nobs']
            lam = self.coef**2 * max(0.0, omb2 - varo) / varb
            coef = float(min(self.max_coef, max(1.0, np.sqrt(lam))))
            c.message = f"varb = {varb}, varo={varo}; omb2 = {omb2}; applied coef = {self.coef}; next coef = {coef}"
        self.save_prior_coef(c, coef)
        return coef

    def _prior_coef_file(self, c, time):
        return os.path.join(c.fs.analysis_dir(time, c.iter), 'prior_inflation_coef.npy')

    def save_prior_coef(self, c, coef):
        """Keep the estimate in the context (same process) and, offline, in analysis_dir (restarts)"""
        if not isinstance(getattr(c, '_prior_inflation_coef', None), dict):
            c._prior_inflation_coef = {}
        c._prior_inflation_coef[c.time, c.iter] = coef
        if c.config.io_mode == 'offline' and c.pid == 0:
            np.save(self._prior_coef_file(c, c.time), coef)

    def load_prior_coef(self, c):
        """Coef to apply this cycle (adaptive only): the previous cycle's estimate, or the configured
        coef at the first cycle, damped toward 1 in variance as DART does every cycle"""
        if not self.adaptive:
            return
        coef = self.coef_initial
        if c.time > c.config.time_start:
            store = getattr(c, '_prior_inflation_coef', None)
            if isinstance(store, dict) and (c.prev_time, c.iter) in store:
                coef = store[c.prev_time, c.iter]
            elif c.config.io_mode == 'offline' and os.path.exists(self._prior_coef_file(c, c.prev_time)):
                coef = float(np.load(self._prior_coef_file(c, c.prev_time)))
        self.coef = float(np.sqrt(max(0.0, 1.0 + self.damping * (coef**2 - 1.0))))
        c.message = f"prior inflation coef = {self.coef}"

    def adaptive_post_inflation(self, c):
        """compute posterior inflate coef by obs-space statistics (Desroziers et al. 2005) """
        c.debug_message = "adaptive posterior inflation"
        stats = self.obs_space_stats(c)
        if stats['total_nobs'] < 3:
            if c.debug:
                c.log_event(f"insufficient nobs to establish statistics, setting inflate_coef=1", flag='warning')
            self.coef = 1.
            c.message = "nobs too small, setting coef=1."
            return
        if stats['vara'] == 0:
            if c.debug:
                c.log_event(f"vara=0 detected, skipping with coef=1 (no inflation)", flag='warning')
            self.coef = 1.
            c.message = "vara=0 detected, setting coef=1."
            return
        varb = stats['varb'] / stats['total_nobs']
        vara = stats['vara'] / stats['total_nobs']
        varo = stats['varo'] / stats['total_nobs']
        omb2 = stats['omb2'] / stats['total_nobs']
        omaamb = stats['omaamb'] / stats['total_nobs']
        amb2 = stats['amb2'] / stats['total_nobs']
        if c.debug:
            c.log_event(f"varb = {varb}, vara = {vara}, varo={varo}; omb2 = {omb2}, omaamb = {omaamb}, amb2={amb2}", flag='stats')
        if self.post_infl_formula == 'omaamb':
            ratio = omaamb/vara
        elif self.post_infl_formula == 'omb2_amb2':
            ratio = (omb2-varo-amb2)/vara
        else:
            raise ValueError(f"Unknown post_infl_formula '{self.post_infl_formula}', should be 'omaamb' or 'omb2_amb2'")
        # clip to [1, max_coef]: never deflate (ratio<1 would give coef<1), and cap runaway
        # inflation at max_coef (default 2x, see __init__ docstring)
        self.coef = min(self.max_coef, np.sqrt(max(1.0, ratio)))
        c.message = f"varb = {varb}, vara = {vara}, varo={varo}; ratio={ratio}; coef = {self.coef}"

    def apply_inflation(self, c, flag):
        if flag not in ['prior', 'post']:
            raise ValueError(f"Unknown flag {flag}, should be prior or post")
        fields = getattr(c.state, f"fields_{flag}")

        # pid_show is temporarily redirected to whichever rank actually holds data
        # for this call (the mean field may not live on rank 0); it must be restored
        # afterward, otherwise every subsequent logger call for the rest of the run
        # is silently gated to this other rank instead of the usual rank 0, producing
        # garbled-looking (mislabeled/out-of-order) progress output downstream.
        original_pid_show = c.pid_show
        pid_mem_show = [p for p,lst in c.mem_list.items() if len(lst)>0][0]
        pid_rec_show = [p for p,lst in c.state.rec_list.items() if len(lst)>0][0]
        c.pid_show = pid_rec_show * c.config.nproc_mem + pid_mem_show

        try:
            c.debug_message = f'inflating {flag} ensemble with multiplicative coef={self.coef}'

            # process the fields, each processor goes through its own subset of
            # mem_id,rec_id simultaneously
            nm = len(c.mem_list[c.pid_mem])
            nr = len(c.state.rec_list[c.pid_rec])
            c.total_tasks = nm * nr
            for r, rec_id in enumerate(c.state.rec_list[c.pid_rec]):

                # read the mean field with rec_id
                #c.io.read_field()
                fields_mean = c.io.read_field(c, f"{flag}_mean", rec_id, mem_id=0)
                for m, mem_id in enumerate(c.mem_list[c.pid_mem]):
                    c.debug_message = f"inflating mem{mem_id+1:03}"
                    c.current_task = m*nr+r
                    c.message = f"completed {c.current_task}/{c.total_tasks} fields."

                    # inflate the ensemble perturbations by coef
                    fields[mem_id, rec_id] = self.coef*(fields[mem_id, rec_id] - fields_mean) + fields_mean

            c.comm.Barrier()
        finally:
            c.pid_show = original_pid_show

    def apply_inflation_once(self, c, flag):
        """Once-outside-the-outer-loop application, on the true full-resolution state via the
        model's 'current' tag (see Inflation.apply_inflation_once's own docstring). For
        flag='prior' this runs before the outer loop, when 'current' still holds the
        unmodified forecast -- so mean+coef*(fld-mean) around 'current's own mean is already
        the correct prior-inflation formula, same as the per-iteration case just timed
        differently. For flag='post' this runs after the outer loop, when 'current' holds the
        fully recombined analysis -- matches the original Ying (2019) domain-wide posterior
        inflation design (previously implemented ad hoc as Inflation.final_post_inflation();
        replaced 2026-07-28 by this proper per-subclass method, called by
        schemes/filter.py::filter() for both flags now instead of just post)."""
        if flag not in ['prior', 'post']:
            raise ValueError(f"Unknown flag {flag}, should be prior or post")
        if flag == 'prior':
            # lagged: the coef estimated at the previous cycle (this cycle's estimate is made in
            # filter_iter once the obs priors of the inflated state exist, NEDAS#33)
            self.load_prior_coef(c)
        elif self.adaptive:
            orig_obs_prior = c.obs.obs_prior
            c.obs.obs_prior = c._cycle_obs_prior_full
            self.adaptive_post_inflation(c)
            c.obs.obs_prior = orig_obs_prior
        coef = self.coef
        c.log_event(f"{flag} inflation (once, outside outer loop, coef={coef:.4f})")

        self._init_current_file_locks(c)
        for rec_id in c.state.rec_list[c.pid_rec]:
            flds, mean_fld = self._read_current_field(c, rec_id)
            new_flds = {mem_id: mean_fld + coef * (fld - mean_fld) for mem_id, fld in flds.items()}
            self._write_current_field(c, rec_id, new_flds)
        c.comm.Barrier()
        self._cleanup_current_file_locks(c)
