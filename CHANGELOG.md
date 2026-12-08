# Changelog

All notable changes to NEDAS are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Patch releases (`x.y.Z`) are cut on demand whenever bug fixes accumulate on `develop`,
rather than on a fixed schedule, and contain fixes only — no new features. New models,
DA schemes, or other backward-compatible features land in the next minor release.

## [Unreleased]

### Added
- `inflation_def: {type: DART, prior: {...}, posterior: {...}}`: DART's state-space inflation
  (`adaptive_inflate_mod`) with the entries of DART's inflation namelist: flavors 2 (spatially
  varying, Anderson 2009), 3 (uniform) and 5 (enhanced, inverse gamma, El Gharamti 2018), with
  damping, bounds and the inflation sd update. As in DART's `filter_main`, the prior inflation
  is applied before the forward operators and updated with each obs in the serial loop; the
  posterior inflation is applied after the update and updated by a serial pass over the
  inflated posterior (`inflate_only`). QCEF inflates in probit space. Batch filters (ETKF, ...)
  update the inflation by a separate serial pass over the prior before their analysis
  (correlations from the prior ensemble rather than the progressively updated one). One
  outer-loop iteration; with the DART assimilator the entries go to DART's namelist
  (posterior inflation; prior inflation there still needs H(x) of the inflated prior)

### Fixed
- Adaptive inflation estimates (adaptive RTPS/RTPP and adaptive multiplicative) compared
  the innovations with the obs error including its tempering factor `err.infl`, so with
  ESMDA or other tempered/multiscale outer loops the ensemble always looked over-dispersed
  and the adaptive coefficient stayed 0. They now use the true obs error R (#33)
- Posterior RTPS with `once_after_outer_loop` timing relaxed the plain values of QCEF's
  bounded variables, pushing members past the bound (e.g. q < 0). Variables that the
  assimilator maps to a transformed space are now relaxed in that space, with each point's
  transform fitted to the prior ensemble as in the QCEF update. The `per_iteration` timing
  still relaxes plain values: use `once_after_outer_loop` with bounded QCEF variables (#33)
- Prior inflation with the default `per_iteration` timing was applied after the obs priors
  were computed, so H(x) did not see it, and the increment was taken from the inflated
  prior, so the inflation never reached the model state. It is now applied before the obs
  priors and kept in the increment; with one outer-loop iteration `per_iteration` and
  `once_after_outer_loop` give the same result. Adaptive prior inflation is lagged as in
  DART (Anderson 2009): each cycle applies the previous cycle's estimate, damped by the new
  `inflation_def.damping` (default 1.0, no damping; DART uses 0.9), and the next estimate is
  made from the obs priors of the inflated state, clipped to [1, `max_coef`]. Before, the
  `once_after_outer_loop` estimate read obs priors from before the cycle's obs were set up,
  and the `per_iteration` one could give NaN when omb2 < varo (#33)
- Adaptive inflation statistics were not summed across record ranks, so with
  `nproc_rec > 1` each rank could compute a different coefficient (#33)
- The DART assimilator now refuses DART's own prior inflation (`flavor != 0`): DART gets the
  obs priors NEDAS computed, so it inflated the state but not H(x). Use `inflation_def`
  prior inflation, which NEDAS applies before H(x) (#33)
- Random draws that ran in forked scheduler workers or reseeded numpy's global RNG
  identically for every task now use a per-task generator seeded by the config `seed` and
  the task keys (member, time), so results no longer depend on `nproc` or scheduling order
  and the truth and each member get disjoint streams (#32):
  - `vort2d` truth and initial ensemble are reproducible (they reseeded from system
    entropy on every call)
  - perturbations with a configured `seed` no longer give every member the same draw
  - `nextsim` (v3) perturbation seeds no longer collide across runs (`time.second + member`)
  - synthetic obs noise and the `vort3d` obs network use a local generator with the same
    seed, so their values are unchanged
  - Remaining on the global RNG (main process, reproducible): the synthetic, `vort2d`,
    `osisaf` and `cs2smos` obs networks, the PDAF `seedset` fallback and the ETKF random
    rotation
- QCEF's regression step was linear only, so for nonlinear obs operators (e.g. y = x^3,
  sqrt) the state increments followed a straight-line fit, unlike DART's QCEFF, which also
  offers rank regression (`regression_kind = 2` in `assim_tools_mod`, exploration branch;
  Anderson 2019, MWR 147, 2847). `regression_kind: RANK` now regresses the obs increments in
  rank space (scaled by the Spearman correlation, piecewise-linear back to values, slope
  extrapolation outside the ensemble), matching DART's loops to round-off and reproducing
  Anderson (2019) on Lorenz-96. Default `LINEAR` is unchanged; RANK needs distance
  localization

## [1.4.0] - 2026-11-24

### Added
- `DART` assimilator: runs DART's `filter_main` in memory, giving access to DART's
  filter kinds and QCEFF tables
- `PDAF` assimilator: PDAF's local ensemble filters (LSEIK/LETKF/LESTKF/LNETF/LKNETF)
  via pyPDAF, with vertical localization
- `QCEF` assimilator: native Python QCEFF filter, validated against DART's `filter_main`
- Hybrid covariance (`covariance_def`): a static ensemble bank blended with the
  flow-dependent ensemble in EAKF, TopazDEnKF and ETKF-OI (Wang et al. 2007)
- `bgrid_solo` model: DART's dry dynamical core with Held-Suarez forcing, offline and
  online io; example in `examples/bgrid_solo`
- Small test models from DART and DAPPER on a common `ode_model` base: `lorenz63`,
  `lorenz84`, `lorenz05`, `lorenz96_2scale`, `nine_var`, `ikeda`, `lotka_volterra`,
  `ks`; example in `examples/small_models`
- `InterpolationAssimilator`: Cressman/OI local obs-only analysis
- Obs error models: `lognormal` (multiplicative, with a floor) and `truncated_normal`
  (bounded quantities)
- Correlation-based localization options
- `loc_weight_sqrt`, matching PDAF's LETKF tapering convention in the ETKF
- RAFT learned optical flow backend for the alignment updator
- Non-Gaussianity diagnostics (skewness, excess kurtosis, negentropy) for ensemble forecasts
- DFS and SRF diagnostics from the DEnKF assimilator; IIEE sea-ice metric
- `vort3d` obs: `theta`/`q` and boundary-layer `wind_speed_b` observables, optional
  global obs layer, time-varying obs counts, core-biased radial sampling, `z_dist=exp`
- `vort3d`: adaptive dt retry on NaN blowup
- `ice_conc`/`ice_drift`/`cs2smos`: opt-in per-pixel/adaptive obs error options, default off
- `synthetic` obs: random positions take their levels from `obs_z` if given
- DIS optical flow: `variational_refine_alpha` configurable
- `stream_log` option (`Context.run_job`/`Model`) to control job-log streaming

### Changed
- Serial EAKF: point-major state layout, one `update_ensemble` kernel, in-place updates,
  and neighbor search via `grid.search_box`
- ETKF/TopazDEnKF: fields sharing a localization factor transformed in one matmul
- Batch assimilator: partitions assigned largest-first to the least loaded process
- Ensemble means cached in memory and summed only over the ranks holding members
- `OfflineIO`: `.bin` records read/written with numpy instead of `struct`
- `numba` is now a required dependency
- `vort3d`: netCDF reads sliced at the netCDF4 level instead of reading all levels
- neXtSIM model modules renamed: `nextsim.v1` -> `nextsim.v2`, `nextsim.dg` -> `nextsim.v3`

### Fixed
- Horizontal localization on `distance_type: spherical` grids: `Grid.distance` ignored
  the grid's distance type, so cartesian degrees were compared with `hroi` in meters and
  nothing was localized; the `topaz` grid is now spherical too
- `Grid1D`: the last point of a non-cyclic grid fell outside it, leaving an observation
  there with no prior
- Observations at the last level now extend half a layer beyond z
- `assimilation_std`: one std per location for vector obs; the serial assimilators visit
  vector obs components together
- `obs_*.bin` layout corruption and empty `obs_seq.npy` when `nproc_rec > 1`; unsynced
  obs layout across ranks now guarded
- Concurrent file-access bugs in topaz5 cycling
- Scalar state params persist across offline subprocesses
- `Comm`: PMIx launches detected, launcher/MPI size mismatch fails loudly
- ETKF: auto transform solver switches to `eigen` at `nlobs > nens`
- Optional `cv2` import broke the test suite where opencv is absent
- `lorenz96`: per-member seed for the initial ensemble
- `build_bgrid_solo.sh` works with a fresh DART checkout and no longer builds into it
- `test_file_system.py` no longer creates a stray `test/` dir at repo root
- numba warning now includes the actual `ImportError` message
- readthedocs shows the latest release version

## [1.3.2] - 2026-08-17

### Fixed
- ETKF: `transform_solver` now auto-picks `eigen` over `svd` at high nlobs,
  avoiding O(nlobs^3) cost (up to 116x slower at scale)
- Step timer now barrier-bracketed for accurate per-step MPI timing
- `nc_open`: retry with backoff on transient HDF errors under concurrent reads
- Replaced MPI RMA file locking (failed at nproc=1024 on Cray MPICH+OFI)
  with a point-to-point handoff chain
- Multi-node MPI fixes at `nproc_mem<nproc` scale: `nproc_mem` default,
  `z_coords_from` lookup, sorted file-lock iteration order
- `Scheme`: allow `cycling=False` with `run_forecast=True`
- `topaz5model`: stopped `restart2nc`/`run.log` output from flooding
  `nedas-run`'s stdout
- `topaz5model`/`nextsimdg_model`: ensure output dir exists before `np.save`
- `alignment_updator`: retain `align_debug` output in the analysis iter dir
- Pylance/pyright type-checking cleanup across several modules; includes an
  `nx`/`ny` swap bug fix in `vort3d_obs.vortex_position`'s fallback

## [1.3.1] - 2026-08-06

### Fixed
- `BatchAssimilator` localization prefilter: L1 (Manhattan) distance check for the
  `hroi` obs filter now scaled by √2, making the prefilter disk a correct superset
  of the true L2 Gaspari-Cohn support — fixes hard diamond-shaped edges in the
  analysis from obs incorrectly excluded along diagonal directions
- `cs2smos_obs`: netCDF4 fill-value leak — `_FillValue` sentinel was read as a
  literal observation for every no-data pixel (~90% of one test-case grid),
  silently folding the sentinel value into the analysis; now uses `filled(nan)`
  with an explicit finite-validity check before the obs sequence
- `topaz5model`: `hice_impact` (renamed to `seaice_thick_obs_impact`) is now wired
  through `postprocess()` into the external `fixhycom` binary call, which
  previously hardcoded a literal 0 for that argument — the SIT analysis increment
  was computed by the EnKF but never redistributed into the restart's per-category
  ice volume regardless of the configured value. Default remains 0 (no behavior
  change unless explicitly raised)
- `TopazDEnKF`: align with Fortran reference `enkf-topaz` (develop @ 0f4c74b):
  - `rfactor1` parameter added: global obs error inflation factor matching
    Fortran's `RFACTOR1` (applied before local analysis)
  - `kfactor` moved from inside `ensemble_transform_weights()` to a one-time
    adjustment in `local_analysis()` before the field loop, matching Fortran's
    `obs_QC()` flow (applied once, not re-computed per field)
  - `nlobs_max` default changed from 2848 to 0 (no limit), matching Fortran's
    default (`nlobs = 0` → use all obs within localization radius)
  - (Inflation formula verified: Fortran's `infl`-based matrix `IM` produces
    standard multiplicative inflation, *not* relaxation-to-prior — no change
    required on the NEDAS side)
- `Vort3DObs.__init__` `KeyError` when the `vort3d` model is not registered in the
  context (hit by the generic dataset smoke test)
- Sphinx `release`/`version` now derived from `NEDAS.__version__` instead of being
  hardcoded in `docs/conf.py`
- `topaz5model.postprocess`: `fixhycom` iced input now links to the posterior state,
  not the background
- `alignment_updator`: target level `k` is now configurable; added `vector_image`
  option for vector-to-scalar conversion
- Adaptive posterior inflation for multiscale (`once_after_outer_loop` timing):
  configurable `max_coef` cap, and a file-lock re-initialization bug fix
- `qg/python`: bottom/top Ekman drag now uses time-lagged `psi_o` (matching Fortran
  `qg_driver.f90::Get_rhs`) instead of current `psi`; multi-layer spectral initial
  condition now matches the Fortran model's modal-to-layer projection, so results
  reproduce the Fortran version closely
- `ice_drift` obs operator: `iced`/`seaice_velocity` restart lookup now rounds the
  obs valid time to the start of day before the `iced` attempt, matching the
  day-level tolerance `iceh` already had; previously the exact-hour requirement
  for `iced_variables` could never be met (restarts are only ever written at hour
  0), so the lookup silently fell through to the `iceh` fallback, which also fails
  for a cycle prior state before any forecast has run
- `vort3d` obs: fixed cyclic-boundary wrap bias in `vortex_position` centroid
  (tracks no longer pin at the domain wrap point)
- `vort3d` obs: `vortex_position` search window now respects `grid.cyclic_dim`
  per axis (wrap vs. reflect-pad), generalizing the wrap/wall fixes above
- `vort3d` obs: proximity-taper the vorticity centroid toward the anchored
  vortex, so tracks stop jumping to unrelated blobs or pinning at walls
- Seeded obs network/noise RNG by cycle time (and `obs_rec_id`) so synthetic
  obs are reproducible across schemes at a given cycle
- Separated obs error inflation (tempering) from obs generation noise, so
  inflating R for tempering no longer corrupts the generated obs values
- Moved `character_length` into `scale_bandpass`'s own `transform_def` scope;
  iterations without scale decomposition no longer assume it exists
- `vort3d`: extended NaN detection to all prognostic fields (previously only
  `u`/`pstar`) and clip qsat iterates inside the loop, not just after

## [1.3.0] - 2026-07-23

### Added
- `vort3d` model: minimal 3D tropical cyclone model (Zhu, Smith & Ulrich 2001), with
  configurable vertical levels, vortex position/intensity/size, steering flow, f0,
  Betts-Miller closure, and boundary-layer thermodynamic ensemble spread
- `qg/python`: pure-Python QG model backend
- `lorenz96/tracer_advection`: tracer advection extension for the Lorenz-96 model
- `QCEF` assimilator module
- `alignment_updator`: multiscale alignment update scheme
- Simultaneous state-parameter estimation (SSPE)
- Inflation timing option for once-after-outer-loop application
- One-time perturbation support
- Ensemble verification metrics (`diag/metrics/spectral.py`)
- TOPAZ5 archm variables write-back
- DIS/Farneback optical flow: tunable parameters, `local_weight` self-normalizing
  smoothness-weight alternative

### Changed
- **Breaking:** `impact_on_state` renamed to `impact_on_variable` in configs, docs,
  and tests (extended to obs variables); old key silently no-ops rather than erroring
- Per-iteration parameters (`hroi`, `err.std`, updator/assimilator/inflation/transform_def)
  redesigned as explicit `iterN` dicts
- Synthetic obs (network + noise draw) now cached once per analysis cycle instead of
  per outer-loop iteration
- Deferred `xarray`/`scipy`/`matplotlib` imports to avoid slow I/O-bound loading

### Fixed
- `Context.logger()` not restoring `pid_show` around wrapped calls
- `Progress.update()` `ZeroDivisionError` when a rank has zero assigned tasks
- `MultiplicativeInflation.apply_inflation` not restoring `c.pid_show`
- `Vort2DModel`/`Lorenz96Model` memory dict shared across all instances (class-level
  mutable default)
- ETKF `apply_ensemble_transform` renormalizes weight columns instead of aborting
- `obs.py` `state_to_obs` ignoring tag for custom obs_operator
- `AlignmentPreconditioner.warp()` unit mismatch (meters vs. grid-index)
- `obs_prior` output in npy files
- `obs_post` recomputation restricted to batch assimilators, now applies to serial too
- Alignment updator re-warping already-finalized scales instead of freezing them
- Adaptive posterior inflation formula corrected to match Ying (2019) exactly
- DIS/Farneback shared-range uint8 normalization; Horn-Schunck weight now derived
  per-call from alpha_squared
- `filter.prepare_init_ensemble` bug
- Typing errors
- `H(X)` using scale-decomposed field instead of full state in multiscale DA
- `taper_boundary` not available by default
- `Model` missing `params` annotation; `nextsim` `write_param` renamed param->value
- Slurm submitter: `file_pointer` init moved before job-array branch
- Diag plot module crashes and design issues
- `rec.nobs` not synced to all MPI ranks after `prepare_obs` broadcast
- `impact_on_state` cross-variable localization not implemented in EAKF
- Offline scheduler `nworker` calculation on HPC mode (#19)
- Removed unused TensorFlow dependency; PyTorch only for ML (#22)
- Per-variable `dt` time loop in perturb step; MPI-safe file-lock init (#24)
- `@njit` removed from KDE dict/lambda functions; QCEF tests unskipped
- Explicit cycling config to fix `restart_dir` logic for offline DA
- MPI ranks agreeing on `obs_post` availability before allreduce (inflation)
- Lorenz-96 bug fix
- `prepare_init_ensemble`/`ensemble_forecast` now use the full `nproc` budget

### Removed
- Preconditioner (reverted)

## [1.2.0] - 2026-04-22

### Added
- New `core` module consolidating the `Model`, `Dataset`, and `Scheme` base classes
  (previously scattered across submodules), including a dedicated `Context` class
  to hold runtime-living objects (previously done by `Config`)
- `IOBackend` classes implementing both online and offline I/O modes; online mode
  adds a memory save/load mechanism and is supported by the `lorenz96` and `vort2d`
  (native Python) models
- Generalized `Grid` class hierarchy (`Grid1D`, `RegularGrid`, `IrregularGrid`)
- `Progress` class for runtime logging: interactive on/off modes, terminal-size
  detection, Jupyter notebook support
- AMSR2 dataset: SIC retrieval and obs_operator
- CS2SMOS sea-ice thickness dataset
- New synthetic-obs subclass with prescribed `obs_x`/`obs_y`/`obs_z` support, and
  `save_obs` to keep a copy of `obs_seq` in `dataset.memory`
- `filter` and `forecast` (forecast-only) analysis schemes
- TOPAZ5: `write_var` for `iceh` variables, `tcwv`/`tclw` made operational in
  preprocessing, updated namelist and `iage` variable, brightness-temperature (Tb)
  assimilation support, conc reading from either `iced` or `iceh` files
- Automatic package versioning from git tags (setuptools_scm)
- Call-stack management, throttled `Progress.update()`, persistent logger
  parameters, and memory dump-to-file in the runtime logger

### Changed
- `assim_tools`, perturbation, and scheme base classes substantially refactored
- `qg` model renamed to `qg.fortran` to make room for future backends
- Config key `analysis_scheme` renamed to `scheme`; empty `model`/`dataset` config
  entries are now allowed; config objects can be kept read-only
- `model.variables` changed to `dict[str, VarDesc]`
- Type hints made backward-compatible with Python 3.9

### Fixed
- Divide-by-zero in `gaspari_cohn`
- `obs_prior` NaN values not filtered out in the batch assimilator
- Parallel finalization safety issues; nproc/nproc_util ambiguity resolved
- AMSR2 channel-order bug; OSISAF `ice_drift` grid definition and time-window
  mismatch; OSISAF `ice_conc` filename time-string bug
- Random perturbation multiscale bug
- `pandas`/`xarray` made required dependencies (fixed missing-dependency crashes)
- GridType checks; job submitter fixes for SLURM/OAR/gricad, including kill-signal
  handling and clearer error messages
- Large batch of pylint and typing cleanups across the codebase

## [1.1.0] - 2025-06-24

An interim `1.0.1` milestone (workflow rewritten in Python, never separately
tagged) landed between `1.0-beta` and this release — folded in below.

### Added
- `assim_tools` refactored into composable component classes:
  **Assimilators** (ETKF, TopazDEnKF, EAKF), **Updators** (Additive, Alignment),
  and transform functions (null, scale_bandpass)
- New models: `lorenz96`, `nextsim/v1`, `nextsim/dg`, `noresm`, `qg` (+ emulator),
  `topaz/v4`, `topaz/v5`, `vort2d`, `wrf`
- New datasets: `era5`, `argo` (ifremer), `rgps`, `osisaf` (ice_conc, ice_drift),
  `qg`, `lorenz96`, `vort2d`
- Adaptive inflation algorithms
- readthedocs documentation site
- QG-model benchmark example comparing filter/DA algorithm performance
- Published to PyPI

### Changed
- Configuration is now fully YAML-file-based; no more Linux environment variables
- Models are now `Model` classes with user-provided methods (`read_var`, etc.)
  instead of shell-script modules
- Ensemble forecast runs in either batch mode or via a job scheduler
- Workflow control moved to Python (`scripts/run_exp.py` as top-level entry point,
  with `assimilate.py` and `ensemble_forecast.py` as the two main steps)

## [1.0-beta] - 2024-01-17

Initial public beta release.

### Added
- Bash-script-driven workflow control, with model code run via
  `model/<model>/module_forecast.sh`
- Parallel DA step via `scripts/run_assim.py`
- Configuration via environment variables defined in `config/*`
- Demo cases for the `vort2d` and `qg` models; a `qg` benchmark for comparing DA
  algorithm efficiency

[Unreleased]: https://github.com/nansencenter/NEDAS/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/nansencenter/NEDAS/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/nansencenter/NEDAS/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/nansencenter/NEDAS/compare/v1.0-beta...v1.1.0
[1.0-beta]: https://github.com/nansencenter/NEDAS/releases/tag/v1.0-beta
