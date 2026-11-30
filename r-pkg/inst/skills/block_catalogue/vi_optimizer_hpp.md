## vi_optimizer.hpp (helper utilities, NOT a block)

Header-only implementation of Welandawe et al. 2022 RAABBVI. Exposes:

- `vi_optimizer::raabbvi_config` -- POD struct with `gamma_0` (initial
  learning rate, default 0.1), `rho` (geometric decay between epochs,
  default 0.5), `tau` (SKL termination threshold, default 0.1),
  `inner_iter_per_epoch` (fixed steps per gamma-epoch, default 200),
  `eps_stab` (Adam stabilizer, default 1e-8), `max_epochs`
  (cap on outer loops, default 50), `S_khat` (samples for terminal
  k-hat computation, default 1000).
- `vi_optimizer::avgAdam_step(...)` (avgAdam + Polyak-Ruppert iterate
  averaging) and `vi_optimizer::skl_terminate(...)` (RSKL termination:
  RSKL = SKL(lambda-bar_k, lambda-bar_{k-1}) / SKL(lambda-bar_k,
  lambda-bar_0) < tau); v1 runs fixed-length gamma epochs of
  `inner_iter_per_epoch` steps (R-hat epoch detection and the RI
  factor are v2).
- `vi_optimizer::psis_khat(log_weights) -> double` -- Pareto-smoothed
  importance-sampling k-hat computation; used by VI blocks at SKL
  termination and by the PSIS / Pareto-k diagnostic in `vi_block.hpp`
  for Layer-3 R2-VI.

Users do not call these directly; configure
via the VI block's `cfg.optimizer` field.

See `system_design.md Sec.18.7` for full algorithm details.
