<!-- system_design MODULE -- data flow + wiring (extracted 2026-06-21 from system_design.md Sec.3-Sec.9).
     SINGLE LIVE SOURCE: edit HERE, not the monolith. system_design.md is now a thin index
     (Sec.N -> module).
     Cross-refs keep the "Sec.N" scheme, resolved via the system_design.md index. -->

## 3. shared_data + block_context -- mental model

`shared_data_t` is the composite's in-memory key-value store, shared
across all child blocks. It holds:
- **parameters** that blocks sample. For single-parameter blocks the
  block's `name()` IS the data key it writes (`set_current` writes to
  `data().values_[name]`). For joint blocks (`joint_nuts_block`)
  the block writes multiple sub-parameter
  keys via `current_named_outputs()`; the block's own `name()` is a
  label used by `declare_dependencies` / `declare_invalidates` only,
  not a data key.
- **data inputs** that outer MCMC may refresh via predict_at or
  set_current (keys declared via `declare_data_input(key)`);
- **derived / intermediate quantities** maintained by registered
  refreshers (e.g. `bart_target = y - X_other * beta_other`);
- **hyperparameters / constants** (e.g. `alpha_prior`, `nu`, `N`, `K`).

`block_context` is the read-only view of shared_data that
`set_context(ctx)` passes to each block per sweep. A block reads
`ctx.at(key)` to fetch whatever it needs (declared via
`declare_dependencies(block_name, {keys...})`).

**A configured `*_key` MUST be declared as a dependency.** Blocks with
optional terms (`offset_key`, `entry_time_key`, `sigma_key`, `y_key`,
`n_key`, ...) use the empty string to mean "this model has no such term".
Setting the key to a name and then leaving that name out of
`declare_dependencies` is a wiring bug, and every block that takes such a
key now THROWS on it, naming the key and the fix. Before this guard the
term was silently dropped: a covariate effect vanished from a hazard, left
truncation stopped being applied, and BART sampled a second error variance
alongside the sibling block that owned sigma -- each of them a wrong
posterior that passes every convergence check. So: whenever you set a
`*_key`, add that key to the block's `declare_dependencies` list in the
same edit.

**A key written by two blocks.** Some keys have a second writer in the same
sweep: `stick_label_swap_block` rewrites `z` and every atom key, and
`split_merge_block` rewrites `z` after `categorical_gibbs_block`. A block that
keeps such a key as its own state and starts its next update from it
(`cluster_atom_block` for the atom keys, `split_merge_block` for `z`,
`categorical_gibbs_block` and `binary_gibbs_block` for their own key when
their oracle uses it) MUST list the key in its own `declare_dependencies`;
it then loads the shared value (in `set_context`, or at the start of
`step()` for the two Gibbs blocks) and starts from it. Without the entry it
starts from its own value from before the other block's write and writes that
value back, and the chain targets a wrong posterior with no error. A block
whose draw does not involve the key's previous value (a conjugate cluster block,
`stick_breaking_block`) needs no entry. With the entry, the shared value is
that block's starting state at every sweep, so a restore of the block must
also write the shared key (`data().set`) or go through
`composite_block::set_current`.

**Invariant -- shared_data must stay in sync.** After any change via
`set_current`, any entry the composite advertises in shared_data
(especially data inputs and derived quantities) MUST reflect the new
state BEFORE the next `step()`. A Tier A dispatcher that calls
`bart_blk->set_X(X_new)` but forgets to also
`impl_->data().set("X", new_flat_vec)` creates a silent inconsistency:
DAG traversal and predict_at will see the OLD X.

---

## 4. Gibbs DAG vs Predict DAG

These are **two separate DAGs**. Confusing them is a common bug.

### Gibbs DAG -- sampling dependencies

Edges declared via `declare_dependencies(block_name, {keys read})`
and `declare_invalidates(block_name, {keys whose values become stale})`.
Read-direction: "block X reads keys K". Used by the composite to
build `block_context` for each block's sweep.

### Predict DAG -- generative / causal dependencies

Edges declared via `declare_predict_edges(producer, {consumers})`.
Read-direction: "producer DIRECTLY produces consumer". Used by
`predict_at` to do BFS from replaced data inputs forward to derived
quantities (y_rep, y_hat, f_bart, ...). Only direct edges, no
skipping -- BFS inserts a node only if ALL of its parents in the
predict DAG are available.

Example (BartNoise):
- Gibbs DAG: `f_bart` reads `bart_target`; `sigma` reads `y, f_bart`
- Predict DAG: `X -> f_bart`, `f_bart -> y_rep`, `sigma -> y_rep`

If you add a new derived quantity (e.g. `linear_predictor`), declare
BOTH its Gibbs invalidation (which parameter updates stale it) AND
its predict-DAG edge (which data input produces it). Missing either
silently breaks Layer 3 validator checks.

### Generative DAG -- context edges (VIZ-ONLY, third edge-set)

Edges declared via `declare_context_edges(from, {to})`. These encode
the **prior / hyperprior** structure: a sampled parameter's prior
parents (e.g. `sigma_nu -> sigma` for `sigma^2 ~ IG(nu/2, nu*lambda/2)`),
or a sampled "forest/kernel" parameter feeding a deterministic mean
node (`BART -> f_bart`, `amplitude -> K_matrix`).

**These edges are NEVER traversed by predict_at's BFS.**
`predict_downstream_of` / `predict_stochastic_sampleable` in
shared_data.hpp do not read `context_edges_`. They exist solely so
`get_dag()` (R: `ai4bayescode_plot_dag`) can render the full **generative DAG**:
the solid predict sub-DAG (exactly the set `predict_at` recomputes)
plus the faded prior/hyperprior context.

Hard rule: a context edge `hyperparam -> param` MUST NEVER also appear
in `predict_edges_`. Posterior prediction conditions on the MCMC
draws of the parameters, not on re-sampling their priors -- so adding
the prior edge to the predict DAG would wrongly make the BFS
recompute the parameter when the hyperparam is replaced. Keep the two
maps disjoint. Zero correctness risk by construction (viz-only); the
only failure mode is a misleading paper figure, caught by the
ai4bayescode_plot_dag visual check and validator Check #6.

Topology is **read from the model's own prior code, not invented**:
if the wrapper sets a slot `a_smooth` and the log-density uses it as
the IG shape of `sigma_rw2`, the context edge is
`a_smooth -> sigma_rw2`. Examples whose priors are hardcoded
constants with no named slot (e.g. `mu ~ N(0, 100^2)`,
`sigma ~ Jeffreys`) correctly have NO context edges -- the generative
DAG then equals the predict DAG.

Gold standard: `examples/BartNoise.cpp`. Canonical pattern across the
shipped examples: hyperprior-slot -> sampled-param, plus
forest/kernel-param -> deterministic-mean-node.

---

## 5. Refreshers -- deterministic vs stochastic

Refreshers are functions registered with shared_data that recompute a
derived key when upstream keys change.

### Deterministic refresher

`register_refresher(key, fn)`: pure function of current shared_data.
Called automatically during set_context when any upstream key is
invalidated. Example: `bart_target = y - X_other * beta_other`.

### Stochastic refresher

`register_stochastic_refresher(key, fn)`: takes an additional
`std::mt19937_64&` so it can sample. Called ONLY by `predict_at`
(never during a regular MCMC step -- that's the sampler's job).
Example: `y_rep ~ N(X * beta + alpha, sigma^2)`.

**Invariant -- every wrapper that expects Layer 3 R3 (posterior-
predictive p-values + LOO) to run MUST register a stochastic
refresher for `y_rep`.** Examples:
- `SpikeSlabSinhBijection` -- a pedagogical TOY (single coefficient;
  sigma is DATA, the known noise SD; slab_sd = 5 and pi_inclusion =
  0.5 are SETTINGS with defaults) demonstrating the sinh RJMCMC
  bijection. It has R and Python bindings and the predict DAG
  `x, beta, sigma -> y_rep` with a stochastic `y_rep` refresher.
- All shipped `GBart*` wrappers register y_rep refreshers
  appropriate to their observation family.

**Invariant -- R3.b PSIS-LOO is DIAGNOSTIC ONLY, never pass/fail.**
Sampler-correctness gates are R2 (R-hat, ESS) and R3.a (Bayesian
p-values, `stopifnot`-gated). GP latent-variable and many
hierarchical models with informative per-observation latents
systematically fail the (k<0.5: >=50%, k>=0.7: <10%) targets even with
correctly sampled posteriors -- Pareto-$\hat{k}$ reflects how strongly
each leave-one-out posterior differs from the full-data posterior,
which is a property of the model class, not a sampler bug. The
R-runner template MUST emit `warning()`, never `stopifnot()`, on the
Pareto-$\hat{k}$ thresholds. See Vehtari, Simpson, Gelman, Yao, Gabry
-- *Pareto Smoothed Importance Sampling*, JMLR 2024 (arXiv:1507.02646),
esp. Sec.1 and the GP / random-effects examples. Operational rules:
`validator.md` "R3.b -- DIAGNOSTIC ONLY" subsection and
`codegen_r_runner.md` Sec.10 R3 emission.

**History-mode shadow carve-out (Q5 Ruling A, 2026-05-15).**
The history path of `predict_at` (`keep_history=TRUE`,
`last_draw_only=false`) MAY use a manual per-draw loop ONLY
when the per-draw quantities are tree forests (bart/genbart/softbart)
or `joint_nuts_block` sub-params that are not predict-DAG sources,
which the framework's replaced-key validation (data_inputs  U  block
names  U  predict-DAG sources) cannot accept. The loop MUST use the
SAME generative formula as the registered refreshers (verified by an
equivalence / R-reference gate). The single-draw path (`keep_history=FALSE`, or
`last_draw_only=true`) MUST still route
through `impl_->predict_at` -- no shadow there -- and `ai4bayescode_plot_dag` must
still reflect the fully reconstructed predict DAG.
`examples/BartNoise.cpp` is conformant under this carve-out. See
validator.md Check #6.

**Delivered-validation-harness opt-out (CORRECTNESS INVARIANT).**
A pre-generation question (`codegen.md` "Delivered-code validation
harness") lets the user choose whether the Layer-3 harness ships in
the delivered code; **default = No (deliver a minimal
`example_<ClassName>.R`)**. This NEVER affects whether validation
runs: the validator (Layer-3 R1/R2/R3 + Checks #1-26) ALWAYS runs and
must PASS during generation regardless of the answer -- the harness is
a throwaway gating tool by default (same rule as the smoke test /
the Check #12 autodiff-verify file, jacobian.md Sec.10.1), retained in `run_<ClassName>.R` only if
the user opts in. "default: no harness" != "skip validation". The
chain helper is always named `run_chain_<ClassName>()`
(model-specific, never bare `run_chain`).

---

## 6. Working-response / data-injection pattern

Any block whose log-density / kernel uses an "input vector" (partial
residual, working response, sufficient statistic, imputed covariate
matrix) MUST support injection via TWO paths, and they must agree:

### Path A -- shared_data + `declare_dependencies` + `set_context`

The canonical in-sweep path. An outer block writes to a key (e.g.
`bart_target`), declares invalidation on upstream parameter
updates, and the inner block's `set_context` reads that key on
every sweep.

Used for working residuals, NB/ZIP u & v, etc.

### Path B -- set_current(list(...)) dispatcher

The R-user / outer-process path. The Tier A wrapper's set_current
routes a key (e.g. `y` for bart_block) into Tier B's direct setter
AND updates the corresponding shared_data entry so Path A stays
consistent.

Both paths must work. An inner MCMC driven from C++ will use Path A;
an outer MCMC driven from R will use Path B. They converge on the
same kernel state.

---

## 7. set_current(state_map) -- dispatcher contract

Authoritative key contract: `skills/stateful_interface.md`; the rules
below state the same contract.

Every user-facing wrapper implements `set_current` as a pure
dispatcher taking `const AI4BayesCode::state_map&` (name -> arma::vec;
NEVER `Rcpp::List` -- the class body is compiled by both the Rcpp and
the pybind11 module blocks). The body is a sequence of
`auto it = params.find("key"); if (it != params.end())` branches,
preceded by the ignored-key warning of rule 2 as its first statement.
The contract:

1. **Accept any subset of the supported keys in a single call.**
   `set_current(list(X = X_new, y = r, sigma = s))` runs all three
   atomically. The supported keys include every DATA argument of the
   constructor under its constructor name, and `get_current(TRUE)`
   returns each of them in `set_current`'s encoding.

2. **Ignore unknown keys with ONE warning.** The first statement is
   `ai4b::warn_ignored_set_current_keys("<Class>::set_current", params,
   {<every accepted key>})`: a key outside that list (a typo, a
   STRUCTURE argument name) changes nothing and produces one warning
   that names it and lists the accepted keys; the accepted keys of the
   same call are applied. Never `ai4b::stop` on an unknown key.

3. **Accept read-only keys with no effect.** A key that
   `get_current()` returns but that cannot be written is in the
   accepted list: whatever its value, it changes nothing and produces
   no warning, so `set_current(get_current())` round-trips. Examples:
   - `f_bart` / `log_f` -- tree forest has no unique inverse from
     fitted values (`set_tree` restores a forest).
   - any output of a deterministic refresher -- caller should
     update the UPSTREAM key instead.

4. **Validate type and dimension** for every accepted key; emit
   `ai4b::stop("...")` with a precise mismatch message ("row count
   50 does not match current n = 100"). Do NOT let bad input
   propagate into the kernel.

5. **Keep shared_data in sync** after the Tier B call (see Sec.3),
   and every other copy that `step()` uses (a wrapper cache such as
   `N_` or a cached design, a member that a refresher lambda uses), so
   that `get_current(TRUE)` returns the written value after `step(1)`
   (validator R1 set_current (3)).

6. **Refresh cached Tier A state** (fit vectors, dimension caches)
   atomically with the Tier B update, so a subsequent
   `get_current()` (WITHOUT an intervening step) returns values
   consistent with the new input -- no stale-read bug.

7. **Never call `step()` from inside `set_current`.** set_current
   is pure rebinding; the outer sampler decides when to advance.

8. **Document accepted / read-only / ignored keys** in a leading
   comment block on the method. The codegen agent reads these
   comments when generating derived wrappers.

9. **Not for kernel-control.** `set_current` is for state injection
   (parameters, data). It is NOT the vehicle for kernel-behavior
   configuration -- freezing / unfreezing sub-kernels, re-tuning the
   NUTS step size, etc. Those go through the kernel-control methods
   defined in `interface.md Sec.1` (`freeze` / `unfreeze` /
   `get_frozen` / `readapt_NUTS`), not `set_current`. Rationale:
   `set_current` semantics stay "pure state dispatcher"; kernel
   configuration lives in its own explicit R method category with
   its own validator conformance check (Sec.26).

---

## 8. RNG discipline

Every wrapper class MUST have TWO distinct RNG members, plus a
THIRD when the wrapper exposes `readapt_NUTS` (i.e., contains any
NUTS-family child), plus an additional BART-specific rule (see below):

```cpp
std::mt19937_64         rng_;          // MCMC; ADVANCED by step()
mutable std::mt19937_64 predict_rng_;  // predict_at only
mutable std::mt19937_64 readapt_rng_;  // readapt_NUTS only;
                                       // present ONLY on NUTS-family wrappers
```

Seeded once in the constructor:

| RNG | Seed |
|---|---|
| `rng_` | `rng_seed` |
| `predict_rng_` | `rng_seed ^ 0x9E3779B97F4A7C15ULL` |
| `readapt_rng_` | `rng_seed ^ 0xBF58476D1CE4E5B9ULL` (SplitMix64 mix constant; distinct from predict_rng_'s constant) |

The `mutable` qualifier lets `const` methods (`predict_at`)
advance their RNG. `readapt_rng_` is also `mutable` for symmetry,
though `readapt_NUTS` is NOT a const method (it modifies kernel
state -- see Sec.13).

### Why three RNGs (when NUTS-family is present)

- Sharing `rng_` with `predict_at` (called many times for posterior
  predictive diagnostics) advances MCMC's trajectory, destroying
  reproducibility of `step()`. It also violates `predict_at`'s
  documented contract of being pure w.r.t. MCMC state.
- Sharing `rng_` (or `predict_rng_`) with `readapt_NUTS` similarly
  contaminates either MCMC sampling or predictive diagnostics.
  `readapt_NUTS(n)` runs n internal adaptation iterations that
  consume many random draws; these must NOT bleed into either of
  the other two streams.
- Three streams keep all three operations independently
  reproducible from `rng_seed`: same seed -> bit-identical
  `step()` trajectory regardless of how many `predict_at` /
  `readapt_NUTS` calls have been made.

### BART-family additional rule

Under the R (Rcpp) backend BART uses R's RNG via `arn`
(bart_pure_cpp/src/BART/rn.h) and the mt19937 argument to bart_block::step
is not used. Reproducibility requires R-level `set.seed()` before the MCMC
loop AND the two-or-three mt19937 streams for the NON-BART siblings. Under
the pybind / standalone backends the kernels draw from the thread-local
stream `bart_rng`; the first `step()` of each bart_block / genbart_block /
softbart_block seeds it from a copy of the mt19937 argument and the block
name (`detail::kernel_stream_seed`), so the chain's own stream is not
advanced and the kernel draws follow from `rng_seed`.

### Validator checks

- **Check #13**: any wrapper with a stochastic refresher must be
  audited for `rng_` / `predict_rng_` separation. Silent
  correctness bug if the two streams are conflated.
- **Check #23** (NEW): any wrapper exposing `readapt_NUTS` must be
  audited for `readapt_rng_` separation (not aliased to `rng_` or
  `predict_rng_`) + state preservation across the call. See
  `validator.md Sec.23`.

---

## 9. History / keep_history / serialization

Every wrapper accepts `keep_history = false` (default) or `true` via
the constructor. When true:
- every `step()` call pushes the current state into a per-block
  history buffer,
- BART-family blocks ALSO store the forest of each sweep only when
  the wrapper also sets `keep_tree = true` (`set_keep_tree(true)`);
  predict_at at new X in history mode requires it;
- memory grows ~linearly with iteration count.

`get_history()` returns a `history_map` (name -> arma::mat): every
entry is a matrix with one row per recorded sweep (a scalar is
n_draws x 1, a vector n_draws x dim), all with the same row count
(validator R1). Row shapes of `get_history()` and `predict_at()`:
`skills/stateful_interface.md` Sec.5, Sec.7.

### Invariants

- `keep_history` is set ONCE at construction; there is no runtime
  toggle. Adding one would require careful burnin semantics.
- When `keep_history = true`, `predict_at(new_data)` on a
  BART-family wrapper returns the full (n_draws x n_test) matrix over
  history, and `predict_at(new_data, TRUE)` one row from the current
  draw. The full matrix at new X is computed from the
  forest of each stored draw, which the block stores only with
  `keep_tree = true`; with `keep_tree = false` and more than one
  stored draw, that call raises `ai4b::stop` saying to construct with
  `keep_tree = TRUE`.
- `clear_history()` (interface.md Sec.1) empties the history buffers
  of every block and the wrapper's own per-sweep members
  (`clear_extra_history_()`); the current state, the RNG streams and
  the tuning are unchanged, and the next `step()` records the first
  draw of the new history (until then `get_history()` and
  `predict_at()` return the current draw as one row).
  `ai4bayescode_run_chains()` / `run_chains()` call it after the warmup
  sweeps when the model has it; for a model compiled against 1.1.2 they
  leave the warmup draws out of the returned histories and of
  `predict()`.

---

