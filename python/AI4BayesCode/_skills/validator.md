---
name: AI4BayesCode-validator
description: |
  Post-generation validation checklist for AI4BayesCode samplers. Run this
  after the codegen skill produces a .cpp file to catch common silent bugs.
  The validator reads the generated code and checks each item below.
---

# AI4BayesCode code validator

> **KERNEL-CONTROL SHIPPED (2026-07-20).** Check #26 (kernel-control
> conformance) is now LIVE. The `freeze / unfreeze / get_frozen` methods,
> the `AI4BAYESCODE_BIND_KERNEL_CONTROL` macro, the base class hooks in
> `block_sampler.hpp`, the composite dispatch in `composite_block.hpp`,
> and the `joint_nuts_block` slot-level override (Approach B per
> `joint_nuts_block`) are all shipped. All 43 examples migrated. Layer-3
> R2.f (frozen-parameter exclusion) is active for any wrapper that freezes
> at least one child.

Validation of a generated sampler proceeds in **three** layers, from
cheapest to most expensive. Within Layer 3, R1 runs on a fresh model
before any chain; R2 and R3 share the same 2-chain run, so R3 is
essentially free after the chains finish.

> **Contributed-block checks (local / downloaded blocks).** If the sampler uses a
> LOCAL (`blocks_local/`) or DOWNLOADED (`blocks_download/`) block, that block ships
> its OWN validation skill. In ADDITION to the core checks below, load the block's
> `ValidationSkill` (its manifest's `ValidationSkill:` field ->
> `<tier>/<Block>/skills/<Block>_validation.md`) and apply exactly the checks its
> manifest names in `ChecksApplicable:` (e.g. `#17; BL1..BL6` -- the `BL*` entries are
> the block's OWN checks, defined in that validation skill). The block's bundled
> example + library test (`test_<Block>.cpp`) are the reference for what a passing
> run looks like. See `block_catalogue/index.md` ("Contributed blocks") for how the block
> is selected + its Example loaded. The validator applies these checks: the static ones
> in L2, any that constructs the model in R1.

1. **Syntactic** -- compilation. The C++ compiler does this for free; no
   manual checklist. A compile error is an L1 FAIL (Sec.0.5).
2. **Semantic** -- code-level review. Twenty-six checks (#1-#26), all
   Layer-2 semantic. Most are static code review; a few -- #12 (gradient
   verification via autodiff), #14 (bijection probes), and #15 (library
   parity) -- run a throwaway compile at generation, but they are still
   semantic checks, not a separate category. Checks #11 (joint-NUTS)
   and #13 (RNG separation) fire conditionally; Check #26 (kernel-control
   conformance) fires on every wrapper. These catch bugs that compile
   and run without error but produce a wrong posterior.
3. **Runtime** -- every check that constructs the model or calls
   `step()`:
   - **R1. Smoke test** (~10 steps, on a fresh model, before any chain)
     -- the member-function sweep, the runtime halves of Checks #23 and
     #26, running the `@example` block(s), and
     the catches for immediate failures, non-finite values, predict_at
     state mutation, and freeze->predict_at history misalignment (a
     frozen block that stalls its history breaks posterior-predictive
     over the joint draws). Under the Python backend R1 runs, in full,
     the two blocks headed "R1 script code (Python)".
   - **R2. 2-chain R-hat / ESS** (4000 burnin + 4000 keep per chain,
     `keep_history = TRUE`) --
     does the sampler converge to some stationary distribution?
   - **R3. Posterior check** (Bayesian p-values + PSIS-LOO, reuses R2's
     chains) -- is that stationary distribution the right posterior?

## 0. Who runs the validation: one independent validator subagent

In the sampler-generation flow, the agent that wrote the code (the
GENERATOR) does not validate it. One fresh VALIDATOR subagent, which has
not seen the generator's reasoning, runs all three layers in one pass.
Code written with an intent tends to be read as that intent; a reader who
knows only the confirmed model and the files reads what the code actually
does. (The block-design flow, `block_design_skills/validate.md`, runs the
same layers itself, in the same order.)

### 0.1 Strict order: L1 -> L2 -> L3. No exception.

- L1 (compile), then L2 (every applicable check #1-#26, one row each),
  then L3 (R1 -> R2 -> R3).
- **No L3 step before the L2 table is complete with no FAIL row.** The
  validator writes its L2 table into its report first. "L3 step" includes
  sourcing or running the runner, compiling a module for a runtime call,
  constructing the generated model, and the first `step()` of any kind.
- L2 reads the code and compiles throwaway probe files (the #12 AD-twin,
  the #14 bijection probes, the #15 parity test, which drives a standalone
  library block with the `params_fn` copied from the `.cpp`, or a copy of
  the rjmcmc hook's draw code). It never
  constructs the generated model: every check that does runs in R1.
- **Any failure stops the run.** The validator reports FAIL at that step
  and returns; nothing after it runs.

### 0.2 What the validator receives

(1) The confirmed spec: the model as signed off in Phase 3 (equations,
symbol table, DAG, plus any node added after a Check #6 (E) FAIL) plus the user's verbatim answers to every later
question that changes the model or block plan (VI/MCMC split and VI
families, spike family, optional modes such as DART, exposed vs
hardcoded hyperparameters). (2) The absolute paths of the `.cpp` and the
runner(s) (on Windows in `C:/Users/...` form: forward slashes, never `C:\...`
or Git Bash's `/c/...`). (3) Backend(s), library include path, output folder.
(4) Attempt number. (5) When the `.cpp` changes a sampler setting because
of an earlier validator report (Check #18), that report.

The generator passes only these inputs -- not its reasoning, design notes
or expectations ("this should pass because ..."). Every dispatch is a NEW
subagent; a re-check after a fix never goes to the validator that
reported the failure. Dispatch silently: it is a procedural step
(`start.md` "Ask the user?" table), not an action that needs the user's
permission. For the C++-only backend the generator still writes an R
runner, as a throwaway L3 harness; it is never delivered.

### 0.3 What the validator may and may not do

- MAY read anything and compile. It runs the generated model and the
  runner only in L3.
- Runs the runner(s) and the `@example` blocks with the output folder (the
  folder that holds `<ClassName>.cpp` and the runner) as the working
  directory and a null graphics device (R: `pdf(NULL)`; Python: `MPLBACKEND=Agg`),
  so no plot file such as `Rplots.pdf` is written there.
- MAY write throwaway files (AD-twin, probes, the R1 script) in its OWN
  scratch directory, and deletes them before it returns.
- On Windows, call R and Python as `start.md` Sec.1b "On Windows" says (the full
  `Rscript.exe` path, the Python chosen there with `-X utf8`, code in script files,
  forward-slash paths inside code), and build the L2 throwaway files with the Windows recipe in
  `codegen_cpp.md` "The validator runs it". The `grep` checks in this file run
  in PowerShell as `Select-String -CaseSensitive -Pattern '<regex>' <file>`.
- MAY NOT edit, regenerate or "fix" any deliverable (`.cpp`, runner,
  example files), and MAY NOT change a sampler setting, a budget, a seed
  or a threshold to make a check pass.
- Check #12 (AD-twin): the validator writes the autodiff log-density
  FROM THE CONFIRMED MODEL, in the coordinates and block split the
  `.cpp` uses, and for the same target: the block's full conditional
  given the ctx keys it reads, with every variable the `.cpp`
  integrates out or augments treated the same way. It compares the
  twin with the production code -- gradients at random points, and
  log-density DIFFERENCES to a reference point (the additive constant
  cancels). It never copies the production log-density into the twin:
  a copied twin repeats the production code's mistakes. On a mismatch
  the validator re-derives its twin term by term before reporting; a
  FAIL row names the differing term and says whether the log-density
  difference or only the gradient disagrees; a mismatch it cannot
  localise is reported as `FAIL (twin-unresolved)` with both
  expressions. File template: `codegen_cpp.md` Sec.6b.

### 0.4 What the validator returns

1. Header: layers run, the step where the run stopped (if it failed),
   `.cpp` path and SHA-256, overall `PASS` / `FAIL`.
2. The L2 table, one row per check, conditional checks included (N/A
   with the reason): `| check | PASS / FAIL / N/A | evidence | defect |
   fix |`. Evidence is a quoted `file:line` or a measured number. `fix`
   names the change in terms of the model or the code (a missing Jacobian
   term at a line, a misread parameterization, a missing binding).
3. If L3 ran: the R1 rows, then per key the max rank-R-hat and min ESS,
   the Bayesian p-values, and the Pareto-k summary (diagnostic only).

### 0.5 The loop

1. The generator writes the `.cpp` and the runner, dispatches the
   validator, and prints the report it returns.
2. FAIL -> the generator fixes the `.cpp` or the runner, and a NEW
   validator runs again from L1.
3. PASS -> after any step the report's numbers call for (the Check #18
   metric escalation, the R-hat gray-zone question in `start.md`; a
   `.cpp` change is a new attempt), the generator checks that the SHA-256
   of the `.cpp` it delivers equals the hash in the report, then delivers
   (`start.md` Sec.4-5). It deletes the throwaway runner unless the user chose to
   keep it.

**Attempt counting** (the one definition; `start.md` and `codegen.md`
point here): the first `.cpp` is attempt 1, and each later change to
the `.cpp` starts a new attempt. A runner-only fix stays in the same
attempt, and so does the R2 re-run at 20000 + 20000.

### 0.6 Hosts without subagents

If the host cannot start a subagent, the generator runs the same
procedure itself: same order, same stop-at-first-failure rule, same
report and hash check.

### 0.7 The R2 gate

**The R2 GATE is rank-R-hat >= 1.05; 1.01 is the strict bar you investigate
against, not a second gate.** **Above 1.01, treat it as a MIXING failure by
default -- not a property of the
posterior.** Do NOT report FAILED with a "multimodal" / "genuinely hard
posterior" / "ridge R-hat cannot reconcile" rationale UNLESS you can SHOW
explicit evidence of genuine multimodality: over-dispersed independent chains
settling in SEPARATED modes with a gap between them, that remains after label
switching is resolved per R2.L (a mixture / label-switching / sign-flip
symmetry is not itself a FAIL reason) -- NOT two points on one
connected ridge, and NOT a scale<->coefficient funnel. Absent that evidence it
is presumed fixable -- look for the parameterization fix before concluding
failure. If the model uses a `joint_nuts_block`, you are ENCOURAGED (not
required -- not every model needs it) to consult `joint_nuts_failure.md` and
consider its reparameterization / marginalization routes. If you still report
FAILED, JUSTIFY the multimodal claim with the evidence above; an unjustified
"multimodal" is not an acceptable exit.

---

## Check number registry (all 26)

Checks #1-#26 are Layer-2 semantic audits (#15-#17 are defined in
`codegen_priors.md` Sec.2c-2e; the rest in this file). The Layer-3 R2-VI
PSIS-k-hat diagnostic (no registry number) is also defined here. This
registry is the authoritative cross-reference.

| # | Name | Layer | Defined in | Trigger |
|--:|---|---|---|---|
| 1 | Distribution parameterization | Semantic | validator.md Sec.1 | always |
| 2 | Parallel vs sequential update | Semantic | validator.md Sec.2 | any Gibbs block with vector parameter |
| 3 | Dead parameters | Semantic | validator.md Sec.3 | always |
| 4 | Missing intercept / offset | Semantic | validator.md Sec.4 | regression-style likelihood |
| 5 | Jacobian handling | Semantic | validator.md Sec.5 | any `nuts_block` with a constraint wrap, or a `joint_nuts_block` with a constrained slot |
| 6 | DAG consistency | Semantic | validator.md Sec.6 | always |
| 7 | Dependency declaration | Semantic | validator.md Sec.7 | always |
| 8 | Rcpp API correctness | Semantic | validator.md Sec.8 | always |
| 9 | Numerical stability | Semantic | validator.md Sec.9 | always |
| 10 | State mutation in predict_at | Semantic | validator.md Sec.10 | always |
| 11 | joint_nuts_block extra audit | Semantic | validator.md Sec.11 | sampler uses `joint_nuts_block` |
| 12 | Gradient verification via autodiff | Semantic | validator.md Sec.12 | any `nuts_block` with a hand-written gradient |
| 13 | RNG separation (MCMC vs predict_at) | Semantic | validator.md Sec.13 | any wrapper with a stochastic refresher |
| 14 | Bijection sanity probes (round-trip + Jacobian non-singularity + fwd/rev inverse-pair) | Semantic | validator.md Sec.14 | `rjmcmc_block` with `templated_bijection_1d` (user-supplied custom bijection) |
| 15 | Library parity test (Gibbs + specialized samplers) | Semantic | codegen_priors.md Sec.2c | any example using a `*_gibbs_block`, `*_slice_sampling_block`, `elliptical_slice_sampling_block`, `poisson_multinomial_aug_block`, or hand-written Gibbs in an rjmcmc hook |
| 16 | Inline plain-language sampling note at Gibbs sites | Semantic | codegen_priors.md Sec.2d | any `*_gibbs_block` construction site or hand-written Gibbs in rjmcmc hook |
| 17 | No hand-written Gibbs samplers outside whitelist | Semantic | codegen_priors.md Sec.2e | always |
| 18 | Dense metric justification + pilot scaling | Semantic | validator.md Sec.18 | joint block with `cfg.use_dense_metric = true` |
| 19 | Vectorized gradient computation (BLAS compliance) | Semantic | validator.md Sec.19 | any `nuts_block` / `joint_nuts_block*` whose log-density reads a design matrix from ctx |
| 20 | n_warmup_per_step must stay 0 | Semantic | validator.md Sec.20 | any `nuts_block_config` or `joint_nuts_block_config` in the generated cpp |
| 21 | VI block contract conformance | Semantic | validator.md Sec.21 | any `vi_block` subclass in the wrapper's composite (inheritance + engine_kind + q-sample-write + history shape) |
| 22 | VI optimizer = RAABBVI | Semantic | validator.md Sec.22 | any `vi_block` subclass (avgAdam + iterate averaging + fixed-length epochs + SKL termination) |
| 23 | readapt_NUTS state-preservation + RNG separation | Semantic | validator.md Sec.23 | the composite contains a child whose `supports_readapt()` is true (`nuts_block`, `joint_nuts_block`, or a block that owns a NUTS kernel; decided from the children, never from the bindings) |
| 24 | Joint-NUTS pathology pre-flight (funnel NCR / constraint kind / lambda completeness) | Semantic | validator.md Sec.24 + joint_nuts_failure.md | cpp constructs a `joint_nuts_block` |
| 25 | Trans-dimensional / Dirac-spike must use `rjmcmc_block` (reducibility + silent-slab guard) | Semantic | validator.md Sec.25 + codegen_priors.md Sec.3a Class 2b/4 | model is Sec.3a Class 2b (Dirac point-mass spike) or Class 4 (parameter-space dimension is a random variable) -- i.e. posterior support is a union of manifolds of different dimension |
| 26 | Kernel-control conformance (freeze / unfreeze / get_frozen / clear_history present + whitelist/blacklist gate + refreeze warning + stale-derived warning) | Semantic | validator.md Sec.26 | always (kernel-control is a universal wrapper category per interface.md Sec.1) |

**Check #12 status note:** Check #12 is the one Layer-2 check that runs a
numerical comparison (#14 and #15 also compile a throwaway file, but their
verdict is a code-level one) -- the validator writes a throwaway verify file
in its own scratch directory, with the autodiff log-density written from the confirmed
model (Sec.0.3), confirms the max-diff tolerances, and deletes the file before it
returns. See Sec.12 below for the full template.

**Checks #15-17** are pre-merge obligations for any example using
`*_gibbs_block` or hand-written Gibbs; the `block_catalogue/index.md` and
`system_design.md Sec.11.7 / Sec.16` both cite them. See the pre-merge
checklist in `system_design.md Sec.16` for how they roll up into the
overall gate.

---

## Layer 2 -- Semantic

Twenty-six checks. **Checks #1-#11, #13, #18, #19, #20, #21, #22,
#23, #25, and #26 are static** -- the validator audits them by reading the
generated `.cpp`, no execution required. The runtime parts of #6
(predict_at / get_dag tests), #23 (readapt_NUTS round-trip) and #26
(freeze / unfreeze tests) construct the model, so they are not L2: they
run in R1. Checks #15-#17 are
defined in `codegen_priors.md` Sec.2c-2e. **Checks #12, #14 and #15 compile a
throwaway file; #12 (gradient verification via autodiff) is the one that
executes a numerical comparison** -- the validator writes a
throwaway companion file in its own scratch directory that calls the
production hand-written log-density and gradient as written and adds an
`autodiff::var`-compatible log-density written from the confirmed model
(Sec.0.3), compiles it, runs a 5-20-point autodiff-vs-handwritten
comparison of gradients and log-density differences (finite-difference
fallback for blocks using `lgamma` / `digamma`), and confirms max abs
diff < 1e-8 (AD) or < 1e-5 (FD) per block. The validator deletes the
file before it returns. The production `.cpp` is shipped with no `#ifdef`, no
autodiff code, no Eigen, no verification scaffolding; the user compiles
it as-is with `Rcpp::sourceCpp(...)`. See Check #12 body below for the
full template.

Checks #11 (joint-NUTS), #13 (RNG separation), #18 (dense metric),
#19 (BLAS compliance), #20 (n_warmup_per_step), #21 (VI block
contract), #22 (VI optimizer), #23 (readapt_NUTS), #24 (joint-NUTS
pathology pre-flight), and #25 (rjmcmc / Dirac-spike) fire
conditionally -- only when the relevant pattern is present (see each
check's **Trigger**). Check #26 (kernel-control conformance) fires on
EVERY wrapper -- freeze/unfreeze/get_frozen/clear_history is a universal category.

### 1. Distribution parameterization

**Check:** every call to a random distribution has a comment stating the
exact parameterization and expected mean.

**What to look for:**
```cpp
// WRONG -- no comment, ambiguous:
std::gamma_distribution<double> gam(a, b);

// RIGHT -- annotated:
std::gamma_distribution<double> gam(shape, scale);
// ^ C++ std uses shape-SCALE, E[X] = shape * scale
```

**Common traps:**
- `std::gamma_distribution(shape, SCALE)` vs R `rgamma(n, shape, RATE)`
  -- **they are inverses**. To match R's `rgamma(n, a, rate=r)` in C++:
  `std::gamma_distribution<double>(a, 1.0/r)`.
- `std::normal_distribution(mean, STDDEV)` -- not variance.
- InvGamma: draw `Gamma(shape, 1/scale)` then invert. NOT `Gamma(shape, scale)`.
- **A config field that SELECTS between two priors is a parameterization
  choice and is audited here.** The canonical case is
  `order_mcmc_block`'s `cfg.structure_prior` (`dag_prior::UNIFORM`
  = P(G) proportional to 1, vs `dag_prior::FK_EQ2` = Friedman-Koller
  Eq 2 per-family balancing). It must match the SPEC'S OWN WORDS, and
  the L2 report must quote the sentence that decided it. Two adjacent
  facts that have both been mistaken for this choice in shipped code:
  picking Friedman-Koller order MCMC as the SAMPLER does not pick the FK
  PRIOR, and `max_parents` is an in-degree cap, not a prior shape. (The
  block now throws on `dag_prior::UNSET`, so the choice cannot be
  skipped -- but nothing except this audit checks that it is the RIGHT
  one.)

**Fix:** add comment with E[X] next to every distribution call.

### 2. Parallel vs sequential update

**Check:** when a Gibbs block updates a vector of parameters (gamma_1..p
or z_1..N), does it update each component sequentially (write back after
each flip) or all at once (compute all, then flip all)?

**What to look for:**
```cpp
// WRONG -- parallel update:
arma::vec log_odds = compute_all_log_odds(context);
for (int j = 0; j < p; ++j) {
    values[j] = (uniform(rng) < sigmoid(log_odds[j])) ? 1.0 : 0.0;
}

// RIGHT -- sequential update:
for (int j = 0; j < p; ++j) {
    arma::vec log_odds = compute_all_log_odds(context);  // re-read
    values[j] = (uniform(rng) < sigmoid(log_odds[j])) ? 1.0 : 0.0;
    context[block_name] = values;  // write back before next j
}
```

**When parallel is OK:** only when components are conditionally independent
given the rest (e.g. z_i in a mixture model with fixed component params).

**When sequential is required:** whenever component j's conditional depends
on component k's current value (e.g. spike-and-slab with correlated X).

**Fix:** add `context_[name] = values_;` inside the loop after each update.

### 3. Dead parameters

**Check:** every parameter declared in shared_data is actually updated by
some block during the Gibbs sweep.

**What to look for:**
- A parameter key is `set()` in the constructor but no block updates that key.
  A block "updates" a key when:
  - the key matches the block's `name()` (single-parameter blocks), OR
  - the block is a joint block (e.g. `joint_nuts_block`) that writes
    the key as a sub-parameter
    via `current_named_outputs()`. The joint block's own `name()` is
    a label, not a data key, and will not match any sub-parameter key.
- A block is `add_child()`'d but none of the keys it writes back is
  read by another block's `declare_dependencies`, by a refresher or a
  predict edge, or returned by `get_current()` (i.e. the block's
  output is genuinely orphaned).
- A parameter appears in `get_current()` output but no code path of `step()`
  changes its value (DATA keys, which `get_current(TRUE)` adds, derived
  constants and the keys of frozen blocks are exempt)

**Fix:** ensure the parameter has a block that samples it, or remove it
from the model if it's meant to be fixed.

### 4. Missing intercept / offset

**Check:** if the model has `Y ~ f(X) + epsilon`, is there an intercept
term `alpha`?

**What to look for:**
- The log-density uses `Y - X*beta` without subtracting an intercept
- No block updates a key named "alpha" or "intercept" -- neither a
  single-parameter block of that name, nor a joint block that writes
  such a sub-parameter via `current_named_outputs()`.
- The user's model description mentions "regression" but the generated
  code has no constant term

**Fix:** add the intercept to the block that samples the coefficients it is
coupled with (a REAL slice of their `joint_nuts_block`; codegen_cpp.md Sec.4a).

### 5. Jacobian handling

**Check:** all NUTS blocks use `constraints::*::wrap` for the Jacobian.
No hand-written Jacobian terms in the log-density.

**What to look for:**
```cpp
// WRONG -- hand-written Jacobian:
lp += std::log(sigma);  // Jacobian for log transform

// RIGHT -- handled by wrap:
return constraints::positive::wrap(theta_unc, grad,
    [&](const arma::vec& sigma_nat, arma::vec* grad_nat) {
        // natural-scale lp only, NO Jacobian
        return lp;
    });
```

**Fix:** remove any manual `+= log(x)` Jacobian terms from the lambda
body. The wrap function adds them automatically.

### 6. DAG consistency

**Check:** the predict DAG edges match the actual data flow in the
code, AND every key consumed inside a predict refresher, other than a
size-only `d.get` of a DATA key ((C) below), is reachable
from the predict DAG (so `predict_at(list(K = new))` actually feeds
into the recomputation).

**What to look for:**
- `declare_predict_edges("X", {"f_bart"})` but the code doesn't
  actually compute f_bart from X (e.g. it uses a different key name).
- A node is in the predict DAG but not in shared_data.
- `declare_data_input("X")` but X is never used in any predict
  computation.
- **MISSING predict-edges or data-input declarations.** For every
  key `K` that a `register_stochastic_refresher` /
  `register_refresher` lambda of a computed predict-DAG node reads
  via `d.get("K")` (or equivalent), except a DATA key whose value is
  used only for its size (both as in (C) below), both of the
  following must hold where they apply:
    1. `declare_predict_edges("K", {<output>})` declares `K` as a direct
       parent of the refreshed output;
    2. `declare_data_input("K")` when `K` is user-replaceable data.

  **Common failure pattern (regression):** the `y_rep` refresher reads
  `X` via `d.get("X")` to compute `X @ beta`, but the code only
  declares `declare_predict_edges("beta", {"y_rep"})` and forgets
  `declare_predict_edges("X", {"y_rep"})` AND does not
  `declare_data_input("X")`. Result: `model$predict_at(list(X = X_new))`
  silently runs with the OLD X (or an empty stub), producing
  meaningless predictions. Compile + R-hat all pass.

**Fix:** for every key read inside a predict refresher, other than a
size-only `d.get` of a DATA key ((C)), add a
`declare_predict_edges` arrow from it to the refresher's output, and
also register it as a `declare_data_input` if it is user-replaceable
data.

**Sibling check -- predict_at takes and returns exactly what the
declared predict DAG says.** `get_dag()` is the contract of
`predict_at`; each of these failing is a FAIL:
- (a) every key in `$data_inputs` is accepted, in history mode and
  with `last_draw_only = TRUE`;
- (b) a key that is not in `$data_inputs` is ignored with ONE warning
  (`ai4b::warn_ignored_predict_keys`) that names it and lists the declared
  data inputs, and the other keys are used; it is never an error; a control
  key passed in the helper's fourth argument (`n_draws`) is used and not
  warned about;
- (c) with every data input at its training value -- `predict_at(list())`
  means exactly this -- the returned keys are exactly the computed nodes
  of `$predict_edges` (every target of an edge), in both paths: a
  declared node missing from the output, or a returned key the graph
  does not declare, fails. A node whose parents are all parameters
  (`s = sds * z`) and a forest / kernel node (`f_bart`) are computed
  nodes and are returned;
- (d) data inputs indexed by the same observations are declared as one
  `declare_data_input_group` (row labels with `declare_data_input_labels`);
  without it, an omitted member is taken at its training value, of the
  training N.

A strict subset of the data inputs returns the computed nodes outside
its withheld cone (R1 partial-newdata checks).

**Fix:** complete the declaration: declare the data input or the
predict edge the code already uses, or return the declared node
(per stored draw, from that draw's values). Do not narrow the
output to what the framework's passes happened to recompute.

**Sibling check -- silent default-substitution inside refresher
bodies is forbidden.** A stochastic / deterministic refresher's
lambda body MUST assume the framework has guaranteed that every
declared parent is available; it MAY NOT synthesise a fallback
for a missing parent. The framework's BFS rule (Pass 1
deterministic + Pass 2 stochastic in `shared_data.hpp`) is the
SINGLE source of truth for "should this refresher fire": when any
declared parent is missing and has no valid default in
`values_`, the BFS must SKIP the refresher and the output key
must be absent from `predict_at(newdata)`'s returned list.

**Forbidden patterns inside a refresher lambda:**

```cpp
// FORBIDDEN -- silently substitutes the training mean when v2 is missing:
const arma::vec& v2 = d.get("v2");
const arma::vec v2_eff = (v2.n_elem == N_cur)
                            ? v2
                            : arma::ones<arma::vec>(N_cur) * arma::mean(v2);
// FORBIDDEN -- silently copies training X when X is empty at predict time:
const arma::vec& X_flat = d.has("X") ? d.get("X") : x_train_flat_;
// FORBIDDEN -- silently inserts zeros / NaNs for missing entries:
arma::vec sigma_per_obs(N_cur, arma::fill::value(0.1));   // hardcoded
```

These patterns make `predict_at(newdata)` return downstream keys
(`y_rep`, etc.) that the user did not authorise the framework to
compute -- the framework's correctness contract is that **a withheld
data_input (an unsupplied member of a partially supplied co-indexed
group, `declare_data_input_group`) means "skip the downstream
refresher"**, not "improvise a default and continue". This bug is
silent: compile passes, R-hat / ESS / LOO pass, but the posterior
predictive at new covariates is computed with WRONG variances / WRONG
covariates.

**Concrete failure example.** Model:

```
y_i ~ N(theta_i, v2_i),    v2_i  = known per-observation variance
theta_i ~ N(f(X_i, Z_i), tau^2),    f(X, Z) = BART(X) + spline(Z)
```

User-verified predict DAG: `X -> f_bart -> theta; Z -> f_spline ->
theta; tau -> theta; theta -> y_rep; v2 -> y_rep`, with X, Z and v2
declared as one co-indexed group. User calls
`predict_at(list(X = X_new, Z = Z_new))`. Correct behaviour:
`theta` recomputed at the new (X, Z); `y_rep` ABSENT from the
result because `v2_new` was not supplied. Incorrect (silent-
substitution) behaviour: refresher computes
`v2_eff = mean(v2_train) * ones(N_new)` and returns a `y_rep`
that uses constant per-point variance -- wrong posterior
predictive.

**How to detect:** the R1 smoke test (Layer 3) cycles through
`predict_at(<subset>)` for every reasonable subset of
`data_inputs` and compares the actual output keys to the keys
predicted by the declared DAG (using the same BFS availability
rule). The comparison is TWO-SIDED, and each side is its own
R1 failure:

- **Extra key present** -> silent substitution in the refresher:
  it filled a withheld input from training values. Fix the
  refresher body.
- **Predicted key MISSING, or the call THREW** -> the wrapper is
  refusing a prediction its own declared DAG says it can make.
  This is the commonest form: a guard that rejects the call
  whenever some member of a co-indexed group is absent, reasoning
  that co-indexed inputs must all be supplied. Co-indexing means
  the WITHHELD member's values no longer line up; it does not mean
  every output depends on it. Read the declared edges: any output
  whose ancestors exclude the withheld member is predictable, and
  refusing it is the bug. Delete the guard and return the
  reachable subset. An error is correct ONLY when the DAG makes
  NOTHING reachable for that subset -- then it must name the
  missing input.

This holds whether `predict_at` forwards to `impl_->predict_at`
or computes its outputs directly: a wrapper that computes
directly still has to implement the answer its declared graph
gives, and is the case where this failure actually appears, since
forwarding gets it right for free.

**Fix template.** Drop the fallback; let the framework decide:

```cpp
// CORRECT -- read declared parents only; framework guarantees they're
// available. If they're not, the BFS rule skips this refresher and
// the output key won't appear in predict_at().
const arma::vec& v2 = d.get("v2");      // size-N, no fallback
const arma::vec& theta = d.get("theta");
arma::vec y_rep(theta.n_elem);
for (std::size_t i = 0; i < theta.n_elem; ++i) {
    y_rep[i] = theta[i] + std::sqrt(v2[i]) * norm(rng);
}
return y_rep;
```

**Sibling check -- predict DAG FULL-RECONSTRUCTION rule (every
intermediate node must be a first-class participant in the predict
walk, not collapsed into a terminal refresher's lambda body).**

This is the most failure-prone codegen pattern, severe enough that
it deserves its own discipline beyond the simpler "node set must
match" check. The full discipline has FOUR mandatory conditions per
intermediate node, ALL of which must hold. Missing any one of them
is a bug.

### The Full-Reconstruction Discipline

For every node `N` in the user-verified DAG that is NEITHER a root
(prior / data input, or a node whose parents in the DAG are all
context-edge parents) NOR the terminal observed node, **`N` must be
fully reconstructable from its declared parents at predict time**.
"Fully reconstructable" means ALL FOUR conditions below hold:

**(1) `N` has a dedicated slot in shared_data.**
The constructor calls `impl_->data().set("N", arma::vec(...))` (or
sets a scalar) at construction time. Without a slot, the predict
walk has nowhere to write the recomputed value, and downstream
refreshers reading `d.get("N")` see stale or absent data.

**(2) `N` has incoming `declare_predict_edges` from EXACTLY its
direct parents in the user-verified DAG.**
Not transitive ancestors, not the union of its block's Gibbs reads.
Direct generative parents only. If the user's mermaid shows
`f_bart, Zbeta, tau, theta_raw -> theta`, then the four edges
`declare_predict_edges("f_bart", {"theta"})`, ...,
`declare_predict_edges("theta_raw", {"theta"})` must all be
present, AND there must be NO other edges feeding into `theta`.

**(3) `N` has its OWN dedicated refresher.**
`register_refresher("N", ...)` for deterministic intermediates (none for
a forest / kernel node -- `f_bart`, `r`, `f_softbart` -- whose value its
own block computes and the wrapper supplies per draw;
composite_block.hpp:921-936),
`register_stochastic_refresher("N", ...)` for stochastic ones. The
refresher body reads `N`'s direct parents from `d.get(...)` and
writes the recomputed value. **`N`'s computation must NOT live
inside any other node's refresher**, even if it would be more
"efficient" to inline. Inlining breaks the predict-DAG walk's
ability to recompute `N`
and breaks `ai4bayescode_plot_dag(model)`'s ability to visualize the generative
story.

**(4) `N`'s outgoing edges go to nodes that read ONLY `N`, not
`N`'s parents.**
If `theta -> y_rep` is declared, the `y_rep` stochastic refresher
must read `d.get("theta")`, NOT `d.get("f_bart")` /
`d.get("Zbeta")` / etc. Reading `N`'s parents inside `N`'s child
refresher is the symptom of an inlined intermediate -- even if the
edge `N -> child` IS declared, the child's lambda is still doing
`N`'s job. Look at every stochastic refresher's lambda body: every
`d.get(K)` call other than a size-only `d.get` of a DATA key ((C))
must correspond to a direct predict-DAG parent of the refresher's
output node.

### Why "fully reconstruct"?

The predict DAG is a **callable computation graph**, not a
diagram. At `predict_at(list(X = X_new))` time, the framework:
1. writes `X = X_new` into the scratch context,
2. BFS-walks the predict DAG from `changed = {X}` forward,
3. at each node N along the walk, runs N's registered refresher,
   which writes the recomputed `N` value into scratch,
4. terminal stochastic refreshers (y_rep) sample from their
   parents' fresh scratch values.

If `theta` has no slot / no edges / no refresher / its job is done
inside `y_rep`'s lambda, then `theta` is **not part of the
computation graph** -- it is a private intermediate in one lambda.
The user can't query it, plot it, or audit it. The
sampler's posterior may still be correct (sampling lives on a
different DAG), but the predict-time generative model is silently
incomplete.

Sampling vs prediction discipline (codegen_cpp.md Sec.6c, Hard Rule #5):
- **Sampling DAG** (Gibbs reads + invalidates) MAY collapse
  intermediates for efficiency (NCP, marginalization, full-
  conditional shortcuts) -- that's a sampler implementation choice.
- **Predict DAG** (`declare_predict_edges` + refreshers) MUST
  fully reconstruct every node the user signed off on. The predict
  DAG is **invariant to sampler parameterization choices**: both
  centered and non-centered parameterizations of the same model
  produce the same predict DAG.

### Acceptance test (machine-checkable, must pass before shipping)

(A), (B), (C) and (E) are static (L2). (D) constructs the model, so it runs
in R1, next to the R1 predictable-variable check.

**(A) Node-set equality.**
1. Extract node set from the confirmed DAG in the spec (Sec.0.2): `U`.
2. Extract from the `.cpp`'s `declare_predict_edges` / `declare_context_edges` /
   `declare_data_input` calls:
   `G = keys/values(predict_edges)  U  keys/values(context_edges)  U  data_inputs`.
3. Apply the permitted renames (`y -> y_rep`, in general
   `<response> -> <response>_rep`, snake_case
   conversions of a node that is not a data input, like `f_BART -> f_bart`). Optional hyperparent
   nodes that the user explicitly marked as prior-only (e.g.
   `tau_smooth` feeding only an RW2 penalty inside the prior, not
   the generative chain) MAY be omitted; otherwise keep them.
4. `U` is contained in `G`, and every node of `G` outside `U` appears
   only in `context_edges` (a hyperparameter slot or a forest / kernel
   node -- context-edge rules 1 and 4 below).

**(B) Refresher presence per intermediate.**
For every node `N  in  U \ {roots, terminals}` (i.e. every
intermediate), grep the generated `.cpp` for
`register_refresher("N", ...` OR `register_stochastic_refresher("N", ...`.
Exactly one such call must exist (none for a forest / kernel node such as
`f_bart`, which is installed per draw, Ruling A). Missing => `N` is inlined
somewhere => bug.

**(C) Direct-parent rule per refresher body.**
For every `register_*refresher("N", lambda)` call whose output `N` is
a computed predict-DAG node (a target of `declare_predict_edges`, or
`<response>_rep`; a derived key of the sampling DAG only, such as
`XtX` or `cluster_counts`, is not one), walk the lambda body.
Collect every `d.get("K")` call; a `d.get` of a DATA key whose
value is used only for its size (`d.get("y").n_elem`, or the total of
a count vector for a multinomial replicate) is not a parent read and
is not collected. The set of `K`s must equal
the direct predict-DAG parents of `N` (read off
`declare_predict_edges` with target `N`). Reading a transitive
ancestor (a parent's parent) => `N` is doing its parent's job => the
parent is inlined => bug.

**(E) Every predictable variable is in the DAG.**
From the model EQUATIONS of the confirmed spec -- not from the DAG -- list
`PREDICTABLE`: every variable that depends, directly or through other
equations, on a data input (a covariate or other replaceable input, not
the observed response; a quantity the model fixes from the training inputs
is a constant), plus the replicate of every observed variable
(renames of (A).3). Each must be a node of `U`. A missing one is a FAIL
that names it; the generator adds it to the DAG it passes to the next
validator and to the code's predict graph. (A) cannot catch this: when the DAG and the code leave out the
same variable, the two still agree.

**(D) Replacement-roundtrip smoke test.**
`composite_block::predict_at` accepts ONLY keys that are declared DATA
INPUTS, CHILD BLOCK NAMES or predict-DAG SOURCES (`codegen_cpp.md Sec.6a`),
and the wrapper's `predict_at` accepts only the declared data inputs (any
other key is ignored with a warning, (b) above); block names and sources
are passed only in the `replaced` context the wrapper builds. So
run this on the DATA-INPUT keys, not on every intermediate:

For every declared data input `D`, calling
`model$predict_at(list(D = D_new))` (where `D_new` is a plausible-shape
replacement) must:
- not error, unless the declared graph makes nothing reachable for `{D}`
  (then the message names a withheld input; R1 partial-newdata (3)),
- return a result where downstream nodes' values reflect `D_new`
  (NOT the original `D`).

An intermediate `N` computed by a refresher is checked INDIRECTLY: replace
the data input it is computed from, and confirm the downstream value moves.

This is the strongest check and exercises the full reconstruction
pipeline. Add it to the model's test suite alongside the standard
`predict_at(list())` and `predict_at(list(X = X_new))` checks.

### Concrete failure example (the meta-regression case)

User-verified mermaid:
```
X --> f_BART; Z_mat --> Zbeta; beta --> Zbeta;
f_BART --> theta; Zbeta --> theta; tau --> theta; theta_raw --> theta;
theta --> y; v2 --> y
U = {X, Z_mat, beta, tau, theta_raw, f_BART, Zbeta, theta, y, v2}
```

Generated `get_dag()$predict_edges`:
```
X -> f_bart, Z_mat -> Zbeta, beta -> Zbeta,
f_bart -> y_rep, Zbeta -> y_rep, tau -> y_rep, v2 -> y_rep
G = {X, f_bart, Z_mat, Zbeta, beta, tau, v2, y_rep}
```

After renames `y -> y_rep`, `f_BART -> f_bart`:
```
U' = {X, Z_mat, beta, tau, theta_raw, f_bart, Zbeta, theta, y_rep, v2}
G \ U'  = {}
U' \ G  = {theta_raw, theta}     # <- FAIL (A): missing nodes
```

Diagnosing each missing piece:
- (A) `theta`, `theta_raw` missing from node set.
- (B) No `register_refresher("theta", ...)` in the generated `.cpp`.
- (C) The `y_rep` refresher's lambda body grep shows it calling
      `d.get("f_bart")`, `d.get("Zbeta")`, `d.get("tau")`,
      `d.get("theta_raw")`, `d.get("v2")` -- five reads, but
      `y_rep`'s direct parents per the user DAG are only
      `{theta, v2}`. The four extra reads are exactly the parents
      of the dropped `theta` node.
- (D) `model$predict_at(list(X = X_new))` returns no `theta`: the node
      is not in the predict walk.

**All four signs of inlining present. Fix per codegen_cpp.md Sec.6c:**
- Add `impl_->data().set("theta", arma::vec(N, fill::zeros))`.
- Add the four incoming edges:
  `declare_predict_edges("f_bart", {"theta"})` etc.
- Add `declare_predict_edges("theta", {"y_rep"})`.
- Add `register_refresher("theta", lambda)` whose lambda reads
  `f_bart, Zbeta, tau, theta_raw` and writes `theta`.
- Strip the four `d.get("f_bart")` etc. calls from `y_rep`'s
  lambda; it now reads ONLY `theta` and `v2`.

After the fix, all four conditions (A)-(D) pass and `ai4bayescode_plot_dag()`
matches the user-approved DAG exactly.

**Sibling check -- `predict_at` Rcpp wrapper must forward to the
framework BFS; must not hard-reject partial newdata or shadow-
implement the predict computation.** Three forbidden patterns
all violate the same rule: wherever the framework's BFS
(`shared_data.hpp::predict_downstream_of` +
`predict_stochastic_sampleable`) computes a node, it determines which
downstream keys appear in the output. The wrapper parses `new_data`,
places each supplied data input, and each omitted data input that is not
withheld at its training value, in a `block_context replaced`, and calls
`impl_->predict_at(replaced, predict_rng_)`; it injects forest / kernel
nodes per draw (Ruling A below) and adds the declared deterministic
targets that the walk does not recompute in that call (a node whose parents
are all parameters), so that the output is exactly
the declared-graph set (R1 compares outputs, not mechanism).

**Forbidden pattern A -- reject ALL non-empty newdata:**

```cpp
AI4BayesCode::history_map predict_at(
        const AI4BayesCode::state_map& new_data) const {
    if (new_data.size() > 0) {
        ai4b::stop("<ClassName>: predict_at takes empty list");
    }
    return Rcpp::wrap(impl_->predict_at({}, predict_rng_));
}
```

When the model declares `declare_data_input("X")` but the wrapper
hard-rejects non-empty `new_data`, calling
`model$predict_at(list(X = X_new))` errors out. Compile + R-hat
all pass; the silent break is only discovered when the user tries
to use it.

**Forbidden pattern B -- reject PARTIAL newdata (force user to
supply ALL siblings):**

```cpp
if (!has_v) {
    ai4b::stop("predict_at: v_sq must be supplied when X / Z are "
               "supplied for new points.");
}
```

This pre-empts the framework's selective-output rule, forcing the
user to either supply ALL N-scaled inputs or get no output. The
correct behaviour: forward whatever the user supplied; if `v_sq`
is missing, with X, Z and v_sq declared as one co-indexed group, the BFS
will skip `y_rep`, and the output will contain
the upstream nodes (`theta_pred`, `theta_mean`, etc.) that ARE
computable from the supplied subset.

**Forbidden pattern C -- shadow-implement the predict computation
(typically inside an `if (keep_history_)` history-mode branch):**

```cpp
if (keep_history_) {
    for (std::size_t d = 0; d < n_draws; ++d) {
        // Manually compute spline_d, theta_mean_d, theta_pred_d,
        // y_rep_d. The framework's BFS is NEVER consulted; the
        // wrapper has reinvented the predict-DAG walk and ignores
        // the user's newdata-induced availability constraints.
    }
    return out;
}
```

A shadow implementation always emits the FULL set of downstream
keys (because the manual loop never checks availability), masking
silent default-substitution bugs and contradicting `ai4bayescode_plot_dag()`'s
promise to faithfully reflect the predict-DAG. The history-mode
branch MUST iterate posterior draws, install each draw's
parameters into a fresh `replaced` context, and call
`impl_->predict_at(replaced, predict_rng_)` inside the loop. The
framework's BFS then runs ONCE per draw and produces only the keys
it considers reachable for that draw's `newdata`.

**Static grep (yellow flags):**

```
grep -nE 'ai4b::stop\([^)]*supplied when' examples/*.cpp
grep -nE 'predict_at[^{]*\{[^}]*keep_history_[^}]*for[^}]*draws' examples/*.cpp
```

**Runtime detection (R1 smoke).** Layer 3 R1 cycles through
`predict_at(<subset>)` for every smoke-fixture newdata combination
and (i) requires the call to NOT throw on legitimate partial
inputs, (ii) compares the actual output keys, two-sided, against the
declared graph (every computed node outside the withheld cone of a
partially replaced co-indexed group; see the partial-newdata checks),
on both paths. A wrapper
that hard-rejects, returns a key the rule excludes, or omits one the
rule includes, fails R1.

**Concrete failure example** (one model, three regressions of the
same wrapper). A meta-regression with a BART + spline mean:
```
Y ~ N(theta, v2), theta ~ N(BART(X) + spline(Z), tau^2)
```
The user calls `predict_at(list(X = X_new, Z = Z_new))` with the
intent "recompute `theta_pred` at the new covariates; do NOT
predict `y_rep` because per-observation variances `v_sq` aren't
available at the new points". Three AI-generated regressions of
this wrapper have been observed:

1. **Silent default-substitution** (forbidden pattern in the
   sibling check above): refresher uses
   `mean(v_sq_train) * ones(N_new)` and returns `y_rep`.
2. **Hard-reject** (pattern B): wrapper throws
   `"v_sq must be supplied when X / Z are supplied"`.
3. **Shadow history-mode predict** (pattern C): wrapper's
   `if (keep_history_)` branch manually loops draws and computes
   `y_rep_d` regardless of whether `v_sq` is in newdata.

The correct behaviour: forward to
`impl_->predict_at(replaced, predict_rng_)` and return whatever
the BFS produces. With `replaced = {X, Z}` and `v_sq`
absent, with X, Z and v_sq declared as one co-indexed group, the output
contains `f_bart`, `spline`, `theta_mean`,
`theta_pred` but NOT `y_rep` -- matching the user's intent, with
f_bart injected per draw (Ruling A). The same code path serves history mode
by looping draws and calling
`impl_->predict_at(replaced, predict_rng_)` inside the loop with
per-draw `replaced["f_bart"]`, `replaced["tau"]`, etc.

**Sibling check -- `set_current(X, y)` dispatcher must use the
CURRENT n, not the construction-time N.** If a Tier-A wrapper's
`set_current(state_map)` accepts an `X` or `y` key, the dispatcher
MUST validate against the current working n (refreshed every time
X changes), not against a frozen `N_` cached at construction
(system_design.md Sec.7 rule 4: "row count 50 does not match
**current n** = 100"; rule 6: "refresh cached Tier A state --
dimension caches").

**Forbidden anti-pattern:**

```cpp
// WRONG: compares against frozen N_; rejects any legitimate N
// change without explaining why.
if (X_new.nrow() != N_ || X_new.ncol() != p_)
    ai4b::stop("X dimensions must match construction");
```

**Static grep:**

```
grep -E '(X|y).*\bnrow\s*\(\s*\)\s*!=\s*N_([^A-Za-z0-9_]|$)|(\.n_elem|\.size\(\))\s*!=\s*N_([^A-Za-z0-9_]|$)' examples/*.cpp
```

For every hit, the wrapper must either:

- **(A) Dynamic-N branch (PREFERRED).** Pattern from codegen_cpp.md
  Sec.7a canonical template:
  - Check `X.ncol() != p_` (strict, p is fixed by internal block
    state -- gamma, beta, tau2, cluster vectors).
  - Update `N_ = X_new.nrow()` after committing X.
  - Resize the `y_rep` slot when N changes.
  - Clear history if `keep_history_ && N_changed`.
  - Cross-check `X.nrow == y.length` when both keys appear in the
    same call.
  - While `X` and `y` differ in N (`X` written alone with a new N,
    `y` not yet), `step()` raises `ai4b::stop` naming both keys.

- **(B) Strict-N branch (LEGACY, DISCOURAGED).** Permitted ONLY when
  the model genuinely requires fixed N (e.g. HMM hidden-state
  length, ARMA / change-point models where N is a model invariant,
  Albert-Chib probit augmentation where the latent z is length-N).
  Error message MUST name the current N and the reason, and tell the
  user to reconstruct:
  ```
  ai4b::stop("This model fixes N = %d at construction because <REASON>. "
             "To change N, reconstruct the wrapper.", (int)N_);
  ```

In both branches every check that can raise precedes the first write, so
a call that raises changes nothing, and the `set_current` doc string
lists the parameter keys, the DATA keys with their encoding and N rule,
the read-only keys with the member that restores each, and the STRUCTURE
arguments (`stateful_interface.md` Sec.4.5, 4.9).

**Common failure trace.** User calls
`m$set_current(list(X = X_obs, y = y_obs))` where `X_obs` and
`y_obs` are dimensionally consistent but `X_obs.nrow()` differs
from the construction-time N. The dispatcher errors with
`"X dimensions must match construction"`. The user expected the
wrapper to update its working N. Fix: apply the canonical template
from codegen_cpp.md Sec.7a.

**Sibling check -- refresher must read N dynamically (not capture
constructor-time `N`).** Any stochastic refresher whose output
(`y_rep` etc.) depends on N through a declared data input MUST derive N
inside the lambda body from that input (`X_flat.n_elem / p`), NOT capture
it from construction scope:

```cpp
// CORRECT:
[p](const shared_data_t& d, std::mt19937_64& rng) {
    const arma::vec& X_flat = d.get("X");
    const std::size_t N_cur = X_flat.n_elem / p;     // DYNAMIC
    // ...
}

// WRONG -- N captured at construction scope:
[N, p](const shared_data_t& d, std::mt19937_64& rng) {
    // ... uses N captured at lambda-definition time
}
```

The wrong pattern silently breaks `predict_at(list(X = X_new))`
with a different sample size -- refresher reads / writes out of
bounds on the wrongly-sized `y_rep` buffer. Often invisible until
the user exercises new-X prediction. A model with no declared data input
may capture N; its N is then fixed (`set_current` raises for a `y` of
another length, `stateful_interface.md` Sec.4.6).

**Sibling check -- `keep_history_` requires a history-mode branch
in `predict_at` that LOOPS draws (and inside the loop, forwards
to the framework BFS).** If the class has a `keep_history_` field
(a constructor parameter `keep_history` stored as a class field),
the `predict_at` wrapper MUST include a history branch
(`if (use_history)`, `use_history = keep_history_ && !last_draw_only`)
that loops over ALL posterior draws and returns an
`n_draws x N` matrix per refreshed key (e.g., `y_rep`). **Forbidden
pattern (no loop, single-draw output):**

```cpp
AI4BayesCode::history_map predict_at(
        const AI4BayesCode::state_map& new_data) const {
    block_context replaced;
    /* ... parse new_data ... */
    auto result = impl_->predict_at(replaced, predict_rng_);
    /* converts result to a length-N vector unconditionally */
}
```

When the class supports `keep_history_ = TRUE` but `predict_at`
only returns the current (last) draw, the user gets a single
point estimate dressed up as a posterior-predictive output --
**a silent statistical bug**. Compile + R-hat all pass; the
caller never knows their `predict_at` result is NOT the posterior
predictive distribution over the MCMC chain. (Inside the loop, the
forbidden-pattern-C rule above still applies: each iteration must
forward to `impl_->predict_at()` rather than reinvent the DAG walk.)

**Sibling check -- refresher should derive size dynamically, not
capture constructor-time `N`.** If the refresher lambda captures
`N` at construction (e.g., `[N, p](...) { arma::vec y_rep(N); ... }`),
`predict_at(list(X = X_new))` with a different `N_new` will
read/write out of bounds. Compute `N_cur = X_flat.n_elem / p` (or
equivalent) inside the lambda so the refresher adapts to whatever
size `predict_at` provides.

See `codegen_cpp.md Sec.predict_at method` for the canonical two-branch
template (stateful + history mode) and the dynamic-N refresher
pattern.

**Sibling check -- generative-DAG context edges
(`declare_context_edges`) must match the model's prior structure and
stay DISJOINT from `predict_edges`.** This is part of Check #6 (DAG
consistency), not a separate numbered check -- it verifies the
`get_dag()$context_edges` map that `ai4bayescode_plot_dag` renders faded.

`declare_context_edges(from, {to})` declares the prior / hyperprior
parents of sampled parameters (and forest/kernel params feeding a
deterministic mean node). It is VIZ-ONLY: `predict_downstream_of` /
`predict_stochastic_sampleable` in shared_data.hpp never read
`context_edges_`, so a wrong context edge cannot corrupt any
posterior -- the only failure mode is a misleading `ai4bayescode_plot_dag` figure.

Acceptance conditions (all must hold):

1. **Read-from-code, not invented.** Every context edge
   `hyperslot -> param` must correspond to an actual shared_data slot
   used as that parameter's prior hyperparameter in the wrapper /
   log-density. Grep: for each `declare_context_edges("K", {"P"})`,
   `K` must be a `data().set("K", ...)` slot AND the log-density / prior
   for `P` must reference `K`, or `K` is the forest / kernel label of
   condition 4. Inventing an edge with no code basis
   is a bug.
2. **No-fabricated-constant-nodes.** If a prior is a hardcoded
   constant with no named slot (`mu ~ N(0,100^2)`,
   `sigma ~ Jeffreys`), there must be NO context edge for it. The
   generative DAG then equals the predict DAG -- correct, not a gap.
3. **Disjointness.** `keys/values of context_edges_`  intersect  the
   corresponding `predict_edges_` arrow set must be empty for any
   `hyperparam -> param` pair: a prior edge must NEVER also be a
   predict edge (else BFS wrongly recomputes the param when the
   hyperparam is replaced). Static check:
   `for (from,to) in context_edges: assert (from,to) not in predict_edges`.
4. **Forest/kernel convention.** A sampled tree-ensemble / kernel
   parameter feeding a deterministic mean node is declared as a
   context edge (`BART->f_bart`, `genBART->r`, `amplitude->K_matrix`),
   parallel to the `BART->f_bart` edge in `examples/BartNoise.cpp`.

Detection: static, condition 3 above; R1's expected key set is built from
`predict_edges` only, so context edges cannot change it.
`ai4bayescode_plot_dag(model)` renders the prior context faded and the
solid predict sub-DAG unchanged. See codegen_cpp.md Sec.6c "Generative-DAG context edges" and
system_design.md Sec.4 "Generative DAG -- context edges".

**Sibling check -- history-mode shadow carve-out (Q5 Ruling A) +
predict_at must NOT echo training data.** Part of Check #6 (DAG
consistency); not a new numbered check.

(a) **No data-echo stubs.** `predict_at` MUST NOT return the observed
training `y` as `y_rep`. Detection (runtime, R1): with a model fit to data `y`,
`max|predict_at(list())$y_rep - y|` must be > 0 (a real
posterior-predictive draw differs from the data). Two shipped
examples (BSplineRegression, HSGPRegression) historically
had stub `predict_at` returning `impl_->data().get("y")` -- a silent
correctness bug (fixed 2026-05-15). Any wrapper whose
`predict_at` body is `out["y_rep"] = ...get("y")` fails this check.

(b) **History-mode shadow carve-out (Ruling A).** `keep_history=TRUE`
`predict_at` MAY use a manual per-draw loop ONLY when the per-draw
quantities are tree forests (bart/genbart/softbart) or
`joint_nuts_block` sub-params (alpha/beta/u, Intercept/log_*, z) that are
not predict-DAG sources, which the framework's replaced-key validation
(data_inputs  U  block names  U  predict-DAG sources) cannot accept. Conditions: the loop computes `y_rep` with the SAME
generative formula as the registered refreshers (gate: equivalence /
R-reference); the STATEFUL path still routes through
`impl_->predict_at` (no shadow there); `ai4bayescode_plot_dag` still reflects the
fully reconstructed predict DAG. Forbidden pattern C does NOT apply
to these. `examples/BartNoise.cpp` is conformant under this
carve-out. See system_design.md Sec.5 (Q5 ruling). At new covariates a
forest's row d comes from the forest of stored draw d, stored only with
`keep_tree = TRUE`: with `keep_tree_` false and more than one stored draw
the history path raises `ai4b::stop` whose message says to construct with
`keep_tree = TRUE`.

### 7. Dependency declaration

**Check:** every key read by a block's log-density lambda via `ctx.at("key")`
is listed in `declare_dependencies(block_name, {...})`.

**What to look for:**
- The lambda calls `ctx.at("sigma")` but "sigma" is not in the
  dependency list -> build_context_for will throw at runtime
- A dependency is listed but never read -> harmless but misleading

**Joint blocks:** `declare_dependencies` for a `joint_nuts_block`
is keyed by the **block name**, not by the
individual sub-parameter names. The list should be the **union** of
everything every sub-parameter's log-density reads. Example:

```cpp
// Joint block owns (theta, b), sub-params share one log-density lambda
// that reads Y, M, and sigma_b from ctx.
impl_->data().declare_dependencies(
    "theta_b_joint",            // block name, NOT "theta" or "b"
    {"Y", "M", "sigma_b"});     // union of reads across all sub-params
```

Downstream blocks whose dependencies refer to the sub-parameters
themselves (`"theta"`, `"b"`) work unchanged -- the composite writes
each sub-parameter into shared_data under its own key via
`current_named_outputs()`.

**`declare_invalidates` -- same block-name namespace (silent-freeze trap):**
`declare_invalidates(block_name, {derived_keys})` is ALSO keyed by the
child **block name**, never by a sub-parameter. The refresh fires only
under the name composite_block hands to `refresh_derived_for`
(`child->name()`), so keying it on a joint block's sub-parameter (e.g.
`"beta0"` instead of the block name `"reg_aug"`) is a SILENT no-op: the
derived key freezes at its initial value and the sampler converges to the
WRONG posterior with no exception, no NaN, and a healthy R-hat / ESS.
composite_block now validates every declared name against its children on
the first `step()` and throws (`validate_dag_keys_`), but catch it earlier
in review:

- Every first argument of `declare_invalidates("X", ...)` and
  `declare_dependencies("X", ...)` must equal a `cfg.name` set in the same
  file (a child block name), OR a dynamically constructed child name (loop
  variable, `"pi_" + std::to_string(g)`, etc.). FLAG any literal `"X"` that
  instead matches a shared_data KEY -- a refresher output, a joint
  sub-parameter, or a declared data input -- rather than a block name.
- `declare_invalidates` ACCUMULATES across calls (set-union): a second call
  for the same block ADDS keys, it does not replace. `declare_dependencies`
  REPLACES (its argument is the block's complete read-set). Do not rely on a
  second `declare_invalidates` overwriting the first.

**Fix:** ensure declare_dependencies lists exactly the keys the lambda
reads, and that every declare_dependencies / declare_invalidates first
argument names a child block, not a shared_data key.

### 8. Rcpp API correctness

**Check:** see `skills/rcpp_api.md` for the full list. Key items:
- `Rcpp::List` names checked with `.size()` before `.names()`
- `NumericMatrix` is column-major
- `ai4b::stop()` used instead of `throw` in Rcpp context
- No Rcpp calls in pure C++ headers

These compile but behave wrongly at runtime if mis-used.

### 9. Numerical stability

**Check:** the log-density and gradient don't produce NaN/Inf for
edge-case parameter values.

**What to look for:**
- `log(x)` where x can be 0 or negative -> add `if (x <= 0) return -inf`
- Division by `sigma` or `sigma^2` where sigma can be very small
- `exp(large_number)` overflow -> use log-sum-exp
- `lgamma(x)` for very small x

### 10. State mutation in predict_at

**Check:** `predict_at` does not read-modify-write MCMC state.

**What to look for:**
- The Rcpp wrapper's `predict_at` calls methods that mutate members of
  the block (e.g. writes to `shared_data_` on the live model)
- `composite_block::predict_at` should operate on a scratch copy of
  `shared_data_t`, never the live one

### 11. joint_nuts_block extra audit (conditional)

**Trigger:** this check ONLY runs if the generated sampler uses
`joint_nuts_block` (or any block that concatenates multiple
sub-parameters into one NUTS vector). Modular NUTS (one parameter
per block) skips this check entirely.

**Why:** joint_nuts_block merges the log-density, gradient, and
unconstrained transform of several parameters into a single concatenate-
and-slice lambda. This is the single highest-risk code pattern in
AI-generated AI4BayesCode samplers -- it compiles, runs, and often even
converges, but silently produces the wrong posterior if any of the
slicing is off by one.

**What to look for (all six must pass):**

1. **Gradient slice alignment.** For a concatenated vector
   `theta_cat = [theta; b]` with `theta.n_elem = N` and `b.n_elem = J`:
   - `d log p / d theta_i` must be written to `grad[i]` for `i = 0..N-1`
   - `d log p / d b_j` must be written to `grad[N + j]` for `j = 0..J-1`
   - Off-by-one or offset swap is the most common bug here.

2. **Every sub-parameter's prior is included, with correct sign.**
   Missing a sub-parameter's prior term turns that parameter into an
   improper flat prior. Posterior moments are then dominated by the
   likelihood with no shrinkage -- often still "converges" under R-hat
   but to the wrong stationary distribution.

3. **Per-slice constraint kinds are explicit in the config.** For
   `joint_nuts_block`, per-slice constraint kinds are declared in the
   config (`joint_constraint::REAL` vs `joint_constraint::POSITIVE`
   vs `SIMPLEX` / `CHOLESKY_CORR` / `COV_MATRIX` / ...), and the block
   itself applies transforms and log-Jacobians before calling the
   user's NATURAL-scale log-density. The user's log-density MUST NOT
   include any log|Jacobian| terms (the block adds them); audit the
   log-density body to confirm no `log(sigma)` terms appear from manual
   Jacobian bookkeeping. If every slice is REAL the concatenated vector
   is already on the identity scale and no transform is applied.

4. **No log|Jacobian| in the log-density; the block adds it once, per
   sub-parameter, on the right slice.**
   If a sub-param is positive (log transform) or simplex (stick-
   breaking), the block adds its Jacobian term once, from its own slice
   of `theta_cat`; the log-density adds none. Double-counting or
   cross-slice reads both produce silent miscalibration.

5. **set_current / write-back splits by the same offset map used in
   log_density.** After each NUTS update, the concatenated draw is
   split back into the individual shared_data keys (`theta`, `b`, ...).
   The offset map here MUST match the one used inside the log-density
   lambda. A mismatch means the next Gibbs sweep reads swapped
   parameters and the chain silently produces garbage.

6. **Construction-time dimension asserts.** The `joint_nuts_block`
   constructor asserts `initial_cat.n_elem == sum(sub_param dims)`
   (joint_nuts_block.hpp:456-463); the log-density lambda must raise
   `ai4b::stop`, not return -inf, when `theta_cat.n_elem` differs from
   the dims it slices. These cheap
   asserts catch the majority of bugs 1, 3, and 5 before any chain
   runs.

**R3 tightening when joint_nuts_block is used:** the R3.a posterior-
predictive p-value PASS BAND narrows from (0.05, 0.95) to (0.10, 0.90),
because silent miscalibration bugs in joint_NUTS are more insidious than
in modular code and need a stricter filter. Narrowing the band means a
statistic has to sit closer to 0.5 to pass, so more marginal models are
caught -- do NOT widen it to (0.02, 0.98), which flags fewer.

**Layer 2 routing:** failures in this check most often masquerade as
Check #1 (wrong parameterization), #4 (missing intercept / offset),
or #5 (Jacobian). When the model uses joint_NUTS, audit Check #11
FIRST before blaming #1/#4/#5.

### 12. Gradient verification via autodiff

**Trigger:** any NUTS-based block with a hand-written gradient -- i.e.,
every generated sampler that uses `nuts_block` with a
`constraints::*::wrap`-based `log_density_grad` lambda. Specialised
blocks that don't carry a hand-written gradient (`bart_block`,
`*_gibbs_block`) are not subject to this check.

**Mechanism (the one execution-based semantic check):** the
validator writes a throwaway companion file in its own scratch directory
(Sec.0.3). The companion contains:
  - the production hand-written log-density and gradient functions,
    copied verbatim and called as written (never edited);
  - an `autodiff::var`-compatible log-density written FROM THE CONFIRMED
    MODEL, in the coordinates and block split the production code uses
    -- not a templated copy of the production log-density, which would
    repeat its mistakes;
  - a self-contained `int main()` (backend-neutral -- no Rcpp, no
    pybind) that samples random theta points and, for each NUTS block,
    compares the hand-written gradient with the autodiff gradient and the
    log-density difference lp(theta_a) - lp(theta_b) of the two versions
    (the additive constant cancels), prints a PASS/FAIL line per block,
    and exits non-zero on failure.

For blocks whose log-density uses `lgamma` / `digamma` / other
special functions that the autodiff library doesn't overload, the validator
falls back to **finite-difference verification** of the gradient
(central-difference of the hand-written wrap) and checks log-density
differences against a plain-double log-density written from the confirmed
model (`codegen_cpp.md` Sec.6b (2b)). FD precision is ~1e-5 vs AD's ~1e-8.

The validator compiles the verify file, calls the verify function, and
asserts every `max_grad` and `max_dlp`, divided by max(1, |the AD value|),
< 1e-8 for AD-backed blocks / < 1e-5 for FD-backed blocks (an absolute bound
is out of reach when |lp| is large, e.g. ~1e6). It deletes the verify file before it returns. The
production `.cpp` is delivered unchanged -- no `#ifdef`, no autodiff
code, no Eigen, no verification artifacts. User never sees verification code.

#12 is never skipped, and never replaced by a hand derivation or by R2 / R3:
a wrong gradient leaves the NUTS target unchanged (the trajectory weights use
the log-density), so a passing R2 / R3 does not show the gradient is right.
The verify file compiles with the recipe in `codegen_cpp.md` "The validator
runs it", which gives the include line for each backend; under the Python
backend it needs no R.

**Joint blocks (`joint_nuts_block`):** the
verify function compares the FULL concatenated gradient vector
(`grad[0..N+J-1]` for a `[theta(N); b(J)]` joint) hand-written-vs-AD
in one call, **not** per sub-parameter slice. A correct joint
gradient is necessarily correct on every slice; verifying the
concatenated vector at once also catches the off-by-one slice
misalignment that per-slice verification would miss (see Check #11).
The verify-file recipe for joint blocks (build `VectorXvar`, call the
templated lp, compute `gradient()` on the whole vector) is in
`codegen_cpp.md` Sec."Constraint-kind selector".

**What to look for:**

1. Production `examples/<ClassName>.cpp` contains ONLY hand-written
   natural-scale log-densities wrapped by `constraints::*::wrap`. No
   autodiff includes, no `#ifdef AI4BAYESCODE_VERIFY_GRADIENTS`, no
   templated variants.
2. The validator's report records `max_grad` and `max_dlp` per block.
3. No verify file is in the delivered folder.

**What the user sees:** nothing. They source `<ClassName>.cpp`
(`ai4bayescode_source` in R, `AI4BayesCode.source` in Python) and get the
hand-written sampler at full speed.

**Failure routing at generation:**
- log-density-difference mismatch -> the production log-density
  disagrees with the model at the term the report names.
  - double-counted Jacobian (user added `+ log(sigma)` inside the
    natural-scale function while `constraints::positive::wrap` is
    already adding it -- see Check #5)
- gradient-only mismatch -> bug in that block's hand-written
  gradient. Common classes:
  - sign error (`d/dx(-0.5 x^2) = -x`, not `+x`)
  - factor missing (forgot `2` from `d/dx x^2 = 2x`)
  - wrong denominator (`sigma^2` vs `sigma^3`)
- Multiple blocks diverging by similar magnitude -> suspect wrong
  parameterization (sd vs variance, rate vs scale) -- check Layer 2
  Check #1 before fixing per-block gradients.

### 13. RNG separation (MCMC vs predict_at)

**Trigger:** any wrapper that registers a stochastic refresher (for
posterior-predictive y_rep or similar). Modular samplers without any
stochastic refresher can skip this check.

**Check:** the wrapper class has TWO RNG members: `rng_` for MCMC
sampling and `mutable std::mt19937_64 predict_rng_` for stochastic
refreshers invoked from `predict_at`. They must not share state.

**What to look for:**
```cpp
// WRONG: predict_at advances the MCMC rng_, so posterior-predictive
//        calls change MCMC trajectory and destroy reproducibility.
AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map&) const {
    return impl_->predict_at(replaced, rng_);  // rng_ is the MCMC RNG
}

// RIGHT: dedicated mutable predict_rng_ seeded ONCE at construction.
//        const method + mutable member preserves const-correctness.
class MyModel {
    std::mt19937_64         rng_;          // MCMC
    mutable std::mt19937_64 predict_rng_;  // predict_at only
    // ...
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map&) const {
        return impl_->predict_at(replaced, predict_rng_);  // separate stream
    }
};

// Seed once in the constructor, derived from rng_seed with the golden-
// ratio constant so the two streams are decoupled but reproducible.
predict_rng_(rng_seed == 0
             ? std::mt19937_64{std::random_device{}()}
             : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                               ^ 0x9E3779B97F4A7C15ULL})
```

**Why:** posterior-predictive draws must be reproducible given a stable
construction seed, independent of how many MCMC steps have been taken.
Sharing `rng_` also violates the const contract of `predict_at` (which
is documented as pure/side-effect-free on MCMC state).

**Never** call `std::random_device{}()` in the body of `predict_at` -- R3
samples y_rep O(n_draws) times per call, and `random_device` is slow
and non-reproducible on macOS.

**Fix:** add `mutable std::mt19937_64 predict_rng_`, seed it once in the
constructor with `rng_seed ^ 0x9E3779B97F4A7C15ULL`, thread it into
every `impl_->predict_at(..., predict_rng_)` call.

### 14. Bijection sanity probes for `templated_bijection_1d`

**Trigger:** any cpp that wraps a custom user-supplied bijection in
`AI4BayesCode::rjmcmc_transforms::make_templated_bijection_1d(fwd,
inv)` and assigns the result to `rjmcmc_block_config::transform`.
Does NOT trigger for the identity-coordinate path (no `transform`),
the library 1D transforms (`identity_transform_1d`,
`diagonal_linear_transform_1d`, `diagonal_affine_transform_1d`), nor
for any block other than `rjmcmc_block`.

**What it checks (three numerical probes on a small grid of u
points, all derived from the SINGLE templated forward + inverse pair
the user wrote):**

1. **Round-trip residual** -- `|inv(fwd(u)) - u| < 1e-10` at every
   probe point. Catches typos in the user's analytic inverse.
2. **Jacobian non-singularity** -- `|dbeta/du| > 1e-12` at every probe
   point (auto-computed via reverse-mode autodiff on the templated
   forward instantiated at `autodiff::var`). Catches degenerate
   bijections (constant maps, pole points, sign flips that produce
   `det J <= 0`).
3. **Forward / reverse Jacobian inverse-pair** --
   `|fwd_J(u) * rev_J(T(u)) - 1| < 1e-10`. The bijection invariant.
   Catches inverse implementations that compute the WRONG inverse
   (a typo in the analytic inverse that happens to round-trip but
   not satisfy `J_fwd * J_rev = 1`).

**Why these three (and not the original "verify two bijection
implementations agree"):** the current design uses the SINGLE-template
pattern (one templated forward, instantiated by the framework at
both `double` and `autodiff::var`). The original "two function"
typo class is eliminated by construction -- there is no second
function. What can still go wrong is (a) a wrong analytic inverse,
or (b) a degenerate forward at the working point. Both are caught by
the three probes above.

**Mechanism (companion file pattern, mirroring Check #12):**

The validator writes a throwaway probe file in its own scratch
directory. The companion contains:

  - `#include` of the production cpp's templated `Forward` and
    `Inverse` types (or copies them inline if they are local types
    in the production cpp's anonymous namespace);
  - construction of the same `templated_bijection_1d` instance the
    production cpp uses;
  - a verify function that loops over a 10-point grid of u values
    spanning the bijection's working domain and asserts all three
    probes above.

The validator compiles the probe file, runs it, asserts all
`max_residual < tolerance`, and deletes the file before it returns.
The production cpp ships unchanged (no autodiff include in
production, no probe scaffolding visible to the user).

**Companion file template:**

```cpp
#include <armadillo>
#include "AI4BayesCode/rjmcmc_custom_bijection.hpp"
#include <cmath>
#include <iostream>

using AI4BayesCode::rjmcmc_transforms::make_templated_bijection_1d;
using AI4BayesCode::rjmcmc_transforms::check_roundtrip;
using AI4BayesCode::rjmcmc_transforms::check_jacobian_inverse_pair;

// Paste the production Forward / Inverse types verbatim:
struct UserForward {
    template <typename T>
    T operator()(T u) const { /* user code from production cpp */ }
};
struct UserInverse {
    double operator()(double beta) const { /* user code from production cpp */ }
};

// BACKEND-NEUTRAL throwaway: compiled and run directly (no Rcpp, no
// pybind), so it works under any backend. Deleted by the validator
// before it returns (PASS or FAIL).
int main() {
    auto bij = make_templated_bijection_1d(UserForward{}, UserInverse{});
    const double TOL_ROUND   = 1e-10;
    const double TOL_JAC_MIN = 1e-12;
    const double TOL_INVPAIR = 1e-10;
    // Probe grid: representative u values for the bijection's domain.
    // For unbounded R domain, use a logspaced grid in (-3, 3).
    arma::vec us = arma::linspace(-3.0, 3.0, 10);
    double max_round = 0.0, max_invpair = 0.0;
    double min_jac   = std::numeric_limits<double>::infinity();
    for (double u : us) {
        max_round   = std::max(max_round,   check_roundtrip(*bij, u));
        max_invpair = std::max(max_invpair, check_jacobian_inverse_pair(*bij, u));
        double beta;  double j = bij->apply_forward(u, beta);
        if (std::isfinite(j)) min_jac = std::min(min_jac, j);
    }
    bool pass = (max_round < TOL_ROUND) &&
                (min_jac   > TOL_JAC_MIN) &&
                (max_invpair < TOL_INVPAIR);
    std::printf("%s  max_round=%.3e  min_jac=%.3e  max_invpair=%.3e\n",
                pass ? "[BIJECTION PASS]" : "[BIJECTION FAIL]",
                max_round, min_jac, max_invpair);
    return pass ? 0 : 1;
}
```

**Failure routing at generation:**
- `max_round > 1e-10` -> user's Inverse is wrong. Check the analytic
  inverse formula matches the forward.
- `min_jac < 1e-12` -> forward is degenerate at some probe point
  (constant section, pole, sign flip). Re-derive forward.
- `max_invpair > 1e-10` -> forward and inverse disagree on the
  bijection invariant (`J_fwd * J_rev = 1`). Same root cause as
  round-trip failure or as a sign error in the inverse.

On any failure, the validator reports the failing probe and its residuals;
the generator fixes the bijection and a new validator runs again from L1
(Sec.0.5).

**Joint blocks / multi-dim bijections:** Out of scope at this version.
`templated_bijection_1d` is strictly 1D scalar. Multi-dim bijections
(e.g., split-merge for finite mixtures with unknown K) require a
distinct block class and are not yet shipped; if a future block
adds multi-dim support, sanity check generalises to `det J` non-
singularity and the multi-dim inverse-pair invariant.

### 18. Dense metric justification + pilot scaling

**Trigger:** any cpp file with `cfg.use_dense_metric = true` on a
`joint_nuts_block_config`.

**Default policy (2026-06-20): prefer diagonal; escalate to dense on diagnostics;
escalate to 3-phase only at extreme cond.** This is GUIDANCE -- if diagnostics
disagree with the heuristic, follow the diagnostics and re-tune. The recommended
default for any new / unknown joint model is DIAGONAL + single-pilot warmup --
cheapest, and best whenever diagonal suffices (the common case). Escalate by
MEASURING, not predicting (do NOT gate on a `cond(R)` threshold -- it is dimension-
dependent and not calibratable from limited data):

0. EXCEPTION -- a reduced-rank BASIS SMOOTHER (spline / HSGP / ICAR) sets
   `use_dense_metric = true` FROM THE START; overlapping bases make the
   coefficients correlated by construction, so the diagonal step is skipped rather
   than escalated from. Measured on `BSplineRegression`: diagonal rank-R-hat
   1.0288 / ess_ratio 0.0059 vs dense 1.0017 / 0.3488 (59x ESS, 3.6x faster). This
   is the ONE family where speculative dense is correct; do NOT generalize it.
1. For every other model, enable `use_dense_metric = true` ONLY when runtime
   validation (R2/R3) shows diagonal is inadequate -- R-hat > 1.01, low ESS, max-tree-depth saturation, or
   low E-BFMI (the signature of a correlation ridge a diagonal metric cannot
   rotate away). **Dense + single-pilot is the right next step** and resolves the
   large majority of correlated targets (broad 31-model corpus: converges to
   cond 609; 5-23x faster keep-phase ESS/s than dense+3-phase -- so do NOT reach
   for 3-phase first). Only DENSE is genuinely REQUIRED (not just faster) when
   correlation is so strong any axis-aligned metric fails to converge.
2. Add `use_three_phase_warmup = true` ONLY if dense + single-pilot ITSELF fails
   to converge -- the rare extreme-cond bootstrap failure (8D equicorr rho=.999
   cond~=8000: single-pilot 0/8 vs 3-phase 8/8). Extreme cond is usually a
   reparameterization smell -- prefer reparameterizing.

The ONE firm, code-enforced rule:
- **NEVER set `use_three_phase_warmup = true` with a DIAGONAL metric** -- 3-phase
  under-tunes the step on diagonal (~38x worse ESS/s on pl2); the code gates
  3-phase to dense-only.
Full decision table + escalation ladder: system_design.md Sec.13 "Metric + warmup decision".

**Why a single pilot can still go wrong (and when 3-phase is the cure):** a
single-pilot dense metric is single-shot Welford adaptation -- no windowed self-
correction. It is the fast default and reliable at realistic cond, but a BAD pilot
estimate freezes the chain (the mass matrix is fixed after the pilot): this happens
at EXTREME cond, when the pilot hasn't explored the support, or on a non-Gaussian
posterior where sample covariance is the wrong statistic. That extreme-cond case is
exactly where 3-phase's Stan-style 5-window adaptation (v1.2, 2026-06-03) pays off --
escalate per step 2, OR reparameterize; Check #18's single-shot concern is relaxed
for the three-phase path. Pilot quality wants (a) length scaling with `d^2`, (b) the
pilot exploring full support before the metric is fixed, (c) near-Gaussian posterior.
The bigger real-world risk, though, is enabling dense SPECULATIVELY when diagonal
would do. 2026-05-01 retrospective on a piecewise-trend time-series model: codegen
turned dense on by guess on an 11-dim posterior; 70% of sim1 replicates failed
(`rhat_max ~= 2.23`, `ess_bulk_AI_min = NA` -- chain stuck under a frozen mass matrix
from a 500-iter pilot), while Stan + DIAGONAL + 20k warmup recovered truth at 88%
coverage on the same data. Every L2 (13/13) and L3 R1/R2/R3 single-dataset gate
passed before sim1 caught it. LESSON: don't enable dense speculatively -- start
diagonal, escalate on diagnostics.

**Static review -- all four must hold:**

1. **Inline justification comment** within 20 lines above the
   `cfg.use_dense_metric = true` line:
   ```
   // Sampling note: <plain reason this model needs the richer metric>.
   ```
   The delivered comment is plain language only (e.g. "// Sampling note:
   the group mean and the raw effects are strongly correlated, so the
   sampler uses a full covariance metric."). The check number and the
   measured evidence (R-hat / ess_ratio before, from the earlier
   validator report (Sec.0.2), and after, from this run's L3, at which
   budget) go in the validator's report, never in the shipped file.
   Acceptable reasons:
   - **Reparameterization explored and ruled out** (preferred fix
     for anisotropy; see `codegen_cpp.md` Sec.4a "Metric choice: prefer the adapted DIAGONAL
     metric" ("Dense metric: opt-in
     only"). E.g., "non-centered hierarchical tried, group-level
     R-hat 1.4 on tau at 20k+20k".
   - **Documented R-hat failure on joint+diagonal at extended
     budget.** E.g., "joint+diagonal 20k warmup gave max R-hat 1.6
     on a representative dataset; dense improves to 1.02 at the
     same budget". Cite dataset / parameter / budget.
   - **Posterior class known to be intrinsically anisotropic.**
     E.g., "GP banana ridge per `codegen_priors.md Sec.2b`". Cite the
     documentation. **NOTE -- a CENTERED scale-governed hierarchical
     effect is NOT a valid dense justification:** without the
     `// Sampling note:` line of Check #24(a) (a data property, e.g. many
     observations per group) it is a hard Check #24(a) FAIL, and the fix
     is non-centered reparameterization (NCR), not dense metric. Dense
     cannot rescue a funnel that freezes under any static metric (a centered
     scale-governed hierarchical model -> ESS=NA; joint_nuts_failure.md
     Mode-1). Do NOT keep a centered
     scale-governed effect and justify it with dense.

2. **Pilot scaling** -- `cfg.dense_metric_pilot_iters >= max(2000,
   100 * d)` where `d = sum(s.dim for s in cfg.sub_params)`. The
   default `200` is undersized for any d >= 5. For an 11-dim joint
   block, that's `max(2000, 1100) = 2000`.

3. **Warmup overhead** -- `cfg.n_warmup_first_call >=
   cfg.dense_metric_pilot_iters + 1000`. Step-size dual averaging
   under the new dense metric needs space.

4. **Adapt iters** -- `cfg.dense_metric_adapt_iters >= 2000`.
   Single-shot adaptation cannot recover from a bad initial
   estimate.

**Failure routing:**
- Missing justification (1) -> most likely speculative dense; flip
  to `use_dense_metric = false` and ship with diagonal. If R2 then
  passes at 4k+4k, dense was unnecessary.
- Undersized (2)/(3)/(4) -> bump to the minimum. The warmup overhead
  is non-trivial (10k-20k iter for high-d joints) but is the actual
  cost of dense metric being correct.

**Limits of static review:** cannot verify the *substance* of the
justification -- the agent's claim "non-centered was tried" is taken
at face value. The companion mitigation is in `codegen_cpp.md Sec.4a`
(Sec.4a, "Metric choice: prefer the adapted DIAGONAL metric") which
constrains codegen-time policy.
Cannot detect Welford-inversion failures at runtime; those manifest
as `ess_bulk = NA` in Layer 3 R2, and the validator should treat
any Layer 3 R2 stall accompanied by `use_dense_metric = true` as
automatic dense-metric escalation back to this check.

---

### 19. Vectorized gradient computation (BLAS compliance -- Sec.6.1)

**Trigger:** any `nuts_block` / `joint_nuts_block`
whose log-density lambda reads a design matrix from `ctx` (key `X`,
`X_flat`, `X_mat`, or any equivalent flat / matrix design key).

**Why:** the natural-scale log-density and gradient run inside every
NUTS leapfrog step (~10-100 calls per MCMC step). A scalar nested
`for (i) for (j) X_flat[i + j * N] * beta[j]` rather than a BLAS gemv
`X * beta` is 10-50x slower at typical GLM dimensions. Concrete
observed gap on a small (N ~= 80, p ~= 7) Bernoulli logistic GLM:
scalar-loop AI ~46s vs Stan `bernoulli_logit_glm` ~4s -- an 11x gap
entirely from this rule being violated. See `codegen_cpp.md Sec.6.1` for
the per-family templates and the joint case.

**What to look for** (static grep inside the `wrap(...)` lambda body
ONLY -- NOT inside `register_stochastic_refresher` /
`register_refresher` / `rjmcmc_block::continuous_update` hooks, which
are cold paths or per-coefficient by contract):

```cpp
// ANTI-PATTERN -- fail the check
for (size_t i = 0; i < N; ++i) {
    double xb = 0.0;
    for (size_t j = 0; j < p; ++j)
        xb += X_flat[i + j * N] * beta[j];     // <-- inner scalar loop
    ...
    for (size_t j = 0; j < p; ++j)
        (*grad_nat)[j] += resid * X_flat[i + j * N];   // <-- inner scalar loop
}
```

Replace with `arma::vec eta = X * beta` / `*grad = X.t() * (y - mu)`
or the full joint pattern in `codegen_cpp.md Sec.6.1` "Joint case".

**Acceptable exceptions (must be one of):**

1. **Irregular gather / scatter** -- the outer scalar loop indexes via
   a per-observation lookup vector matching regex
   `[a-z_][a-z0-9_]*_idx\[` (e.g., `g_idx[n]`, `cluster_idx[n]`,
   `time_idx[n]`). Pattern: `u_n[n] = u[g_idx[n]]` (gather),
   `(*grad)[1+p+g_idx[n]] += g_mu[n]` (scatter). These cannot be
   vectorized via BLAS; scalar is correct. No justification comment
   required -- the `_idx[` pattern is self-documenting.

2. **Inline justification comment** within 5 lines above the loop:
   ```
   // Sampling note: <plain reason the scalar loop is kept>.
   ```
   Plain language only -- no check number in the delivered file; the
   Check #19 exception is recorded in the L2 verdict table.
   Acceptable reasons:
   - Per-coefficient slicing in an `rjmcmc_block` `continuous_update`
     hook (per-`j` `xtx_j` / `xtr_j` accumulation); but the hook
     itself is excluded by the trigger, so this exception applies
     only if the same code is mistakenly placed in the main
     log-density lambda.
   - Custom likelihood whose per-observation contribution is non-
     linear in a way arma's elementwise primitives cannot express
     (rare -- first try `arma::exp`, `arma::log1p`, `arma::clamp`).

**Failure routing:**
- Bare nested loop without exception (1) or comment (2) -> rewrite
  per `codegen_cpp.md Sec.6.1` per-family or joint template.
- Comment present but unsupported reason -> reject; either find a
  BLAS form or replace the reason with one of the acceptable ones.
- Slow per-iteration gradient observed in a sim1 run (e.g., AI
  10x slower than Stan reference at same N/p) accompanied by a
  passing #19 -> escalate to look for the second anti-pattern in
  `codegen_cpp.md Sec.6.1` "Elementwise helper functions" (helpers
  that hide a scalar loop inside an `arma::vec`-returning wrapper).

**What this check does NOT cover:**
- Cold-path stochastic refreshers (y_rep): per-iteration RNG sampling
  is naturally scalar; not a Sec.6.1 violation.
- Helper functions like `softplus_vec` / `sigmoid_vec` that are
  scalar loops in disguise -- that's a separate `codegen_cpp.md Sec.6.1`
  "Elementwise helper functions" rule, enforced at codegen time
  rather than via static greppable pattern.

---

### 20. n_warmup_per_step must stay 0

**Trigger:** any `nuts_block_config` or `joint_nuts_block_config` in the generated cpp.

**Why:** setting `cfg.n_warmup_per_step > 0` re-enables a chain-state
corruption mechanism that the 2026-04-12 mcmclib NUTS bugfix removed
("n_adapt_draws included kept draws, causing ongoing adaptation during
sampling. Fix: n_warmup_per_step default changed from 20 to 0.
Variance now correct across all dimensions"). With ongoing adaptation,
dual averaging is recomputed against the same draws being kept in the
chain, violating detailed balance AND progressively shrinking the step
size into a region the chain cannot leave. **Runtime symptom:** sim1
reports `rhat_max ~= 2.2`, `ess_bulk_AI ~= NA / single digits`, AI
walltime SHORTER than Stan's because the locked chain does almost no
tree exploration. L3 single-dataset checks PASS because the agent's
calibration init (per-county OLS, balanced floor, etc.) lands the chain
in a friendly region; sim1 cross-dataset checks FAIL catastrophically.

This check is the safety net. The codegen-time prevention is in
`skills/codegen.md` Hard Rules + `skills/block_catalogue/nuts_block.md`
"Configuration discipline" + the doc comment in
`include/AI4BayesCode/nuts_block.hpp`. If those have been read, this
check should never fire.

**What to look for** (static grep, anywhere in the generated cpp):

```cpp
// ANTI-PATTERN -- fail the check
cfg.n_warmup_per_step = 5;       // any non-zero literal
cfg.n_warmup_per_step = 10u;
cfg.n_warmup_per_step   = 20;
```

The agent's older justifying language ("5-8% variance bias acceptable
per nuts_block docs") is no longer accurate -- that comment in
`nuts_block.hpp` predated the 2026-04-12 bugfix and has been rewritten.
A regen reading the current header will not produce that text.

**Acceptable in production examples: NONE.** No code-gen agent should
ever write `cfg.n_warmup_per_step = <non-zero>`. If a sigma block
keeps rejecting at the default 0 (the symptom that tempted the
override), the actual problem is a non-centered hierarchical funnel --
fix it methodologically:
1. `joint_nuts_block` over `(sigma_*, z_*)` per
   `codegen_cpp.md Sec.4a` row "scale + raw effect, non-centered".
2. Bump `n_warmup_first_call` to 1500-3000.
3. Better init via OLS / method of moments in the wrapper constructor.

**Failure routing:**
- Any non-zero literal -> flip to 0 and apply one of the (1)-(3) fixes
  above for whatever underlying problem motivated the override.
- If the AI cited "rejection lock-up at n_warmup_per_step = 0" in the
  code or session log -> diagnose the funnel; do not paper over it.
- An override is system-design work, NOT code-gen work. If a future
  legitimate use case appears, the system-design audit must demonstrate
  R-hat parity at sim1 cross-dataset scale (NOT just L3 single-dataset)
  before this rule is relaxed.

**Limits of static review:** cannot detect the runtime symptom directly
-- the chain corruption manifests as catastrophic rhat in sim1, which is
only visible from execution. The static grep is the correctness gate
because the failure mode is so well-characterized that any non-zero
override IS a violation regardless of context.

### 21. VI block contract conformance

**Trigger:** any `vi_block` subclass (`mean_field_gaussian_vi_block`,
`full_rank_gaussian_vi_block`, future VI blocks) referenced anywhere
in the generated `.cpp`'s `composite_block::add_child(...)` calls.

**Static review on the generated `.cpp`** -- verify all four
sub-points:

**(a) Class inheritance + engine_kind() override.** Every VI block
class derives from `vi_block`, not directly from `block_sampler`, and
overrides `engine_kind() const noexcept` to return
`engine_kind_t::VI`. Verify by grep:

```bash
grep -nE 'class .*: public vi_block' include/AI4BayesCode/<new_block>.hpp
grep -nE 'engine_kind\(\)\s*const' include/AI4BayesCode/<new_block>.hpp
```

The `vi_block` base provides the default override, so a subclass that
doesn't re-override inherits `VI` correctly. A subclass that overrides
to return `MCMC` is a contract violation -- fail.

**(b) Composite writes q-SAMPLE, not q-mean, to shared_data after
step().** This is the Sec.18.4 correctness invariant: if a VI block writes
its `current()` (q-mean) instead of `current_sample(rng)` (q-sample) to
shared_data after each step, hybrid MCMC siblings reading that key see
a point estimate and silently underestimate their own posterior
variance. The composite's per-block step loop must contain (for VI
children only):

```cpp
// inside composite_block::step(), after child->step(rng):
if (child->engine_kind() == engine_kind_t::VI) {
    auto* vi_child = dynamic_cast<vi_block*>(child.get());
    data_.set(vi_child->name(), vi_child->current_sample(rng));
} else {
    data_.set(child->name(), child->current());
}
```

Equivalent dispatch via virtual `write_to_shared_data(rng, data_)` is
also acceptable as long as the VI subclass override writes a fresh
q-sample, never the q-mean. Verify by reading the relevant
`composite_block.hpp` step-loop body OR (if `composite_block` is
unchanged and the framework dispatches via a virtual hook) the new
VI block's hook implementation.

**(c) get_history() shape for VI children.** Tier A wrapper's
`get_history()` returns a `history_map` (name -> arma::mat): every entry a
matrix, all with one row per sweep (R1). For each VI child `<name>`, the
library block supplies two entries after the first recorded sweep (before
it, only `<name>`, with the fallback row: the q-mean, or phi for a
categorical block):

- `<name>`: the per-sweep q-draws the composite wrote to shared_data;
- `<name>__vi_history`: the optimizer trajectory, one row per sweep,
  columns `[elbo, gamma, epoch, <q parameters>, final_khat]`
  (`<q parameters>`: `mu, log_sd` for mean-field, `mu` and the packed
  Cholesky factor for full-rank, `eta, phi` for categorical; `final_khat` in
  the last column, the same value in every row, NaN before SKL
  termination).

The `<name>__vi_history` rows are NOT a posterior-draw matrix. The
draws-over-an-optimization-path are NOT posterior samples -- q is
changing as lambda updates, so concatenating them is not a valid sample.
Verify the wrapper's `get_history()` passes both entries through from
`impl_->get_history()` and adds no list-valued or metadata entry.

**(d) set_current(list(...)) dispatcher routes VI keys correctly.**
For each VI child named `<param>`:
- `list(<param> = value)` -> calls `vi_child->set_current(value)` with the
  natural-scale value of length `dim()` (sets mu = unconstrain(value);
  log_sd / L unchanged)
- `list(<param>_mean = mu_vec, <param>_log_sd = ls_vec)` -> calls
  `vi_child->set_variational_state(mu_vec, ls_vec)` (mean + log_sd)
- Unknown keys ignored with ONE warning
  (`ai4b::warn_ignored_set_current_keys`) that names them and lists the
  accepted keys (R1 set_current (4))
- Keys a mean-field VI block cannot take (`<param>_chol_diag`) are
  ignored with the same warning

**Common failure modes:**

- Composite writes `current()` instead of `current_sample(rng)` ->
  Tier B implementation works fine standalone but breaks the moment a
  user composes the VI block with an MCMC sibling. Silent.
- `get_history()` returns the optimizer trajectory (e.g., mu_t over t)
  under the bare `<name>` key -> users interpret it as a posterior
  sample and produce wrong inference downstream. Silent.
- Subclass overrides `engine_kind()` to return `MCMC` because the
  developer thought "engine_kind is for composite dispatch only,
  the block itself is just a kind of leaf" -> composite then writes
  q-mean and you have the (b) bug.

**Fix:** apply the Sec.18.4 invariant. If composite_block's step loop
already handles `if (engine_kind == VI)` correctly (Phase 2 work),
subclasses just have to derive from `vi_block` and not re-override
`engine_kind()`.

### 22. VI optimizer = RAABBVI by default

**Trigger:** any `vi_block` subclass referenced in the wrapper.

**Static review on the generated `.cpp`** + the block's header:

A VI block must use `vi_optimizer::raabbvi_config` + `avgAdam_step` +
`skl_terminate` (header-only, `include/AI4BayesCode/vi_optimizer.hpp`)
as its default step engine. Specifically, all four ingredients must
be present:

1. **avgAdam** (not plain Adam): squared-gradient denominator uses
   cumulative average, not EMA. Verify in the optimizer struct's
   update body: a counter `t_total` divides the running squared-
   gradient sum.
2. **Polyak-Ruppert iterate averaging**: the optimizer maintains a
   running average `lambda_bar_gamma` of the iterates within each
   learning-rate epoch gamma, separate from the raw `lambda`.
3. **Fixed-length gamma epochs (v1)**: `inner_iter_per_epoch` steps
   (default 200) per learning rate, then gamma shrinks; R-hat-based
   detection is v2.
4. **RSKL termination (v1)**: RSKL = SKL(lambda-bar_k, lambda-bar_{k-1}) /
   SKL(lambda-bar_k, lambda-bar_0) < tau (default 0.1) terminates; the RI
   factor is v2.

**Rejected as VI defaults**:
- Plain stochastic gradient descent -- known-bad for VI; ELBO is
  noisy and curvature is heterogeneous across coordinates.
- Adam-with-defaults (beta_1=0.9, beta_2=0.999, epsilon=1e-8) -- Welandawe 2022
  documents this as fragile in VI; the EMA-based denominator causes
  lambda-bar_gamma to drift even at high t. avgAdam is the explicit fix.
- Kucukelbir 2017's ELBO-window step-size heuristic -- the original
  ADVI paper's schedule; known-brittle in modern practice. RAABBVI
  is the principled replacement.

**Permitted exceptions (must document in the block header):**
- A future conjugate VI block with closed-form natural-parameter
  updates does NOT need RAABBVI (it's not doing SGD). Document this
  in the block header and explain why.
- A pedagogical TOY block (no R binding, no shipped use case) may
  use Adam for didactic simplicity. Document it as TOY. Out of v1
  scope but may appear in tests.

**Verify by grep on the VI block's `.hpp` AND the wrapper `.cpp`:**

```bash
# vi_block subclass must reference vi_optimizer (raabbvi_config, avgAdam_step, skl_terminate)
grep -nE 'vi_optimizer|raabbvi' include/AI4BayesCode/<vi_block>.hpp

# No plain Adam/SGD/ELBO-window in the block's update body
grep -nE 'plain_adam|plain_sgd|elbo_window' include/AI4BayesCode/<vi_block>.hpp
# (above should return nothing -- all updates go through vi_optimizer)
```

**Common failure modes:**

- A developer copy-pastes an Adam update from PyTorch examples ->
  "fragile in VI" bug; SKL termination never triggers because EMA
  denominator never quite stabilises.
- A developer hardcodes a gamma schedule (e.g., gamma_t = gamma_0 / (1+t/100))
  thinking "this is simpler than RAABBVI" -> schedules that work for
  one model fail for another; the whole point of RAABBVI is being
  data-adaptive.

**Fix:** route the update through the library's `vi_optimizer` struct;
do not reinvent the step-size logic.

---

### 23. readapt_NUTS state-preservation + RNG separation

RUNTIME NOTE: the behavioural half of this check -- calling `readapt_NUTS`
and verifying chain state is unchanged, and that the method is bound iff a
NUTS-family child exists -- is executed by R1's member-function conformance
sweep, not here. What remains at L2 is the STATIC half: the separate RNG
stream and the binding macros in the source. Never mark the behavioural half
PASS from static reasoning.

**Trigger:** Any wrapper whose composite CONTAINS at least one child whose
`supports_readapt()` is true: a `nuts_block`, a `joint_nuts_block`, or a block
that owns a NUTS kernel and overrides `supports_readapt()`
(`composite_block::any_child_supports_readapt()`). This is a property of the
MODEL, not of the bindings, and the distinction is load-bearing.

An earlier wording made "exposes readapt_NUTS" and "contains a NUTS child"
interchangeable. They are not: a wrapper that contains a NUTS kernel but
FORGETS to bind readapt_NUTS satisfies the second and fails the first, so
reading the trigger off the bindings made the check vanish for exactly the
model that needed it -- the omission cancelled its own detection. Decide the
trigger from the composite's children, never from the method list.

**(0) The method must be there. Every model with such a child exposes
`readapt_NUTS`. No exception.** A NUTS chain that cannot be re-adapted cannot
be used online or sequentially, and the caller has no way to discover that
except by the method being absent. A missing binding is a FAIL of this check,
never an N/A.

Both arities must be bound -- `(int, bool, int)` and
`(int, bool, int, double)` -- by `AI4BAYESCODE_BIND_READAPT_NUTS(<ClassName>)`
or by separate `.method("readapt_NUTS", ...)` overloads with explicit
casts, because Rcpp modules dispatch on arity and IGNORE C++ default
arguments; in PYBIND11_MODULE by `AI4BAYESCODE_PYBIND_READAPT_NUTS(<ClassName>)`
or one `.def` with the four keyword arguments. Note this is why the binding cannot live in
`AI4BAYESCODE_BIND_KERNEL_CONTROL`: that macro is unconditional and every
wrapper inherits freeze/unfreeze/get_frozen/clear_history from `kernel_control_mixin`,
whereas `readapt_NUTS` exists only on the models that have a NUTS kernel
(16 of the 43 shipped examples) and needs the concrete class name in its
casts. Bind it in each model's RCPP_MODULE block.

**Sub-checks** -- (a) and (b) are static (L2); (c) is runtime (R1). All
must pass:

**(a) State preservation -- static review.** The wrapper's
`readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept)`
body forwards to `impl_->readapt_NUTS(n, reset, readapt_rng_, ...)`:
`composite_block::readapt_NUTS` runs each NUTS child's readapt, and each
NUTS child restores its own chain state at the end of it ("Compositional
behavior" below). Wrapper state outside `impl_` that the body changes is
snapshotted BEFORE the n iterations and restored AFTER them. A body that
does not forward to `impl_->readapt_NUTS`, or that calls `step()` or writes
`shared_data` itself, FAILS.

No exception. The entire point of `readapt_NUTS` is that the chain
state is preserved bitwise across the call; the criterion is the bitwise
R1 test (c). `composite_block` has no `snapshot_state()` /
`restore_state()` API, and the body calls none.

**(b) RNG separation -- static grep.** Every RNG-consuming
operation inside `readapt_NUTS` must use `readapt_rng_`, NOT
`rng_` (which would advance the MCMC trajectory and break
`step()` reproducibility) or `predict_rng_` (which would
contaminate `predict_at`). Grep:

```
grep -nwE "rng_|predict_rng_" examples/<ClassName>.cpp |
  grep -A 0 "readapt_NUTS"      # must return zero matches; -w: readapt_rng_ is no match
```

The wrapper's `readapt_NUTS` body should reference ONLY
`readapt_rng_`. See `system_design.md Sec.8` for the three-RNG
discipline.

**(c) R-level round-trip test -- runtime.** The validator's R1 script
(Sec.0.3) includes the following bitwise identity test (or a test of
equivalent form):

```r
m <- new(<ClassName>, ...)
for (i in 1:10) m$step(1L)             # advance to a non-init state
s_before <- by_name(m$get_current())   # by_name, hist_rows: R1 script code
h_before <- hist_rows(m)
m$readapt_NUTS(500L, FALSE, -1L)   # all three: Rcpp ignores C++ defaults
s_after  <- by_name(m$get_current())
stopifnot(identical(s_before, s_after),
          identical(h_before, hist_rows(m)))   # no history row added
```

`identical()` is bitwise -- no floating-point tolerance -- because
restore-from-snapshot is a pure assignment, NOT a re-derivation.
If the test fails, a NUTS child's end-of-readapt restore, or the restore
of wrapper state outside `impl_`, is incomplete
(missing keys, wrong order, partial restore, etc.).

**Why this check exists**

`readapt_NUTS` is a member of the kernel-control R-level method
category (interface.md Sec.1 amendment; see also Check #26).
Three easy implementation bugs all produce silently-wrong samplers
that the existing Layer-3 R-hat / ESS / LOO suite does not catch:

1. **Forgetting to restore state.** The chain advances n steps
   without being recorded in `get_history()`, leaving the user's
   subsequent `step()` and `get_history()` mismatched --
   downstream R-hat is computed on a chain that has a hidden
   "jump" the user can't see.
2. **Re-using `rng_` inside.** `step()`'s downstream RNG draws
   shift; a user who calls `readapt_NUTS` mid-chain finds that
   the SAME seed now produces DIFFERENT samples after a single
   `readapt_NUTS` call -- destroys reproducibility for sequential-
   update workflows.
3. **Re-using `predict_rng_` for symmetry.** Posterior-predictive
   diagnostics shift after a `readapt_NUTS` call; LOO Pareto-k
   estimates and Bayesian p-values change without the user
   touching the model -- debugging this leads to dead-end
   hypotheses.

The grep + R test combination catches all three at validator
time, before the sampler ships.

**Compositional behavior (informational, not checked here)**

`composite_block::readapt_NUTS(n, reset, rng)` iterates children;
each block reports `supports_readapt()`. NUTS-family blocks
return `true` and run their per-block readapt; all other block
families inherit `supports_readapt() == false` and are silently
skipped. **Additionally, any child with `is_frozen() == true` is
skipped regardless of family** -- freezing a NUTS-family child
(via `m$freeze(...)`, Check #26) suppresses both its `step()` and
its `readapt_NUTS()`. Validator does NOT check this dispatch logic --
it's covered by `composite_block`'s own unit tests in `tests/`. The
wrapper-level audit above only ensures the `readapt_NUTS` body is
correctly built.

---

### 24. Joint-NUTS pathology pre-flight (funnel NCR + constraint kind + lambda completeness)

**Trigger:** the generated cpp constructs a `joint_nuts_block`.

One combined static check with three sub-audits. See
`skills/joint_nuts_failure.md` for the failure modes, the NCR recipe, and
the escalation ladder.

**(a) Funnel NCR verification.** If the prompt declares a hierarchical
funnel -- a positive scale parameter (tau, sigma) governing the spread of raw
effects (`raw_j ~ Normal(*, scale)`) -- the cpp MUST use the non-centered
form, the default for every scale-governed random effect (one exception,
the Sampling note below): a standardized `eta_j` sub-param (`REAL`) plus a DETERMINISTIC
`theta_j := loc + scale * eta_j` computed inside the log-density (and/or a
refresher), NOT a centered `theta_j ~ Normal(loc, scale)` sub-param.
Static check: inspect the joint `sub_params` + log-density for the centered
pattern; FAIL if a scale-governed effect is sampled centered or partially
non-centered with no line `// Sampling note: <reason>` within the 20 lines
above the code that declares that level (its slot in the joint log-density
layout or its block), the reason stating the data property (e.g. many
observations per group). Rationale:
centered + joint NUTS FREEZES on the funnel (empirically a centered
scale-governed hierarchical model -> random-effect ESS = NA and R-hat
blows up; the non-centered form is the verified fix). Fix:
`joint_nuts_failure.md` Mode 1.

  **Parameterization comes from the PROMPT SPEC, never from the model/file
  NAME.** The prompt specifies a MODEL (`theta_j ~ Normal(mu, tau)`);
  centered vs non-centered are the SAME posterior in different sampler
  coordinates, so NCR is a sampler-level choice, not part of the model. If
  the funnel pattern matches, NCR is MANDATORY regardless of what the model
  is called (the Sampling-note exception above requires a data property,
  never a name) -- a name (or filename) containing "centered" is NOT a spec
  instruction to sample centered and is NOT a valid reason to skip NCR.
  FAIL any 24(a) waiver whose justification is "the name asks for centered"
  (or similar name-derived reasoning): re-read the prompt's math; if it is a
  weak-data funnel, require the non-centered form. (This closes a real
  codegen failure: a funnel model whose name contained "centered" was left
  centered on that basis, froze at random-effect ESS ~ single digits, and
  disagreed with the reference posterior while 2-chain within-AI R-hat still
  looked fine.)

**(b) Constraint-kind consistency.** Each sub-param's `joint_constraint`
must match the prompt's declared support: a positive scale -> `POSITIVE`; a
real mean / effect / coefficient -> `REAL` (the diagonal of a lower-triangular
factor-loading matrix -> `POSITIVE` under the default identification of
`joint_nuts_failure.md` Form E). Static match against the prompt.
FAIL on mismatch (e.g. a variance declared `REAL` would be sampled
unconstrained and admit negative draws). The block adds each POSITIVE
slice's `log|Jacobian|` via `constraints::positive::wrap` -- so the user's
log-density stays natural-scale (Check #5 still forbids a hand-written
`+ log(scale)`).

**(c) Lambda completeness.** Every declared sub-parameter slice is READ
inside the joint natural-scale log-density (indexed at its offset in the
concatenated input). A sub-param that is never read = silent prior-only
sampling of that parameter. Static check: each sub_param offset is indexed
in the log-density body.

**Failure action:** FAIL_L2 with the specific sub-cause (a / b / c).

**Relationship to other checks:** #11 (joint-slice alignment) audits the
offset arithmetic and is unchanged; #24 adds the pathology pre-flight on
top. When the cpp uses `joint_nuts_block`, #24 failures often masquerade as
#1 (wrong parameterization) or #5 (Jacobian) at runtime -- audit #24 first.

---

### 25. Trans-dimensional / Dirac-spike must use `rjmcmc_block`

**Trigger:** the model is classified `codegen_priors.md Sec.3a` **Class 2b**
(Dirac point-mass spike-and-slab: `beta_j` is EXACTLY 0 when `gamma_j = 0`,
not a tight Gaussian) **or Class 4** (the parameter-space dimension is itself
a random variable -- unknown # components / change-points / basis functions,
non-BNP). In both, the posterior support is a **union of manifolds of
different dimension**, so NUTS/HMC and fixed-dim Gibbs are not merely slow --
they target the **wrong** posterior (Tier-0 correctness, not efficiency).

**What it enforces:** the spike/selection parameters (`(gamma, beta)`, or the
dimension-indexing parameters) MUST be sampled by an `rjmcmc_block`. The
correct reference is `examples/SpikeSlabRJMCMC.cpp` (identity-coordinate, no
user Jacobian; `continuous_update` hook for mixing).

**The two failure modes this catches** (and WHY a static check is required):

- **(A) Reducible Gibbs** -- `binary_gibbs_block` (or any fixed-dim Gibbs) with
  `beta_j` forced to 0 in the spike state. The state space
  `{(0,0)}  U  {1}xR` is not a fixed-dim manifold; the chain is **not
  irreducible** -- the `gamma` indicator ratchets to all-active and FREEZES.
  Layer-3 R2 does not reliably detect this mode: once both chains hold the
  all-active `gamma`, its columns are constant and identical across chains,
  their R-hat / ESS are NA, and `diag_one` drops them (`na.rm`); the static
  catch is the reliable one.

- **(B) Marginalize-gamma-into-a-NUTS-lambda** -- integrating `gamma` out and
  putting the marginal on `beta_j` inside a `nuts_block` / `joint_nuts_block`
  lambda. The marginal prior is a **mixed Lebesgue + atomic measure**; NUTS
  cannot represent the Dirac atom, so it **silently samples the slab only** --
  the model effectively loses its exact sparsity. **This mode does NOT freeze
  and is NOT detectable at runtime: R-hat, ESS, and PSIS-LOO all stay clean
  (silent correctness bug).** This is the entire reason Check #25 exists as a
  STATIC check rather than relying on Layer-3 diagnostics.

**Static detection:** for a Class 2b/4 model, FAIL if the generated cpp does
NOT construct an `rjmcmc_block` over the spike/dimension parameters, OR if it
exhibits a mode-A signature (`*_gibbs_block` on the indicator + `beta=0`
assignment for the off state) or a mode-B signature (a NUTS/joint lambda whose
log-density does a `log-sum-exp` / mixture-marginalization over a 2-component
prior one of whose components is a point mass / the integrated-out indicator).

**Does NOT fire for Class 2a** (continuous spike-and-slab: both components have
positive Gaussian density). That target is fixed-dimensional and absolutely
continuous, so `binary_gibbs_block` + `nuts_block` (or the optional log-sum-exp
marginalization when the spike is pathologically tight) is CORRECT -- see Sec.3a
Class 2a. The discriminator is point-mass (Dirac) vs continuous, which is a
deliberate MODELING choice elicited at gen-time (Sec.3a), not guessed.

**Failure action:** FAIL_L2 -- "Class 2b/4 model sampled without rjmcmc_block;
this is reducible (mode A, freezes) or silently slab-only (mode B, passes all
runtime diagnostics). Route via Sec.3a Class 2b/4 -> rjmcmc_block."

**Relationship to other checks:** complements Layer-3 R2 (blind to mode B, and
to mode A once both chains hold the same all-active `gamma`) and R2.s (which
handles R-hat *exclusion* once the Dirac spike is sampled CORRECTLY by
rjmcmc). #25 is the only line of defense against mode B and the only reliable
one against mode A.

---

### 26. Kernel-control conformance (freeze / unfreeze / get_frozen / clear_history)

RUNTIME NOTE: sub-checks (b), (c) and (d) below are runtime tests; they are
executed by R1's member-function conformance sweep, not as L2 steps. What
remains at L2 is (a), the static presence grep. Never mark (b)-(d) PASS from
static reasoning.

**Trigger:** EVERY wrapper. Kernel-control is a universal category per
interface.md Sec.1 -- every user-facing wrapper class MUST expose
`freeze` / `unfreeze` / `get_frozen` / `clear_history`.

**Four sub-checks** -- (a) is static (L2); (b)-(d) are runtime (R1). All
must pass:

**(a) Presence -- static grep.** The wrapper's RCPP_MODULE MUST contain
`.method("freeze", ...)`, `.method("unfreeze", ...)`,
`.method("get_frozen", ...)` and `.method("clear_history", ...)`.
Equivalently, the wrapper source MUST include either explicit `.method(`
lines OR the `AI4BAYESCODE_BIND_KERNEL_CONTROL(ClassName)` macro from
`include/AI4BayesCode/kernel_control_mixin.hpp`. Missing any of the
four -> FAIL. Companion pybind check: PYBIND11_MODULE MUST include the
corresponding `.def(...)` lines OR the
`AI4BAYESCODE_PYBIND_KERNEL_CONTROL(ClassName)` macro.

Grep:

```
grep -E '\.method\("freeze"|\.method\("unfreeze"|\.method\("get_frozen"|\.method\("clear_history"|AI4BAYESCODE_BIND_KERNEL_CONTROL' \
     examples/<ClassName>.cpp   # must find all four (or the macro)
grep -E '\.def\("freeze"|\.def\("unfreeze"|\.def\("get_frozen"|\.def\("clear_history"|AI4BAYESCODE_PYBIND_KERNEL_CONTROL' \
     examples/<ClassName>.cpp   # must find all four (or the macro)
```

**(b) Whitelist / blacklist gate -- runtime R test.** The validator's R1
script (Sec.0.3) includes:

```r
m <- new(<ClassName>, ...)

# freeze() on unknown name -> hard error
res <- tryCatch(m$freeze("this_block_does_not_exist"), error = identity)
stopifnot(inherits(res, "error"))

# freeze(character(0)) -> hard error
res <- tryCatch(m$freeze(character(0)), error = identity)
stopifnot(inherits(res, "error"))

# freeze() no-arg -> hard error (Rcpp arg-count)
res <- tryCatch(m$freeze(), error = identity)
stopifnot(inherits(res, "error"))
```

If the composite contains any block from the freeze BLACKLIST (every
child whose `supports_freeze()` is false: `bart_block` / `genbart_block` /
`softbart_block` / `hmm_block` / any `vi_block` subclass),
the R1 script ALSO asserts:

```r
res <- tryCatch(m$freeze("<blacklist_block_name>"), error = identity)
stopifnot(inherits(res, "error"),
          grepl("not supported", conditionMessage(res)))
```

**(c) Idempotent refreeze warning -- runtime R test.** If the composite
contains at least one whitelisted block (nearly all do), the R1 script
includes:

```r
m$freeze("<whitelist_block_name>")
w <- warnings_of(m$freeze("<whitelist_block_name>"))   # warnings_of: R1 script code
stopifnot(any(grepl("already frozen", w, fixed = TRUE)))   # redundant refreeze warns

# state preserved across freeze + step(), on the get_current() keys of the
# block: its name; a joint_nuts_block's slot names; an rjmcmc_block's
# gamma_key and beta_key
keys   <- c("<get_current() keys of whitelist_block_name>")
before <- m$get_current()[keys]
m$step(1L)
after  <- m$get_current()[keys]
stopifnot(all(keys %in% names(before)), identical(before, after))  # frozen block's values unchanged

# unfreeze() with no arg = all
m$unfreeze()
stopifnot(length(m$get_frozen()) == 0L)
```

If the composite includes any `joint_nuts_block`, ALSO test slot-level
freeze:

```r
# joint_nuts_block("<joint_name>", slots = list(..., <slot_name>, ...))
m$set_current(list(<slot_name> = <value>))
m$freeze("<slot_name>")               # slot-level, NOT whole-block
stopifnot(identical(m$get_frozen(), "<joint_name>.<slot_name>"))   # canonical dot path
before <- m$get_current()[["<slot_name>"]]
m$step(1L)                             # remaining slots continue to sample jointly
after  <- m$get_current()[["<slot_name>"]]
stopifnot(identical(before, after))    # slot pinned, whole block not frozen
m$unfreeze()
```

**Adapted-metric pilot regression guard (REQUIRED when the `joint_nuts_block`
uses an adapted metric -- `use_dense_metric` / `use_diagonal_metric` /
`auto_select_metric` / `use_three_phase_warmup`).** The frozen-slot hold above
can pass trivially if `m` was already stepped, because the metric-adaptation
pilot then ran BEFORE the freeze (the main step() path restores frozen coords,
so no drift is observable). The freeze-hold bug fixed 2026-07-30 only manifests
when the pilot runs with the freeze ALREADY active. This guard therefore uses a
FRESH instance and freezes BEFORE the first `step()`, so the first step()'s pilot
runs frozen:

```r
m2 <- new(<ClassName>, ...)              # FRESH -- no step() yet, pilot not run
m2$set_current(list(<slot_name> = <value>))
m2$freeze("<slot_name>")                 # freeze BEFORE the first step()
before <- m2$get_current()[["<slot_name>"]]
m2$step(50L)                             # first step() runs the adapted-metric pilot FROZEN
after  <- m2$get_current()[["<slot_name>"]]
stopifnot(identical(before, after))      # frozen slot held bit-exact through the pilot
m2$unfreeze()
```

(C++ regression coverage of the same invariant across diagonal/dense/auto-select/
n<10-fallback exits and element-level freeze: `tests/test_freeze_dense_pilot.cpp`.)

If the composite includes any `rjmcmc_block`, ALSO test sub-key freeze:

```r
# rjmcmc_block("<rj_name>", gamma_key = "<gamma_key>", beta_key = "<beta_key>")
# NOTE: rjmcmc_block writes TWO named entries into shared_data (and hence the
# wrapper's get_current() map): one at gamma_key, one at beta_key. They are
# NOT nested under the block name. See the rjmcmc row in
# families.md Sec.13 for the
# get_current() shape spec.
# rjmcmc_block freezes BOTH sub-keys or the whole block: with exactly one
# sub-key frozen, the next step() raises an error.
m$freeze(c("<rj_name>.<gamma_key>", "<rj_name>.<beta_key>"))
stopifnot(all(c("<rj_name>.<gamma_key>", "<rj_name>.<beta_key>") %in% m$get_frozen()))
gamma_before <- m$get_current()[["<gamma_key>"]]
beta_before  <- m$get_current()[["<beta_key>"]]
m$step(10L)
stopifnot(identical(gamma_before, m$get_current()[["<gamma_key>"]]),   # active set unchanged
          identical(beta_before,  m$get_current()[["<beta_key>"]]))
m$unfreeze()
```

If the composite has nested composite children, ALSO test dot-path
descent:

```r
# outer composite has a child that is itself a composite named "inner"
m$freeze("inner.<inner_leaf>")
stopifnot("inner.<inner_leaf>" %in% m$get_frozen())   # dot-path preserved
m$step(1L)
# inner leaf's value unchanged; sibling children continue to sample
m$unfreeze()
```

Also test the `quiet=TRUE` refreeze path -- verifies checkpoint restore does not spam warnings:

```r
m$freeze("<whitelist_block_name>")
w <- withCallingHandlers(
    m$freeze("<whitelist_block_name>", quiet = TRUE),   # already frozen
    warning = function(w) stop("quiet=TRUE should suppress refreeze warning"))
# unknown-name error still fires even with quiet=TRUE
res <- tryCatch(m$freeze("this_block_does_not_exist", quiet = TRUE),
                error = identity)
stopifnot(inherits(res, "error"))
m$unfreeze()
```

Also test the checkpoint restore round-trip closure (freeze -> get_frozen
-> unfreeze -> refreeze, preserving order and any sub-keys):

```r
# Freeze a mix of forms first. get_dag() exposes the DAG edges
# (gibbs_reads / gibbs_invalidates / predict_edges / context_edges /
# data_inputs) -- NOT a block list, so pick the targets from the
# composition in the generated .cpp, in the canonical form get_frozen()
# returns: add "<joint_name>.<slot_name>" if the model has a
# joint_nuts_block, both "<rj_name>.<gamma_key>" and "<rj_name>.<beta_key>"
# if it has an rjmcmc_block, and the name of a whitelisted child other than
# those blocks (get_frozen() lists a whole-block-frozen child by its name
# only, without its sub-names).
targets <- c(<the forms above that this model has>)   # skip this test if none
m$freeze(targets)

# Snapshot get_frozen output (dot-paths preserved; DFS pre-order per Sec.10.b/c)
saved <- m$get_frozen()
stopifnot(setequal(saved, targets))

# Simulate checkpoint restore: unfreeze all, then refreeze from saved
m$unfreeze()
stopifnot(length(m$get_frozen()) == 0L)
w <- withCallingHandlers(
    m$freeze(saved, quiet = TRUE),
    warning = function(w) stop("round-trip freeze should be warning-free with quiet=TRUE"))
stopifnot(setequal(m$get_frozen(), saved))     # closure: get_frozen -> freeze -> get_frozen
m$unfreeze()
```

**(d) Stale-derived warning -- runtime R test.** For any wrapper whose
composite has a whitelisted block with a `declare_invalidates` key that
is not declared with `declare_refreshed_after_set_current` -- the case in
which `composite_block::freeze` emits this warning -- the validator's R1
script includes a test that freezing that block emits an `Rcpp::warning`
mentioning the downstream derived key:

```r
w <- warnings_of(m$freeze("<upstream_of_derived_key>"))
stopifnot(any(grepl("derived key", w, fixed = TRUE)))
```

If no whitelisted block has such a key, this sub-check is skipped.

**Why this check exists**

Freeze is a new R-level kernel-control category (interface.md Sec.1
amendment). Four implementation bugs all produce silently-wrong or
inconsistent samplers:

1. **Missing method binding.** Without `.method("freeze", ...)`, the
   R user cannot reach the C++ freeze; the composite's flag never
   flips; `step()` continues to sample. Silent no-op, user thinks
   sigma is frozen but it isn't.
2. **Freezing a blacklist block.** Freezing a BART child leaves
   `f_bart` stale on subsequent `set_current(X=...)`; downstream
   sigma NUTS adapts on wrong residual. Freezing a VI block breaks
   the hybrid q-sample-stream invariant (Sec.18.4). BLACKLIST gate
   in the composite prevents these.
3. **Silent redundant refreeze.** Without an idempotency warning,
   users refreezing on checkpoint restore have no signal that the
   restore did anything -- they may double-apply logic.
4. **Missing stale-derived warning.** Freezing a block whose output
   feeds a deterministic refresher, without warning, silently
   produces stale derived values on subsequent `set_current(data=...)`.
   Not incorrect (user asked for freeze), but easy to misdiagnose
   downstream.

The grep + R runtime combination catches all four at validator time,
before the sampler ships.

**Compositional behavior (informational, not checked here)**

`composite_block::freeze(names)` validates every name is a known child
and belongs to a WHITELIST family; unknown -> ai4b::stop; blacklist ->
ai4b::stop; already-frozen -> Rcpp::warning; static-Gibbs-DAG check
emits Rcpp::warning if the frozen block has a `declare_invalidates` key
not declared with
`declare_refreshed_after_set_current`. Validator does NOT check this dispatch logic -- it's
covered by `composite_block`'s own unit tests. The wrapper-level
audit above only ensures the four methods are correctly bound and
behave through the R interface.

---

## Layer 3 -- Runtime (R1 on a fresh model; R2 + R3 on the same 2 chains)

Run by the validator only after its L2 table is complete with no FAIL row
(Sec.0.1).

R1 runs on a fresh model before any chain. R2 and R3 share a single pair
of chains, run with `keep_history = TRUE` so R can pull per-draw
parameters out of `model$get_history()`. Execute the sub-steps in order
-- R1 -> R2 -> R3. The R code of R2, R2.f, R2-VI and R3 below is the form
for the R and C++-only backends. Under the Python backend R1 is the Python
R1 script below (both blocks headed "R1 script code (Python)", run in
full), and R2 (with R2.L, R2.f, R2.s, R2-VI) and R3 run as the
Python runner `run_<ClassName>.py` (`codegen_python_runner.md` "Python runner
template"), which computes the same statistics with the same gates in Python
(R-hat / ESS with `AI4BayesCode.rhat` / `ess_bulk` / `ess_tail`, PSIS-LOO
with arviz); no step calls R. For "Both" the validator runs both forms.
Failure at an earlier step means don't bother with the next one.

**Never compare against a frequentist fit during validation** (`survival::survreg`,
`lm`, `glm`, `bnlearn` hill-climbing): an MLE is not a posterior and the two are not
comparable. **Comparing against an existing implementation** (an R package, another
sampler) is not forbidden but is strongly discouraged: its prior may differ from ours,
in which case the comparison means nothing.

### R1. Smoke test

`skills/stateful_interface.md` states, for the generator, the constructor
and member-function rules that R1 checks.

**Owner:** the validator, in its own scratch script, on a fresh model,
before any chain. Every runtime test in this section -- and the runtime
parts of Checks #6, #23 and #26 -- goes in that one script; the runner does
not repeat them. The fresh model is `new(<Class>, <DATA and STRUCTURE
arguments by name>, rng_seed = <seed>, keep_history = TRUE)`, plus
`keep_tree = TRUE` for a model with a `bart_block` / `genbart_block` /
`softbart_block` child; every other argument is omitted (its default applies). R1 also runs the `.cpp`'s `@example` block(s) as written;
an error in one is an R1 FAIL.
For a model with a `bart_block` or `genbart_block`, a `sin`, `cos` or `tan`
term in the DGP of the `@example` blocks or the `int main()` demo is also an
R1 FAIL (`codegen_cpp.md` Sec.5).

**Purpose:** call every built-in method of the wrapper once and catch
immediate failures -- a missing or broken binding, non-finite values,
`predict_at` mutating state, exceptions during `step`, silent
default-substitution inside refresher bodies (Semantic #6), AND that every
DATA key accepted by `set_current` survives `step()`. Must stay cheap so it
is affordable even for slow models (BART, large data).

**R1 is all-or-nothing.** Any check in this section that fails, fails R1
outright. There are no warnings at R1, no partial passes, and no deferring a
failure to R2/R3 -- report R1 FAIL and stop; the fix and the restart
follow Sec.0.5 (a `.cpp` change restarts at L1).

**Member-function conformance sweep -- MANDATORY. Any one failing is an R1
FAIL.** Every built-in method of the generated wrapper is checked HERE, at
runtime, by actually calling it. "PASS (static)" -- concluding a method works
from reading the source or the binding list without calling it -- is not a
valid R1 result: binding, dispatch and state bugs only surface on a real call.

1. Enumerate the bound methods from the class's method table (R:
   `names(<Class>@methods)`), not from documentation and not from
   `names(m)`, which lists the object's environment: the reference-class
   internals and only the methods already called through `$`. Every check below runs unconditionally; none is guarded by a
   test on method names.
2. Presence: the core six (`step`, `get_current`, `set_current`,
   `predict_at`, `get_dag`, `get_history`) and the kernel-control members
   (`freeze`, `unfreeze`, `get_frozen`, `clear_history`) must all be bound. `readapt_NUTS`
   must be bound IF AND ONLY IF the composite has a NUTS-family child --
   missing with one, or present without one, is a FAIL. `get_tree` /
   `set_tree` / `get_tree_history` must be bound IF AND ONLY IF the
   composite has a `bart_block` / `genbart_block` / `softbart_block` child.
3. Call every bound method at least once and check its invariants. Every
   `identical()` comparison of two `get_current()` lists compares the
   name-sorted lists (`by_name()`, R1 script code).
   - `step()` and `step(n)`: run; every value in `get_current()` finite after.
   - `get_current()`: returns; every entry finite. `get_current(TRUE)`
     returns the same entries plus every DATA constructor argument under
     its constructor name (bound by `AI4BAYESCODE_BIND_GET_CURRENT(<Class>)`;
     the PYBIND11_MODULE chain carries
     `AI4BAYESCODE_PYBIND_GET_CURRENT(<Class>)`).
   - `get_history()` (keep_history mode): every key is a MATRIX; all keys
     share the same row count, which is 1 (the fallback row) before the
     first `step()`; after a first `step()`, `step(n)` grows that count by
     n; no list-valued or metadata entry.
   - `set_current()`: the five checks below.
   - `predict_at()`: the no-mutation and predict-DAG checks below.
   - `get_dag()`: returns with gibbs_reads / gibbs_invalidates /
     predict_edges / context_edges / data_inputs all present.
   - `freeze` / `unfreeze` / `get_frozen`: freezing an unknown name errors;
     freezing a blacklisted child errors; a frozen child's value is unchanged
     by `step()`; no-argument `unfreeze()` clears; `get_frozen()` reflects
     every transition, in the canonical names `<child>`,
     `<child>.<sub_name>` and `<inner>.<leaf>`.
   - `clear_history()` (keep_history mode): `get_current()` is identical
     before and after the call; after `clear_history()` and `step(k)` with
     `k >= 1`, every `get_history()` entry and every `predict_at(list())`
     entry has `k` rows.
   - `readapt_NUTS` (NUTS-family): the call returns and leaves chain state
     unchanged (`get_current()` identical before and after, every
     `get_history()` row count unchanged).
   - `get_tree` / `set_tree` / `get_tree_history` (BART-family):
     `set_tree(get_tree())` returns, leaves every `get_history()` row count
     unchanged and `get_current()` equal up to `all.equal()` (the fit is
     recomputed from the forest); `get_tree_history()` returns one forest
     per stored draw with `keep_tree = TRUE`, else the current forest as
     one element; with k BART-family children, `get_tree()` returns the k
     forests joined by one separator line and `get_tree_history()` k times
     as many elements, child by child.

**Linear-ODE check -- MANDATORY for any model with an ODE state equation.
Failing it is an R1 FAIL.** Write the right-hand side out and decide whether
it is linear in the state with t-independent coefficients,
`y' = A(theta) y + b(theta)`. If it is, the sampler MUST solve it with
`ode::linear` / `ode::linear_sens` (`ode_linear.hpp`) and MUST NOT call any
`ode::rk45*` function. This is not a preference: an integrator's step-size
error is a noise source laid over the posterior and defeats NUTS
adaptation; in the stiff
region of parameter space rk45 at the library tolerance is also WRONG in
the small component (1.8e-4 relative, measured). A closed form has no such
term. The measured cost on a linear ODE model was 6x on benign parameters and
~500x in the stiff region.

Emit both.

**(1) Classification.** State the RHS and say whether it is linear-in-state
with constant coefficients, and why. A term that is a constant (in t) times one state component is linear; a
product of state components, a nonlinear function of the state, or a
coefficient that depends on t is not.

**(2) Solver matches classification.** Linear -> the solve path calls
`ode::linear` or `ode::linear_sens` and contains NO CALL to an integrator:
`grep -nE "ode::rk45[a-z_]*\(" <file>` returns nothing. The type name
`ode::rk45_sens_result` is NOT a hit: it is the return type of
`ode::linear_sens` (shared so that `ode::sens_chain` consumes both), so a
correct linear path names it. Nonlinear -> rk45 is correct and this check
passes. A linear model calling rk45 FAILS regardless of how well its
chains mix.

**Constructor-default checks -- MANDATORY, no skip. Any one failing is an R1
FAIL.** Read `ai4bayescode_doc(<Class>)$constructor` (`NULL` means the
declaration could not be parsed: FAIL) and classify every argument
(`stateful_interface.md` Sec.1.1): DATA (what the likelihood treats as
given observations and design -- the response, design / basis matrices,
group / node / document index vectors, censoring and missingness
indicators and bounds, exposures / offsets, known variances), STRUCTURE
(arguments that fix the dimension or the structure of the model and have
no canonical value -- the number of groups, components or topics, the
number of nodes and the adjacency graph, cardinalities, the cutpoints of a
piecewise model, OrderMCMCBN's `structure_prior`), and SETTINGS (prior
hyperparameters, initial values, tuning knobs, flags, the RNG seed,
keep_history, keep_tree).

**(1) Only DATA and STRUCTURE may be required.** A DATA argument has no
default. Every SETTINGS argument MUST carry a
default in the C++ SIGNATURE, so that `$constructor` reports one, and the
default must be a LITERAL: a boolean, a plain number (a literal suffix or
brace-init is fine) or a default-constructed armadillo container written
`arma::vec()` / `arma::mat()` (also `colvec`, `rowvec`, `uvec`, `ivec`,
`umat`, `imat`). R
reconstructs only those; an expression, a named constant, any other
initialiser (including `{}` and `arma::vec{}`) or a string is reported but treated as NO default, so the
argument stays required in R while optional in Python. A default that
contains a comma (`arma::vec(3, arma::fill::zeros)`, `{1.0, 2.0}`) leaves
the class with no named constructor at all (`stateful_interface.md`
Sec.1.4). A user
cannot be expected to know what a tree-depth penalty, a cutpoint count or a
candidate-set size should be, and a positional list of numbers they do not
understand is also a list they can silently transpose. The default is the
value pre-generation validation settled on, falling back to the library block
config or the source paper. A STRUCTURE argument may stay required: it
fixes the dimension or the structure of the model (a prior hyperparameter,
flag or tuning knob is SETTINGS, never STRUCTURE); an existing
STRUCTURE default (FiniteGaussianMixture's `K = 5`) stays.

**(2) The minimal call constructs.** Supplying ONLY the DATA and STRUCTURE
arguments, by name, must succeed. If it raises "missing required argument(s)", that names
the offenders and this check has failed. With no DATA or STRUCTURE argument,
pass `rng_seed` by name: a zero-argument `new(<Class>)` returns Rcpp's dummy
object and calls no C++ constructor.

**(3) The default lives in the C++ signature, not only in a binding.** A
`pybind11::arg("x") = v` whose C++ parameter has no `= v` makes the argument
optional in Python and mandatory in R: the R side recovers defaults by
parsing the signature. Compare the two lists and fail on any argument
defaulted in one place only.

**(4) No argument name may be a prefix of "Class".** R reaches a module
constructor through `methods::new(Class, ...)`, whose own first formal is
`Class`, and its matching runs first: such an argument is bound to that
formal instead of being forwarded, and the call dies complaining about class
definitions, naming neither the argument nor the model.

**Named-constructor checks -- MANDATORY, no skip. Any one failing is an R1
FAIL.** Rcpp dispatches a module constructor on ARITY ALONE and drops
argument names, so a stock module class cannot be constructed by name at
all. `ai4bayescode_source()` installs a name-matching constructor per class
to fix that, which is why a generated sampler needs only a constructor
declaration the parser can split (`stateful_interface.md` Sec.1.4) --
and exactly why nothing tells you when it is NOT in place. It fails the same
way whether the signature could not be parsed, the class was declined, or the
session is running an older build: the names are silently dropped and the
call dies with Rcpp's "no valid constructor available for the argument list",
naming neither the argument nor the model. Constructing by name is the
primary way a user reaches a sampler with a dozen hyperparameters; assume it
works and it will be the user who discovers it does not.

Read the argument names out of `ai4bayescode_doc(<Class>)$constructor` and
emit all four.

**(1) Every argument named.** `new(<Class>, <arg> = <value>, ...)` with EVERY
argument given by name, in an order DIFFERENT from the declaration, must
construct. Reordering is the point: a call that happens to be in declaration
order also passes under stock arity dispatch, so it proves nothing.

**(2) DATA and STRUCTURE only.** Supplying just the DATA and STRUCTURE
arguments by name, omitting every SETTINGS argument, must construct. With no
DATA or STRUCTURE argument, pass `rng_seed` by name: a zero-argument
`new(<Class>)` returns Rcpp's dummy object and calls no C++ constructor.
This is the call the documented minimal usage rests on.

**(3) A wrong name is an ERROR that names it.** An argument name that
matches nothing must raise, and the message must say which name was not
recognised and list the valid ones -- not be silently ignored, which is what
stock dispatch does and is how a typo becomes a silently different prior.

**(4) The named value LANDS.** Probe a named argument whose effect is
observable, in the order construct -> step -> record, then construct again
-> step -> record; never construct both before stepping either. With
`rng_seed` given BY NAME: equal seeds must give equal `get_current()`
scalars and a different seed a different value of at least one sampled
scalar. The order matters because a
kernel that draws from its own process-wide stream, seeded from `rng_seed`
at construction, is reseeded by the SECOND construction, so interleaving
the constructions before the steps compares two points of one stream. If
the wrapper's sampled components draw from a stream that the constructor
does not seed from `rng_seed` at all, the seed cannot land through the
constructor under any order: then probe a different named argument -- one
whose value can be read back through an accessor, `get_current()` or the
documented configuration -- and say which one was used. A name that is
dropped rather than matched still constructs -- positionally, onto some
other argument -- so only checking that the call succeeds cannot tell the
two apart.

**`last_draw_only` checks -- MANDATORY whenever predict_at walks the
retained history, no skip. Any one failing is an R1 FAIL.** With
keep_history = TRUE, predict_at returns one row per retained draw; the
trailing switch gives the caller the SINGLE-DRAW path -- the one predict_at
already takes when keep_history is false -- without discarding the history.
It is an OVERLOAD, so `predict_at(new_data)` keeps its meaning and reaches
samplers generated before the switch existed.

Skip this block ONLY if predict_at has no history branch at all, i.e.
`keep_history_` never appears inside it. Then there is no second path to
select and the switch would do nothing.

**(1) The one-argument call is unchanged.** With keep_history = TRUE,
`predict_at(<newdata>)` still returns one row per retained draw. If it
returns a single row, the wrapper lost its history path.

**(2) TRUE returns exactly one draw**, with the same column count, and
`FALSE` returns the same number of rows and columns as the one-argument
call (compare dimensions, not values: both calls advance the prediction
RNG, so any stochastic output differs between calls). A wrapper that branches on
`keep_history_` instead of on `use_history` ignores the switch and hands back
the whole history -- the call SUCCEEDS, so only comparing the row counts
catches it.

**(3) The history and the MCMC state are untouched.** `get_history()` has the
same number of rows afterwards and `get_current()` is unchanged: predict_at
is const in both forms.

**(4) Both arities are bound in BOTH frontends.** Rcpp dispatches a module
METHOD on arity alone, exactly as it does a constructor, so each arity needs
its own `.method("predict_at", ...)` with an explicit member-pointer cast;
binding only one leaves the other call shape reporting no valid method. In
Python the argument is also reachable by keyword. A wrapper whose R entry
point is `predict_at_r(Rcpp::List)` needs the pair there too.

**Predictable-variable check -- MANDATORY, no skip. Failing it is an R1
FAIL.** The partial-newdata checks below test `predict_at` only against
the model's OWN declared graph, so they cannot see a predictable variable
the model never returns. `PREDICTABLE` is the list of Check #6 (E),
written out from the confirmed spec (never from the `.cpp`), under the
(A).3 renames. `SMOKE_NEWDATA` contains one entry that supplies every
declared data input at its training value (`as.numeric(m$get_current(TRUE)[[D]])`
for each data input `D`); that call must return every
variable in `PREDICTABLE` that it does not supply. A missing one is a FAIL
that names it. Every name in `$data_inputs` is a DATA constructor argument
and a key of `get_current(TRUE)`; a missing one is a FAIL that names it.

**`predict_at` partial-newdata checks -- MANDATORY, no skip. Any one
failing is an R1 FAIL.** Read the declared predict edges out of
`m$get_dag()$predict_edges`, the replaceable inputs out of `$data_inputs`
and the co-indexed groups out of `$data_input_groups` (a list of character
vectors; `dag.data_input_groups` in Python). For EVERY data input on its
own, and for every strict subset of each co-indexed group, work out which
outputs the DECLARED graph makes reachable by the rule below, then
call `predict_at` with that subset and compare. The rule: first form the
WITHHELD set -- every member of any group that has at least one replaced
member and is not itself supplied; a group of which only label members
(`$data_input_labels`, `declare_data_input_labels`) are supplied withholds
nothing -- and close it transitively over
`predict_edges` (everything downstream of a withheld key is withheld).
Every computed node of the declared graph (every target of
`predict_edges`) outside the withheld set is returned, deterministic and
stochastic alike: a data input left out of the call and not withheld is
at its training value, and a node whose parents are all parameters is
returned in every call (Check #6, "predict_at takes and returns exactly
what the declared predict DAG says"). Supplied inputs are never part of
the result. `predict_dag_smoke` below encodes exactly this rule, on the
single-draw path and, when the wrapper has one, the history path. Do not
skip a subset because it "obviously" needs the others -- that assumption
is the bug this check exists to catch.

**(1) Reachable means returned.** If the graph makes at least one output
reachable, the call MUST NOT throw and MUST return every reachable key.
A wrapper that rejects the call because some co-indexed member is absent
is refusing a prediction its own graph says it can make. Co-indexing says
the WITHHELD member's values no longer line up with the replaced ones; it
does NOT say every output depends on it. Any output whose declared
ancestors exclude the withheld member is predictable. This is an R1 FAIL
even when the guard's message sounds reasonable, and even when
`predict_at` computes its outputs directly instead of forwarding to
`impl_->predict_at` -- a wrapper that computes directly still owes the
answer its declared graph gives.

**(2) Unreachable means absent, not substituted.** No key outside the
reachable set may appear. An extra key means a refresher filled a
withheld input from training values -- a silently wrong posterior
predictive, not a prediction.

**(3) Nothing reachable is the ONLY case that may throw**, and the
message must name the missing input.

**(4) The result must be sized by the NEW data.** A refresher that
CAPTURED the training N reads a replaced design with the old column
stride and returns training-sized output. Check that every returned key
downstream of the replaced observation-indexed input has `N_new` columns
times its per-observation width (a key indexed by groups or parameters
keeps its own width), with `N_new` deliberately DIFFERENT from the
training N -- an equal-N smoke fixture passes this bug straight through.

**`set_current` checks -- MANDATORY, no skip. Any one failing is an R1 FAIL.**
set_current for stateful composition is the most important goal for
AI4BayesCode. An incomplete or wrong interface is the most severe bug class
for the generated samplers. Pushing DATA inward is this interface's PRIMARY
purpose: it is how an outer sampler supplies imputed covariates, a working
response, or newly arrived observations (missing data / hierarchical working
latents / online Bayes). "Data" is every DATA argument of the constructor
(constructor-default checks above), under the constructor's name for it. A wrapper whose `set_current` accepts
only what `get_current()` reports cannot be composed at all (see
`codegen_cpp.md` Sec.7a).

Emit all five.

**(1) Every data key HAS a setter.** Every DATA argument of the
constructor MUST be accepted by `set_current(list(<key> = ...))`, written
alone with the current N, under the model's own name for it -- the
constructor argument name -- and `get_current(TRUE)` MUST report it under
that name. STRUCTURE and SETTINGS arguments need no setter.

**(2) The value lands, and (3) it SURVIVES `step()`.** For each data key
(`<v>`: a numeric vector of the length of `as.numeric(.before[["<key>"]])`,
in that key's encoding and index base and valid under the STRUCTURE
arguments -- an index vector within its range (1..G), an indicator 0/1, a
variance positive -- with values different from the current ones):

```r
.before <- model$get_current(TRUE)
stopifnot("<key>" %in% names(.before))           # (1): get_current(TRUE) reports it
.h0 <- hist_rows(model)                          # by_name, hist_rows, warnings_of: R1 script code
.w  <- warnings_of(model$set_current(setNames(list(<v>), "<key>")))
stopifnot(!length(.w),                           # (1): accepted, not ignored
          isTRUE(all.equal(as.numeric(model$get_current(TRUE)[["<key>"]]), as.numeric(<v>))),
          identical(.h0, hist_rows(model)))      # no history row appended
model$step(1L)
stopifnot(isTRUE(all.equal(as.numeric(model$get_current(TRUE)[["<key>"]]), as.numeric(<v>))))   # SURVIVES
```

The last `stopifnot` is the one that discriminates. A wrapper can write a
key into its child and into shared_data and still have `step()` read a THIRD
copy -- a reference panel, a cached design matrix -- and revert it on the next
sweep. `get_current(TRUE)` reads back correctly right after the write, so
verification naturally stops there and the defect survives: the outer Gibbs
loop then runs one-way, parameters flowing out while refreshed data never
flows in, and the chain converges confidently to the wrong posterior. Nothing
else in R1/R2/R3 exercises set_current -> step() -> read-back: R-hat, ESS,
posterior predictive p-values and PSIS-LOO are all computed from a run that
never pushes data inward, so they pass unchanged against the broken build.

**(4) An unknown key is IGNORED with ONE warning, never silently and never
as an error.** The warning names the key and lists the accepted keys. A
STRUCTURE argument name is such a key: `set_current` never changes the
model specification. The accepted keys of the same call are applied.

```r
for (k in c("no_such_key_xyz", STRUCTURE_KEYS)) {   # STRUCTURE_KEYS: the STRUCTURE argument names
    .s0 <- by_name(model$get_current(TRUE))
    .w  <- warnings_of(model$set_current(setNames(list(1), k)))
    stopifnot(length(.w) == 1L, grepl(k, .w, fixed = TRUE),
              identical(.s0, by_name(model$get_current(TRUE))))   # nothing changed
}
# <key>, <v2>: a DATA key and another new value for it, valid as <v> in (2)
.w <- warnings_of(model$set_current(c(list(no_such_key_xyz = 1), setNames(list(<v2>), "<key>"))))
stopifnot(length(.w) == 1L,
          isTRUE(all.equal(as.numeric(model$get_current(TRUE)[["<key>"]]), as.numeric(<v2>))))
```

Silent acceptance is how a caller believes it swapped the data and did not.

**(5) The round trip is inert.** Every key `get_current()` returns is
accepted: parameters are written back, read-only (derived) keys change
nothing. `set_current(get_current())` emits no warning, leaves
`get_current()` identical and every `get_history()` row count unchanged.

```r
.s0 <- by_name(model$get_current()); .h0 <- hist_rows(model)
.w  <- warnings_of(model$set_current(model$get_current()))
stopifnot(!length(.w), identical(.s0, by_name(model$get_current())),
          identical(.h0, hist_rows(model)))
```

**Budget:** ~10 steps on the main fixture, apart from the `@example`
block(s), which run as written, and the named tests (#23 (c), the #26 (c)
rjmcmc test and pilot guard), which run with the step counts they state. Do not add a dead-parameter check here --
with this few steps, slow-mixing variables give false positives. Dead-
parameter detection lives in Semantic #3 (code review) and is covered
by the R-hat check in R2 (only when the two chains hold it at different
values; identical constant columns are dropped).

**R1 script code (the validator writes it in its scratch directory):**
```r
# Helpers used by every R1 snippet in this file (#23 (c), #26, the checks above).
by_name     <- function(x) x[order(names(x))]       # identical() on name-sorted lists
hist_rows   <- function(m) vapply(by_name(m$get_history()), nrow, integer(1))
warnings_of <- function(expr) {                      # the warnings expr emits; expr runs to its end
    w <- character(0)
    withCallingHandlers(expr, warning = function(cond) {
        w <<- c(w, conditionMessage(cond)); invokeRestart("muffleWarning") })
    w
}

model$step(10L)
d <- model$get_current()
stopifnot(all(sapply(d, function(x) all(is.finite(x)))))

# predict_at must not mutate live state (Semantic #10)
s_before <- by_name(model$get_current())
try(model$predict_at(list()), silent = TRUE)
s_after  <- by_name(model$get_current())
stopifnot(identical(s_before, s_after))

# freeze -> predict_at regression (kernel-control x predict_at). A WHOLE-BLOCK
# frozen child's step() is skipped, so it must still record its HELD value each
# sweep -- otherwise its history stalls while sibling histories grow and any
# predict_at that iterates the JOINT history (posterior-predictive over the
# kept draws) trips "inconsistent history sizes (a=N, b=M)". Freeze a
# freezable child, take a few steps, and re-run predict_at: it must NOT error
# and must NOT mutate live state.
#   <FREEZABLE_BLOCK> = the name of any NON-blacklisted child (supports_freeze()
#   true: NOT a BART / softBART / genBART / VI / HMM block -- those refuse
#   freeze). Emit this block ONLY if the
#   model has at least one freezable child; omit it entirely for a model whose
#   only child is blacklisted (e.g. a pure single-BART regression).
model$freeze("<FREEZABLE_BLOCK>")
model$step(5L)                         # frozen child held; siblings advance
s_before <- by_name(model$get_current())
pf <- try(model$predict_at(list()), silent = TRUE)
s_after  <- by_name(model$get_current())
model$unfreeze("<FREEZABLE_BLOCK>")
stopifnot(!inherits(pf, "try-error"))  # freeze + predict_at must not error
stopifnot(identical(s_before, s_after))

# --- Predictable-variable check (Semantic #6) --------------------------
# PREDICTABLE: the list of Check #6 (E), written by the validator from the
# confirmed spec under the (A).3 renames, never read off the .cpp. FULL_NEWDATA: the SMOKE_NEWDATA
# entry that supplies every data input D at its training value,
# as.numeric(model$get_current(TRUE)[[D]]) (a vector: an n x 1 matrix fails the
# column-count check of a matrix input).
# Single-draw path; a wrapper with no history path has only the one-argument call.
pa1 <- function(nd) tryCatch(model$predict_at(nd, TRUE), error = function(e)
    if (grepl("takes ONE list argument", conditionMessage(e))) model$predict_at(nd) else stop(e))
miss <- setdiff(PREDICTABLE, c(names(FULL_NEWDATA), names(pa1(FULL_NEWDATA))))
if (length(miss)) stop("[R1] predict_at does not return predictable variable(s): ",
                       paste(miss, collapse = ", "))

# --- Predict-DAG consistency smoke (Semantic #6) -----------------------
# Cycle through every reasonable subset of the declared data_input keys
# and check that the output set of predict_at(<subset>) is exactly what
# the declared graph gives (see the partial-newdata checks): a withheld
# cone from the co-indexed groups, and every computed node (every target
# of predict_edges) outside it. A key returned although it is withheld
# signals SILENT DEFAULT-SUBSTITUTION inside the refresher or the wrapper
# (e.g. `if (!has(v2)) v2 = mean(v2_train)`); a computed node missing
# signals a wrapper that rejects, truncates or narrows a legitimate
# newdata; a key the graph does not declare is an undeclared output. All
# are forbidden by Semantic #6, on both paths.
predict_dag_smoke <- function(model, sample_newdata = list()) {
    dag    <- model$get_dag()
    edges  <- dag$predict_edges                 # list: src -> chr vec of dst
    di     <- as.character(dag$data_inputs)     # data_input names
    groups <- dag$data_input_groups             # list of chr vecs (co-indexed)
    labels <- as.character(dag$data_input_labels)   # group members that label the rows
    targets <- setdiff(unique(unlist(edges, use.names = FALSE)), di)  # computed nodes
    declared <- unique(c(names(edges), unlist(edges, use.names = FALSE), di))
    descendants <- function(keys) {               # transitive closure over predict_edges
        seen <- character(0); frontier <- keys
        while (length(frontier)) {
            nxt <- setdiff(unique(unlist(edges[intersect(frontier, names(edges))],
                                         use.names = FALSE)), seen)
            seen <- c(seen, nxt); frontier <- nxt
        }
        seen
    }
    # The single-draw path (last_draw_only = TRUE) and the one-argument call,
    # which is the history path with keep_history = TRUE. A wrapper with no
    # history path has no second arity (the mixin's stub answers "takes ONE
    # list argument"); there the one-argument call IS the single-draw path.
    single_draw <- function(nd) tryCatch(model$predict_at(nd, TRUE), error = function(e)
        if (grepl("takes ONE list argument", conditionMessage(e))) model$predict_at(nd) else stop(e))
    paths <- list(single_draw = single_draw, history = function(nd) model$predict_at(nd))
    # (b) a key that is not a declared data input is ignored with ONE warning
    # that names it, on both paths; the other keys are used; never an error
    for (path in names(paths)) {
        w <- character(0)
        res <- tryCatch(withCallingHandlers(paths[[path]](list(no_such_key_xyz = 1)),
                            warning = function(cond) {
                                w <<- c(w, conditionMessage(cond)); invokeRestart("muffleWarning") }),
                        error = identity)
        if (inherits(res, "error") || length(w) != 1L ||
            !grepl("no_such_key_xyz", w, fixed = TRUE) ||
            !setequal(names(res), names(paths[[path]](list()))))
            stop(sprintf(paste0("[R1] predict_at [%s]: the undeclared key 'no_such_key_xyz' must be ",
                                "ignored with one warning that names it, the call returning the keys ",
                                "of predict_at(list())"), path))
    }
    for (nd in sample_newdata) {
        nd_keys <- if (length(nd) == 0L) character(0) else names(nd)
        # the withheld cone: unsupplied members of any group that has a
        # replaced member, and everything downstream of them
        withheld <- character(0)
        for (g in groups) if (any(setdiff(g, labels) %in% nd_keys))
            withheld <- c(withheld, setdiff(g, nd_keys))
        cone <- unique(c(withheld, descendants(withheld)))
        expected <- setdiff(targets, c(cone, nd_keys))   # supplied inputs are never returned
        for (path in names(paths)) {
            pp <- tryCatch(paths[[path]](nd), error = function(e) e)
            if (inherits(pp, "error")) {
                # (3) only a call with nothing reachable may throw, naming the input
                if (length(expected) == 0L && length(withheld) &&
                    any(vapply(withheld, grepl, logical(1), x = conditionMessage(pp), fixed = TRUE)))
                    next
                stop(sprintf("[R1] predict_at(%s) [%s] threw an error: %s",
                             paste(nd_keys, collapse = ","), path, conditionMessage(pp)))
            }
            missing_expected <- setdiff(expected, names(pp))
            extra            <- setdiff(intersect(names(pp), declared), expected)
            undeclared       <- setdiff(names(pp), declared)
            if (length(missing_expected) || length(extra) || length(undeclared))
                stop(sprintf(paste0(
                    "[R1] predict_at(%s) [%s]: computed node(s) missing [%s]; ",
                    "withheld or non-computed key(s) returned [%s]; key(s) the ",
                    "predict DAG does not declare [%s]. predict_at must return ",
                    "exactly the computed nodes of the declared graph outside the ",
                    "withheld cone (Semantic #6): complete the declaration or the ",
                    "output, never fill a withheld input from training."),
                    paste(nd_keys, collapse = ","), path,
                    paste(missing_expected, collapse = ","), paste(extra, collapse = ","),
                    paste(undeclared, collapse = ",")))
        }
    }
}
# Default sweep: try list() plus every singleton subset of data_inputs
# the R1 script builds a smoke-data fixture for. The wrapper's smoke-data
# fixture should supply at least ONE non-empty newdata combination per
# distinct data_input, sized to differ from training N where applicable.
predict_dag_smoke(model, sample_newdata = SMOKE_NEWDATA)
```

**Which script runs.** The R block above is the R1 script for the R backend
and the C++-only backend; the Python block below is the R1 script for the
Python backend; for "Both" the validator runs both, and R1 passes only if both
pass. Under the Python backend the fresh model is `<Class>(<DATA and STRUCTURE
arguments by name>, rng_seed=<seed>, keep_history=True)` (plus
`keep_tree=True` as above), the `@example:python` block runs as written, the
method table of the conformance sweep is the public names of `dir(<Class>)`,
the constructor list is `_parse_constructor(<.cpp source>, "<Class>")` after
`from AI4BayesCode.doc import _parse_constructor` (the package attribute
`AI4BayesCode.doc` is the `doc()` function; `default` is `None` for a required argument), and the R snippets
of this section, #23 (c) and #26 are the functions of the second Python block
below, written with the Python helpers of the same names.

**R1 script code (Python) (the validator writes it in its scratch directory):**
```python
# Python form of the R1 script (Python backend). Same checks, same pass/fail
# meaning as the R block above; a failed check raises AssertionError.
# Helpers used by every R1 snippet in this file (#23 (c), #26, the checks above),
# under the same names as the R helpers.
import ctypes, os, sys, tempfile, textwrap, warnings
import numpy as np
from AI4BayesCode.doc import _parse_example

def by_name(x):                                    # name-sorted dict
    return dict(sorted(x.items()))

def identical(a, b):                               # R identical() on two by_name() dicts
    if list(a) != list(b):
        return False
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape:
            return False
        try:
            if not np.array_equal(x, y, equal_nan=True):
                return False
        except TypeError:                          # non-numeric entry
            if not np.array_equal(x, y):
                return False
    return True

def hist_rows(m):
    return {k: np.shape(v)[0] for k, v in by_name(m.get_history()).items()}

try:                                               # C stdio flush before fd 2 is moved
    _fflush = ctypes.CDLL(None).fflush
except Exception:                                  # Windows: stderr is unbuffered
    _fflush = lambda _: 0

def with_warnings(fn):
    """(value, warnings) of fn(): one entry per 'warning: <msg>' line that the
    C++ layer writes to stderr (ai4b::warning under pybind) and per Python
    warning (freeze / unfreeze). An exception raised by fn() propagates."""
    sys.stderr.flush(); _fflush(None)
    saved = os.dup(2)
    with tempfile.TemporaryFile() as tmp, warnings.catch_warnings(record=True) as pyw:
        warnings.simplefilter("always")
        os.dup2(tmp.fileno(), 2)
        try:
            value = fn()
        finally:
            sys.stderr.flush(); _fflush(None)
            os.dup2(saved, 2); os.close(saved)
            tmp.seek(0)
            lines = tmp.read().decode("utf-8", "replace").splitlines()
            other = [ln for ln in lines if not ln.startswith("warning: ")]
            if other:                              # other stderr output is passed through
                sys.stderr.write("\n".join(other) + "\n")
        w = [ln[len("warning: "):] for ln in lines if ln.startswith("warning: ")]
        w += [str(r.message) for r in pyw]
    return value, w

def warnings_of(fn):                               # the warnings fn() emits; fn runs to its end
    return with_warnings(fn)[1]

def single_draw(model, nd):
    # last_draw_only = True. A wrapper with no history path binds one arity;
    # there the one-argument call IS the single-draw path.
    try:
        return model.predict_at(nd, True)
    except TypeError as e:
        if "incompatible function arguments" not in str(e):
            raise
        return model.predict_at(nd)

def r1_examples(cpp):
    # The .cpp's @example:python block runs as written, with the output folder
    # as the working directory and MPLBACKEND=Agg; an exception is an R1 FAIL.
    lines = _parse_example(open(cpp, encoding="utf-8-sig").read(), "python")
    assert lines, "[R1] no @example:python block in " + cpp
    exec(compile(textwrap.dedent("\n".join(lines)), "@example:python", "exec"),
         {"__name__": "__main__"})

def r1_checks(model, FREEZABLE_BLOCK, PREDICTABLE, FULL_NEWDATA, SMOKE_NEWDATA):
    model.step(10)
    d = model.get_current()
    assert all(np.all(np.isfinite(np.asarray(v, dtype=float))) for v in d.values()), \
        "[R1] get_current() has a non-finite value after step(10)"

    # predict_at must not mutate live state (Semantic #10)
    s_before = by_name(model.get_current())
    try:
        model.predict_at({})
    except Exception:
        pass
    assert identical(s_before, by_name(model.get_current())), "[R1] predict_at({}) changed get_current()"

    # freeze -> predict_at regression (kernel-control x predict_at), as in the R
    # block. FREEZABLE_BLOCK: the name of a NON-blacklisted child, or None for a
    # model whose only child is blacklisted (then this part is skipped).
    if FREEZABLE_BLOCK is not None:
        model.freeze([FREEZABLE_BLOCK])
        model.step(5)                              # frozen child held; siblings advance
        s_before = by_name(model.get_current())
        try:
            model.predict_at({}); pf = None
        except Exception as e:
            pf = e
        s_after = by_name(model.get_current())
        model.unfreeze([FREEZABLE_BLOCK])
        assert pf is None, "[R1] predict_at({}) raised with %r frozen: %s" % (FREEZABLE_BLOCK, pf)
        assert identical(s_before, s_after), "[R1] predict_at({}) changed get_current() with a frozen child"

    # --- Predictable-variable check (Semantic #6) ---
    # PREDICTABLE, FULL_NEWDATA: as in the R block; FULL_NEWDATA supplies every
    # data input D at model.get_current(include_data=True)[D].
    miss = sorted(set(PREDICTABLE) - set(FULL_NEWDATA) - set(single_draw(model, FULL_NEWDATA)))
    assert not miss, "[R1] predict_at does not return predictable variable(s): " + ", ".join(miss)

    predict_dag_smoke(model, SMOKE_NEWDATA)

def predict_dag_smoke(model, sample_newdata=({},)):
    # The R predict_dag_smoke, rule for rule.
    dag    = model.get_dag()
    edges  = {k: list(v) for k, v in dict(dag["predict_edges"]).items()}   # src -> list of dst
    di     = list(dag["data_inputs"])
    groups = [list(g) for g in dag["data_input_groups"]]                   # co-indexed groups
    labels = list(dag["data_input_labels"])
    dsts   = {x for v in edges.values() for x in v}
    targets  = dsts - set(di)                                              # computed nodes
    declared = set(edges) | dsts | set(di)
    def descendants(keys):                         # transitive closure over predict_edges
        seen, frontier = set(), set(keys)
        while frontier:
            nxt = {x for k in frontier if k in edges for x in edges[k]} - seen
            seen |= nxt; frontier = nxt
        return seen
    paths = {"single_draw": lambda nd: single_draw(model, nd),
             "history":     lambda nd: model.predict_at(nd)}
    # (b) a key that is not a declared data input is ignored with ONE warning
    # that names it, on both paths; the other keys are used; never an error
    for path, f in paths.items():
        try:
            res, w = with_warnings(lambda: f({"no_such_key_xyz": np.ones(1)}))
            ok = (len(w) == 1 and "no_such_key_xyz" in w[0] and set(res) == set(f({})))
        except Exception:
            ok = False
        assert ok, ("[R1] predict_at [%s]: the undeclared key 'no_such_key_xyz' must be ignored "
                    "with one warning that names it, the call returning the keys of "
                    "predict_at({})" % path)
    for nd in sample_newdata:
        nd_keys = set(nd)
        # the withheld cone: unsupplied members of any group that has a
        # replaced member, and everything downstream of them
        withheld = set()
        for g in groups:
            if set(g) - set(labels) & nd_keys:
                withheld |= set(g) - nd_keys
        cone = withheld | descendants(withheld)
        expected = targets - cone - nd_keys        # supplied inputs are never returned
        for path, f in paths.items():
            try:
                pp = f(nd)
            except Exception as e:
                # (3) only a call with nothing reachable may throw, naming the input
                if not expected and withheld and any(k in str(e) for k in withheld):
                    continue
                raise AssertionError("[R1] predict_at(%s) [%s] threw an error: %s"
                                     % (",".join(sorted(nd_keys)), path, e))
            missing_expected = expected - set(pp)
            extra            = (set(pp) & declared) - expected
            undeclared       = set(pp) - declared
            assert not (missing_expected or extra or undeclared), (
                "[R1] predict_at(%s) [%s]: computed node(s) missing [%s]; withheld or "
                "non-computed key(s) returned [%s]; key(s) the predict DAG does not declare "
                "[%s]. predict_at must return exactly the computed nodes of the declared graph "
                "outside the withheld cone (Semantic #6): complete the declaration or the "
                "output, never fill a withheld input from training."
                % (",".join(sorted(nd_keys)), path, ",".join(sorted(missing_expected)),
                   ",".join(sorted(extra)), ",".join(sorted(undeclared))))

# Run: r1_examples(<.cpp path>); model = <Class>(<DATA and STRUCTURE by name>,
# rng_seed=<seed>, keep_history=True[, keep_tree=True]);
# r1_checks(model, FREEZABLE_BLOCK, PREDICTABLE, FULL_NEWDATA, SMOKE_NEWDATA)
```

**R1 script code (Python), continued (the same script):**
```python
# Python form of the R1 checks that the R side states as snippets in this
# section (constructor-default, named-constructor, last_draw_only,
# partial-newdata (4), set_current) and of the R1 parts of #23 (c) and #26,
# check for check. Uses the helpers of the block above; a failed check raises
# AssertionError. make_model: a zero-argument function that returns a fresh
# <Class>(<DATA and STRUCTURE arguments by name>, rng_seed=<seed>,
# keep_history=True[, keep_tree=True]).
import re
from AI4BayesCode.doc import _parse_constructor

def as_numeric(x):                                 # R as.numeric(): column-major, flat
    return np.ravel(np.asarray(x, dtype=float), order="F")

def all_equal(a, b):                               # R isTRUE(all.equal(a, b)) on two as_numeric() vectors
    return a.shape == b.shape and np.allclose(a, b, rtol=1.5e-8, atol=1e-12)

_NUM   = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[fFuUlL]*"
_EMPTY = r"arma::(vec|colvec|rowvec|uvec|ivec|mat|umat|imat)\(\)"

def _is_literal(d):                                # the defaults R reconstructs
    d = d.strip()
    return (d in ("true", "false") or re.fullmatch(_EMPTY, d) is not None
            or re.fullmatch(_NUM, d) is not None or re.fullmatch(r"\{\s*" + _NUM + r"\s*\}", d) is not None)

def _py_value(d):                                  # Python value of such a literal
    d = d.strip().strip("{}").strip()
    if d in ("true", "false"):
        return d == "true"
    m = re.fullmatch(_EMPTY, d)
    if m:
        return np.zeros((0, 0)) if m.group(1).endswith("mat") else np.zeros(0)
    d = d.rstrip("fFuUlL")
    return float(d) if re.search(r"[.eE]", d) else int(d)

def r1_constructor_checks(Class, cpp, MINIMAL_KW, DATA_ARGS, STRUCTURE_ARGS,
                          PROBE=("rng_seed", 11, 12)):
    # Constructor-default (1)-(4) and named-constructor (1)-(4).
    # MINIMAL_KW: {name: value} of every DATA and STRUCTURE argument; DATA_ARGS,
    # STRUCTURE_ARGS: the classification (stateful_interface.md Sec.1.1); every
    # other argument is SETTINGS. PROBE: (argument, value, other value) of
    # named-constructor (4); rng_seed unless the seed does not reach the sampled
    # components through the constructor (then another argument, as in the text).
    src  = re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", open(cpp, encoding="utf-8-sig").read()), flags=re.S)
    ctor = _parse_constructor(src, Class.__name__)
    assert ctor, "[R1] the constructor declaration of %s could not be parsed" % Class.__name__
    names   = [a["name"] for a in ctor]
    default = {a["name"]: a["default"] for a in ctor}
    settings = [n for n in names if n not in set(DATA_ARGS) | set(STRUCTURE_ARGS)]
    # constructor-default (1): only DATA and STRUCTURE may be required; a SETTINGS default is a literal
    bad = [n for n in settings if default[n] is None or not _is_literal(default[n])]
    assert not bad, "[R1] SETTINGS argument(s) without a literal default in the C++ signature: " + ", ".join(bad)
    bad = [n for n in DATA_ARGS if default.get(n) is not None]
    assert not bad, "[R1] DATA argument(s) with a default: " + ", ".join(bad)
    # constructor-default (2) = named-constructor (2): the minimal call by name constructs
    kw = dict(MINIMAL_KW) or {"rng_seed": 1}
    Class(**kw)
    # constructor-default (3): a pybind11::arg("x") = v needs x = v in the C++ signature
    i = re.search(r"\.def\(\s*(?:pybind11|py)::init<", src)
    assert i, "[R1] no pybind11::init<...> constructor binding"
    j = min(k for k in (src.find(".def(", i.end()), src.find(";", i.end()), len(src)) if k >= 0)
    py_def  = set(re.findall(r'(?:pybind11|py)::arg\("(\w+)"\)\s*=', src[i.start():j]))
    cpp_def = {n for n in names if default[n] is not None}
    assert py_def == cpp_def, ("[R1] default in one place only -- binding only: [%s]; C++ signature only: [%s]"
                               % (", ".join(sorted(py_def - cpp_def)), ", ".join(sorted(cpp_def - py_def))))
    # constructor-default (4): no argument name is a prefix of "Class"
    bad = [n for n in names if "Class".startswith(n)]
    assert not bad, "[R1] argument name(s) that are a prefix of 'Class': " + ", ".join(bad)
    # named-constructor (1): every argument by name, in an order different from the declaration
    full = {n: kw[n] if n in kw else _py_value(default[n]) for n in reversed(names)}
    Class(**full)
    # named-constructor (3): a wrong name is an error that names it and lists the valid ones
    try:
        Class(**kw, no_such_arg_xyz=1); err = None
    except Exception as e:
        err = str(e)
    assert err is not None and "no_such_arg_xyz" in err and all(n in err for n in names), \
        "[R1] the unknown argument 'no_such_arg_xyz' must raise an error that names it and lists the valid names"
    # named-constructor (4): the named value lands; construct -> step -> record, one model at a time
    arg, v1, v2 = PROBE
    def run(v):
        m = Class(**{**kw, arg: v}); m.step(10)
        return {k: x for k, x in by_name(m.get_current()).items() if np.size(x) == 1}
    a, b, c = run(v1), run(v1), run(v2)
    assert identical(a, b), "[R1] equal %s gave different get_current() scalars" % arg
    assert not identical(a, c), "[R1] a different %s gave equal get_current() scalars" % arg

def r1_set_current_checks(model, NEW_DATA, NEW_DATA2, STRUCTURE_KEYS):
    # set_current (1)-(5). NEW_DATA: {<key>: <v>} for EVERY DATA argument (<v> as
    # in (2)); NEW_DATA2: {<key>: <v2>} for one DATA key; STRUCTURE_KEYS: the
    # STRUCTURE argument names.
    for key, v in NEW_DATA.items():                # (1)-(3)
        assert key in model.get_current(include_data=True), \
            "[R1] get_current(include_data=True) does not report DATA key %r" % key
        h0 = hist_rows(model)
        w  = warnings_of(lambda: model.set_current({key: v}))
        assert not w, "[R1] set_current({%r: ...}) warned: %s" % (key, w)
        assert all_equal(as_numeric(model.get_current(include_data=True)[key]), as_numeric(v)), \
            "[R1] set_current: the value of %r does not land" % key
        assert h0 == hist_rows(model), "[R1] set_current appended a history row"
        model.step(1)
        assert all_equal(as_numeric(model.get_current(include_data=True)[key]), as_numeric(v)), \
            "[R1] set_current: the value of %r does not survive step()" % key
    for k in ["no_such_key_xyz"] + list(STRUCTURE_KEYS):   # (4)
        s0 = by_name(model.get_current(include_data=True))
        w  = warnings_of(lambda: model.set_current({k: np.ones(1)}))
        assert len(w) == 1 and k in w[0] and identical(s0, by_name(model.get_current(include_data=True))), \
            "[R1] set_current({%r: ...}) must change nothing and give one warning that names it" % k
    (key, v2), = NEW_DATA2.items()
    w = warnings_of(lambda: model.set_current({"no_such_key_xyz": np.ones(1), key: v2}))
    assert len(w) == 1 and all_equal(as_numeric(model.get_current(include_data=True)[key]), as_numeric(v2)), \
        "[R1] set_current: an unknown key next to %r must give one warning, %r applied" % (key, key)
    s0 = by_name(model.get_current()); h0 = hist_rows(model)   # (5)
    w  = warnings_of(lambda: model.set_current(model.get_current()))
    assert not w and identical(s0, by_name(model.get_current())) and h0 == hist_rows(model), \
        "[R1] set_current(get_current()) must emit no warning and change nothing"

def r1_last_draw_only_checks(model, cpp, ND):
    # last_draw_only (1)-(4); run when predict_at has a history branch
    # (keep_history_ inside it). ND: a newdata dict, e.g. {}.
    n = set(hist_rows(model).values())
    assert len(n) == 1, "[R1] get_history() row counts differ: %s" % hist_rows(model)
    n = n.pop()
    s0 = by_name(model.get_current()); h0 = hist_rows(model)
    one = model.predict_at(ND)
    tr  = model.predict_at(ND, True)
    trk = model.predict_at(ND, last_draw_only=True)    # (4) keyword form
    fa  = model.predict_at(ND, False)
    assert set(one) == set(tr) == set(trk) == set(fa), "[R1] predict_at keys differ between the forms"
    for k, v in one.items():
        rows = np.shape(v)[0] if np.ndim(v) else 1
        cols = np.size(v) // max(rows, 1)
        assert rows == n, "[R1] predict_at(new_data)[%r] has %d rows, not one per retained draw (%d)" % (k, rows, n)  # (1)
        assert np.size(tr[k]) == cols and np.size(trk[k]) == cols, \
            "[R1] predict_at(new_data, True)[%r] is not one draw of %d columns" % (k, cols)                     # (2)
        assert np.shape(fa[k]) == np.shape(v), "[R1] predict_at(new_data, False)[%r] differs in shape" % k
    assert identical(s0, by_name(model.get_current())) and h0 == hist_rows(model), \
        "[R1] predict_at changed get_current() or get_history()"                                                # (3)
    src = open(cpp, encoding="utf-8-sig").read()                                                               # (4) R frontend
    assert len(re.findall(r'\.method\(\s*"predict_at"', src)) >= 2, \
        "[R1] the RCPP_MODULE binds only one arity of predict_at"

def r1_newdata_size(model, SMOKE_NEWDATA, OBS_INPUTS, N_TRAIN):
    # Partial-newdata (4): a key downstream of a replaced observation-indexed
    # input has N_new times its per-observation width; any other key keeps its
    # own width. OBS_INPUTS: the observation-indexed data inputs; N_TRAIN: the
    # training N; an entry that replaces one of them uses N_new != N_TRAIN.
    # N_new = entries supplied / entries per observation of the training input
    # (a flattened design matrix counts its rows, not its entries).
    gc = model.get_current(include_data=True)
    width = {k: np.size(gc[k]) // N_TRAIN for k in OBS_INPUTS}
    edges = {k: list(v) for k, v in dict(model.get_dag()["predict_edges"]).items()}
    def descendants(keys):
        seen, frontier = set(), set(keys)
        while frontier:
            nxt = {x for k in frontier if k in edges for x in edges[k]} - seen
            seen |= nxt; frontier = nxt
        return seen
    base = single_draw(model, {})
    for nd in SMOKE_NEWDATA:
        rep = [k for k in nd if k in OBS_INPUTS]
        n_new = {np.size(nd[k]) // width[k] for k in rep}
        if not rep or n_new == {N_TRAIN}:
            continue
        assert len(n_new) == 1, "[R1] SMOKE_NEWDATA entry with unequal N_new: %s" % sorted(nd)
        n_new = n_new.pop()
        pp = single_draw(model, nd)
        for k in descendants(rep) & set(pp) & set(base):
            s0 = np.size(base[k])
            want = s0 // N_TRAIN * n_new if s0 % N_TRAIN == 0 else s0
            assert np.size(pp[k]) == want, ("[R1] predict_at(%s)[%r] has %d entries, not %d (N_new = %d)"
                                            % (",".join(sorted(nd)), k, np.size(pp[k]), want, n_new))

def r1_readapt(make_model):
    # #23 (c): readapt_NUTS leaves the chain state and the history bitwise unchanged
    m = make_model()
    for _ in range(10):
        m.step(1)
    s_before = by_name(m.get_current()); h_before = hist_rows(m)
    m.readapt_NUTS(500, False, -1)
    assert identical(s_before, by_name(m.get_current())) and h_before == hist_rows(m), \
        "[R1] readapt_NUTS changed get_current() or get_history()"

def _raises(fn):
    try:
        fn()
    except Exception as e:
        return e
    return None

def r1_kernel_control(make_model, WHITELIST_BLOCK, WHITELIST_KEYS, BLACKLIST_BLOCK=None,
                      JOINT=None, ADAPTED_METRIC=False, RJ=None, NESTED_LEAF=None,
                      ROUNDTRIP_TARGETS=(), DERIVED_UPSTREAM=None):
    # #26 (b)-(d). WHITELIST_KEYS: the get_current() keys of WHITELIST_BLOCK;
    # JOINT: (<joint_name>, <slot_name>, <value>); RJ: (<rj_name>, <gamma_key>,
    # <beta_key>); NESTED_LEAF: "inner.<inner_leaf>"; ROUNDTRIP_TARGETS: the
    # forms of the round-trip test; DERIVED_UPSTREAM: the block of (d). None /
    # () skips the part, as the R text does.
    m = make_model()
    assert _raises(lambda: m.freeze(["this_block_does_not_exist"])), "[R1] freeze of an unknown name must raise"
    assert _raises(lambda: m.freeze([])), "[R1] freeze([]) must raise"
    assert _raises(lambda: m.freeze()), "[R1] freeze() must raise"
    if BLACKLIST_BLOCK is not None:
        e = _raises(lambda: m.freeze([BLACKLIST_BLOCK]))
        assert e and "not supported" in str(e), "[R1] freeze of blacklisted %r must raise 'not supported'" % BLACKLIST_BLOCK
    m.freeze([WHITELIST_BLOCK])                    # (c)
    w = warnings_of(lambda: m.freeze([WHITELIST_BLOCK]))
    assert any("already frozen" in x for x in w), "[R1] a redundant refreeze must warn 'already frozen'"
    cur = m.get_current()
    assert all(k in cur for k in WHITELIST_KEYS), "[R1] WHITELIST_KEYS not in get_current()"
    before = by_name({k: cur[k] for k in WHITELIST_KEYS})
    m.step(1)
    assert identical(before, by_name({k: m.get_current()[k] for k in WHITELIST_KEYS})), \
        "[R1] frozen %r changed in step()" % WHITELIST_BLOCK
    m.unfreeze()
    assert len(m.get_frozen()) == 0, "[R1] unfreeze() did not clear get_frozen()"
    if JOINT is not None:
        jn, sn, val = JOINT
        m.set_current({sn: val}); m.freeze([sn])
        assert list(m.get_frozen()) == [jn + "." + sn], "[R1] get_frozen() is %s, not [%s.%s]" % (m.get_frozen(), jn, sn)
        before = {sn: m.get_current()[sn]}; m.step(1)
        assert identical(before, {sn: m.get_current()[sn]}), "[R1] frozen slot %r changed in step()" % sn
        m.unfreeze()
        if ADAPTED_METRIC:                         # pilot guard: fresh model, frozen before the first step()
            m2 = make_model(); m2.set_current({sn: val}); m2.freeze([sn])
            before = {sn: m2.get_current()[sn]}; m2.step(50)
            assert identical(before, {sn: m2.get_current()[sn]}), "[R1] frozen slot %r changed in the pilot" % sn
            m2.unfreeze()
    if RJ is not None:
        rn, gk, bk = RJ
        m.freeze([rn + "." + gk, rn + "." + bk])
        assert {rn + "." + gk, rn + "." + bk} <= set(m.get_frozen()), "[R1] rjmcmc sub-keys not in get_frozen()"
        before = by_name({k: m.get_current()[k] for k in (gk, bk)}); m.step(10)
        assert identical(before, by_name({k: m.get_current()[k] for k in (gk, bk)})), "[R1] frozen rjmcmc keys changed"
        m.unfreeze()
    if NESTED_LEAF is not None:
        m.freeze([NESTED_LEAF])
        assert NESTED_LEAF in m.get_frozen(), "[R1] dot path %r not in get_frozen()" % NESTED_LEAF
        m.step(1); m.unfreeze()
    m.freeze([WHITELIST_BLOCK])                    # quiet = True
    w = warnings_of(lambda: m.freeze([WHITELIST_BLOCK], quiet=True))
    assert not w, "[R1] quiet=True must suppress the refreeze warning"
    assert _raises(lambda: m.freeze(["this_block_does_not_exist"], quiet=True)), \
        "[R1] freeze of an unknown name must raise with quiet=True"
    m.unfreeze()
    if ROUNDTRIP_TARGETS:                          # checkpoint round trip
        m.freeze(list(ROUNDTRIP_TARGETS)); saved = list(m.get_frozen())
        assert set(saved) == set(ROUNDTRIP_TARGETS), "[R1] get_frozen() is %s" % saved
        m.unfreeze(); assert len(m.get_frozen()) == 0
        w = warnings_of(lambda: m.freeze(saved, quiet=True))
        assert not w and set(m.get_frozen()) == set(saved), "[R1] the freeze round trip is not closed and warning-free"
        m.unfreeze()
    if DERIVED_UPSTREAM is not None:               # (d)
        w = warnings_of(lambda: m.freeze([DERIVED_UPSTREAM]))
        assert any("derived key" in x for x in w), "[R1] freeze of %r must warn on the derived key" % DERIVED_UPSTREAM
        m.unfreeze()

# Run, after r1_checks(...) of the block above:
# r1_constructor_checks(<Class>, <.cpp path>, MINIMAL_KW, DATA_ARGS, STRUCTURE_ARGS)
# r1_last_draw_only_checks(model, <.cpp path>, {})      # when predict_at has a history branch
# r1_newdata_size(model, SMOKE_NEWDATA, OBS_INPUTS, N_TRAIN)
# r1_set_current_checks(model, NEW_DATA, NEW_DATA2, STRUCTURE_KEYS)
# r1_readapt(make_model)                                # when a NUTS-family child exists
# r1_kernel_control(make_model, WHITELIST_BLOCK, WHITELIST_KEYS, ...)
```

The wrapper-specific `SMOKE_NEWDATA` is a list of newdata candidates that
the validator builds in its R1 script from the `.cpp`'s DGP. Minimum coverage:

1. `list()` -- empty newdata, i.e. every data input at its training
   value; every computed node of the declared graph must be returned.
2. One entry per declared `data_input`. An omitted input that is an
   unsupplied member of a partially supplied co-indexed group is
   withheld, with everything downstream of it; any other omitted input
   stays at its training value. Example for the
   `Y ~ N(theta, v2), theta ~ N(BART(X) + spline(Z), tau^2)` model, with
   `X`, `Z` and `v2` declared as one co-indexed group:
   ```r
   SMOKE_NEWDATA <- list(
       list(),                                       # all at training values; y_rep present
       list(X = X_new),                              # f_bart only (Z, v2 withheld)
       list(X = X_new, Z = Z_new),                   # theta updated; y_rep absent (v2 withheld)
       list(X = X_new, Z = Z_new, v2 = v2_new)       # theta + y_rep both present
   )
   ```
   The third row is the smoke trigger for the silent-default-substitution
   bug: y_rep MUST be absent because v2 (per-observation variance, sized
   to N), a member of the group, is not supplied and cannot be defaulted
   from training when N changes. Data inputs indexed by the same
   observations that are not declared as one `declare_data_input_group`
   are a FAIL of Check #6 (`stateful_interface.md` Sec.5.3).
3. One entry that supplies every declared data input at its training
   value (`FULL_NEWDATA`, taken from `get_current(TRUE)`) -- the full
   prediction of the predictable-variable check.

### R2. 2-chain MCMC convergence

**Purpose:** verify the sampler actually converges to *some* stationary
distribution. Independence of whether that stationary distribution is
the *intended* posterior is the job of R3 below.

**Budget + extension policy:** start at 4000 burn + 4000 keep per chain
(the default). If `max R-hat >= 1.05` at this budget, **re-run the
chains at 20000 burn + 20000 keep per chain** and recompute. Slow-
mixing but correct samplers (e.g., high-dim latent GP, tightly-coupled
hierarchies) often reach R-hat < 1.05 only with an extended budget;
failing them at 4k+4k would be a false negative. Declare FAILURE only
if R-hat stays `>= 1.05` even at the 20k+20k budget -- at that point
the cause is almost certainly a semantic bug (parameterization,
parallel/sequential, Jacobian, dead param) rather than slow mixing;
the validator reports R2 FAIL and the fix follows Sec.0.5.

**Attempt budget:** this re-run stays within the current attempt
(Sec.0.5 defines attempt counting).

**ESS is a soft criterion, not a hard one -- but extreme degeneracy
DOES fail.** Compute `ess_ratio = min(ESS_bulk, ESS_tail) / n_keep`
and gate as follows:

| `ess_ratio` | Action |
|---|---|
| `>= 0.01` | silent pass |
| `0.005 <= ess_ratio < 0.01` | **WARN** (model mixes slowly -- log it but proceed). Hard-to-fit targets (large GPs, random-effect-heavy hierarchical, rough non-conjugate likelihoods) routinely land here without any sampler bug. |
| `< 0.005` at Stage-1 budget (4k+4k) | **trigger Stage-2 escalation** (same path as R-hat fail; rerun at 20k+20k). |
| `< 0.005` at Stage-2 budget (20k+20k) | **FAIL attempt -> trigger regenerate** (consumes `max_attempts`). |

Rationale for the `0.005` floor: any reasonable upper bound on
"hard-but-legitimate" model difficulty puts the WARN ceiling at
`ess_ratio ~= 0.01` (a GP / hierarchical / non-conjugate target
struggling at long chains still gives ~1 effective sample per 100
keep iterations). A ratio half that (`< 0.005`) means **fewer than
20 independent samples at the 4k+4k Stage-1 budget, or fewer than
100 at the 20k+20k Stage-2 budget** -- too few to support any honest
posterior summary, and almost always a sampler-side bug (wrong
initial step size, insufficient `n_warmup_first_call`, wrong metric
type, missing reparameterisation), not legitimate model difficulty.
Failing at this floor catches "PASS but useless" outputs (R-hat
marginally < 1.05 because chains move slowly enough to look
stationary, even though virtually no independent samples were
produced) that the R-hat gate alone lets through.

The escalation mirrors the R-hat ladder exactly: budget bump first
(Stage 1 -> Stage 2 within the current attempt, no `max_attempts`
consumed), then full regenerate.

**R code to emit (the two chains run in parallel here via `doParallel` +
`foreach`; run one after the other, as a runner may do, they give the same
R2 result):**
```r
suppressPackageStartupMessages({
    library(doParallel)
    library(foreach)
})

# ----- chain runner: builds the model, runs warmup + keep, returns the kept draws --
# `newdata` is the predict_at input (defaults to list() = posterior predictive
# at training X). Pass `list(X = X_new, Z = Z_new, ...)` to get R3's BPV /
# LOO at held-out covariates. Whatever the user passes is forwarded
# verbatim to model$predict_at(); the framework's BFS rule determines
# which downstream keys come back (see Semantic #6 -- silent default-
# substitution inside refreshers is forbidden).
# Name and signature per codegen_r_runner.md's HARD RULE: model-specific name,
# every data input a PARAMETER (never closed over from the outer scope), and
# n_burnin / n_keep. The %dopar% call below uses exactly this.
# <data_args>: the DATA and STRUCTURE arguments, by name. A model with a bart /
# genbart / softbart child is also constructed with keep_tree = TRUE
# (history-path prediction at new X). A run that freezes a block calls
# m$freeze(...) after new() and lists the names in frozen_names (R2.f).
run_chain_<ClassName> <- function(<data_args>, seed, n_burnin, n_keep,
                                  newdata = list()) {
    m <- new(<ClassName>, <data_args>, rng_seed = as.integer(seed), keep_history = TRUE)
    t0 <- Sys.time()
    m$step(n_burnin)
    m$step(n_keep)
    t1 <- Sys.time()
    # get_history() and predict_at() hold one row per sweep (burn-in + keep):
    # return the kept rows only, as codegen_r_runner.md's run_chain does.
    keep_idx <- (n_burnin + 1L):(n_burnin + n_keep)
    slice <- function(lst) lapply(lst, function(x)
        if (is.null(dim(x))) x[keep_idx] else x[keep_idx, , drop = FALSE])
    list(hist     = slice(m$get_history()),
         pp       = slice(m$predict_at(newdata)),   # for R3
         wall_sec = as.numeric(difftime(t1, t0, units = "secs")))
}

# ----- 2-worker cluster: each worker independently sources the .cpp ---------
# Rcpp module objects cannot be serialised across worker processes, so we
# cannot build the model in the parent and ship it to a worker. Instead each
# worker compiles / loads the .cpp on startup; the constructor call inside
# `run_chain` then happens entirely in the worker's address space. Compile
# is cached by Rcpp on the second worker, so this only adds one compile.
cl <- parallel::makeCluster(2L)
doParallel::registerDoParallel(cl)
on.exit(parallel::stopCluster(cl), add = TRUE)

parallel::clusterEvalQ(cl, {
    library(AI4BayesCode)
    ai4bayescode_source("<ClassName>.cpp")  # relative to the output folder (Sec.0.3)
})
# NOTE: run_chain_<ClassName>() takes every data input as a PARAMETER
# (codegen_r_runner.md HARD RULE -- never closes over globals), so the
# only thing the workers need exported is the data objects passed at the
# call site below:
parallel::clusterExport(cl, c("y_obs"))   # e.g. add "X_obs", "K_data", etc.

# ----- Stage 1 -- default budget ---------------------------------------------
n_burn <- 4000L; n_keep <- 4000L
t_par_0 <- Sys.time()
chains  <- foreach(seed = c(101L, 202L)) %dopar%
               run_chain_<ClassName>(y_obs, seed, n_burn, n_keep)
total_wall_sec <- as.numeric(difftime(Sys.time(), t_par_0, units = "secs"))
c1 <- chains[[1L]]; c2 <- chains[[2L]]

# ----- helpers (unchanged from the sequential version) ---------------------
pack2 <- function(x1, x2) {
    if (is.null(dim(x1))) {
        array(cbind(x1, x2), dim = c(length(x1), 2, 1))
    } else {
        arr <- array(NA_real_, dim = c(nrow(x1), 2, ncol(x1)))
        arr[, 1, ] <- x1; arr[, 2, ] <- x2
        arr
    }
}
# Keys of the gate, written by the generator from the composite; each is
# character(0) when it does not apply.
EXCHANGEABLE_KEYS <- character(0)   # R2.L: rows sorted per draw, e.g. c("mu", "pi", "stick_V")
UNGATED_KEYS      <- character(0)   # R2.L: left out, e.g. "z" and label-swap accept counters
VI_PARAMS         <- character(0)   # R2-VI: VI children, left out with "<name>__vi_history"
frozen_names      <- character(0)   # R2.f: the names run_chain_<ClassName>() freezes
diag_one <- function(h1, h2) {
    rh_all <- c(); eb_all <- c(); et_all <- c()
    names_all <- c()
    gated <- setdiff(names(h1), c(UNGATED_KEYS, VI_PARAMS, paste0(VI_PARAMS, "__vi_history")))
    for (nm in gated) {
        x1 <- h1[[nm]]; x2 <- h2[[nm]]
        if (nm %in% EXCHANGEABLE_KEYS && !is.null(dim(x1)) && ncol(x1) >= 2L) {
            x1 <- t(apply(x1, 1, sort)); x2 <- t(apply(x2, 1, sort))   # sorted per draw
        }
        arr <- pack2(x1, x2)
        rh  <- apply(arr, 3, posterior::rhat)
        eb  <- apply(arr, 3, posterior::ess_bulk)
        et  <- apply(arr, 3, posterior::ess_tail)
        rh_all <- c(rh_all, rh); eb_all <- c(eb_all, eb); et_all <- c(et_all, et)
        names_all <- c(names_all, rep(nm, length(rh)))
    }
    list(max_rhat = max(rh_all, na.rm = TRUE),
         min_eb   = min(eb_all, na.rm = TRUE),
         min_et   = min(et_all, na.rm = TRUE))
}

h1 <- c1$hist; h2 <- c2$hist   # kept draws (run_chain drops the burn-in rows)
d  <- diag_one(h1, h2)

# ----- Stage 2 -- extend to 20k+20k if Stage 1 R-hat OR ESS gate fails ------
# Reuse the same cluster (no need to rebuild workers).
ess_ratio_stage1 <- min(d$min_eb, d$min_et) / n_keep
if (d$max_rhat >= 1.05 || ess_ratio_stage1 < 0.005) {
    cat(sprintf(
        "[R2] R-hat = %.3f, ess_ratio = %.5f at %d+%d; extending to 20000+20000 to check\n",
        d$max_rhat, ess_ratio_stage1, n_burn, n_keep))
    n_burn <- 20000L; n_keep <- 20000L
    t_par_0 <- Sys.time()
    chains <- foreach(seed = c(101L, 202L)) %dopar%
                  run_chain_<ClassName>(y_obs, seed, n_burn, n_keep)
    total_wall_sec <- total_wall_sec +
        as.numeric(difftime(Sys.time(), t_par_0, units = "secs"))
    c1 <- chains[[1L]]; c2 <- chains[[2L]]
    h1 <- c1$hist; h2 <- c2$hist
    d  <- diag_one(h1, h2)
}

# Hard failures (both gates symmetric -- trigger regenerate via stopifnot).
stopifnot(d$max_rhat < 1.05)
ess_ratio <- min(d$min_eb, d$min_et) / n_keep
if (ess_ratio < 0.005) {
    stop(sprintf(
        "[R2] ess_ratio = %.5f < 0.005 at %d+%d -- sampler effectively stuck (e.g. dual-averaging overshoot on near-singular Cholesky; wrong initial_step_size; insufficient n_warmup_first_call; wrong metric type; missing reparameterisation). Bumping budget alone won't fix this; regenerate.",
        ess_ratio, n_burn, n_keep))
}

# Soft warn for low-but-legit ESS (model mixes slowly but not stuck).
if (ess_ratio < 0.01) {
    warning(sprintf(
        "[R2] Low ESS (warn, not fail): min_ESS_bulk=%.0f min_ESS_tail=%.0f at budget %d+%d -> ess_ratio=%.4f. Hard-to-fit targets (large GPs, hierarchical, non-conjugate likelihoods) can have legitimately low ESS in this range.",
        d$min_eb, d$min_et, n_burn, n_keep, ess_ratio))
}

# `total_wall_sec` is the actual elapsed wall time across both stages --
# report it (not c1$wall_sec + c2$wall_sec, which double-counts in parallel)
# at the end of the runner.
```

If R-hat stays >= 1.05 even at the 20k+20k extended budget, the likely
cause is a Semantic bug (parameterization, parallel/sequential,
Jacobian, dead param) -- the validator reports R2 FAIL and the fix follows
Sec.0.5 -- but if the model has exchangeable components, first check that
`EXCHANGEABLE_KEYS` / `UNGATED_KEYS` list them (R2.L).

### R2.L. Label switching

If the model has exchangeable component labels (mixtures, HMM states, LDA
topics, DP/BNP clusters), a high raw per-component R-hat can be benign
label switching, not a convergence failure. The sampler has no ordering
constraint, and the R2 gate (`diag_one` above; `r2_diag` in both runner
templates) uses label-invariant statistics:

- `EXCHANGEABLE_KEYS`: history keys whose columns are exchangeable
  component slots (mixture / DP / PY atoms, weights and sticks, e.g. `mu`,
  per-component `lambda` / `sigma` / `shape` / `rate`, `pi`, `stick_V`; HMM
  per-state parameters; LDA `theta` and `phi`). Before R-hat and ESS, each
  draw (row) of such a key is replaced by its sorted values (R
  `t(apply(x, 1, sort))`, Python `np.sort(x, axis=1)`), the statistic that
  `order_components = TRUE` computes in `ai4bayescode_rhat_summary` /
  `ai4bayescode_diagnose` (R) and `rhat_summary` / `diagnose` (Python).
- `UNGATED_KEYS`: history keys left out of the gate: per-observation
  allocations (`z`, LDA token `z`), which no per-draw sort makes
  label-invariant, and label-swap accept counters.

The generator writes both vectors in the runner from the composite; both
are empty for a model without exchangeable components. Relabeled posterior
summaries follow `label_switching.md`. Factor-loading sign flips are
removed by identification (`joint_nuts_failure.md` Form E: lower-triangular
`W` with positive diagonal, unless the user model imposes another one, e.g.
CFA `psi := 1`), not by the gate.

### R2.f. Frozen-parameter exclusion (kernel-control)

**When this rule fires.** The wrapper has one or more currently-frozen
child blocks (i.e., `m$get_frozen()` returns a non-empty CharacterVector).
See interface.md Sec.1 kernel-control category and Check #26.

**Why exclusion is necessary.** A frozen block's key in `get_history()`
appears as a constant column (the composite appends the same value every
skipped `step()` to preserve shape for `posterior::rhat`, `pack2`, and
the kept-row slice of `run_chain_<ClassName>()`). `posterior::rhat`
returns `NaN` on a constant column; if included, the max-aggregation
`max(rh_all, na.rm = TRUE)` silently drops it, but the summary still lists
NaN entries that confuse downstream inspection.

**The rule.** BEFORE calling `diag_one(h1, h2)` (or any per-key R-hat /
ESS aggregation), filter `h1` / `h2` to exclude the history keys of the
names in `frozen_names`, the runner-scope copy of what `m$get_frozen()`
returns inside `run_chain_<ClassName>()` (no model object exists at runner
scope):

```r
frozen  <- frozen_names   # names run_chain_<ClassName>() freezes (Sec.R2)
# get_frozen() names -> get_history() keys: "<child>.<sub>" -> "<sub>"; a
# whole-block-frozen joint_nuts_block / rjmcmc_block child -> its slot names /
# gamma_key and beta_key (CHILD_KEYS, written from the .cpp)
CHILD_KEYS  <- list()   # e.g. list(<joint_name> = c("<slot>", ...), <rj_name> = c("<gamma_key>", "<beta_key>"))
frozen_keys <- unlist(lapply(frozen, function(f)
    if (f %in% names(CHILD_KEYS)) CHILD_KEYS[[f]] else sub("^.*\\.", "", f)))
h1_free <- h1[setdiff(names(h1), frozen_keys)]
h2_free <- h2[setdiff(names(h2), frozen_keys)]
d       <- diag_one(h1_free, h2_free)
```

The convergence gate (`d$max_rhat < 1.05`) is then computed only over
the free (non-frozen) parameters -- which is the correct semantic: the
frozen parameters are not being sampled, so convergence of the sampler
concerns only the free ones.

**Report the excluded params.** The runner MUST log the exclusion so
the user can verify their intent:

```r
excluded <- intersect(names(h1), frozen_keys)
if (length(excluded) > 0L)
    cat(sprintf("[R2.f] Excluded %d frozen param(s) from R-hat/ESS: %s\n",
                length(excluded), paste(excluded, collapse = ", ")))
```

**Interaction with R2.s.** R2.f fires PRIOR to R2.s. Frozen params are
excluded FIRST (they have no draws in any meaningful sense); R2.s then
applies its spike-and-slab filter to whatever remains. The two
rules are orthogonal -- a wrapper can use both simultaneously
(e.g., freeze sigma in a probit extension of a spike-and-slab regression).

### R2.s. Conditional-relevance R-hat exclusion (spike-and-slab -- slab DISTRIBUTION parameters)

**Inclusion indicator convention.** Throughout this section,
`I_j  in  {0, 1}` denotes the binary inclusion indicator for slab-modelled
coordinate `j`:
  - `I_j = 0`: **spike state**. The slab-modelled parameter `beta_j` is at
    the Dirac spike (`beta_j == 0` deterministically -- no randomness).
  - `I_j = 1`: **slab state**. The slab-modelled parameter `beta_j` is
    drawn from the slab distribution (e.g.
    `beta_j | tau^2_beta_j ~ N(0, tau^2_beta_j)`).

**What this rule targets -- and what it does NOT.** This rule does NOT
filter the slab-modelled parameter `beta_j` itself. Under the Dirac spike,
`beta_j == 0` deterministically when `I_j = 0` -- this is informative
(the data says the coordinate is irrelevant), not arbitrary. R-hat on
the raw `beta_j` chain is the standard rank-normalized R-hat under Sec.R2.

The arbitrary draws are the **slab distribution's own parameters** --
quantities that govern the slab density and that the sampler must
update only via observations of `beta_j`:

  - **Per-coordinate slab distribution parameters** -- e.g. the per-`j`
    slab variance `tau^2_beta_j` (when `beta_j | tau^2_beta_j ~ N(0, tau^2_beta_j)`), or a
    per-`j` slab scale. When `I_j = 0` there is no `beta_j` observation
    to update `tau^2_beta_j`; the sampler draws it from its prior, producing
    arbitrary draws with no posterior content. **Filter these.**
  - **Shared slab hyperparameters** -- e.g. a global `lambda` governing all
    per-coordinate `tau^2_beta_j` via a shared higher-level prior. These ARE
    NOT filtered: the global hyperparameter is informed by the
    marginal distribution of all `tau^2_beta_j` across `j`, and cannot
    "go off" the way an individual `tau^2_beta_j` can when its `I_j = 0`.

**Summary (tracked normally under Sec.R2):**
  - Indicators `I_j` (`gamma_j`, `delta_j`) themselves -- between-chain
    disagreement on inclusion frequency IS posterior-relevant.
  - Slab-modelled parameter `beta_j` itself -- `beta_j == 0` in spike state
    gives zero between-chain variance contribution; slab-state draws
    give the standard rank-normalized R-hat. No filtering needed.
  - Effective values `beta_eff_j = I_j x beta_j` -- informative everywhere.
  - Shared slab hyperparameters -- informative everywhere (no spike
    state at the global level).

**Filtered (use only `I_j = 1` draws):**
  - Per-coordinate slab distribution parameters (per-`j` slab variance
    `tau^2_beta_j`, per-`j` slab scale, etc.) -- and ONLY these.

This rule applies to Dirac and continuous-spike (Class 2a) spike-and-slab
alike; in Class 2a a per-coordinate slab parameter that also sets the spike
variance (e.g. `v0 * tau^2_beta_j`) is gated raw.

**When this rule fires.** The validator detects a
`(slab_dist_param_j, I_j)` pair in the wrapper's `get_history()`
output by either:
  1. an entry of the runner's `INCL_PAIRS` registry below (preferred --
     the generator writes one entry, slab-distribution key -> indicator
     key, for each per-coordinate slab distribution parameter), OR
  2. the conventional `rjmcmc_block` naming pair extended to slab
     distribution parameters (`gamma -> tau2_beta`,
     `delta -> tau2_theta`) when `INCL_PAIRS` has no entry for it.

`get_history()` carries no metadata key: every entry is a per-draw matrix
(R1).

If neither matches, this rule does not fire; the chain participates
in max R-hat aggregation under the standard Sec.R2 rules.

**The rule.** For each `(slab_dist_param_j, I_j)` pair and each
coordinate `j`:

1. `mask_c[j, :] = (I_j chain_c draws == 1)` for `c  in  {1, 2}`.
2. `n_live = min(sum(mask_1[j, :]), sum(mask_2[j, :]))`.
3. If `n_live < 100`: skip this coordinate from max R-hat aggregation
   entirely (insufficient live draws to support a meaningful R-hat).
4. Else: take the first `n_live` entries of
   `slab_dist_param_j chain1[mask_1[j, :]]` and
   `slab_dist_param_j chain2[mask_2[j, :]]`; compute R-hat and ESS --
   `posterior::rhat` / `ess_bulk` / `ess_tail` (R), or `AI4BayesCode.rhat` /
   `ess_bulk` / `ess_tail` on `np.column_stack([chain1, chain2])`, shape
   `(n_live, 2)` (Python) -- on that filtered, truncated pair.

The truncation in step 4 is order-preserving -- keep the first
`n_live` live draws of each chain, not a random subsample. This
preserves the within-chain autocorrelation structure that R-hat
assumes.

**Code to emit (R), replacing the inner loop of `diag_one` (`r2_diag` in
codegen_r_runner.md):**

```r
# Inclusion-pair registry -- KEYS are the per-coordinate slab
# DISTRIBUTION parameters (slab variance, slab scale, etc.), NOT the
# slab-modelled beta_j / theta_jk themselves. Values are the corresponding
# inclusion indicator keys of get_history(). The generator writes this
# list in the runner from the wrapper's slab parameterization.
INCL_PAIRS <- list(tau2_beta = "gamma", tau2_theta = "delta")

filtered_rhat <- function(Y1, Y2, I1, I2) {
    # Y1, Y2: (n_keep x p) matrices of slab-distribution-parameter draws.
    # I1, I2: (n_keep x p) {0, 1} matrices of inclusion indicators.
    # Returns per-coordinate R-hat (rh) and ESS (eb, et), NA for coords
    # below the n_live = 100 floor. ESS is multiplied by n_keep / n_live, so
    # that Sec.R2's ess_ratio = min(ESS) / n_keep equals ESS / n_live here.
    coerce <- function(x) if (is.null(dim(x))) matrix(x, ncol = 1L) else x
    Y1 <- coerce(Y1); Y2 <- coerce(Y2); I1 <- coerce(I1); I2 <- coerce(I2)
    rh <- eb <- et <- rep(NA_real_, ncol(Y1))
    for (j in seq_len(ncol(Y1))) {
        m1 <- as.logical(I1[, j] == 1)
        m2 <- as.logical(I2[, j] == 1)
        n_live <- min(sum(m1), sum(m2))
        if (n_live < 100L) next
        pair <- cbind(Y1[m1, j][seq_len(n_live)],
                      Y2[m2, j][seq_len(n_live)])   # n_live x 2 chains
        rh[j] <- posterior::rhat(pair)
        eb[j] <- posterior::ess_bulk(pair) * nrow(Y1) / n_live
        et[j] <- posterior::ess_tail(pair) * nrow(Y1) / n_live
    }
    list(rh = rh, eb = eb, et = et)
}

# Inside diag_one(h1, h2) (Sec.R2), the loop over the gated keys becomes:
for (nm in gated) {
    if (nm %in% names(INCL_PAIRS)) {
        # Per-coordinate slab DISTRIBUTION parameter -- filter by its
        # inclusion indicator (use only I_j = 1 draws).
        ind <- INCL_PAIRS[[nm]]
        f  <- filtered_rhat(h1[[nm]], h2[[nm]], h1[[ind]], h2[[ind]])
        ok <- !is.na(f$rh)   # drop NAs (coords below n_live floor)
        rh <- f$rh[ok]; eb <- f$eb[ok]; et <- f$et[ok]
    } else {
        # Everything else (beta_j, indicators, effective values, shared
        # slab hyperparameters): standard rank-normalized R-hat and ESS.
        x1 <- h1[[nm]]; x2 <- h2[[nm]]
        if (nm %in% EXCHANGEABLE_KEYS && !is.null(dim(x1)) && ncol(x1) >= 2L) {
            x1 <- t(apply(x1, 1, sort)); x2 <- t(apply(x2, 1, sort))   # R2.L
        }
        arr <- pack2(x1, x2)
        rh  <- apply(arr, 3, posterior::rhat)
        eb  <- apply(arr, 3, posterior::ess_bulk)
        et  <- apply(arr, 3, posterior::ess_tail)
    }
    rh_all <- c(rh_all, rh); eb_all <- c(eb_all, eb); et_all <- c(et_all, et)
    names_all <- c(names_all, rep(nm, length(rh)))
}
# diag_one's return list (max_rhat, min_eb, min_et) is unchanged.
```

**Python equivalent** uses `numpy` boolean masks + `AI4BayesCode.rhat` /
`ess_bulk` / `ess_tail` on an `(n_draws, 2)` array per component:

```python
import numpy as np
from AI4BayesCode import rhat, ess_bulk, ess_tail

# KEYS are per-coordinate slab DISTRIBUTION parameters (slab variance,
# slab scale, etc.) -- NOT the slab-modelled beta_j / theta_jk themselves.
INCL_PAIRS = {"tau2_beta": "gamma", "tau2_theta": "delta"}

def _cols(a):                      # (n_draws,) or (n_draws, p) -> (n_draws, p)
    a = np.asarray(a, dtype=float)
    return a.reshape(a.shape[0], -1)

def filtered_rhat(Y1, Y2, I1, I2, n_live_floor=100):
    # Per-coordinate R-hat and ESS (ESS times n_keep / n_live, as in R);
    # NaN for coords below the n_live floor.
    Y1, Y2, I1, I2 = (_cols(a) for a in (Y1, Y2, I1, I2))
    rh, eb, et = (np.full(Y1.shape[1], np.nan) for _ in range(3))
    for j in range(Y1.shape[1]):
        m1 = (I1[:, j] == 1); m2 = (I2[:, j] == 1)
        n_live = min(int(m1.sum()), int(m2.sum()))
        if n_live < n_live_floor: continue
        pair = np.column_stack([Y1[m1, j][:n_live], Y2[m2, j][:n_live]])  # (n_live, 2)
        scale = Y1.shape[0] / n_live
        rh[j], eb[j], et[j] = rhat(pair), ess_bulk(pair) * scale, ess_tail(pair) * scale
    return rh, eb, et

# In diag_one, over the gated keys (UNGATED_KEYS, VI_PARAMS and their
# "__vi_history" keys left out, Sec.R2):
skip = set(UNGATED_KEYS) | set(VI_PARAMS) | {v + "__vi_history" for v in VI_PARAMS}
rh_all, eb_all, et_all = [], [], []
for nm, arr in h1.items():
    if nm in skip:
        continue
    if nm in INCL_PAIRS:
        # Per-coordinate slab DISTRIBUTION parameter -- filter.
        ind = INCL_PAIRS[nm]
        rh, eb, et = filtered_rhat(arr, h2[nm], h1[ind], h2[ind])
        ok = ~np.isnan(rh)
        rh, eb, et = rh[ok], eb[ok], et[ok]
    else:
        # beta_j, indicators, effective values, shared slab hyperparams:
        # standard rank-normalized R-hat and ESS, per component.
        a1, a2 = _cols(arr), _cols(h2[nm])
        if nm in EXCHANGEABLE_KEYS and a1.shape[1] >= 2:
            a1, a2 = np.sort(a1, axis=1), np.sort(a2, axis=1)   # R2.L
        pairs = [np.column_stack([a1[:, j], a2[:, j]]) for j in range(a1.shape[1])]
        rh = np.array([rhat(x) for x in pairs])
        eb = np.array([ess_bulk(x) for x in pairs])
        et = np.array([ess_tail(x) for x in pairs])
    rh_all += rh.tolist(); eb_all += eb.tolist(); et_all += et.tolist()
max_rhat = float(np.nanmax(rh_all))
min_eb, min_et = float(np.nanmin(eb_all)), float(np.nanmin(et_all))
```

The Sec.R2 budget escalation policy (4k -> 20k) applies UNCHANGED with the
filtered R-hat above as the gate value. The ESS gate (Sec.R2's
`ess_ratio` floor) operates on the filtered slab-distribution-parameter
draws for `(slab_dist_param_j, I_j)` pairs, with `n_live` in place of
`n_keep` as the `ess_ratio` denominator for a filtered coordinate, and on
the raw chains for everything else -- the rationale is identical to the
R-hat rule.

### R2-VI. PSIS-k-hat for VI children (Layer-3 runtime diagnostic)

**Trigger**: wrapper has any VI children (pure-VI or hybrid mode).

**Purpose**: R-hat above doesn't apply to VI blocks -- there is no
"chain of posterior samples" to compute R-hat from; the variational q
is one point in parameter space at convergence. The right diagnostic
is the **Pareto-Smoothed Importance Sampling shape parameter k-hat**
(Yao, Vehtari, Simpson, Gelman 2018; refined by Dhaka et al. 2021),
which measures how close q is to the true posterior p via the
importance-weight distribution.

For pure-VI samplers: this section replaces R2 entirely (skip the
R-hat section above). For hybrid samplers: BOTH R2 (R-hat on MCMC
children) AND R2-VI (k-hat on VI children) run; both must pass. R2's
`diag_one` leaves `VI_PARAMS` and `paste0(VI_PARAMS, "__vi_history")` out
of the gate, so its R-hat and ESS cover the MCMC keys only.

**Budget**: S = 1000 q-samples per VI child. Computation is
embedded in the C++ VI block's terminal step (when SKL termination
fires) and the resulting `final_khat` is exposed as the last column of
the matrix `model$get_history()[["<vi_child>__vi_history"]]` (#21 (c)).
R-side just reads + gates.

**3-tier thresholds** (Yao 2018 + Dhaka 2021 confirmed):

| k-hat range | Verdict | Action |
|---|---|---|
| < 0.5 | PASS | report directly; PSIS-reweighting optional |
| 0.5 - 0.7 | CAUTION | report with PSIS-reweighted expectations only; flag in summary; downstream R3 BPV / LOO MUST use PSIS-reweighted samples |
| >= 0.7 | FAIL | retry per `start.md` failure-recovery policy (up to 5 attempts): increase optimizer epochs, switch to non-centered reparam, try full-rank on the largest |k-hat_marginal| component, drop tau to 0.05, init from multiple seeds and pick best ELBO |

**R code to emit (after the R2 R-hat block, conditional on
`length(VI_PARAMS) > 0`):**

```r
# ----- R2-VI: PSIS-k-hat for VI children ---------------------------------------
# VI_PARAMS (defined once in the R2 block): codegen hardcodes the list of VI
# children (matches what was wired in the composite), e.g. c("alpha", "A",
# "b_0", "b") for a hybrid BNN; empty means pure-MCMC sampler and this
# section is omitted.

if (length(VI_PARAMS) > 0L) {
    h1_full <- c1$hist        # kept rows; final_khat is the same in every row
    h2_full <- c2$hist

    khat_summary <- data.frame(param = character(),
                               khat_seed1 = numeric(),
                               khat_seed2 = numeric(),
                               verdict = character(),
                               stringsAsFactors = FALSE)

    for (nm in VI_PARAMS) {
        # final_khat: last column of the "<nm>__vi_history" matrix, filled at
        # the SKL-termination step (one scalar per chain, NaN before it).
        vh1 <- h1_full[[paste0(nm, "__vi_history")]]
        vh2 <- h2_full[[paste0(nm, "__vi_history")]]
        k1 <- if (is.null(vh1)) NULL else vh1[nrow(vh1), ncol(vh1)]
        k2 <- if (is.null(vh2)) NULL else vh2[nrow(vh2), ncol(vh2)]
        if (is.null(k1) || is.null(k2) || !is.finite(k1) || !is.finite(k2)) {
            stop(sprintf(
                "[R2-VI] VI child '%s' did not expose final_khat. Check the block emits S=1000 q-samples + log p~q + Pareto-fit on SKL termination.",
                nm))
        }
        k_worst <- max(k1, k2)
        verdict <- if (k_worst < 0.5) "PASS"
                   else if (k_worst < 0.7) "CAUTION"
                   else "FAIL"
        khat_summary <- rbind(khat_summary, data.frame(
            param = nm, khat_seed1 = k1, khat_seed2 = k2,
            verdict = verdict, stringsAsFactors = FALSE))
    }

    cat("\n[R2-VI] PSIS-k-hat per VI child (worst across 2 seeds):\n")
    print(khat_summary)

    # CAUTION: warn + flag, do not stopifnot. Downstream R3 must reweight.
    cautions <- khat_summary[khat_summary$verdict == "CAUTION", , drop = FALSE]
    if (nrow(cautions) > 0L) {
        warning(sprintf(
            "[R2-VI] CAUTION: %d VI children have 0.5 <= k-hat < 0.7. Posterior expectations require PSIS reweighting; CIs may still be biased small. Affected: %s",
            nrow(cautions), paste(cautions$param, collapse = ", ")))
    }

    # FAIL is the hard gate.
    fails <- khat_summary[khat_summary$verdict == "FAIL", , drop = FALSE]
    stopifnot(nrow(fails) == 0L)
}

# ----- ELBO trajectory plot (always emitted when VI_PARAMS non-empty) -------
if (length(VI_PARAMS) > 0L) {
    # One panel per VI child; per chain a separate line.
    op <- par(mfrow = c(ceiling(length(VI_PARAMS) / 2), 2),
              mar = c(3.5, 3.5, 2.5, 0.5), mgp = c(2, 0.7, 0))
    on.exit(par(op), add = TRUE)
    for (nm in VI_PARAMS) {
        elbo1 <- c1$hist[[paste0(nm, "__vi_history")]][, 1]   # column 1 = elbo
        elbo2 <- c2$hist[[paste0(nm, "__vi_history")]][, 1]
        ylim <- range(c(elbo1, elbo2), na.rm = TRUE, finite = TRUE)
        plot(elbo1, type = "l", col = "steelblue",
             xlab = "optimizer step", ylab = "ELBO",
             main = sprintf("%s -- ELBO trajectory", nm),
             ylim = ylim)
        lines(elbo2, col = "tomato")
        legend("bottomright", c("seed 101", "seed 202"),
               col = c("steelblue", "tomato"), lty = 1, bty = "n")
    }
}
```

**Why joint k-hat, not per-marginal?** Yao 2018 Sec.4 demonstrates that
per-marginal k-hat can be deceptively low when the joint posterior has
strong correlations the mean-field q fails to capture. The joint k-hat
uses the full eta vector log-density ratio and is the safe single-
number summary.

**Why S = 1000?** Dhaka 2021 Sec.3 calibrates this against the Pareto
fit's variance; smaller S inflates k-hat estimation noise. Larger S
(e.g., 10K) is cheap if needed for borderline cases -- bump it in the
block's termination computation if k-hat hovers near 0.7.

**Action chain on FAIL** (the codegen agent runs these in order
within `max_attempts` (Sec.0.5), escalating between attempts):

1. **Increase optimizer epochs / loosen tau to 0.05**: maybe q just
   hasn't converged; re-run RAABBVI with tau_terminal = 0.05.
2. **Non-centered reparameterization**: for hierarchical VI'd
   parameters (random-effects, group means), the centered
   parameterization gives a posterior that mean-field cannot
   capture. Switch to non-centered theta_j = mu + tau * eta_j (eta_j ~ q
   instead of theta_j ~ q).
3. **Full-rank on largest |k-hat_marginal|**: identify the coordinate
   with the largest marginal-k-hat contribution and promote it (and a
   tight cluster of neighbours) into a full-rank subset.
4. **Multiple-init + pick best ELBO**: the optimizer may have
   landed in a poor mode; re-run from K different seeds and keep
   the run with highest lambda-bar-ELBO at termination.
5. **Fall back to MCMC for this parameter**: if all four fail and
   the parameter is amenable to MCMC, switch the engine back to
   MCMC for it (degrades pure-VI to hybrid, or hybrid back to
   pure-MCMC).

If still failing at the `max_attempts` cap, report per the `start.md` failure-
recovery policy and stop; the user decides.

### R3. Posterior check (Bayesian p-values + PSIS-LOO)

**Purpose:** detect miscalibrated generative models -- the sampler's
posterior converges but to the **wrong** stationary distribution. R2
cannot catch this (a biased sampler can still be R-hat-clean if the
bias is the same across chains). R3 is the check that the posterior
matches the stated observation model.

**Reuses the 2 chains from R2** -- no new MCMC budget. Requires
`keep_history = TRUE` (already set in R2's `run_chain`) and a
stochastic-refresher-backed `predict_at` in the wrapper (see
`skills/codegen_cpp.md` Sec.6a for templates).

**Semantics when kernel-control freeze is active.** If `m$get_frozen()`
(in the runner: `frozen_names`, R2.f)
is non-empty (i.e., one or more child blocks are held at fixed values
via `m$freeze(...)`), R3.a Bayesian p-values and R3.b PSIS-LOO become
**conditional** statistics -- conditional on the frozen parameter values,
not marginal over their posterior. `pointwise_loglik(y_i | theta_current)`
with (say) sigma held at 1 is a conditional log-likelihood; LOO computed
from it is conditional-LOO, and BPV is conditional-BPV. This is NOT
incorrect -- it answers a different question ("how well does the model
with sigma pinned at 1 fit the data?") -- but the runner MUST surface
the change of semantics to the user:

```r
if (length(frozen_names) > 0L) {
    cat(sprintf(
        "[R3] NOTE: %d frozen param(s) (%s) -- R3.a BPV / R3.b LOO are\n",
        length(frozen_names), paste(frozen_names, collapse = ", ")))
    cat("      CONDITIONAL on the frozen values, not marginal. Interpret\n")
    cat("      as posterior predictive given the pinned parameters, not\n")
    cat("      unconditional model-vs-data fit.\n")
}
```

The Bayesian p-value thresholds and PSIS-k-hat diagnostic targets are
unchanged; the interpretation is.

#### R3.a Bayesian posterior-predictive p-values

```r
pp <- model$predict_at(list())       # no-input posterior predictive
y_rep <- pp$y_rep                    # n_draws x N matrix
# <response>_rep: substitute the response name when it is not y
```

works **uniformly** for every model -- no-input (DirichletSimplex,
BetaBernoulli, etc.) or has-input (BartNoise, ARDLasso). The
`predict_rng_` member in each wrapper gives reproducible samples given
the same construction seed.

**Summary statistics** -- pick by observation support:
- continuous y: `mean, sd, min, max, q25, q75`
- binary y:  `mean`
- count y:   `mean, sd, max`

**Bayesian p-value:** `pv(T) = mean(T(y_rep_d) >= T(y_obs))` for each T.

**Verdict (R3.a BPV is a GATE -- it FAILS the attempt, unlike the
diagnostic-only R3.b PSIS-LOO below). Gate on the CENTRAL statistics
only** -- `mean`, `sd`, `q25`, `q75`. The order statistics `min` / `max`
are legitimately extreme under a correct model, so they are PRINTED but
never gated:
- every central pv in (0.05, 0.95) -> PASS
- exactly ONE central statistic outside -> WARN, not a failure, WHEN the
  support gives two or more central statistics. Each has ~2*pv_lo chance of
  landing outside under a CORRECT model, so "at least one outside" is
  expected in roughly a third of clean 4-statistic runs; gating on it would
  false-fail correct samplers. **When the support gives exactly ONE central
  statistic (binary y -> `mean`), that one gates on its own** -- otherwise
  R3.a can never fail a binary model.
- TWO OR MORE central statistics outside simultaneously -> **FAIL** the
  attempt (semantic bug: the posterior predictive does not reproduce
  the data). The fix follows Sec.0.5.
- **Narrower pass band (0.10, 0.90) when the sampler uses
  `joint_nuts_block`** -- silent
  miscalibration bugs in concatenate-and-slice code are more insidious
  (see Check #11).

#### R3.b PSIS-LOO via `loo::loo()`

Pointwise log-likelihood must be provided by a `pointwise_loglik(hist,
y, ...)` helper that lives next to `run_chain` in the generated
runner. See `skills/codegen_cpp.md` Sec.6a for per-observation-family
templates. Examples:

- Gaussian: `dnorm(y_i, mu^(d), sigma^(d), log = TRUE)`
- BART: `dnorm(y_i, f_bart^(d)[i], sigma^(d), log = TRUE)`
- Bernoulli: `dbinom(y_i, 1, p^(d), log = TRUE)`
- Poisson: `dpois(y_i, exp(log_f^(d)[i]), log = TRUE)`

```r
library(loo)
LL1 <- pointwise_loglik(c1$hist, y_obs)   # n_iter x N, after burnin trim
LL2 <- pointwise_loglik(c2$hist, y_obs)
LLarr <- array(NA_real_, dim = c(nrow(LL1), 2, ncol(LL1)))
LLarr[, 1, ] <- LL1; LLarr[, 2, ] <- LL2
rel_n_eff <- loo::relative_eff(exp(LLarr))
lo        <- loo::loo(LLarr, r_eff = rel_n_eff, cores = 1)
```

**Verdict (DIAGNOSTIC ONLY -- does NOT fail R3):**
- Pareto-$\hat{k}$ measures LOO importance-weight reliability, **not**
  sampler correctness or posterior calibration. R3.b records
  `pct_k_lo` and `pct_k_hi` and emits a `warning()` when below the
  targets below, but the runner does **not** `stopifnot` on Pareto-$\hat{k}$.
- Diagnostic targets (warning thresholds, not pass/fail):
  >=50% k<0.5; <10% k>=0.7.
- GP latent-variable and many hierarchical models with informative
  per-observation latents systematically fail these targets even with
  correctly sampled posteriors -- Pareto-$\hat{k}$ reflects how strongly
  each leave-one-out posterior differs from the full-data posterior,
  which is a property of the model class, not a sampler bug. See
  **Vehtari, Simpson, Gelman, Yao, Gabry -- *Pareto Smoothed Importance
  Sampling*, JMLR 2024 (arXiv:1507.02646)**, esp. Sec.1 and the GP /
  random-effects examples.

#### R3 R code to emit (appended to the runner, after R2's chain build)

```r
# Uses c1, c2 produced by R2.

# --- R3.a Bayesian p-values ---
# The statistic SET follows the support of y (see the table above). A BINARY y
# makes every replicate's q25 and q75 equal to 0 or 1, pinning both p-values at
# 0 or 1 -- two central statistics outside, failing a correct sampler.
y_uniq <- unique(as.numeric(y_obs))
bp_stat <- if (all(y_uniq %in% c(0, 1))) {
    c(mean = mean)                                     # binary
} else if (all(y_uniq >= 0 & y_uniq == floor(y_uniq))) {
    c(mean = mean, sd = sd, max = max)                 # count
} else {
    c(mean = mean, sd = sd, min = min, max = max,      # continuous
      q25 = function(x) quantile(x, 0.25, names = FALSE),
      q75 = function(x) quantile(x, 0.75, names = FALSE))
}
pv1 <- sapply(bp_stat, function(f)                    # y_rep: <response>_rep (R3.a)
    mean(apply(c1$pp$y_rep, 1, f) >= f(y_obs)))
# Pass band narrows to (0.10, 0.90) if the sampler uses joint_nuts_block.
pv_lo <- if (USES_JOINT_NUTS) 0.10 else 0.05
pv_hi <- 1 - pv_lo
# GATE on the CENTRAL statistics only; min / max are printed but never
# gated (order statistics are legitimately extreme). >= 2 central
# statistics outside simultaneously fails R3; exactly one is a WARN --
# with k statistics, one landing outside is expected under a correct
# model and gating on it would false-fail clean samplers.
central <- pv1[intersect(names(pv1), c("mean", "sd", "q25", "q75"))]
n_out   <- sum(central <= pv_lo | central >= pv_hi)
# The verdict scales with HOW MANY central statistics the support gives us.
# With exactly ONE (binary y -> `mean`) the ">= 2 to fail" rule would make
# R3.a unfailable, so that single statistic gates on its own.
fail_at <- if (length(central) >= 2L) 2L else 1L
if (n_out > 0L && n_out < fail_at)
    message("[R3.a WARN] one central BPV statistic outside (",
            paste(round(central, 3), collapse = ", "), ")")
stopifnot(n_out < fail_at)

# --- R3.b PSIS-LOO (DIAGNOSTIC ONLY -- does NOT fail R3) ---
# Pareto-k_hat measures LOO importance-weight reliability, NOT sampler
# correctness. GP latent-variable and hierarchical-latent models are
# known to fail this diagnostic even when the posterior is correctly
# sampled (Vehtari, Simpson, Gelman, Yao, Gabry, JMLR 2024,
# arXiv:1507.02646). Sampler-correctness gates are R-hat (R2) and
# Bayesian p-values (R3.a); R3.b is recorded + warned, never stopifnot.
# An error in this block (loo not installed, a loglik error) skips R3.b only.
tryCatch({
    suppressPackageStartupMessages(library(loo))
    LL1 <- pointwise_loglik(c1$hist, y_obs)
    LL2 <- pointwise_loglik(c2$hist, y_obs)
    LLarr <- array(NA_real_, dim = c(nrow(LL1), 2, ncol(LL1)))
    LLarr[, 1, ] <- LL1; LLarr[, 2, ] <- LL2
    rel_n_eff <- loo::relative_eff(exp(LLarr))
    lo <- loo::loo(LLarr, r_eff = rel_n_eff, cores = 1)
    pct_k_lo <- mean(lo$diagnostics$pareto_k <  0.5) * 100
    pct_k_hi <- mean(lo$diagnostics$pareto_k >= 0.7) * 100
    cat(sprintf(
        "[R3.b] PSIS-LOO Pareto-k (diagnostic): %.1f%% k<0.5, %.1f%% k>=0.7\n",
        pct_k_lo, pct_k_hi))
    if (pct_k_lo < 50 || pct_k_hi >= 10) {
        warning(sprintf(
            "[R3.b] PSIS-LOO Pareto-k DIAGNOSTIC ONLY (NOT a failure): %.1f%% k<0.5, %.1f%% k>=0.7. Pareto-k indicates LOO importance-weight reliability, NOT sampler correctness; GP and hierarchical-latent models routinely fail this diagnostic with correctly sampled posteriors. See Vehtari et al. (JMLR 2024).",
            pct_k_lo, pct_k_hi))
    }
}, error = function(e) message("[R3.b] PSIS-LOO skipped (", conditionMessage(e),
                               ") -- diagnostic only, does not gate."))
```

**Failure routing:**
- Bayesian p-value at the boundary on multiple stats -> Semantic #1
  (wrong observation-distribution parameterization) or #4 (missing
  intercept/offset).
- Pareto-$\hat{k}$ heavy tail (>10% k >= 0.7) -> **DIAGNOSTIC ONLY**, does
  NOT fail R3. May reflect Semantic #9 (numerical stability on edge
  observations) or data outliers, but for GP / hierarchical-latent
  models it is most often intrinsic LOO unreliability rather than a
  sampler bug (Vehtari et al., JMLR 2024).
- R2 passes but R3 fails -> posterior converged but to the wrong
  distribution; almost always Semantic #1 or #5 (Jacobian).

---

## Running the validator

- **Layer 1 (Syntactic):** the validator compiles the `.cpp`. A compile
  error is an L1 FAIL (Sec.0.5).
- **Layer 2 (Semantic):** walk the generated `.cpp` through the 26
  semantic checks (#1-#26; #15-#17 are defined in
  `codegen_priors.md` Sec.2c-2e). Check #12 (gradient verification) is execution-based and
  done by the validator via a throwaway companion file in its own scratch
  directory (see Sec.0.3 and the Check #12 body above for the template);
  the rest are static code
  review. Checks #11 (joint_nuts_block), #13 (RNG separation), #18
  (dense metric), #23 (readapt_NUTS), #24 (joint-NUTS pathology), and
  #25 (rjmcmc / Dirac-spike) fire conditionally -- only when the
  relevant pattern is present. **Check #26 (kernel-control conformance)
  fires on EVERY wrapper.**
- **Layer 3 (Runtime):** the validator runs R1 -> R2 -> R3 in order. R1 is
  its own scratch script on a fresh model, before any chain; R2 (R-hat +
  ESS) and R3 (posterior-predictive p-values + PSIS-LOO) share the
  runner's 2 chains (keep_history = TRUE).

If an R-layer assertion fails, the likely cause is Layer 2. Specifically:
- R1 fails -> Rcpp API (Semantic #8) or numerical stability (#9).
- R2 fails -> Check #2 (parallel update), #3 (dead param), #5 (Jacobian),
  #12 (gradient verification -- was the AI-generated hand-written grad actually
  validated?), or -- if joint_NUTS is used -- #11 (joint-block slicing),
  or -- if `use_dense_metric = true` -- #18 (dense metric pilot
  inadequately tuned; common symptom is `ess_bulk = NA`).
- R3 fails but R2 passes -> Check #1 (parameterization) or #5 (Jacobian)
  in the observation / likelihood piece specifically. If Check #12
  passed then the gradient arithmetic is validated -- the remaining
  error is in the distribution's natural-scale formulation (wrong mean
  parameter, wrong observation family, ...).
