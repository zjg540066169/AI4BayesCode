---
name: AI4BayesCode-stateful-interface
description: |
  Contract for the generated wrapper class: the constructor, every member
  function (step, get_current, set_current, predict_at, get_dag, get_history,
  clear_history, freeze / unfreeze / get_frozen, readapt_NUTS, get_tree /
  set_tree / get_tree_history) and the binding block of both frontends. The
  generator reads it immediately before writing the wrapper class. The
  Layer-3 R1 smoke test of validator.md, and the Layer-2 checks named in each
  rule, enforce it.
---

# Stateful interface contract

## 0. Scope and use

- This file states what the wrapper's constructor and member functions do.
  Read it immediately before writing the wrapper class, after the composite
  is designed. Where another skill file or a shipped example
  (`examples/*.cpp`) describes or implements a member function differently,
  this file and `validator.md` R1 apply.
- Each rule ends with the check that enforces it: `R1 <check> (<n>)` is a
  runtime check of `validator.md` Layer 3 R1, `#<n>` a Layer-2 check of
  `validator.md`, `R2` / `R3` the two-chain run.
- The main R1 fixture is `new(<Class>, <DATA and STRUCTURE arguments by
  name>, rng_seed = <seed>, keep_history = TRUE)`, plus `keep_tree = TRUE`
  for a BART-family model; every other argument is omitted (its default
  applies). Every rule holds for that call.
- BART-family: the composite has a `bart_block`, `genbart_block` or
  `softbart_block` child. NUTS-family: it has a child whose
  `supports_readapt()` is true (`composite_block::any_child_supports_readapt()`):
  a `nuts_block`, a `joint_nuts_block`, or a block that owns a NUTS kernel and
  overrides `supports_readapt()` and `readapt()`.
- Members (R1 sweep (2)):
  - always: constructor, `step`, `get_current`, `set_current`,
    `predict_at`, `get_dag`, `get_history`, `clear_history`, `freeze`,
    `unfreeze`, `get_frozen`;
  - iff NUTS-family: `readapt_NUTS`;
  - iff BART-family: `get_tree`, `set_tree`, `get_tree_history`.

  After construction, DATA and parameters are written only by `set_current`
  (R1 set_current (1)).
- Class shape: `class <Class> : public
  AI4BayesCode::kernel_control_mixin<<Class>>`, first line of the body
  `friend class AI4BayesCode::kernel_control_mixin<<Class>>;`, member
  `std::unique_ptr<AI4BayesCode::composite_block> impl_`. Methods take and
  return `state_map`, `history_map` and `dag_info`, never `Rcpp::List`
  (except an R-only `predict_at_r`, Sec.5.1); errors are raised with
  `ai4b::stop`, never `throw` or `Rcpp::stop`. (#26 (a), #8)

## 1. Constructor

### 1.1 Argument classes

Classify every argument before writing the signature (R1 constructor-default):

| Class | Definition | Examples | Default | `set_current` | `get_current(TRUE)` |
|---|---|---|---|---|---|
| DATA | given observations and design of the likelihood | response; design / basis matrices; group / node / document index vectors; censoring and missingness indicators and bounds; exposures / offsets; known variances | none | accepted (Sec.4) | returned |
| STRUCTURE | fixes the dimension or the structure of the model, no canonical value | number of groups `G` / `J`; components or topics `K`; LDA `M`, `V`; number of nodes and the adjacency graph; cardinalities; cutpoints of a piecewise model; OrderMCMCBN `structure_prior` | may be required; an existing default stays (FiniteGaussianMixture `K = 5`) | ignored, with the warning of Sec.4.2 | not returned |
| SETTINGS | every other argument | prior hyperparameters, initial values, tuning knobs, flags, `rng_seed`, `keep_history`, `keep_tree` | literal default in the C++ signature | no setter required | not returned |

- A DATA argument has no default. (R1 constructor-default (1))
- A STRUCTURE argument is fixed at construction: `set_current` never changes
  it, and another value means constructing a new model. (R1 set_current (4))
- Every SETTINGS argument has a literal default: `true` / `false`, a plain
  number (a literal suffix or brace-init is allowed: `3u`, `{3}`), or a
  default-constructed armadillo container (`arma::vec()`, `arma::mat()`). An
  expression, a named constant, any other initialiser (including `{}` and
  `arma::vec{}`) or a string counts as no default in R. The value is the one
  pre-generation validation settled on, else the library block config, else
  the source paper. An empty container stands for the documented default:
  the constructor substitutes it, and the doc string states it.
  (R1 constructor-default (1))
- Every default sits in the C++ signature; the pybind11 `init` gives defaults
  to exactly the same arguments, under the same names, with the same values.
  (R1 constructor-default (3))

### 1.2 Minimal call

- `new(<Class>, <every DATA and STRUCTURE argument by name>)` constructs.
  (R1 constructor-default (2), R1 named-constructor (2))
- A call with every argument by name, in an order different from the
  declaration, constructs, and each named value takes effect.
  (R1 named-constructor (1), (4))
- An unknown argument name raises an error that names it and lists the valid
  names. The name-matching constructor that `ai4bayescode_source()` installs
  raises it; the wrapper adds nothing. (R1 named-constructor (3))

### 1.3 Names

- An argument carries the model's own name for the quantity (`X`, `y`,
  `group`), never a flattened alias (`X_flat`). The name of a DATA argument is
  also its key in `set_current`, `get_current(TRUE)` and `predict_at`.
  (R1 set_current (1), R1 predictable-variable)
- No argument name is a prefix of `Class` (`C`, `Cl`, `Cla`, `Clas`,
  `Class`). (R1 constructor-default (4))
- Names are unique and non-empty. (R1 named-constructor (1))

### 1.4 Parseable declaration

- Each constructor declaration starts on its own line with the class name
  followed by `(`, with no token before the name (no `explicit`). The first
  such declaration is the one `ai4bayescode_doc(<Class>)$constructor` reports
  and the R1 constructor checks use; `NULL` there is a FAIL.
  (R1 constructor-default)
- No default contains a comma. (R1 named-constructor (1))
- Every bound `.constructor<...>` type list is a prefix of the parameter
  types of one declared constructor, and the full arity of the first
  declaration is bound. Otherwise either `ai4bayescode_source()` installs no
  name-matching constructor (names are dropped and values are passed by
  position), or a call that supplies an argument beyond the longest bound
  arity raises "no bound constructor accepts ...".
  (R1 named-constructor (1)-(4))

### 1.5 rng_seed, keep_history, keep_tree

- `int rng_seed = 1` and `bool keep_history = false`, under exactly these
  names. (R1 named-constructor (4), R2 run_chain)
- `rng_seed` seeds, once, in the initialiser list: `rng_` (MCMC),
  `mutable std::mt19937_64 predict_rng_` with
  `rng_seed ^ 0x9E3779B97F4A7C15ULL` and, NUTS-family,
  `mutable std::mt19937_64 readapt_rng_` with
  `rng_seed ^ 0xBF58476D1CE4E5B9ULL`; `std::random_device` only when
  `rng_seed == 0`. (#13, #23 (b))
- Equal seeds give identical `get_current()` values after the same steps; a
  different seed gives a different value of at least one sampled scalar.
  Under the Rcpp backend a bart / genbart / softbart kernel draws from R's
  generator: for such a model equal seeds give equal draws only after equal
  `set.seed()` calls, and R1 named-constructor (4) uses its fallback probe.
  (R1 named-constructor (4))
- `keep_history` is stored in the member `keep_history_`; the last statement
  of the constructor body is `if (keep_history_) impl_->set_keep_history(true);`.
  (R1 sweep (3), #6 history branch)
- BART-family: `bool keep_tree = false`, stored in `keep_tree_`, then
  `if (keep_tree_) impl_->set_keep_tree(true);` before the `keep_history_`
  line. With `keep_tree = TRUE` the forest of every stored draw is stored,
  which history-path prediction at new covariates requires (Sec.5.5).
  (R1 partial-newdata (1))

## 2. step

- `void step() { step(1); }` and `void step(int n_steps)`, the second looping
  `impl_->step(rng_)`; both are bound. After either, every entry of
  `get_current()` is finite. (R1 sweep (3))
- `step()` draws only from `rng_` and from kernel streams seeded from
  `rng_seed` (under the Rcpp backend, from R's generator for a bart /
  genbart / softbart kernel), never from `predict_rng_` or `readapt_rng_`.
  (#13, #23 (b))
- A model in which one DATA key may change N alone (the regression pattern
  of Sec.4.6): while two co-indexed DATA keys differ in N, `step()` raises
  `ai4b::stop` naming both keys and both lengths, before any sweep.
  (#6 set_current dispatcher (A))
- A whole-block-frozen child is not stepped; the composite records its held
  value each sweep. A per-sweep buffer of the wrapper also gains one row per
  sweep, frozen or not. (R1 script: freeze -> predict_at)

## 3. get_current() and get_current(include_data)

- `AI4BayesCode::state_map get_current() const` returns the current value of
  every sampled parameter -- a single-key child under its block name, each
  `joint_nuts_block` slot under its slot name, an `rjmcmc_block`'s
  `gamma_key` and `beta_key` at top level -- plus the derived keys it already
  reports (`f_bart`, genBART `r`, ...). Build the map from
  `impl_->data().get(...)`, one entry per key, on every call; never return
  `impl_->current_named_outputs()`. (R1 sweep (3), #26 (c))
- Every entry is finite on a fresh model and after `step()`. (R1 sweep (3))
- Every parameter key is resampled by `step()`; DATA, derived constants and
  frozen blocks are exempt. (#3)
- Two calls with no state change in between return the same names and
  values; `predict_at` (both arities), `clear_history` and `readapt_NUTS`
  leave the result identical. R1 compares name-sorted lists.
  (R1 sweep (3), R1 last_draw_only (3), #23 (c))
- `AI4BayesCode::state_map get_current(bool include_data) const`: `false`
  returns `get_current()`; `true` returns `get_current()` plus every DATA
  constructor argument under its constructor name, holding the value last
  passed (constructor or `set_current`), in exactly the encoding
  `set_current` takes: a matrix flattened column-major, the constructor's
  index base (1-based group indices stay 1-based), the constructor's units.
  In R each value is an n x 1 matrix; R1 compares `as.numeric()` values.
  (R1 set_current (1)-(3))
- A DATA key with observed and imputed cells is split: the observed data,
  unchanged by `step()`, under the constructor name in `get_current(TRUE)`;
  the imputed values as a separate parameter key in `get_current()`.
  (R1 set_current (3))
- Each `declare_data_input` key is a DATA constructor argument under its
  constructor name, so `get_current(TRUE)` holds its training value. A design
  computed from a raw input (a basis) is a refreshed predict-DAG node of that
  input, not a data input. (R1 predictable-variable, R1 partial-newdata)
- The two are separate overloads: one function with a default argument
  does not compile with `AI4BAYESCODE_BIND_GET_CURRENT`. In R,
  `AI4BAYESCODE_BIND_GET_CURRENT(<Class>)` binds both; in Python,
  `AI4BAYESCODE_PYBIND_GET_CURRENT(<Class>)` binds `get_current(bool)` alone,
  with `include_data=False`, so `get_current(false)` returns exactly
  `get_current()`. The macros replace the plain `get_current` binding
  (Sec.12). (R1 sweep (3), R1 set_current (2))

```cpp
AI4BayesCode::state_map get_current() const {
    AI4BayesCode::state_map out;
    out["alpha"] = impl_->data().get("alpha");
    out["beta"]  = impl_->data().get("beta");
    out["sigma"] = impl_->data().get("sigma");
    return out;
}

AI4BayesCode::state_map get_current(bool include_data) const {
    AI4BayesCode::state_map out = get_current();
    if (include_data) {
        out["y"] = impl_->data().get("y");   // DATA, constructor name
        out["X"] = impl_->data().get("X");   // N x p, flattened column-major
    }
    return out;
}
```

## 4. set_current(params)

`void set_current(const AI4BayesCode::state_map& params)`. The body runs in
this order: ignored-key warning, validation of every key, writes of every
copy, refresh of the derived keys.

### 4.1 Accepted keys

- Accepted: every parameter key and every read-only key of `get_current()`,
  and every DATA constructor argument under its constructor name; any subset,
  in any order. (R1 set_current (1), (5))
- A parameter value is written to the child (`child.set_current(...)`; a
  `joint_nuts_block` takes the concatenated vector, split with the offset map
  of the log-density) and to `shared_data`. (#11)
- Every `joint_nuts_block` slot name is accepted, also on a fresh instance
  before the first `step()`. (#26 (c))
- VI child `<p>`: `<p>` sets the variational mean
  (`vi_child->set_current(value)`, natural scale, length `dim()`);
  `<p>_mean` with `<p>_log_sd` calls `set_variational_state`; a key the block
  cannot take (`<p>_chol_diag` on a mean-field block) is an ignored key
  (Sec.4.2). (#21 (d))

### 4.2 Ignored keys

- First statement: `ai4b::warn_ignored_set_current_keys("<Class>::set_current",
  params, {<every accepted key>});`. A key outside that list -- a typo, a
  STRUCTURE argument name -- changes nothing and produces ONE warning (R: an
  R warning; Python: one line on stderr) that names it and lists the
  accepted keys; the accepted keys of the same call are applied. Never an
  error. (R1 set_current (4))

### 4.3 Read-only keys

- A read-only key of `get_current()` (`f_bart`, genBART `r`, a refresher
  output) is in the accepted list: whatever its value, it changes nothing and
  produces no warning. (R1 set_current (5))

### 4.4 DATA writes that step() does not overwrite

- Each DATA key can be written alone with the current N.
  (R1 set_current (1), (2))
- Write every copy that `step()` uses: the `shared_data` key; the child's own
  copy (a loader such as `bart_block::set_X` / `set_Y` / `set_data`); wrapper
  caches (`N_`, a cached design, a reference copy such as `Z_obs`); every
  wrapper member a refresher lambda uses. After `set_current` of a
  `joint_nuts_block`, the shared keys of its slots take the values the block
  publishes (`impl_->sync_child(i)`, or `impl_->data().set` of
  `current_named_outputs()`), never the supplied values: a constrained slot
  round-trips through its transform, and `step()` writes the block's value
  (R1 slot-level freeze). A refresher obtains DATA with
  `d.get("<key>")` and never captures a DATA value by value. Then
  `get_current(TRUE)[[<key>]]` equals the written value right after the call
  and after `step(1)`. (R1 set_current (2), (3))
- Refresh every derived key the written values feed:
  `impl_->data().refresh_derived_for("<block>")`,
  `impl_->data().refresh_key("<key>")`, or `impl_->sync_child(i)` after a
  child loader. A key that every `set_current` path refreshes is declared in
  the constructor with
  `impl_->data().declare_refreshed_after_set_current({...})`.
  (#26 (d), R1 set_current (5))
- A write that leaves a value unchanged leaves every derived key
  bit-identical: skip the refresh, or recompute exactly as `step()` does.
  (R1 set_current (5))

### 4.5 Validation before writing

- Check every accepted key (length, range, sign, index base) with
  `ai4b::stop` before the first write, so a call that raises changes nothing.
  The message names the key, the length or value received and the one
  expected. (#6 set_current dispatcher)

### 4.6 N changes

- Keep the model's own N rule (`codegen_cpp.md` Sec.7a):
  - dynamic N (regression): `X` (flattened N x p) may be written alone with a
    new N, and `y` afterwards with that N; while their lengths differ,
    `step()` raises (Sec.2). In one call the two lengths agree. `p` is fixed:
    a length that is not a positive multiple of `p` raises an error saying to
    construct a new model to change `p`. (#6 set_current dispatcher (A))
  - fixed N (HMM, ARMA / change-point, probit augmentation with a length-N
    latent): a length other than the current N raises `ai4b::stop` naming the
    current N and the reason, and saying to construct a new model.
    (#6 set_current dispatcher (B))
- A new N updates `N_`, resizes every per-observation slot (`y_rep`) and,
  when `keep_history_`, calls the mixin's `clear_history()` (not
  `impl_->clear_history()`). (#6 set_current dispatcher (A))

### 4.7 History

- `set_current` never appends a history row: a child loader that records a
  row runs with history recording off (BartNoise's `no_history_row_`). It
  clears the history only when N changes. (R1 set_current (2), (5))

### 4.8 Round trip

- `set_current(get_current())` produces no warning, leaves `get_current()`
  identical and every `get_history()` row count unchanged.
  (R1 set_current (5))

### 4.9 Doc string

- The doc string of `.method("set_current", ...)` lists: the parameter keys;
  each DATA key with its encoding (flattening, index base, units) and the N
  rule (dynamic or fixed, which key leads); the read-only keys, each with the
  member that restores it (`set_tree` for a forest); the STRUCTURE arguments,
  fixed at construction. For a key with observed and imputed cells it states
  which cells are data. (#6 set_current dispatcher)

```cpp
void set_current(const AI4BayesCode::state_map& params) {
    // 1. Keys outside this list are ignored, with one warning.
    ai4b::warn_ignored_set_current_keys("<Class>::set_current", params,
        {"alpha", "beta", "sigma",   // parameters
         "X", "y"});                 // DATA, constructor names
                                     // + every read-only key of get_current()
    const auto end  = params.end();
    const auto it_a = params.find("alpha"), it_b = params.find("beta"),
               it_s = params.find("sigma"), it_X = params.find("X"),
               it_y = params.find("y");

    // 2. Validate every key; nothing is written before this block ends.
    std::size_t N_new = N_;
    if (it_X != end) {
        if (it_X->second.n_elem == 0 || it_X->second.n_elem % p_ != 0)
            ai4b::stop("<Class>::set_current: X has %d elements, not a positive "
                       "multiple of p = %d; construct a new model to change p",
                       (int)it_X->second.n_elem, (int)p_);
        N_new = it_X->second.n_elem / p_;
    }
    if (it_y != end && it_y->second.n_elem != N_new)
        ai4b::stop("<Class>::set_current: y has length %d, N = %d",
                   (int)it_y->second.n_elem, (int)N_new);
    if (it_a != end && it_a->second.n_elem != 1)
        ai4b::stop("<Class>::set_current: alpha has length %d, expected 1",
                   (int)it_a->second.n_elem);
    if (it_b != end && it_b->second.n_elem != p_)
        ai4b::stop("<Class>::set_current: beta has length %d, expected p = %d",
                   (int)it_b->second.n_elem, (int)p_);
    if (it_s != end && !(it_s->second.n_elem == 1 && it_s->second[0] > 0.0))
        ai4b::stop("<Class>::set_current: sigma must be one positive value");

    // 3. Write every copy step() uses.
    if (it_a != end || it_b != end || it_s != end) {
        arma::vec cat(1 + p_ + 1);                 // offset map of the log-density
        cat[0]            = (it_a != end ? it_a->second : impl_->data().get("alpha"))[0];
        cat.subvec(1, p_) = (it_b != end ? it_b->second : impl_->data().get("beta"));
        cat[1 + p_]       = (it_s != end ? it_s->second : impl_->data().get("sigma"))[0];
        auto& jb = dynamic_cast<AI4BayesCode::joint_nuts_block&>(impl_->child(0));
        jb.set_current(cat);
        // shared keys = the values the block publishes (sigma: exp(log v) can
        // differ from v in the last bit, and step() writes the block's value)
        for (const auto& kv : jb.current_named_outputs()) impl_->data().set(kv.first, kv.second);
    }
    if (it_X != end) {
        impl_->data().set("X", it_X->second);
        if (N_new != N_) {
            impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
            if (keep_history_) clear_history();    // the mixin's
            N_ = N_new;
        }
    }
    if (it_y != end) impl_->data().set("y", it_y->second);

    // 4. Refresh the derived keys (declared refreshed-after-set_current).
    if (it_a != end || it_b != end || it_X != end)
        impl_->data().refresh_derived_for("abs_joint");
}

void step(int n_steps) {
    const std::size_t N_X = impl_->data().get("X").n_elem / p_;
    const std::size_t N_y = impl_->data().get("y").n_elem;
    if (N_X != N_y)
        ai4b::stop("<Class>::step: X has %d rows and y has length %d; write "
                   "the other key with the same N first", (int)N_X, (int)N_y);
    for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
}
```

## 5. predict_at(new_data) and predict_at(new_data, last_draw_only)

### 5.1 Arities and branch

- `history_map predict_at(const state_map& new_data) const` returns
  `predict_at(new_data, false)`; `history_map predict_at(const state_map&
  new_data, bool last_draw_only) const` holds the body. (R1 last_draw_only (1))
- The body branches on `const bool use_history = keep_history_ &&
  !last_draw_only;`, never on `keep_history_` alone: `true` returns one row
  per retained draw, `false` one row from the current state.
  (R1 last_draw_only (1), (2))
- In R both arities are bound, each with an explicit member-pointer cast,
  BEFORE `AI4BAYESCODE_BIND_KERNEL_CONTROL`: that macro also registers a
  two-argument `predict_at` misuse guard, and Rcpp calls the first registered
  method of matching arity. An R entry `predict_at_r(Rcpp::List[, bool])` that
  checks the column count of a matrix with `ai4b::predict_input(new_data,
  "X", p_)` is bound as the same pair; its Python counterpart
  `predict_at_py(const AI4BayesCode::py_new_data&, bool)` is bound with
  `pybind11::arg("last_draw_only") = false`. (R1 last_draw_only (2), (4))

### 5.2 Keys

- Before `new_data` is used: `ai4b::warn_ignored_predict_keys("<Class>::predict_at",
  new_data, impl_->data().valid_predict_inputs());`. A key that is not a
  declared data input is ignored, with ONE warning (R: an R warning; Python:
  one line on stderr) that names it and lists the declared data inputs; the
  other keys are used; never an error; for both arities and both paths. A
  control key such as `n_draws` goes in the optional fourth argument.
  (R1 predict_dag_smoke (b), #6 (b))
- An ignored key is not passed to `impl_->predict_at`, which raises for a key
  that is not a data input, a child block name or a predict-DAG source; block
  names and sources are passed only in the `replaced` context that the
  wrapper builds. (R1 predict_dag_smoke (b), #6 (D))
- A matrix input arrives flattened column-major; a length that is not a
  positive multiple of the training column count raises `ai4b::stop`. (#6)

### 5.3 Outputs

- `predict_at(list())` means every data input at its training value and
  returns exactly the computed nodes: every target of
  `declare_predict_edges` that is not a data input, including a node whose
  parents are all parameters and a forest / kernel node (`f_bart`); no data
  input, no source-only key, no undeclared key.
  (R1 partial-newdata, #6 (c))
- Withheld set: every unsupplied member of a `declare_data_input_group` that
  has a supplied member not declared with `declare_data_input_labels`, closed
  over `predict_edges`. Every computed node outside it is returned; none
  inside it is returned, and none is computed from a training value or a
  default put in place of a withheld input; a supplied input is never
  returned. An omitted data input that is not withheld goes into `replaced`
  at its training value, so the walk recomputes its descendants.
  (R1 partial-newdata (1), (2))
- Single-draw path: `replaced` also holds the current value of each sampled
  key that the history path installs per draw (Sec.5.5), so that a node whose
  parents are all parameters is recomputed. A forest / kernel node is
  installed in `replaced` as well -- the current forest's prediction at the
  supplied covariates, or the node's current value at the training
  covariates -- and is added to the output, since `impl_->predict_at`
  returns no key of `replaced`; the history path installs and adds it per
  draw. (R1 partial-newdata (1), #6 Ruling A)
- The call raises only when the declared graph makes nothing reachable, with
  a message that names a withheld input. (R1 partial-newdata (3))
- Data inputs indexed by the same observations form one
  `declare_data_input_group`; members that label the rows are declared with
  `declare_data_input_labels`. (R1 partial-newdata, #6 (d))
- The call that supplies every data input at its training value returns every
  variable of the spec's PREDICTABLE list that it does not supply.
  (R1 predictable-variable)
- The replicate of the observed response `<resp>` is `<resp>_rep` (`y_rep`
  for `y`): a posterior-predictive draw, never the training response.
  (#6 (A), #6 Ruling A (a))
- Every key downstream of a replaced observation-indexed input has `N_new`
  columns times its per-observation width; a key indexed by groups or
  parameters keeps its own width. A refresher derives N inside its lambda
  (`X_flat.n_elem / p`) and never captures it. (R1 partial-newdata (4))

### 5.4 State and RNG

- Neither arity changes live state (the composite computes on a scratch
  copy): `get_current()` returns identical values and every `get_history()`
  row count is unchanged, also after `freeze(<child>)` and `step(5)`.
  (#10, R1 last_draw_only (3), R1 script)
- Both draw only from `mutable std::mt19937_64 predict_rng_`, never from
  `rng_`; no `std::random_device` in the body. (#13)

### 5.5 History path

- Loop over all retained draws: install each draw's values in a fresh
  `replaced` context, call `impl_->predict_at(replaced, predict_rng_)`, stack
  the rows. A manual per-draw computation is allowed only for a forest /
  kernel node or a joint sub-parameter that the framework cannot recompute
  (Ruling A), with the generative formula of the registered refreshers.
  (#6 history branch, #6 Ruling A)
- BART-family at new covariates: row d comes from the forest of stored draw
  d, stored only with `keep_tree = TRUE`. With `keep_tree_` false and more
  than one stored draw, raise `ai4b::stop` with a message saying to construct
  with `keep_tree = TRUE`. (#6 Ruling A)

```cpp
AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data) const {
    return predict_at(new_data, /*last_draw_only=*/false);
}

AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
                                     bool last_draw_only) const {
    const bool use_history = keep_history_ && !last_draw_only;
    const auto& inputs = impl_->data().valid_predict_inputs();
    ai4b::warn_ignored_predict_keys("<Class>::predict_at", new_data, inputs);

    // Data inputs: the supplied value, else the training value. (With a
    // co-indexed group, an unsupplied member of a partially supplied group
    // is left out instead.) An ignored key is not copied into data_in.
    block_context data_in;
    data_in["X"] = impl_->data().get("X");
    for (const auto& kv : new_data)
        if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
    if (data_in["X"].n_elem == 0 || data_in["X"].n_elem % p_ != 0)
        ai4b::stop("<Class>::predict_at: X has %d elements, not a positive "
                   "multiple of p = %d", (int)data_in["X"].n_elem, (int)p_);

    AI4BayesCode::history_map out;
    if (!use_history) {                            // one row, current state
        block_context replaced = data_in;
        for (const char* k : {"alpha", "beta", "sigma"})   // the keys of the history loop
            replaced[k] = impl_->data().get(k);
        // BART-family: also replaced["f_bart"] = the current forest at the
        // supplied X (the current f_bart at the training X); f_bart is then
        // added to out, since impl_->predict_at returns no key of replaced.
        for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
            out.emplace(kv.first, arma::mat(kv.second.t()));
        return out;
    }
    const AI4BayesCode::history_map hist = impl_->get_history();
    const arma::uword n_draws = hist.at("sigma").n_rows;
    for (arma::uword d = 0; d < n_draws; ++d) {    // one row per retained draw
        block_context replaced = data_in;
        for (const char* k : {"alpha", "beta", "sigma"})   // every sampled key a refresher uses
            replaced[k] = hist.at(k).row(d).t();
        for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
            auto it = out.find(kv.first);
            if (it == out.end())
                it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
            it->second.row(d) = kv.second.t();
        }
    }
    return out;
}
```

## 6. get_dag

- `AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }`,
  carrying `gibbs_reads`, `gibbs_invalidates`, `predict_edges`,
  `context_edges`, `data_inputs`, `data_input_groups` and
  `data_input_labels`. (R1 sweep (3), R1 partial-newdata)
- The declared graph is the graph of the code: every intermediate node has
  its `shared_data` slot, edges from exactly its direct parents and exactly
  one refresher (none for a forest / kernel node, which is installed per
  draw, #6 Ruling A), whose lambda calls `d.get` on those parents only (a
  `d.get` of a DATA key whose value is used only for its size,
  `d.get("y").n_elem` or the total of a count vector for a multinomial
  replicate, is not a parent read and is not counted in #6 (C));
  every predictable variable is a node; each context edge matches a
  hyperparameter slot of the code and is not also a predict edge.
  (#6 (A)-(C), (E), #6 context edges)

## 7. get_history

- `AI4BayesCode::history_map get_history() const { return impl_->get_history(); }`,
  plus the per-sweep entries the wrapper stores itself, if any.
  (R1 sweep (3))
- Every entry is a matrix, one row per draw; all entries share one row count:
  1 (the current draw) before the first `step()`, then one row per sweep. No
  list-valued or metadata entry. (R1 sweep (3), R2, R2.s)
- After `step(n_burnin); step(n_keep)` every key has `n_burnin + n_keep`
  rows, and the map holds every per-draw quantity the runner's
  `pointwise_loglik` uses. (R2, R3)
- VI child `<v>`: after the first recorded sweep, `<v>` holds the per-sweep
  q-draws, `<v>__vi_history` the optimizer trajectory with columns `[elbo,
  gamma, epoch, <q parameters>, final_khat]`, `final_khat` in the last
  column; `<q parameters>` is `mu, log_sd` (mean-field), `mu` and the packed
  Cholesky factor (full-rank) or `eta, phi` (categorical). Before it, only
  `<v>` exists, with the fallback row (the q-mean, or phi for a categorical
  block). Both come from the library block through `impl_->get_history()`.
  (#21 (c), R2-VI)

## 8. clear_history

- Provided by `kernel_control_mixin` and bound by
  `AI4BAYESCODE_BIND_KERNEL_CONTROL` / `AI4BAYESCODE_PYBIND_KERNEL_CONTROL`;
  the wrapper neither declares nor binds it. (#26 (a))
- `get_current()` is identical before and after the call; after
  `clear_history()` and `step(k)`, `k >= 1`, every `get_history()` entry and
  every `predict_at(list())` entry has `k` rows. A wrapper with per-sweep
  members of its own empties them in a PUBLIC
  `void clear_extra_history_()`. (R1 sweep (3))

## 9. freeze / unfreeze / get_frozen

- Provided by the mixin and bound by the two macros of Sec.8; the composite
  applies the rules below. (#26 (a))
- `freeze(<unknown name>)`, `freeze(character(0))` and `freeze()` raise
  errors, the first also with `quiet = TRUE`. (#26 (b))
- Freezing a child whose `supports_freeze()` is false (bart, genbart,
  softbart, hmm, every vi block) raises an error containing
  `not supported`. (#26 (b))
- A second `freeze(<child>)` warns `already frozen`, and nothing with
  `quiet = TRUE`; the value of a whole-block-frozen child is identical after
  `step(1)`; `unfreeze()` releases all, `unfreeze(<name>)` one. (#26 (c))
- `get_frozen()` returns canonical names: `<child>`, `<joint>.<slot>`,
  `<joint>.<slot>[k]` (one element), `<rj>.<gamma_key>`, `<rj>.<beta_key>`,
  `<inner>.<leaf>`; after `unfreeze()`, `freeze(<that vector>, quiet = TRUE)`
  restores the same set without a warning when the vector holds no element
  form (`freeze("<joint>.<slot>[k]")` raises an error). (#26 (c))
- `rjmcmc_block`: freeze both sub-keys or the whole block; with one sub-key
  frozen the next `step()` raises. (#26 (c))
- A `joint_nuts_block` slot frozen before the first `step()` is
  bit-identical after the adapted-metric pilot. (#26 (c))
- Freezing a block with a `declare_invalidates` key not declared with
  `declare_refreshed_after_set_current` warns `derived key`. (#26 (d))

## 10. readapt_NUTS (NUTS-family only)

- Bound iff the composite has a NUTS-family child (Sec.0), as decided from
  the children; missing with such a child, or present without one, is a
  FAIL. (#23 (0), R1 sweep (2))
- `void readapt_NUTS(int n, bool reset, int max_tree_depth, double
  target_accept)` raises for `n < 0` and forwards to
  `impl_->readapt_NUTS(static_cast<std::size_t>(n), reset, readapt_rng_,
  max_tree_depth > 0 ? static_cast<std::size_t>(max_tree_depth) : 0,
  target_accept)`; `void readapt_NUTS(int n, bool reset = false, int
  max_tree_depth = -1)` calls it with `target_accept = -1.0`. (#23)
- Each NUTS child restores its own chain state at the end of its readapt.
  Wrapper state outside `impl_` that the body changes is restored by the
  body; there is no `snapshot_state()` API. (#23 (a))
- Draws come only from `readapt_rng_`: `grep -nwE 'rng_|predict_rng_'`
  matches no line containing `readapt_NUTS`. (#23 (b))
- After `step(10)`, `readapt_NUTS(500L, FALSE, -1L)` leaves `get_current()`
  identical and every `get_history()` row count unchanged.
  (#23 (c), R1 sweep (3))

## 11. get_tree / set_tree / get_tree_history (BART-family only)

- Bound iff the composite has a bart, genbart or softbart child.
  (R1 sweep (2))
- `std::string get_tree() const`, `void set_tree(const std::string& tree_s)`
  and `std::vector<std::string> get_tree_history() const`, each forwarding to
  the BART child. (R1 sweep (3))
- `set_tree(get_tree())` leaves every `get_history()` row count unchanged
  and `get_current()` equal up to `all.equal()` (the fit is recomputed from
  the forest): the child loads the forest with history recording off, then
  the child's `current()` is written to its derived key (`f_bart`).
  (R1 sweep (3))
- `get_tree_history()` returns one forest per stored draw with
  `keep_tree = TRUE`, else the current forest as one element. (R1 sweep (3))
- With k BART-family children: `get_tree()` joins the k forests in child
  order with one fixed separator line (GBartMultinomial's `kTreeSep`),
  `set_tree()` splits that string, and `get_tree_history()` concatenates the
  children's histories child by child: k x (stored draws) elements with
  `keep_tree = TRUE`, else k. (R1 sweep (3))

## 12. Binding block (both frontends)

Order in each chain: constructor(s), `step`, get_current macro,
`set_current`, both `predict_at`, `get_dag`, `get_history`, readapt macro
(NUTS-family), tree methods (BART-family), kernel-control macro last.
(R1 sweep (2), R1 last_draw_only (4), #23, #26 (a))

```cpp
#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(<Class>_module) {
    Rcpp::class_<<Class>>("<Class>")
        .constructor<arma::vec, arma::mat, int, bool>("<doc>")   // a prefix of the declaration
        .method("step", (void (<Class>::*)())    &<Class>::step, "One sweep.")
        .method("step", (void (<Class>::*)(int)) &<Class>::step, "n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(<Class>)
        .method("set_current", &<Class>::set_current, "<doc string, Sec.4.9>")
        .method("predict_at",
                (AI4BayesCode::history_map (<Class>::*)(const AI4BayesCode::state_map&) const)
                    &<Class>::predict_at)
        .method("predict_at",
                (AI4BayesCode::history_map (<Class>::*)(const AI4BayesCode::state_map&, bool) const)
                    &<Class>::predict_at)
        .method("get_dag",     &<Class>::get_dag)
        .method("get_history", &<Class>::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(<Class>)                  // NUTS-family only
        .method("get_tree",         &<Class>::get_tree)          // BART-family only
        .method("set_tree",         &<Class>::set_tree)
        .method("get_tree_history", &<Class>::get_tree_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(<Class>);               // last
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(<Class>, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<<Class>>(m, "<Class>")
        .def(pybind11::init<arma::vec, arma::mat, int, bool>(),
             pybind11::arg("y"), pybind11::arg("X"),
             pybind11::arg("rng_seed") = 1, pybind11::arg("keep_history") = false)
        .def("step", (void (<Class>::*)())    &<Class>::step)
        .def("step", (void (<Class>::*)(int)) &<Class>::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(<Class>)
        .def("set_current", &<Class>::set_current, pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (<Class>::*)(const AI4BayesCode::state_map&, bool) const)
                 &<Class>::predict_at,
             pybind11::arg("new_data"), pybind11::arg("last_draw_only") = false)
        .def("get_dag",     &<Class>::get_dag)
        .def("get_history", &<Class>::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(<Class>)                // NUTS-family only
        .def("get_tree",         &<Class>::get_tree)             // BART-family only
        .def("set_tree",         &<Class>::set_tree, pybind11::arg("tree_s"))
        .def("get_tree_history", &<Class>::get_tree_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(<Class>);             // last
}
#endif
```

Headers: `backend_neutral.hpp` (`ai4b::stop`, the two warning helpers),
`kernel_control_mixin.hpp` (the macros), `rcpp_wrap.hpp`, and
`rcpp_predict_guard.hpp` when `predict_at_r` / `predict_at_py` call
`ai4b::predict_input`.
