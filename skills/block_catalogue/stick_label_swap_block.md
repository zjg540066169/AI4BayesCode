## stick_label_swap_block (label-switching MH moves for truncated stick-breaking)

Metropolis-Hastings block that relabels whole clusters of a TRUNCATED
stick-breaking mixture (Dirichlet process or Pitman-Yor) in one step. It
leaves the joint posterior of (z, atoms, sticks) unchanged.

**Why it is needed**: under stick-breaking the slot weights are
stochastically ordered, so a cluster's weight depends on which slot holds
it. The blocked Gibbs sampler (`categorical_gibbs_block` for z, an atom
block, `stick_breaking_block`) moves a cluster to another slot only by
emptying it one observation at a time. Chains then keep different slot
arrangements, and the slot weights `pi` and sticks `stick_V` do not mix
across chains even when every label-invariant quantity has converged.
Any composition that samples z, atoms and sticks of a truncated
stick-breaking mixture includes this block.

**Moves** (deterministic scan, each an exact MH step):
1. Neighbour swap (Papaspiliopoulos & Roberts 2008): exchange labels c and
   c+1 in z and the atoms and exchange V_c and V_{c+1}, for every pair with
   both sticks free; the last pair, whose final stick is fixed at 1,
   exchanges the two weights instead. Valid for DP and Pitman-Yor.
2. Weight-preserving swap (Hastie, Liverani & Richardson 2015, Sec. 3.2):
   exchange labels c and c+1 and re-split pi_c + pi_{c+1}. Dirichlet process
   only (skipped when `discount > 0`). The acceptance ratio is derived for
   the truncated representation and includes the change-of-variables
   Jacobian; the formula as stated for the slice representation does not
   leave the truncated posterior invariant.

```cpp
#include "AI4BayesCode/stick_label_swap_block.hpp"

AI4BayesCode::stick_label_swap_block_config cfg;
cfg.name      = "label_swap";
cfg.K_trunc   = K;                                   // same truncation as the stick block
cfg.atom_keys = {{"mu", d}, {"lambda", d}};          // (key, width), cluster-major layout
cfg.discount  = 0.0;                                 // Pitman-Yor d in [0, 1); 0 = DP
impl_->data().declare_dependencies("label_swap", {"z", "mu", "lambda", "pi", "stick_V", "alpha"});
impl_->data().declare_invalidates("label_swap", {"cluster_counts"});
impl_->add_child(std::make_unique<AI4BayesCode::stick_label_swap_block>(std::move(cfg)));
// With cluster_atom_block for the atoms, its declare_dependencies also lists
// every atom key above ("mu", "lambda"); see the contract below.
```

**Contract**:
- Reads and writes z (1-based labels), every atom key, `pi` and `stick_V`;
  reads the concentration from `alpha_key` (default `"alpha"`).
- Each atom key holds component k in entries [k * width, (k + 1) * width).
  Every per-component parameter must be listed, or the swap would pair a
  cluster with another cluster's parameters.
- Every block that keeps one of the keys this block writes as its own state
  and starts its next update from it must list that key in its own
  `declare_dependencies`, so that its next update starts from the shared
  value: the atom keys for `cluster_atom_block` (the atom block loads its
  state from the shared value; see its card), and `z` for
  `split_merge_block`. With the key unlisted, that block starts from its own
  state from before the relabelling and writes it back, so that key no
  longer matches the other relabelled keys, and the chain targets a wrong
  posterior with no error. The conjugate atom blocks
  (`normal_gamma_cluster_gibbs_block`, `niw_cluster_gibbs_block`),
  `stick_breaking_block` and a `categorical_gibbs_block` whose oracle does
  not use its own labels draw from conditionals that do not involve their
  previous value and need no such entry.
- Freeze: the block rewrites z, the atom keys, `pi` and `stick_V` also
  while the block that owns one of them is frozen, so the frozen value
  changes in `step()` (a validator.md #26 (c) FAIL). The shipped wrappers
  therefore freeze this block (when it is not frozen already), with zero
  accepted moves, for each `step(n)` call made while `z`, the atom block
  (whole or one sub-key) or `pi` is frozen, and unfreeze it after the
  call. Before those sweeps they load the shared values into the held
  blocks with `set_current`, since `categorical_gibbs_block`, the atom
  block (`normal_gamma_cluster_gibbs_block`, or `cluster_atom_block`,
  which copies the atom keys from the context only on sweeps where it is
  not frozen) and `stick_breaking_block` keep internal copies, and a held
  block holds and records its internal copy, not the shared value.
- Declare `invalidates("label_swap", {"cluster_counts"})` so the counts
  refresher reruns after a relabelling.
- Its position in the sweep does not affect correctness; appending it as
  the last child keeps the indices of the existing children.
- `current()` and its history are the accepted counts of the two moves per
  step, one row per step, so the history stays aligned with the other
  blocks. History key: the block name, an `UNGATED_KEYS` entry of the R2
  gate.
- Per-slot summaries are no longer stable under this block: summarise
  `mu`, `pi`, `stick_V` and the other atom keys with label-invariant
  statistics (`rhat_summary(..., order_components = TRUE)`; the R2 gate
  lists these keys in `EXCHANGEABLE_KEYS`), and match
  components to targets within each draw, never by averaging a slot over
  the chain.

**Verified by**: `tests/test_stick_label_swap_exact.cpp` -- exact
enumeration of a 4-slot, 6-observation mixture (DP with each move and
both, Pitman-Yor); every marginal P(z_i = k) within 0.002 of the exact
value, and deliberately wrong acceptance ratios fail by 0.09-0.17.

**Reference examples**: `examples/DPGaussianMixture.cpp`,
`examples/DPGaussianMixture_DerivedAlpha.cpp`,
`examples/PYGaussianMixture.cpp`, `examples/DPGammaMixture.cpp`.
