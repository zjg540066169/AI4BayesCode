## gamma_gibbs_block

**Reference example:** library-only. Not for DP alpha under truncated
SBP: conditioning alpha on `stick_V` gave rank R-hat ~1.42 in
`DPGaussianMixture.cpp`; the BNP examples use
`univariate_slice_sampling_block` on the Antoniak (k, n) marginal
(`bnp_example_summary.md`).

Closed-form Gibbs leaf for a SCALAR positive parameter whose full
conditional is exactly Gamma(shape, rate). Companion / dual of
`inv_gamma_gibbs_block`. Use when the conditional posterior is an
exact Gamma -- common cases:

- Poisson rate lambda with a Gamma(a, b) prior -> Gamma(a + sum y_i, b + n).
- Scalar precision lambda when the Normal-Gamma joint is integrated to
  the marginal Gamma on lambda.
- Any scalar positive parameter with Gamma posterior conjugate.

```cpp
#include "AI4BayesCode/gamma_gibbs_block.hpp"

gamma_gibbs_block_config cfg;
cfg.name          = "lambda";
cfg.initial_value = a_prior / b_prior;
cfg.params_fn = [a_prior, b_prior](const block_context& ctx) {
    const arma::vec& y = ctx.at("y");   // counts y_1, ..., y_n
    // Gamma(shape = a + sum y_i, rate = b + n), E[lambda] = shape / rate
    return AI4BayesCode::gamma_params{
        a_prior + arma::accu(y),
        b_prior + static_cast<double>(y.n_elem)
    };
};
```

**Parameterization**: shape-RATE (matches `inv_gamma_gibbs_block`,
R's `rgamma(n, shape, rate)`, JAGS / NIMBLE / Stan). Internally
draws via `std::gamma_distribution<double>(shape, scale = 1/rate)`
which is shape-SCALE in C++. The conversion is commented at the
call site (`rcpp_api.md Sec.11`).

**JUSTIFICATION (Check #16): Exception 3** (scalar textbook conjugate
with NUTS-wasteful efficiency profile).
**Check #15** parity: NO dedicated parity test ships for this block. When
Check #15 fires, write one -- the natural regimes are small shape, large
shape, and a data-dependent closure, at 10 000 draws within 5% mean / 10%
variance.

**Do NOT use** when the conditional is not exactly Gamma (e.g., alpha with
non-conjugate likelihood factors). Fall back to `nuts_block` with
`constraints::positive::wrap`.
