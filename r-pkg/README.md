# AI4BayesCode (R package)

R package for the AI4BayesCode block-composite Bayesian sampler
library. After install, all C++ headers, vendored
dependencies (`mcmclib`, `eigen`, `autodiff`, `libgp`, `celerite`,
`bart`), the AI codegen skill workflow, and 43 reference examples
ship as package data — **no local `AI4BayesCode/` folder needed**.

## Install (from GitHub)

```r
# install.packages("remotes")
remotes::install_github("zjg540066169/AI4BayesCode", subdir = "r-pkg")
```

Or from a local source tree (from the repo root):

```r
remotes::install_local("r-pkg")
```

```bash
# equivalently, from a shell in the repo root (macOS / Linux):
R CMD INSTALL r-pkg
```

On Windows, install [Rtools](https://cran.r-project.org/bin/windows/Rtools/) for your R
version first. From PowerShell, call R by its full path (`R.exe` is not on PATH, and a bare
`R` is the built-in alias of `Invoke-History` there):
`& "C:\Program Files\R\R-<version>\bin\R.exe" CMD INSTALL r-pkg`.

## Quick start

```r
library(AI4BayesCode)

# Run a built-in example — no path setup
ai4bayescode_example("GaussianLocationScale")
# R matches constructor arguments BY POSITION -- names are ignored.
# The order is: data args, rng_seed, keep_history.
# (ai4bayescode_doc(GaussianLocationScale) prints it.)
y <- rnorm(100, mean = 2, sd = 1.5)

# run_chains drops the first n_burn draws, also inside each kept model that has
# clear_history() (models built with 1.1.3 do), so the summary below is over the
# POSTERIOR only. m$get_history() on a model stepped outside run_chains returns
# EVERY stepped draw, warmup included, unless m$clear_history() was called.
run <- ai4bayescode_run_chains(
  function(s) new(GaussianLocationScale, y, as.integer(s), TRUE),
  n_chains = 4, n_burn = 4000, n_keep = 4000)

ai4bayescode_rhat_summary(run)                  # convergence across chains
ai4bayescode_diagnose(run$histories[[1]])$summary
pred <- predict(run)                            # posterior predictive, chains pooled
run$models[[1]]$get_current()                   # chain 1's model after the run
ai4bayescode_close_models(run)                  # stop the worker processes

# Compile a .cpp you generated elsewhere -- no AI4BayesCode checkout needed,
# the headers ship inside the installed package.
ai4bayescode_source("./my_model.cpp")          # file path ...
ai4bayescode_source(my_generated_cpp_string)   # ... or a source string
m <- new(MyModel, ...)
```

`ai4bayescode_run_chains()` takes the number of worker processes as `n_cores`
(`mc.cores` is still accepted). The option `ai4bayescode.max_workers` (or the
environment variable `AI4BAYESCODE_MAX_WORKERS`) limits the number of worker
processes of kept runs; when a new run would exceed it, those of the least
recently used runs are closed first. With `keep_models = FALSE` no models are
kept and the result is a plain list that starts with `histories`, `seeds` and
`wall`, as in 1.1.2.

`ai4bayescode_source()` compiles against the headers bundled inside the
installed package -- there is no path to configure and no source checkout to
keep around.

## Generate a sampler from natural language

`ai4bayescode_generate()` drives an LLM to write **and validate** a sampler
from a prose model description — compile → 2-chain rank-R-hat →
repair-on-failure, to convergence. It is **LLM-agnostic** (Claude Opus 4.8 /
Sonnet / Haiku and OpenAI GPT-5.5 / Codex), and you pass the API key, the
model, and the thinking level **in the call**; nothing is saved.

```r
res <- ai4bayescode_generate(
  "y ~ N(Xbeta, sigma^2), p(sigma^2) propto 1/sigma^2  (linear regression)",
  API_key = "sk-ant-...",                  # passed here, never saved
  LLM     = "claude-opus-4-8",   # or gpt-5.5, claude-sonnet-4-6, ...
  effort  = "high",              # thinking level, validated against this model's levels
  backend = "R", output_path = "./generated", max_attempts = 2L)
res$validated; res$cpp_path
```

Or **interactive** — run with no arguments and answer the prompts (menus for
the model + thinking level, then backend, output folder, class name, and a
prior for each parameter):

```r
ai4bayescode_generate()
```

`ai4bayescode_models()` lists the selectable models and each model's valid
thinking levels. Requires `httr2` + `jsonlite`; with no key set, `generate()`
runs Claude models through the local `claude` CLI (Claude Code, logged in), and
stops with an error if that is not installed either.

Prefer not to pass the key every call? Set it **once per session** (session-only,
never written to disk):

```r
ai4bayescode_set_key("sk-ant-...", "anthropic")   # or "openai"
ai4bayescode_key_status()                              # shows what's set (masked)
ai4bayescode_generate("Linear regression.", LLM = "gpt-5.5-codex")  # key picked up
```

`API_key=` still works per call and **overrides** the session key for that one call —
e.g. `ai4bayescode_generate("...", API_key = "sk-other")` — without changing what
`set_key()` configured. Omit it to use the session default.

## What ships in this package (v1.1.3)

| Asset | Count | How to access |
|---|---|---|
| Block headers (`AI4BayesCode/*_block.hpp`) | 40 | `ai4bayescode_include_path()` |
| Vendored deps (mcmclib, eigen, autodiff, libgp, celerite, bart) | 6 | bundled, auto-linked |
| Reference examples (`.cpp`) | 43 | `ai4bayescode_list_examples()` |
| AI codegen skills (markdown) | 14 | `ai4bayescode_list_skills()` |

## Planned for later versions

The package ships the runtime, the bundled assets, **and** the NL→code
generator (`ai4bayescode_generate()`, above). Still planned:

- `m$sample(data = ..., chains = 4, ...)` — a CmdStanR-style high-level wrapper
- Command-line interface (`ai4bayescode` CLI)

The Python mirror is **already available** — install it with:

```bash
pip install "git+https://github.com/zjg540066169/AI4BayesCode.git#subdirectory=python"
```

Besides `ai4bayescode_generate()`, AI codegen can also run via your preferred
chat tool (Claude Code / Cursor / etc.) — point the agent at the bundled skills:

```r
ai4bayescode_skills_path("start.md")
#> "/Library/.../R/library/AI4BayesCode/start.md"   # start.md is at the root
```

…then tell the agent "follow the workflow at that path, then write code
for my model". When it produces a `.cpp`, run
`ai4bayescode_source(file)` to compile + load it.

## License

GPL (>= 3). See top-level `LICENSE` in the AI4BayesCode source tree.
Vendored dependencies retain their upstream licenses; see
`THIRD_PARTY_LICENSES.md` in the parent source tree for the full
combination analysis.
