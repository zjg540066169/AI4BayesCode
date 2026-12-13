# AI4BayesCode — Python helper

Python-side companion to the AI4BayesCode Bayesian sampler library. Provides the
Python equivalent of the R package's exported helpers:

| R function                      | Python function                  |
|---------------------------------|----------------------------------|
| `ai4bayescode_source(...)`      | `AI4BayesCode.source(...)`        |
| `ai4bayescode_generate(...)`    | `AI4BayesCode.generate(...)`      |
| `ai4bayescode_models()`         | `AI4BayesCode.models()`           |
| `ai4bayescode_doc(...)`         | `AI4BayesCode.doc(...)`           |
| `ai4bayescode_plot_dag(model)`               | `AI4BayesCode.plot_dag(model)`    |
| `ai4bayescode_run_chains(...)`  | `AI4BayesCode.run_chains(...)`    |
| `ai4bayescode_predict(run, ...)` | `AI4BayesCode.predict(chains, ...)` |
| `ai4bayescode_close_models(run)` | `AI4BayesCode.close_models(chains)` |
| `posterior::rhat(x)`            | `AI4BayesCode.rhat(x)`            |
| `posterior::ess_bulk(x)`        | `AI4BayesCode.ess_bulk(x)`        |
| `posterior::ess_tail(x)`        | `AI4BayesCode.ess_tail(x)`        |

The last three have no `ai4bayescode_` prefix on the R side on purpose: R
already has `posterior`, so the R helpers call it directly. The Python
implementations exist because there is no assumed Python equivalent. They are
checked against R's `posterior` package on 28 draw sets -- odd draw counts,
ties, a single chain, antithetic draws, a collapsed scale, a chain stuck away
from the others -- and agree to within 6e-5 relative, so an R run and a Python
run of the same draws reach the same convergence verdict.

## Install

From this directory:

```bash
pip install .
# or for dev (editable):
pip install -e .
# with viz + diagnostic extras:
pip install ".[viz,diagnostics]"
```

Requires Python ≥ 3.11, a C++17 compiler (clang++ or g++), and BLAS/LAPACK. On Windows
the compiler, Armadillo and OpenBLAS come from Rtools or MSYS2 (see System requirements),
and `py -m pip install .` works when `pip` is not on PATH.

## Usage

```python
import numpy as np
import AI4BayesCode

# Compile a user `.cpp` file (pybind11 module) against the AI4BayesCode headers.
# The .cpp must contain `PYBIND11_MODULE(<ModuleName>, m) { ... }`.
# `source()` is self-contained -- the headers ship inside the installed package.
mod = AI4BayesCode.source("MyModel.cpp")            # file path, or a source string

# y, X: your data, loaded here at top level.

# One sampler per seed, from a top-level function so that parallel workers
# can build it too:
def build(seed):
    return mod.MyModel(y, X, rng_seed=seed, keep_history=True)

# On Windows every parallel worker re-imports this script and runs whatever
# is outside this guard, so only definitions (and the data) stay above it.
if __name__ == "__main__":
    # The module exposes the class defined in the .cpp:
    m = mod.MyModel(y, X, rng_seed=1, keep_history=True)

    # Standard MCMC workflow:
    m.step(5000)          # warmup
    m.clear_history()     # drop the warmup draws
    m.step(5000)          # keep
    hist = m.get_history()

    # Convergence diagnostics:
    beta_samples = np.array(hist["beta"])
    for j in range(beta_samples.shape[1]):
        print(j, AI4BayesCode.posterior_summary(beta_samples[:, j]))

    # Visualize the model DAG:
    AI4BayesCode.plot_dag(m, out_path="dag.png")

    # Run 4 parallel chains from different seeds (without n_cores, Windows
    # runs the chains one after another; n_jobs= is still accepted):
    chains = AI4BayesCode.run_chains(
        factory=build,
        seeds=[101, 202, 303, 404],
        n_burn=5000,
        n_keep=5000,
        n_cores=4,
    )

    # Predict at new data X_new from the draws of all chains. chains.models[i]
    # is chain i's model; its method calls run in the worker process that holds it.
    pred = AI4BayesCode.predict(chains, {"X": X_new})
    AI4BayesCode.close_models(chains)   # stop the worker processes

    # chains[i] holds the 1.1.2 keys "seed", "wall" and "hist". The worker
    # processes are stopped by close_models(chains), when chains and its model
    # handles are garbage-collected, or when Python exits. The environment
    # variable AI4BAYESCODE_MAX_WORKERS limits their number over all runs; when
    # a new run would exceed it, those of the least recently used runs are
    # closed first. keep_models=False keeps no models (chains.models is None). A
    # BART sampler predicts at new X from its draws only when built with
    # keep_tree=True.
```

## Generate a sampler from natural language

`AI4BayesCode.generate()` drives an LLM to write **and validate** a sampler from
a prose model description (compile → 2-chain rank-R-hat → repair-on-failure). It
is **LLM-agnostic** — Claude (Opus 4.8 / Sonnet / Haiku) and OpenAI (GPT-5.5 /
Codex) — and you pass the API key, the model, and the thinking level **in the
call**; nothing is saved.

```python
res = AI4BayesCode.generate(
    "y ~ N(Xbeta, sigma^2), p(sigma^2) propto 1/sigma^2  (linear regression)",
    API_key="sk-ant-...",                  # passed here, never saved
    LLM="gpt-5.5-codex",         # or claude-opus-4-8, claude-sonnet-4-6, ...
    effort="high",               # thinking level, validated against this model's levels
    backend="Python", output_path="./generated", max_attempts=2)
print(res["validated"], res["cpp_path"])
```

Or **interactive** (menus for the model + thinking level, then prompts for
backend, output folder, class name, and a prior per parameter):

```python
AI4BayesCode.generate(interactive=True)
```

`AI4BayesCode.models()` lists the selectable models and their valid thinking
levels. The OpenAI path uses stdlib `urllib` (no extra SDK); the Anthropic path
uses the `anthropic` SDK, which is a core dependency (installed automatically).
With no key set, Claude models run through the local `claude` CLI (Claude Code,
logged in); with neither, it raises an error.

Prefer not to pass the key every call? Set it **once per session** (session-only,
never written to disk):

```python
AI4BayesCode.set_key("sk-...", "openai")              # or "anthropic"
AI4BayesCode.key_status()                    # shows what's set (masked)
AI4BayesCode.generate("Linear regression.", LLM="gpt-5.5-codex")  # key picked up
```

`API_key=` still works per call and **overrides** the session key for that one call —
e.g. `AI4BayesCode.generate("...", API_key="sk-other")` — without changing what
`set_key()` configured. Omit it to use the session default.

## .cpp requirements

AI4BayesCode examples ship with **dual** module declarations — one for R
(RCPP_MODULE) and one for Python (PYBIND11_MODULE) — guarded by
`#ifdef`. The Python helper compiles with `-DAI4BAYESCODE_PYBIND_MODULE`,
activating only the pybind11 block:

```cpp
#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(MyModel) {
    Rcpp::class_<MyModel>("MyModel")
        .constructor<...>()
        .method("step", &MyModel::step)
        ...
        ;
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
PYBIND11_MODULE(MyModel, m) {
    py::class_<MyModel>(m, "MyModel")
        .def(py::init<...>(), py::arg("y"), py::arg("rng_seed") = 1,
         py::arg("keep_history") = false)
        .def("step", &MyModel::step)
        ...
        ;
}
#endif
```

See the bundled `AI4BayesCode/_examples/` directory (installed with the package)
for reference dual-module samplers.

## System requirements

Before running `pip install`, install the **Armadillo** C++ linear-algebra
library. It is a mandatory system dependency because `source.py` invokes the
compiler against the vendored AI4BayesCode headers, which require standalone
Armadillo headers at compile time.

| Platform | Command |
|----------|---------|
| macOS (Homebrew) | `brew install armadillo` |
| Debian / Ubuntu | `apt-get install libarmadillo-dev` |
| conda (macOS, Linux) | `conda install -c conda-forge armadillo`, then set `ARMADILLO_INCLUDE_DIR` to `$CONDA_PREFIX/include` |
| Windows, with R | [Rtools](https://cran.r-project.org/bin/windows/Rtools/) for your R version (Rtools44 or newer): it already holds the compiler, Armadillo and OpenBLAS |
| Windows, without R | [MSYS2](https://www.msys2.org) in its default folder `C:\msys64`, then in the "MSYS2 UCRT64" terminal: `pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-armadillo mingw-w64-ucrt-x86_64-openblas64` |

On Windows `source()` finds Rtools and MSYS2 in their default folders by itself; set
`CXX` to a toolchain's `g++.exe` to choose another one.

With conda on Linux, when the system has no BLAS and LAPACK libraries, link the
environment's own: `source(..., extra_libs=[f"-L{lib}", f"-Wl,-rpath,{lib}"])` with
`lib = os.environ["CONDA_PREFIX"] + "/lib"`.

## Files

```
python/
├── AI4BayesCode/
│   ├── __init__.py         # public API
│   ├── source.py           # compile-on-demand pybind11 wrapper
│   ├── generate.py         # LLM-driven sampler generation
│   ├── plot_dag.py          # networkx + matplotlib DAG viz
│   ├── run_chains.py       # multiprocessing parallel chains
│   ├── diagnose.py         # convergence diagnostics
│   ├── doc.py              # block documentation lookup
│   ├── utils.py            # rhat / ess / posterior summary
│   ├── _blocks.py          # block registry helpers
│   ├── start.md            # quick-start guide (shipped in wheel)
│   ├── _examples/          # reference dual-module samplers
│   ├── _skills/            # LLM skill corpus for generate()
│   └── _vendored_include/  # vendored AI4BayesCode C++ headers
├── setup.py
├── pyproject.toml
├── MANIFEST.in
├── LICENSE
├── THIRD_PARTY_LICENSES.md
└── README.md               # this file
```

## License

GPL-3.0-or-later. The combined work (AI4BayesCode plus its vendored
dependencies, including the Apache-2.0 mcmclib NUTS backend) must be
distributed under GPL-3 or later. See LICENSE and THIRD_PARTY_LICENSES.md
for details.
