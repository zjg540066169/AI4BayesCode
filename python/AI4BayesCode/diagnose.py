"""Model-independent posterior diagnostics for an AI4BayesCode chain.

Ships the diagnostics + plot used by generated
``run_chain_<Model>(diagnosis=True)`` runners, so each runner calls one
library function instead of re-emitting the code by hand. Mirrors the R
``ai4bayescode_diagnose()`` in the AI4BayesCode R package.

Per parameter it reports split-R-hat, bulk / tail ESS, and posterior
mean / sd / 90% CI (all numpy, via utils.py), plus a combined trace +
autocorrelation + density plot (matplotlib). No PSIS-LOO -- that needs a
model-specific pointwise log-likelihood.

Diagnostics are computed with the package's own numpy helpers, NOT ArviZ:
a generated runner produces ONE chain, and split-R-hat / initial-sequence
ESS are the right single-chain diagnostics (ArviZ's ``az.summary`` reports
R-hat = NaN for a single chain, and a partially-broken ArviZ install can
import yet fail at plot time). matplotlib is the only plotting dependency,
and it is optional -- without it the summary table is still returned.
"""

from __future__ import annotations

import numpy as np

from .utils import posterior_summary
from ._console import safe_print as print  # noqa: A001 (see _console.py)


def _as_single_hist(fn, hist):
    """Normalise ``hist`` to a single chain's named-draw dict.

    Accepts, for convenience + parity with :func:`rhat_summary`:
      * a raw history dict ``{param: ndarray}`` (returned as-is),
      * a ``run_chains()`` record ``{"seed","wall","hist",...}`` (unwrapped),
    and raises a CLEAR error for the two natural mistakes:
      * a whole ``run_chains()`` list (ambiguous -- which chain?),
      * a record whose chain FAILED (``hist`` is ``None``) -- surfacing the
        original construction error instead of a cryptic index error.
    """
    if isinstance(hist, (list, tuple)):
        raise TypeError(
            f"{fn}: expected ONE chain's history, but got a list of {len(hist)} "
            f"chains. Use {fn}(runs[0]) or {fn}(runs[0]['hist']) for a single "
            f"chain; use rhat_summary(runs) for the cross-chain R-hat.")
    if isinstance(hist, dict) and "hist" in hist and ("seed" in hist or "wall" in hist):
        inner = hist["hist"]                       # a run_chains() record
        if inner is None:
            err = hist.get("error")
            raise ValueError(
                f"{fn}: this chain has NO history -- it FAILED to run"
                + (f" ({err})" if err else "")
                + ". Fix the model construction and re-run. (A common cause: the "
                  "constructor seed keyword is `rng_seed=`, not `seed=`.)")
        return inner
    return hist


def _flatten(hist, n_burn=0):
    """Flatten a named draw dict into ``{col_name: 1-D ndarray}``.

    Scalars -> ``"name"``; vector params -> ``"name[0]"``, ``"name[1]"``,
    ... The first ``n_burn`` draws are dropped (``get_history()`` returns
    burn-in + keep; pass ``n_burn=0`` when the draws are already stripped).
    """
    cols = {}
    for nm, x in hist.items():
        a = np.asarray(x)[n_burn:]
        if a.ndim == 1:
            cols[nm] = a
        else:
            a2 = a.reshape(a.shape[0], -1)
            for j in range(a2.shape[1]):
                cols[f"{nm}[{j}]"] = a2[:, j]
    return cols


def _acf(v, nlags):
    """Normalized autocorrelation of a 1-D series up to ``nlags`` lags."""
    vc = v - v.mean()
    ac = np.correlate(vc, vc, mode="full")[len(vc) - 1:]
    if ac[0] == 0:
        return np.zeros(nlags + 1)
    ac = ac / ac[0]
    return ac[:nlags + 1]


def _label_switch_scan(chains, keys, hi=1.05, converged=1.05):
    """Label switching, checked only on the keys named in ``keys`` (exchangeable
    component slots). A key is flagged when its max R-hat (across the chains, or
    split-R-hat for one chain) is above ``hi`` and the max R-hat of the per-draw
    sorted components is below ``converged``."""
    from .utils import rhat
    out = {}
    for nm in keys or ():
        if nm not in chains[0]:
            continue
        ms = [c[nm] for c in chains]
        if ms[0].shape[1] < 2 or ms[0].shape[0] < 8:
            continue
        def mx(arrs):
            return max(rhat(np.column_stack([a[:, j] for a in arrs]))
                       for j in range(arrs[0].shape[1]))
        raw = mx(ms)
        ordd = mx([np.sort(a, axis=1) for a in ms])
        if np.isfinite(raw) and np.isfinite(ordd) and raw > hi and ordd < converged:
            out[nm] = {"raw": float(raw), "ordered": float(ordd)}
    return out


class _SummaryDict(dict):
    """A dict that also carries an ``.attrs`` mapping (parity with
    ``pandas.DataFrame.attrs``), so ``diagnose`` can expose ``label_switch``
    even when pandas is unavailable and the summary is a plain dict of dicts."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attrs = {}


def _as_chains(hist):
    """The chains ``diagnose`` summarises: a model (its ``get_history()``), one
    chain's history dict or ``run_chains()`` record, or a list of them (a
    ``run_chains()`` result)."""
    if isinstance(hist, (list, tuple)):
        if not hist:
            raise ValueError("diagnose: got an empty list of chains")
        out, failed = [], 0
        for h in hist:
            if not isinstance(h, dict) and callable(getattr(h, "get_history", None)):
                h = h.get_history()
            if isinstance(h, dict) and "hist" in h and h.get("hist") is None:
                failed += 1                        # a run_chains() record that failed
                continue
            out.append(_as_single_hist("diagnose", h))
        if failed:
            print(f"diagnose: {failed} chain(s) without a history (failed) left out")
        if not out:
            raise ValueError("diagnose: no chain has a history -- every chain FAILED to run")
        return out
    if not isinstance(hist, dict) and callable(getattr(hist, "get_history", None)):
        hist = hist.get_history()   # a model is accepted in place of its history
    return [_as_single_hist("diagnose", hist)]


def _as_matrices(h):
    """Every key of one chain as a float (n_draws, k) array: a 1-D key becomes
    one column, an array of 3 or more dimensions is flattened per draw."""
    if not isinstance(h, dict) or not h:
        raise TypeError("diagnose: each history must be a non-empty dict "
                        "{param: draws} (draws in the first axis)")
    out = {}
    for nm, x in h.items():
        a = np.asarray(x, dtype=float)
        out[nm] = a.reshape(-1, 1) if a.ndim <= 1 else a.reshape(a.shape[0], -1)
    return out


def diagnose(hist, n_burn=0, plot=True, order_components=False, *, drop_burn=None,
             exchangeable=None, pars=None, max_plot=12):
    """Compute draws-only diagnostics and a trace / ACF / density plot.

    Parameters
    ----------
    hist : dict, model or list
        One chain's draws (a runner's ``out["hist"]``, ``model.get_history()``
        or a ``run_chains()`` record), the model itself, or a list of chains
        (a ``run_chains()`` result or a list of history dicts). Scalars are
        ``(n_draws,)`` or ``(n_draws, 1)``; vector parameters
        ``(n_draws, dim)``; larger arrays are flattened per draw. Every key of
        a chain has the same number of draws.
    n_burn : int
        Number of leading draws dropped from every key of every chain.
        ``get_history()`` includes burn-in, so pass the burn-in length there;
        use ``0`` when the draws are already burn-in-stripped.
    plot : bool
        If ``True`` (default) also build the diagnostic plot.
    order_components : bool or list of str
        ``True`` sorts each draw's components within every matrix key before
        summarising; a list sorts only those keys (a label-invariant summary for
        exchangeable component slots). Sorting a non-exchangeable vector
        reports order statistics, not its components.
    exchangeable : list of str, optional
        Keys whose columns are exchangeable component slots. Only these keys
        are checked for label switching; ``None`` (default) checks none.
    pars : list of str, optional
        Keys or parameter names (``"beta[1]"``) to plot; ``None`` plots the
        first ``max_plot`` parameters, scalars first.
    max_plot : int
        The most parameters plotted when ``pars`` is ``None`` (default 12).

    Returns
    -------
    (summary, plot_fn) : tuple
        ``summary`` is a pandas DataFrame (one row per parameter: mean, median,
        sd, mad, ci_lower, ci_upper, rhat, ess_bulk, ess_tail), or a dict of
        dicts when pandas is unavailable. With one chain R-hat is its
        split-R-hat; with several it is the R-hat across them. ``plot_fn`` is a
        zero-argument callable that draws the trace / autocorrelation /
        density panels with matplotlib and returns the Figure, or ``None``
        when ``plot=False`` or matplotlib is not installed.

        Label switching is reported through ``summary.attrs["label_switch"]``
        -- a mapping of key -> {"raw", "ordered"} max R-hat, empty when nothing
        was flagged (R returns it as a third list element).
    """
    if drop_burn is not None:      # accept rhat_summary's param name too
        n_burn = drop_burn
    # A negative n_burn slices from the END, so `[-1:]` keeps ONE draw and every
    # statistic comes back NaN with no error. R rejects it too.
    if not isinstance(n_burn, (int, np.integer)) or isinstance(n_burn, bool) \
            or n_burn < 0:
        raise ValueError(
            f"diagnose: n_burn must be a non-negative integer; got {n_burn!r}")
    chains = [_as_matrices(h) for h in _as_chains(hist)]
    keys = list(chains[0])
    for i, c in enumerate(chains):
        if set(c) != set(keys):
            raise ValueError(f"diagnose: chain {i} has keys {sorted(c)}, chain 0 has "
                             f"{sorted(keys)}")
        n_i = {nm: a.shape[0] for nm, a in c.items()}
        if len(set(n_i.values())) > 1:
            where = f"chain {i}" if len(chains) > 1 else "the history"
            raise ValueError(
                f"diagnose: the keys of {where} have different numbers of draws "
                f"({', '.join(f'{k}: {v}' for k, v in n_i.items())}); every key "
                f"needs one row per draw.")
    n_draws = [c[keys[0]].shape[0] for c in chains]
    if min(n_draws) <= n_burn:
        raise ValueError(
            f"diagnose: n_burn={n_burn} leaves no post-burn-in draws (the shortest "
            f"chain has {min(n_draws)} draws). Reduce n_burn.")
    n_use = min(n_draws) - n_burn
    if len(set(n_draws)) > 1:
        print(f"diagnose: the chains have {'/'.join(map(str, n_draws))} draws; the "
              f"last {n_use} after n_burn of each are used.")
    chains = [{nm: c[nm][-n_use:] for nm in keys} for c in chains]
    keys = [nm for nm in keys if chains[0][nm].shape[1] > 0]
    if not keys:
        raise ValueError("diagnose: no key holds a value (every key has 0 columns)")

    label_switch = _label_switch_scan(chains, list(exchangeable or ()))
    if order_components is True:
        sorted_keys = set(keys)
    elif isinstance(order_components, (list, tuple, set)):
        sorted_keys = set(order_components) & set(keys)
    else:
        sorted_keys = set()
    pending = [nm for nm in label_switch if nm not in sorted_keys]
    if pending:
        ex = label_switch[pending[0]]
        print(f"diagnose: label switching in {', '.join(pending)} -- the max R-hat is "
              f"{ex['raw']:.2f}, and {ex['ordered']:.2f} after sorting each draw's "
              f"components. Pass order_components={pending!r} for a label-invariant "
              f"summary.")

    # One (n_use, n_chains) array per parameter; a one-column key is named after
    # the key, column j of a wider key "key[j]".
    cols, scalar_names = {}, []
    for nm in keys:
        ms = [np.sort(c[nm], axis=1) if (nm in sorted_keys and c[nm].shape[1] > 1)
              else c[nm] for c in chains]
        width = ms[0].shape[1]
        if width == 1:
            cols[nm] = np.column_stack([m[:, 0] for m in ms])
            scalar_names.append(nm)
        else:
            for j in range(width):
                cols[f"{nm}[{j}]"] = np.column_stack([m[:, j] for m in ms])
    multi = len(chains) > 1
    rows = {nm: (posterior_summary(v, chains=True) if multi else posterior_summary(v[:, 0]))
            for nm, v in cols.items()}
    try:
        import pandas as pd
        summary = pd.DataFrame(rows).T          # DataFrame already carries .attrs
    except Exception:
        summary = _SummaryDict(rows)            # dict-of-dicts + an .attrs mapping
    summary.attrs["label_switch"] = label_switch

    plot_fn = None
    if plot:
        try:
            import matplotlib.pyplot as plt
        except Exception:
            print("Install 'matplotlib' for diagnostic plots "
                  "(pip install matplotlib); returning the summary table only.")
        else:
            names_all = list(cols)
            if pars:
                sel = []
                for p in pars:
                    hit = [n for n in names_all if n == p or n.startswith(f"{p}[")]
                    if not hit:
                        raise ValueError(f"diagnose: pars names no parameter: {p!r}")
                    sel.extend(n for n in hit if n not in sel)
            else:
                order = scalar_names + [n for n in names_all if n not in scalar_names]
                sel = order[:max(1, int(max_plot))]
                if len(sel) < len(names_all):
                    print(f"diagnose: plotting {len(sel)} of {len(names_all)} "
                          f"parameters; pass pars=[...] to choose them.")

            def label(nm):
                r, e = rows[nm]["rhat"], rows[nm]["ess_bulk"]
                rs = f"{r:.3f}" if np.isfinite(r) else "NA"
                es = f"{e:.0f}" if np.isfinite(e) else "NA"
                return f"{nm}   R-hat {rs}   ESS {es}"

            def plot_fn():
                k = len(sel)
                fig, axes = plt.subplots(k, 3, figsize=(11, 2.2 * k + 0.4),
                                         squeeze=False)
                for i, nm in enumerate(sel):
                    v = cols[nm]                      # (n_use, n_chains)
                    for c in range(v.shape[1]):
                        axes[i, 0].plot(v[:, c], lw=0.6, alpha=0.8)
                    axes[i, 0].set_title(label(nm), fontsize=9, loc="left")
                    lag = min(20, v.shape[0] - 1)
                    ac = np.mean([_acf(v[:, c], lag) for c in range(v.shape[1])], axis=0)
                    axes[i, 1].bar(range(len(ac)), ac, width=0.6)
                    axes[i, 1].axhline(0.0, lw=0.6, color="0.4")
                    axes[i, 1].set_title("autocorrelation", fontsize=9)
                    for c in range(v.shape[1]):
                        axes[i, 2].hist(v[:, c], bins=40, density=True,
                                        histtype="step" if multi else "stepfilled",
                                        alpha=1.0 if multi else 0.7)
                    axes[i, 2].set_title("density", fontsize=9)
                fig.tight_layout()
                return fig

    return summary, plot_fn
