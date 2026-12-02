"""Cross-chain R-hat / ESS summary over a ``run_chains()`` result.

Python analogue of R's ``ai4bayescode_rhat_summary()``. Takes the list of
per-chain dicts returned by :func:`run_chains` (each with a ``"hist"`` key) -- or
a bare list of history dicts -- and reports, per parameter, the rank-normalized
split-R-hat and bulk-ESS pooled across chains. With a single chain this is the
within-chain split-R-hat. Matrix parameters are flagged for LABEL SWITCHING
conservatively (same rule as :func:`diagnose`): only when ordering the components
within each draw brings the max R-hat below a converged level (< 1.05).
"""
from __future__ import annotations

import numpy as np

from .utils import ess_bulk, rhat
from ._console import safe_print as print  # noqa: A001 (see _console.py)

__all__ = ["rhat_summary"]


def _hist_list(chains):
    """Accept the run_chains() output (list of dicts with 'hist') OR a list of
    raw history dicts; drop failed chains (hist is None)."""
    out = []
    for c in chains:
        h = c["hist"] if isinstance(c, dict) and "hist" in c else c
        if h is not None:
            out.append(h)
    return out


def _stack(hists, key, j, drop_burn, order):
    """Column j of `key`, stacked across chains -> (n_draws, n_chains)."""
    cols = []
    for h in hists:
        a = np.asarray(h[key], dtype=float)
        a = a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(-1, 1)
        if drop_burn and drop_burn < a.shape[0]:
            a = a[drop_burn:]
        if order:
            a = np.sort(a, axis=1)
        cols.append(a[:, j])
    n = min(c.shape[0] for c in cols)
    return np.column_stack([c[:n] for c in cols])



class _SummaryDict(dict):
    """A dict that also carries out-of-band metadata on `.attrs`, so the
    mapping itself stays a clean {param: summary} view."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.attrs = {}


def rhat_summary(chains, keys=None, drop_burn=0, order_components=False, *, n_burn=None,
                 exchangeable=None):
    """Per-parameter cross-chain split-R-hat + bulk-ESS.

    Parameters
    ----------
    chains : list
        A ``run_chains()`` result (list of ``{"seed","wall","hist"}`` dicts) or a
        list of history dicts.
    keys : list of str, optional
        Restrict to these parameter names (default: all keys of the first chain).
    drop_burn : int
        Drop this many leading draws from each chain before summarising.
    order_components : bool or list of str
        ``True`` sorts each draw's components within every matrix key; a list
        sorts only those keys (a label-invariant summary for exchangeable
        component slots). Sorting a non-exchangeable vector reports order
        statistics, not its components.
    exchangeable : list of str, optional
        Keys whose columns are exchangeable component slots. Only these keys
        are checked for label switching; ``None`` (default) checks none.

    Returns
    -------
    dict
        ``{param: {"rhat", "ess_bulk", "max_rhat", "min_ess"}}`` -- every
        entry is a parameter, so iterating the result and reading
        ``["max_rhat"]`` is always safe. Where ordering resolves an
        otherwise-high R-hat for a matrix key, the raw/ordered pair is
        attached as ``result.attrs["label_switch"]`` (the analogue of R's
        ``attr(out, "label_switch")``), NOT as a ``"_label_switch"`` key.
    """
    if n_burn is not None:      # accept diagnose's param name too
        drop_burn = n_burn
    # A negative drop_burn slices from the END (`a[-5:]` keeps the LAST five
    # draws), which silently returns a different -- and wrong -- number rather
    # than an error. R ignores negatives; both now reject them.
    if drop_burn is None:
        drop_burn = 0
    if not isinstance(drop_burn, (int, np.integer)) or isinstance(drop_burn, bool) \
            or drop_burn < 0:
        raise ValueError(
            f"rhat_summary: drop_burn must be a non-negative integer; "
            f"got {drop_burn!r}")
    hists = _hist_list(chains)
    if not hists:
        raise ValueError("no chains with a history to summarise")
    if len(hists) == 1:
        print("rhat_summary: only 1 chain -- reporting within-chain split-R-hat "
              "(the one chain split in half); use >= 2 chains for the standard "
              "between-chain R-hat.")
    all_keys = list(hists[0].keys())
    if keys is None:
        keys = all_keys

    out = {}
    label_switch = {}
    for k in keys:
        if k not in all_keys:
            continue
        a0 = np.asarray(hists[0][k])
        dim = 1 if a0.ndim == 1 else a0.reshape(a0.shape[0], -1).shape[1]
        do_sort = order_components is True or (
            isinstance(order_components, (list, tuple, set)) and k in order_components)
        rh = np.array([rhat(_stack(hists, k, j, drop_burn, do_sort))
                       for j in range(dim)])
        eb = np.array([ess_bulk(_stack(hists, k, j, drop_burn, do_sort))
                       for j in range(dim)])

        # Label switching, checked on the keys named in `exchangeable` only:
        # flagged when the raw max R-hat is above 1.05 and the max R-hat of the
        # sorted components below it.
        if dim >= 2 and k in (exchangeable or ()):
            rh_raw = np.array([rhat(_stack(hists, k, j, drop_burn, False))
                               for j in range(dim)])
            rh_ord = np.array([rhat(_stack(hists, k, j, drop_burn, True))
                               for j in range(dim)])
            mr, mo = float(np.nanmax(rh_raw)), float(np.nanmax(rh_ord))
            if np.isfinite(mr) and np.isfinite(mo) and mr > 1.05 and mo < 1.05:
                label_switch[k] = {"raw": mr, "ordered": mo}

        # R parity: scalar keys report only {rhat, ess_bulk}; matrix keys also
        # report {max_rhat, min_ess} across components.
        # max_rhat / min_ess are reported for EVERY key, scalar or matrix: the
        # documented usage is `max(v["max_rhat"] for v in summary.values())`,
        # and omitting them for scalar keys made that raise KeyError on any run
        # whose history happens to be one column.
        if dim == 1:
            out[k] = {"rhat": float(rh[0]), "ess_bulk": float(eb[0]),
                      "max_rhat": float(rh[0]), "min_ess": float(eb[0])}
        else:
            out[k] = {"rhat": rh, "ess_bulk": eb,
                      "max_rhat": float(np.nanmax(rh)), "min_ess": float(np.nanmin(eb))}

    if label_switch:
        # Out-of-band, not as another parameter row: code that iterates the
        # result and reads ["max_rhat"] per key hit a KeyError on this entry.
        # R attaches it as attr(out, "label_switch"); .attrs is the analogue,
        # and `diagnose` already uses it.
        out = _SummaryDict(out)
        out.attrs["label_switch"] = label_switch
        pending = [nm for nm in label_switch
                   if not (order_components is True or (
                       isinstance(order_components, (list, tuple, set))
                       and nm in order_components))]
        if pending:
            ex = label_switch[pending[0]]
            print(f"rhat_summary: label switching in {', '.join(pending)} -- the max "
                  f"R-hat is {ex['raw']:.2f}, and {ex['ordered']:.2f} after sorting each "
                  f"draw's components. Pass order_components={pending!r} for a "
                  f"label-invariant summary.")
    return out
