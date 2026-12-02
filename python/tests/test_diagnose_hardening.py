"""diagnose() / rhat_summary() robustness to run_chains()-shaped input.

Regression for the natural mistakes: diagnose(runs[0]) (a run RECORD, not its
hist), diagnose on a FAILED chain (hist=None), diagnose on a chain LIST, and the
n_burn / drop_burn param-name aliases. All synthetic -- no compilation.
"""
import importlib

import numpy as np
import pytest

diag = importlib.import_module("AI4BayesCode.diagnose")
rs = importlib.import_module("AI4BayesCode.rhat_summary")


# diagnose() returns a pandas DataFrame (rows=params) when pandas is installed,
# else a dict-of-dicts. These helpers read either shape.
def _params(summ):
    return list(summ.index) if hasattr(summ, "loc") else list(summ)


def _cell(summ, param, stat):
    return summ.loc[param, stat] if hasattr(summ, "loc") else summ[param][stat]


def _hist(seed=0, n=400):
    rng = np.random.default_rng(seed)
    return {"mu": rng.normal(size=n), "beta": rng.normal(size=(n, 3))}


def _record(seed=0, ok=True):
    return {"seed": seed, "wall": 0.1,
            "hist": _hist(seed) if ok else None,
            **({} if ok else {"error": "__init__(): incompatible constructor arguments (rng_seed=)"})}


def test_diagnose_accepts_run_record():
    # diagnose(runs[0]) auto-unwraps the record's ["hist"].
    summ, _ = diag.diagnose(_record(1, ok=True), n_burn=100, plot=False)
    assert any(str(k).startswith("mu") for k in _params(summ))


def test_diagnose_failed_chain_clear_error():
    with pytest.raises(ValueError, match="FAILED to run"):
        diag.diagnose(_record(2, ok=False))


def test_diagnose_takes_chain_list():
    # A list of chains is summarised across them (R-hat across the chains).
    runs = [_record(1), _record(2)]
    summ, _ = diag.diagnose(runs, plot=False)
    one, _ = diag.diagnose(runs[0], plot=False)
    assert len(summ) == len(one)


def test_diagnose_drop_burn_alias():
    a, _ = diag.diagnose(_hist(3), n_burn=100, plot=False)
    b, _ = diag.diagnose(_hist(3), drop_burn=100, plot=False)
    assert _cell(a, "mu", "mean") == _cell(b, "mu", "mean")


def test_rhat_summary_n_burn_alias():
    runs = [_record(1), _record(2)]
    a = rs.rhat_summary(runs, drop_burn=100)["mu"]["rhat"]
    b = rs.rhat_summary(runs, n_burn=100)["mu"]["rhat"]
    assert a == b


def test_rhat_summary_skips_failed_chain():
    # A failed chain (hist=None) is dropped, surviving chains still summarised.
    runs = [_record(1, ok=True), _record(2, ok=False)]
    out = rs.rhat_summary(runs)
    assert "mu" in out
