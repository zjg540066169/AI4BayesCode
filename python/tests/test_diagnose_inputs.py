"""diagnose() / rhat_summary(): accepted inputs, checks and label switching."""
import importlib

import numpy as np
import pytest

diag = importlib.import_module("AI4BayesCode.diagnose")
from AI4BayesCode.rhat_summary import rhat_summary
from AI4BayesCode.utils import rhat

rng = np.random.default_rng(7)
N = 300


def _row_names(summ):
    return list(summ.index) if hasattr(summ, "index") else list(summ)


def _get(summ, name, col):
    return float(summ.loc[name, col]) if hasattr(summ, "loc") else summ[name][col]


def test_n_by_1_keys_keep_their_name_and_3d_keys_flatten():
    h = {"mu": rng.normal(size=(N, 1)), "S": rng.normal(size=(N, 2, 2))}
    summ, _ = diag.diagnose(h, n_burn=100, plot=False)
    assert _row_names(summ) == ["mu", "S[0]", "S[1]", "S[2]", "S[3]"]


def test_keys_with_different_numbers_of_draws_are_an_error():
    with pytest.raises(ValueError, match="different numbers of draws"):
        diag.diagnose({"a": rng.normal(size=400), "b": rng.normal(size=200)}, plot=False)


def test_a_history_whose_keys_hold_no_value_is_an_error():
    with pytest.raises(ValueError, match="no key holds a value"):
        diag.diagnose({"beta": np.zeros((N, 0))}, plot=False)


def test_a_list_of_chains_gives_the_rhat_across_chains():
    h1 = {"mu": rng.normal(size=N)}
    h2 = {"mu": rng.normal(size=N) + 3}
    summ, _ = diag.diagnose([h1, h2], plot=False)
    assert abs(_get(summ, "mu", "rhat") - rhat(np.column_stack([h1["mu"], h2["mu"]]))) < 1e-12
    assert _get(summ, "mu", "rhat") > 1.5


def test_label_switching_only_on_exchangeable_keys():
    a = np.column_stack([rng.normal(-2, 0.1, N), rng.normal(2, 0.1, N)])
    chains = [{"mu": a}, {"mu": a[:, ::-1]}]
    s0, _ = diag.diagnose(chains, plot=False)
    assert s0.attrs["label_switch"] == {}
    s1, _ = diag.diagnose(chains, plot=False, exchangeable=["mu"])
    assert list(s1.attrs["label_switch"]) == ["mu"]
    s2, _ = diag.diagnose(chains, plot=False, exchangeable=["mu"], order_components=["mu"])
    assert max(_get(s2, f"mu[{j}]", "rhat") for j in range(2)) < 1.05
    r0 = rhat_summary(chains)
    assert "label_switch" not in getattr(r0, "attrs", {})
    r1 = rhat_summary(chains, exchangeable=["mu"])
    assert list(r1.attrs["label_switch"]) == ["mu"]
    r2 = rhat_summary(chains, exchangeable=["mu"], order_components=["mu"])
    assert r2["mu"]["max_rhat"] < 1.05
