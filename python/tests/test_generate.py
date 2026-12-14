"""Offline tests for the NL->code front doors (no network / no API key).

The agentic ask_user loop is exercised with an injected mock transport
(``_responder``) and a stub console (``_ask``); the validate->repair loop is
exercised with an injected ``_validate`` stub, so no real compilation / runner
subprocess happens here. Mirrors the R-side tests/testthat/test-generate.R.
"""
import importlib
import sys

import pytest

gen = importlib.import_module("AI4BayesCode.generate")


def test_validate_launches_runner_without_doubling_folder(tmp_path, monkeypatch):
    # Regression: with a RELATIVE output_path (the default "./generated"), _validate
    # must launch the runner by its ABSOLUTE path. The old code passed the relative
    # runner_path as the script arg WHILE setting cwd to its parent, so Python
    # resolved it against that cwd -> "generated/generated/run_X.py: can't open
    # file" and EVERY attempt failed as `incomplete` (the bug the user hit).
    # Patch the compile step (_compile_check compiles in a child Python).
    monkeypatch.setattr(gen, "_compile_check", lambda *a, **k: None)
    gen_dir = tmp_path / "generated"
    gen_dir.mkdir()
    (gen_dir / "X.cpp").write_text("// dummy\n", encoding="utf-8")
    (gen_dir / "run_X.py").write_text("print('AI4BAYES_VALIDATE: PASS')\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)                                  # cwd has ./generated as a subdir
    res = gen._validate("generated/X.cpp", "generated/run_X.py", "X", verbose=False)
    assert res["ok"] and res["stage"] == "converged", res


def test_validate_retries_parent_cwd_for_root_relative_cpp(tmp_path, monkeypatch):
    # Regression: the runner-skill convention compiles via source("<out>/<Class>.cpp")
    # (relative to the PROJECT ROOT). The harness runs from the runner's OWN dir first
    # (where that path would double + crash), so it must RETRY from the parent -- else
    # the model wastes attempts rewriting the compile path (the live-test's 3 attempts).
    monkeypatch.setattr(gen, "_compile_check", lambda *a, **k: None)
    gen_dir = tmp_path / "generated"
    gen_dir.mkdir()
    (gen_dir / "X.cpp").write_text("// dummy\n", encoding="utf-8")
    # Runner opens a ROOT-relative path "generated/X.cpp": resolves ONLY when cwd is the
    # project root, NOT when cwd is generated/ (there it would be generated/generated/X.cpp).
    (gen_dir / "run_X.py").write_text(
        "import os\n"
        "open(os.path.join('generated', 'X.cpp')).close()\n"
        "print('AI4BAYES_VALIDATE: PASS')\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    res = gen._validate("generated/X.cpp", "generated/run_X.py", "X", verbose=False)
    assert res["ok"] and res["stage"] == "converged", res


def test_validate_surfaces_launch_failure_exit_status(tmp_path, monkeypatch):
    # Parity with R: a runner that exits NON-ZERO with NO output must surface the
    # exit status (a real cause), not fall through to a blank `incomplete` detail
    # (the empty-detail case that confused the model in the original bug report).
    monkeypatch.setattr(gen, "_compile_check", lambda *a, **k: None)
    gen_dir = tmp_path / "generated"
    gen_dir.mkdir()
    (gen_dir / "X.cpp").write_text("// dummy\n", encoding="utf-8")
    (gen_dir / "run_X.py").write_text("import sys\nsys.exit(3)\n", encoding="utf-8")   # no output, nonzero exit
    monkeypatch.chdir(tmp_path)
    res = gen._validate("generated/X.cpp", "generated/run_X.py", "X", verbose=False)
    assert not res["ok"]
    assert res["stage"] == "runtime"                # NOT a blank 'incomplete'
    assert "status 3" in res["detail"]


def test_validate_detail_anchors_on_sentinel_not_stderr_noise(tmp_path, monkeypatch):
    # Regression: arviz -> xarray -> bottleneck (numpy 2.x) prints a long import
    # warning to STDERR, concatenated AFTER stdout. The returned `detail` must still
    # show the R-hat / PASS summary (anchored on the sentinel line), not the trailing
    # stderr noise -- the confusing `_ARRAY_API not found` detail on a PASS result.
    monkeypatch.setattr(gen, "_compile_check", lambda *a, **k: None)
    gen_dir = tmp_path / "generated"
    gen_dir.mkdir()
    (gen_dir / "X.cpp").write_text("// dummy\n", encoding="utf-8")
    (gen_dir / "run_X.py").write_text(
        "import sys\n"
        "print('R1 smoke OK')\n"
        "print('  beta   max Rhat=1.000')\n"
        "print('AI4BAYES_VALIDATE: PASS')\n"
        "sys.stderr.write('\\n'.join('bottleneck _ARRAY_API not found %d' % i for i in range(30)))\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    res = gen._validate("generated/X.cpp", "generated/run_X.py", "X", verbose=False)
    assert res["ok"] and res["stage"] == "converged", res
    assert "AI4BAYES_VALIDATE: PASS" in res["detail"]     # the verdict is shown
    assert "R1 smoke OK" in res["detail"]                 # ...with the R-hat summary
    assert "_ARRAY_API" not in res["detail"]              # ...and NOT the stderr import noise


def test_generate_result_repr_is_compact_but_keeps_data():
    # generate() returns a GenerateResult: a dict with a COMPACT repr so an IPython/
    # Spyder `Out[..]` echo does not dump the whole transcript + prompt (start.md) +
    # every file. The full data must still be reachable by key.
    res = gen.GenerateResult({
        "files": ["generated/LR.cpp", "generated/run_LR.py"],
        "prompt": {"system": "S" * 30000, "user": "U" * 3000},
        "transcript": "Z" * 40000, "called_api": True,
        "validated": True, "attempts": 1, "validation": {"stage": "converged"},
    })
    r = repr(res)
    assert len(r) < 600                                   # compact, not the ~75k dict dump
    assert "validated" in r and "generated/LR.cpp" in r   # verdict + files shown
    assert "S" * 200 not in r and "Z" * 200 not in r      # prompt/transcript NOT dumped
    assert res["transcript"] == "Z" * 40000               # ...but still accessible by key
    assert res["prompt"]["user"] == "U" * 3000
    assert isinstance(res, dict)                           # still a plain dict for callers


# ---------------------------------------------------------------------------
# _prompt() — pure builder
# ---------------------------------------------------------------------------
def test_prompt_is_start_md_anchored():
    p = gen._prompt("Logistic regression: y ~ Bernoulli(sigmoid(X beta)).",
                   backend="R", output_path="./gen")
    assert "START HERE" in p["system"] or "start.md" in p["system"]
    assert "NON-INFORMATIVE" in p["user"]
    assert p["classname"]
    assert p["skills"] == ["start.md"]


def test_prompt_mandates_validate_sentinel():
    p = gen._prompt("Poisson GLM", backend="Python")
    assert "AI4BAYES_VALIDATE: PASS" in p["user"]
    assert "AI4BAYES_VALIDATE: FAIL maxRhat=" in p["user"]
    assert "rank-normalized R-hat" in p["user"]


def test_prompt_interactive_priors_instruct_ask_user():
    p = gen._prompt("Poisson GLM", priors="interactive")
    assert "ask_user" in p["user"]
    # interactive mode instructs elicitation of the (missing/ambiguous) priors via
    # ask_user -- the prior-no-re-ask policy; wording is "ELICIT ... ONLY the ...".
    assert "ELICIT" in p["user"]


def test_prompt_has_no_gate_param():
    import inspect
    sig = inspect.signature(gen._prompt)
    assert "gate" not in sig.parameters


# ---------------------------------------------------------------------------
# confirm_model step (mirror of the R-side tests)
# ---------------------------------------------------------------------------
def test_prompt_confirm_model_true_instructs_ask_user_confirmation():
    p = gen._prompt("Linear regression.", confirm_model=True)
    user = p["user"]
    assert "MODEL CONFIRMATION" in user
    assert "ask_user" in user
    assert "display-math" in user
    assert "parameter summary table" in user


def test_prompt_defers_design_flow_to_start_md():
    # The thin _build_user must NOT script its own narrow flow -- it defers the
    # design questions (block / MCMC-vs-VI / harness deliverable) to start.md so
    # editing the skills auto-syncs R + Python. It only pins harness settings +
    # the AI4BAYES_VALIDATE grep contract.
    user = gen._prompt("Linear regression.", confirm_model=True)["user"]
    assert "FOLLOW start.md" in user
    assert "Pop EVERY design question" in user
    assert "block preference" in user and "MCMC vs VI" in user
    assert "validation-harness deliverable" in user
    assert "AI4BAYES_VALIDATE: PASS" in user            # grep contract kept
    assert "do NOT render a DAG" in user                # user does not want a DAG


def test_prompt_confirm_model_false_skips_confirmation():
    p = gen._prompt("Linear regression.", confirm_model=False)
    assert "SKIP the model-confirmation" in p["user"]
    assert "MODEL CONFIRMATION" not in p["user"]


def test_generate_confirm_model_defaults_off_when_non_interactive(tmp_path):
    # interactive=False (default) -> confirm_model resolves to False -> SKIP.
    def responder(messages):
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
            "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{};\n```"}]}

    td = tmp_path / "confirm_off"
    res = gen.generate("Linear regression.", classname="LR", API_key="sk-x",
                       output_path=str(td), backend="Python", interactive=False,
                       verbose=False, max_attempts=1, _responder=responder,
                       _ask=lambda *a, **k: "", _validate=lambda *a, **k: {"ok": True})
    assert "SKIP the model-confirmation" in res["prompt"]["user"]
    assert "MODEL CONFIRMATION" not in res["prompt"]["user"]


def test_generate_confirm_model_true_forces_confirmation_block(tmp_path):
    # interactive=False but confirm_model=True forced on -> CONFIRM block present.
    def responder(messages):
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
            "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{};\n```"}]}

    td = tmp_path / "confirm_on"
    res = gen.generate("Linear regression.", classname="LR", API_key="sk-x",
                       output_path=str(td), backend="Python", interactive=False,
                       confirm_model=True, verbose=False, max_attempts=1,
                       _responder=responder, _ask=lambda *a, **k: "",
                       _validate=lambda *a, **k: {"ok": True})
    assert "MODEL CONFIRMATION" in res["prompt"]["user"]
    assert "ask_user" in res["prompt"]["user"]


def test_generate_confirm_model_end_to_end_confirmation_reaches_ask(tmp_path):
    # turn 1: model calls ask_user with the model-confirmation question;
    # turn 2: after the user confirms, it emits the code.
    state = {"turn": 0}
    asked = []

    def responder(messages):
        state["turn"] += 1
        if state["turn"] == 1:
            return {"stop_reason": "tool_use", "content": [
                {"type": "text", "text": "Confirming my understanding."},
                {"type": "tool_use", "id": "c1", "name": "ask_user",
                 "input": {"question": "Likelihood y~N(Xb,sigma^2), flat priors. Correct?",
                           "options": ["Correct -- generate the sampler",
                                       "Not quite -- I will correct it"]}}]}
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
            "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{};\n```"}]}

    def ask_stub(q, options=None, default=None):
        asked.append(q)
        return "Correct -- generate"

    td = tmp_path / "confirm_e2e"
    res = gen.generate("Linear regression.", classname="LR", API_key="sk-x",
                       output_path=str(td), backend="Python", interactive=False,
                       confirm_model=True, verbose=False, max_attempts=1,
                       _responder=responder, _ask=ask_stub,
                       _validate=lambda *a, **k: {"ok": True})
    assert res["validated"] is True
    assert any("Correct?" in q for q in asked)   # the confirmation question reached the ask stub
    assert state["turn"] == 3                     # ask, code, then the usage-example request


# ---------------------------------------------------------------------------
# models() + LLM resolution
# ---------------------------------------------------------------------------
def test_models_and_llm_resolution():
    ms = gen.models()
    keys = set(ms[0].keys())
    assert {"name", "provider", "model_id", "implemented", "effort_levels"} <= keys
    assert gen._resolve_llm("claude-opus-4-8")["provider"] == "anthropic"
    r = gen._resolve_llm("Claude Opus 4.8 Max")
    assert r["model"] == "claude-opus-4-8"
    assert r["implemented"]
    g = gen._resolve_llm("gpt-5.5")
    assert g["provider"] == "openai"
    assert g["implemented"]                       # openai is now implemented


def test_effort_levels_are_per_model():
    assert "max" in gen._model_effort_levels("claude-opus-4-8")
    assert "xhigh" not in gen._model_effort_levels("claude-sonnet-4-6")
    assert gen._model_effort_levels("claude-haiku-4-5") == []
    assert gen._model_effort_levels("totally-unknown-model") is None


def test_default_llm_is_bare_model_id():
    import inspect
    # LLM/effort now default to None (asked ONLY if not provided); the effective
    # model when unset is the bare model id claude-opus-4-8.
    assert inspect.signature(gen.generate).parameters["LLM"].default is None
    assert inspect.signature(gen.generate).parameters["effort"].default is None
    assert gen._resolve_llm("claude-opus-4-8")["model"] == "claude-opus-4-8"


# ---------------------------------------------------------------------------
# generate() — no key and no `claude` CLI -> error (there is no offline fallback)
# ---------------------------------------------------------------------------
def test_generate_without_key_or_cli_errors(tmp_path, monkeypatch):
    # Blank PATH so a real CLI on this machine cannot be discovered.
    monkeypatch.setenv("PATH", "")
    td = tmp_path / "off"
    with pytest.raises(RuntimeError, match="No Anthropic API key is set and the `claude` CLI"):
        gen.generate("Gaussian location-scale.", classname="GLS",
                     output_path=str(td), backend="Python", interactive=False,
                     API_key="", verbose=False)
    assert not td.exists()                        # nothing was written


# ---------------------------------------------------------------------------
# generate() — agentic ask_user loop
# ---------------------------------------------------------------------------
def test_ask_user_loop_elicits_and_extracts_code(tmp_path):
    asked = []
    state = {"turn": 0}

    def responder(messages):
        state["turn"] += 1
        if state["turn"] == 1:
            return {"stop_reason": "tool_use", "content": [
                {"type": "text", "text": "Eliciting priors."},
                {"type": "tool_use", "id": "t1", "name": "ask_user",
                 "input": {"question": "Prior for beta?",
                           "options": ["non-informative", "weakly"]}}]}
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
            "```cpp\n// path: GenFoo.cpp\n#include <pybind11/pybind11.h>\nclass GenFoo {};\n```"}]}

    def ask_stub(prompt_text, options=None, default=None):
        asked.append(prompt_text)
        return "non-informative"

    td = tmp_path / "loop"
    res = gen.generate("Logistic regression with coefficient beta.",
                       classname="GenFoo", output_path=str(td), backend="Python",
                       interactive=False, verbose=False,
                       _responder=responder, _ask=ask_stub,
                       _validate=lambda *a, **k: {"ok": True})
    assert res["called_api"]
    assert res["cpp_path"].endswith("GenFoo.cpp")
    assert (td / "GenFoo.cpp").is_file()
    assert "Prior for beta" in asked[0]          # the model's question reached the console
    assert state["turn"] == 3                     # ask, code, then the usage-example request


# ---------------------------------------------------------------------------
# generate() — validate -> repair-to-convergence loop  (the two REQUIRED tests)
# ---------------------------------------------------------------------------
def test_validate_repair_repairs_on_attempt_2(tmp_path):
    # transport: each turn emits a .cpp + a runner (terminal end_turn).
    def responder(messages):
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": (
            "```cpp\n// path: Foo.cpp\n#include <pybind11/pybind11.h>\nclass Foo {};\n```\n"
            "```python\n# path: run_Foo.py\nprint('AI4BAYES_VALIDATE: PASS')\n```")}]}

    # injected _validate: FAIL (compile) on its first call, PASS on its second.
    state = {"n": 0}

    def validate_stub(cpp_path, runner_path, classname, verbose=False):
        state["n"] += 1
        if state["n"] == 1:
            return {"ok": False, "stage": "compile", "detail": "boom"}
        return {"ok": True, "stage": "converged", "detail": "ok"}

    td = tmp_path / "repair"
    res = gen.generate("Model with parameter mu.", classname="Foo",
                       output_path=str(td), backend="Python", interactive=False,
                       verbose=False, _responder=responder, _ask=lambda *a, **k: "",
                       _validate=validate_stub)
    assert res["attempts"] == 2
    assert res["validated"] is True
    assert state["n"] == 2


def test_validates_on_attempt_1(tmp_path):
    def responder(messages):
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
            "```cpp\n// path: Bar.cpp\n#include <x>\nclass Bar{};\n```\n"
            "```python\n# path: run_Bar.py\nprint('AI4BAYES_VALIDATE: PASS')\n```"}]}

    td = tmp_path / "pass1"
    res = gen.generate("Model with parameter mu.", classname="Bar",
                       output_path=str(td), backend="Python", interactive=False,
                       verbose=False, _responder=responder, _ask=lambda *a, **k: "",
                       _validate=lambda *a, **k: {"ok": True})
    assert res["attempts"] == 1
    assert res["validated"] is True


def test_run_star_runner_and_usage_example_after_pass(tmp_path):
    p = gen._prompt("Poisson GLM", backend="Python", classname="PG")
    assert "run_PG.py" in p["user"]
    assert "max rank-R-hat < 1.05" in p["user"] and "1.01" not in p["user"]

    td = tmp_path / "example"
    state = {"turn": 0, "last_user": []}

    def responder(messages):
        state["turn"] += 1
        state["last_user"].append(messages[-1]["content"])
        if state["turn"] == 1:
            txt = ("```cpp\n// path: X.cpp\n#include <x>\nclass X{}; // attempt 1\n```\n"
                   "```python\n# path: example_X.py\nprint('before PASS')\n```\n"
                   "```python\n# path: run_X.py\nprint('AI4BAYES_VALIDATE: PASS')\n```")
        else:
            txt = ("```python\n# path: example_X.py\nprint('after PASS')\n```\n"
                   "```cpp\n// path: X.cpp\nclass X{}; // not written\n```")
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": txt}]}

    at_validate = {}

    def validate_stub(cpp_path, runner_path, classname, verbose=False):
        at_validate["runner"] = runner_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        at_validate["example"] = (td / "example_X.py").exists()
        return {"ok": True}

    res = gen.generate("Model with parameter mu.", classname="X", output_path=str(td),
                       backend="Python", interactive=False, verbose=False,
                       _responder=responder, _ask=lambda *a, **k: "",
                       _validate=validate_stub)
    assert res["validated"] is True
    assert at_validate == {"runner": "run_X.py", "example": False}   # run_*; no example yet
    assert state["turn"] == 2                     # code, then the usage-example request
    assert "Validation PASSED" in state["last_user"][1]
    assert (td / "example_X.py").read_text(encoding="utf-8") == "print('after PASS')"
    assert "attempt 1" in (td / "X.cpp").read_text(encoding="utf-8")
    assert str(td / "example_X.py") in res["files"]


def test_repair_loop_exhausts_attempts(tmp_path):
    # always-FAIL validator -> loop runs the full max_attempts then stops.
    def responder(messages):
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
            "```cpp\n// path: Baz.cpp\n#include <x>\nclass Baz{};\n```\n"
            "```python\n# path: run_Baz.py\nprint('nope')\n```"}]}

    td = tmp_path / "exhaust"
    res = gen.generate("Model with parameter mu.", classname="Baz",
                       output_path=str(td), backend="Python", interactive=False,
                       verbose=False, max_attempts=3, _responder=responder,
                       _ask=lambda *a, **k: "",
                       _validate=lambda *a, **k: {"ok": False, "stage": "convergence",
                                                  "detail": "maxRhat=1.4"})
    assert res["attempts"] == 3
    assert res["validated"] is False
    assert res["validation"]["stage"] == "convergence"


# ---------------------------------------------------------------------------
# "stuck after prior" bug: model emits NO code block -> must detect + recover
# ---------------------------------------------------------------------------
def test_repair_msg_for_no_code_forcefully_demands_the_code():
    m = gen._repair_msg({"stage": "no_code", "detail": "x"})
    assert "No sampler code was emitted" in m
    assert "ONLY the fenced code" in m
    assert "// path:" in m


def test_zero_file_attempt_is_no_code_repaired_and_loop_recovers(tmp_path):
    # turn 1: model asks for a prior; turn 2 (the BUG): defers, emits NO code
    # block; turn 3: finally emits the code. The 0-file attempt must be flagged
    # no_code and re-asked for FREE -- it must NOT consume a validation attempt
    # (so even with max_attempts=1 the loop still reaches the real code reply).
    state = {"turn": 0}

    def responder(messages):
        state["turn"] += 1
        if state["turn"] == 1:
            return {"stop_reason": "tool_use", "content": [
                {"type": "text", "text": "Eliciting."},
                {"type": "tool_use", "id": "t1", "name": "ask_user",
                 "input": {"question": "Prior for sigma?",
                           "options": ["Jeffreys", "Half-Normal"]}}]}
        if state["turn"] == 2:                       # BUG: defers, emits NO code block
            return {"stop_reason": "end_turn", "content": [
                {"type": "text", "text": "Great, I'll generate the sampler now."}]}
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":  # then code
            "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{};\n```"}]}

    val_cpp = []

    def validate_stub(cpp_path, runner_path, classname, verbose=False):
        val_cpp.append(cpp_path)
        return {"ok": False, "stage": "compile", "detail": "x"} if cpp_path is None \
            else {"ok": True}

    td = tmp_path / "nocode"
    res = gen.generate("Linear regression.", classname="LR", API_key="sk-x",
                       output_path=str(td), backend="Python", interactive=False,
                       verbose=False, max_attempts=1, _responder=responder,
                       _ask=lambda *a, **k: "Jeffreys", _validate=validate_stub)
    assert res["validated"] is True              # recovered even with max_attempts=1 ...
    assert res["attempts"] == 1                   # ... because the 0-code reply was a FREE retry
    assert len(val_cpp) == 1                       # validate ran only for the real code attempt
    assert val_cpp[0].endswith("LR.cpp")          # only the real code attempt reached validate


def test_truncated_reply_is_flagged_as_truncated_no_code(tmp_path):
    # opens a ```cpp fence but never closes it, with stop_reason=max_tokens.
    def responder(messages):
        return {"stop_reason": "max_tokens", "content": [{"type": "text", "text":
            "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{ // ...cut off"}]}

    def validate_stub(*a, **k):
        raise AssertionError("validate must not run when 0 files were written")

    td = tmp_path / "trunc"
    res = gen.generate("Linear regression.", classname="LR", API_key="sk-x",
                       output_path=str(td), backend="Python", interactive=False,
                       verbose=False, max_attempts=1, _responder=responder,
                       _ask=lambda *a, **k: "", _validate=validate_stub)
    assert res["validated"] is False
    assert res["validation"]["stage"] == "no_code"
    assert "TRUNCATED" in res["validation"]["detail"]


# ---------------------------------------------------------------------------
# _write_emitted — runner selection
# ---------------------------------------------------------------------------
def test_write_emitted_prefers_runner_py(tmp_path):
    txt = ("```cpp\n// path: M.cpp\n#include <x>\nclass M{};\n```\n"
           "```python\n# path: helper.py\nx = 1\n```\n"
           "```python\n# path: run_M.py\nprint('AI4BAYES_VALIDATE: PASS')\n```")
    files, cpp_path, runner_path = gen._write_emitted(txt, str(tmp_path), "M")
    assert cpp_path.endswith("M.cpp")
    assert runner_path.endswith("run_M.py")        # run_*.py preferred over plain .py
    assert len(files) == 3


def test_write_emitted_falls_back_to_plain_py(tmp_path):
    txt = ("```cpp\n// path: N.cpp\n#include <x>\nclass N{};\n```\n"
           "```python\n# path: example_N.py\nprint('ex')\n```\n"
           "```python\n# path: driver.py\nprint('hi')\n```")
    files, cpp_path, runner_path = gen._write_emitted(txt, str(tmp_path), "N")
    assert cpp_path.endswith("N.cpp")
    assert runner_path.endswith("driver.py")       # example_*.py is never the runner ...
    assert not (tmp_path / "example_N.py").exists() and len(files) == 2   # ... nor written before a PASS


def test_write_emitted_no_runner_is_none(tmp_path):
    txt = "```cpp\n// path: O.cpp\n#include <x>\nclass O{};\n```"
    _, cpp_path, runner_path = gen._write_emitted(txt, str(tmp_path), "O")
    assert cpp_path.endswith("O.cpp")
    assert runner_path is None


# ---------------------------------------------------------------------------
# _validate — stages without a live compile
# ---------------------------------------------------------------------------
# `_validate` does `from .source import source` on each call, so it picks up the
# `source` attribute of the *submodule* (not the function re-exported on the
# package). Patch that attribute to avoid a real compile.
_srcmod = importlib.import_module("AI4BayesCode.source")


def test_validate_no_runner_stage(tmp_path, monkeypatch):
    # compile step is patched to succeed -> we land on the no_runner stage.
    monkeypatch.setattr(gen, "_compile_check", lambda *a, **k: None)
    cpp = tmp_path / "X.cpp"
    cpp.write_text("// stub", encoding="utf-8")
    r = gen._validate(str(cpp), None, "X")
    assert r["ok"] is False
    assert r["stage"] == "no_runner"


def test_validate_compile_stage(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("compile boom")

    monkeypatch.setattr(gen, "_compile_check", boom)
    cpp = tmp_path / "Y.cpp"
    cpp.write_text("// stub", encoding="utf-8")
    r = gen._validate(str(cpp), None, "Y")
    assert r["ok"] is False
    assert r["stage"] == "compile"
    assert "compile boom" in r["detail"]


def test_validate_converged_and_convergence_via_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "_compile_check", lambda *a, **k: None)
    cpp = tmp_path / "Z.cpp"
    cpp.write_text("// stub", encoding="utf-8")
    ok_runner = tmp_path / "run_Z.py"
    ok_runner.write_text("print('AI4BAYES_VALIDATE: PASS')\n", encoding="utf-8")
    r = gen._validate(str(cpp), str(ok_runner), "Z")
    assert r["ok"] is True
    assert r["stage"] == "converged"

    bad_runner = tmp_path / "run_Z_bad.py"
    bad_runner.write_text("print('AI4BAYES_VALIDATE: FAIL maxRhat=1.42')\n", encoding="utf-8")
    r2 = gen._validate(str(cpp), str(bad_runner), "Z")
    assert r2["ok"] is False
    assert r2["stage"] == "convergence"
    assert "1.42" in r2["detail"]


# ---------------------------------------------------------------------------
# _claude_p_call — CLI transport shape (mock subprocess, no real `claude`)
# ---------------------------------------------------------------------------
def test_claude_p_call_wraps_stdout(monkeypatch):
    class _Proc:
        stdout = "```cpp\n// path: C.cpp\nclass C{};\n```"
        stderr = ""
        returncode = 0

    captured = {}

    def fake_run(args, input=None, **kwargs):
        captured["args"] = args
        captured["input"] = input
        captured["kwargs"] = kwargs
        return _Proc()

    monkeypatch.setattr(gen.subprocess, "run", fake_run)
    monkeypatch.setattr(gen.shutil, "which", lambda name: None)
    parsed = gen._claude_p_call("SYS", [{"role": "user", "content": "hello"}],
                                "claude-opus-4-8")
    assert parsed["stop_reason"] == "end_turn"
    assert parsed["content"][0]["text"].startswith("```cpp")
    assert captured["args"][:2] == ["claude", "-p"]
    assert "--model" in captured["args"]
    assert "SYS" in captured["input"] and "user: hello" in captured["input"]
    # UTF-8 both ways, whatever the console code page (Windows).
    assert captured["kwargs"].get("encoding") == "utf-8"


# ---------------------------------------------------------------------------
# OpenAI provider — dispatch + Anthropic<->OpenAI converters (offline, no network)
# ---------------------------------------------------------------------------
def test_openai_gpt_is_dispatched_no_longer_errors(tmp_path):
    # gpt-5.5 (openai) must dispatch through the agentic loop exactly like the
    # Anthropic path; the injected _responder stands in for the OpenAI transport,
    # so NO live OpenAI call happens.
    def responder(messages):
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
            "```cpp\n// path: LR.cpp\n#include <pybind11/pybind11.h>\nclass LR {};\n```"}]}

    td = tmp_path / "openai"
    res = gen.generate("Linear regression.", classname="LR", LLM="gpt-5.5",
                       API_key="sk-test", effort="high", backend="Python",
                       output_path=str(td), interactive=False, verbose=False,
                       _responder=responder, _ask=lambda *a, **k: "",
                       _validate=lambda *a, **k: {"ok": True})
    assert res["called_api"]
    assert res["cpp_path"].endswith("LR.cpp")
    assert (td / "LR.cpp").is_file()


def test_to_openai_msgs_converts_tool_use_and_tool_result():
    import json
    messages = [
        {"role": "user", "content": "plain user text"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "asking"},
            {"type": "tool_use", "id": "t1", "name": "ask_user",
             "input": {"question": "Prior for beta?", "options": ["a", "b"]}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "non-informative"}]},
    ]
    out = gen._to_openai_msgs(messages, "SYS")
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[1] == {"role": "user", "content": "plain user text"}
    # assistant tool_use -> tool_calls with JSON-encoded arguments
    asst = out[2]
    assert asst["role"] == "assistant"
    assert asst["content"] == "asking"
    tc = asst["tool_calls"][0]
    assert tc["type"] == "function"
    assert tc["id"] == "t1"
    assert tc["function"]["name"] == "ask_user"
    assert json.loads(tc["function"]["arguments"]) == {"question": "Prior for beta?",
                                                       "options": ["a", "b"]}
    # tool_result -> role:"tool" with the tool_call_id
    tool_msg = out[3]
    assert tool_msg == {"role": "tool", "tool_call_id": "t1", "content": "non-informative"}


def test_from_openai_response_tool_calls_and_plain_text():
    import json
    # tool_calls -> tool_use block + stop_reason tool_use
    resp_tc = {"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "ask_user",
                      "arguments": json.dumps({"question": "Q?"})}}]}}]}
    parsed = gen._from_openai_response(resp_tc)
    assert parsed["stop_reason"] == "tool_use"
    tu = [b for b in parsed["content"] if b["type"] == "tool_use"][0]
    assert tu["id"] == "call_1"
    assert tu["name"] == "ask_user"
    assert tu["input"] == {"question": "Q?"}

    # plain text -> text block + end_turn
    resp_txt = {"choices": [{"message": {"content": "all done", "tool_calls": None}}]}
    parsed2 = gen._from_openai_response(resp_txt)
    assert parsed2["stop_reason"] == "end_turn"
    assert parsed2["content"] == [{"type": "text", "text": "all done"}]


# ---------------------------------------------------------------------------
# max_tokens: None (default) = no chosen cap / model maximum
#   - generate() default is None
#   - OpenAI body OMITS max_completion_tokens on None, includes int on a number
#   - Anthropic builder sends 64000 (the model max) on None
# ---------------------------------------------------------------------------
def test_max_tokens_default_is_none():
    import inspect
    assert inspect.signature(gen.generate).parameters["max_tokens"].default is None


def test_openai_body_omits_max_completion_tokens_when_none():
    tools = gen._ask_user_tool()
    body = gen._openai_body("SYS", [{"role": "user", "content": "hi"}],
                            "gpt-5.5", "high", tools, None)
    assert "max_completion_tokens" not in body          # omitted -> model uses full budget


def test_openai_body_includes_max_completion_tokens_when_int():
    tools = gen._ask_user_tool()
    body = gen._openai_body("SYS", [{"role": "user", "content": "hi"}],
                            "gpt-5.5", "high", tools, 777)
    assert body["max_completion_tokens"] == 777


def test_openai_request_omits_cap_on_none_real_http_path(monkeypatch):
    # Exercise the REAL _openai_request code path: capture the urllib Request that
    # _openai_request builds, then raise a sentinel to stop before any network call.
    import urllib.request

    captured = {}

    class _Sentinel(Exception):
        pass

    def fake_urlopen(req, timeout=None):
        import json
        captured["body"] = json.loads(req.data.decode("utf-8"))
        raise _Sentinel()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    tools = gen._ask_user_tool()
    # None -> omitted
    with pytest.raises(_Sentinel):
        gen._openai_request("SYS", [{"role": "user", "content": "hi"}], "gpt-5.5",
                            "high", tools, "sk-test", None, 600.0)
    assert "max_completion_tokens" not in captured["body"]
    # 777 -> present
    with pytest.raises(_Sentinel):
        gen._openai_request("SYS", [{"role": "user", "content": "hi"}], "gpt-5.5",
                            "high", tools, "sk-test", 777, 600.0)
    assert captured["body"]["max_completion_tokens"] == 777


def test_anthropic_request_sends_model_max_on_none(monkeypatch):
    # Capture the kwargs passed to anthropic.Anthropic(...).messages.create(...) and
    # assert max_tokens defaults to the model max (64000) when None, the int otherwise.
    import types

    captured = {}

    class _Msg:
        content = []
        stop_reason = "end_turn"

    class _Messages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _Msg()

    class _Client:
        def __init__(self, **_kw):
            self.messages = _Messages()

    fake_anthropic = types.SimpleNamespace(Anthropic=_Client)
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic)

    # None -> 64000 (model max)
    gen._anthropic_request("SYS", [{"role": "user", "content": "hi"}], "claude-opus-4-8",
                           "high", None, "sk-ant-api03-x", None, 600.0)
    assert captured["max_tokens"] == 64000
    # explicit int -> passed through
    gen._anthropic_request("SYS", [{"role": "user", "content": "hi"}], "claude-opus-4-8",
                           "high", None, "sk-ant-api03-x", 12345, 600.0)
    assert captured["max_tokens"] == 12345


# ---------------------------------------------------------------------------
# error paths
# ---------------------------------------------------------------------------
def test_unimplemented_provider_errors():
    # openai is now implemented, so a genuinely unimplemented provider (google /
    # gemini) is what must still error.
    with pytest.raises(NotImplementedError, match="not yet implemented"):
        gen.generate("X", classname="X", LLM="gemini-2.5-pro", interactive=False,
                     _responder=lambda m: None, _ask=lambda *a, **k: "")


def test_gpt_resolves_to_implemented():
    g = gen._resolve_llm("gpt-5.5")
    assert g["provider"] == "openai"
    assert g["implemented"] is True


def test_non_interactive_missing_description_errors():
    with pytest.raises(ValueError, match="required"):
        gen.generate(interactive=False, API_key="")


def test_effort_invalid_for_model_errors_non_interactive():
    with pytest.raises(ValueError, match="not valid for"):
        gen.generate("X", classname="X", LLM="claude-sonnet-4-6", effort="xhigh",
                     interactive=False, _responder=lambda m: None,
                     _ask=lambda *a, **k: "")


def test_interactive_model_and_effort_menus_shown(tmp_path):
    # interactive: LLM is PROVIDED here, so the model menu is NOT shown (it is
    # asked only when unset). effort=xhigh is INVALID for sonnet, so the flow
    # re-asks with an effort menu drawn from THAT model's levels (excludes xhigh).
    asked = []
    eff_opts = {}
    def ask(prompt, options=None, default=None):
        asked.append(prompt)
        if "effort" in prompt.lower():
            eff_opts["opts"] = options
            return "high"
        if "LLM model" in prompt:
            return default                       # accept the default model (sonnet)
        return default if default is not None else "high"
    responder = lambda m: {"stop_reason": "end_turn", "content": [
        {"type": "text",
         "text": "```cpp\n// path: E.cpp\n#include <pybind11/pybind11.h>\nclass E {};\n```"}]}
    res = gen.generate("Model with sigma.", classname="E", LLM="claude-sonnet-4-6",
                       effort="xhigh", output_path=str(tmp_path / "eff"), backend="Python",
                       interactive=True, verbose=False,
                       _responder=responder, _ask=ask,
                       _validate=lambda *a, **k: {"ok": True})
    assert not any("LLM model" in p for p in asked)    # LLM provided -> model menu NOT shown
    assert any("effort" in p.lower() for p in asked)   # invalid effort -> effort re-ask menu
    assert "xhigh" not in eff_opts["opts"]             # sonnet's levels exclude xhigh
    assert "high" in eff_opts["opts"]
    assert res["called_api"]


def test_provider_key_falls_back_to_auth_token(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-ant-oat01-zzz")
    assert gen._provider_key("anthropic") == "sk-ant-oat01-zzz"


# ---------------------------------------------------------------------------
# key helpers: _mask_key / set_key / key_status  (session-only, never full key)
# ---------------------------------------------------------------------------
def test_mask_key_never_reveals_full_key():
    assert gen._mask_key("") == "<empty>"
    assert gen._mask_key(None) == "<empty>"          # falsy -> <empty>
    # short key (<=10 chars): 2-char prefix + "...", no last-4 leak
    assert gen._mask_key("sk-12345") == "sk..."
    assert "12345" not in gen._mask_key("sk-12345")
    # long key: first6 + "..." + last4, never the middle
    long_key = "sk-ant-api03-SECRETMIDDLEPART-tail"
    masked = gen._mask_key(long_key)
    assert masked == "sk-ant...tail"
    assert "SECRETMIDDLE" not in masked
    assert long_key not in masked


def test_set_key_sets_env_masks_output_and_is_readable(monkeypatch, capsys):
    # isolate: no pre-existing anthropic key/token leaks in.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    full = "sk-ant-api03-SUPERSECRETKEYVALUE-1234"
    ret = gen.set_key(full, "anthropic")
    assert ret == "anthropic"
    # the env var the read path uses is now set, and _provider_key returns it
    import os
    assert os.environ["ANTHROPIC_API_KEY"] == full
    assert gen._provider_key("anthropic") == full
    out = capsys.readouterr().out
    assert full not in out                            # full key NEVER printed
    assert "sk-ant" in out                            # masked prefix IS shown
    assert "Not saved to disk" in out


def test_set_key_openai_env_mapping(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    gen.set_key("sk-openai-abcdEFGH1234", "openai")
    import os
    assert os.environ["OPENAI_API_KEY"] == "sk-openai-abcdEFGH1234"
    assert gen._provider_key("openai") == "sk-openai-abcdEFGH1234"


def test_set_key_rejects_empty_and_unknown_provider():
    with pytest.raises(ValueError, match="non-empty"):
        gen.set_key("", "anthropic")
    with pytest.raises(ValueError, match="non-empty"):
        gen.set_key(None, "anthropic")               # type: ignore[arg-type]
    with pytest.raises(ValueError, match="provider"):
        gen.set_key("sk-whatever-key", "azure")


def test_key_status_returns_presence_dict_and_masks(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-PRESENTKEY-9999")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    status = gen.key_status()
    assert status == {"anthropic": True, "openai": False, "google": False}
    out = capsys.readouterr().out
    assert "sk-ant-api03-PRESENTKEY-9999" not in out  # full key NEVER printed
    assert "sk-ant" in out                            # masked prefix shown
    assert "not set" in out                           # openai/google not set


# ---------------------------------------------------------------------------
# Transport: a key -> the API; no key -> the `claude` CLI; neither -> error.
# Every test fakes both transports, so no real CLI or API is reached.
# ---------------------------------------------------------------------------
_FAIL = {"ok": False, "stage": "compile", "detail": "x"}


def _no_keys(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def _code_reply(out):
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
            "```cpp\n// path: %s/X.cpp\nint x;\n```" % out}]}


def _fake_transports(monkeypatch, out, *, cli_ok, api_ok):
    """Record the first user message each transport receives; fail on a forbidden one."""
    seen = {"cli": [], "api": []}

    def cli(system, msgs, model, effort=None, timeout=None):
        assert cli_ok, "the `claude` CLI must not be used here"
        seen["cli"].append(msgs[0]["content"])
        return _code_reply(out)

    def api(system, msgs, *rest):
        assert api_ok, "the API must not be used here"
        seen["api"].append(msgs[0]["content"])
        return _code_reply(out)

    monkeypatch.setattr(gen, "_claude_p_call", cli)
    monkeypatch.setattr(gen, "_anthropic_request", api)
    monkeypatch.setattr(gen.shutil, "which", lambda name: "/usr/bin/claude")
    return seen


def test_no_key_uses_the_claude_cli(tmp_path, monkeypatch, capsys):
    _no_keys(monkeypatch)
    out = tmp_path / "out"
    seen = _fake_transports(monkeypatch, out, cli_ok=True, api_ok=False)
    gen.generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname="X",
                 LLM="claude-opus-4-7", backend="Python", output_path=str(out),
                 interactive=False, max_attempts=1, _validate=lambda *a, **k: _FAIL)
    assert len(seen["cli"]) == 1
    assert "since no API key is set" in capsys.readouterr().out


def test_key_set_uses_the_api_even_with_claude_on_path(tmp_path, monkeypatch):
    _no_keys(monkeypatch)
    out = tmp_path / "out"
    seen = _fake_transports(monkeypatch, out, cli_ok=False, api_ok=True)
    gen.generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname="X",
                 LLM="claude-opus-4-7", backend="Python", output_path=str(out),
                 API_key="sk-ant-api03-test", interactive=False, verbose=False,
                 verify_stream=False, max_attempts=1, _validate=lambda *a, **k: _FAIL)
    assert len(seen["api"]) == 1


def test_use_cli_true_without_claude_errors(tmp_path, monkeypatch):
    _no_keys(monkeypatch)
    monkeypatch.setattr(gen.shutil, "which", lambda _name: None)
    td = tmp_path / "cli_missing"
    with pytest.raises(RuntimeError, match="use_cli=True but the `claude` CLI is not"):
        gen.generate("Linear regression.", classname="LR", API_key="sk-ant-api03-test",
                     output_path=str(td), backend="Python", interactive=False,
                     use_cli=True, verbose=False)
    assert not td.exists()


def test_openai_model_without_key_errors_even_with_claude(tmp_path, monkeypatch):
    _no_keys(monkeypatch)
    _fake_transports(monkeypatch, tmp_path / "out", cli_ok=False, api_ok=False)
    with pytest.raises(RuntimeError, match="No OpenAI API key is set"):
        gen.generate("Linear regression.", classname="LR", LLM="gpt-5.5",
                     output_path=str(tmp_path / "out"), backend="Python",
                     interactive=False, verbose=False)


def test_interactive_cli_run_asks_no_key_and_sends_the_noninteractive_prompt(
        tmp_path, monkeypatch):
    # The CLI has no ask_user round trip: an interactive session must not ask for a
    # key, and the prompt must not request prior elicitation or a model confirmation.
    _no_keys(monkeypatch)
    out = tmp_path / "out"
    seen = _fake_transports(monkeypatch, out, cli_ok=True, api_ok=False)
    asked = []
    gen.generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname="X",
                 LLM="claude-opus-4-7", effort="high", backend="Python",
                 output_path=str(out), max_attempts=1, interactive=True, verbose=False,
                 _ask=lambda *a, **k: asked.append(a) or "",
                 _validate=lambda *a, **k: _FAIL)
    assert asked == []
    (user,) = seen["cli"]
    assert "Non-interactive: SKIP the model-confirmation pause" in user
    assert "Apply them SILENTLY" in user and "ELICIT" not in user


def test_cli_transport_warns_when_interactive_priors_are_requested(tmp_path, monkeypatch):
    _no_keys(monkeypatch)
    out = tmp_path / "out"
    seen = _fake_transports(monkeypatch, out, cli_ok=True, api_ok=False)
    with pytest.warns(UserWarning, match="no ask_user round trip"):
        gen.generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname="X",
                     LLM="claude-opus-4-7", backend="Python", output_path=str(out),
                     priors="interactive", confirm_model=True, interactive=False,
                     verbose=False, max_attempts=1, _validate=lambda *a, **k: _FAIL)
    (user,) = seen["cli"]
    assert "ELICIT" not in user and "Non-interactive: SKIP" in user



def test_compile_check_keeps_the_first_compiler_error(tmp_path, monkeypatch):
    # The repair loop is sent the compiler's FIRST error, usually the cause. The
    # child's output is a Python traceback ending in source()'s error, whose
    # compiler text follows "stderr:". A long log used to be cut from its
    # start, which dropped that first error.
    errors = "".join(f"M.cpp:{i}:5: error: use of undeclared identifier 'later_{i}_"
                     + "n" * 200 + "'\n" for i in range(100))
    child = ("Traceback (most recent call last):\n  File \"<string>\", line 1\n"
             "RuntimeError: Compilation failed (exit 1).\ncommand:\n  g++ -O2 M.cpp\n"
             "stderr:\nM.cpp:2:5: error: use of undeclared identifier 'first_cause'\n"
             + errors)

    class Done:
        returncode, stdout, stderr = 1, "", child
    monkeypatch.setattr(gen.subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(RuntimeError) as err:
        gen._compile_check(tmp_path / "M.cpp")
    msg = str(err.value)
    assert msg.startswith("M.cpp:2:5: error: use of undeclared identifier 'first_cause'")
    assert "later_99_" in msg and "Traceback" not in msg and len(msg) <= 12100


def test_prompt_fixed_vs_derived_classname():
    p_fixed = gen._prompt("Poisson GLM", backend="R", classname="MyModel")
    assert "Use EXACTLY this" in p_fixed["user"]
    assert "REPLACE it" not in p_fixed["user"]
    assert "REPLACE it" in gen._prompt("Poisson GLM", backend="R")["user"]
    assert "REPLACE it" in gen._prompt("Poisson GLM", backend="R", classname="PoissonGlm",
                                       classname_fixed=False)["user"]


def test_generate_renamed_class_is_repaired_before_validation(tmp_path):
    state = {"turn": 0, "msgs2": None}

    def responder(messages):
        state["turn"] += 1
        if state["turn"] == 2:
            state["msgs2"] = messages
        cls = "BayesianLinearRegression" if state["turn"] == 1 else "MyModel"
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": (
            f"```cpp\n// path: {cls}.cpp\n#include <pybind11/pybind11.h>\nclass {cls} {{}};\n"
            f"PYBIND11_MODULE(m_mod, m) {{ py::class_<{cls}>(m, \"{cls}\"); }}\n```\n"
            f"```python\n# path: run_{cls}.py\nprint('AI4BAYES_VALIDATE: PASS')\n```")}]}

    vpaths = []

    def validate_stub(cpp_path, runner_path, classname, verbose=False):
        vpaths.append(cpp_path)
        return {"ok": True, "stage": "converged", "detail": "ok"}

    td = tmp_path / "cls"
    res = gen.generate("Linear regression.", classname="MyModel", output_path=str(td),
                       backend="Python", interactive=False, verbose=False,
                       _responder=responder, _ask=lambda *a, **k: "",
                       _validate=validate_stub)
    assert res["validated"] is True
    assert res["attempts"] == 2
    assert len(vpaths) == 1 and vpaths[0].endswith("MyModel.cpp")
    assert "Use `MyModel` EXACTLY" in str(state["msgs2"])
    assert not (td / "BayesianLinearRegression.cpp").exists()
    assert not (td / "run_BayesianLinearRegression.py").exists()
    assert (td / "MyModel.cpp").exists()


def _runner_then(second_reply):
    state = {"turn": 0}

    def responder(messages):
        state["turn"] += 1
        txt = ("```cpp\n// path: Baz.cpp\n#include <x>\nclass Baz{};\n```\n"
               "```r\n// path: run_Baz.R\ncat('AI4BAYES_VALIDATE: PASS\\n')\n```\n"
               "```python\n# path: run_Baz.py\nprint('AI4BAYES_VALIDATE: PASS')\n```"
               if state["turn"] == 1 else second_reply)
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": txt}]}
    return responder


def test_generate_deletes_runners_when_example_written(tmp_path):
    td = tmp_path / "del"
    res = gen.generate("Model with parameter mu.", classname="Baz", output_path=str(td),
                       backend="both", interactive=False, verbose=False,
                       _responder=_runner_then("```python\n# path: example_Baz.py\nm = 1\n```"),
                       _ask=lambda *a, **k: "", _validate=lambda *a, **k: {"ok": True})
    assert res["validated"] is True
    assert not (td / "run_Baz.R").exists()
    assert not (td / "run_Baz.py").exists()
    assert (td / "example_Baz.py").exists()
    assert not any("run_Baz" in f for f in res["files"])


def test_generate_keeps_runner_without_example(tmp_path):
    td = tmp_path / "keep"
    res = gen.generate("Model with parameter mu.", classname="Baz", output_path=str(td),
                       backend="both", interactive=False, verbose=False,
                       _responder=_runner_then("The validation code is shipped, as the user chose."),
                       _ask=lambda *a, **k: "", _validate=lambda *a, **k: {"ok": True})
    assert res["validated"] is True
    assert (td / "run_Baz.py").exists()


def test_generate_noninteractive_does_not_claim_prior_elicitation(tmp_path, capsys):
    def responder(messages):
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
                "```cpp\n// path: Qux.cpp\n#include <x>\nclass Qux{};\n```"}]}
    gen.generate("Model with parameter mu.", classname="Qux", output_path=str(tmp_path / "msg"),
                 backend="Python", interactive=False, verbose=True, API_key="sk-ant-test",
                 _responder=responder, _ask=lambda *a, **k: "",
                 _validate=lambda *a, **k: {"ok": True})
    out = capsys.readouterr().out
    assert "Design questions take the documented defaults (interactive=False)" in out
    assert "Priors are elicited interactively" not in out
