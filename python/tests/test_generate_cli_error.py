"""A failed `claude -p` call stops generate() with the CLI's message."""
import importlib
import os
import stat
import sys

import pytest

gen = importlib.import_module("AI4BayesCode.generate")

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell stub")


def _fake_claude(tmp_path, monkeypatch):
    calls = tmp_path / "calls.txt"
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\ncat > /dev/null\necho x >> '%s'\n"
                   "echo 'Failed to authenticate: test login expired'\nexit 1\n" % calls)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(exe.parent) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    return calls


def test_claude_p_call_raises_on_nonzero_exit(tmp_path, monkeypatch):
    _fake_claude(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="status 1: Failed to authenticate") as ei:
        gen._claude_p_call("system", [{"role": "user", "content": "hi"}], "claude-opus-4-7")
    assert "run `claude` and then /login" in str(ei.value)


def test_generate_stops_at_the_first_failed_cli_call(tmp_path, monkeypatch):
    calls = _fake_claude(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="Failed to authenticate"):
        gen.generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname="CliErr",
                     LLM="claude-opus-4-7", backend="Python",
                     output_path=str(tmp_path / "out"), use_cli=True,
                     interactive=False, verbose=False)
    assert calls.read_text().count("x") == 1
