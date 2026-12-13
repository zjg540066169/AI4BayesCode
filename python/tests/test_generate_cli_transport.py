"""The `claude -p` transport: read-only access to the package, isolation, fallback, timeout."""
import importlib
import os
import stat
import sys

import pytest

gen = importlib.import_module("AI4BayesCode.generate")

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell stub")

REPLY = "printf '```cpp\\n// path: C.cpp\\nclass C{};\\n```\\n'"
OLD_CLI = ('case "$*" in *--safe-mode*) echo "error: unknown option --safe-mode" >&2; '
           'exit 1;; esac\n' + REPLY)


def _fake_claude(tmp_path, monkeypatch, body):
    """A `claude` stub: stores stdin, logs one argument per line per call, runs `body`."""
    log, stdin = tmp_path / "args.txt", tmp_path / "stdin.txt"
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\ncat > '%s'\nfor a in \"$@\"; do echo \"$a\"; done >> '%s'\n"
                   "echo '--END--' >> '%s'\n%s\n" % (stdin, log, log, body))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(exe.parent) + os.pathsep + os.environ.get("PATH", ""))

    def calls():
        return [c.strip("\n").split("\n") for c in log.read_text().split("--END--\n")
                if c.strip()]
    return calls, stdin


def test_cli_session_reads_the_package_and_nothing_else(tmp_path, monkeypatch):
    calls, stdin = _fake_claude(tmp_path, monkeypatch, REPLY)
    parsed = gen._claude_p_call("SYS", [{"role": "user", "content": "hi"}],
                                "claude-opus-4-7", effort="high", timeout=60)
    assert "class C{};" in parsed["content"][0]["text"]
    (args,) = calls()
    assert "--safe-mode" in args
    assert args[args.index("--tools") + 1] == "Read,Grep,Glob"
    assert args[args.index("--allowedTools") + 1] == "Read,Grep,Glob"
    assert args[args.index("--effort") + 1] == "high"
    assert args[args.index("--model") + 1] == "claude-opus-4-7"
    assert args[args.index("--add-dir") + 1] == gen._pkg_root()
    text = stdin.read_text()
    skills = os.path.join(*gen._resolve_logical("skills"))
    assert skills in text and os.path.isfile(os.path.join(skills, "codegen.md"))
    assert text.index("SYS") < text.index("CLI TRANSPORT") < text.index("user: hi")


def test_cli_call_without_effort_passes_no_effort_flag(tmp_path, monkeypatch):
    calls, _ = _fake_claude(tmp_path, monkeypatch, REPLY)
    gen._claude_p_call("SYS", [{"role": "user", "content": "hi"}], "claude-opus-4-7")
    assert "--effort" not in calls()[0]


def test_cli_call_falls_back_on_an_older_cli(tmp_path, monkeypatch):
    calls, _ = _fake_claude(tmp_path, monkeypatch, OLD_CLI)
    parsed = gen._claude_p_call("SYS", [{"role": "user", "content": "hi"}], "claude-opus-4-7")
    assert "class C{};" in parsed["content"][0]["text"]
    first, second = calls()
    assert "--safe-mode" in first and "--safe-mode" not in second
    assert second[second.index("--disallowedTools") + 1] == gen._CLI_DENY
    assert second[second.index("--add-dir") + 1] == gen._pkg_root()


def test_cli_call_times_out(tmp_path, monkeypatch):
    _fake_claude(tmp_path, monkeypatch, "exec sleep 5")
    with pytest.raises(RuntimeError, match="did not finish within 1 s"):
        gen._claude_p_call("SYS", [{"role": "user", "content": "hi"}], "m", timeout=1)


def test_cli_call_rejects_a_bad_effort_value():
    with pytest.raises(ValueError, match="effort"):
        gen._claude_p_call("SYS", [{"role": "user", "content": "hi"}], "m", effort="hi gh")


def test_generate_passes_effort_and_timeout_to_the_cli(tmp_path, monkeypatch):
    seen = []

    def fake_call(system, msgs, model, effort=None, timeout=None):
        seen.append((model, effort, timeout))
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
                "```cpp\n// path: %s/X.cpp\nint x;\n```" % (tmp_path / "out")}]}

    monkeypatch.setattr(gen, "_claude_p_call", fake_call)
    monkeypatch.setattr(gen.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    gen.generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname="X",
                 LLM="claude-opus-4-7", effort="high", backend="Python",
                 output_path=str(tmp_path / "out"), use_cli=True, interactive=False,
                 verbose=False, max_attempts=1,
                 _validate=lambda *a, **k: {"ok": False, "stage": "compile", "detail": "x"})
    assert seen == [("claude-opus-4-7", "high", 1800.0)]
