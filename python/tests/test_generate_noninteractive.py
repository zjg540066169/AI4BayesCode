"""A non-interactive generate() answers the model's ask_user call without reading the console."""
import builtins
import importlib

gen = importlib.import_module("AI4BayesCode.generate")


def test_noninteractive_ask_user_gets_the_default_instruction(tmp_path, monkeypatch):
    def no_input(*args, **kwargs):
        raise AssertionError("input() must not be called in a non-interactive run")

    monkeypatch.setattr(builtins, "input", no_input)
    out = tmp_path / "out"
    sent = []

    def responder(msgs):
        if not sent:
            sent.append(None)
            return {"stop_reason": "tool_use", "content": [{
                "type": "tool_use", "id": "t1", "name": "ask_user",
                "input": {"question": "Which sampler?", "options": ["NUTS", "Gibbs"]}}]}
        sent.append(msgs[-1]["content"])
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text":
                "```cpp\n// path: %s/X.cpp\nint x;\n```" % out}]}

    gen.generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname="X",
                 LLM="claude-opus-4-7", backend="Python", output_path=str(out),
                 interactive=False, verbose=False, max_attempts=1, _responder=responder,
                 _validate=lambda *a, **k: {"ok": False, "stage": "compile", "detail": "x"})
    (result,) = sent[1]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "t1"
    assert result["content"] == gen._NONINTERACTIVE_ANSWER
